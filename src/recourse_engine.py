"""Static open-loop and rolling-horizon recourse for SAM procurement.

Two policies share one inventory and budget accounting.

* **Static open-loop.** A single share :math:`\\lambda \\in [0, 1]` and a
  non-anticipative order schedule are fixed before demand realises. The
  schedule is either the point forecast or a :math:`\\beta`-dependent
  predictive quantile. Emergency orders :math:`y_{k,t}` are the only recourse.
* **Rolling-horizon adaptive.** Each month the planner updates
  :math:`\\lambda_t(S_t)` and the order quantity from the log-normal posterior
  of demand at the order's arrival date. Precision :math:`\\tau = 0` ignores
  the signal. :math:`\\tau \\to \\infty` orders the true future caseload.

Both policies enforce

.. math::

    \\sum_t\\sum_k c_{k,t} x_{k,t}
    + \\sum_t\\sum_k e_k c_{k,t} y_{k,t}
    \\le B_{\\mathrm{total}},

emergency lags :math:`L_k^{\\mathrm{emerg}}`, and the substitution penalty
:math:`\\psi` on RUTF-indicated children who receive CSB+.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from src.bayesian_ews import (
    posterior_log_demand,
    posterior_predictive_mean,
    posterior_predictive_ppf,
    sample_signal,
)
from src.config import CSB, RUTF, ModelConfig
from src.famine_generator import MAX_LEAD, FaminePaths

CER_CAP: float = 1.0e4
# Emergency pipelines are more reliable than road convoys, but fuel and access
# still fail in drought and conflict. Fractions are indexed by regime.
CSB_EMERGENCY_FILL: NDArray[np.float64] = np.array([0.97, 0.68, 0.42])
RUTF_EMERGENCY_FILL: NDArray[np.float64] = np.array([0.93, 0.80, 0.72])


@dataclass(frozen=True)
class ScenarioOutcomes:
    """Per-scenario accounting for one policy evaluation.

    ``cer`` is the health-inclusive planning loss per child,

    .. math::

        \\mathrm{CER}
        = C^{\\mathrm{op}} / D
        + \\chi (1 - \\mathrm{Cures} / D),

    with :math:`\\chi` the configuration's recovery value. ``operational_cer``
    is the classical ratio :math:`C^{\\mathrm{op}} / \\mathrm{Cures}`.
    ``overstock_cost`` and ``understock_cost`` are per-child diagnostics used to
    decompose the value of information. They are not added again on top of
    ``total_cost``.
    """

    total_cost: NDArray[np.float64]
    cures: NDArray[np.float64]
    coverage: NDArray[np.float64]
    cer: NDArray[np.float64]
    operational_cer: NDArray[np.float64]
    overstock_cost: NDArray[np.float64]
    understock_cost: NDArray[np.float64]
    regular_spend: NDArray[np.float64]
    emergency_spend: NDArray[np.float64]
    holding_cost: NDArray[np.float64]
    treated: NDArray[np.float64]
    unmet: NDArray[np.float64]
    regular_qty: NDArray[np.float64]
    rutf_issued: NDArray[np.float64]
    budget_total: float
    lam: float

    @property
    def procurement_spend(self) -> NDArray[np.float64]:
        """Stage-1 plus stage-2 procurement, the left-hand side of the budget."""
        return self.regular_spend + self.emergency_spend


def _lognormal_quantile(mean: float, cv: float, probability: float) -> float:
    """Quantile of a log-normal with the given arithmetic mean and CV."""
    sigma2 = float(np.log1p(cv * cv))
    sigma = float(np.sqrt(sigma2))
    mu = float(np.log(mean) - 0.5 * sigma2)
    return float(np.exp(mu + norm.ppf(probability) * sigma))


def destination_quantity(
    config: ModelConfig,
    month: int,
    commodity: int,
    lam: float,
    rule: str,
) -> float:
    """Courses of ``commodity`` the planner wants delivered in ``month``.

    ``rule="point"`` uses the seasonal mean. ``rule="stochastic"`` uses the
    prior predictive quantile at :meth:`ModelConfig.service_level` and inflates
    for expected disruption loss.
    """
    if not 0 <= month < config.horizon:
        return 0.0
    params = config.commodities[commodity]
    share = lam if commodity == RUTF else 1.0 - lam
    mean_demand = float(config.seasonal_array[month])
    if rule == "point":
        quantity = mean_demand
    elif rule == "stochastic":
        quantity = _lognormal_quantile(mean_demand, config.cv_demand, config.service_level)
        expected_loss = min(0.60, params.disruption_prob * 0.55)
        quantity /= max(1e-6, 1.0 - expected_loss)
    else:
        raise ValueError("rule must be 'point' or 'stochastic'.")
    quantity *= 1.0 + params.spoilage_rate
    return float(share * quantity)


def _scale_to_stage_one(
    opening: NDArray[np.float64],
    orders: NDArray[np.float64],
    config: ModelConfig,
    rule: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Scale regular procurement so its expected cost leaves an emergency reserve."""
    mean_cost = np.array(
        [config.rutf.unit_cost_mean, config.csb.unit_cost_mean],
        dtype=np.float64,
    )
    opening_cost = float((opening * mean_cost[None, :]).sum())
    order_cost = float((orders * mean_cost[None, :]).sum())
    reserve = 0.05 if rule == "point" else config.emergency_reserve_fraction
    cap = (1.0 - reserve) * config.budget.total
    total = opening_cost + order_cost
    if total > cap > 0:
        scale = cap / total
        opening = opening * scale
        orders = orders * scale
    return opening, orders


def build_static_plan(
    config: ModelConfig,
    lam: float,
    rule: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Open-loop opening pipeline and orders placed during the horizon.

    Returns
    -------
    opening :
        Quantity arriving at the start of months ``0 .. L-1``, shape ``(T, 2)``.
        Only rows below the planning lead are nonzero. These in-transit stocks
        are the steady-state pipeline implied by ``lam`` and are paid from
        :math:`B_{\\mathrm{total}}`.
    orders :
        Quantity placed at each month, shape ``(T, 2)``, aimed at month
        ``t + L_k`` when that month lies inside the horizon.
    """
    horizon = config.horizon
    opening = np.zeros((horizon, 2), dtype=np.float64)
    orders = np.zeros((horizon, 2), dtype=np.float64)
    for commodity in (RUTF, CSB):
        lead = config.planned_lead(commodity)
        for dest in range(lead):
            opening[dest, commodity] = destination_quantity(config, dest, commodity, lam, rule)
        for placed in range(horizon):
            dest = placed + lead
            if dest >= horizon:
                continue
            orders[placed, commodity] = destination_quantity(config, dest, commodity, lam, rule)
    return _scale_to_stage_one(opening, orders, config, rule)


def _charge(qty_desired: NDArray[np.float64], unit_cost: NDArray[np.float64], remaining: NDArray[np.float64]) -> NDArray[np.float64]:
    """Buy as much as ``remaining`` can afford and debit it in place."""
    unit_cost = np.maximum(unit_cost, 1e-8)
    affordable = np.maximum(remaining, 0.0) / unit_cost
    actual = np.minimum(np.maximum(qty_desired, 0.0), affordable)
    remaining -= actual * unit_cost
    np.maximum(remaining, 0.0, out=remaining)
    return actual


def _charge_bundle(
    qty: NDArray[np.float64],
    unit_cost: NDArray[np.float64],
    remaining: NDArray[np.float64],
    silos: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Charge a two-commodity order to a pooled budget or to earmarked silos."""
    if silos is None:
        spend = np.maximum(qty, 0.0) * unit_cost
        total = spend.sum(axis=1)
        scale = np.ones(qty.shape[0], dtype=np.float64)
        over = total > remaining + 1e-8
        np.divide(remaining, total, out=scale, where=over & (total > 1e-8))
        actual = np.maximum(qty, 0.0) * scale[:, None]
        remaining -= (actual * unit_cost).sum(axis=1)
        np.maximum(remaining, 0.0, out=remaining)
        return actual
    actual = np.empty_like(qty)
    for commodity in (RUTF, CSB):
        actual[:, commodity] = _charge(qty[:, commodity], unit_cost[:, commodity], silos[:, commodity])
    return actual


def _shift_pipeline(pipeline: NDArray[np.float64]) -> NDArray[np.float64]:
    """Release slot 0 and move every later slot one month closer."""
    arriving = pipeline[:, 0, :].copy()
    pipeline[:, :-1, :] = pipeline[:, 1:, :]
    pipeline[:, -1, :] = 0.0
    return arriving


def _schedule(pipeline: NDArray[np.float64], qty: NDArray[np.float64], lead: NDArray[np.int64], commodity: int) -> None:
    """Place ``qty`` so it arrives ``lead`` months from now.

    After the pipeline has already been stepped forward this month, slot ``j``
    arrives in ``j + 1`` months. A lead of 0 is handled by the caller.
    """
    lagged = np.clip(lead, 1, MAX_LEAD)
    for lag in range(1, MAX_LEAD + 1):
        mask = lagged == lag
        if np.any(mask):
            pipeline[mask, lag - 1, commodity] += qty[mask]


def _clinical_issue(
    demand: NDArray[np.float64],
    sam_share: float,
    inventory_r: NDArray[np.float64],
    inventory_c: NDArray[np.float64],
) -> tuple[NDArray[np.float64], ...]:
    """Issue on-hand stock, RUTF to SAM first, then CSB+ to residual SAM and MAM."""
    sam_need = sam_share * demand
    mam_need = demand - sam_need
    sam_on_r = np.minimum(sam_need, inventory_r)
    inventory_r -= sam_on_r
    mam_on_r = np.minimum(mam_need, inventory_r)
    inventory_r -= mam_on_r
    sam_gap = sam_need - sam_on_r
    mam_gap = mam_need - mam_on_r
    csb_for_sam = np.minimum(sam_gap, inventory_c)
    inventory_c -= csb_for_sam
    csb_for_mam = np.minimum(mam_gap, inventory_c)
    inventory_c -= csb_for_mam
    sam_gap -= csb_for_sam
    mam_gap -= csb_for_mam
    return sam_on_r, mam_on_r, csb_for_sam, csb_for_mam, sam_gap, mam_gap, inventory_r, inventory_c


def _empty_outcomes_arrays(n_scenarios: int, horizon: int) -> dict[str, NDArray[np.float64]]:
    return {
        "regular_spend": np.zeros(n_scenarios),
        "emergency_spend": np.zeros(n_scenarios),
        "holding_cost": np.zeros(n_scenarios),
        "spoiled_value": np.zeros(n_scenarios),
        "premium": np.zeros(n_scenarios),
        "cures": np.zeros(n_scenarios),
        "treated": np.zeros(n_scenarios),
        "unmet": np.zeros(n_scenarios),
        "caseload": np.zeros(n_scenarios),
        "regular_qty": np.zeros((n_scenarios, 2)),
        "rutf_issued": np.zeros((n_scenarios, horizon)),
        "terminal_value": np.zeros(n_scenarios),
    }


def _finalise(
    config: ModelConfig,
    acc: dict[str, NDArray[np.float64]],
    inventory: NDArray[np.float64],
    unit_cost_last: NDArray[np.float64],
    lam: float,
) -> ScenarioOutcomes:
    terminal_value = (inventory * unit_cost_last).sum(axis=1)
    acc["terminal_value"] = terminal_value
    total_cost = acc["regular_spend"] + acc["emergency_spend"] + acc["holding_cost"]
    cures = acc["cures"]
    caseload = acc["caseload"]
    financial_per_child = np.divide(
        total_cost, caseload, out=np.zeros_like(total_cost), where=caseload > 0
    )
    cure_rate = np.divide(cures, caseload, out=np.zeros_like(cures), where=caseload > 0)
    cer = np.minimum(financial_per_child + config.recovery_value * (1.0 - cure_rate), CER_CAP)
    operational = np.divide(
        total_cost, cures, out=np.full_like(total_cost, CER_CAP), where=cures > 1e-8
    )
    operational = np.minimum(operational, CER_CAP)
    coverage = np.divide(
        acc["treated"],
        caseload,
        out=np.zeros_like(acc["treated"]),
        where=caseload > 0,
    )
    unmet_price = config.rutf.unit_cost_mean
    per_child = np.divide(np.ones_like(caseload), caseload, out=np.zeros_like(caseload), where=caseload > 0)
    overstock = (acc["holding_cost"] + acc["spoiled_value"] + terminal_value) * per_child
    understock = (acc["premium"] + acc["unmet"] * unmet_price) * per_child
    return ScenarioOutcomes(
        total_cost=total_cost,
        cures=cures,
        coverage=coverage,
        cer=cer,
        operational_cer=operational,
        overstock_cost=overstock,
        understock_cost=understock,
        regular_spend=acc["regular_spend"],
        emergency_spend=acc["emergency_spend"],
        holding_cost=acc["holding_cost"],
        treated=acc["treated"],
        unmet=acc["unmet"],
        regular_qty=acc["regular_qty"],
        rutf_issued=acc["rutf_issued"],
        budget_total=config.budget.total,
        lam=lam,
    )


def _rho_paths(config: ModelConfig, paths: FaminePaths) -> NDArray[np.float64]:
    """CSB+ efficacy by scenario and month after water penalty and regime stress."""
    stress = config.regime.efficacy_stress_array()[paths.regime]
    return np.clip(config.rho_c - stress, 0.05, 0.95)


def _budget_accounts(config: ModelConfig, n_scenarios: int) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    if config.budget.mode == "earmarked":
        share = config.budget.earmark_rutf_share
        silos = np.column_stack(
            [
                np.full(n_scenarios, share * config.budget.total),
                np.full(n_scenarios, (1.0 - share) * config.budget.total),
            ]
        )
        return None, silos
    return np.full(n_scenarios, config.budget.total), None


def _install_opening(
    pipeline: NDArray[np.float64],
    opening: NDArray[np.float64],
    config: ModelConfig,
    pool: NDArray[np.float64] | None,
    silos: NDArray[np.float64] | None,
    acc: dict[str, NDArray[np.float64]],
) -> None:
    """Pay for the opening pipeline and load only the quantity actually purchased.

    Earmarked silos can reject part of a commodity's opening stock. The
    physical pipeline is scaled to that purchase so unpaid courses do not
    appear on the shelf. Catalogue prices are deterministic, and every
    scenario shares the same budget, so the scale is common across the panel.
    """
    n_scenarios = acc["regular_spend"].shape[0]
    requested = opening.sum(axis=0)
    qty = np.tile(requested, (n_scenarios, 1))
    unit = np.array([config.rutf.unit_cost_mean, config.csb.unit_cost_mean], dtype=np.float64)
    unit_panel = np.tile(unit, (n_scenarios, 1))
    placeholder = pool if pool is not None else np.zeros(n_scenarios)
    actual = _charge_bundle(qty, unit_panel, placeholder, silos)
    acc["regular_spend"] += (actual * unit_panel).sum(axis=1)
    acc["regular_qty"] += actual
    scale = np.ones(2, dtype=np.float64)
    for commodity in (RUTF, CSB):
        if requested[commodity] > 1e-8:
            scale[commodity] = actual[0, commodity] / requested[commodity]
    loaded = opening * scale[None, :]
    n_slots = min(pipeline.shape[1], loaded.shape[0])
    pipeline[:, :n_slots, :] = loaded[:n_slots]


def _spoil_and_hold(
    inventory: NDArray[np.float64],
    unit_cost: NDArray[np.float64],
    config: ModelConfig,
    acc: dict[str, NDArray[np.float64]],
) -> None:
    delta = np.array([config.rutf.spoilage_rate, config.csb.spoilage_rate])
    holding = np.array([config.rutf.holding_cost, config.csb.holding_cost])
    spoiled = inventory * delta
    acc["spoiled_value"] += (spoiled * unit_cost).sum(axis=1)
    inventory *= 1.0 - delta
    acc["holding_cost"] += (inventory * holding).sum(axis=1)


def simulate_static(
    paths: FaminePaths,
    config: ModelConfig,
    lam: float,
    rule: str = "stochastic",
) -> ScenarioOutcomes:
    """Evaluate a static open-loop share ``lam`` on a fixed famine panel.

    Parameters
    ----------
    paths :
        Correlated demand, cost, lead time, disruption, and regime trajectories.
    config :
        Budget mode, efficacy, emergency lags, and :math:`\\psi`.
    lam :
        RUTF procurement share :math:`\\lambda \\in [0, 1]`.
    rule :
        ``"point"`` or ``"stochastic"`` stage-1 order rule.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must lie in [0, 1].")
    n_scenarios, horizon = paths.n_scenarios, paths.horizon
    if config.horizon != horizon:
        raise ValueError("Configuration horizon does not match the famine panel.")
    opening, orders = build_static_plan(config, lam, rule)
    rho_c = _rho_paths(config, paths)
    pool, silos = _budget_accounts(config, n_scenarios)
    acc = _empty_outcomes_arrays(n_scenarios, horizon)
    pipeline_reg = np.zeros((n_scenarios, MAX_LEAD, 2))
    pipeline_em = np.zeros((n_scenarios, MAX_LEAD, 2))
    _install_opening(pipeline_reg, opening, config, pool, silos, acc)

    inventory = np.zeros((n_scenarios, 2))
    emerg_lead = (config.rutf.emergency_lead_time, config.csb.emergency_lead_time)
    emerg_premium = (config.rutf.emergency_premium, config.csb.emergency_premium)
    psi = config.psi
    for month in range(horizon):
        arrivals_reg = _shift_pipeline(pipeline_reg)
        arrivals_em = _shift_pipeline(pipeline_em)
        survival = 1.0 - paths.disruption[:, month, :]
        inventory += arrivals_reg * survival + arrivals_em

        desired = np.broadcast_to(orders[month], (n_scenarios, 2)).copy()
        price = paths.unit_cost[:, month, :]
        purchased = _charge_bundle(desired, price, pool if pool is not None else np.zeros(n_scenarios), silos)
        acc["regular_spend"] += (purchased * price).sum(axis=1)
        acc["regular_qty"] += purchased
        for commodity in (RUTF, CSB):
            lead = paths.lead_time[:, month, commodity]
            immediate = lead <= 0
            if np.any(immediate):
                landed = purchased[immediate, commodity] * survival[immediate, commodity]
                inventory[immediate, commodity] += landed
            later = ~immediate
            if np.any(later):
                _schedule(pipeline_reg, np.where(later, purchased[:, commodity], 0.0), lead, commodity)

        demand = paths.demand[:, month]
        acc["caseload"] += demand
        (
            sam_on_r,
            mam_on_r,
            csb_for_sam,
            csb_for_mam,
            sam_gap,
            mam_gap,
            inventory[:, RUTF],
            inventory[:, CSB],
        ) = _clinical_issue(demand, config.sam_share, inventory[:, RUTF], inventory[:, CSB])

        fill_c = CSB_EMERGENCY_FILL[paths.regime[:, month]]
        fill_r = RUTF_EMERGENCY_FILL[paths.regime[:, month]]
        if emerg_lead[CSB] == 0:
            need_c = (sam_gap + mam_gap) * fill_c
            price_c = emerg_premium[CSB] * price[:, CSB]
            target = pool if pool is not None else None
            if silos is None:
                assert target is not None
                bought = _charge(need_c, price_c, target)
            else:
                bought = _charge(need_c, price_c, silos[:, CSB])
            to_sam = np.minimum(sam_gap, bought)
            to_mam = np.minimum(mam_gap, bought - to_sam)
            csb_for_sam = csb_for_sam + to_sam
            csb_for_mam = csb_for_mam + to_mam
            sam_gap = sam_gap - to_sam
            mam_gap = mam_gap - to_mam
            acc["emergency_spend"] += bought * price_c
            acc["premium"] += bought * (emerg_premium[CSB] - 1.0) * price[:, CSB]
        if emerg_lead[RUTF] == 0:
            price_r = emerg_premium[RUTF] * price[:, RUTF]
            need_r = sam_gap * fill_r
            if silos is None:
                assert pool is not None
                bought_r = _charge(need_r, price_r, pool)
            else:
                bought_r = _charge(need_r, price_r, silos[:, RUTF])
            sam_on_r = sam_on_r + bought_r
            sam_gap = sam_gap - bought_r
            acc["emergency_spend"] += bought_r * price_r
            acc["premium"] += bought_r * (emerg_premium[RUTF] - 1.0) * price[:, RUTF]
        elif np.any(sam_gap > 0):
            price_r = emerg_premium[RUTF] * price[:, RUTF]
            need_r = sam_gap * fill_r
            if silos is None:
                assert pool is not None
                bought_r = _charge(need_r, price_r, pool)
            else:
                bought_r = _charge(need_r, price_r, silos[:, RUTF])
            _schedule(
                pipeline_em,
                bought_r,
                np.full(n_scenarios, emerg_lead[RUTF], dtype=np.int64),
                RUTF,
            )
            acc["emergency_spend"] += bought_r * price_r
            acc["premium"] += bought_r * (emerg_premium[RUTF] - 1.0) * price[:, RUTF]

        rho_r = config.rho_r
        rho_c_t = rho_c[:, month]
        cures = (
            (sam_on_r + mam_on_r) * rho_r
            + csb_for_sam * psi * rho_c_t
            + csb_for_mam * rho_c_t
        )
        treated = sam_on_r + mam_on_r + csb_for_sam + csb_for_mam
        acc["cures"] += cures
        acc["treated"] += treated
        acc["unmet"] += sam_gap + mam_gap
        acc["rutf_issued"][:, month] = sam_on_r + mam_on_r
        _spoil_and_hold(inventory, price, config, acc)

    return _finalise(config, acc, inventory, paths.unit_cost[:, -1, :], lam)


def _adaptive_lambda(
    config: ModelConfig,
    base_lam: float,
    demand_factor: NDArray[np.float64],
    inventory: NDArray[np.float64],
    pipeline_reg: NDArray[np.float64],
    pipeline_em: NDArray[np.float64],
) -> NDArray[np.float64]:
    """State-contingent RUTF share :math:`\\lambda_t(S_t)`.

    :math:`S_t` collects the posterior demand factor, the RUTF share of
    inventory position, and the country's water penalty. Surges pull the mix
    toward RUTF where household water is unsafe and toward CSB+ where it is
    not. The step is deliberately small so quantity updating, not a jump in
    the clinical mix, carries the value of information.
    """
    position = inventory + pipeline_reg.sum(axis=1) + pipeline_em.sum(axis=1)
    rutf_share = position[:, RUTF] / (position.sum(axis=1) + 1.0)
    surge = np.clip(demand_factor - 1.0, -0.45, 0.70)
    # Unsafe water pulls a surge toward RUTF. Safe water pulls it toward CSB+,
    # which can be scaled through regional purchase without an airlift.
    direction = 1.0 if config.water_penalty >= 0.10 else -1.0
    lam = base_lam + 0.06 * surge * direction + 0.08 * (base_lam - rutf_share)
    return np.clip(lam, 0.0, 1.0)


def simulate_rolling(
    paths: FaminePaths,
    config: ModelConfig,
    lam: float,
    tau: float,
    rng: np.random.Generator,
    standard_noise: NDArray[np.float64] | None = None,
) -> ScenarioOutcomes:
    """Evaluate the rolling-horizon policy at EWS precision ``tau``.

    Orders placed at month :math:`t` target demand at :math:`t + L_k`. The
    signal is a noisy observation of that future caseload, which is the
    operational content of an early warning with a lead time of :math:`L_k`.
    Opening in-transit stock uses the prior only, because it was ordered
    before the horizon's signals arrived.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must lie in [0, 1].")
    if tau < 0:
        raise ValueError("tau must be non-negative.")
    n_scenarios, horizon = paths.n_scenarios, paths.horizon
    rho_c = _rho_paths(config, paths)
    pool, silos = _budget_accounts(config, n_scenarios)
    acc = _empty_outcomes_arrays(n_scenarios, horizon)
    pipeline_reg = np.zeros((n_scenarios, MAX_LEAD, 2))
    pipeline_em = np.zeros((n_scenarios, MAX_LEAD, 2))

    opening = np.zeros((horizon, 2))
    for commodity in (RUTF, CSB):
        lead = config.planned_lead(commodity)
        for dest in range(lead):
            opening[dest, commodity] = destination_quantity(config, dest, commodity, lam, "point")
    mean_cost = np.array([config.rutf.unit_cost_mean, config.csb.unit_cost_mean])
    opening_cost = float((opening * mean_cost[None, :]).sum())
    cap = (1.0 - config.emergency_reserve_fraction) * config.budget.total
    if opening_cost > cap > 0:
        opening *= cap / opening_cost
    _install_opening(pipeline_reg, opening, config, pool, silos, acc)

    if standard_noise is None:
        standard_noise = rng.standard_normal((n_scenarios, horizon))
    inventory = np.zeros((n_scenarios, 2))
    emerg_lead = (config.rutf.emergency_lead_time, config.csb.emergency_lead_time)
    emerg_premium = (config.rutf.emergency_premium, config.csb.emergency_premium)
    psi = config.psi
    service = config.service_level
    lam_trace = np.zeros((n_scenarios, horizon))

    for month in range(horizon):
        arrivals_reg = _shift_pipeline(pipeline_reg)
        arrivals_em = _shift_pipeline(pipeline_em)
        survival = 1.0 - paths.disruption[:, month, :]
        inventory += arrivals_reg * survival + arrivals_em

        desired = np.zeros((n_scenarios, 2))
        demand_factor = np.ones(n_scenarios)
        for commodity in (RUTF, CSB):
            lead = config.planned_lead(commodity)
            dest = month + lead
            if dest >= horizon:
                continue
            mu0 = paths.log_demand_mu0[dest]
            log_demand = np.log(np.maximum(paths.demand[:, dest], 1e-8))
            log_signal = sample_signal(log_demand, tau, rng, standard_noise[:, dest])
            mu_n, var_n = posterior_log_demand(mu0, paths.log_demand_sigma0, log_signal, tau)
            quantile = posterior_predictive_ppf(mu_n, var_n, service)
            if commodity == RUTF:
                prior_mean = float(paths.seasonal_mean[dest])
                pred_mean = posterior_predictive_mean(mu_n, var_n)
                demand_factor = pred_mean / max(prior_mean, 1e-8)
            params = config.commodities[commodity]
            expected_loss = min(0.50, params.disruption_prob * 0.45)
            inflation = (1.0 + params.spoilage_rate) / max(0.50, 1.0 - expected_loss)
            lead_cv = params.lead_time_std / max(params.lead_time_mean, 0.25)
            # Lead-time safety does not shrink with tau. Only the demand quantile does,
            # so perfect foresight removes the caseload buffer and keeps the pipeline buffer.
            lead_safety = 1.0 + 0.20 * lead_cv
            desired[:, commodity] = quantile * inflation * lead_safety

        lam_t = _adaptive_lambda(config, lam, demand_factor, inventory, pipeline_reg, pipeline_em)
        lam_trace[:, month] = lam_t
        shares = np.column_stack([lam_t, 1.0 - lam_t])
        desired *= shares
        # Net off stock already scheduled to arrive in the destination month.
        # Same-month contracts also net off inventory already on hand.
        for commodity in (RUTF, CSB):
            lead = config.planned_lead(commodity)
            if month + max(lead, 0) >= horizon and lead > 0:
                desired[:, commodity] = 0.0
                continue
            if lead <= 0:
                desired[:, commodity] = np.maximum(0.0, desired[:, commodity] - inventory[:, commodity])
                continue
            slot = min(lead - 1, MAX_LEAD - 1)
            inbound = pipeline_reg[:, slot, commodity] + pipeline_em[:, slot, commodity]
            desired[:, commodity] = np.maximum(0.0, desired[:, commodity] - inbound)

        price = paths.unit_cost[:, month, :]
        # Keep a shrinking cash reserve so late-horizon emergencies remain feasible.
        periods_left = horizon - month
        if pool is not None:
            reserve_floor = config.emergency_reserve_fraction * config.budget.total * (periods_left / horizon)
            spendable = np.maximum(0.0, pool - reserve_floor)
            purchased = _charge_bundle(desired, price, spendable, None)
            pool -= (purchased * price).sum(axis=1)
            np.maximum(pool, 0.0, out=pool)
        else:
            assert silos is not None
            reserve_floor = config.emergency_reserve_fraction * config.budget.total * (periods_left / horizon)
            # Split the reserve in proportion to the earmark so neither silo is drained.
            share = config.budget.earmark_rutf_share
            silo_floor = np.column_stack(
                [
                    np.full(n_scenarios, reserve_floor * share),
                    np.full(n_scenarios, reserve_floor * (1.0 - share)),
                ]
            )
            room = np.maximum(0.0, silos - silo_floor)
            purchased = _charge_bundle(desired, price, room.sum(axis=1), room)
            silos -= purchased * price
            np.maximum(silos, 0.0, out=silos)

        acc["regular_spend"] += (purchased * price).sum(axis=1)
        acc["regular_qty"] += purchased
        for commodity in (RUTF, CSB):
            lead_draw = paths.lead_time[:, month, commodity]
            # Planning used the mean lead. Realised lead still governs arrival,
            # except a same-month plan (mean lead 0) lands immediately only
            # when the realised lead is also 0; otherwise it is late.
            immediate = lead_draw <= 0
            if np.any(immediate):
                inventory[immediate, commodity] += purchased[immediate, commodity] * survival[immediate, commodity]
            later = ~immediate
            if np.any(later):
                scheduled = np.where(later, purchased[:, commodity], 0.0)
                _schedule(pipeline_reg, scheduled, lead_draw, commodity)

        demand = paths.demand[:, month]
        acc["caseload"] += demand
        (
            sam_on_r,
            mam_on_r,
            csb_for_sam,
            csb_for_mam,
            sam_gap,
            mam_gap,
            inventory[:, RUTF],
            inventory[:, CSB],
        ) = _clinical_issue(demand, config.sam_share, inventory[:, RUTF], inventory[:, CSB])

        fill_c = CSB_EMERGENCY_FILL[paths.regime[:, month]]
        fill_r = RUTF_EMERGENCY_FILL[paths.regime[:, month]]
        if emerg_lead[CSB] == 0:
            need_c = (sam_gap + mam_gap) * fill_c
            price_c = emerg_premium[CSB] * price[:, CSB]
            if silos is None:
                assert pool is not None
                bought = _charge(need_c, price_c, pool)
            else:
                bought = _charge(need_c, price_c, silos[:, CSB])
            to_sam = np.minimum(sam_gap, bought)
            to_mam = np.minimum(mam_gap, bought - to_sam)
            csb_for_sam = csb_for_sam + to_sam
            csb_for_mam = csb_for_mam + to_mam
            sam_gap = sam_gap - to_sam
            mam_gap = mam_gap - to_mam
            acc["emergency_spend"] += bought * price_c
            acc["premium"] += bought * (emerg_premium[CSB] - 1.0) * price[:, CSB]
        if emerg_lead[RUTF] > 0 and np.any(sam_gap > 0):
            price_r = emerg_premium[RUTF] * price[:, RUTF]
            need_r = sam_gap * fill_r
            if silos is None:
                assert pool is not None
                bought_r = _charge(need_r, price_r, pool)
            else:
                bought_r = _charge(need_r, price_r, silos[:, RUTF])
            _schedule(
                pipeline_em,
                bought_r,
                np.full(n_scenarios, emerg_lead[RUTF], dtype=np.int64),
                RUTF,
            )
            acc["emergency_spend"] += bought_r * price_r
            acc["premium"] += bought_r * (emerg_premium[RUTF] - 1.0) * price[:, RUTF]

        rho_c_t = rho_c[:, month]
        cures = (sam_on_r + mam_on_r) * config.rho_r + csb_for_sam * psi * rho_c_t + csb_for_mam * rho_c_t
        treated = sam_on_r + mam_on_r + csb_for_sam + csb_for_mam
        acc["cures"] += cures
        acc["treated"] += treated
        acc["unmet"] += sam_gap + mam_gap
        acc["rutf_issued"][:, month] = sam_on_r + mam_on_r
        _spoil_and_hold(inventory, price, config, acc)

    outcomes = _finalise(config, acc, inventory, paths.unit_cost[:, -1, :], float(np.mean(lam_trace)))
    return outcomes
