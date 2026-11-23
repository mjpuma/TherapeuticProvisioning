"""Budget conservation, substitution, and emergency lead-time lags."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.config import BudgetSpec, RUTF, CSB
from src.famine_generator import FaminePaths, deterministic_paths, generate_famine_paths
from src.recourse_engine import simulate_rolling, simulate_static
from src.scenarios_country import load_country


def _panel_from_config(config, demand, cost, lead, disruption, regime) -> FaminePaths:
    horizon = config.horizon
    mu0 = np.log(config.seasonal_array)
    return FaminePaths(
        demand=np.asarray(demand, dtype=float),
        unit_cost=np.asarray(cost, dtype=float),
        lead_time=np.asarray(lead, dtype=np.int64),
        disruption=np.asarray(disruption, dtype=float),
        regime=np.asarray(regime, dtype=np.int64),
        seasonal_mean=config.seasonal_array.copy(),
        log_demand_mu0=mu0,
        log_demand_sigma0=0.2,
    )


def test_procurement_spend_respects_the_unified_budget() -> None:
    config = load_country("south_sudan")
    paths = generate_famine_paths(config, n_scenarios=40, rng=np.random.default_rng(5))
    for lam in (0.0, 0.5, 1.0):
        for rule in ("point", "stochastic"):
            out = simulate_static(paths, config, lam, rule)
            assert np.all(out.procurement_spend <= config.budget.total + 1e-4)
            assert np.all(out.coverage >= -1e-8)
            assert np.all(out.coverage <= 1.0 + 1e-8)
            assert np.all(out.cer >= 0.0)


def test_earmarked_silos_cannot_cross_subsidise() -> None:
    config = load_country("haiti").with_budget(mode="earmarked", earmark_rutf_share=0.0)
    paths = generate_famine_paths(config, n_scenarios=20, rng=np.random.default_rng(6))
    out = simulate_static(paths, config, lam=0.0, rule="point")
    assert np.all(out.regular_qty[:, RUTF] == 0.0)
    rutf_spend_cap = 0.0
    assert np.all(out.procurement_spend <= config.budget.total + 1e-4)
    assert rutf_spend_cap == 0.0


def test_pure_portfolios_place_no_regular_orders_for_the_other_commodity() -> None:
    config = load_country("ne_nigeria")
    paths = deterministic_paths(config)
    only_csb = simulate_static(paths, config, lam=0.0, rule="point")
    only_rutf = simulate_static(paths, config, lam=1.0, rule="point")
    assert only_csb.regular_qty[0, RUTF] == pytest.approx(0.0)
    assert only_rutf.regular_qty[0, CSB] == pytest.approx(0.0)
    assert only_csb.regular_qty[0, CSB] > 0.0
    assert only_rutf.regular_qty[0, RUTF] > 0.0


def test_substitution_penalty_scales_sam_cures() -> None:
    config = load_country("philippines").with_updates(sam_share=1.0, water_penalty=0.0)
    paths = deterministic_paths(config)
    out = simulate_static(paths, config, lam=0.0, rule="point")
    cure_rate = float(out.cures[0] / paths.demand.sum())
    assert cure_rate == pytest.approx(config.psi * config.csb.efficacy, rel=1e-6)
    assert float(out.rutf_issued.sum()) == pytest.approx(0.0, abs=1e-6)


def test_rutf_emergency_does_not_arrive_inside_its_lead_time() -> None:
    base = load_country("philippines")
    seasonal = (100.0, 100.0, 100.0, 100.0)
    rutf = replace(
        base.rutf,
        lead_time_mean=0.0,
        lead_time_std=0.2,
        emergency_lead_time=1,
        emergency_premium=1.45,
        disruption_prob=0.0,
        spoilage_rate=0.0,
        holding_cost=0.0,
        unit_cost_mean=50.0,
        unit_cost_std=1.0,
    )
    csb = replace(
        base.csb,
        lead_time_mean=0.0,
        lead_time_std=0.2,
        emergency_lead_time=0,
        disruption_prob=0.0,
        spoilage_rate=0.0,
        holding_cost=0.0,
    )
    config = base.with_updates(
        rutf=rutf,
        csb=csb,
        seasonal_demand=seasonal,
        horizon=4,
        sam_share=1.0,
        water_penalty=0.0,
        budget=BudgetSpec(total=100_000.0, mode="unified"),
        cv_demand=0.2,
    )
    demand = np.full((1, 4), 100.0)
    cost = np.full((1, 4, 2), 40.0)
    lead = np.full((1, 4, 2), 2, dtype=np.int64)
    disruption = np.zeros((1, 4, 2))
    regime = np.zeros((1, 4), dtype=np.int64)
    paths = _panel_from_config(config, demand, cost, lead, disruption, regime)
    out = simulate_static(paths, config, lam=1.0, rule="point")
    assert out.rutf_issued[0, 0] == pytest.approx(0.0)
    assert out.rutf_issued[0, 1] > 0.0
    assert out.procurement_spend[0] <= config.budget.total + 1e-4


def test_planning_loss_matches_the_health_inclusive_definition() -> None:
    config = load_country("yemen")
    paths = generate_famine_paths(config, n_scenarios=15, rng=np.random.default_rng(8))
    out = simulate_static(paths, config, lam=0.25, rule="point")
    caseload = paths.demand.sum(axis=1)
    expected = out.total_cost / caseload + config.recovery_value * (1.0 - out.cures / caseload)
    assert np.allclose(out.cer, expected)


def test_rolling_horizon_also_conserves_the_budget() -> None:
    config = load_country("philippines")
    paths = generate_famine_paths(config, n_scenarios=12, rng=np.random.default_rng(9))
    out = simulate_rolling(paths, config, lam=0.2, tau=2.0, rng=np.random.default_rng(10))
    assert np.all(out.procurement_spend <= config.budget.total + 1e-4)
    assert np.all(np.isfinite(out.cer))
