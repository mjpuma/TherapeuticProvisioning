"""Value of the stochastic solution, diversification, information, and earmarking.

The four journal metrics are

1. **Value of the stochastic solution** — reduction in the mean-CVaR objective
   from replacing the expected-value (point-forecast) plan with the best
   non-anticipative plan in the :math:`(\\lambda, \\text{rule})` class.
2. **Value of portfolio diversification** — reduction from moving off the
   better pure portfolio (:math:`\\lambda \\in \\{0, 1\\}`) to :math:`\\lambda^*`.
3. **Value of information** — reduction in mean :math:`CER` and
   :math:`\\mathrm{CVaR}_{\\alpha}` as EWS precision :math:`\\tau` rises.
   :math:`\\mathrm{EVPI}` is the gap between :math:`\\tau = 0` and perfect
   foresight. Overstock and understock accounts decompose the gain.
4. **Cost of donor earmarking rigidity** — loss from freezing the portfolio
   at a 50/50 donor split instead of the optimised share :math:`\\lambda^*`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray

from src.config import ModelConfig
from src.famine_generator import deterministic_paths, generate_famine_paths
from src.recourse_engine import simulate_rolling, simulate_static
from src.risk_dominance import COVERAGE_PENALTY, LambdaDecision, cvar, penalized_objective, summarise_decision

ORDER_RULES: tuple[str, ...] = ("point", "stochastic")


def lambda_grid(size: int = 21) -> NDArray[np.float64]:
    """Include the pure portfolios and an evenly spaced interior."""
    if size < 2:
        raise ValueError("Grid size must be at least 2.")
    return np.linspace(0.0, 1.0, size)


@dataclass
class PolicyEvaluation:
    """Objective and diagnostic moments for one fully specified policy."""

    objective: float
    mean_cer: float
    cvar_cer: float
    mean_coverage: float
    mean_overstock: float
    mean_understock: float
    cer: NDArray[np.float64] = field(repr=False)
    coverage: NDArray[np.float64] = field(repr=False)


def _pack(outcomes, config: ModelConfig, penalty: float) -> PolicyEvaluation:
    return PolicyEvaluation(
        objective=penalized_objective(outcomes, config, penalty),
        mean_cer=float(outcomes.cer.mean()),
        cvar_cer=cvar(outcomes.cer, config.alpha),
        mean_coverage=float(outcomes.coverage.mean()),
        mean_overstock=float(outcomes.overstock_cost.mean()),
        mean_understock=float(outcomes.understock_cost.mean()),
        cer=outcomes.cer,
        coverage=outcomes.coverage,
    )


def optimise_static_lambda(
    paths,
    config: ModelConfig,
    grid: NDArray[np.float64] | None = None,
    penalty: float = COVERAGE_PENALTY,
    rules: tuple[str, ...] = ORDER_RULES,
) -> tuple[LambdaDecision, list[LambdaDecision]]:
    """Minimise the penalised mean-CVaR objective over :math:`\\lambda` and order rules.

    Returns the optimal decision and the per-:math:`\\lambda` list (each entry
    already the better of the candidate rules).
    """
    if grid is None:
        grid = lambda_grid()
    per_lambda: list[LambdaDecision] = []
    best: LambdaDecision | None = None
    for lam in grid:
        winner: LambdaDecision | None = None
        for rule in rules:
            outcomes = simulate_static(paths, config, float(lam), rule)
            decision = summarise_decision(float(lam), rule, outcomes, config, penalty)
            if winner is None or decision.objective < winner.objective - 1e-9:
                winner = decision
        assert winner is not None
        per_lambda.append(winner)
        if best is None or winner.objective < best.objective - 1e-9:
            best = winner
    assert best is not None
    return best, per_lambda


def expected_value_lambda(
    config: ModelConfig,
    grid: NDArray[np.float64] | None = None,
    penalty: float = COVERAGE_PENALTY,
) -> float:
    """RUTF share that minimises cost on the mean-value scenario.

    The expected-value problem sees seasonal demand, catalogue costs, and no
    disruption, and it may only use the point-forecast order rule.
    """
    if grid is None:
        grid = lambda_grid()
    mean_paths = deterministic_paths(config)
    best_lam = float(grid[0])
    best_obj = np.inf
    for lam in grid:
        outcomes = simulate_static(mean_paths, config, float(lam), "point")
        objective = penalized_objective(outcomes, config, penalty)
        if objective < best_obj - 1e-9:
            best_obj = objective
            best_lam = float(lam)
    return best_lam


@dataclass
class CountryMetrics:
    """Cross-country row: optimal mix and the four paper metrics."""

    country_key: str
    country_name: str
    lam_star: float
    order_rule: str
    mean_cer: float
    cvar_cer: float
    objective: float
    mean_coverage: float
    chance_satisfied: bool
    vss: float
    vss_mean_cer: float
    diversification: float
    evpi: float
    evpi_mean_cer: float
    evpi_cvar: float
    earmarking_cost: float
    earmarking_cer: float
    lam_ev: float
    pure_rutf_objective: float
    pure_csb_objective: float
    mean_cer_tau0: float
    mean_cer_perfect: float
    cvar_tau0: float
    cvar_perfect: float


def value_of_stochastic_solution(
    paths,
    config: ModelConfig,
    optimal: LambdaDecision,
    lam_ev: float,
    penalty: float = COVERAGE_PENALTY,
) -> tuple[float, float]:
    """Return ``(VSS, VSS on expected CER)``.

    :math:`\\mathrm{VSS} = J(\\lambda^{EV}, \\text{point}) - J(\\lambda^*, \\text{rule}^*)`,
    with :math:`J` the penalised mean-CVaR objective evaluated on the
    stochastic panel. The gap is nonnegative when the expected-value policy
    is inside the class searched to obtain :math:`J(\\lambda^*)`.
    """
    eev = simulate_static(paths, config, lam_ev, "point")
    packed = _pack(eev, config, penalty)
    return packed.objective - optimal.objective, packed.mean_cer - optimal.mean_cer


def value_of_diversification(per_lambda: list[LambdaDecision]) -> float:
    """:math:`\\min\\{J(0), J(1)\\} - J(\\lambda^*)` on the static policy class."""
    by_lam = {round(item.lam, 6): item for item in per_lambda}
    if 0.0 not in by_lam or 1.0 not in by_lam:
        raise ValueError("Diversification requires the pure portfolios on the grid.")
    best = min(item.objective for item in per_lambda)
    corner = min(by_lam[0.0].objective, by_lam[1.0].objective)
    return float(corner - best)


def value_of_information(
    paths,
    config: ModelConfig,
    lam: float,
    taus: NDArray[np.float64],
    rng: np.random.Generator,
    penalty: float = COVERAGE_PENALTY,
) -> dict[str, NDArray[np.float64]]:
    """VoI curve at a fixed clinical anchor :math:`\\lambda`, varying :math:`\\tau`.

    Common standard normal draws keep the curve on one famine panel. Savings
    are relative to the uninformed policy :math:`\\tau = 0`:

    * ``mean_cer_reduction`` and ``cvar_reduction`` — risk metrics;
    * ``overstock_savings`` — holding, spoilage, and terminal stock;
    * ``understock_savings`` — emergency premia and unmet courses.
    """
    noise = rng.standard_normal(paths.demand.shape)
    baseline = simulate_rolling(paths, config, lam, 0.0, rng, noise)
    base = _pack(baseline, config, penalty)
    records = {
        "tau": np.asarray(taus, dtype=np.float64),
        "mean_cer": [],
        "cvar": [],
        "objective": [],
        "mean_cer_reduction": [],
        "cvar_reduction": [],
        "overstock_savings": [],
        "understock_savings": [],
        "mean_coverage": [],
    }
    for tau in taus:
        outcomes = simulate_rolling(paths, config, lam, float(tau), rng, noise)
        packed = _pack(outcomes, config, penalty)
        records["mean_cer"].append(packed.mean_cer)
        records["cvar"].append(packed.cvar_cer)
        records["objective"].append(packed.objective)
        records["mean_cer_reduction"].append(base.mean_cer - packed.mean_cer)
        records["cvar_reduction"].append(base.cvar_cer - packed.cvar_cer)
        records["overstock_savings"].append(base.mean_overstock - packed.mean_overstock)
        records["understock_savings"].append(base.mean_understock - packed.mean_understock)
        records["mean_coverage"].append(packed.mean_coverage)
    stacked = {key: np.asarray(value, dtype=np.float64) for key, value in records.items()}
    return stacked


def expected_value_of_perfect_information(
    paths,
    config: ModelConfig,
    lam: float,
    rng: np.random.Generator,
    penalty: float = COVERAGE_PENALTY,
) -> dict[str, float]:
    """EVPI of caseload information under the rolling-horizon policy.

    :math:`\\mathrm{EVPI} = J(\\tau = 0) - J(\\tau = \\infty)`.
    """
    noise = rng.standard_normal(paths.demand.shape)
    uninformed = _pack(simulate_rolling(paths, config, lam, 0.0, rng, noise), config, penalty)
    perfect = _pack(simulate_rolling(paths, config, lam, np.inf, rng, noise), config, penalty)
    return {
        "evpi": uninformed.objective - perfect.objective,
        "evpi_mean_cer": uninformed.mean_cer - perfect.mean_cer,
        "evpi_cvar": uninformed.cvar_cer - perfect.cvar_cer,
        "mean_cer_tau0": uninformed.mean_cer,
        "mean_cer_perfect": perfect.mean_cer,
        "cvar_tau0": uninformed.cvar_cer,
        "cvar_perfect": perfect.cvar_cer,
        "overstock_savings": uninformed.mean_overstock - perfect.mean_overstock,
        "understock_savings": uninformed.mean_understock - perfect.mean_understock,
    }


def cost_of_earmarking(per_lambda: list[LambdaDecision], donor_share: float = 0.5) -> float:
    """Deadweight loss of freezing the mix at a donor split.

    Donors often earmark a 50/50 RUTF--CSB+ annual allocation. The loss is

    .. math::

        J(\\lambda = \\lambda^{e}) - J(\\lambda^*),

    using the better order rule at each share. The gap is nonnegative when
    :math:`\\lambda^{e}` lies on the grid that was minimised to obtain
    :math:`\\lambda^*`.
    """
    if not per_lambda:
        raise ValueError("per_lambda is empty.")
    forced = min(per_lambda, key=lambda item: abs(item.lam - donor_share))
    best = min(item.objective for item in per_lambda)
    return float(forced.objective - best)


def earmarking_frontier(
    paths,
    config: ModelConfig,
    grid: NDArray[np.float64],
    rng: np.random.Generator,
    tau: float | None = None,
) -> dict[str, NDArray[np.float64]]:
    """Iso-budget coverage--CER frontier for siloed static and pooled rolling plans."""
    precision = config.tau if tau is None else tau
    noise = rng.standard_normal(paths.demand.shape)
    static_cer = []
    static_cov = []
    rolling_cer = []
    rolling_cov = []
    for lam in grid:
        siloed = config.with_budget(mode="earmarked", earmark_rutf_share=float(lam))
        pooled = config.with_budget(mode="unified")
        static = simulate_static(paths, siloed, float(lam), "stochastic")
        rolling = simulate_rolling(paths, pooled, float(lam), precision, rng, noise)
        static_cer.append(float(static.cer.mean()))
        static_cov.append(float(static.coverage.mean()))
        rolling_cer.append(float(rolling.cer.mean()))
        rolling_cov.append(float(rolling.coverage.mean()))
    return {
        "lambda": np.asarray(grid, dtype=np.float64),
        "static_cer": np.asarray(static_cer),
        "static_coverage": np.asarray(static_cov),
        "rolling_cer": np.asarray(rolling_cer),
        "rolling_coverage": np.asarray(rolling_cov),
    }


def switching_map(
    config: ModelConfig,
    pi_values: NDArray[np.float64],
    beta_values: NDArray[np.float64],
    n_scenarios: int,
    seed: int,
    grid: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Optimal :math:`\\lambda^*` on a grid of RUTF disruption and risk aversion.

    The returned array has shape ``(len(beta_values), len(pi_values))`` so it
    can be drawn directly as a heatmap with disruption on the horizontal axis.
    """
    if grid is None:
        grid = lambda_grid(11)
    surface = np.zeros((beta_values.size, pi_values.size))
    for i, beta in enumerate(beta_values):
        for j, pi_r in enumerate(pi_values):
            local = config.with_updates(
                beta=float(beta),
                rutf=replace(config.rutf, disruption_prob=float(pi_r)),
            )
            rng = np.random.default_rng(seed + 1000 * i + j)
            paths = generate_famine_paths(local, n_scenarios, rng)
            best, _ = optimise_static_lambda(paths, local, grid)
            surface[i, j] = best.lam
    return surface


def study_country(
    config: ModelConfig,
    n_scenarios: int = 240,
    grid_size: int = 17,
    seed: int | None = None,
    penalty: float = COVERAGE_PENALTY,
) -> tuple[CountryMetrics, LambdaDecision, list[LambdaDecision]]:
    """Compute the optimal mix and all four metrics for one archetype."""
    rng = np.random.default_rng(config.seed if seed is None else seed)
    grid = lambda_grid(grid_size)
    paths = generate_famine_paths(config, n_scenarios, rng)
    optimal, per_lambda = optimise_static_lambda(paths, config, grid, penalty)
    lam_ev = expected_value_lambda(config, grid, penalty)
    vss, vss_cer = value_of_stochastic_solution(paths, config, optimal, lam_ev, penalty)
    # Fresh streams so metric estimators do not depend on how many uniforms
    # the optimiser consumed inside the famine generator's generator.
    evpi = expected_value_of_perfect_information(
        paths, config, optimal.lam, np.random.default_rng((config.seed if seed is None else seed) + 17), penalty
    )
    earmark_loss = cost_of_earmarking(per_lambda)
    forced = min(per_lambda, key=lambda item: abs(item.lam - 0.5))
    by_lam = {round(item.lam, 6): item for item in per_lambda}
    metrics = CountryMetrics(
        country_key=config.country_key,
        country_name=config.country_name,
        lam_star=optimal.lam,
        order_rule=optimal.rule,
        mean_cer=optimal.mean_cer,
        cvar_cer=optimal.cvar_cer,
        objective=optimal.objective,
        mean_coverage=optimal.mean_coverage,
        chance_satisfied=optimal.chance_satisfied,
        vss=vss,
        vss_mean_cer=vss_cer,
        diversification=value_of_diversification(per_lambda),
        evpi=evpi["evpi"],
        evpi_mean_cer=evpi["evpi_mean_cer"],
        evpi_cvar=evpi["evpi_cvar"],
        earmarking_cost=earmark_loss,
        earmarking_cer=forced.mean_cer - optimal.mean_cer,
        lam_ev=lam_ev,
        pure_rutf_objective=by_lam[1.0].objective,
        pure_csb_objective=by_lam[0.0].objective,
        mean_cer_tau0=evpi["mean_cer_tau0"],
        mean_cer_perfect=evpi["mean_cer_perfect"],
        cvar_tau0=evpi["cvar_tau0"],
        cvar_perfect=evpi["cvar_perfect"],
    )
    return metrics, optimal, per_lambda


def pure_and_optimal_cers(
    paths,
    config: ModelConfig,
    lam_star: float,
    rule: str,
) -> dict[str, NDArray[np.float64]]:
    """CER samples for pure RUTF, pure CSB+, and the optimal mix."""
    return {
        "pure_rutf": simulate_static(paths, config, 1.0, rule).cer,
        "pure_csb": simulate_static(paths, config, 0.0, rule).cer,
        "optimal_mixed": simulate_static(paths, config, lam_star, rule).cer,
    }
