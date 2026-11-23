"""Empirical parameters, budget modes, and the three-state famine regime.

Notation follows the specification. Commodities are indexed by
:math:`k \\in \\{R, C\\}` (RUTF, CSB+). The programme chooses an RUTF
procurement share :math:`\\lambda \\in [0, 1]`. Caseload is :math:`D_t`,
delivered unit costs are :math:`c_{k,t}`, and the unified horizon budget is
:math:`B_{\\mathrm{total}}`.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

RUTF: int = 0
CSB: int = 1
N_COMMODITIES: int = 2
N_REGIMES: int = 3

BudgetMode = Literal["unified", "earmarked"]

# Comparable donor envelope per child-month, from the Watkins & Mock (May 2025)
# baseline catalogue: a 50/50 mix of global RUTF ($55) and CSB+ ($18.50).
DONOR_REFERENCE_UNIT_COST: float = 0.5 * 55.0 + 0.5 * 18.50

REGIME_NORMAL: int = 0
REGIME_DROUGHT: int = 1
REGIME_CONFLICT: int = 2
REGIME_NAMES: tuple[str, str, str] = ("Normal", "Drought", "Conflict/Blockade")


def _as_transition(matrix: tuple[tuple[float, float, float], ...]) -> NDArray[np.float64]:
    """Validate a 3-by-3 row-stochastic Markov matrix."""
    transition = np.asarray(matrix, dtype=np.float64)
    if transition.shape != (N_REGIMES, N_REGIMES):
        raise ValueError(f"Regime transition must have shape {(3, 3)}, got {transition.shape}.")
    if np.any(transition < -1e-12):
        raise ValueError("Regime transition probabilities must be non-negative.")
    row_sums = transition.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-9):
        raise ValueError(f"Regime transition rows must sum to 1, got {row_sums}.")
    return transition


@dataclass(frozen=True)
class CommodityParams:
    """Delivered-course parameters for one therapeutic commodity.

    Attributes
    ----------
    code :
        ``"R"`` for RUTF or ``"C"`` for CSB+.
    name :
        Display name.
    unit_cost_mean, unit_cost_std :
        Mean and standard deviation of the delivered cost per completed
        treatment course, :math:`c_k`.
    efficacy :
        Clinical recovery probability :math:`\\rho_k` before the household
        water penalty (the penalty is applied to CSB+ only).
    holding_cost :
        Monthly holding cost :math:`h_k` per course.
    spoilage_rate :
        Monthly spoilage, theft, and aflatoxin loss :math:`\\delta_k`.
    lead_time_mean, lead_time_std :
        Regular-order lead time :math:`L_k` in months.
    emergency_lead_time :
        Emergency recourse lag :math:`L_k^{\\mathrm{emerg}}` in whole months.
    emergency_premium :
        Multiplier :math:`e_k` on delivered cost for emergency procurement.
    disruption_prob :
        Baseline disruption probability :math:`\\pi_k`.
    """

    code: str
    name: str
    unit_cost_mean: float
    unit_cost_std: float
    efficacy: float
    holding_cost: float
    spoilage_rate: float
    lead_time_mean: float
    lead_time_std: float
    emergency_lead_time: int
    emergency_premium: float
    disruption_prob: float

    def __post_init__(self) -> None:
        if self.unit_cost_mean <= 0:
            raise ValueError("unit_cost_mean must be positive.")
        if self.unit_cost_std < 0:
            raise ValueError("unit_cost_std must be non-negative.")
        if not 0 < self.efficacy <= 1:
            raise ValueError("efficacy must lie in (0, 1].")
        if not 0 <= self.spoilage_rate < 1:
            raise ValueError("spoilage_rate must lie in [0, 1).")
        if self.lead_time_mean < 0 or self.emergency_lead_time < 0:
            raise ValueError("Lead times must be non-negative.")
        if self.emergency_premium < 1:
            raise ValueError("emergency_premium must be at least 1.")
        if not 0 <= self.disruption_prob < 1:
            raise ValueError("disruption_prob must lie in [0, 1).")


@dataclass(frozen=True)
class MarkovRegime:
    """Three-state famine regime driving joint tail risk.

    States are ordered ``(Normal, Drought, Conflict/Blockade)``. Drought is
    the climate-shock state: seasonal flooding in South Sudan, the Sahelian
    lean season in Northeast Nigeria, hurricanes in Haiti, and typhoons in
    the Philippines. All multipliers have shape ``(3,)`` or ``(3, 2)`` with
    the last axis ordered ``(RUTF, CSB+)``.
    """

    transition: tuple[tuple[float, float, float], ...]
    demand_multiplier: tuple[float, float, float]
    cost_multiplier: tuple[tuple[float, float], ...]
    lead_multiplier: tuple[tuple[float, float], ...]
    disruption_multiplier: tuple[tuple[float, float], ...]
    efficacy_stress: tuple[float, float, float]
    names: tuple[str, str, str] = REGIME_NAMES

    def transition_matrix(self) -> NDArray[np.float64]:
        """Return the row-stochastic matrix :math:`P`."""
        return _as_transition(self.transition)

    def demand_multiplier_array(self) -> NDArray[np.float64]:
        return np.asarray(self.demand_multiplier, dtype=np.float64)

    def cost_multiplier_array(self) -> NDArray[np.float64]:
        return np.asarray(self.cost_multiplier, dtype=np.float64)

    def lead_multiplier_array(self) -> NDArray[np.float64]:
        return np.asarray(self.lead_multiplier, dtype=np.float64)

    def disruption_multiplier_array(self) -> NDArray[np.float64]:
        return np.asarray(self.disruption_multiplier, dtype=np.float64)

    def efficacy_stress_array(self) -> NDArray[np.float64]:
        return np.asarray(self.efficacy_stress, dtype=np.float64)


@dataclass(frozen=True)
class BudgetSpec:
    """Horizon programme budget and donor flexibility.

    ``unified`` pools stage-1 procurement and stage-2 emergency spend under
    one constraint

    .. math::

        \\sum_{t=1}^{T}\\sum_{k} c_{k,t} x_{k,t}
        + \\sum_{t=1}^{T}\\sum_{k} e_k c_{k,t} y_{k,t}
        \\le B_{\\mathrm{total}}.

    ``earmarked`` splits :math:`B_{\\mathrm{total}}` into silos
    :math:`\\lambda^{e} B_{\\mathrm{total}}` for RUTF and
    :math:`(1-\\lambda^{e}) B_{\\mathrm{total}}` for CSB+.
    """

    total: float
    mode: BudgetMode = "unified"
    earmark_rutf_share: float = 0.5

    def __post_init__(self) -> None:
        if self.total <= 0:
            raise ValueError("Budget total must be positive.")
        if self.mode not in ("unified", "earmarked"):
            raise ValueError("Budget mode must be 'unified' or 'earmarked'.")
        if not 0 <= self.earmark_rutf_share <= 1:
            raise ValueError("earmark_rutf_share must lie in [0, 1].")


@dataclass(frozen=True)
class ModelConfig:
    """Full empirical configuration for one country archetype.

    Attributes
    ----------
    sam_share :
        Share of :math:`D_t` that is RUTF-indicated (SAM protocol). Children
        in this group recover with probability :math:`\\rho_R` on RUTF and
        :math:`\\psi \\rho_C` when CSB+ is substituted. The complementary
        share is CSB-appropriate (MAM / supplementary).
    beta :
        Risk aversion :math:`\\beta \\in [0, 1]` in the mean-CVaR objective.
    alpha :
        CVaR tail level :math:`\\alpha` (0.90 is the upper decile).
    kappa, epsilon :
        Coverage chance constraint
        :math:`\\Pr(\\Gamma \\ge \\kappa) \\ge 1 - \\epsilon`.
    tau :
        Operational EWS precision used by the rolling-horizon policy.
    cv_demand :
        Prior coefficient of variation of caseload, state by state.
    recovery_value :
        Social value :math:`\\chi` of one expected recovery, in dollars. The
        planning loss per child is operational cost per child plus
        :math:`\\chi` times the probability the child does not recover.
    """

    country_key: str
    country_name: str
    hazard_profile: str
    strategic_tension: str
    rutf: CommodityParams
    csb: CommodityParams
    regime: MarkovRegime
    budget: BudgetSpec
    seasonal_demand: tuple[float, ...]
    sam_share: float
    water_penalty: float
    psi: float = 0.85
    beta: float = 0.50
    alpha: float = 0.90
    kappa: float = 0.50
    epsilon: float = 0.25
    tau: float = 2.0
    cv_demand: float = 0.30
    horizon: int = 12
    seed: int = 20250520
    budget_factor: float = 1.35
    donor_unit_cost: float = DONOR_REFERENCE_UNIT_COST
    recovery_value: float = 130.0
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.seasonal_demand) != self.horizon:
            raise ValueError("seasonal_demand must have one entry per month.")
        if np.any(np.asarray(self.seasonal_demand) <= 0):
            raise ValueError("seasonal_demand must be positive.")
        if not 0.0 < self.sam_share <= 1.0:
            raise ValueError("sam_share must lie in (0, 1].")
        if not 0 <= self.water_penalty < self.csb.efficacy:
            raise ValueError("water_penalty must be in [0, CSB efficacy).")
        if not 0 < self.psi <= 1:
            raise ValueError("psi must lie in (0, 1].")
        if not 0 <= self.beta <= 1:
            raise ValueError("beta must lie in [0, 1].")
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must lie in (0, 1).")
        if not 0 < self.kappa <= 1:
            raise ValueError("kappa must lie in (0, 1].")
        if not 0 <= self.epsilon < 1:
            raise ValueError("epsilon must lie in [0, 1).")
        if self.tau < 0:
            raise ValueError("tau must be non-negative.")
        if self.cv_demand <= 0:
            raise ValueError("cv_demand must be positive.")
        if self.recovery_value <= 0:
            raise ValueError("recovery_value must be positive.")
        # Touch the transition validator once at construction.
        self.regime.transition_matrix()

    @property
    def seasonal_array(self) -> NDArray[np.float64]:
        """Monthly prior mean caseload :math:`\\mathbb{E}[D_t \\mid \\text{Normal}]`."""
        return np.asarray(self.seasonal_demand, dtype=np.float64)

    @property
    def commodities(self) -> tuple[CommodityParams, CommodityParams]:
        return (self.rutf, self.csb)

    @property
    def rho_r(self) -> float:
        """RUTF recovery probability :math:`\\rho_R`."""
        return float(self.rutf.efficacy)

    @property
    def rho_c(self) -> float:
        """CSB+ recovery probability after the water penalty, :math:`\\rho_C`."""
        return float(self.csb.efficacy - self.water_penalty)

    @property
    def service_level(self) -> float:
        """Newsvendor service level implied by risk aversion :math:`\\beta`."""
        return float(np.clip(0.50 + 0.40 * self.beta, 0.50, 0.95))

    @property
    def emergency_reserve_fraction(self) -> float:
        """Share of :math:`B_{\\mathrm{total}}` withheld from stage-1 orders.

        Risk-averse programmes keep a larger cash reserve for emergency
        recourse. The point-forecast planner, which does not anticipate
        shortages, withholds less.
        """
        return float(0.08 + 0.10 * self.beta)

    def planned_lead(self, commodity: int) -> int:
        """Planning lead time in whole months, rounded half to even."""
        mean = self.commodities[commodity].lead_time_mean
        return int(np.clip(np.rint(mean), 0, self.horizon))

    def with_updates(self, **changes: object) -> ModelConfig:
        """Return a copy with selected fields replaced."""
        return replace(self, **changes)

    def with_budget(
        self,
        *,
        mode: BudgetMode | None = None,
        total: float | None = None,
        earmark_rutf_share: float | None = None,
    ) -> ModelConfig:
        """Return a copy with a modified budget specification."""
        budget = replace(
            self.budget,
            mode=self.budget.mode if mode is None else mode,
            total=self.budget.total if total is None else total,
            earmark_rutf_share=(
                self.budget.earmark_rutf_share
                if earmark_rutf_share is None
                else earmark_rutf_share
            ),
        )
        return replace(self, budget=budget)


def programme_budget(mean_monthly_caseload: float, horizon: int, budget_factor: float) -> float:
    """Dollar envelope :math:`B_{\\mathrm{total}}` for a comparable donor allocation.

    Every archetype receives ``budget_factor`` times the global 50/50 catalogue
    cost of treating the prior mean caseload. Local delivered prices then
    determine how many courses that envelope buys.
    """
    if mean_monthly_caseload <= 0 or horizon <= 0 or budget_factor <= 0:
        raise ValueError("Budget inputs must be positive.")
    return float(budget_factor * horizon * mean_monthly_caseload * DONOR_REFERENCE_UNIT_COST)
