"""Calibrated country archetypes for the five empirical use cases.

Each factory returns a :class:`~src.config.ModelConfig` whose lead times,
seasonal caseload, water penalty, spoilage, disruption, and airlift premium
match the specification. Shared clinical defaults are the Watkins & Mock
(May 2025) catalogue values: :math:`\\rho_R = 0.85`,
:math:`\\rho_C = 0.68 - \\text{water penalty}`, :math:`\\psi = 0.85`,
holding costs :math:`(h_R, h_C) = (1.50, 0.85)`, and baseline spoilage
:math:`(\\delta_R, \\delta_C) = (0.015, 0.035)` where a country does not
override them.

The RUTF-indicated share ``sam_share`` stratifies caseload into SAM protocol
(RUTF, with substitution penalty :math:`\\psi` if CSB+ is issued instead) and
MAM / supplementary feeding (CSB+ appropriate). It is part of the clinical
portfolio, not a free heuristic blend of forecasts.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from src.config import (
    REGIME_NAMES,
    BudgetSpec,
    CommodityParams,
    MarkovRegime,
    ModelConfig,
    programme_budget,
)

COUNTRY_KEYS: tuple[str, ...] = (
    "south_sudan",
    "yemen",
    "ne_nigeria",
    "haiti",
    "philippines",
)

Transition = tuple[tuple[float, float, float], ...]


def _seasonal(base_caseload: float, shape: list[float]) -> tuple[float, ...]:
    """Scale a monthly shape so its mean equals ``base_caseload``."""
    weights = np.asarray(shape, dtype=np.float64)
    if weights.size != 12 or np.any(weights <= 0):
        raise ValueError("Seasonal shape must contain 12 positive months.")
    scaled = weights / weights.mean() * base_caseload
    return tuple(float(value) for value in scaled)


def _rutf(**overrides: float | int | str) -> CommodityParams:
    params: dict[str, float | int | str] = {
        "code": "R",
        "name": "RUTF",
        "unit_cost_mean": 55.0,
        "unit_cost_std": 6.0,
        "efficacy": 0.85,
        "holding_cost": 1.50,
        "spoilage_rate": 0.015,
        "lead_time_mean": 2.0,
        "lead_time_std": 0.8,
        "emergency_lead_time": 1,
        "emergency_premium": 1.45,
        "disruption_prob": 0.12,
    }
    params.update(overrides)
    return CommodityParams(**params)  # type: ignore[arg-type]


def _csb(**overrides: float | int | str) -> CommodityParams:
    params: dict[str, float | int | str] = {
        "code": "C",
        "name": "CSB+",
        "unit_cost_mean": 18.50,
        "unit_cost_std": 3.0,
        "efficacy": 0.68,
        "holding_cost": 0.85,
        "spoilage_rate": 0.035,
        "lead_time_mean": 1.0,
        "lead_time_std": 0.4,
        "emergency_lead_time": 0,
        "emergency_premium": 1.25,
        "disruption_prob": 0.10,
    }
    params.update(overrides)
    return CommodityParams(**params)  # type: ignore[arg-type]


def _regime(
    transition: Transition,
    *,
    demand: tuple[float, float, float] = (1.00, 1.40, 1.25),
    cost: tuple[tuple[float, float], ...] = (
        (1.00, 1.00),
        (1.12, 1.20),
        (1.38, 1.18),
    ),
    lead: tuple[tuple[float, float], ...] = (
        (1.00, 1.00),
        (1.20, 1.10),
        (1.75, 1.40),
    ),
    disruption: tuple[tuple[float, float], ...] = (
        (0.40, 0.45),
        (1.00, 1.20),
        (1.60, 1.25),
    ),
    stress: tuple[float, float, float] = (0.00, 0.08, 0.14),
) -> MarkovRegime:
    return MarkovRegime(
        transition=transition,
        demand_multiplier=demand,
        cost_multiplier=cost,
        lead_multiplier=lead,
        disruption_multiplier=disruption,
        efficacy_stress=stress,
        names=REGIME_NAMES,
    )


def _config(
    *,
    key: str,
    name: str,
    hazard: str,
    tension: str,
    rutf: CommodityParams,
    csb: CommodityParams,
    regime: MarkovRegime,
    shape: list[float],
    base_caseload: float,
    sam_share: float,
    water_penalty: float,
    cv_demand: float,
    metadata: dict[str, str],
    budget_factor: float = 1.35,
) -> ModelConfig:
    seasonal = _seasonal(base_caseload, shape)
    mean_caseload = float(np.mean(seasonal))
    budget = BudgetSpec(
        total=programme_budget(mean_caseload, 12, budget_factor),
        mode="unified",
        earmark_rutf_share=sam_share,
    )
    return ModelConfig(
        country_key=key,
        country_name=name,
        hazard_profile=hazard,
        strategic_tension=tension,
        rutf=rutf,
        csb=csb,
        regime=regime,
        budget=budget,
        seasonal_demand=seasonal,
        sam_share=sam_share,
        water_penalty=water_penalty,
        cv_demand=cv_demand,
        budget_factor=budget_factor,
        metadata=metadata,
    )


def south_sudan() -> ModelConfig:
    """Landlocked seasonal flooding with extreme logistics friction.

    High inland freight and airlift premia favour pre-positioned CSB+, while
    flood spoilage and contaminated surface water penalise CSB+ efficacy.
    """
    return _config(
        key="south_sudan",
        name="South Sudan",
        hazard=(
            "Severe bimodal dryland and flooding peaks. More than 60% of roads "
            "are impassable in the rainy season (months 5-9)."
        ),
        tension=(
            "High airlift costs favour pre-positioned CSB+, but flood spoilage "
            "and waterborne diarrhoea penalise CSB+ efficacy."
        ),
        rutf=_rutf(
            unit_cost_mean=68.0,
            unit_cost_std=8.0,
            spoilage_rate=0.020,
            lead_time_mean=3.0,
            lead_time_std=1.0,
            emergency_premium=1.85,
            disruption_prob=0.28,
        ),
        csb=_csb(
            unit_cost_mean=21.0,
            unit_cost_std=3.5,
            spoilage_rate=0.060,
            lead_time_mean=1.8,
            lead_time_std=0.7,
            emergency_premium=1.35,
            disruption_prob=0.18,
        ),
        regime=_regime(
            (
                (0.78, 0.16, 0.06),
                (0.22, 0.68, 0.10),
                (0.30, 0.25, 0.45),
            ),
            demand=(0.90, 1.55, 1.30),
            stress=(0.00, 0.10, 0.16),
            lead=(
                (1.00, 1.00),
                (1.45, 1.25),
                (1.80, 1.50),
            ),
        ),
        shape=[0.75, 0.70, 0.80, 1.05, 1.45, 1.70, 1.65, 1.50, 1.30, 0.95, 0.80, 0.75],
        base_caseload=800.0,
        sam_share=0.40,
        water_penalty=0.12,
        cv_demand=0.28,
        metadata={
            "airlift_premium_rutf": "1.85",
            "rutf_delivered_cost": "68",
            "lead_time_rutf_months": "3.0",
            "disruption_rutf": "0.28",
            "spoilage_csb": "0.06",
            "water_penalty": "0.12",
        },
    )


def yemen() -> ModelConfig:
    """Conflict port blockade with severe fuel and water scarcity.

    CSB+ needs cooking fuel and clean water, both scarce, so RUTF remains
    clinically essential even though blockade risk fattens RUTF stockout tails.
    """
    return _config(
        key="yemen",
        name="Yemen",
        hazard=(
            "Protracted conflict with maritime import bottlenecks at Hodeidah "
            "and Aden and acute household cooking-fuel and water shortages."
        ),
        tension=(
            "CSB+ requires cooking fuel and clean water, making RUTF clinically "
            "essential despite blockade-driven stockout tails."
        ),
        rutf=_rutf(
            unit_cost_mean=55.0,
            unit_cost_std=7.0,
            lead_time_mean=2.6,
            lead_time_std=1.1,
            emergency_premium=1.70,
            disruption_prob=0.35,
        ),
        csb=_csb(
            unit_cost_mean=22.0,
            unit_cost_std=4.0,
            spoilage_rate=0.045,
            lead_time_mean=1.6,
            lead_time_std=0.7,
            emergency_premium=1.40,
            disruption_prob=0.22,
        ),
        regime=_regime(
            (
                (0.70, 0.08, 0.22),
                (0.18, 0.52, 0.30),
                (0.08, 0.07, 0.85),
            ),
            demand=(0.95, 1.25, 1.35),
            cost=(
                (1.00, 1.00),
                (1.15, 1.22),
                (1.55, 1.30),
            ),
            disruption=(
                (0.35, 0.40),
                (1.05, 1.15),
                (1.70, 1.45),
            ),
            stress=(0.02, 0.12, 0.24),
        ),
        shape=[1.15, 1.20, 1.10, 1.00, 0.90, 0.88, 0.92, 0.98, 1.05, 1.12, 1.22, 1.18],
        base_caseload=1000.0,
        sam_share=0.56,
        water_penalty=0.15,
        cv_demand=0.40,
        metadata={
            "disruption_rutf": "0.35",
            "disruption_csb": "0.22",
            "water_penalty": "0.15",
            "cv_demand": "0.40",
            "rho_c": "0.53",
        },
    )


def ne_nigeria() -> ModelConfig:
    """Bimodal Sahelian peaks with local RUTF manufacturing.

    Shorter lead times and a lower delivered RUTF cost shift the frontier
    toward RUTF. Early-warning skill is most valuable for timing pre-lean
    season scale-up.
    """
    return _config(
        key="ne_nigeria",
        name="Northeast Nigeria",
        hazard=(
            "Bimodal Sahelian wasting peaks in Borno and Yobe, insurgency access "
            "constraints, and local or regional RUTF manufacturing capacity."
        ),
        tension=(
            "Local RUTF production shifts the frontier toward RUTF, so EWS "
            "precision is critical for timing pre-lean-season scale-ups."
        ),
        rutf=_rutf(
            unit_cost_mean=49.0,
            unit_cost_std=5.0,
            lead_time_mean=1.2,
            lead_time_std=0.45,
            emergency_premium=1.30,
            disruption_prob=0.14,
        ),
        csb=_csb(
            unit_cost_mean=17.50,
            unit_cost_std=2.5,
            spoilage_rate=0.030,
            lead_time_mean=0.8,
            lead_time_std=0.30,
            emergency_premium=1.18,
            disruption_prob=0.10,
        ),
        regime=_regime(
            (
                (0.75, 0.18, 0.07),
                (0.28, 0.60, 0.12),
                (0.22, 0.18, 0.60),
            ),
            demand=(0.85, 1.70, 1.30),
            stress=(0.00, 0.07, 0.12),
        ),
        shape=[0.70, 0.85, 1.20, 0.95, 0.80, 1.35, 1.75, 1.60, 1.10, 0.75, 0.65, 0.70],
        base_caseload=1200.0,
        sam_share=0.46,
        water_penalty=0.07,
        cv_demand=0.32,
        metadata={
            "lead_time_rutf_months": "1.2",
            "rutf_delivered_cost": "49",
            "disruption_rutf": "0.14",
            "water_penalty": "0.07",
        },
    )


def haiti() -> ModelConfig:
    """Urban gang blockades, compounding shocks, and high diversion.

    Pre-positioning large inventories invites looting, so rolling-horizon
    policies and precise early-warning signals are unusually valuable.
    """
    return _config(
        key="haiti",
        name="Haiti",
        hazard=(
            "Acute urban insecurity with port and road blockades, high cargo "
            "diversion, and compounding hurricane and cholera shocks."
        ),
        tension=(
            "Pre-positioning invites looting and spoilage, so agile rolling-horizon "
            "policies and high-precision EWS signals are exceptionally valuable."
        ),
        rutf=_rutf(
            unit_cost_mean=58.0,
            unit_cost_std=7.0,
            spoilage_rate=0.040,
            lead_time_mean=2.0,
            lead_time_std=1.2,
            emergency_premium=1.60,
            disruption_prob=0.34,
        ),
        csb=_csb(
            spoilage_rate=0.050,
            lead_time_mean=1.2,
            lead_time_std=0.8,
            emergency_premium=1.32,
            disruption_prob=0.24,
        ),
        regime=_regime(
            (
                (0.62, 0.22, 0.16),
                (0.35, 0.45, 0.20),
                (0.30, 0.22, 0.48),
            ),
            demand=(0.90, 1.65, 1.45),
            stress=(0.00, 0.12, 0.18),
            disruption=(
                (0.50, 0.55),
                (1.15, 1.25),
                (1.55, 1.40),
            ),
        ),
        shape=[0.85, 0.80, 0.85, 0.90, 0.95, 1.00, 1.15, 1.55, 1.85, 1.40, 1.00, 0.90],
        base_caseload=650.0,
        sam_share=0.36,
        water_penalty=0.14,
        cv_demand=0.36,
        metadata={
            "spoilage_rutf": "0.04",
            "spoilage_csb": "0.05",
            "lead_time_std_rutf": "1.2",
            "lead_time_std_csb": "0.8",
            "water_penalty": "0.14",
        },
    )


def philippines() -> ModelConfig:
    """Rapid-onset typhoon shocks with strong domestic supply.

    Lean pipelines are cheap to run, and meteorological early warning is more
    valuable than a static buffer because lead times are short enough to act.
    Typhoon months are scaled by 2.2 relative to a quiet-month weight of 1.
    """
    return _config(
        key="philippines",
        name="Philippines (BARMM)",
        hazard=(
            "Short-duration spikes from super-typhoons and conflict displacement "
            "in BARMM, with strong domestic food manufacturing and ports."
        ),
        tension=(
            "Low baseline friction favours lean inventories, so the value of "
            "typhoon early warning dominates static buffer stocking."
        ),
        rutf=_rutf(
            unit_cost_mean=55.0,
            unit_cost_std=4.5,
            spoilage_rate=0.010,
            lead_time_mean=0.8,
            lead_time_std=0.30,
            emergency_premium=1.25,
            disruption_prob=0.06,
        ),
        csb=_csb(
            unit_cost_mean=16.50,
            unit_cost_std=2.0,
            spoilage_rate=0.020,
            lead_time_mean=0.5,
            lead_time_std=0.20,
            emergency_premium=1.12,
            disruption_prob=0.04,
        ),
        regime=_regime(
            (
                (0.84, 0.12, 0.04),
                (0.55, 0.40, 0.05),
                (0.40, 0.20, 0.40),
            ),
            demand=(0.95, 1.35, 1.20),
            cost=(
                (1.00, 1.00),
                (1.08, 1.10),
                (1.20, 1.12),
            ),
            lead=(
                (1.00, 1.00),
                (1.15, 1.08),
                (1.40, 1.20),
            ),
            disruption=(
                (0.50, 0.50),
                (1.00, 1.10),
                (1.40, 1.20),
            ),
            stress=(0.00, 0.03, 0.06),
        ),
        # Quiet months near 1.0; typhoon months 7, 9, and 11 at 2.2.
        shape=[1.00, 0.95, 1.00, 1.05, 1.10, 1.20, 2.20, 1.15, 2.20, 1.20, 2.20, 1.05],
        base_caseload=450.0,
        sam_share=0.24,
        water_penalty=0.04,
        cv_demand=0.45,
        metadata={
            "lead_time_rutf_months": "0.8",
            "lead_time_csb_months": "0.5",
            "disruption_rutf": "0.06",
            "disruption_csb": "0.04",
            "water_penalty": "0.04",
            "typhoon_spike": "2.2",
        },
    )


_FACTORIES: dict[str, Callable[[], ModelConfig]] = {
    "south_sudan": south_sudan,
    "yemen": yemen,
    "ne_nigeria": ne_nigeria,
    "haiti": haiti,
    "philippines": philippines,
}


def load_country(key: str) -> ModelConfig:
    """Return the calibrated configuration for ``key``."""
    try:
        return _FACTORIES[key]()
    except KeyError as exc:
        known = ", ".join(COUNTRY_KEYS)
        raise KeyError(f"Unknown country '{key}'. Expected one of: {known}.") from exc


def all_countries() -> dict[str, ModelConfig]:
    """Return all five archetypes in specification order."""
    return {key: load_country(key) for key in COUNTRY_KEYS}
