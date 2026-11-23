"""Correlated Monte Carlo famine trajectories.

A three-state Markov regime :math:`s_t` shifts caseload :math:`D_t`, delivered
costs :math:`c_{k,t}`, lead times :math:`L_k`, and disruption shocks
:math:`\\pi_k` together. Idiosyncratic log-normal noise remains, but the shared
regime produces the joint tail: drought and conflict raise need, prices, delays,
and pipeline losses in the same months.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.bayesian_ews import lognormal_prior_params
from src.config import N_COMMODITIES, N_REGIMES, ModelConfig

MAX_LEAD: int = 8


@dataclass(frozen=True)
class FaminePaths:
    """One Monte Carlo panel of correlated famine trajectories.

    Arrays use scenario on axis 0 and month on axis 1. Commodity axes are
    ordered ``(RUTF, CSB+)``.
    """

    demand: NDArray[np.float64]
    unit_cost: NDArray[np.float64]
    lead_time: NDArray[np.int64]
    disruption: NDArray[np.float64]
    regime: NDArray[np.int64]
    seasonal_mean: NDArray[np.float64]
    log_demand_mu0: NDArray[np.float64]
    log_demand_sigma0: float

    @property
    def n_scenarios(self) -> int:
        return int(self.demand.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.demand.shape[1])


def stationary_distribution(transition: NDArray[np.float64]) -> NDArray[np.float64]:
    """Solve :math:`\\pi^\\top = \\pi^\\top P` for the unique stationary row vector."""
    dimension = transition.shape[0]
    system = np.eye(dimension) - transition.T
    system[-1, :] = 1.0
    rhs = np.zeros(dimension)
    rhs[-1] = 1.0
    try:
        distribution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        distribution = np.full(dimension, 1.0 / dimension)
    distribution = np.clip(distribution, 0.0, None)
    total = distribution.sum()
    if total <= 0:
        return np.full(dimension, 1.0 / dimension)
    return distribution / total


def simulate_regimes(
    transition: NDArray[np.float64],
    n_scenarios: int,
    horizon: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Vectorised Markov chain with the stationary distribution as :math:`s_0`."""
    if transition.shape != (N_REGIMES, N_REGIMES):
        raise ValueError("Transition matrix must be 3 by 3.")
    initial = stationary_distribution(transition)
    regimes = np.empty((n_scenarios, horizon), dtype=np.int64)
    regimes[:, 0] = rng.choice(N_REGIMES, size=n_scenarios, p=initial)
    cumulative = np.cumsum(transition, axis=1)
    for month in range(1, horizon):
        draws = rng.random(n_scenarios)
        thresholds = cumulative[regimes[:, month - 1]]
        regimes[:, month] = np.minimum((draws[:, None] > thresholds).sum(axis=1), N_REGIMES - 1)
    return regimes


def _lognormal_draws(
    mean: NDArray[np.float64],
    cv: NDArray[np.float64] | float,
    rng: np.random.Generator,
    common_shock: NDArray[np.float64] | None = None,
    common_weight: float = 0.0,
) -> NDArray[np.float64]:
    """Draw a log-normal array with the requested mean and coefficient of variation."""
    cv_arr = np.asarray(cv, dtype=np.float64)
    sigma2 = np.log1p(np.square(cv_arr))
    sigma = np.sqrt(sigma2)
    mu = np.log(mean) - 0.5 * sigma2
    idiosyncratic = rng.standard_normal(mean.shape)
    if common_shock is not None and common_weight > 0:
        # Keep the marginal variance at sigma^2 while sharing a fraction of shocks.
        weight = float(np.clip(common_weight, 0.0, 1.0))
        z = np.sqrt(weight) * common_shock + np.sqrt(1.0 - weight) * idiosyncratic
    else:
        z = idiosyncratic
    return np.exp(mu + sigma * z)


def generate_famine_paths(
    config: ModelConfig,
    n_scenarios: int,
    rng: np.random.Generator,
) -> FaminePaths:
    """Simulate ``n_scenarios`` correlated famine trajectories of length :math:`T`.

    Parameters
    ----------
    config :
        Country configuration. Regime multipliers, seasonal caseload, cost
        moments, lead times, and disruption probabilities are read from it.
    n_scenarios :
        Monte Carlo sample size.
    rng :
        NumPy random generator. Callers own the seed.

    Returns
    -------
    FaminePaths
        Demand, costs, integer lead times, disruption loss fractions, and
        the latent regime path. Prior log-caseload parameters are the
        seasonal means in the Normal regime, before the realised regime
        multiplier, so the EWS prior is the planner's climatology.
    """
    if n_scenarios <= 0:
        raise ValueError("n_scenarios must be positive.")
    horizon = config.horizon
    seasonal = config.seasonal_array
    regimes = simulate_regimes(config.regime.transition_matrix(), n_scenarios, horizon, rng)

    demand_mult = config.regime.demand_multiplier_array()[regimes]
    cost_mult = config.regime.cost_multiplier_array()[regimes]
    lead_mult = config.regime.lead_multiplier_array()[regimes]
    disruption_mult = config.regime.disruption_multiplier_array()[regimes]

    common = rng.standard_normal((n_scenarios, horizon))
    demand_mean = seasonal[None, :] * demand_mult
    demand = _lognormal_draws(
        demand_mean,
        config.cv_demand,
        rng,
        common_shock=common,
        common_weight=0.35,
    )

    unit_cost = np.empty((n_scenarios, horizon, N_COMMODITIES), dtype=np.float64)
    lead_time = np.empty((n_scenarios, horizon, N_COMMODITIES), dtype=np.int64)
    disruption = np.empty((n_scenarios, horizon, N_COMMODITIES), dtype=np.float64)
    for commodity, params in enumerate(config.commodities):
        cv = params.unit_cost_std / params.unit_cost_mean
        mean_cost = params.unit_cost_mean * cost_mult[:, :, commodity]
        unit_cost[:, :, commodity] = _lognormal_draws(
            mean_cost,
            cv,
            rng,
            common_shock=common,
            common_weight=0.25,
        )
        mean_lead = np.maximum(params.lead_time_mean * lead_mult[:, :, commodity], 1e-6)
        cv_lead = params.lead_time_std / max(params.lead_time_mean, 1e-6)
        raw_lead = _lognormal_draws(mean_lead, max(cv_lead, 1e-3), rng)
        lead_time[:, :, commodity] = np.clip(np.rint(raw_lead), 0, MAX_LEAD).astype(np.int64)
        probability = np.clip(params.disruption_prob * disruption_mult[:, :, commodity], 0.0, 0.90)
        event = rng.random((n_scenarios, horizon)) < probability
        # A disruption destroys part of the regular pipeline. Severity is kept
        # below a total loss so pre-positioned RUTF still reaches children;
        # the residual risk is what the stochastic hedge and the airlift cover.
        disruption[:, :, commodity] = event.astype(np.float64) * 0.45

    mu0, sigma0 = lognormal_prior_params(seasonal, config.cv_demand)
    return FaminePaths(
        demand=demand,
        unit_cost=unit_cost,
        lead_time=lead_time,
        disruption=disruption,
        regime=regimes,
        seasonal_mean=seasonal.copy(),
        log_demand_mu0=np.asarray(mu0, dtype=np.float64),
        log_demand_sigma0=float(sigma0),
    )


def deterministic_paths(config: ModelConfig) -> FaminePaths:
    """Single expected-value scenario used to build the point-forecast plan.

    Demand sits on the seasonal climatology, costs and lead times sit on their
    catalogue means, and disruption is zero. This is the mean-value problem
    whose first-stage decision is re-evaluated on the stochastic panel to
    obtain the expected result of the EV solution.
    """
    horizon = config.horizon
    seasonal = config.seasonal_array
    demand = seasonal[None, :].copy()
    unit_cost = np.empty((1, horizon, N_COMMODITIES), dtype=np.float64)
    lead_time = np.empty((1, horizon, N_COMMODITIES), dtype=np.int64)
    for commodity, params in enumerate(config.commodities):
        unit_cost[0, :, commodity] = params.unit_cost_mean
        lead_time[0, :, commodity] = int(np.clip(np.rint(params.lead_time_mean), 0, MAX_LEAD))
    mu0, sigma0 = lognormal_prior_params(seasonal, config.cv_demand)
    return FaminePaths(
        demand=demand,
        unit_cost=unit_cost,
        lead_time=lead_time,
        disruption=np.zeros((1, horizon, N_COMMODITIES)),
        regime=np.zeros((1, horizon), dtype=np.int64),
        seasonal_mean=seasonal.copy(),
        log_demand_mu0=np.asarray(mu0, dtype=np.float64),
        log_demand_sigma0=float(sigma0),
    )
