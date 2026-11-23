"""Stochastic dominance, mean-CVaR, and the coverage chance constraint.

Dominance is the textbook higher-is-better order on the empirical measure.
Cost-effectiveness comparisons pass ``-CER`` so that a lower cost ratio is the
preferred outcome. For equal sample sizes the tests use order statistics:

* :math:`X \\succeq_{\\mathrm{FOSD}} Y` iff :math:`x_{(i)} \\ge y_{(i)}` for every :math:`i`.
* :math:`X \\succeq_{\\mathrm{SSD}} Y` iff :math:`\\sum_{i=1}^{k} x_{(i)} \\ge \\sum_{i=1}^{k} y_{(i)}` for every :math:`k`.

The planning objective is

.. math::

    \\min_{\\lambda}\\ (1-\\beta)\\,\\mathbb{E}[\\mathrm{CER}]
    + \\beta\\,\\mathrm{CVaR}_{\\alpha}[\\mathrm{CER}]
    \\quad\\text{s.t.}\\quad
    \\Pr(\\Gamma \\ge \\kappa) \\ge 1-\\epsilon.

Violations of the chance constraint enter as a linear penalty so the grid
search remains a single scalar comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.config import ModelConfig
from src.recourse_engine import ScenarioOutcomes

COVERAGE_PENALTY: float = 150.0


def empirical_cdf(samples: NDArray[np.float64], grid: NDArray[np.float64]) -> NDArray[np.float64]:
    """Right-continuous empirical CDF evaluated on ``grid``."""
    ordered = np.sort(np.asarray(samples, dtype=np.float64))
    return np.searchsorted(ordered, grid, side="right") / ordered.size


def cvar(samples: NDArray[np.float64], alpha: float) -> float:
    """Upper-tail conditional value at risk of a cost sample.

    :math:`\\mathrm{CVaR}_{\\alpha}` is the mean of outcomes at or above the
    empirical :math:`\\alpha`-quantile. :math:`\\alpha = 0.90` is the mean of
    the worst ten percent of cost-effectiveness ratios.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1).")
    values = np.asarray(samples, dtype=np.float64).ravel()
    if values.size == 0:
        raise ValueError("CVaR requires at least one sample.")
    quantile = float(np.quantile(values, alpha))
    tail = values[values >= quantile - 1e-9]
    if tail.size == 0:
        return float(values.max())
    return float(tail.mean())


def mean_cvar_objective(samples: NDArray[np.float64], beta: float, alpha: float) -> float:
    """Risk-adjusted cost :math:`(1-\\beta)\\mathbb{E}[CER] + \\beta\\mathrm{CVaR}_{\\alpha}`."""
    if not 0 <= beta <= 1:
        raise ValueError("beta must lie in [0, 1].")
    values = np.asarray(samples, dtype=np.float64)
    return float((1.0 - beta) * values.mean() + beta * cvar(values, alpha))


def coverage_probability(coverage: NDArray[np.float64], kappa: float) -> float:
    """Empirical :math:`\\Pr(\\Gamma \\ge \\kappa)`."""
    values = np.asarray(coverage, dtype=np.float64)
    if values.size == 0:
        raise ValueError("coverage sample is empty.")
    return float(np.mean(values >= kappa))


def chance_constraint_holds(coverage: NDArray[np.float64], kappa: float, epsilon: float) -> bool:
    """Return whether :math:`\\Pr(\\Gamma \\ge \\kappa) \\ge 1 - \\epsilon`."""
    if not 0 <= epsilon < 1:
        raise ValueError("epsilon must lie in [0, 1).")
    return coverage_probability(coverage, kappa) + 1e-12 >= 1.0 - epsilon


def penalized_objective(
    outcomes: ScenarioOutcomes,
    config: ModelConfig,
    penalty: float = COVERAGE_PENALTY,
) -> float:
    """Mean-CVaR objective plus a penalty on chance-constraint shortfall."""
    base = mean_cvar_objective(outcomes.cer, config.beta, config.alpha)
    shortfall = max(0.0, (1.0 - config.epsilon) - coverage_probability(outcomes.coverage, config.kappa))
    return float(base + penalty * shortfall)


def fosd(preferred: NDArray[np.float64], other: NDArray[np.float64], tol: float = 1e-8) -> bool:
    """Whether ``preferred`` first-order stochastically dominates ``other``.

    Higher outcomes are better. Samples of equal length are compared on order
    statistics. Unequal lengths are compared on the pooled quantile grid.
    """
    left = np.sort(np.asarray(preferred, dtype=np.float64).ravel())
    right = np.sort(np.asarray(other, dtype=np.float64).ravel())
    if left.size == right.size:
        return bool(np.all(left + tol >= right))
    grid = np.sort(np.unique(np.concatenate([left, right])))
    # F_left(t) <= F_right(t) for every t iff the preferred sample is larger.
    return bool(np.all(empirical_cdf(left, grid) <= empirical_cdf(right, grid) + tol))


def ssd(preferred: NDArray[np.float64], other: NDArray[np.float64], tol: float = 1e-7) -> bool:
    """Whether ``preferred`` second-order stochastically dominates ``other``.

    Higher outcomes are better, and the preferred sample is less risky in the
    increasing-concave order. Equal-length samples use partial sums of
    ascending order statistics. Unequal lengths integrate the empirical CDF.
    """
    left = np.sort(np.asarray(preferred, dtype=np.float64).ravel())
    right = np.sort(np.asarray(other, dtype=np.float64).ravel())
    if left.size == right.size:
        return bool(np.all(np.cumsum(left) + tol >= np.cumsum(right)))
    grid = np.linspace(
        min(left.min(), right.min()),
        max(left.max(), right.max()),
        512,
    )
    # Trapezoidal integral of F. SSD requires the running integral of the
    # preferred CDF to lie weakly below the other's.
    def _integrated(samples: NDArray[np.float64]) -> NDArray[np.float64]:
        cdf = empirical_cdf(samples, grid)
        increments = np.diff(grid, prepend=grid[0])
        return np.cumsum(cdf * increments)

    return bool(np.all(_integrated(left) <= _integrated(right) + tol))


def fosd_lower_better(preferred: NDArray[np.float64], other: NDArray[np.float64], tol: float = 1e-8) -> bool:
    """FOSD for costs: ``preferred`` is smaller than ``other`` in the usual order."""
    return fosd(-np.asarray(preferred, dtype=np.float64), -np.asarray(other, dtype=np.float64), tol=tol)


def ssd_lower_better(preferred: NDArray[np.float64], other: NDArray[np.float64], tol: float = 1e-7) -> bool:
    """SSD for costs: ``preferred`` is a less painful cost distribution."""
    return ssd(-np.asarray(preferred, dtype=np.float64), -np.asarray(other, dtype=np.float64), tol=tol)


@dataclass(frozen=True)
class LambdaDecision:
    """Grid-search result for one RUTF share."""

    lam: float
    rule: str
    objective: float
    mean_cer: float
    cvar_cer: float
    mean_coverage: float
    chance_satisfied: bool
    cer: NDArray[np.float64]
    coverage: NDArray[np.float64]


def summarise_decision(
    lam: float,
    rule: str,
    outcomes: ScenarioOutcomes,
    config: ModelConfig,
    penalty: float = COVERAGE_PENALTY,
) -> LambdaDecision:
    """Pack a simulation into the scalar objective and the retained samples."""
    return LambdaDecision(
        lam=float(lam),
        rule=rule,
        objective=penalized_objective(outcomes, config, penalty),
        mean_cer=float(outcomes.cer.mean()),
        cvar_cer=cvar(outcomes.cer, config.alpha),
        mean_coverage=float(outcomes.coverage.mean()),
        chance_satisfied=chance_constraint_holds(outcomes.coverage, config.kappa, config.epsilon),
        cer=outcomes.cer.copy(),
        coverage=outcomes.coverage.copy(),
    )
