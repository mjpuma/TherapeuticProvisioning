"""Stochastic dominance, CVaR, and the coverage chance constraint."""

from __future__ import annotations

import numpy as np
import pytest

from src.risk_dominance import (
    chance_constraint_holds,
    coverage_probability,
    cvar,
    fosd,
    fosd_lower_better,
    mean_cvar_objective,
    ssd,
    ssd_lower_better,
)


def test_fosd_prefers_the_larger_constant() -> None:
    larger = np.array([5.0, 5.0, 5.0, 5.0])
    smaller = np.array([3.0, 3.0, 3.0, 3.0])
    assert fosd(larger, smaller)
    assert not fosd(smaller, larger)


def test_fosd_rejects_crossing_distributions() -> None:
    left = np.array([0.0, 3.0])
    right = np.array([1.0, 2.0])
    assert not fosd(left, right)
    assert not fosd(right, left)


def test_ssd_prefers_a_sure_outcome_to_a_mean_preserving_spread() -> None:
    sure = np.array([0.0, 0.0, 0.0, 0.0])
    spread = np.array([-1.0, 1.0, -1.0, 1.0])
    assert ssd(sure, spread)
    assert not fosd(sure, spread)
    assert not ssd(spread, sure)


def test_lower_better_dominance_flips_the_cost_order() -> None:
    cheap = np.array([2.0, 2.0, 2.5, 3.0])
    dear = np.array([4.0, 4.0, 5.0, 6.0])
    assert fosd_lower_better(cheap, dear)
    assert ssd_lower_better(cheap, dear)
    assert not fosd_lower_better(dear, cheap)


def test_cvar_is_the_mean_of_the_upper_tail() -> None:
    sample = np.arange(1, 11, dtype=float)
    alpha = 0.8
    threshold = float(np.quantile(sample, alpha))
    expected = float(sample[sample >= threshold - 1e-9].mean())
    assert cvar(sample, alpha) == pytest.approx(expected)
    assert cvar(sample, alpha) > float(sample.mean())


def test_mean_cvar_interpolates_the_two_moments() -> None:
    sample = np.array([1.0, 2.0, 3.0, 10.0])
    assert mean_cvar_objective(sample, beta=0.0, alpha=0.75) == pytest.approx(float(sample.mean()))
    assert mean_cvar_objective(sample, beta=1.0, alpha=0.75) == pytest.approx(cvar(sample, 0.75))


def test_chance_constraint_accepts_and_rejects() -> None:
    safe = np.array([0.9, 0.95, 0.8, 0.99, 0.4])
    assert chance_constraint_holds(safe, kappa=0.7, epsilon=0.25)
    assert coverage_probability(safe, 0.7) == pytest.approx(0.8)
    risky = np.array([0.2, 0.3, 0.4, 0.95])
    assert not chance_constraint_holds(risky, kappa=0.8, epsilon=0.2)


def test_invalid_levels_are_rejected() -> None:
    with pytest.raises(ValueError):
        cvar(np.array([1.0]), alpha=1.0)
    with pytest.raises(ValueError):
        mean_cvar_objective(np.array([1.0]), beta=1.5, alpha=0.9)
    with pytest.raises(ValueError):
        chance_constraint_holds(np.array([1.0]), kappa=0.5, epsilon=1.0)
