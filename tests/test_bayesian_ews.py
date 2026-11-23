"""Conjugate log-normal early-warning updates."""

from __future__ import annotations

import numpy as np
import pytest

from src.bayesian_ews import (
    BayesianEWS,
    lognormal_prior_params,
    posterior_log_demand,
    posterior_predictive_mean,
    posterior_variance,
    sample_signal,
)


def test_tau_zero_returns_the_prior() -> None:
    mu_n, var_n = posterior_log_demand(mu0=1.7, sigma0=0.4, log_signal=3.0, tau=0.0)
    assert mu_n.shape == ()
    assert float(mu_n) == pytest.approx(1.7)
    assert float(var_n) == pytest.approx(0.16)


def test_posterior_matches_precision_weighted_formula() -> None:
    mu0, sigma0, log_s, tau = 2.0, 0.5, 2.4, 4.0
    mu_n, var_n = posterior_log_demand(mu0, sigma0, log_s, tau)
    precision0 = 1.0 / (sigma0**2)
    expected_var = 1.0 / (precision0 + tau)
    expected_mu = expected_var * (precision0 * mu0 + tau * log_s)
    assert float(var_n) == pytest.approx(expected_var)
    assert float(mu_n) == pytest.approx(expected_mu)


def test_perfect_foresight_collapses_to_the_signal() -> None:
    mu_n, var_n = posterior_log_demand(mu0=0.2, sigma0=1.1, log_signal=1.25, tau=np.inf)
    assert float(mu_n) == pytest.approx(1.25)
    assert float(var_n) == pytest.approx(0.0)


def test_large_finite_tau_is_near_perfect_foresight() -> None:
    log_s = 0.4
    mu_n, var_n = posterior_log_demand(mu0=-0.2, sigma0=0.8, log_signal=log_s, tau=1.0e8)
    assert float(var_n) < 1.0e-6
    assert float(mu_n) == pytest.approx(log_s, abs=1.0e-4)


def test_variance_strictly_decreases_in_tau() -> None:
    updater = BayesianEWS(sigma0=0.55)
    taus = np.array([0.0, 1.0, 10.0, 1.0e3, 1.0e6])
    report = updater.verify_posterior_variance_shrinkage(taus)
    assert report["strictly_decreasing"] is True
    variances = np.asarray(report["variance"], dtype=float)
    assert variances[0] == pytest.approx(0.55**2)
    assert variances[-1] < 1.0e-3
    taus = np.array([0.0, 0.2, 1.0, 5.0, 40.0])
    manual = np.array([posterior_variance(0.55, float(tau)) for tau in taus])
    assert np.all(np.diff(manual) < 0.0)


def test_variance_shrinkage_rejects_unsorted_grid() -> None:
    updater = BayesianEWS(sigma0=0.4)
    with pytest.raises(ValueError):
        updater.verify_posterior_variance_shrinkage(np.array([1.0, 0.5]))


def test_lognormal_prior_matches_mean_and_cv() -> None:
    mu, sigma = lognormal_prior_params(mean=800.0, cv=0.35)
    mean = float(np.exp(mu + 0.5 * sigma**2))
    variance = (np.exp(sigma**2) - 1.0) * np.exp(2.0 * mu + sigma**2)
    cv = float(np.sqrt(variance) / mean)
    assert mean == pytest.approx(800.0)
    assert cv == pytest.approx(0.35)


def test_posterior_predictive_mean_is_lognormal() -> None:
    mu_n = np.array([0.1, -0.3])
    var_n = np.array([0.04, 0.25])
    predicted = posterior_predictive_mean(mu_n, var_n)
    assert predicted[0] == pytest.approx(np.exp(0.1 + 0.02))
    assert predicted[1] == pytest.approx(np.exp(-0.3 + 0.125))


def test_sample_signal_noise_shrinks_with_tau() -> None:
    rng = np.random.default_rng(4)
    log_demand = np.zeros(4000)
    noise = rng.standard_normal(4000)
    low = sample_signal(log_demand, tau=0.25, rng=rng, standard_noise=noise)
    high = sample_signal(log_demand, tau=25.0, rng=rng, standard_noise=noise)
    assert float(low.var()) == pytest.approx(1.0 / 0.25, rel=0.05)
    assert float(high.var()) < float(low.var())
    untouched = sample_signal(log_demand, tau=0.0, rng=rng, standard_noise=noise)
    assert np.allclose(untouched, log_demand)
