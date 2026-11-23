"""Log-normal conjugate updating for Early Warning System signals.

The agency holds a log-normal prior on caseload,

.. math::

    \\ln D_t \\sim \\mathcal{N}(\\mu_{0,t}, \\sigma_0^2),

and observes a signal with precision :math:`\\tau \\in [0, \\infty)`,

.. math::

    \\ln S_t = \\ln D_t + \\varepsilon_t, \\qquad
    \\varepsilon_t \\sim \\mathcal{N}(0, 1/\\tau).

The posterior of :math:`\\ln D_t` is exactly normal-normal conjugate.
:math:`\\tau = 0` leaves the prior unchanged. As :math:`\\tau \\to \\infty`
the posterior variance collapses and the posterior mean tracks :math:`\\ln S_t`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats


def lognormal_prior_params(mean: float | NDArray[np.float64], cv: float) -> tuple[NDArray[np.float64], float]:
    """Map a positive mean and coefficient of variation to :math:`(\\mu_0, \\sigma_0)`.

    The returned parameters satisfy
    :math:`\\mathbb{E}[D] = \\exp(\\mu_0 + \\sigma_0^2 / 2)` and
    :math:`\\mathrm{CV}(D) = \\mathrm{cv}`.
    """
    if cv <= 0:
        raise ValueError("cv must be positive.")
    mean_arr = np.asarray(mean, dtype=np.float64)
    if np.any(mean_arr <= 0):
        raise ValueError("mean caseload must be positive.")
    sigma2 = float(np.log1p(cv * cv))
    mu = np.log(mean_arr) - 0.5 * sigma2
    return mu, float(np.sqrt(sigma2))


def posterior_log_demand(
    mu0: float | NDArray[np.float64],
    sigma0: float,
    log_signal: float | NDArray[np.float64],
    tau: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact posterior mean and variance of :math:`\\ln D \\mid S`.

    Parameters
    ----------
    mu0, sigma0 :
        Prior parameters of :math:`\\ln D`.
    log_signal :
        Realised :math:`\\ln S`. Ignored when ``tau == 0``.
    tau :
        EWS precision. ``0`` returns the prior. ``np.inf`` returns a
        degenerate posterior at ``log_signal``.

    Returns
    -------
    mu_n, var_n :
        Posterior mean :math:`\\mu_n` and variance :math:`\\sigma_n^2`.
    """
    if tau < 0:
        raise ValueError("tau must be non-negative.")
    if sigma0 <= 0:
        raise ValueError("sigma0 must be positive.")
    mu0_arr = np.asarray(mu0, dtype=np.float64)
    signal = np.asarray(log_signal, dtype=np.float64)
    shape = np.broadcast(mu0_arr, signal).shape
    mu0_b = np.broadcast_to(mu0_arr, shape)
    signal_b = np.broadcast_to(signal, shape)
    var0 = sigma0 * sigma0
    if tau == 0:
        return np.array(mu0_b, dtype=np.float64, copy=True), np.full(shape, var0, dtype=np.float64)
    if np.isinf(tau):
        return np.array(signal_b, dtype=np.float64, copy=True), np.zeros(shape, dtype=np.float64)
    precision0 = 1.0 / var0
    var_n = 1.0 / (precision0 + tau)
    mu_n = var_n * (precision0 * mu0_b + tau * signal_b)
    return np.array(mu_n, dtype=np.float64, copy=True), np.full(shape, var_n, dtype=np.float64)


def posterior_variance(sigma0: float, tau: float) -> float:
    """Posterior variance :math:`\\sigma_n^2(\\tau) = (\\sigma_0^{-2} + \\tau)^{-1}`."""
    if tau < 0:
        raise ValueError("tau must be non-negative.")
    if sigma0 <= 0:
        raise ValueError("sigma0 must be positive.")
    if tau == 0:
        return float(sigma0 * sigma0)
    if np.isinf(tau):
        return 0.0
    return float(1.0 / (1.0 / (sigma0 * sigma0) + tau))


def posterior_predictive_mean(mu_n: NDArray[np.float64], var_n: NDArray[np.float64]) -> NDArray[np.float64]:
    """Mean of the log-normal posterior predictive, :math:`\\exp(\\mu_n + \\sigma_n^2 / 2)`."""
    return np.exp(mu_n + 0.5 * var_n)


def posterior_predictive_ppf(
    mu_n: NDArray[np.float64],
    var_n: NDArray[np.float64],
    probability: float,
) -> NDArray[np.float64]:
    """Quantile of the posterior predictive distribution of :math:`D`.

    Uses SciPy's log-normal parameterisation (shape :math:`\\sigma_n`,
    scale :math:`\\exp(\\mu_n)`).
    """
    if not 0 < probability < 1:
        raise ValueError("probability must lie in (0, 1).")
    mu_b, var_b = np.broadcast_arrays(np.asarray(mu_n, dtype=np.float64), np.asarray(var_n, dtype=np.float64))
    sigma = np.sqrt(np.maximum(var_b, 0.0))
    scale = np.exp(mu_b)
    # Degenerate posterior: the quantile is the point mass. Keep the scalar
    # path off boolean indexing, which is undefined for 0-d arrays.
    point = sigma <= 1e-12
    if np.all(point):
        return np.array(scale, dtype=np.float64, copy=True)
    if not np.any(point):
        return np.asarray(stats.lognorm.ppf(probability, s=sigma, scale=scale), dtype=np.float64)
    quant = np.array(scale, dtype=np.float64, copy=True)
    quant[~point] = stats.lognorm.ppf(probability, s=sigma[~point], scale=scale[~point])
    return quant


def sample_signal(
    log_demand: NDArray[np.float64],
    tau: float,
    rng: np.random.Generator,
    standard_noise: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Draw :math:`\\ln S = \\ln D + \\varepsilon` with :math:`\\varepsilon \\sim N(0, 1/\\tau)`.

    ``standard_noise`` supplies common random numbers across precisions so a
    VoI curve is not confounded by fresh Monte Carlo error. It is ignored
    when ``tau`` is 0 or infinite, because those limits do not use the signal
    noise.
    """
    log_demand = np.asarray(log_demand, dtype=np.float64)
    if tau <= 0 or np.isinf(tau):
        return log_demand.copy()
    if standard_noise is None:
        noise = rng.standard_normal(log_demand.shape)
    else:
        noise = np.asarray(standard_noise, dtype=np.float64)
        if noise.shape != log_demand.shape:
            raise ValueError("standard_noise must match log_demand.shape.")
    return log_demand + noise / np.sqrt(tau)


@dataclass(frozen=True)
class BayesianEWS:
    """Conjugate log-normal updater tied to one prior scale :math:`\\sigma_0`.

    Parameters
    ----------
    sigma0 :
        Prior standard deviation of :math:`\\ln D_t`.
    """

    sigma0: float

    def __post_init__(self) -> None:
        if self.sigma0 <= 0:
            raise ValueError("sigma0 must be positive.")

    def update(
        self,
        mu0: float | NDArray[np.float64],
        log_signal: float | NDArray[np.float64],
        tau: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(mu_n, var_n)`` for precision ``tau``."""
        return posterior_log_demand(mu0, self.sigma0, log_signal, tau)

    def predictive_quantile(
        self,
        mu0: float | NDArray[np.float64],
        log_signal: float | NDArray[np.float64],
        tau: float,
        probability: float,
    ) -> NDArray[np.float64]:
        """Posterior predictive quantile of caseload at the requested probability."""
        mu_n, var_n = self.update(mu0, log_signal, tau)
        return posterior_predictive_ppf(mu_n, var_n, probability)

    def verify_posterior_variance_shrinkage(
        self,
        taus: NDArray[np.float64] | None = None,
    ) -> dict[str, NDArray[np.float64] | bool]:
        """Show that posterior variance is strictly decreasing in :math:`\\tau`.

        The map :math:`\\tau \\mapsto (\\sigma_0^{-2} + \\tau)^{-1}` is strictly
        decreasing on :math:`[0, \\infty)`. The returned flag is true only if
        every successive variance on the supplied grid falls.
        """
        if taus is None:
            grid = np.array([0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 200.0])
        else:
            grid = np.asarray(taus, dtype=np.float64)
            if grid.ndim != 1 or grid.size < 2:
                raise ValueError("taus must contain at least two precision values.")
            if np.any(np.diff(grid) <= 0):
                raise ValueError("taus must be strictly increasing.")
        variances = np.array([posterior_variance(self.sigma0, float(tau)) for tau in grid])
        strictly = bool(np.all(np.diff(variances) < 0.0))
        return {"tau": grid, "variance": variances, "strictly_decreasing": strictly}
