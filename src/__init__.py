"""Two-stage stochastic SAM provisioning and value of information.

The package implements Bayesian early-warning updates, Markov famine regimes,
static and rolling-horizon recourse, stochastic dominance, and the four
benchmarks in the accompanying specification: VSS, portfolio diversification,
VoI/EVPI, and the cost of donor earmarking.
"""

from src.config import ModelConfig
from src.scenarios_country import COUNTRY_KEYS, load_country

__all__ = ["ModelConfig", "COUNTRY_KEYS", "load_country"]
