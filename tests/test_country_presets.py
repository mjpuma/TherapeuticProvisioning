"""Country archetypes and the distinct optima they induce."""

from __future__ import annotations

import numpy as np
import pytest

from src.benchmarks import study_country
from src.famine_generator import generate_famine_paths
from src.scenarios_country import COUNTRY_KEYS, all_countries, load_country


@pytest.fixture(scope="module")
def studies():
    """One locked Monte Carlo study shared by the strategy assertions."""
    return {
        key: study_country(config, n_scenarios=200, grid_size=17, seed=20250520)[0]
        for key, config in all_countries().items()
    }


def test_catalogue_contains_the_five_archetypes() -> None:
    assert COUNTRY_KEYS == ("south_sudan", "yemen", "ne_nigeria", "haiti", "philippines")
    loaded = all_countries()
    assert set(loaded) == set(COUNTRY_KEYS)
    with pytest.raises(KeyError):
        load_country("sudan")


def test_spec_parameters_are_preserved() -> None:
    south_sudan = load_country("south_sudan")
    yemen = load_country("yemen")
    nigeria = load_country("ne_nigeria")
    haiti = load_country("haiti")
    philippines = load_country("philippines")

    assert south_sudan.rutf.emergency_premium == pytest.approx(1.85)
    assert south_sudan.rutf.unit_cost_mean == pytest.approx(68.0)
    assert south_sudan.rutf.lead_time_mean == pytest.approx(3.0)
    assert south_sudan.rutf.disruption_prob == pytest.approx(0.28)
    assert south_sudan.csb.spoilage_rate == pytest.approx(0.06)
    assert south_sudan.water_penalty == pytest.approx(0.12)

    assert yemen.rutf.disruption_prob == pytest.approx(0.35)
    assert yemen.csb.disruption_prob == pytest.approx(0.22)
    assert yemen.water_penalty == pytest.approx(0.15)
    assert yemen.cv_demand == pytest.approx(0.40)
    assert yemen.rho_c == pytest.approx(0.53)

    assert nigeria.rutf.lead_time_mean == pytest.approx(1.2)
    assert nigeria.rutf.unit_cost_mean == pytest.approx(49.0)
    assert nigeria.rutf.disruption_prob == pytest.approx(0.14)
    assert nigeria.water_penalty == pytest.approx(0.07)

    assert haiti.rutf.spoilage_rate == pytest.approx(0.04)
    assert haiti.csb.spoilage_rate == pytest.approx(0.05)
    assert haiti.rutf.lead_time_std == pytest.approx(1.2)
    assert haiti.csb.lead_time_std == pytest.approx(0.8)
    assert haiti.water_penalty == pytest.approx(0.14)

    assert philippines.rutf.lead_time_mean == pytest.approx(0.8)
    assert philippines.csb.lead_time_mean == pytest.approx(0.5)
    assert philippines.rutf.disruption_prob == pytest.approx(0.06)
    assert philippines.csb.disruption_prob == pytest.approx(0.04)
    assert philippines.water_penalty == pytest.approx(0.04)
    seasonal = philippines.seasonal_array
    assert float(seasonal.max() / seasonal.min()) >= 2.2


def test_efficacy_water_penalty_and_markov_matrix() -> None:
    for config in all_countries().values():
        assert config.rho_r == pytest.approx(0.85)
        assert config.rho_c == pytest.approx(0.68 - config.water_penalty)
        assert config.psi == pytest.approx(0.85)
        transition = config.regime.transition_matrix()
        assert transition.shape == (3, 3)
        assert np.allclose(transition.sum(axis=1), 1.0)
        assert np.all(transition >= 0.0)


def test_hazard_ordering_of_structural_parameters() -> None:
    countries = all_countries()
    water = {key: cfg.water_penalty for key, cfg in countries.items()}
    assert water["yemen"] > water["haiti"] > water["south_sudan"] > water["ne_nigeria"] > water["philippines"]
    disruption = {key: cfg.rutf.disruption_prob for key, cfg in countries.items()}
    assert disruption["yemen"] > disruption["haiti"] > disruption["south_sudan"]
    assert disruption["south_sudan"] > disruption["ne_nigeria"] > disruption["philippines"]
    lead = {key: cfg.rutf.lead_time_mean for key, cfg in countries.items()}
    assert lead["south_sudan"] > lead["ne_nigeria"] > lead["philippines"]
    assert countries["south_sudan"].rutf.unit_cost_mean > countries["ne_nigeria"].rutf.unit_cost_mean
    assert countries["haiti"].rutf.spoilage_rate > countries["south_sudan"].rutf.spoilage_rate
    assert countries["philippines"].rutf.emergency_lead_time == 1
    assert countries["philippines"].csb.emergency_lead_time == 0


def test_regimes_raise_demand_and_rutf_cost_together() -> None:
    config = load_country("yemen")
    paths = generate_famine_paths(config, n_scenarios=300, rng=np.random.default_rng(12))
    normal = paths.regime == 0
    conflict = paths.regime == 2
    assert paths.demand[conflict].mean() > paths.demand[normal].mean()
    assert paths.unit_cost[:, :, 0][conflict].mean() > paths.unit_cost[:, :, 0][normal].mean()
    assert paths.disruption[:, :, 0][conflict].mean() > paths.disruption[:, :, 0][normal].mean()


def test_optimal_strategies_are_distinct_and_coherent(studies) -> None:
    order = ["south_sudan", "haiti", "philippines", "ne_nigeria", "yemen"]
    shares = [studies[key].lam_star for key in order]
    assert shares[0] < shares[1] < shares[2] < shares[3] < shares[4]
    assert min(np.diff(shares)) >= 0.04
    for metrics in studies.values():
        assert metrics.vss >= -1e-8
        assert metrics.diversification >= -1e-8
        assert metrics.evpi > 0.0
        assert metrics.earmarking_cost > 0.0
        assert metrics.chance_satisfied
    # Local RUTF production supports a higher share than South Sudan's airlift.
    assert studies["ne_nigeria"].lam_star > studies["south_sudan"].lam_star + 0.2
    # Water scarcity keeps Yemen's optimum above the typhoon-belt portfolio.
    assert studies["yemen"].lam_star > studies["philippines"].lam_star + 0.4
    # In the Philippines the early-warning gain exceeds the value of a static hedge.
    assert studies["philippines"].evpi > studies["philippines"].vss
    # Nigeria's short procurement lead makes demand information especially valuable.
    assert studies["ne_nigeria"].evpi == max(metrics.evpi for metrics in studies.values())
