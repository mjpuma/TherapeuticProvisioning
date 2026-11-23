"""Publication figures at 300 DPI.

Run from the repository root::

    python -m plotting.generate_figures
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmarks import (
    earmarking_frontier,
    lambda_grid,
    optimise_static_lambda,
    pure_and_optimal_cers,
    study_country,
    value_of_information,
)
from src.famine_generator import generate_famine_paths
from src.scenarios_country import COUNTRY_KEYS, all_countries, load_country

FIGURES = ROOT / "figures"
SEED = 20250520
PALETTE = {
    "rutf": "#b2182b",
    "csb": "#2166ac",
    "mixed": "#1b7837",
    "earmark": "#b2182b",
    "pooled": "#1b7837",
}


def _style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "cm",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _save(fig: plt.Figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def _ecdf(sample: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = np.sort(np.asarray(sample, dtype=float))
    probs = np.arange(1, ordered.size + 1) / ordered.size
    return ordered, probs


def figure_cdf_crossing() -> Path:
    """Empirical CDFs for pure RUTF, pure CSB+, and the Nigeria mix."""
    config = load_country("ne_nigeria")
    paths = generate_famine_paths(config, n_scenarios=500, rng=np.random.default_rng(SEED))
    metrics, _, _ = study_country(config, n_scenarios=200, grid_size=17, seed=SEED)
    samples = pure_and_optimal_cers(paths, config, metrics.lam_star, metrics.order_rule)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    series = (
        ("Pure RUTF", samples["pure_rutf"], PALETTE["rutf"]),
        ("Pure CSB+", samples["pure_csb"], PALETTE["csb"]),
        (f"Optimal mix (λ* = {metrics.lam_star:.2f})", samples["optimal_mixed"], PALETTE["mixed"]),
    )
    for label, sample, color in series:
        x, y = _ecdf(sample)
        ax.step(x, y, where="post", color=color, lw=2.0, label=label)
    ax.set_xlabel(r"Health-inclusive loss per child, $\mathrm{CER}$ (\$)")
    ax.set_ylabel(r"Empirical CDF")
    ax.set_title("Northeast Nigeria: crossing cost-effectiveness distributions")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(left=min(sample.min() for _, sample, _ in series) - 1)
    return _save(fig, "fig1_cdf_crossing.png")


def figure_switching_map() -> Path:
    """Heatmap of λ* over RUTF disruption and risk aversion."""
    base = load_country("yemen")
    pi_values = np.linspace(0.05, 0.45, 7)
    beta_values = np.linspace(0.0, 1.0, 6)
    surface = np.zeros((beta_values.size, pi_values.size))
    for i, beta in enumerate(beta_values):
        for j, pi_r in enumerate(pi_values):
            local = base.with_updates(beta=float(beta), rutf=replace(base.rutf, disruption_prob=float(pi_r)))
            paths = generate_famine_paths(local, 160, np.random.default_rng(SEED + 1000 * i + j))
            best, _ = optimise_static_lambda(paths, local, lambda_grid(9))
            surface[i, j] = best.lam
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    sns.heatmap(
        surface,
        ax=ax,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": r"Optimal RUTF share $\lambda^*$"},
        xticklabels=[f"{value:.2f}" for value in pi_values],
        yticklabels=[f"{value:.2f}" for value in beta_values],
    )
    ax.set_xlabel(r"RUTF disruption probability $\pi_R$")
    ax.set_ylabel(r"Risk aversion $\beta$")
    ax.set_title("Yemen anchor: where the portfolio switches")
    ax.invert_yaxis()
    return _save(fig, "fig2_regime_switching_map.png")


def figure_voi_curve() -> Path:
    """Marginal value of EWS precision, with an overstock/understock split."""
    config = load_country("ne_nigeria")
    paths = generate_famine_paths(config, n_scenarios=280, rng=np.random.default_rng(SEED))
    metrics, _, _ = study_country(config, n_scenarios=200, grid_size=17, seed=SEED)
    taus = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 40.0])
    curve = value_of_information(
        paths,
        config,
        lam=metrics.lam_star,
        taus=taus,
        rng=np.random.default_rng(SEED + 3),
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.5), sharex=True)
    axes[0].plot(taus, curve["mean_cer_reduction"], color=PALETTE["mixed"], lw=2.0, marker="o", label=r"Mean $\mathrm{CER}$")
    axes[0].plot(taus, curve["cvar_reduction"], color=PALETTE["rutf"], lw=2.0, marker="s", label=r"$\mathrm{CVaR}_{90}$")
    axes[0].axhline(0.0, color="0.5", lw=0.8)
    axes[0].set_xlabel(r"EWS precision $\tau$")
    axes[0].set_ylabel(r"Reduction vs. $\tau = 0$ (\$/child)")
    axes[0].set_title("Risk metrics")
    axes[0].legend(frameon=False)
    axes[1].plot(taus, curve["overstock_savings"], color=PALETTE["csb"], lw=2.0, marker="o", label="Overstocking")
    axes[1].plot(taus, curve["understock_savings"], color="#762a83", lw=2.0, marker="s", label="Understocking")
    axes[1].axhline(0.0, color="0.5", lw=0.8)
    axes[1].set_xlabel(r"EWS precision $\tau$")
    axes[1].set_ylabel(r"Savings vs. $\tau = 0$ (\$/child)")
    axes[1].set_title("Inventory decomposition")
    axes[1].legend(frameon=False)
    fig.suptitle("Northeast Nigeria: marginal value of early-warning precision", y=1.02)
    return _save(fig, "fig3_voi_curve.png")


def figure_earmarking_frontier() -> Path:
    """Iso-budget coverage versus loss for siloed static and pooled rolling plans."""
    config = load_country("haiti")
    paths = generate_famine_paths(config, n_scenarios=180, rng=np.random.default_rng(SEED))
    frontier = earmarking_frontier(paths, config, lambda_grid(9), np.random.default_rng(SEED + 11), tau=4.0)
    fig, ax = plt.subplots(figsize=(6.4, 4.7))
    ax.plot(
        frontier["static_cer"],
        frontier["static_coverage"],
        color=PALETTE["earmark"],
        marker="o",
        lw=2.0,
        label="Static earmarked",
    )
    ax.plot(
        frontier["rolling_cer"],
        frontier["rolling_coverage"],
        color=PALETTE["pooled"],
        marker="s",
        lw=2.0,
        label="Rolling-horizon pooled",
    )
    for lam, x, y in zip(frontier["lambda"], frontier["static_cer"], frontier["static_coverage"], strict=True):
        if abs(lam - 0.5) < 1e-8 or abs(lam) < 1e-8 or abs(lam - 1.0) < 1e-8:
            ax.annotate(f"λ={lam:.0f}" if lam in (0.0, 1.0) else "λ=0.5", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8, color=PALETTE["earmark"])
    ax.set_xlabel(r"Health-inclusive loss per child, $\mathrm{CER}$ (\$)")
    ax.set_ylabel(r"Ration coverage $\Gamma$")
    ax.set_title("Haiti: iso-budget frontier under a common donor envelope")
    ax.legend(frameon=False, loc="best")
    return _save(fig, "fig4_earmarking_frontier.png")


def figure_country_comparison() -> Path:
    """λ*, VSS, and EVPI across the five archetypes."""
    rows = []
    for key in COUNTRY_KEYS:
        metrics, _, _ = study_country(all_countries()[key], n_scenarios=200, grid_size=17, seed=SEED)
        rows.append(metrics)
    frame = pd.DataFrame(
        {
            "Country": ["S. Sudan", "Yemen", "NE Nigeria", "Haiti", "Philippines"],
            "lambda": [item.lam_star for item in rows],
            "vss": [item.vss for item in rows],
            "evpi": [item.evpi for item in rows],
        }
    )
    colors = ["#8c6bb1", "#e7298a", "#1b9e77", "#d95f02", "#7570b3"]
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 4.2))
    panels = (
        (axes[0], "lambda", r"Optimal RUTF share $\lambda^*$", "Portfolio"),
        (axes[1], "vss", r"VSS (\$/child)", "Stochastic solution"),
        (axes[2], "evpi", r"EVPI (\$/child)", "Perfect information"),
    )
    positions = np.arange(len(frame))
    for ax, column, ylabel, title in panels:
        ax.bar(positions, frame[column], color=colors, width=0.72)
        ax.scatter(positions, frame[column], color="0.15", s=16, zorder=3)
        ax.set_xticks(positions)
        ax.set_xticklabels(frame["Country"], rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_axisbelow(True)
    fig.suptitle("Five famine archetypes", y=1.02)
    fig.tight_layout()
    return _save(fig, "fig5_country_comparison.png")


def main() -> None:
    _style()
    written = [
        figure_cdf_crossing(),
        figure_switching_map(),
        figure_voi_curve(),
        figure_earmarking_frontier(),
        figure_country_comparison(),
    ]
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
