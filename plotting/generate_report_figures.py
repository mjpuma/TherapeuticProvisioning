"""Supplementary figures for the Overleaf technical report.

Run from the repository root::

    python -m plotting.generate_report_figures

Writes 300 DPI figures to ``figures/`` and copies the full figure set into
``paper/figures/`` so that directory can be uploaded to Overleaf with
``paper/main.tex``.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bayesian_ews import lognormal_prior_params, posterior_variance
from src.benchmarks import study_country
from src.famine_generator import generate_famine_paths
from src.scenarios_country import COUNTRY_KEYS, all_countries

FIGURES = ROOT / "figures"
PAPER_FIGURES = ROOT / "paper" / "figures"
SEED = 20250520
SHORT = ["S. Sudan", "Yemen", "NE Nigeria", "Haiti", "Philippines"]
COLORS = ["#8c6bb1", "#e7298a", "#1b9e77", "#d95f02", "#7570b3"]
REGIME_COLORS = {0: "#4d4d4d", 1: "#d95f02", 2: "#b2182b"}
REGIME_LABELS = {0: "Normal", 1: "Drought / climate", 2: "Conflict / blockade"}


def _style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "cm",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 8,
            "xtick.labelsize": 8.5,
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
    print(path)
    return path


def figure_seasonal_caseload() -> Path:
    """Prior-mean monthly caseload for the five archetypes."""
    countries = all_countries()
    months = np.arange(1, 13)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for key, name, color in zip(COUNTRY_KEYS, SHORT, COLORS, strict=True):
        seasonal = countries[key].seasonal_array
        ax.plot(months, seasonal, color=color, lw=2.0, marker="o", ms=3.5, label=name)
    ax.set_xticks(months)
    ax.set_xlabel("Month")
    ax.set_ylabel("Prior mean caseload (children)")
    ax.set_title("Seasonal caseload climatology")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    return _save(fig, "fig6_seasonal_caseload.png")


def figure_objective_curves() -> list:
    """Sample-average objective along the RUTF-share grid."""
    countries = all_countries()
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 5.6), sharex=True)
    flat = list(axes.ravel())
    metrics_rows = []
    for ax, key, name, color in zip(flat, COUNTRY_KEYS, SHORT, COLORS, strict=False):
        metrics, _, per_lambda = study_country(
            countries[key], n_scenarios=200, grid_size=17, seed=SEED
        )
        lam = np.array([item.lam for item in per_lambda])
        objective = np.array([item.objective for item in per_lambda])
        mean_cer = np.array([item.mean_cer for item in per_lambda])
        ax.plot(lam, objective, color=color, lw=2.0, label=r"Penalised $J(\lambda)$")
        ax.plot(lam, mean_cer, color="0.35", lw=1.2, ls="--", label=r"Mean $\mathrm{CER}$")
        ax.scatter([metrics.lam_star], [metrics.objective], color="0.1", s=28, zorder=3)
        ax.axvline(metrics.lam_ev, color="0.55", lw=0.8, ls=":")
        ax.set_title(name)
        ax.set_xlim(-0.02, 1.02)
        metrics_rows.append(metrics)
    flat[-1].axis("off")
    handles, labels = flat[0].get_legend_handles_labels()
    flat[-1].legend(handles, labels, frameon=False, loc="center left")
    flat[-1].text(
        0.0,
        0.22,
        "Dot: $\\lambda^*$\nDotted line: $\\lambda^{EV}$",
        transform=flat[-1].transAxes,
        fontsize=9,
    )
    for ax in flat[3:5]:
        ax.set_xlabel(r"RUTF share $\lambda$")
    flat[0].set_ylabel(r"\$/child")
    flat[3].set_ylabel(r"\$/child")
    fig.suptitle("Grid search of the static policy class", y=1.01)
    fig.tight_layout()
    _save(fig, "fig7_objective_vs_lambda.png")
    return metrics_rows


def figure_posterior() -> Path:
    """Conjugate shrinkage and the implied predictive density of caseload."""
    cv = 0.32
    mean = 1000.0
    mu0, sigma0 = lognormal_prior_params(mean, cv)
    mu0 = float(np.asarray(mu0))
    taus = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 40.0, 200.0])
    variance = np.array([posterior_variance(sigma0, float(tau)) for tau in taus])
    # A signal 25% above the prior mean, on the log scale.
    log_signal = np.log(1.25 * mean)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.2))
    axes[0].plot(taus, variance, color="#1b9e77", lw=2.0, marker="o")
    axes[0].set_xscale("symlog", linthresh=0.2)
    axes[0].set_xlabel(r"EWS precision $\tau$")
    axes[0].set_ylabel(r"Posterior variance of $\ln D$")
    axes[0].set_title(r"Strict shrinkage in $\tau$")
    grid = np.linspace(400, 2200, 400)
    shown = [(0.0, "0.45", r"$\tau=0$ prior"), (2.0, "#1b9e77", r"$\tau=2$"), (40.0, "#b2182b", r"$\tau=40$")]
    for tau, color, label in shown:
        if tau == 0:
            mu_n, var_n = mu0, sigma0**2
        else:
            var_n = 1.0 / (1.0 / sigma0**2 + tau)
            mu_n = var_n * (mu0 / sigma0**2 + tau * log_signal)
        sigma = np.sqrt(var_n)
        density = stats.lognorm.pdf(grid, s=sigma, scale=np.exp(mu_n))
        axes[1].plot(grid, density, color=color, lw=2.0, label=label)
    axes[1].axvline(1.25 * mean, color="0.2", lw=1.0, ls=":", label=r"$\tau\to\infty$ point mass")
    axes[1].set_xlabel("Caseload $D$")
    axes[1].set_ylabel("Predictive density")
    axes[1].set_title(r"Signal $\ln S=\ln(1.25\,\mathbb{E}[D])$")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    return _save(fig, "fig8_posterior_shrinkage.png")


def figure_budget_heatmap() -> Path:
    """Nigeria mean planning loss on the budget-factor by precision grid."""
    frame = pd.read_csv(ROOT / "results" / "sensitivity_tau_budget.csv")
    pivot = frame.pivot(index="budget_factor", columns="tau", values="mean_cer")
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="YlGnBu_r",
        annot=True,
        fmt=".1f",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": r"Mean planning loss (\$/child)"},
    )
    ax.set_xlabel(r"EWS precision $\tau$")
    ax.set_ylabel("Donor budget factor")
    ax.set_title(r"Northeast Nigeria: rolling-horizon loss at $\lambda=0.3125$")
    return _save(fig, "fig9_budget_tau_heatmap.png")


def figure_plan_comparison(frame: pd.DataFrame) -> Path:
    """Expected-value share against the stochastic optimum, with coverage."""
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 4.2))
    x = np.arange(len(frame))
    width = 0.36
    axes[0].bar(x - width / 2, frame["lambda_star"], width, color="#1b9e77", label=r"$\lambda^*$")
    axes[0].bar(x + width / 2, frame["lambda_ev"], width, color="#bdbdbd", label=r"$\lambda^{EV}$")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(SHORT, rotation=25, ha="right")
    axes[0].set_ylabel(r"RUTF share")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Mean-value plan versus stochastic plan")
    axes[0].legend(frameon=False)
    axes[1].bar(x, frame["mean_coverage"], color=COLORS, width=0.72)
    axes[1].axhline(0.50, color="0.4", lw=0.8, ls="--")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(SHORT, rotation=25, ha="right")
    axes[1].set_ylabel(r"Mean ration coverage $\Gamma$")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title(r"Coverage at $\lambda^*$ (dashed line: $\kappa=0.50$)")
    fig.tight_layout()
    return _save(fig, "fig10_ev_versus_stochastic.png")


def figure_metric_panel(frame: pd.DataFrame) -> Path:
    """The four paper metrics, in dollars per child."""
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    metrics = [
        ("vss", "VSS"),
        ("diversification", "Diversification"),
        ("evpi", "EVPI"),
        ("earmarking_cost", "Earmarking"),
    ]
    x = np.arange(len(frame))
    width = 0.18
    palette = ["#1b9e77", "#7570b3", "#d95f02", "#e7298a"]
    for i, ((column, label), color) in enumerate(zip(metrics, palette, strict=True)):
        ax.bar(x + (i - 1.5) * width, frame[column], width, color=color, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, rotation=0)
    ax.set_ylabel(r"Objective gap (\$/child)")
    ax.set_title("Four planning metrics at the calibrated optima")
    ax.legend(frameon=False, ncol=4, loc="upper right")
    fig.tight_layout()
    return _save(fig, "fig11_four_metrics.png")


def figure_loss_components(frame: pd.DataFrame) -> Path:
    """Mean loss and upper-tail loss at the optimal static policy."""
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(len(frame))
    width = 0.36
    ax.bar(x - width / 2, frame["mean_cer"], width, color="#2166ac", label=r"Mean $\mathrm{CER}$")
    ax.bar(x + width / 2, frame["cvar_90"], width, color="#b2182b", label=r"$\mathrm{CVaR}_{0.90}$")
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, rotation=20, ha="right")
    ax.set_ylabel(r"Health-inclusive loss (\$/child)")
    ax.set_title(r"Location and tail of $\mathrm{CER}$ at $\lambda^*$")
    ax.legend(frameon=False)
    fig.tight_layout()
    return _save(fig, "fig12_loss_and_cvar.png")


def figure_trajectory() -> Path:
    """One Yemen panel in which regime, caseload, cost, and disruption move together."""
    config = all_countries()["yemen"]
    paths = generate_famine_paths(config, n_scenarios=60, rng=np.random.default_rng(SEED + 9))
    variety = np.array([len(np.unique(paths.regime[i])) for i in range(paths.n_scenarios)])
    index = int(np.argmax(variety + 0.01 * paths.demand.mean(axis=1)))
    months = np.arange(1, paths.horizon + 1)
    regime = paths.regime[index]
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True)
    axes[0].plot(months, paths.demand[index], color="0.15", lw=1.6)
    for month, state in enumerate(regime):
        axes[0].axvspan(month + 0.5, month + 1.5, color=REGIME_COLORS[int(state)], alpha=0.18, lw=0)
    axes[0].set_ylabel("Caseload")
    axes[0].set_title("Yemen: one correlated famine trajectory")
    axes[1].plot(months, paths.unit_cost[index, :, 0], color="#b2182b", lw=1.8, label="RUTF")
    axes[1].plot(months, paths.unit_cost[index, :, 1], color="#2166ac", lw=1.8, label="CSB+")
    axes[1].set_ylabel(r"Delivered cost (\$)")
    axes[1].legend(frameon=False, ncol=2)
    axes[2].step(months, paths.disruption[index, :, 0], where="mid", color="#b2182b", lw=1.6, label="RUTF")
    axes[2].step(months, paths.disruption[index, :, 1], where="mid", color="#2166ac", lw=1.6, label="CSB+")
    axes[2].set_ylabel("Pipeline loss fraction")
    axes[2].set_xlabel("Month")
    axes[2].set_ylim(-0.02, 0.6)
    axes[2].legend(frameon=False, ncol=2)
    from matplotlib.patches import Patch

    patches = [Patch(facecolor=REGIME_COLORS[i], alpha=0.35, label=REGIME_LABELS[i]) for i in range(3)]
    axes[0].legend(handles=patches, frameon=False, ncol=3, loc="upper right")
    fig.tight_layout()
    return _save(fig, "fig13_correlated_trajectory.png")


def _publish() -> None:
    PAPER_FIGURES.mkdir(parents=True, exist_ok=True)
    for path in sorted(FIGURES.glob("fig*.png")):
        shutil.copy2(path, PAPER_FIGURES / path.name)
        print(PAPER_FIGURES / path.name)


def main() -> None:
    _style()
    figure_seasonal_caseload()
    figure_objective_curves()
    figure_posterior()
    figure_budget_heatmap()
    frame = pd.read_csv(ROOT / "results" / "country_comparison.csv")
    figure_plan_comparison(frame)
    figure_metric_panel(frame)
    figure_loss_components(frame)
    figure_trajectory()
    _publish()


if __name__ == "__main__":
    main()
