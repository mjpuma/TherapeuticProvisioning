"""Sensitivity surfaces for disruption, risk aversion, EWS precision, and budget.

Run from the repository root::

    python -m experiments.sensitivity_maps
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import replace

from src.benchmarks import optimise_static_lambda, value_of_information
from src.config import programme_budget
from src.famine_generator import generate_famine_paths
from src.scenarios_country import load_country

RESULTS = ROOT / "results"
SEED = 20250520


def disruption_risk_surface(
    n_scenarios: int = 160,
    grid_size: int = 9,
) -> pd.DataFrame:
    """Optimal λ* on a grid of π_R and β, anchored on the Yemen blockade."""
    base = load_country("yemen")
    pi_values = np.linspace(0.05, 0.45, 7)
    beta_values = np.linspace(0.0, 1.0, 6)
    rows = []
    for i, beta in enumerate(beta_values):
        for j, pi_r in enumerate(pi_values):
            local = base.with_updates(beta=float(beta), rutf=replace(base.rutf, disruption_prob=float(pi_r)))
            paths = generate_famine_paths(local, n_scenarios, np.random.default_rng(SEED + 1000 * i + j))
            best, _ = optimise_static_lambda(paths, local, np.linspace(0.0, 1.0, grid_size))
            rows.append(
                {
                    "pi_r": float(pi_r),
                    "beta": float(beta),
                    "lambda_star": best.lam,
                    "objective": best.objective,
                    "mean_cer": best.mean_cer,
                    "cvar_90": best.cvar_cer,
                    "mean_coverage": best.mean_coverage,
                }
            )
    return pd.DataFrame(rows)


def precision_budget_surface(n_scenarios: int = 160) -> pd.DataFrame:
    """Mean loss and CVaR as EWS precision and the donor envelope vary.

    Anchored on Northeast Nigeria, where the lead time is short enough for
    the signal to change orders before the lean-season peak.
    """
    base = load_country("ne_nigeria")
    taus = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 40.0])
    factors = np.array([0.9, 1.0, 1.15, 1.35, 1.6, 2.0])
    rows = []
    for factor in factors:
        mean_demand = float(base.seasonal_array.mean())
        total = programme_budget(mean_demand, base.horizon, float(factor))
        local = base.with_updates(
            budget_factor=float(factor),
            budget=replace(base.budget, total=total),
        )
        paths = generate_famine_paths(local, n_scenarios, np.random.default_rng(SEED + int(factor * 1000)))
        noise_rng = np.random.default_rng(SEED + 7)
        curve = value_of_information(
            paths,
            local,
            lam=0.3125,
            taus=taus,
            rng=noise_rng,
        )
        for index, tau in enumerate(taus):
            rows.append(
                {
                    "budget_factor": float(factor),
                    "tau": float(tau),
                    "mean_cer": float(curve["mean_cer"][index]),
                    "cvar_90": float(curve["cvar"][index]),
                    "mean_cer_reduction": float(curve["mean_cer_reduction"][index]),
                    "cvar_reduction": float(curve["cvar_reduction"][index]),
                    "overstock_savings": float(curve["overstock_savings"][index]),
                    "understock_savings": float(curve["understock_savings"][index]),
                    "mean_coverage": float(curve["mean_coverage"][index]),
                }
            )
    return pd.DataFrame(rows)


def _pivot_markdown(frame: pd.DataFrame, row: str, col: str, value: str, digits: int = 3) -> str:
    pivot = frame.pivot(index=row, columns=col, values=value).sort_index()
    columns = [f"{float(item):.{digits}f}" for item in pivot.columns]
    lines = ["| " + row + " | " + " | ".join(columns) + " |", "| --- | " + " | ".join(["---"] * len(columns)) + " |"]
    for idx, series in pivot.iterrows():
        cells = [f"{float(item):.{digits}f}" for item in series.to_numpy()]
        lines.append(f"| {float(idx):.{digits}f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_outputs(pi_beta: pd.DataFrame, tau_budget: pd.DataFrame, destination: Path = RESULTS) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    pi_beta.to_csv(destination / "sensitivity_pi_beta.csv", index=False)
    tau_budget.to_csv(destination / "sensitivity_tau_budget.csv", index=False)
    body = f"""# Sensitivity maps

## Optimal RUTF share λ* (Yemen anchor)

Rows are risk aversion β. Columns are RUTF disruption probability π_R.

{_pivot_markdown(pi_beta, "beta", "pi_r", "lambda_star")}

## Nigeria mean planning loss by EWS precision and budget factor

Rows are the donor budget factor. Columns are EWS precision τ.

{_pivot_markdown(tau_budget, "budget_factor", "tau", "mean_cer", digits=2)}
"""
    (destination / "sensitivity_maps.md").write_text(body, encoding="utf-8")


def main() -> None:
    print("Computing the disruption-risk surface...")
    pi_beta = disruption_risk_surface()
    print("Computing the precision-budget surface...")
    tau_budget = precision_budget_surface()
    write_outputs(pi_beta, tau_budget)
    print(f"Wrote {RESULTS / 'sensitivity_pi_beta.csv'}")
    print(f"Wrote {RESULTS / 'sensitivity_tau_budget.csv'}")


if __name__ == "__main__":
    main()
