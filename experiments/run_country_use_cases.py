"""Cross-country comparison of the optimal mix and the four paper metrics.

Run from the repository root::

    python -m experiments.run_country_use_cases
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.benchmarks import study_country
from src.scenarios_country import COUNTRY_KEYS, all_countries

RESULTS = ROOT / "results"
N_SCENARIOS = 200
GRID_SIZE = 17
SEED = 20250520


def run_table(n_scenarios: int = N_SCENARIOS, grid_size: int = GRID_SIZE, seed: int = SEED) -> pd.DataFrame:
    """Evaluate every archetype on a common Monte Carlo design."""
    rows = []
    for key in COUNTRY_KEYS:
        metrics, _, _ = study_country(all_countries()[key], n_scenarios=n_scenarios, grid_size=grid_size, seed=seed)
        rows.append(
            {
                "country_key": metrics.country_key,
                "country": metrics.country_name,
                "lambda_star": metrics.lam_star,
                "order_rule": metrics.order_rule,
                "mean_cer": metrics.mean_cer,
                "cvar_90": metrics.cvar_cer,
                "objective": metrics.objective,
                "mean_coverage": metrics.mean_coverage,
                "chance_constraint": metrics.chance_satisfied,
                "vss": metrics.vss,
                "vss_mean_cer": metrics.vss_mean_cer,
                "diversification": metrics.diversification,
                "evpi": metrics.evpi,
                "evpi_mean_cer": metrics.evpi_mean_cer,
                "evpi_cvar": metrics.evpi_cvar,
                "earmarking_cost": metrics.earmarking_cost,
                "earmarking_mean_cer": metrics.earmarking_cer,
                "lambda_ev": metrics.lam_ev,
                "pure_csb_objective": metrics.pure_csb_objective,
                "pure_rutf_objective": metrics.pure_rutf_objective,
            }
        )
    return pd.DataFrame(rows)


def _markdown_table(frame: pd.DataFrame) -> str:
    show = frame[
        [
            "country",
            "lambda_star",
            "mean_cer",
            "cvar_90",
            "mean_coverage",
            "vss",
            "diversification",
            "evpi",
            "earmarking_cost",
        ]
    ].copy()
    headers = [
        "Country",
        "λ*",
        "Mean loss",
        "CVaR90",
        "Coverage",
        "VSS",
        "Diversification",
        "EVPI",
        "Earmarking",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in show.iterrows():
        cells = [
            str(row["country"]),
            f"{row['lambda_star']:.3f}",
            f"{row['mean_cer']:.2f}",
            f"{row['cvar_90']:.2f}",
            f"{row['mean_coverage']:.3f}",
            f"{row['vss']:.2f}",
            f"{row['diversification']:.2f}",
            f"{row['evpi']:.2f}",
            f"{row['earmarking_cost']:.2f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_outputs(frame: pd.DataFrame, destination: Path = RESULTS) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "country_comparison.csv", index=False)
    prose = f"""# Cross-country use cases

Health-inclusive planning loss is dollars per child:

$$\\mathrm{{CER}} = C^{{\\mathrm{{op}}}} / D + \\chi (1 - \\mathrm{{Cures}} / D), \\quad \\chi = 130.$$

`VSS`, `Diversification`, `EVPI`, and `Earmarking` are reductions in the penalised mean-CVaR objective ($/child). The earmarking cost freezes the portfolio at a 50/50 donor split. Sample size {N_SCENARIOS}, λ grid {GRID_SIZE}, seed {SEED}.

{_markdown_table(frame)}

South Sudan's optimum is a pure CSB+ portfolio: the $68 delivered course and the 1.85 airlift premium outweigh the water penalty once flood disruptions are acknowledged, which is why the stochastic solution pulls λ below the expected-value plan. Yemen's water and fuel scarcity push λ* to the top of the feasible set. Northeast Nigeria's local RUTF supply chain produces the largest EVPI, because a one-month lead time can still act on the bimodal lean-season signal. Haiti keeps a thin RUTF pipeline — gang diversion punishes pre-positioning — so a rigid 50/50 earmark is costly. In the Philippines the early-warning gain exceeds the value of the static hedge, which is the typhoon-belt prediction.
"""
    (destination / "country_comparison.md").write_text(prose, encoding="utf-8")


def main() -> None:
    frame = run_table()
    write_outputs(frame)
    print(frame.to_string(index=False))
    print(f"Wrote {RESULTS / 'country_comparison.csv'}")


if __name__ == "__main__":
    main()
