from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


DEFAULT_LAMBDA = 2e-9
DEFAULT_CRUISE_M_PER_S = 15.0


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_TEX_DIR = REPO_ROOT / "results" / "generated_tables"


def compute_efr_per_scenario(
    paths_csv: Path,
    lambda_scale: float = DEFAULT_LAMBDA,
    cruise_m_per_s: float = DEFAULT_CRUISE_M_PER_S,
) -> pd.DataFrame:
    df = pd.read_csv(paths_csv)
    if "feasible" in df.columns:
        df = df[df["feasible"]].copy()
    df["t_flight_h"] = df["total_distance_m"] / cruise_m_per_s / 3600.0
    df["efr"] = lambda_scale * df["ipr"] / df["t_flight_h"]
    return df


def write_summary_table(
    df: pd.DataFrame,
    out_paths: list[Path],
    lambda_scale: float,
    cruise_m_per_s: float,
) -> None:
    grouped = (
        df.groupby(["region", "algorithm"])
        .agg(
            n=("efr", "size"),
            efr_mean=("efr", "mean"),
            efr_median=("efr", "median"),
            efr_min=("efr", "min"),
            efr_max=("efr", "max"),
            ipr_mean=("ipr", "mean"),
        )
        .reset_index()
    )

    region_label = {
        "calgary_small": "Calgary\\_small",
        "calgary": "Calgary",
        "calgary_banff_corridor": "Calgary--Banff",
        "bow_valley": "Bow Valley",
    }
    algo_label = {
        "base_astar": "Base A*",
        "risk_astar_additive": "Risk-A* additive",
        "risk_astar_mult": "Risk-A* mult",
    }

    lines: list[str] = []
    lines.append("\\begin{table}[ht]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append(
        "\\caption[EFR summary at default $\\lambda$]{"
        "Expected Fatality Rate (EFR) per region and algorithm at the default "
        f"calibration $\\lambda = {lambda_scale:.0e}$ fatalities/(risk$\\cdot$m) "
        f"and cruise speed $v = {cruise_m_per_s:.0f}$\\,m/s. "
        "EFR $=\\lambda \\cdot \\text{IPR} / t_{\\text{flight}}$. "
        "Values are in fatalities per flight hour; the major-severity TLS bound "
        "is $10^{-4}$ and the hazardous-severity bound is $10^{-5}$.}"
    )
    lines.append("\\label{tab:efr_summary}")
    lines.append("\\begin{tabular}{|l|l|r|r|r|r|}")
    lines.append("\\hline")
    lines.append(
        "\\textbf{Region} & \\textbf{Algorithm} & \\textbf{n} & "
        "\\textbf{Mean EFR} & \\textbf{Median EFR} & \\textbf{Max EFR} \\\\"
    )
    lines.append("\\hline")
    for _, row in grouped.iterrows():
        lines.append(
            f"{region_label.get(row['region'], row['region'])} & "
            f"{algo_label.get(row['algorithm'], row['algorithm'])} & "
            f"{int(row['n'])} & "
            f"${row['efr_mean']:.2e}$ & "
            f"${row['efr_median']:.2e}$ & "
            f"${row['efr_max']:.2e}$ \\\\"
        )
        lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")

    content = "\n".join(lines) + "\n"
    for out_dir in out_paths:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "efr_summary_table.tex").write_text(content, encoding="utf-8")
        logger.info(f"Wrote {out_dir / 'efr_summary_table.tex'}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Compute EFR per scenario.")
    parser.add_argument(
        "results_dir",
        type=Path,
        nargs="?",
        default=Path("../results/v8_full"),
        help="Top-level results directory (e.g. ../results/v8_full)",
    )
    parser.add_argument(
        "--lambda-scale", type=float, default=DEFAULT_LAMBDA,
        help="Mission scale lambda in fatalities/(risk*m). Default 2e-9.",
    )
    parser.add_argument(
        "--cruise", type=float, default=DEFAULT_CRUISE_M_PER_S,
        help="Cruise speed in m/s. Default 15.",
    )
    args = parser.parse_args()

    results_dir = args.results_dir
    region_paths = list(results_dir.glob("*/paths.csv"))
    if not region_paths:
        logger.error(f"No paths.csv found under {results_dir}")
        sys.exit(1)

    frames = []
    for p in region_paths:
        try:
            frames.append(
                compute_efr_per_scenario(p, args.lambda_scale, args.cruise)
            )
        except Exception as e:
            logger.warning(f"Skipping {p}: {e}")
    if not frames:
        logger.error("No usable path data")
        sys.exit(1)

    combined = pd.concat(frames, ignore_index=True)

    for region in combined["region"].unique():
        out_csv = results_dir / region / "efr_per_scenario.csv"
        combined[combined["region"] == region].to_csv(out_csv, index=False)
        logger.info(f"Wrote {out_csv}")

    write_summary_table(
        combined, [OUT_TEX_DIR],
        args.lambda_scale, args.cruise,
    )


if __name__ == "__main__":
    main()
