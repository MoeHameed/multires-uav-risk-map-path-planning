from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def paired_comparison(
    baseline: np.ndarray, treatment: np.ndarray, label: str
) -> dict:
    n = len(baseline)
    if n == 0:
        return {"label": label, "n": 0, "feasible": False}
    diffs = baseline - treatment
    mean_diff = float(np.mean(diffs))
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(baseline > 0, 100 * diffs / baseline, 0)
    pct_mean = float(np.nanmean(pct))
    pct_median = float(np.nanmedian(pct))
    pct_std = float(np.nanstd(pct, ddof=1)) if n > 1 else 0.0
    pct_min = float(np.nanmin(pct))
    pct_max = float(np.nanmax(pct))
    pct_q25 = float(np.nanpercentile(pct, 25))
    pct_q75 = float(np.nanpercentile(pct, 75))

    return {
        "label": label,
        "n": int(n),
        "feasible": True,
        "baseline_mean": float(np.mean(baseline)),
        "treatment_mean": float(np.mean(treatment)),
        "mean_diff": mean_diff,
        "pct_diff_mean": pct_mean,
        "pct_diff_median": pct_median,
        "pct_diff_std": pct_std,
        "pct_diff_min": pct_min,
        "pct_diff_max": pct_max,
        "pct_diff_q25": pct_q25,
        "pct_diff_q75": pct_q75,
    }


def _paired_for(pivot: pd.DataFrame, col_a: str, col_b: str, label: str) -> dict:
    if col_a not in pivot.columns or col_b not in pivot.columns:
        return {"label": label, "n": 0, "feasible": False}
    mask = pivot[[col_a, col_b]].notna().all(axis=1)
    if mask.sum() == 0:
        return {"label": label, "n": 0, "feasible": False}
    a = pivot.loc[mask, col_a].to_numpy()
    b = pivot.loc[mask, col_b].to_numpy()
    return paired_comparison(a, b, label)


def _scenario_level_pivot(
    feas: pd.DataFrame, value: str, region: str | None = None
) -> pd.DataFrame:
    df = feas if region is None else feas[feas["region"] == region]
    if region is None:
        return df.pivot_table(
            index=["region", "scenario_id"],
            columns="algorithm",
            values=value,
            aggfunc="mean",
        )
    return df.pivot_table(
        index="scenario_id",
        columns="algorithm",
        values=value,
        aggfunc="mean",
    )


def compute(results_dir: Path) -> dict:
    paths_csv = results_dir / "paths.csv"
    env_csv = results_dir / "env_stats.csv"
    if not paths_csv.exists():
        logger.warning(f"{paths_csv} not found")
        return {}

    df = pd.read_csv(paths_csv)
    feas = df[df["feasible"] == True]
    logger.info(f"Loaded {len(df)} rows, {len(feas)} feasible")

    n_unique_scenarios_global = int(
        feas.groupby(["region", "scenario_id"]).ngroups
    )

    out: dict = {
        "global_cell_level": {},
        "global_scenario_level": {},
        "per_region_cell_level": {},
        "per_region_scenario_level": {},
        "_meta": {
            "n_cells_total": int(len(feas)),
            "n_unique_scenarios": n_unique_scenarios_global,
            "note": (
                "Cell-level statistics are over (region, tau, scenario) "
                "combinations; scenario-level statistics collapse tau "
                "within each unique scenario first (averaging baseline "
                "and treatment IPR/distance across tau) before computing "
                "descriptive statistics. Cell-level reflects granularity; "
                "scenario-level respects independence."
            ),
        },
    }

    def _cell_pivot(d: pd.DataFrame, value: str) -> pd.DataFrame:
        return d.pivot_table(
            index=["region", "threshold", "scenario_id"],
            columns="algorithm",
            values=value,
        )

    piv_ipr_cell = _cell_pivot(feas, "ipr")
    piv_dist_cell = _cell_pivot(feas, "total_distance_m")
    piv_time_cell = _cell_pivot(feas, "search_time_s")

    out["global_cell_level"]["ipr_reduction_mult_vs_base"] = _paired_for(
        piv_ipr_cell, "base_astar", "risk_astar_mult",
        "IPR cell-level: Risk-A* mult vs base A*",
    )
    out["global_cell_level"]["distance_overhead_mult_vs_base"] = _paired_for(
        piv_dist_cell, "base_astar", "risk_astar_mult",
        "Distance cell-level: Risk-A* mult vs base A*",
    )
    out["global_cell_level"]["search_time_mult_vs_base"] = _paired_for(
        piv_time_cell, "base_astar", "risk_astar_mult",
        "Search time cell-level: Risk-A* mult vs base A*",
    )
    out["global_cell_level"]["ipr_mult_vs_additive"] = _paired_for(
        piv_ipr_cell, "risk_astar_additive", "risk_astar_mult",
        "IPR cell-level: Risk-A* mult vs Risk-A* additive",
    )

    piv_ipr_scn = _scenario_level_pivot(feas, "ipr")
    piv_dist_scn = _scenario_level_pivot(feas, "total_distance_m")
    piv_time_scn = _scenario_level_pivot(feas, "search_time_s")

    out["global_scenario_level"]["ipr_reduction_mult_vs_base"] = _paired_for(
        piv_ipr_scn, "base_astar", "risk_astar_mult",
        "IPR scenario-level: Risk-A* mult vs base A*",
    )
    out["global_scenario_level"]["distance_overhead_mult_vs_base"] = _paired_for(
        piv_dist_scn, "base_astar", "risk_astar_mult",
        "Distance scenario-level: Risk-A* mult vs base A*",
    )
    out["global_scenario_level"]["search_time_mult_vs_base"] = _paired_for(
        piv_time_scn, "base_astar", "risk_astar_mult",
        "Search time scenario-level: Risk-A* mult vs base A*",
    )
    out["global_scenario_level"]["ipr_mult_vs_additive"] = _paired_for(
        piv_ipr_scn, "risk_astar_additive", "risk_astar_mult",
        "IPR scenario-level: Risk-A* mult vs Risk-A* additive",
    )

    for region in feas["region"].unique():
        r_df = feas[feas["region"] == region]
        n_cells = int(len(r_df) // r_df["algorithm"].nunique())
        n_scenarios = int(r_df["scenario_id"].nunique())

        piv_ipr_c = r_df.pivot_table(
            index=["threshold", "scenario_id"], columns="algorithm", values="ipr"
        )
        piv_dist_c = r_df.pivot_table(
            index=["threshold", "scenario_id"], columns="algorithm",
            values="total_distance_m",
        )
        out["per_region_cell_level"][region] = {
            "n_cells": n_cells,
            "n_unique_scenarios": n_scenarios,
            "ipr_reduction_mult_vs_base": _paired_for(
                piv_ipr_c, "base_astar", "risk_astar_mult",
                f"IPR cell-level reduction in {region}",
            ),
            "distance_overhead_mult_vs_base": _paired_for(
                piv_dist_c, "base_astar", "risk_astar_mult",
                f"Distance cell-level overhead in {region}",
            ),
        }

        piv_ipr_s = _scenario_level_pivot(feas, "ipr", region=region)
        piv_dist_s = _scenario_level_pivot(feas, "total_distance_m", region=region)
        out["per_region_scenario_level"][region] = {
            "n_unique_scenarios": n_scenarios,
            "ipr_reduction_mult_vs_base": _paired_for(
                piv_ipr_s, "base_astar", "risk_astar_mult",
                f"IPR scenario-level reduction in {region}",
            ),
            "distance_overhead_mult_vs_base": _paired_for(
                piv_dist_s, "base_astar", "risk_astar_mult",
                f"Distance scenario-level overhead in {region}",
            ),
        }

    out["feasibility"] = {
        "total_rows": int(len(df)),
        "feasible_rows": int(len(feas)),
        "feasibility_rate": (
            float(len(feas) / len(df)) if len(df) > 0 else 0.0
        ),
        "per_algorithm": {
            algo: {
                "total": int(len(df[df["algorithm"] == algo])),
                "feasible": int(len(feas[feas["algorithm"] == algo])),
            }
            for algo in df["algorithm"].unique()
        },
    }

    if env_csv.exists():
        env_df = pd.read_csv(env_csv)
        out["env_stats_summary"] = {
            "lsq_rows": int(len(env_df[env_df["structure"] == "lsq"])),
            "lsg_rows": int(len(env_df[env_df["structure"] == "lsg"])),
            "mean_rmse_lsq_vs_lsg": (
                float(env_df.loc[env_df["structure"] == "lsq", "rmse_vs_lsg"]
                      .dropna().mean())
                if len(env_df[env_df["structure"] == "lsq"]) > 0
                else None
            ),
        }

    return out


def main(results_dir: Path = Path("results/calgary")) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    stats_out = compute(results_dir)
    out_path = results_dir / "statistics.json"
    out_path.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    rd = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/calgary")
    main(rd)
