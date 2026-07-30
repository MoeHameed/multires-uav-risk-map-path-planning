from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = REPO_ROOT / "results" / "generated_tables"

MERCATOR_SCALE_51N = 1.589


def _write_both(path_name: str, content: str) -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / path_name).write_text(content, encoding="utf-8")


_REGION_LABELS = {
    "calgary_small": "calgary\\_small",
    "calgary": "calgary",
    "calgary_banff_corridor": "calgary--banff corridor",
    "bow_valley": "bow valley",
    "fort_mac": "fort McMurray",
    "southern_alberta": "southern Alberta",
}


_REGION_SUMMARY = {
    "calgary_small": {
        "extent": "$5\\times 5$",
        "altitudes": "60, 120",
        "dominant": "dense downtown core",
    },
    "calgary": {
        "extent": "$20\\times 20$",
        "altitudes": "30--120",
        "dominant": "urban grid",
    },
    "calgary_banff_corridor": {
        "extent": "$150\\times 50$",
        "altitudes": "30--120",
        "dominant": "urban $\\to$ foothills $\\to$ townsites",
    },
    "bow_valley": {
        "extent": "$35\\times 35$",
        "altitudes": "30--150",
        "dominant": "mountain valley, two townsites",
    },
}


def _fmt(x, precision: int = 2) -> str:
    if x is None:
        return "--"
    if isinstance(x, float) and (x != x):
        return "--"
    return f"{x:.{precision}f}"


def _label(region: str) -> str:
    return _REGION_LABELS.get(region, region.replace("_", "\\_"))


_TEX_REGION_LABELS = {
    "bow_valley": "Bow Valley",
    "calgary": "Calgary",
    "calgary_banff_corridor": "Corridor",
    "calgary_small": "Calgary\\_small",
}
_TEX_REGION_ORDER = [
    "bow_valley",
    "calgary",
    "calgary_banff_corridor",
    "calgary_small",
]


def _tex_label(region: str) -> str:
    return _TEX_REGION_LABELS.get(region, region.replace("_", "\\_"))


def _tex_id(scenario_id: str) -> str:
    return scenario_id.replace("_", "\\_\\allowbreak ")


def scenario_corpus_table(scenarios, paths_df: pd.DataFrame) -> str:
    lengths: dict[str, float] = {}
    for scenario_id, group in paths_df.groupby("scenario_id"):
        values = group["straight_line_distance_m"].dropna().unique()
        if len(values) > 1:
            logger.warning(
                "straight_line_distance_m is not constant for %s: %s",
                scenario_id,
                sorted(float(v) for v in values),
            )
        lengths[str(scenario_id)] = float(values.min())

    ordered = sorted(
        scenarios,
        key=lambda s: (
            _TEX_REGION_ORDER.index(s.region)
            if s.region in _TEX_REGION_ORDER
            else len(_TEX_REGION_ORDER),
            s.id,
        ),
    )

    rows = []
    for s in ordered:
        length_m = lengths.get(s.id)
        if length_m is None:
            logger.warning("no straight-line length in paths.csv for %s", s.id)
            length_m = float("nan")
        cross = s.start.z != s.end.z
        rows.append({
            "region": _tex_label(s.region),
            "id": _tex_id(s.id),
            "start_z": s.start.z,
            "end_z": s.end.z,
            "kind": "Cross-altitude" if cross else "In-layer",
            "proj_km": length_m / 1000.0,
            "ground_km": length_m / 1000.0 / MERCATOR_SCALE_51N,
        })

    n_cross = sum(1 for r in rows if r["kind"] == "Cross-altitude")
    n_layer = len(rows) - n_cross
    logger.info(
        "scenario corpus: %d scenarios, %d in-layer, %d cross-altitude",
        len(rows), n_layer, n_cross,
    )

    caption = (
        f"Evaluation scenario corpus: the {len(rows)} fixed start--end "
        f"scenarios used throughout Section~\\ref{{sec:results}}, "
        f"{n_layer} in-layer and {n_cross} cross-altitude. A scenario is "
        "cross-altitude when its start and end altitudes differ, so that the "
        "planner must use the vertical edges between LSQ layers. Altitudes "
        "are metres above ground level. The straight-line length is the "
        "Euclidean start--end separation, reported both in the EPSG:3857 "
        "planning projection and as the ground equivalent obtained by "
        "dividing by the Web Mercator scale factor of "
        f"{MERCATOR_SCALE_51N:.3f} at the evaluation latitude of "
        "approximately 51$^{\\circ}$N. Full start and end coordinates are "
        "distributed with the released code."
    )

    tex = [
        r"\begin{table}[H]",
        rf"\caption{{{caption}\label{{tabA1}}}}",
        r"\begin{adjustwidth}{-\extralength}{0cm}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabularx}{\fulllength}{CCCCCCC}",
        r"\toprule",
        r"\textbf{Region} & \textbf{Scenario ID} & \textbf{Start (m AGL)} "
        r"& \textbf{End (m AGL)} & \textbf{Type} "
        r"& \textbf{Projected Length (km, EPSG:3857)} "
        r"& \textbf{Ground Length (km, Projected $/$ "
        rf"{MERCATOR_SCALE_51N:.3f})}} \\",
        r"\midrule",
    ]
    for r in rows:
        tex.append(
            f"{r['region']} & {r['id']} & {r['start_z']:.0f} & {r['end_z']:.0f} "
            f"& {r['kind']} & {r['proj_km']:.2f} & {r['ground_km']:.2f} \\\\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabularx}",
        r"\end{adjustwidth}",
        r"\end{table}",
        "",
    ]
    return "\n".join(tex)


def region_summary_table(env_df: pd.DataFrame, paths_df: pd.DataFrame) -> str:
    regions = list(env_df["region"].unique()) if len(env_df) else []
    rows = []
    for region in regions:
        meta = _REGION_SUMMARY.get(region, {
            "extent": "--", "altitudes": "--", "dominant": "--"
        })
        scen_ids = paths_df[paths_df["region"] == region]["scenario_id"].unique()
        rows.append({
            "region": _label(region),
            "extent": meta["extent"],
            "altitudes": meta["altitudes"],
            "scenarios": len(scen_ids),
            "dominant": meta["dominant"],
        })

    tex = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Region overview for the evaluation. Extent in km; altitudes are m AGL. "
        r"Scenario counts include both in-layer and cross-altitude paths.}",
        r"\label{tab:region_summary}",
        r"\begin{tabular}{|l|c|l|c|l|}",
        r"\hline",
        r"\textbf{Region} & \textbf{Extent (km)} & \textbf{Altitudes} "
        r"& \textbf{Scen.} & \textbf{Dominant feature mix} \\",
        r"\hline",
    ]
    for r in rows:
        tex.append(
            f"{r['region']} & {r['extent']} & {r['altitudes']} & {r['scenarios']} "
            f"& {r['dominant']} \\\\"
        )
        tex.append(r"\hline")
    tex += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(tex)


def env_stats_table(env_df: pd.DataFrame, leaf_summary: pd.DataFrame | None = None) -> str:
    lsq = env_df[env_df["structure"] == "lsq"]
    lsg = env_df[env_df["structure"] == "lsg"]

    rows = []
    for region in env_df["region"].unique():
        r_lsg = lsg[lsg["region"] == region]
        lsg_nodes = int(r_lsg["node_count"].iloc[0]) if len(r_lsg) else 0
        lsg_time = float(r_lsg["build_time_s"].iloc[0]) if len(r_lsg) else 0.0
        r_lsq = lsq[lsq["region"] == region]
        for _, row in r_lsq.sort_values("threshold").iterrows():
            entry = {
                "region": _label(region),
                "tau": float(row["threshold"]),
                "lsq_nodes": int(row["node_count"]),
                "lsq_build_s": float(row["build_time_s"]),
                "rmse": float(row.get("rmse_vs_lsg", float("nan"))),
                "lsg_nodes": lsg_nodes,
                "lsg_build_s": lsg_time,
                "leaf_min_m": None,
                "leaf_max_m": None,
                "risk_range": None,
            }
            if leaf_summary is not None and len(leaf_summary):
                ls = leaf_summary[
                    (leaf_summary["region"] == region)
                    & (abs(leaf_summary["threshold"] - row["threshold"]) < 1e-3)
                ]
                if len(ls):
                    entry["leaf_min_m"] = float(ls["leaf_size_min_m"].iloc[0])
                    entry["leaf_max_m"] = float(ls["leaf_size_max_m"].iloc[0])
                    entry["risk_range"] = float(ls["risk_dynamic_range"].iloc[0])
            rows.append(entry)

    tex = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\caption{Environment generation statistics per region and CV threshold "
        r"$\tau_{CV}$: LSQ leaf count, build time, RMSE against the Layered Square Grid "
        r"(LSG) reference, and the LSG cell count. Per-region leaf-size and "
        r"risk-dynamic-range numbers are quoted inline in the prose since they depend on "
        r"region but not $\tau_{CV}$.}",
        r"\label{tab:env_stats}",
        r"\begin{tabular}{|l|c|r|r|r|r|}",
        r"\hline",
        r"\textbf{Region} & $\tau_{CV}$ & \textbf{LSQ nodes} "
        r"& \textbf{$t_b$ (s)} & \textbf{RMSE} & \textbf{LSG nodes} \\",
        r"\hline",
    ]
    for r in rows:
        tex.append(
            f"{r['region']} & {r['tau']:.2f} & {r['lsq_nodes']:,} "
            f"& {r['lsq_build_s']:.1f} & {_fmt(r['rmse'], 4)} "
            f"& {r['lsg_nodes']:,} \\\\"
        )
        tex.append(r"\hline")
    tex += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(tex)


def paths_stats_table(stats: dict) -> str:
    per_region_cell = stats.get("per_region_cell_level", {})
    per_region_scn = stats.get("per_region_scenario_level", {})
    g_cell = stats.get("global_cell_level", {})
    g_scn = stats.get("global_scenario_level", {})

    tex = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption[Paired comparison summary, cell- and scenario-level]{"
        r"Paired comparison summary across feasible scenarios, per region. "
        r"Each region reports two rows: \emph{cell-level} aggregates over "
        r"(region, $\tau_{CV}$, scenario) combinations; \emph{scenario-level} "
        r"first collapses $\tau_{CV}$ within each unique scenario (averaging "
        r"baseline and treatment), then aggregates over scenarios. The two "
        r"granularities differ in what they treat as independent. Mean "
        r"percentage difference for IPR (Risk-A* multiplicative vs.\ base "
        r"A*) and the corresponding distance overhead; positive IPR means "
        r"the multiplicative cost achieved a lower-risk path; positive "
        r"distance overhead means a longer path.}",
        r"\label{tab:paths_stats}",
        r"\begin{tabular}{|l|l|c|r|r|r|}",
        r"\hline",
        r"\textbf{Region} & \textbf{Granularity} & $n$ "
        r"& \textbf{IPR red.\ (\%)} & \textbf{IPR range} "
        r"& \textbf{dist.\ overhead (\%)} \\",
        r"\hline",
    ]
    for region in per_region_cell.keys():
        payload_cell = per_region_cell.get(region, {})
        payload_scn = per_region_scn.get(region, {})
        ipr_c = payload_cell.get("ipr_reduction_mult_vs_base", {})
        dist_c = payload_cell.get("distance_overhead_mult_vs_base", {})
        ipr_s = payload_scn.get("ipr_reduction_mult_vs_base", {})
        dist_s = payload_scn.get("distance_overhead_mult_vs_base", {})

        if ipr_c.get("feasible"):
            rng_c = (
                f"[{_fmt(ipr_c.get('pct_diff_min', float('nan')), 1)}, "
                f"{_fmt(ipr_c.get('pct_diff_max', float('nan')), 1)}]"
            )
            tex.append(
                f"{_label(region)} & cell-level & {ipr_c.get('n', 0)} "
                f"& {_fmt(ipr_c.get('pct_diff_mean', float('nan')), 1)} & {rng_c} "
                f"& {_fmt(-dist_c.get('pct_diff_mean', float('nan')), 1)} \\\\"
            )
        if ipr_s.get("feasible"):
            rng_s = (
                f"[{_fmt(ipr_s.get('pct_diff_min', float('nan')), 1)}, "
                f"{_fmt(ipr_s.get('pct_diff_max', float('nan')), 1)}]"
            )
            tex.append(
                f"          & scenario-level & {ipr_s.get('n', 0)} "
                f"& {_fmt(ipr_s.get('pct_diff_mean', float('nan')), 1)} & {rng_s} "
                f"& {_fmt(-dist_s.get('pct_diff_mean', float('nan')), 1)} \\\\"
            )
        tex.append(r"\hline")
    ipr_gc = g_cell.get("ipr_reduction_mult_vs_base", {})
    dist_gc = g_cell.get("distance_overhead_mult_vs_base", {})
    ipr_gs = g_scn.get("ipr_reduction_mult_vs_base", {})
    dist_gs = g_scn.get("distance_overhead_mult_vs_base", {})
    if ipr_gc.get("feasible"):
        rng = (
            f"[{_fmt(ipr_gc.get('pct_diff_min', float('nan')), 1)}, "
            f"{_fmt(ipr_gc.get('pct_diff_max', float('nan')), 1)}]"
        )
        tex.append(
            f"\\textbf{{all regions}} & cell-level & {ipr_gc.get('n', 0)} "
            f"& {_fmt(ipr_gc.get('pct_diff_mean', float('nan')), 1)} & {rng} "
            f"& {_fmt(-dist_gc.get('pct_diff_mean', float('nan')), 1)} \\\\"
        )
    if ipr_gs.get("feasible"):
        rng = (
            f"[{_fmt(ipr_gs.get('pct_diff_min', float('nan')), 1)}, "
            f"{_fmt(ipr_gs.get('pct_diff_max', float('nan')), 1)}]"
        )
        tex.append(
            f"               & scenario-level & {ipr_gs.get('n', 0)} "
            f"& {_fmt(ipr_gs.get('pct_diff_mean', float('nan')), 1)} & {rng} "
            f"& {_fmt(-dist_gs.get('pct_diff_mean', float('nan')), 1)} \\\\"
        )
    tex.append(r"\hline")
    tex += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(tex)


def kr_sensitivity_table(kr_df: pd.DataFrame) -> str:
    has_region = "region" in kr_df.columns and kr_df["region"].nunique() > 1
    if has_region:
        grouped = kr_df.groupby(["region", "k_r"]).agg(
            ipr_red_mean=("ipr_reduction_pct", "mean"),
            ipr_red_std=("ipr_reduction_pct", "std"),
            dist_oh_mean=("distance_overhead_pct", "mean"),
            dist_oh_std=("distance_overhead_pct", "std"),
            time_mean=("search_time_s", "mean"),
            nodes_mean=("nodes_expanded", "mean"),
            n=("scenario_id", "count"),
        ).reset_index().sort_values(["region", "k_r"])
        region_list = ", ".join(_label(r) for r in sorted(kr_df["region"].unique()))
        caption = (
            r"$K_R$ sensitivity sweep across regions ("
            + region_list
            + r"), multiplicative cost only. Mean (and SD across scenarios) of "
            r"IPR reduction, distance overhead, search time, and nodes expanded."
        )
    else:
        grouped = kr_df.groupby("k_r").agg(
            ipr_red_mean=("ipr_reduction_pct", "mean"),
            ipr_red_std=("ipr_reduction_pct", "std"),
            dist_oh_mean=("distance_overhead_pct", "mean"),
            dist_oh_std=("distance_overhead_pct", "std"),
            time_mean=("search_time_s", "mean"),
            nodes_mean=("nodes_expanded", "mean"),
            n=("scenario_id", "count"),
        ).reset_index().sort_values("k_r")
        region_present = (
            kr_df["region"].iloc[0] if "region" in kr_df.columns else "the region"
        )
        caption = (
            f"$K_R$ sensitivity sweep on the {region_present} region "
            r"($\tau_{CV}=0.30$), multiplicative cost only. Mean (and SD across "
            r"scenarios) of IPR reduction, distance overhead, search time, and "
            r"nodes expanded."
        )

    if has_region:
        tex = [
            r"\begin{table}[ht]",
            r"\centering",
            r"\small",
            rf"\caption{{{caption}}}",
            r"\label{tab:kr_sweep}",
            r"\begin{tabular}{|l|c|r|r|r|r|}",
            r"\hline",
            r"\textbf{Region} & \textbf{$K_R$} & \textbf{IPR red.\ (\%)} & "
            r"\textbf{dist.\ overhead (\%)} & \textbf{nodes exp.} & "
            r"\textbf{search time (s)} \\",
            r"\hline",
        ]
        prev_region = None
        for _, row in grouped.iterrows():
            region_label = (
                _label(row["region"]) if row["region"] != prev_region else ""
            )
            prev_region = row["region"]
            tex.append(
                f"{region_label} & {row['k_r']:.0f} "
                f"& {row['ipr_red_mean']:.1f} $\\pm$ {row['ipr_red_std']:.1f} "
                f"& {row['dist_oh_mean']:.2f} $\\pm$ {row['dist_oh_std']:.2f} "
                f"& {row['nodes_mean']:.0f} "
                f"& {row['time_mean']:.3f} \\\\"
            )
            tex.append(r"\hline")
    else:
        tex = [
            r"\begin{table}[ht]",
            r"\centering",
            r"\small",
            rf"\caption{{{caption}}}",
            r"\label{tab:kr_sweep}",
            r"\begin{tabular}{|c|r|r|r|r|}",
            r"\hline",
            r"\textbf{$K_R$} & \textbf{IPR red.\ (\%)} & "
            r"\textbf{dist.\ overhead (\%)} & \textbf{nodes exp.} & "
            r"\textbf{search time (s)} \\",
            r"\hline",
        ]
        for _, row in grouped.iterrows():
            tex.append(
                f"{row['k_r']:.0f} "
                f"& {row['ipr_red_mean']:.1f} $\\pm$ {row['ipr_red_std']:.1f} "
                f"& {row['dist_oh_mean']:.2f} $\\pm$ {row['dist_oh_std']:.2f} "
                f"& {row['nodes_mean']:.0f} "
                f"& {row['time_mean']:.3f} \\\\"
            )
            tex.append(r"\hline")
    tex += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(tex)


def write_all(results_dir: Path, tables_dir: Path = TABLES_DIR) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)

    env_csv = results_dir / "env_stats.csv"
    paths_csv = results_dir / "paths.csv"
    leaf_summary_csv = results_dir / "leaf_dumps" / "leaf_summary.csv"
    leaf_summary = (
        pd.read_csv(leaf_summary_csv) if leaf_summary_csv.exists() else None
    )

    if env_csv.exists() and paths_csv.exists():
        env_df = pd.read_csv(env_csv)
        paths_df = pd.read_csv(paths_csv)
        _write_both("region_summary_table.tex",
                    region_summary_table(env_df, paths_df))
        logger.info("Wrote region_summary_table.tex")
        _write_both("env_stats_table.tex",
                    env_stats_table(env_df, leaf_summary))
        logger.info("Wrote env_stats_table.tex")
        from experiments.scenarios import load_scenarios
        _write_both("scenario_corpus_table.tex",
                    scenario_corpus_table(load_scenarios(), paths_df))
        logger.info("Wrote scenario_corpus_table.tex")

    stats_path = results_dir / "statistics.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        _write_both("paths_stats_table.tex", paths_stats_table(stats))
        logger.info("Wrote paths_stats_table.tex")

    kr_csv = REPO_ROOT / "results" / "kr_sweep" / "kr_results.csv"
    if kr_csv.exists():
        kr_df = pd.read_csv(kr_csv)
        _write_both("kr_sensitivity_table.tex", kr_sensitivity_table(kr_df))
        logger.info("Wrote kr_sensitivity_table.tex")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = sys.argv[1:]
    results_dir = Path(args[0]) if args else Path("results/calgary")
    write_all(results_dir)
    print(f"Wrote tables from {results_dir} to {TABLES_DIR}")


if __name__ == "__main__":
    main()
