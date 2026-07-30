from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

from config.regions import REGIONS
from experiments.runner import (
    RESULTS_DIR,
    compute_ipr,
    find_passable_point,
    lsq_cache_path,
    max_risk_along_path,
)
from experiments.scenarios import load_scenarios
from pathfinding.cost_functions import CostFunctionType
from pathfinding.risk_a_star import RiskAStar, StandardAStar
from quadtree.layered_sampling_quadtree import LayeredSamplingQuadtree

logger = logging.getLogger(__name__)


def run_sweep(
    region: str,
    threshold: float,
    k_r_values: list[float],
    max_depth: int,
    results_dir: Path,
) -> None:
    lsq_dir = lsq_cache_path(region, threshold, max_depth)
    if not (lsq_dir / "layered_metadata.json").exists():
        raise SystemExit(
            f"LSQ cache not found at {lsq_dir}. Build it first via "
            f"`python -m experiments.runner --regions {region} --thresholds {threshold}`"
        )
    lsq = LayeredSamplingQuadtree(sampler=None)
    lsq.load(lsq_dir)
    logger.info(
        f"Loaded LSQ: {region} tau={threshold} ({sum(l.node_count for l in lsq.layers)} nodes)"
    )

    scenarios = [s for s in load_scenarios() if s.region == region]
    if not scenarios:
        raise SystemExit(f"No scenarios found for region {region}")

    rows: list[dict] = []
    for scen in scenarios:
        start = find_passable_point(lsq, scen.start) or scen.start
        end = find_passable_point(lsq, scen.end) or scen.end

        base = StandardAStar(lsq=lsq)
        try:
            base_res = base.find_path_from_points(start, end)
            base_ipr = compute_ipr(base_res.path) if base_res.path else 0.0
            base_dist = float(base_res.total_distance or 0.0)
            base_nodes = int(base_res.num_nodes or 0)
            base_time = float(base_res.search_time)
            base_feas = base_res.path is not None
        except ValueError as e:
            logger.warning(f"base_astar failed on {scen.id}: {e}")
            base_ipr = 0.0
            base_dist = 0.0
            base_nodes = 0
            base_time = 0.0
            base_feas = False

        for k_r in k_r_values:
            pf = RiskAStar(
                lsq=lsq,
                cost_function_type=CostFunctionType.SCHOPFERER,
                k_r=k_r,
            )
            try:
                res = pf.find_path_from_points(start, end)
                feas = res.path is not None
                ipr = compute_ipr(res.path) if res.path else 0.0
                dist = float(res.total_distance or 0.0)
                nodes = int(res.num_nodes or 0)
                tsec = float(res.search_time)
                max_r = max_risk_along_path(res.path) if res.path else None
            except ValueError as e:
                logger.warning(f"risk_astar_mult K_R={k_r} failed on {scen.id}: {e}")
                feas = False
                ipr = 0.0
                dist = 0.0
                nodes = 0
                tsec = 0.0
                max_r = None

            ipr_red = 100.0 * (base_ipr - ipr) / base_ipr if base_ipr > 0 else 0.0
            dist_oh = 100.0 * (dist - base_dist) / base_dist if base_dist > 0 else 0.0

            rows.append(
                {
                    "region": region,
                    "threshold": f"{threshold:.2f}",
                    "scenario_id": scen.id,
                    "k_r": k_r,
                    "feasible": feas,
                    "base_ipr": f"{base_ipr:.4f}",
                    "ipr": f"{ipr:.4f}",
                    "ipr_reduction_pct": f"{ipr_red:.2f}",
                    "base_distance_m": f"{base_dist:.2f}",
                    "distance_m": f"{dist:.2f}",
                    "distance_overhead_pct": f"{dist_oh:.2f}",
                    "nodes_expanded": nodes,
                    "search_time_s": f"{tsec:.4f}",
                    "max_risk_along_path": f"{max_r:.4f}" if max_r is not None else "",
                }
            )
            logger.info(
                f"  {scen.id} K_R={k_r}: IPR_red={ipr_red:.1f}% dist_oh={dist_oh:.2f}%"
            )

    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"kr_results_{region}_tau{threshold:.2f}.csv"
    if not rows:
        logger.warning("No rows produced")
        return
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    logger.info(f"Wrote {len(rows)} rows to {out_path}")

    combined_path = results_dir / "kr_results.csv"
    combined_rows: list[dict] = []
    fieldnames: list[str] | None = None
    for part in sorted(results_dir.glob("kr_results_*_tau*.csv")):
        with open(part, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if fieldnames is None:
                fieldnames = list(reader.fieldnames or [])
            combined_rows.extend(reader)
    with open(combined_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0].keys()))
        w.writeheader()
        w.writerows(combined_rows)
    logger.info(f"Rebuilt {combined_path} with {len(combined_rows)} rows")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", default="bow_valley")
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument(
        "--k-r-values", nargs="+", type=float, default=[1, 2, 5, 10, 20, 50]
    )
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument(
        "--results-dir", type=Path, default=RESULTS_DIR / "kr_sweep"
    )
    args = parser.parse_args()
    if args.region not in REGIONS:
        raise SystemExit(f"Unknown region {args.region}. Available: {list(REGIONS.keys())}")
    run_sweep(
        region=args.region,
        threshold=args.threshold,
        k_r_values=args.k_r_values,
        max_depth=args.max_depth,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
