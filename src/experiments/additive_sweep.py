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
)
from experiments.scenarios import load_scenarios
from pathfinding.cost_functions import CostFunctionType
from pathfinding.risk_a_star import RiskAStar, StandardAStar
from quadtree.layered_sampling_quadtree import LayeredSamplingQuadtree

logger = logging.getLogger(__name__)


def run_region(region: str, threshold: float, weights: list[float],
               max_depth: int) -> list[dict]:
    lsq_dir = lsq_cache_path(region, threshold, max_depth)
    if not (lsq_dir / "layered_metadata.json").exists():
        logger.warning(f"LSQ cache not found at {lsq_dir}; skipping {region}")
        return []
    lsq = LayeredSamplingQuadtree(sampler=None)
    lsq.load(lsq_dir)
    logger.info(f"Loaded LSQ: {region} tau={threshold}")

    rows: list[dict] = []
    for scen in [s for s in load_scenarios() if s.region == region]:
        start = find_passable_point(lsq, scen.start) or scen.start
        end = find_passable_point(lsq, scen.end) or scen.end

        base = StandardAStar(lsq=lsq)
        try:
            base_res = base.find_path_from_points(start, end)
            base_ipr = compute_ipr(base_res.path) if base_res.path else 0.0
            base_dist = float(base_res.total_distance or 0.0)
        except ValueError:
            logger.warning(f"base_astar failed on {scen.id}")
            continue

        for w in weights:
            pf = RiskAStar(
                lsq=lsq,
                cost_function_type=CostFunctionType.ADDITIVE,
                additive_weight=w,
            )
            try:
                res = pf.find_path_from_points(start, end)
                feas = res.path is not None
                ipr = compute_ipr(res.path) if res.path else 0.0
                dist = float(res.total_distance or 0.0)
            except ValueError:
                feas, ipr, dist = False, 0.0, 0.0

            ipr_red = 100.0 * (base_ipr - ipr) / base_ipr if base_ipr > 0 else 0.0
            dist_oh = 100.0 * (dist - base_dist) / base_dist if base_dist > 0 else 0.0
            rows.append({
                "region": region,
                "threshold": f"{threshold:.2f}",
                "scenario_id": scen.id,
                "weight_m": w,
                "feasible": feas,
                "base_ipr": f"{base_ipr:.4f}",
                "ipr": f"{ipr:.4f}",
                "ipr_reduction_pct": f"{ipr_red:.2f}",
                "base_distance_m": f"{base_dist:.2f}",
                "distance_m": f"{dist:.2f}",
                "distance_overhead_pct": f"{dist_oh:.2f}",
            })
            logger.info(f"  {scen.id} w={w:g}: IPR_red={ipr_red:.1f}% oh={dist_oh:.2f}%")
    return rows


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", nargs="+", default=list(REGIONS.keys()))
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--weights", nargs="+", type=float,
                        default=[1, 10, 100, 1000, 10000, 100000])
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--results-dir", type=Path,
                        default=RESULTS_DIR / "additive_sweep")
    args = parser.parse_args()

    all_rows: list[dict] = []
    for region in args.regions:
        all_rows.extend(run_region(region, args.threshold, args.weights,
                                   args.max_depth))
    if not all_rows:
        raise SystemExit("No rows produced")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = args.results_dir / "additive_results.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {out}")


if __name__ == "__main__":
    main()
