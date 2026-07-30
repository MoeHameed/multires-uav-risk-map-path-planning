from __future__ import annotations

import argparse
import csv
import logging
import math
from pathlib import Path

from baseline.layered_uniform_grid import LayeredUniformGrid, UniformGridNode
from common.types import Point3D
from experiments.runner import RESULTS_DIR, compute_ipr
from experiments.scenarios import load_scenarios
from pathfinding.cost_functions import CostFunctionType
from pathfinding.risk_a_star import RiskAStar, StandardAStar

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
LSG_CACHE = REPO_ROOT / "data" / "lsg_cache"

LSG_FILES = {
    "bow_valley": "bow_valley_N50.json",
    "calgary": "calgary_N40.json",
    "calgary_banff_corridor": "calgary_banff_corridor_100x33.json",
    "calgary_small": "calgary_small_N20.json",
}


def _passable(n: UniformGridNode) -> bool:
    return n is not None and n.risk_value is not None and n.risk_value < 1.0


class LSGPlanningAdapter:

    def __init__(self, lug: LayeredUniformGrid):
        self.lug = lug

    def find_node(self, point: Point3D):
        return self.lug.find_node(point)

    def find_node_neighbors(self, node: UniformGridNode):
        return [n for n in self.lug.find_node_neighbors(node) if _passable(n)]


def find_passable_point_lsg(lug: LayeredUniformGrid, point: Point3D,
                            search_radius_m: float = 2000.0) -> Point3D | None:
    node = lug.find_node(point)
    if _passable(node):
        return point
    layer_idx = lug.find_pt_layer_idx(point)
    if layer_idx is None:
        return None
    best: tuple[float, Point3D] | None = None
    for row in lug.layers[layer_idx].grid:
        for n in row:
            if not _passable(n):
                continue
            d = math.hypot(n.center.x - point.x, n.center.y - point.y)
            if d <= search_radius_m and (best is None or d < best[0]):
                best = (d, n.center)
    return best[1] if best else None


def run_region(region: str, k_r: float) -> list[dict]:
    cache = LSG_CACHE / LSG_FILES[region]
    if not cache.exists():
        logger.warning(f"LSG cache missing: {cache}; skipping {region}")
        return []
    lug = LayeredUniformGrid.load(cache)
    env = LSGPlanningAdapter(lug)
    logger.info(f"Loaded LSG: {region} ({lug.total_nodes} cells)")

    rows: list[dict] = []
    for scen in [s for s in load_scenarios() if s.region == region]:
        start = find_passable_point_lsg(lug, scen.start) or scen.start
        end = find_passable_point_lsg(lug, scen.end) or scen.end

        results = {}
        for algo, pf in (
            ("base_astar", StandardAStar(lsq=env)),
            ("risk_astar_mult", RiskAStar(
                lsq=env, cost_function_type=CostFunctionType.SCHOPFERER, k_r=k_r)),
        ):
            try:
                res = pf.find_path_from_points(start, end)
                results[algo] = {
                    "feasible": res.path is not None,
                    "ipr": compute_ipr(res.path) if res.path else 0.0,
                    "dist": float(res.total_distance or 0.0),
                    "time": float(res.search_time),
                    "nodes": int(res.num_nodes or 0),
                }
            except ValueError as e:
                logger.warning(f"{algo} failed on {scen.id}: {e}")
                results[algo] = {"feasible": False, "ipr": 0.0, "dist": 0.0,
                                 "time": 0.0, "nodes": 0}

        b, m = results["base_astar"], results["risk_astar_mult"]
        ipr_red = 100.0 * (b["ipr"] - m["ipr"]) / b["ipr"] if b["ipr"] > 0 else 0.0
        dist_oh = 100.0 * (m["dist"] - b["dist"]) / b["dist"] if b["dist"] > 0 else 0.0
        rows.append({
            "region": region,
            "scenario_id": scen.id,
            "base_feasible": b["feasible"],
            "mult_feasible": m["feasible"],
            "base_ipr": f"{b['ipr']:.4f}",
            "mult_ipr": f"{m['ipr']:.4f}",
            "ipr_reduction_pct": f"{ipr_red:.2f}",
            "base_distance_m": f"{b['dist']:.2f}",
            "mult_distance_m": f"{m['dist']:.2f}",
            "distance_overhead_pct": f"{dist_oh:.2f}",
            "base_time_s": f"{b['time']:.4f}",
            "mult_time_s": f"{m['time']:.4f}",
            "base_nodes": b["nodes"],
            "mult_nodes": m["nodes"],
        })
        logger.info(f"  {scen.id}: red={ipr_red:.1f}% oh={dist_oh:.2f}% "
                    f"t_base={b['time']:.2f}s t_mult={m['time']:.2f}s")
    return rows


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    logger.setLevel(logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", nargs="+", default=list(LSG_FILES.keys()))
    parser.add_argument("--k-r", type=float, default=10.0)
    parser.add_argument("--results-dir", type=Path,
                        default=RESULTS_DIR / "lsg_paths")
    args = parser.parse_args()

    all_rows: list[dict] = []
    for region in args.regions:
        all_rows.extend(run_region(region, args.k_r))
    if not all_rows:
        raise SystemExit("No rows produced")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = args.results_dir / "lsg_paths.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {out}")


if __name__ == "__main__":
    main()
