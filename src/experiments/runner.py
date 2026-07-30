from __future__ import annotations

import csv
import json
import logging
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from baseline.layered_uniform_grid import LayeredUniformGrid
from common.types import Point3D
from config.regions import REGIONS, RegionDefinition, get_bounds_3857
from experiments.scenarios import Scenario, load_scenarios
from pathfinding.cost_functions import CostFunctionType
from pathfinding.los_smoothing import los_smooth, path_length
from pathfinding.risk_a_star import (
    PathfindingResult,
    RiskAStar,
    StandardAStar,
    calculate_euclidean_distance,
)
from quadtree.layered_sampling_quadtree import (
    LayeredSamplingQuadtree,
    LayeredSamplingQuadtreeParams,
)
from quadtree.regular_grid_sampling import RegularGridSampling
from risk.risk_calculator import RiskCalculator

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

logger = logging.getLogger(__name__)


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"
LSQ_CACHE = DATA_ROOT / "lsq_cache"
LSG_CACHE = DATA_ROOT / "lsg_cache"
RESULTS_DIR = REPO_ROOT / "results"


@dataclass
class RunnerConfig:
    regions: list[str]
    thresholds: list[float]
    algorithms: list[str]
    k_r: float = 10.0
    max_depth: int = 6
    min_distance_threshold_m: float = 50.0
    lsg_target_cell_size_m: float = 500.0
    lsg_grid_size: Optional[int] = None
    lsg_populate_workers: int = 0
    los_step_m: float = 20.0


def lsg_dims_for_region(
    region: RegionDefinition, target_cell_size_m: float
) -> tuple[int, int]:
    width_m = region.width_km * 1000.0
    height_m = region.height_km * 1000.0
    size_x = max(8, int(round(width_m / target_cell_size_m)))
    size_y = max(8, int(round(height_m / target_cell_size_m)))
    return size_x, size_y


@dataclass
class PathRow:
    region: str
    threshold: float
    algorithm: str
    scenario_id: str
    scenario_desc: str
    feasible: bool
    num_nodes: int
    total_distance_m: float
    ipr: float
    search_time_s: float
    mean_risk: Optional[float]
    max_risk_along_path: Optional[float]
    los_num_nodes: int
    los_distance_m: float
    straight_line_distance_m: float


@dataclass
class EnvRow:
    region: str
    structure: str
    threshold: Optional[float]
    node_count: int
    build_time_s: float
    impassable_leaf_count: int
    rmse_vs_lsg: Optional[float]


def lsq_cache_path(region: str, threshold: float, max_depth: int) -> Path:
    return LSQ_CACHE / f"{region}_tau{threshold:.2f}_d{max_depth}"


def lsg_cache_path(region: str, size_x: int, size_y: int) -> Path:
    if size_x == size_y:
        return LSG_CACHE / f"{region}_N{size_x}.json"
    return LSG_CACHE / f"{region}_{size_x}x{size_y}.json"


def build_lsq(
    region: RegionDefinition, threshold: float, max_depth: int, min_distance_m: float,
    num_workers: int,
) -> LayeredSamplingQuadtree:
    bounds = get_bounds_3857(region)
    top_left = Point3D(x=bounds.x_min, y=bounds.y_max, z=float(region.altitudes[0]))
    bottom_right = Point3D(x=bounds.x_max, y=bounds.y_min, z=float(region.altitudes[0]))

    with RiskCalculator() as calc:
        sampler = RegularGridSampling(risk_calculator=calc, num_workers=1)
        lsq = LayeredSamplingQuadtree(sampler=sampler)
        params = LayeredSamplingQuadtreeParams(
            top_left=top_left,
            bottom_right=bottom_right,
            altitudes=list(region.altitudes),
            max_depth=max_depth,
            variation_threshold=threshold,
            min_distance_threshold=min_distance_m,
            sample_divisions=2,
        )
        lsq.build(params, num_workers=num_workers)
    return lsq


def build_lsg(
    region: RegionDefinition,
    size_x: int,
    size_y: int,
    altitude_step: float = 30.0,
    parallel_populate_workers: int = 0,
) -> LayeredUniformGrid:
    bounds = get_bounds_3857(region)
    top_left = Point3D(x=bounds.x_min, y=bounds.y_max, z=float(region.altitudes[0]))
    bottom_right = Point3D(x=bounds.x_max, y=bounds.y_min, z=float(region.altitudes[0]))

    num_layers = len(region.altitudes)
    step = region.altitudes[1] - region.altitudes[0] if num_layers > 1 else altitude_step

    lsg = LayeredUniformGrid(
        top_left=top_left,
        bottom_right=bottom_right,
        size_x=size_x,
        size_y=size_y,
        num_layers=num_layers,
        min_altitude=region.altitudes[0],
        altitude_step=step,
    )
    if parallel_populate_workers and parallel_populate_workers > 0:
        from baseline.parallel_populate import populate_lsg_parallel
        populate_lsg_parallel(lsg, num_workers=parallel_populate_workers)
    else:
        with RiskCalculator() as calc:
            lsg.populate_from_risk_calculator(calc)
    return lsg


def compute_lsq_lsg_rmse(lsq: LayeredSamplingQuadtree, lsg: LayeredUniformGrid) -> float:
    squared_errors: list[float] = []
    for layer in lsg.layers:
        for row in layer.grid:
            for cell in row:
                if cell is None or cell.risk_value is None:
                    continue
                node = lsq.find_node(cell.center)
                if node is None or node.risk_value is None:
                    continue
                squared_errors.append((node.risk_value - cell.risk_value) ** 2)
    if not squared_errors:
        return float("nan")
    return float(math.sqrt(sum(squared_errors) / len(squared_errors)))


def find_passable_point(
    lsq: LayeredSamplingQuadtree, point: Point3D, search_radius_m: float = 2000.0
) -> Optional[Point3D]:
    node = lsq.find_node(point)
    if node is not None and not node.is_impassable and node.risk_value is not None:
        return point

    best: tuple[float, Point3D] | None = None
    for n in lsq.iterate_all_nodes():
        if not n.is_leaf or n.is_impassable or n.risk_value is None:
            continue
        if abs(n.altitude - point.z) > 1e-3:
            continue
        d = math.sqrt(
            (n.center.x - point.x) ** 2 + (n.center.y - point.y) ** 2
        )
        if d <= search_radius_m and (best is None or d < best[0]):
            best = (d, n.center)
    return best[1] if best else None


ALGORITHM_FACTORIES: dict[str, callable] = {
    "base_astar": lambda lsq, k_r: StandardAStar(lsq=lsq),
    "risk_astar_additive": lambda lsq, k_r: RiskAStar(
        lsq=lsq, cost_function_type=CostFunctionType.ADDITIVE, k_r=k_r
    ),
    "risk_astar_mult": lambda lsq, k_r: RiskAStar(
        lsq=lsq, cost_function_type=CostFunctionType.SCHOPFERER, k_r=k_r
    ),
}


def run_scenario(
    lsq: LayeredSamplingQuadtree,
    scenario: Scenario,
    algorithm: str,
    k_r: float,
    los_step_m: float,
) -> tuple[PathfindingResult, Optional[list]]:
    pathfinder = ALGORITHM_FACTORIES[algorithm](lsq, k_r)
    start = find_passable_point(lsq, scenario.start) or scenario.start
    end = find_passable_point(lsq, scenario.end) or scenario.end
    try:
        result = pathfinder.find_path_from_points(start, end)
    except ValueError as e:
        logger.warning(f"Scenario {scenario.id}/{algorithm} failed: {e}")
        return (
            PathfindingResult(
                start_point=start,
                end_point=end,
                path=None,
                search_time=0.0,
                num_nodes=0,
            ),
            None,
        )
    smoothed_path: Optional[list] = None
    if result.path is not None and len(result.path) >= 3:
        smoothed_path = los_smooth(result.path, lsq, step_m=los_step_m)
    return result, smoothed_path


def compute_ipr(path) -> float:
    if path is None or len(path) < 2:
        return 0.0
    total = 0.0
    for u, v in zip(path[:-1], path[1:]):
        if u.risk_value is None or v.risk_value is None:
            continue
        r_edge = 0.5 * (u.risk_value + v.risk_value)
        dx = v.center.x - u.center.x
        dy = v.center.y - u.center.y
        dz = v.center.z - u.center.z
        d = (dx * dx + dy * dy + dz * dz) ** 0.5
        total += r_edge * d
    return float(total)


def max_risk_along_path(path) -> Optional[float]:
    vals = [n.risk_value for n in path if n.risk_value is not None]
    return max(vals) if vals else None


def write_path_csv(path: Path, rows: list[PathRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "region", "threshold", "algorithm", "scenario_id", "scenario_desc",
                "feasible", "num_nodes", "total_distance_m", "ipr",
                "search_time_s", "mean_risk", "max_risk_along_path",
                "los_num_nodes", "los_distance_m", "straight_line_distance_m",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.region, f"{r.threshold:.2f}", r.algorithm, r.scenario_id,
                    r.scenario_desc, r.feasible, r.num_nodes,
                    f"{r.total_distance_m:.2f}", f"{r.ipr:.4f}",
                    f"{r.search_time_s:.4f}",
                    f"{r.mean_risk:.4f}" if r.mean_risk is not None else "",
                    f"{r.max_risk_along_path:.4f}" if r.max_risk_along_path is not None else "",
                    r.los_num_nodes, f"{r.los_distance_m:.2f}",
                    f"{r.straight_line_distance_m:.2f}",
                ]
            )


def write_env_csv(path: Path, rows: list[EnvRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "region", "structure", "threshold", "node_count",
                "build_time_s", "impassable_leaf_count", "rmse_vs_lsg",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r.region, r.structure,
                    f"{r.threshold:.2f}" if r.threshold is not None else "",
                    r.node_count, f"{r.build_time_s:.2f}",
                    r.impassable_leaf_count,
                    f"{r.rmse_vs_lsg:.4f}" if r.rmse_vs_lsg is not None else "",
                ]
            )


def run(
    config: RunnerConfig,
    results_dir: Path = RESULTS_DIR,
    num_workers: int = 4,
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    path_rows: list[PathRow] = []
    env_rows: list[EnvRow] = []

    scenarios = load_scenarios()

    for region_name in config.regions:
        region = REGIONS[region_name]
        logger.info(f"=== Region: {region.name} ({region.width_km}x{region.height_km}km) ===")

        if config.lsg_grid_size is not None:
            size_x = size_y = config.lsg_grid_size
        else:
            size_x, size_y = lsg_dims_for_region(region, config.lsg_target_cell_size_m)
        lsg_path = lsg_cache_path(region.name, size_x, size_y)
        lsg_build = 0.0
        if lsg_path.exists():
            logger.info(f"Loading LSG cache: {lsg_path}")
            lsg = LayeredUniformGrid.load(lsg_path)
        else:
            t0 = time.perf_counter()
            lsg = build_lsg(
                region, size_x=size_x, size_y=size_y,
                parallel_populate_workers=config.lsg_populate_workers,
            )
            lsg_build = time.perf_counter() - t0
            lsg_path.parent.mkdir(parents=True, exist_ok=True)
            lsg.save(lsg_path)
            logger.info(
                f"Built LSG ({size_x}x{size_y}): {lsg.total_nodes} nodes in {lsg_build:.1f}s"
            )

        lsg_impassable = sum(
            1
            for layer in lsg.layers for row in layer.grid for cell in row
            if cell is not None and cell.risk_value is not None and cell.risk_value >= 1.0
        )
        env_rows.append(
            EnvRow(
                region=region.name, structure="lsg", threshold=None,
                node_count=lsg.total_nodes, build_time_s=lsg_build,
                impassable_leaf_count=lsg_impassable, rmse_vs_lsg=None,
            )
        )

        region_scenarios = [s for s in scenarios if s.region == region.name]
        for threshold in config.thresholds:
            lsq_path = lsq_cache_path(region.name, threshold, config.max_depth)
            lsq_meta = lsq_path / "layered_metadata.json"
            if lsq_meta.exists():
                logger.info(f"Loading LSQ cache: {lsq_path}")
                lsq = LayeredSamplingQuadtree(sampler=None)
                lsq.load(lsq_path)
                meta = json.loads(lsq_meta.read_text(encoding="utf-8"))
                build_time = float(meta.get("total_build_time", 0.0))
            else:
                logger.info(f"Building LSQ: {region.name} tau={threshold:.2f}")
                t0 = time.perf_counter()
                lsq = build_lsq(
                    region, threshold, config.max_depth,
                    config.min_distance_threshold_m, num_workers=num_workers,
                )
                build_time = time.perf_counter() - t0
                lsq.save(lsq_path)
                logger.info(
                    f"Built LSQ: {sum(l.node_count for l in lsq.layers)} nodes in {build_time:.1f}s"
                )

            total_nodes = sum(l.node_count for l in lsq.layers)
            impassable = sum(
                1
                for layer in lsq.layers
                for n in layer.iterate_leaves()
                if n.is_impassable
            )
            rmse = compute_lsq_lsg_rmse(lsq, lsg)
            env_rows.append(
                EnvRow(
                    region=region.name, structure="lsq", threshold=threshold,
                    node_count=total_nodes, build_time_s=build_time,
                    impassable_leaf_count=impassable, rmse_vs_lsg=rmse,
                )
            )

            for algo in config.algorithms:
                for scen in region_scenarios:
                    res, smoothed = run_scenario(lsq, scen, algo, config.k_r, config.los_step_m)
                    feasible = res.path is not None
                    los_nodes = len(smoothed) if smoothed else (res.num_nodes or 0)
                    los_dist = path_length(smoothed) if smoothed else (res.total_distance or 0.0)

                    path_rows.append(
                        PathRow(
                            region=region.name,
                            threshold=threshold,
                            algorithm=algo,
                            scenario_id=scen.id,
                            scenario_desc=scen.description,
                            feasible=feasible,
                            num_nodes=res.num_nodes or 0,
                            total_distance_m=float(res.total_distance or 0.0),
                            ipr=float(compute_ipr(res.path)) if res.path else 0.0,
                            search_time_s=float(res.search_time),
                            mean_risk=res.mean_risk,
                            max_risk_along_path=max_risk_along_path(res.path) if res.path else None,
                            los_num_nodes=los_nodes,
                            los_distance_m=los_dist,
                            straight_line_distance_m=scen.straight_line_distance_m,
                        )
                    )
                    logger.info(
                        f"  {algo}/{scen.id}: feasible={feasible} nodes={res.num_nodes or 0} "
                        f"dist={float(res.total_distance or 0):.1f}m IPR={compute_ipr(res.path) if res.path else 0:.3f}"
                    )

    write_path_csv(results_dir / "paths.csv", path_rows)
    write_env_csv(results_dir / "env_stats.csv", env_rows)
    logger.info(
        f"Wrote {len(path_rows)} path rows and {len(env_rows)} env rows to {results_dir}"
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--regions", nargs="+", default=["calgary_small"])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.2, 0.4, 0.6])
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["base_astar", "risk_astar_additive", "risk_astar_mult"],
    )
    parser.add_argument("--k-r", type=float, default=10.0)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument(
        "--lsg-target-cell-size-m", type=float, default=500.0,
        help="Target cell size for LSG (rectangular dims computed from this).",
    )
    parser.add_argument(
        "--lsg-grid-size", type=int, default=None,
        help="Override LSG with a square N (legacy; for cache reuse only).",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--lsg-populate-workers", type=int, default=0,
        help="Parallel processes for LSG populate (0 = single-threaded).",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    cfg = RunnerConfig(
        regions=args.regions,
        thresholds=args.thresholds,
        algorithms=args.algorithms,
        k_r=args.k_r,
        max_depth=args.max_depth,
        lsg_target_cell_size_m=args.lsg_target_cell_size_m,
        lsg_grid_size=args.lsg_grid_size,
        lsg_populate_workers=args.lsg_populate_workers,
    )
    run(cfg, results_dir=args.results_dir, num_workers=args.num_workers)
