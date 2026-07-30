import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

from pathfinding.risk_a_star import PathfindingResult

logger = logging.getLogger(__name__)


@dataclass
class PathComparison:

    baseline_result: PathfindingResult
    comparison_result: PathfindingResult
    distance_diff_m: float
    distance_diff_pct: float
    risk_diff: float
    risk_diff_pct: float
    time_diff_s: float
    time_diff_pct: float
    node_count_diff: int
    node_count_diff_pct: float

    def __str__(self) -> str:
        return (
            f"PathComparison(\n"
            f"  Distance: {self.distance_diff_m:+.1f}m ({self.distance_diff_pct:+.2f}%)\n"
            f"  Risk: {self.risk_diff:+.4f} ({self.risk_diff_pct:+.2f}%)\n"
            f"  Time: {self.time_diff_s:+.3f}s ({self.time_diff_pct:+.2f}%)\n"
            f"  Nodes: {self.node_count_diff:+d} ({self.node_count_diff_pct:+.2f}%)\n"
            f")"
        )


def compare_paths(
    baseline: PathfindingResult,
    comparison: PathfindingResult,
    baseline_name: str = "Baseline",
    comparison_name: str = "Comparison",
) -> PathComparison:
    if baseline.path is None:
        raise ValueError(f"{baseline_name} path is None")
    if comparison.path is None:
        raise ValueError(f"{comparison_name} path is None")

    distance_diff_m = comparison.total_distance - baseline.total_distance
    distance_diff_pct = (
        (distance_diff_m / baseline.total_distance) * 100.0
        if baseline.total_distance > 0
        else 0.0
    )

    risk_diff = (
        (comparison.mean_risk - baseline.mean_risk)
        if comparison.mean_risk is not None and baseline.mean_risk is not None
        else 0.0
    )
    risk_diff_pct = (
        (risk_diff / baseline.mean_risk) * 100.0
        if baseline.mean_risk is not None and baseline.mean_risk > 0
        else 0.0
    )

    time_diff_s = comparison.search_time - baseline.search_time
    time_diff_pct = (
        (time_diff_s / baseline.search_time) * 100.0
        if baseline.search_time > 0
        else 0.0
    )

    node_count_diff = comparison.num_nodes - baseline.num_nodes
    node_count_diff_pct = (
        (node_count_diff / baseline.num_nodes) * 100.0
        if baseline.num_nodes > 0
        else 0.0
    )

    logger.info(
        f"{comparison_name} vs {baseline_name}: "
        f"distance={distance_diff_pct:+.2f}%, "
        f"risk={risk_diff_pct:+.2f}%, "
        f"time={time_diff_pct:+.2f}%"
    )

    return PathComparison(
        baseline_result=baseline,
        comparison_result=comparison,
        distance_diff_m=distance_diff_m,
        distance_diff_pct=distance_diff_pct,
        risk_diff=risk_diff,
        risk_diff_pct=risk_diff_pct,
        time_diff_s=time_diff_s,
        time_diff_pct=time_diff_pct,
        node_count_diff=node_count_diff,
        node_count_diff_pct=node_count_diff_pct,
    )


@dataclass
class PathStatistics:

    num_paths: int
    mean_distance: float
    std_distance: float
    mean_risk: float
    std_risk: float
    mean_search_time: float
    std_search_time: float
    mean_nodes: float
    std_nodes: float

    def __str__(self) -> str:
        return (
            f"PathStatistics(n={self.num_paths}):\n"
            f"  Distance: {self.mean_distance:.1f}m ± {self.std_distance:.1f}m\n"
            f"  Risk: {self.mean_risk:.4f} ± {self.std_risk:.4f}\n"
            f"  Time: {self.mean_search_time:.3f}s ± {self.std_search_time:.3f}s\n"
            f"  Nodes: {self.mean_nodes:.1f} ± {self.std_nodes:.1f}\n"
        )


def calculate_path_statistics(
    results: list[PathfindingResult],
) -> PathStatistics:
    if not results:
        raise ValueError("Results list is empty")

    valid_results = [r for r in results if r.path is not None]
    if not valid_results:
        raise ValueError("No valid paths found in results")

    if len(valid_results) < len(results):
        logger.warning(
            f"Filtered out {len(results) - len(valid_results)} results with None paths"
        )

    distances = [r.total_distance for r in valid_results]
    risks = [
        r.mean_risk for r in valid_results if r.mean_risk is not None
    ]
    times = [r.search_time for r in valid_results]
    node_counts = [r.num_nodes for r in valid_results]

    return PathStatistics(
        num_paths=len(valid_results),
        mean_distance=float(np.mean(distances)),
        std_distance=float(np.std(distances)),
        mean_risk=float(np.mean(risks)) if risks else 0.0,
        std_risk=float(np.std(risks)) if risks else 0.0,
        mean_search_time=float(np.mean(times)),
        std_search_time=float(np.std(times)),
        mean_nodes=float(np.mean(node_counts)),
        std_nodes=float(np.std(node_counts)),
    )


@dataclass
class AblationStudyResult:

    additive_stats: PathStatistics
    weighted_additive_stats: PathStatistics
    multiplicative_stats: PathStatistics
    num_paths: int

    def __str__(self) -> str:
        return (
            f"AblationStudyResult(n={self.num_paths}):\n"
            f"\nAdditive:\n{self.additive_stats}"
            f"\nWeighted Additive:\n{self.weighted_additive_stats}"
            f"\nMultiplicative:\n{self.multiplicative_stats}"
        )


def calculate_risk_distance_tradeoff(
    baseline: PathfindingResult,
    risk_aware: PathfindingResult,
) -> Optional[float]:
    if baseline.path is None or risk_aware.path is None:
        return None
    if baseline.mean_risk is None or risk_aware.mean_risk is None:
        return None

    distance_increase = risk_aware.total_distance - baseline.total_distance
    risk_reduction = baseline.mean_risk - risk_aware.mean_risk

    if risk_reduction <= 0:
        logger.warning("No risk reduction achieved by risk-aware pathfinding")
        return None

    tradeoff = distance_increase / risk_reduction
    return tradeoff


def calculate_path_efficiency(result: PathfindingResult) -> Optional[float]:
    if result.path is None:
        return None
    if result.mean_risk is None or result.total_distance is None:
        return None

    return result.total_distance * result.mean_risk


def print_path_comparison_table(
    comparisons: list[PathComparison],
    baseline_name: str = "Baseline",
    comparison_name: str = "Comparison",
) -> None:
    print(f"\n{'='*80}")
    print(f"Path Comparison: {comparison_name} vs {baseline_name}")
    print(f"{'='*80}")
    print(
        f"{'Path':<6} {'Distance Δ':<15} {'Risk Δ':<15} "
        f"{'Time Δ':<15} {'Nodes Δ':<15}"
    )
    print(f"{'-'*80}")

    for i, comp in enumerate(comparisons, 1):
        print(
            f"{i:<6} "
            f"{comp.distance_diff_pct:+6.2f}% ({comp.distance_diff_m:+7.1f}m)  "
            f"{comp.risk_diff_pct:+6.2f}% ({comp.risk_diff:+6.4f})  "
            f"{comp.time_diff_pct:+6.2f}% ({comp.time_diff_s:+6.3f}s)  "
            f"{comp.node_count_diff_pct:+6.2f}% ({comp.node_count_diff:+4d})"
        )

    distance_pcts = [c.distance_diff_pct for c in comparisons]
    risk_pcts = [c.risk_diff_pct for c in comparisons]
    time_pcts = [c.time_diff_pct for c in comparisons]
    node_pcts = [c.node_count_diff_pct for c in comparisons]

    print(f"{'-'*80}")
    print(
        f"{'Mean':<6} "
        f"{np.mean(distance_pcts):+6.2f}% ± {np.std(distance_pcts):5.2f}%  "
        f"{np.mean(risk_pcts):+6.2f}% ± {np.std(risk_pcts):5.2f}%  "
        f"{np.mean(time_pcts):+6.2f}% ± {np.std(time_pcts):5.2f}%  "
        f"{np.mean(node_pcts):+6.2f}% ± {np.std(node_pcts):5.2f}%"
    )
    print(f"{'='*80}\n")


def print_statistics_table(
    stats_list: list[tuple[str, PathStatistics]],
) -> None:
    print(f"\n{'='*90}")
    print("Pathfinding Statistics Summary")
    print(f"{'='*90}")
    print(
        f"{'Strategy':<20} {'Distance (m)':<18} {'Risk':<18} "
        f"{'Time (s)':<18} {'Nodes':<15}"
    )
    print(f"{'-'*90}")

    for name, stats in stats_list:
        print(
            f"{name:<20} "
            f"{stats.mean_distance:7.1f} ± {stats.std_distance:5.1f}  "
            f"{stats.mean_risk:6.4f} ± {stats.std_risk:6.4f}  "
            f"{stats.mean_search_time:6.3f} ± {stats.std_search_time:5.3f}  "
            f"{stats.mean_nodes:6.1f} ± {stats.std_nodes:5.1f}"
        )

    print(f"{'='*90}\n")
