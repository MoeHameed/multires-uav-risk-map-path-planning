import logging
import math
from dataclasses import dataclass
from time import perf_counter
from typing import Optional

from common.types import Point3D
from pathfinding.a_star import AStar
from pathfinding.cost_functions import (
    CostFunctionType,
    calculate_edge_cost,
    calculate_heuristic_cost,
)
from quadtree.layered_sampling_quadtree import LayeredSamplingQuadtree
from quadtree.quadtree_node import QuadtreeNode

logger = logging.getLogger(__name__)


def calculate_euclidean_distance(p1: Point3D, p2: Point3D) -> float:
    dx = p2.x - p1.x
    dy = p2.y - p1.y
    dz = p2.z - p1.z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


@dataclass
class PathfindingResult:

    start_point: Point3D
    end_point: Point3D
    path: Optional[list[QuadtreeNode]]
    search_time: float
    num_nodes: int
    total_distance: Optional[float] = None
    total_risk: Optional[float] = None
    mean_risk: Optional[float] = None
    max_risk: Optional[float] = None
    cost_function: Optional[CostFunctionType] = None

    def __str__(self) -> str:
        if self.path is None:
            return f"PathfindingResult(No path found, search_time={self.search_time:.3f}s)"

        mr = f"{self.mean_risk:.4f}" if self.mean_risk is not None else "N/A"
        xr = f"{self.max_risk:.4f}" if self.max_risk is not None else "N/A"
        return (
            f"PathfindingResult("
            f"nodes={self.num_nodes}, "
            f"distance={self.total_distance:.1f}m, "
            f"mean_risk={mr}, "
            f"max_risk={xr}, "
            f"time={self.search_time:.3f}s, "
            f"cost_fn={self.cost_function.value if self.cost_function else 'unknown'}"
            f")"
        )


class RiskAStar(AStar[QuadtreeNode]):

    def __init__(
        self,
        lsq: LayeredSamplingQuadtree,
        cost_function_type: CostFunctionType = CostFunctionType.SCHOPFERER,
        k_r: float = 10.0,
        additive_weight: float = 1.0,
    ):
        self.lsq = lsq
        self.cost_function_type = cost_function_type
        self.k_r = k_r
        self.additive_weight = additive_weight

        logger.info(
            f"Initialized RiskAStar with cost_function={cost_function_type.value}, "
            f"K_R={k_r}"
        )

    def heuristic_cost_estimate(
        self, current: QuadtreeNode, goal: QuadtreeNode
    ) -> float:
        distance = calculate_euclidean_distance(current.center, goal.center)
        return calculate_heuristic_cost(distance, self.cost_function_type)

    def distance_between(self, n1: QuadtreeNode, n2: QuadtreeNode) -> float:
        distance = calculate_euclidean_distance(n1.center, n2.center)
        return calculate_edge_cost(
            n1, n2, distance, self.cost_function_type, self.k_r,
            additive_weight=self.additive_weight,
        )

    def neighbors(self, node: QuadtreeNode) -> list[QuadtreeNode]:
        return self.lsq.find_node_neighbors(node)

    def is_goal_reached(self, current: QuadtreeNode, goal: QuadtreeNode) -> bool:
        return current == goal

    def find_path_from_points(
        self, start_point: Point3D, end_point: Point3D
    ) -> PathfindingResult:
        start_node = self.lsq.find_node(start_point)
        if start_node is None:
            raise ValueError(
                f"Could not find node for start point {start_point} in LSQ"
            )

        end_node = self.lsq.find_node(end_point)
        if end_node is None:
            raise ValueError(f"Could not find node for end point {end_point} in LSQ")

        logger.info(
            f"Pathfinding from node {start_node.id} (depth={start_node.depth}) "
            f"to node {end_node.id} (depth={end_node.depth})"
        )

        start_time = perf_counter()
        path = self.find_path(start=start_node, goal=end_node)
        search_time = perf_counter() - start_time

        if path is None:
            logger.warning(
                f"No path found from {start_point} to {end_point} "
                f"(search_time={search_time:.3f}s)"
            )
            return PathfindingResult(
                start_point=start_point,
                end_point=end_point,
                path=None,
                search_time=search_time,
                num_nodes=0,
                cost_function=self.cost_function_type,
            )

        total_distance = 0.0
        for i in range(len(path) - 1):
            total_distance += calculate_euclidean_distance(
                path[i].center, path[i + 1].center
            )

        risk_values = [
            node.risk_value for node in path if node.risk_value is not None
        ]
        if risk_values:
            total_risk = sum(risk_values)
            mean_risk = total_risk / len(risk_values)
            max_risk = max(risk_values)
        else:
            total_risk = None
            mean_risk = None
            max_risk = None

        logger.info(
            f"Path found: {len(path)} nodes, {total_distance:.1f}m, "
            f"mean_risk={f'{mean_risk:.4f}' if mean_risk is not None else 'N/A'}, "
            f"search_time={search_time:.3f}s"
        )

        return PathfindingResult(
            start_point=start_point,
            end_point=end_point,
            path=path,
            search_time=search_time,
            num_nodes=len(path),
            total_distance=total_distance,
            total_risk=total_risk,
            mean_risk=mean_risk,
            max_risk=max_risk,
            cost_function=self.cost_function_type,
        )


class StandardAStar(AStar[QuadtreeNode]):

    def __init__(self, lsq: LayeredSamplingQuadtree):
        self.lsq = lsq
        logger.info("Initialized StandardAStar (distance-only baseline)")

    def heuristic_cost_estimate(
        self, current: QuadtreeNode, goal: QuadtreeNode
    ) -> float:
        return calculate_euclidean_distance(current.center, goal.center)

    def distance_between(self, n1: QuadtreeNode, n2: QuadtreeNode) -> float:
        return calculate_euclidean_distance(n1.center, n2.center)

    def neighbors(self, node: QuadtreeNode) -> list[QuadtreeNode]:
        return self.lsq.find_node_neighbors(node)

    def is_goal_reached(self, current: QuadtreeNode, goal: QuadtreeNode) -> bool:
        return current == goal

    def find_path_from_points(
        self, start_point: Point3D, end_point: Point3D
    ) -> PathfindingResult:
        start_node = self.lsq.find_node(start_point)
        if start_node is None:
            raise ValueError(
                f"Could not find node for start point {start_point} in LSQ"
            )

        end_node = self.lsq.find_node(end_point)
        if end_node is None:
            raise ValueError(f"Could not find node for end point {end_point} in LSQ")

        logger.info(
            f"Standard A* pathfinding from node {start_node.id} to {end_node.id}"
        )

        start_time = perf_counter()
        path = self.find_path(start=start_node, goal=end_node)
        search_time = perf_counter() - start_time

        if path is None:
            logger.warning(f"No path found (search_time={search_time:.3f}s)")
            return PathfindingResult(
                start_point=start_point,
                end_point=end_point,
                path=None,
                search_time=search_time,
                num_nodes=0,
                cost_function=None,
            )

        total_distance = 0.0
        for i in range(len(path) - 1):
            total_distance += calculate_euclidean_distance(
                path[i].center, path[i + 1].center
            )

        risk_values = [
            node.risk_value for node in path if node.risk_value is not None
        ]
        if risk_values:
            total_risk = sum(risk_values)
            mean_risk = total_risk / len(risk_values)
            max_risk = max(risk_values)
        else:
            total_risk = None
            mean_risk = None
            max_risk = None

        logger.info(
            f"Path found: {len(path)} nodes, {total_distance:.1f}m, "
            f"mean_risk={f'{mean_risk:.4f}' if mean_risk is not None else 'N/A'}, "
            f"search_time={search_time:.3f}s"
        )

        return PathfindingResult(
            start_point=start_point,
            end_point=end_point,
            path=path,
            search_time=search_time,
            num_nodes=len(path),
            total_distance=total_distance,
            total_risk=total_risk,
            mean_risk=mean_risk,
            max_risk=max_risk,
            cost_function=None,
        )
