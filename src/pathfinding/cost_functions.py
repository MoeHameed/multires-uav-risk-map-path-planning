import math
from enum import Enum

from quadtree.quadtree_node import QuadtreeNode


class CostFunctionType(Enum):

    ADDITIVE = "additive"
    SCHOPFERER = "schopferer"


DEFAULT_K_R = 10.0


def calculate_edge_cost(
    from_node: QuadtreeNode,
    to_node: QuadtreeNode,
    distance: float,
    cost_function_type: CostFunctionType,
    k_r: float = DEFAULT_K_R,
    additive_weight: float = 1.0,
) -> float:
    for n in (from_node, to_node):
        if n.max_risk is not None and n.max_risk >= 1.0:
            return float("inf")
        if n.risk_value is None:
            return float("inf")

    if from_node.risk_value >= 1.0 or to_node.risk_value >= 1.0:
        return float("inf")

    if cost_function_type == CostFunctionType.ADDITIVE:
        return additive_cost(to_node.risk_value, distance, weight=additive_weight)
    elif cost_function_type == CostFunctionType.SCHOPFERER:
        avg_risk = (from_node.risk_value + to_node.risk_value) / 2.0
        return schopferer_cost(avg_risk, distance, k_r)
    else:
        raise ValueError(f"Unknown cost function type: {cost_function_type}")


def additive_cost(risk: float, distance: float, weight: float = 1.0) -> float:
    return weight * risk + distance


def schopferer_cost(avg_risk: float, distance: float, k_r: float = DEFAULT_K_R) -> float:
    return distance * (1.0 + k_r * avg_risk)


def calculate_heuristic_cost(
    distance: float,
    cost_function_type: CostFunctionType,
) -> float:
    return distance


def get_cost_function_description(cost_function_type: CostFunctionType) -> str:
    descriptions = {
        CostFunctionType.ADDITIVE: "Additive: cost = risk + distance",
        CostFunctionType.SCHOPFERER: "Schopferer: cost = distance × (1 + K_R × avg_risk)",
    }
    return descriptions[cost_function_type]
