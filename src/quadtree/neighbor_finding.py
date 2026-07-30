import logging
from dataclasses import dataclass
from typing import Iterable, Literal, Optional

import numpy as np

from common.types import Point3D
from quadtree.quadtree_node import QuadtreeNode

logger = logging.getLogger(__name__)


Direction = Literal["N", "S", "E", "W"]
Corner = Literal["NE", "NW", "SE", "SW"]

POSITION_TOLERANCE_M = 1e-6


@dataclass(frozen=True)
class BBox2D:

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @classmethod
    def from_node(cls, n: QuadtreeNode) -> "BBox2D":
        return cls(
            x_min=n.top_left.x,
            x_max=n.bottom_right.x,
            y_min=n.bottom_right.y,
            y_max=n.top_left.y,
        )

    def overlap_x(self, other: "BBox2D") -> float:
        return min(self.x_max, other.x_max) - max(self.x_min, other.x_min)

    def overlap_y(self, other: "BBox2D") -> float:
        return min(self.y_max, other.y_max) - max(self.y_min, other.y_min)


def find_neighbors(
    node: QuadtreeNode,
    tree_nodes: Iterable[QuadtreeNode],
    ignore_risk: bool = False,
    include_impassable: bool = False,
) -> list[QuadtreeNode]:
    neighbors: list[QuadtreeNode] = []
    bbox_t = BBox2D.from_node(node)
    radius_t = _diagonal_radius(node)

    for cand in tree_nodes:
        if cand is node or cand == node:
            continue
        if not ignore_risk and not cand.has_valid_risk:
            continue
        if not include_impassable and cand.is_impassable:
            continue

        if not _circles_overlap(node, cand, radius_t):
            continue

        bbox_c = BBox2D.from_node(cand)

        if _same_altitude(node, cand):
            if _has_positive_edge_contact(bbox_t, bbox_c):
                neighbors.append(cand)
        else:
            if _has_positive_area_overlap(bbox_t, bbox_c):
                neighbors.append(cand)

    return neighbors


def _same_altitude(a: QuadtreeNode, b: QuadtreeNode) -> bool:
    return abs(a.altitude - b.altitude) < POSITION_TOLERANCE_M


def _diagonal_radius(n: QuadtreeNode) -> float:
    return float(np.sqrt(n.x_size**2 + n.y_size**2) / 2.0)


def _circles_overlap(
    a: QuadtreeNode, b: QuadtreeNode, radius_a: Optional[float] = None
) -> bool:
    dx = a.center.x - b.center.x
    dy = a.center.y - b.center.y
    dist = float(np.sqrt(dx * dx + dy * dy))
    ra = radius_a if radius_a is not None else _diagonal_radius(a)
    rb = _diagonal_radius(b)
    return dist <= (ra + rb + POSITION_TOLERANCE_M)


def _has_positive_edge_contact(a: BBox2D, b: BBox2D) -> bool:
    y_edges_match = (
        abs(a.y_max - b.y_min) < POSITION_TOLERANCE_M
        or abs(a.y_min - b.y_max) < POSITION_TOLERANCE_M
    )
    if y_edges_match and a.overlap_x(b) > POSITION_TOLERANCE_M:
        return True

    x_edges_match = (
        abs(a.x_max - b.x_min) < POSITION_TOLERANCE_M
        or abs(a.x_min - b.x_max) < POSITION_TOLERANCE_M
    )
    if x_edges_match and a.overlap_y(b) > POSITION_TOLERANCE_M:
        return True

    return False


def _has_positive_area_overlap(a: BBox2D, b: BBox2D) -> bool:
    return a.overlap_x(b) > POSITION_TOLERANCE_M and a.overlap_y(b) > POSITION_TOLERANCE_M


def _shared_edge_direction(
    node_a: QuadtreeNode, node_b: QuadtreeNode
) -> Optional[Direction]:
    a = BBox2D.from_node(node_a)
    b = BBox2D.from_node(node_b)
    if not _same_altitude(node_a, node_b):
        return None

    if abs(a.y_max - b.y_min) < POSITION_TOLERANCE_M and a.overlap_x(b) > POSITION_TOLERANCE_M:
        return "N"
    if abs(a.y_min - b.y_max) < POSITION_TOLERANCE_M and a.overlap_x(b) > POSITION_TOLERANCE_M:
        return "S"
    if abs(a.x_max - b.x_min) < POSITION_TOLERANCE_M and a.overlap_y(b) > POSITION_TOLERANCE_M:
        return "E"
    if abs(a.x_min - b.x_max) < POSITION_TOLERANCE_M and a.overlap_y(b) > POSITION_TOLERANCE_M:
        return "W"
    return None


def get_neighbors_by_direction(
    node: QuadtreeNode,
    tree_nodes: Iterable[QuadtreeNode],
    direction: Direction,
    ignore_risk: bool = False,
    include_impassable: bool = False,
) -> list[QuadtreeNode]:
    return [
        n
        for n in find_neighbors(node, tree_nodes, ignore_risk, include_impassable)
        if _shared_edge_direction(node, n) == direction
    ]


def get_adjacent_nodes(
    node: QuadtreeNode,
    tree_nodes: Iterable[QuadtreeNode],
    ignore_risk: bool = False,
    include_impassable: bool = False,
) -> dict[str, list[QuadtreeNode]]:
    result: dict[str, list[QuadtreeNode]] = {
        "N": [],
        "S": [],
        "E": [],
        "W": [],
        "up": [],
        "down": [],
    }
    for n in find_neighbors(node, tree_nodes, ignore_risk, include_impassable):
        if _same_altitude(node, n):
            d = _shared_edge_direction(node, n)
            if d is not None:
                result[d].append(n)
        else:
            (result["up"] if n.altitude > node.altitude else result["down"]).append(n)
    return result


_is_vertical_neighbor = _has_positive_area_overlap
_is_horizontal_neighbor = _has_positive_edge_contact
_circles_overlap_public = _circles_overlap
