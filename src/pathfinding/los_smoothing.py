from __future__ import annotations

import logging
import math
from typing import Optional

from common.types import Point3D
from quadtree.quadtree_node import QuadtreeNode

logger = logging.getLogger(__name__)


def _distance(a: Point3D, b: Point3D) -> float:
    dx, dy, dz = a.x - b.x, a.y - b.y, a.z - b.z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _interpolate(a: Point3D, b: Point3D, t: float) -> Point3D:
    return Point3D(
        x=a.x + t * (b.x - a.x),
        y=a.y + t * (b.y - a.y),
        z=a.z + t * (b.z - a.z),
    )


def _line_clear(
    p1: Point3D, p2: Point3D, lsq, step_m: float
) -> bool:
    dist = _distance(p1, p2)
    if dist < step_m:
        return True
    n_steps = max(1, int(math.ceil(dist / step_m)))
    for k in range(1, n_steps):
        t = k / n_steps
        pt = _interpolate(p1, p2, t)
        node = lsq.find_node(pt)
        if node is None or node.is_impassable:
            return False
    return True


def los_smooth(
    path: list[QuadtreeNode],
    lsq,
    step_m: float = 20.0,
) -> list[QuadtreeNode]:
    if len(path) < 3:
        return list(path)

    smoothed: list[QuadtreeNode] = [path[0]]
    i = 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not _line_clear(
            path[i].center, path[j].center, lsq, step_m
        ):
            j -= 1
        smoothed.append(path[j])
        i = j

    if len(smoothed) != len(path):
        logger.debug(
            f"LOS smoothing: {len(path)} -> {len(smoothed)} nodes (step={step_m}m)"
        )
    return smoothed


def path_length(path: list[QuadtreeNode]) -> float:
    return sum(
        _distance(path[k].center, path[k + 1].center) for k in range(len(path) - 1)
    )
