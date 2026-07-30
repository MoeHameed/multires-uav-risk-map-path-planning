import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from common.types import Point3D


@dataclass
class QuadtreeNodeData:

    id: int
    top_left: tuple[float, float, float]
    bottom_right: tuple[float, float, float]
    depth: int
    is_leaf: bool
    risk_value: Optional[float]
    max_risk: Optional[float]
    variation: Optional[float]
    sample_count: int
    x_size: float
    y_size: float
    max_size: float


class QuadtreeNode:

    MIN_DISTANCE_THRESHOLD_M = 20.0

    def __init__(
        self,
        id: int,
        top_left: Point3D,
        bottom_right: Point3D,
        depth: int,
        parent: Optional["QuadtreeNode"] = None,
    ):
        assert (
            top_left.z == bottom_right.z
        ), f"Altitude mismatch: {top_left.z} != {bottom_right.z}"
        assert depth >= 0, f"Depth must be non-negative, got {depth}"
        assert top_left.x < bottom_right.x, "top_left.x must be < bottom_right.x"
        assert top_left.y > bottom_right.y, "top_left.y must be > bottom_right.y"

        self.id = id
        self.top_left = top_left
        self.bottom_right = bottom_right
        self.depth = depth
        self.parent = parent

        self.x_size = abs(bottom_right.x - top_left.x)
        self.y_size = abs(top_left.y - bottom_right.y)
        self.max_size = max(self.x_size, self.y_size)

        self.top_right = Point3D(bottom_right.x, top_left.y, top_left.z)
        self.bottom_left = Point3D(top_left.x, bottom_right.y, top_left.z)

        self.center = Point3D(
            top_left.x + (self.x_size / 2),
            top_left.y - (self.y_size / 2),
            top_left.z,
        )

        self.risk_value: Optional[float] = None
        self.max_risk: Optional[float] = None
        self.variation: Optional[float] = None
        self.sample_count: int = 0

        self.is_leaf = True
        self.children: Optional[list["QuadtreeNode"]] = None

    def __repr__(self) -> str:
        risk_str = f"{self.risk_value:.3f}" if self.risk_value is not None else "None"
        rmax_str = f"{self.max_risk:.3f}" if self.max_risk is not None else "None"
        cv_str = f"{self.variation:.3f}" if self.variation is not None else "None"
        return (
            f"QuadtreeNode(id={self.id}, size={self.max_size:.1f}m, "
            f"depth={self.depth}, R_bar={risk_str}, R_max={rmax_str}, "
            f"CV={cv_str}, leaf={self.is_leaf})"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, QuadtreeNode):
            return NotImplemented
        return self.id == other.id and self.center == other.center

    def __hash__(self) -> int:
        return hash((self.id, self.center.x, self.center.y, self.center.z))

    @property
    def has_valid_risk(self) -> bool:
        return self.risk_value is not None and 0.0 <= self.risk_value <= 1.0

    @property
    def is_impassable(self) -> bool:
        return self.max_risk is not None and self.max_risk >= 1.0

    @property
    def altitude(self) -> float:
        return self.top_left.z

    def can_subdivide(self, min_distance_threshold: Optional[float] = None) -> bool:
        threshold = (
            min_distance_threshold
            if min_distance_threshold is not None
            else self.MIN_DISTANCE_THRESHOLD_M
        )

        diagonal = (self.x_size**2 + self.y_size**2) ** 0.5
        return diagonal >= threshold

    def subdivide(self, child_ids: list[int]) -> list["QuadtreeNode"]:
        if not self.can_subdivide():
            raise RuntimeError(
                f"Node too small to subdivide (size={self.max_size}m < {self.MIN_DISTANCE_THRESHOLD_M}m)"
            )

        if not self.is_leaf:
            raise RuntimeError(f"Node {self.id} already subdivided")

        if len(child_ids) != 4:
            raise ValueError(f"Expected 4 child IDs, got {len(child_ids)}")

        self.children = [
            QuadtreeNode(
                id=child_ids[0],
                top_left=self.top_left,
                bottom_right=self.center,
                depth=self.depth + 1,
                parent=self,
            ),
            QuadtreeNode(
                id=child_ids[1],
                top_left=Point3D(self.center.x, self.top_left.y, self.top_left.z),
                bottom_right=Point3D(
                    self.bottom_right.x, self.center.y, self.top_left.z
                ),
                depth=self.depth + 1,
                parent=self,
            ),
            QuadtreeNode(
                id=child_ids[2],
                top_left=Point3D(self.top_left.x, self.center.y, self.top_left.z),
                bottom_right=Point3D(
                    self.center.x, self.bottom_right.y, self.top_left.z
                ),
                depth=self.depth + 1,
                parent=self,
            ),
            QuadtreeNode(
                id=child_ids[3],
                top_left=self.center,
                bottom_right=self.bottom_right,
                depth=self.depth + 1,
                parent=self,
            ),
        ]

        self.is_leaf = False
        return self.children

    def contains_point_2d(self, point: Point3D) -> bool:
        return (
            self.top_left.x <= point.x <= self.bottom_right.x
            and self.bottom_right.y <= point.y <= self.top_left.y
        )

    def contains_point_3d(self, point: Point3D, z_tolerance: float = 0.0) -> bool:
        return self.contains_point_2d(point) and abs(
            point.z - self.altitude
        ) <= z_tolerance

    def get_edge_midpoint(self, direction: str) -> Point3D:
        if direction == "N":
            return Point3D(x=self.center.x, y=self.top_left.y, z=self.altitude)
        elif direction == "S":
            return Point3D(x=self.center.x, y=self.bottom_right.y, z=self.altitude)
        elif direction == "E":
            return Point3D(x=self.bottom_right.x, y=self.center.y, z=self.altitude)
        elif direction == "W":
            return Point3D(x=self.top_left.x, y=self.center.y, z=self.altitude)
        else:
            raise ValueError(f"Invalid direction: {direction}. Use N, S, E, or W.")

    def to_dict(self) -> dict:
        data = QuadtreeNodeData(
            id=self.id,
            top_left=self.top_left.as_tuple(),
            bottom_right=self.bottom_right.as_tuple(),
            depth=self.depth,
            is_leaf=self.is_leaf,
            risk_value=self.risk_value,
            max_risk=self.max_risk,
            variation=self.variation,
            sample_count=self.sample_count,
            x_size=self.x_size,
            y_size=self.y_size,
            max_size=self.max_size,
        )

        result = asdict(data)

        if not self.is_leaf and self.children:
            result["children"] = [child.to_dict() for child in self.children]

        return result

    @classmethod
    def from_dict(cls, data: dict, parent: Optional["QuadtreeNode"] = None) -> "QuadtreeNode":
        top_left = Point3D(*data["top_left"])
        bottom_right = Point3D(*data["bottom_right"])

        node = cls(
            id=data["id"],
            top_left=top_left,
            bottom_right=bottom_right,
            depth=data["depth"],
            parent=parent,
        )

        node.risk_value = data.get("risk_value")
        node.max_risk = data.get("max_risk")
        node.variation = data.get("variation")
        node.sample_count = int(data.get("sample_count", 0))
        node.is_leaf = data.get("is_leaf", True)

        if "children" in data and data["children"]:
            node.is_leaf = False
            node.children = [cls.from_dict(child_data, parent=node) for child_data in data["children"]]

        return node

    def save_to_json(self, filepath: str | Path) -> None:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_from_json(cls, filepath: str | Path) -> "QuadtreeNode":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
