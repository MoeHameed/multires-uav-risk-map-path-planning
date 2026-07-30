from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np
from geopy.distance import geodesic

from common.types import Point3D

logger = logging.getLogger(__name__)


@dataclass
class UniformGridNode:

    id: int
    center: Point3D
    row: int
    col: int
    altitude_layer: int
    risk_value: Optional[float] = None
    size: float = 0.0
    max_risk: Optional[float] = None
    depth: int = 0

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UniformGridNode):
            return NotImplemented
        return self.id == other.id

    def __hash__(self) -> int:
        return hash(self.id)

    def __repr__(self) -> str:
        risk_str = f"{self.risk_value:.4f}" if self.risk_value is not None else "None"
        return (
            f"UniformGridNode(id={self.id}, row={self.row}, col={self.col}, "
            f"layer={self.altitude_layer}, risk={risk_str})"
        )

    @property
    def is_passable(self) -> bool:
        return self.risk_value is not None and self.risk_value < 1.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "center": {"x": self.center.x, "y": self.center.y, "z": self.center.z},
            "row": self.row,
            "col": self.col,
            "altitude_layer": self.altitude_layer,
            "risk_value": self.risk_value,
            "size": self.size,
        }

    @classmethod
    def from_dict(cls, data: dict) -> UniformGridNode:
        center = Point3D(
            x=data["center"]["x"],
            y=data["center"]["y"],
            z=data["center"]["z"],
        )
        return cls(
            id=data["id"],
            center=center,
            row=data["row"],
            col=data["col"],
            altitude_layer=data["altitude_layer"],
            risk_value=data["risk_value"],
            size=data["size"],
        )


class UniformGrid:

    def __init__(
        self,
        top_left: Point3D,
        bottom_right: Point3D,
        size_x: int,
        size_y: int,
        base_id: int = 0,
    ):
        if size_x < 2 or size_y < 2:
            raise ValueError("Grid must be at least 2×2")
        if bottom_right.x <= top_left.x:
            raise ValueError("bottom_right.x must be > top_left.x")
        if top_left.y <= bottom_right.y:
            raise ValueError("top_left.y must be > bottom_right.y")
        if top_left.z != bottom_right.z:
            raise ValueError("top_left and bottom_right must have same altitude")

        self.size_x = size_x
        self.size_y = size_y
        self.top_left = top_left
        self.bottom_right = bottom_right

        x_offset = (bottom_right.x - top_left.x) / (size_x - 1)
        y_offset = (top_left.y - bottom_right.y) / (size_y - 1)

        lon1 = top_left.x / 111320.0
        lat1 = (
            (2 * np.arctan(np.exp(top_left.y / 6378137.0)) - np.pi / 2)
            * 180.0
            / np.pi
        )
        lon2 = (top_left.x + x_offset) / 111320.0
        lat2 = (
            (2 * np.arctan(np.exp((top_left.y - y_offset) / 6378137.0)) - np.pi / 2)
            * 180.0
            / np.pi
        )

        dist_x = geodesic((lat1, lon1), (lat1, lon2)).meters
        dist_y = geodesic((lat1, lon1), (lat2, lon1)).meters
        self.node_size = max(dist_x, dist_y)

        logger.info(f"Building uniform grid {size_y}×{size_x} at altitude {top_left.z}m")
        logger.info(f"Node size: {self.node_size:.2f}m")

        self.grid: list[list[Optional[UniformGridNode]]] = []
        node_id = base_id

        for row in range(size_y):
            grid_row: list[Optional[UniformGridNode]] = []
            for col in range(size_x):
                x = top_left.x + (col * x_offset)
                y = top_left.y - (row * y_offset)
                z = top_left.z

                node = UniformGridNode(
                    id=node_id,
                    center=Point3D(x, y, z),
                    row=row,
                    col=col,
                    altitude_layer=0,
                    size=self.node_size,
                )
                grid_row.append(node)
                node_id += 1

            self.grid.append(grid_row)

        logger.info(f"Created {size_y * size_x} nodes")

    @property
    def altitude(self) -> float:
        return self.top_left.z

    @property
    def num_nodes(self) -> int:
        return self.size_y * self.size_x

    def get_node(self, row: int, col: int) -> Optional[UniformGridNode]:
        if 0 <= row < self.size_y and 0 <= col < self.size_x:
            return self.grid[row][col]
        return None

    def point_in_grid(self, point: Point3D) -> bool:
        return (
            self.top_left.x <= point.x <= self.bottom_right.x
            and self.bottom_right.y <= point.y <= self.top_left.y
        )

    def find_node_from_point(self, point: Point3D) -> Optional[UniformGridNode]:
        if not self.point_in_grid(point):
            return None

        min_dist = float("inf")
        closest_node: Optional[UniformGridNode] = None

        for row in self.grid:
            for node in row:
                if node and node.is_passable:
                    dx = node.center.x - point.x
                    dy = node.center.y - point.y
                    dz = node.center.z - point.z
                    dist = np.sqrt(dx * dx + dy * dy + dz * dz)

                    if dist < min_dist:
                        min_dist = dist
                        closest_node = node

        return closest_node

    def find_neighbors(self, node: UniformGridNode) -> list[UniformGridNode]:
        neighbors: list[UniformGridNode] = []

        for r in range(node.row - 1, node.row + 2):
            for c in range(node.col - 1, node.col + 2):
                if r == node.row and c == node.col:
                    continue

                neighbor = self.get_node(r, c)
                if neighbor is not None:
                    neighbors.append(neighbor)

        return neighbors


class LayeredUniformGrid:

    def __init__(
        self,
        top_left: Point3D,
        bottom_right: Point3D,
        size_x: int,
        size_y: int,
        num_layers: int,
        min_altitude: float,
        altitude_step: float,
    ):
        start_time = perf_counter()

        self.size_x = size_x
        self.size_y = size_y
        self.num_layers = num_layers
        self.min_altitude = min_altitude
        self.altitude_step = altitude_step
        self.layers: list[UniformGrid] = []

        logger.info(f"Building {num_layers} uniform grid layers")
        logger.info(f"Region: ({top_left.x}, {top_left.y}) to ({bottom_right.x}, {bottom_right.y})")
        logger.info(f"Grid size: {size_y}×{size_x} per layer")
        logger.info(f"Altitudes: {min_altitude}m to {min_altitude + (num_layers - 1) * altitude_step}m by {altitude_step}m")

        for layer_idx in range(num_layers):
            altitude = min_altitude + (layer_idx * altitude_step)
            base_id = layer_idx * (size_x * size_y)

            layer = UniformGrid(
                top_left=Point3D(top_left.x, top_left.y, altitude),
                bottom_right=Point3D(bottom_right.x, bottom_right.y, altitude),
                size_x=size_x,
                size_y=size_y,
                base_id=base_id,
            )

            for row in layer.grid:
                for node in row:
                    if node:
                        node.altitude_layer = layer_idx

            self.layers.append(layer)

        self.build_time = perf_counter() - start_time

        total_nodes = num_layers * size_x * size_y
        logger.info(f"Built {num_layers} layers with {total_nodes:,} total nodes in {self.build_time:.2f}s")

    @property
    def min_x(self) -> float:
        return self.layers[0].top_left.x

    @property
    def max_x(self) -> float:
        return self.layers[0].bottom_right.x

    @property
    def min_y(self) -> float:
        return self.layers[0].bottom_right.y

    @property
    def max_y(self) -> float:
        return self.layers[0].top_left.y

    @property
    def min_z(self) -> float:
        return self.layers[0].altitude

    @property
    def max_z(self) -> float:
        return self.layers[-1].altitude

    @property
    def total_nodes(self) -> int:
        return sum(layer.num_nodes for layer in self.layers)

    def is_point_within_layers(self, point: Point3D) -> bool:
        return (
            self.min_x <= point.x <= self.max_x
            and self.min_y <= point.y <= self.max_y
            and self.min_z <= point.z <= self.max_z
        )

    def find_pt_layer_idx(self, point: Point3D) -> Optional[int]:
        if not self.is_point_within_layers(point):
            return None

        layer_alts = np.array([layer.altitude for layer in self.layers])
        return int(np.argmin(np.abs(layer_alts - point.z)))

    def find_node(self, point: Point3D) -> Optional[UniformGridNode]:
        layer_idx = self.find_pt_layer_idx(point)
        if layer_idx is None:
            return None

        return self.layers[layer_idx].find_node_from_point(point)

    def find_node_neighbors(self, node: UniformGridNode) -> list[UniformGridNode]:
        all_neighbors: list[UniformGridNode] = []
        layers_to_search: list[UniformGrid] = []

        layer_idx = node.altitude_layer
        if 0 <= layer_idx < len(self.layers):
            layers_to_search.append(self.layers[layer_idx])

        if layer_idx + 1 < len(self.layers):
            layers_to_search.append(self.layers[layer_idx + 1])

        if layer_idx - 1 >= 0:
            layers_to_search.append(self.layers[layer_idx - 1])

        for layer in layers_to_search:
            for r in range(node.row - 1, node.row + 2):
                for c in range(node.col - 1, node.col + 2):
                    if layer.altitude == node.center.z and r == node.row and c == node.col:
                        continue

                    neighbor = layer.get_node(r, c)
                    if neighbor is not None:
                        all_neighbors.append(neighbor)

        return all_neighbors

    def assign_risk_values(self, risk_function: callable) -> None:
        logger.info("Assigning risk values to all nodes...")
        start_time = perf_counter()

        for layer in self.layers:
            for row in layer.grid:
                for node in row:
                    if node:
                        node.risk_value = risk_function(node.center)

        elapsed = perf_counter() - start_time
        logger.info(f"Risk assignment completed in {elapsed:.2f}s")

    def populate_from_risk_calculator(self, risk_calculator) -> None:
        from common.types import SamplePoint

        logger.info(
            f"Populating LSG ({self.total_nodes:,} nodes) from RiskCalculator..."
        )
        start_time = perf_counter()

        buffer_m = 125.0

        for layer in self.layers:
            cell_radius = (layer.node_size / 2.0) + buffer_m
            for row in layer.grid:
                for node in row:
                    if node is None:
                        continue
                    sample = SamplePoint(point=node.center, size=cell_radius)
                    indices = risk_calculator.calculate_node_risk_indices([sample])
                    if indices.mean_risk is None:
                        node.risk_value = 1.0
                    else:
                        node.risk_value = float(indices.mean_risk)

        elapsed = perf_counter() - start_time
        logger.info(f"LSG risk population completed in {elapsed:.2f}s")

    def save(self, filepath: Path) -> None:
        logger.info(f"Saving LUG to {filepath}")
        start_time = perf_counter()

        data = {
            "size_x": self.size_x,
            "size_y": self.size_y,
            "num_layers": self.num_layers,
            "min_altitude": self.min_altitude,
            "altitude_step": self.altitude_step,
            "build_time": self.build_time,
            "total_nodes": self.total_nodes,
            "layers": [
                {
                    "altitude": layer.altitude,
                    "node_size": layer.node_size,
                    "nodes": [
                        node.to_dict() if node else None
                        for row in layer.grid
                        for node in row
                    ],
                }
                for layer in self.layers
            ],
        }

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

        elapsed = perf_counter() - start_time
        logger.info(f"Saved LUG in {elapsed:.2f}s")

    @classmethod
    def load(cls, filepath: Path) -> LayeredUniformGrid:
        logger.info(f"Loading LUG from {filepath}")
        start_time = perf_counter()

        with open(filepath, "r") as f:
            data = json.load(f)

        top_left = Point3D(0, 100, data["min_altitude"])
        bottom_right = Point3D(100, 0, data["min_altitude"])

        lug = cls(
            top_left=top_left,
            bottom_right=bottom_right,
            size_x=data["size_x"],
            size_y=data["size_y"],
            num_layers=data["num_layers"],
            min_altitude=data["min_altitude"],
            altitude_step=data["altitude_step"],
        )

        lug.layers = []
        for layer_data in data["layers"]:
            nodes_data = layer_data["nodes"]
            grid: list[list[Optional[UniformGridNode]]] = []

            idx = 0
            for row_idx in range(data["size_y"]):
                grid_row: list[Optional[UniformGridNode]] = []
                for col_idx in range(data["size_x"]):
                    node_data = nodes_data[idx]
                    node = UniformGridNode.from_dict(node_data) if node_data else None
                    grid_row.append(node)
                    idx += 1
                grid.append(grid_row)

            first_node = grid[0][0]
            last_node = grid[-1][-1]
            if not first_node or not last_node:
                raise ValueError("Grid missing corner nodes")

            layer = UniformGrid(
                top_left=first_node.center,
                bottom_right=last_node.center,
                size_x=data["size_x"],
                size_y=data["size_y"],
                base_id=first_node.id,
            )
            layer.grid = grid
            layer.node_size = layer_data["node_size"]

            lug.layers.append(layer)

        lug.build_time = data["build_time"]

        elapsed = perf_counter() - start_time
        logger.info(f"Loaded LUG ({lug.total_nodes:,} nodes) in {elapsed:.2f}s")

        return lug
