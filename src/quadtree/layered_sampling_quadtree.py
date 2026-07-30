import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Generator, Optional

import numpy as np

from common.types import Point3D
from quadtree.quadtree_node import QuadtreeNode
from quadtree.regular_grid_sampling import RegularGridSampling
from quadtree.sampling_quadtree import SamplingQuadtree, SamplingQuadtreeParams

logger = logging.getLogger(__name__)


@dataclass
class LayeredSamplingQuadtreeParams:

    top_left: Point3D
    bottom_right: Point3D
    altitudes: list[float]
    max_depth: int
    variation_threshold: float
    min_distance_threshold: float = 20.0
    sample_divisions: int = 2


class LayeredSamplingQuadtree:

    LAYER_FILENAME_PREFIX = "sampling_quadtree_layer_"

    def __init__(self, sampler: RegularGridSampling):
        self.sampler = sampler
        self.layers: list[SamplingQuadtree] = []
        self._total_build_time = 0.0

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def min_x(self) -> float:
        if not self.layers:
            raise RuntimeError("No layers loaded")
        return self.layers[0].top_left.x

    @property
    def max_x(self) -> float:
        if not self.layers:
            raise RuntimeError("No layers loaded")
        return self.layers[0].bottom_right.x

    @property
    def min_y(self) -> float:
        if not self.layers:
            raise RuntimeError("No layers loaded")
        return self.layers[0].bottom_right.y

    @property
    def max_y(self) -> float:
        if not self.layers:
            raise RuntimeError("No layers loaded")
        return self.layers[0].top_left.y

    @property
    def min_altitude(self) -> float:
        if not self.layers:
            raise RuntimeError("No layers loaded")
        return self.layers[0].altitude

    @property
    def max_altitude(self) -> float:
        if not self.layers:
            raise RuntimeError("No layers loaded")
        return self.layers[-1].altitude

    @property
    def total_build_time(self) -> float:
        return self._total_build_time

    def is_point_within_bounds(self, point: Point3D) -> bool:
        if not self.layers:
            return False

        return (
            self.min_x <= point.x <= self.max_x
            and self.min_y <= point.y <= self.max_y
            and self.min_altitude <= point.z <= self.max_altitude
        )

    def build(
        self, params: LayeredSamplingQuadtreeParams, num_workers: int = 3
    ) -> None:
        if self.layers:
            raise RuntimeError("Layers already built")

        if not params.altitudes:
            raise ValueError("No altitudes specified")

        logger.info(
            f"Building {len(params.altitudes)} sampling quadtree layers "
            f"using {num_workers} workers"
        )

        start_time = perf_counter()

        layer_params_list = []
        for altitude in params.altitudes:
            layer_params = SamplingQuadtreeParams(
                top_left=Point3D(params.top_left.x, params.top_left.y, altitude),
                bottom_right=Point3D(
                    params.bottom_right.x, params.bottom_right.y, altitude
                ),
                max_depth=params.max_depth,
                variation_threshold=params.variation_threshold,
                min_distance_threshold=params.min_distance_threshold,
                sample_divisions=params.sample_divisions,
            )
            layer_params_list.append(layer_params)

        completed_layers = []
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            future_to_altitude = {
                executor.submit(_build_layer_worker, layer_params): altitude
                for layer_params, altitude in zip(layer_params_list, params.altitudes)
            }

            for future in as_completed(future_to_altitude):
                altitude = future_to_altitude[future]
                try:
                    layer = future.result()
                    completed_layers.append((altitude, layer))
                    logger.info(
                        f"Completed layer at altitude {altitude}m: "
                        f"{layer.node_count} nodes, {layer.build_time:.2f}s"
                    )
                except Exception as e:
                    logger.error(f"Failed to build layer at altitude {altitude}m: {e}")
                    raise RuntimeError(
                        f"Layer building failed at altitude {altitude}m"
                    ) from e

        completed_layers.sort(key=lambda x: x[0])
        self.layers = [layer for _, layer in completed_layers]

        self._total_build_time = perf_counter() - start_time

        logger.info(
            f"Built {len(self.layers)} layers in {self._total_build_time:.2f}s, "
            f"total nodes: {sum(layer.node_count for layer in self.layers)}"
        )

    def find_layer_index(self, point: Point3D) -> Optional[int]:
        if not self.is_point_within_bounds(point):
            return None

        altitudes = np.array([layer.altitude for layer in self.layers])
        return int(np.abs(altitudes - point.z).argmin())

    def find_node(self, point: Point3D) -> Optional[QuadtreeNode]:
        layer_idx = self.find_layer_index(point)

        if layer_idx is None:
            return None

        return self.layers[layer_idx].find_node_containing_point(point, max_depth=True)

    def find_node_neighbors(
        self, node: QuadtreeNode, include_adjacent_layers: bool = True
    ) -> list[QuadtreeNode]:
        start_time = perf_counter()

        layer_idx = self.find_layer_index(node.center)
        if layer_idx is None:
            raise RuntimeError(f"Could not find layer for node at {node.center}")

        all_neighbors: list[QuadtreeNode] = []
        layers_to_search: list[SamplingQuadtree] = [self.layers[layer_idx]]

        if include_adjacent_layers:
            if layer_idx + 1 < len(self.layers):
                layers_to_search.append(self.layers[layer_idx + 1])
            if layer_idx - 1 >= 0:
                layers_to_search.append(self.layers[layer_idx - 1])

        for layer in layers_to_search:
            neighbors = layer.find_neighbors(node, ignore_risk=False)
            all_neighbors.extend(neighbors)

        logger.debug(
            f"Found {len(all_neighbors)} neighbors for node {node.id} "
            f"in {perf_counter() - start_time:.4f}s"
        )

        return all_neighbors

    def iterate_all_nodes(self) -> Generator[QuadtreeNode, None, None]:
        for layer in self.layers:
            yield from layer.iterate_depth_first()

    def iterate_all_leaves(self) -> Generator[QuadtreeNode, None, None]:
        for layer in self.layers:
            yield from layer.iterate_leaves()

    def get_statistics(self) -> dict:
        if not self.layers:
            return {"num_layers": 0}

        layer_stats = []
        for i, layer in enumerate(self.layers):
            stats = layer.get_statistics()
            stats["layer_index"] = i
            stats["altitude"] = layer.altitude
            layer_stats.append(stats)

        all_nodes = list(self.iterate_all_nodes())
        all_leaves = list(self.iterate_all_leaves())

        leaf_risks = [
            n.risk_value for n in all_leaves if n.risk_value is not None
        ]
        leaf_variations = [
            n.variation for n in all_leaves if n.variation is not None
        ]

        return {
            "num_layers": len(self.layers),
            "altitudes": [layer.altitude for layer in self.layers],
            "total_nodes": len(all_nodes),
            "total_leaves": len(all_leaves),
            "total_internal_nodes": len(all_nodes) - len(all_leaves),
            "total_build_time": self._total_build_time,
            "mean_risk_all_layers": float(np.mean(leaf_risks)) if leaf_risks else None,
            "mean_variation_all_layers": float(np.mean(leaf_variations))
            if leaf_variations
            else None,
            "layer_statistics": layer_stats,
        }

    def save(self, directory: str | Path) -> None:
        if not self.layers:
            raise RuntimeError("Cannot save empty layered quadtree")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving {len(self.layers)} layers to {directory}")

        for layer in self.layers:
            filename = f"{self.LAYER_FILENAME_PREFIX}{layer.altitude:.1f}.json"
            filepath = directory / filename
            layer.save(filepath)

        metadata = {
            "num_layers": len(self.layers),
            "altitudes": [layer.altitude for layer in self.layers],
            "total_build_time": self._total_build_time,
            "statistics": self.get_statistics(),
        }

        metadata_path = directory / "layered_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved layered quadtree to {directory}")

    def load(self, directory: str | Path) -> None:
        directory = Path(directory)

        if not directory.exists():
            raise RuntimeError(f"Directory does not exist: {directory}")

        metadata_path = directory / "layered_metadata.json"
        if not metadata_path.exists():
            raise RuntimeError(f"Metadata file not found: {metadata_path}")

        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        logger.info(
            f"Loading {metadata['num_layers']} layers from {directory}"
        )

        layer_files = sorted(directory.glob(f"{self.LAYER_FILENAME_PREFIX}*.json"))

        if len(layer_files) != metadata["num_layers"]:
            raise RuntimeError(
                f"Layer count mismatch: expected {metadata['num_layers']}, "
                f"found {len(layer_files)} files"
            )

        loaded_layers = []
        for filepath in layer_files:
            layer = SamplingQuadtree(self.sampler)
            layer.load(filepath)
            loaded_layers.append(layer)

        loaded_layers.sort(key=lambda x: x.altitude)
        self.layers = loaded_layers

        self._total_build_time = metadata["total_build_time"]

        logger.info(
            f"Loaded {len(self.layers)} layers: "
            f"altitudes {[layer.altitude for layer in self.layers]}, "
            f"total nodes: {sum(layer.node_count for layer in self.layers)}"
        )


def _build_layer_worker(params: SamplingQuadtreeParams) -> SamplingQuadtree:
    from risk import RiskCalculator

    with RiskCalculator() as calculator:
        sampler = RegularGridSampling(risk_calculator=calculator, num_workers=1)
        tree = SamplingQuadtree(sampler)
        tree.build(params)
        tree.sampler = None
        return tree
