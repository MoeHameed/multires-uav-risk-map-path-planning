import json
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Generator, Optional

from common.types import Point3D
from quadtree.quadtree_node import QuadtreeNode
from quadtree.regular_grid_sampling import RegularGridSampling

logger = logging.getLogger(__name__)


@dataclass
class SamplingQuadtreeParams:

    top_left: Point3D
    bottom_right: Point3D
    max_depth: int
    variation_threshold: float
    min_distance_threshold: float = 20.0
    sample_divisions: int = 2
    min_subdivision_depth: int = 3


class SamplingQuadtree:

    def __init__(self, sampler: RegularGridSampling):
        self.sampler = sampler
        self.root: Optional[QuadtreeNode] = None
        self._next_id = 0
        self._build_time = 0.0
        self._node_count = 0

    @property
    def top_left(self) -> Point3D:
        if not self.root:
            raise RuntimeError("Tree not built yet")
        return self.root.top_left

    @property
    def bottom_right(self) -> Point3D:
        if not self.root:
            raise RuntimeError("Tree not built yet")
        return self.root.bottom_right

    @property
    def altitude(self) -> float:
        if not self.root:
            raise RuntimeError("Tree not built yet")
        return self.root.altitude

    @property
    def node_count(self) -> int:
        return self._node_count

    @property
    def build_time(self) -> float:
        return self._build_time

    def _get_next_id(self) -> int:
        node_id = self._next_id
        self._next_id += 1
        return node_id

    def build(self, params: SamplingQuadtreeParams) -> None:
        if self.root is not None:
            raise RuntimeError("Tree already built")

        logger.info(f"Building sampling quadtree: {params}")
        start_time = perf_counter()

        self.root = QuadtreeNode(
            id=self._get_next_id(),
            top_left=params.top_left,
            bottom_right=params.bottom_right,
            depth=0,
        )

        self._sample_node(self.root, params.sample_divisions)
        self._node_count = 1

        from concurrent.futures import ThreadPoolExecutor

        nodes_to_subdivide = [self.root]

        while nodes_to_subdivide:
            nodes_needing_subdivision = []
            for node in nodes_to_subdivide:
                if self._should_subdivide(node, params):
                    nodes_needing_subdivision.append(node)

            if not nodes_needing_subdivision:
                break

            all_new_children = []
            for node in nodes_needing_subdivision:
                children = self._subdivide_node_no_sample(node, params)
                all_new_children.extend(children)
                self._node_count += 4

            def sample_child(child):
                self._sample_node(child, params.sample_divisions)
                return child

            with ThreadPoolExecutor(max_workers=8) as executor:
                list(executor.map(sample_child, all_new_children))

            nodes_to_subdivide = all_new_children

        self._build_time = perf_counter() - start_time

        logger.info(
            f"Built quadtree: {self._node_count} nodes, "
            f"max_depth={self._get_max_depth()}, "
            f"time={self._build_time:.2f}s"
        )

    def _sample_node(self, node: QuadtreeNode, num_divisions: int) -> None:
        sample_points = self.sampler.generate_sample_points(
            node.top_left, node.bottom_right, num_divisions
        )

        indices = self.sampler.calculate_indices_single(sample_points)

        node.risk_value = indices.mean_risk
        node.max_risk = indices.max_risk
        node.variation = indices.cv
        node.sample_count = indices.sample_count

        if logger.isEnabledFor(logging.DEBUG):
            r_str = f"{indices.mean_risk:.3f}" if indices.mean_risk is not None else "None"
            m_str = f"{indices.max_risk:.3f}" if indices.max_risk is not None else "None"
            c_str = f"{indices.cv:.3f}" if indices.cv is not None else "None"
            logger.debug(
                f"Sampled node {node.id}: R_bar={r_str} R_max={m_str} CV={c_str} n={indices.sample_count}"
            )

    def _should_subdivide(
        self, node: QuadtreeNode, params: SamplingQuadtreeParams
    ) -> bool:
        if node.risk_value is None or node.variation is None:
            return False

        if node.risk_value >= 1.0:
            return False

        if node.depth >= params.max_depth:
            return False

        if not node.can_subdivide(params.min_distance_threshold):
            return False

        if node.depth < params.min_subdivision_depth:
            return True

        if node.variation <= params.variation_threshold:
            return False

        return True

    def _subdivide_node(
        self, node: QuadtreeNode, params: SamplingQuadtreeParams
    ) -> list[QuadtreeNode]:
        child_ids = [self._get_next_id() for _ in range(4)]

        children = node.subdivide(child_ids)

        for child in children:
            self._sample_node(child, params.sample_divisions)

        return children

    def _subdivide_node_no_sample(
        self, node: QuadtreeNode, params: SamplingQuadtreeParams
    ) -> list[QuadtreeNode]:
        child_ids = [self._get_next_id() for _ in range(4)]
        return node.subdivide(child_ids)

    def find_node_containing_point(
        self, point: Point3D, max_depth: bool = True
    ) -> Optional[QuadtreeNode]:
        if not self.root:
            return None

        if not self.root.contains_point_2d(point):
            return None

        return self._find_node_recursive(self.root, point, max_depth)

    def _find_node_recursive(
        self, node: QuadtreeNode, point: Point3D, max_depth: bool
    ) -> Optional[QuadtreeNode]:
        if node.is_leaf or not max_depth:
            return node

        if node.children:
            for child in node.children:
                if child.contains_point_2d(point):
                    return self._find_node_recursive(child, point, max_depth)

        return node

    def iterate_depth_first(self) -> Generator[QuadtreeNode, None, None]:
        if self.root:
            yield from self._iterate_dfs_recursive(self.root)

    def _iterate_dfs_recursive(
        self, node: QuadtreeNode
    ) -> Generator[QuadtreeNode, None, None]:
        yield node
        if not node.is_leaf and node.children:
            for child in node.children:
                yield from self._iterate_dfs_recursive(child)

    def iterate_breadth_first(self) -> Generator[QuadtreeNode, None, None]:
        if not self.root:
            return

        queue = [self.root]
        while queue:
            node = queue.pop(0)
            yield node
            if not node.is_leaf and node.children:
                queue.extend(node.children)

    def iterate_leaves(self) -> Generator[QuadtreeNode, None, None]:
        for node in self.iterate_depth_first():
            if node.is_leaf:
                yield node

    def find_neighbors(
        self, node: QuadtreeNode, ignore_risk: bool = False
    ) -> list[QuadtreeNode]:
        from quadtree.neighbor_finding import find_neighbors as _find_neighbors

        tree_nodes = list(self.iterate_depth_first())
        return _find_neighbors(node, tree_nodes, ignore_risk)

    def get_nodes_at_depth(self, depth: int) -> list[QuadtreeNode]:
        return [node for node in self.iterate_breadth_first() if node.depth == depth]

    def _get_max_depth(self) -> int:
        if not self.root:
            return 0
        return max(node.depth for node in self.iterate_depth_first())

    def get_statistics(self) -> dict:
        if not self.root:
            return {"node_count": 0}

        nodes = list(self.iterate_depth_first())
        leaf_nodes = [n for n in nodes if n.is_leaf]

        risk_values = [n.risk_value for n in leaf_nodes if n.risk_value is not None]
        max_risks = [n.max_risk for n in leaf_nodes if n.max_risk is not None]
        variation_values = [n.variation for n in leaf_nodes if n.variation is not None]
        impassable_count = sum(1 for n in leaf_nodes if n.is_impassable)

        return {
            "total_nodes": len(nodes),
            "leaf_nodes": len(leaf_nodes),
            "internal_nodes": len(nodes) - len(leaf_nodes),
            "impassable_leaves": impassable_count,
            "max_depth": self._get_max_depth(),
            "build_time": self._build_time,
            "mean_risk": float(sum(risk_values) / len(risk_values)) if risk_values else None,
            "mean_max_risk": float(sum(max_risks) / len(max_risks)) if max_risks else None,
            "mean_variation": float(sum(variation_values) / len(variation_values))
            if variation_values
            else None,
            "nodes_by_depth": {
                depth: len(self.get_nodes_at_depth(depth))
                for depth in range(self._get_max_depth() + 1)
            },
        }

    def save(self, filepath: str | Path) -> None:
        if not self.root:
            raise RuntimeError("Cannot save empty tree")

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "root": self.root.to_dict(),
            "statistics": self.get_statistics(),
        }

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved quadtree to {filepath}")

    def load(self, filepath: str | Path) -> None:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.root = QuadtreeNode.from_dict(data["root"])
        self._node_count = data["statistics"]["total_nodes"]
        self._build_time = data["statistics"]["build_time"]

        max_id = max(node.id for node in self.iterate_depth_first())
        self._next_id = max_id + 1

        logger.info(f"Loaded quadtree from {filepath}: {self._node_count} nodes")
