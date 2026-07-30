import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Generic, Optional, TypeVar

logger = logging.getLogger(__name__)

NodeType = TypeVar("NodeType")

INF = float("inf")


@dataclass
class SearchNode(Generic[NodeType]):

    data: NodeType
    gscore: float = INF
    fscore: float = INF
    closed: bool = False
    came_from: Optional["SearchNode[NodeType]"] = None
    in_open_set: bool = False

    def __lt__(self, other: "SearchNode[NodeType]") -> bool:
        return self.fscore < other.fscore

    def __hash__(self) -> int:
        return hash(self.data)


class AStar(ABC, Generic[NodeType]):

    @abstractmethod
    def heuristic_cost_estimate(self, current: NodeType, goal: NodeType) -> float:
        raise NotImplementedError

    @abstractmethod
    def distance_between(self, n1: NodeType, n2: NodeType) -> float:
        raise NotImplementedError

    @abstractmethod
    def neighbors(self, node: NodeType) -> list[NodeType]:
        raise NotImplementedError

    def is_goal_reached(self, current: NodeType, goal: NodeType) -> bool:
        return current == goal

    def find_path(
        self, start: NodeType, goal: NodeType, reverse_path: bool = False
    ) -> Optional[list[NodeType]]:
        if self.is_goal_reached(start, goal):
            return [start]

        search_nodes: dict[NodeType, SearchNode[NodeType]] = {}

        start_node = SearchNode(
            data=start,
            gscore=0.0,
            fscore=self.heuristic_cost_estimate(start, goal),
            in_open_set=True,
        )
        search_nodes[start] = start_node

        open_set: list[SearchNode[NodeType]] = [start_node]

        while open_set:
            current = heappop(open_set)

            if self.is_goal_reached(current.data, goal):
                return self._reconstruct_path(current, reverse_path)

            current.in_open_set = False
            current.closed = True

            for neighbor_data in self.neighbors(current.data):
                if neighbor_data not in search_nodes:
                    search_nodes[neighbor_data] = SearchNode(data=neighbor_data)
                neighbor = search_nodes[neighbor_data]

                if neighbor.closed:
                    continue

                edge_cost = self.distance_between(current.data, neighbor.data)
                tentative_gscore = current.gscore + edge_cost

                if tentative_gscore >= neighbor.gscore:
                    continue

                neighbor.came_from = current
                neighbor.gscore = tentative_gscore
                neighbor.fscore = tentative_gscore + self.heuristic_cost_estimate(
                    neighbor.data, goal
                )

                if not neighbor.in_open_set:
                    neighbor.in_open_set = True
                    heappush(open_set, neighbor)
                else:
                    open_set.remove(neighbor)
                    heappush(open_set, neighbor)

        logger.warning(f"No path found from {start} to {goal}")
        return None

    def _reconstruct_path(
        self, last: SearchNode[NodeType], reverse_path: bool
    ) -> list[NodeType]:
        path: list[NodeType] = []
        current: Optional[SearchNode[NodeType]] = last

        while current is not None:
            path.append(current.data)
            current = current.came_from

        if reverse_path:
            return path
        else:
            return list(reversed(path))
