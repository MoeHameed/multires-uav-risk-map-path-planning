from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

from common.types import Point3D


@dataclass(frozen=True)
class Scenario:

    id: str
    region: str
    description: str
    start: Point3D
    end: Point3D

    @property
    def straight_line_distance_m(self) -> float:
        dx = self.end.x - self.start.x
        dy = self.end.y - self.start.y
        dz = self.end.z - self.start.z
        return (dx * dx + dy * dy + dz * dz) ** 0.5


def load_scenarios(path: Path | str | None = None) -> list[Scenario]:
    if path is None:
        path = Path(__file__).parent / "scenarios.yaml"
    path = Path(path)

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    scenarios: list[Scenario] = []
    for item in data["scenarios"]:
        s = Point3D(**item["start"])
        e = Point3D(**item["end"])
        scenarios.append(
            Scenario(
                id=item["id"],
                region=item["region"],
                description=item["description"],
                start=s,
                end=e,
            )
        )
    return scenarios


def scenarios_for_region(region: str, scenarios: Iterable[Scenario] | None = None) -> list[Scenario]:
    if scenarios is None:
        scenarios = load_scenarios()
    return [s for s in scenarios if s.region == region]
