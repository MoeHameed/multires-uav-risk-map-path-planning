import json
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.stats as sstats

from common.types import NodeRiskIndices, Point3D, RiskAndVariationResult, SamplePoint
from risk.database_connector import DatabaseConnector
from risk.risk_layers import (
    aggregate_layers,
    get_airspace_risk,
    get_osm_lines_risk,
    get_osm_multilinestrings_risk,
    get_osm_points_risk,
    get_osm_polygons_risk,
    get_population_risk,
)


class RiskCalculator:

    def __init__(
        self,
        database_connector: Optional[DatabaseConnector] = None,
        risk_classifications_path: Optional[str] = None,
    ):
        self.db = database_connector if database_connector else DatabaseConnector()

        if risk_classifications_path is None:
            risk_classifications_path = str(
                Path(__file__).parent / "risk_classifications.json"
            )

        with open(risk_classifications_path, "r", encoding="utf-8") as f:
            self.risk_classifications = json.load(f)

    def calculate_risk_and_variation(
        self, sample_points: list[SamplePoint]
    ) -> RiskAndVariationResult:
        if not sample_points:
            return RiskAndVariationResult(risk=None, variation=None)

        point_risks = []

        for sample_pt in sample_points:
            point_risk = self._calculate_point_risk(
                sample_pt.point, sample_pt.size
            )

            if point_risk == -1.0:
                point_risks.append(1.0)
            elif point_risk is not None:
                point_risks.append(point_risk)

        if not point_risks:
            return RiskAndVariationResult(risk=None, variation=None)

        if len(point_risks) == 1:
            return RiskAndVariationResult(
                risk=float(point_risks[0]), variation=0.0
            )

        mean_risk = float(np.mean(point_risks))
        coeff_variation = float(sstats.variation(point_risks))

        return RiskAndVariationResult(risk=mean_risk, variation=coeff_variation)

    def calculate_node_risk_indices(
        self, sample_points: list[SamplePoint]
    ) -> NodeRiskIndices:
        if not sample_points:
            return NodeRiskIndices(mean_risk=None, max_risk=None, cv=None, sample_count=0)

        point_risks: list[float] = []
        for sample_pt in sample_points:
            point_risk = self._calculate_point_risk(sample_pt.point, sample_pt.size)
            if point_risk == -1.0:
                point_risks.append(1.0)
            elif point_risk is not None:
                point_risks.append(float(point_risk))

        if not point_risks:
            return NodeRiskIndices(mean_risk=None, max_risk=None, cv=None, sample_count=0)

        mean_risk = float(np.mean(point_risks))
        max_risk = float(np.max(point_risks))
        if len(point_risks) == 1 or mean_risk == 0.0:
            cv = 0.0
        else:
            cv = float(sstats.variation(point_risks))

        return NodeRiskIndices(
            mean_risk=mean_risk,
            max_risk=max_risk,
            cv=cv,
            sample_count=len(point_risks),
        )

    def _calculate_point_risk(
        self, point: Point3D, radius: float
    ) -> Optional[float]:
        airspace_result = self._get_airspace_layer_risk(point, radius)
        if airspace_result == -1.0:
            return -1.0

        from config.risk_parameters import get_risk_parameters
        if point.z < get_risk_parameters().minimum_clearance_m:
            return -1.0

        layer_partials: dict[str, tuple[float, float]] = {}

        pop = self._get_population_layer_risk(point, radius)
        if pop == -1.0:
            return -1.0
        if pop is not None:
            layer_partials["population"] = pop

        if airspace_result is not None and airspace_result != -1.0:
            layer_partials["airspace_polygons"] = airspace_result

        for layer_name, layer_func in (
            ("osm_lines", self._get_osm_lines_layer_risk),
            ("osm_multilinestrings", self._get_osm_multilinestrings_layer_risk),
            ("osm_points", self._get_osm_points_layer_risk),
            ("osm_polygons", self._get_osm_polygons_layer_risk),
        ):
            result = layer_func(point, radius)
            if result == -1.0:
                return -1.0
            if result is not None:
                layer_partials[layer_name] = result

        if not layer_partials:
            return None

        layer_weights = self.risk_classifications.get("_weights", {}).get("_layer", {})
        base_risk = aggregate_layers(layer_partials, layer_weights)
        if base_risk is None:
            return None

        from config.risk_parameters import get_risk_parameters

        params = get_risk_parameters()
        altitude_factor = params.get_altitude_factor(point.z)

        return base_risk * altitude_factor

    def _get_population_layer_risk(self, point: Point3D, radius: float):
        features = self.db.get_population_within_radius(point.x, point.y, radius)
        return get_population_risk(features, radius, self.risk_classifications)

    def _get_airspace_layer_risk(
        self, point: Point3D, radius: float
    ) -> Optional[float]:
        features = self.db.get_airspace_within_radius(point.x, point.y, radius)
        return get_airspace_risk(features, radius, self.risk_classifications)

    def _get_osm_lines_layer_risk(
        self, point: Point3D, radius: float
    ) -> Optional[float]:
        features = self.db.get_osm_lines_within_radius(point.x, point.y, radius)
        return get_osm_lines_risk(features, radius, self.risk_classifications)

    def _get_osm_multilinestrings_layer_risk(
        self, point: Point3D, radius: float
    ) -> Optional[float]:
        features = self.db.get_osm_multilinestrings_within_radius(
            point.x, point.y, radius
        )
        return get_osm_multilinestrings_risk(
            features, radius, self.risk_classifications
        )

    def _get_osm_points_layer_risk(
        self, point: Point3D, radius: float
    ) -> Optional[float]:
        features = self.db.get_osm_points_within_radius(point.x, point.y, radius)
        return get_osm_points_risk(features, radius, self.risk_classifications)

    def _get_osm_polygons_layer_risk(
        self, point: Point3D, radius: float
    ) -> Optional[float]:
        features = self.db.get_osm_polygons_within_radius(point.x, point.y, radius)
        return get_osm_polygons_risk(
            features, point, radius, self.risk_classifications
        )

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
