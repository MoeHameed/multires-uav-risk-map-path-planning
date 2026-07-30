import os
from collections import defaultdict
from enum import Enum
from operator import attrgetter
from typing import Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import QueuePool

from common.types import (
    AirspaceResult,
    AirspaceType,
    OSMLineResult,
    OSMLineType,
    OSMMultiLineStringResult,
    OSMPointResult,
    OSMPointType,
    OSMPolygonResult,
    OSMPolygonType,
    PopulationDensityResult,
)


DEFAULT_DB_URL = os.environ.get(
    "UAV_RISK_DB_URL", "postgresql+psycopg2://localhost:5432/AlbertaData"
)


class DataLayer(Enum):

    POPULATION_DENSITY = "popdensity_polygons"
    AIRSPACE = "airspace_polygons"
    OSM_LINES = "osm_lines"
    OSM_MULTILINESTRINGS = "osm_multilinestrings"
    OSM_POINTS = "osm_points"
    OSM_POLYGONS = "osm_polygons"


class DatabaseConnector:

    RECORDS_LIMIT = 100

    def __init__(
        self,
        connection_string: str = DEFAULT_DB_URL,
        pool_size: int = 10,
        max_overflow: int = 20,
    ):
        self.engine: Engine = create_engine(
            connection_string,
            poolclass=QueuePool,
            pool_size=pool_size,
            max_overflow=max_overflow,
            echo=False,
        )

    def execute_query(self, query: str) -> Optional[list]:
        with self.engine.connect() as conn:
            result = conn.execute(text(query))
            rows = result.mappings().all()
            return rows if rows else None

    def get_elevation_at_point(self, x: float, y: float) -> Optional[float]:
        query = f"""
        WITH query_point AS (
            SELECT ST_Transform(ST_SetSRID(ST_MakePoint({x}, {y}), 3857), 4326) AS geom
        )
        SELECT ST_Value(rast, geom)
        FROM elevation_rasters, query_point
        WHERE ST_Intersects(rast, geom);
        """

        result = self.execute_query(query)
        if result and result[0]:
            val = result[0]["st_value"]
            if val is not None:
                return float(val)
        return None

    def get_population_within_radius(
        self, x: float, y: float, radius: float
    ) -> Optional[list[PopulationDensityResult]]:
        query = self._build_spatial_query(DataLayer.POPULATION_DENSITY, x, y)
        result = self.execute_query(query)

        if result:
            features = [
                PopulationDensityResult(
                    distance=float(row["dist"]),
                    population_density=float(row["Pop Density"]),
                    normalized_density=float(row["Normalized Pop Density"]),
                )
                for row in result
                if float(row["dist"]) <= radius
            ]
            return features if features else None

        return None

    def get_airspace_within_radius(
        self, x: float, y: float, radius: float
    ) -> Optional[list[AirspaceResult]]:
        query = self._build_spatial_query(DataLayer.AIRSPACE, x, y)
        result = self.execute_query(query)

        airspace_mapping = {
            "Advisory": AirspaceType.ADVISORY,
            "Control Zone": AirspaceType.CONTROL_ZONE,
            "No Fly Zone": AirspaceType.NO_FLY_ZONE,
        }

        if result:
            features = [
                AirspaceResult(
                    distance=float(row["dist"]),
                    airspace_type=airspace_mapping.get(
                        row["airspace type"], AirspaceType.ADVISORY
                    ),
                )
                for row in result
                if float(row["dist"]) <= radius
            ]
            return features if features else None

        return None

    def get_osm_lines_within_radius(
        self, x: float, y: float, radius: float
    ) -> Optional[list[OSMLineResult]]:
        query = self._build_spatial_query(DataLayer.OSM_LINES, x, y)
        result = self.execute_query(query)

        if not result:
            return None

        features = []
        column_type_map = {
            "highway": OSMLineType.HIGHWAY,
            "waterway": OSMLineType.WATERWAY,
            "aerialway": OSMLineType.AERIALWAY,
            "barrier": OSMLineType.BARRIER,
            "man_made": OSMLineType.MAN_MADE,
        }

        for row in result:
            distance = float(row["dist"])
            if distance > radius:
                continue

            for col_name, line_type in column_type_map.items():
                if row[col_name] is not None:
                    features.append(
                        OSMLineResult(
                            distance=distance,
                            feature_value=str(row[col_name]),
                            feature_type=line_type,
                        )
                    )
                    break
            else:
                if row.get("other_tags") is not None:
                    features.append(
                        OSMLineResult(
                            distance=distance,
                            feature_value="other",
                            feature_type=OSMLineType.OTHER,
                        )
                    )

        return features if features else None

    def get_osm_multilinestrings_within_radius(
        self, x: float, y: float, radius: float
    ) -> Optional[list[OSMMultiLineStringResult]]:
        query = self._build_spatial_query(DataLayer.OSM_MULTILINESTRINGS, x, y)
        result = self.execute_query(query)

        if not result:
            return None

        features_by_id: dict[str, list[OSMMultiLineStringResult]] = defaultdict(list)

        for row in result:
            distance = float(row["dist"])
            if distance <= radius and row["type"] is not None:
                feature_id = str(row["id"])
                features_by_id[feature_id].append(
                    OSMMultiLineStringResult(
                        distance=distance,
                        feature_value=str(row["type"]),
                    )
                )

        if features_by_id:
            return [
                min(segments, key=attrgetter("distance"))
                for segments in features_by_id.values()
            ]

        return None

    def get_osm_points_within_radius(
        self, x: float, y: float, radius: float
    ) -> Optional[list[OSMPointResult]]:
        query = self._build_spatial_query(DataLayer.OSM_POINTS, x, y)
        result = self.execute_query(query)

        if not result:
            return None

        features = []
        column_type_map = {
            "barrier": OSMPointType.BARRIER,
            "highway": OSMPointType.HIGHWAY,
            "place": OSMPointType.PLACE,
            "man_made": OSMPointType.MAN_MADE,
        }

        for row in result:
            distance = float(row["dist"])
            if distance > radius:
                continue

            for col_name, point_type in column_type_map.items():
                if row[col_name] is not None:
                    features.append(
                        OSMPointResult(
                            distance=distance,
                            feature_value=str(row[col_name]),
                            feature_type=point_type,
                        )
                    )
                    break
            else:
                if row.get("other_tags") is not None:
                    features.append(
                        OSMPointResult(
                            distance=distance,
                            feature_value="other",
                            feature_type=OSMPointType.OTHER,
                        )
                    )

        return features if features else None

    def get_osm_polygons_within_radius(
        self, x: float, y: float, radius: float
    ) -> Optional[list[OSMPolygonResult]]:
        query = self._build_spatial_query(DataLayer.OSM_POLYGONS, x, y)
        result = self.execute_query(query)

        if not result:
            return None

        features = []
        column_type_map = {
            "aeroway": OSMPolygonType.AEROWAY,
            "amenity": OSMPolygonType.AMENITY,
            "barrier": OSMPolygonType.BARRIER,
            "boundary": OSMPolygonType.BOUNDARY,
            "building": OSMPolygonType.BUILDING,
            "craft": OSMPolygonType.CRAFT,
            "geological": OSMPolygonType.GEOLOGICAL,
            "historic": OSMPolygonType.HISTORIC,
            "landuse": OSMPolygonType.LANDUSE,
            "leisure": OSMPolygonType.LEISURE,
            "man_made": OSMPolygonType.MAN_MADE,
            "military": OSMPolygonType.MILITARY,
            "natural": OSMPolygonType.NATURAL,
            "office": OSMPolygonType.OFFICE,
            "place": OSMPolygonType.PLACE,
            "shop": OSMPolygonType.SHOP,
            "sport": OSMPolygonType.SPORT,
            "tourism": OSMPolygonType.TOURISM,
        }

        for row in result:
            distance = float(row["dist"])
            if distance > radius:
                continue

            tags = str(row.get("other_tags") or "")
            for col_name, polygon_type in column_type_map.items():
                if row[col_name] is not None:
                    features.append(
                        OSMPolygonResult(
                            distance=distance,
                            feature_value=str(row[col_name]),
                            feature_type=polygon_type,
                            tags=tags,
                        )
                    )
                    break
            else:
                if row.get("other_tags") is not None:
                    features.append(
                        OSMPolygonResult(
                            distance=distance,
                            feature_value="other",
                            feature_type=OSMPolygonType.OTHER,
                            tags=tags,
                        )
                    )

        return features if features else None

    def _build_spatial_query(
        self, layer: DataLayer, x: float, y: float, records_limit: Optional[int] = None
    ) -> str:
        limit = records_limit if records_limit is not None else self.RECORDS_LIMIT

        return f"""
        SELECT
            *,
            geog <-> ST_Transform(ST_SetSRID(ST_MakePoint({x}, {y}), 3857), 4326)::geography AS dist
        FROM
            {layer.value}
        ORDER BY
            dist
        LIMIT {limit};
        """

    def close(self):
        self.engine.dispose()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
