import math
import re
from typing import Optional, Union

from common.types import (
    AirspaceResult,
    AirspaceType,
    OSMLineResult,
    OSMMultiLineStringResult,
    OSMPointResult,
    OSMPolygonResult,
    OSMPolygonType,
    Point3D,
    PopulationDensityResult,
)
from risk.distance_functions import quadratic_bspline_decay


BUILDING_DISTANCE_THRESHOLD_M = 75


LayerResult = Union[float, tuple[float, float], None]


def _lookup_weight(
    weights_root: dict,
    *path: str,
    default: float = 0.5,
) -> float:
    cur = weights_root
    last_default = default
    for key in path:
        if not isinstance(cur, dict):
            return float(cur)
        if "_default" in cur:
            last_default = float(cur["_default"])
        if key in cur:
            cur = cur[key]
        else:
            return last_default
    if isinstance(cur, (int, float)):
        return float(cur)
    if isinstance(cur, dict) and "_default" in cur:
        return float(cur["_default"])
    return last_default


def _weights_root(risk_classifications: dict) -> dict:
    return risk_classifications.get("_weights", {})


def aggregate_layers(
    layer_partials: dict[str, tuple[float, float]],
    layer_weights: dict[str, float],
    default_weight: float = 1.0,
) -> Optional[float]:
    num = 0.0
    den = 0.0
    for layer, (w_r_sum, w_sum) in layer_partials.items():
        if w_sum <= 0.0:
            continue
        r_layer = w_r_sum / w_sum
        w_layer = float(layer_weights.get(layer, default_weight))
        num += w_layer * r_layer
        den += w_layer
    if den <= 0.0:
        return None
    return num / den


def get_population_risk(
    population_features: Optional[list[PopulationDensityResult]],
    max_distance: float,
    risk_classifications: dict,
) -> LayerResult:
    if not population_features:
        return None

    from config.risk_parameters import get_risk_parameters
    d_ref = float(get_risk_parameters().population_reference_density)

    weights_root = _weights_root(risk_classifications)
    w_pop = float(weights_root.get("_population", 5.0))

    weighted_sum = 0.0
    weight_sum = 0.0
    for feature in population_features:
        density = float(feature.population_density)
        risk = min(1.0, density / d_ref) if d_ref > 0 else 0.0
        decay = quadratic_bspline_decay(feature.distance, max_distance)
        weighted_sum += w_pop * risk * decay
        weight_sum += w_pop

    if weight_sum == 0.0:
        return None
    return (weighted_sum, weight_sum)


def get_airspace_risk(
    airspace_features: Optional[list[AirspaceResult]],
    max_distance: float,
    risk_classifications: dict,
) -> LayerResult:
    if not airspace_features:
        return None

    for feature in airspace_features:
        if feature.airspace_type == AirspaceType.NO_FLY_ZONE:
            return -1.0

    airspace_values = risk_classifications["airspace_polygons"]["airspace_type"]
    weights_root = _weights_root(risk_classifications)
    default_w = float(weights_root.get("_default", 0.5))

    weighted_sum = 0.0
    weight_sum = 0.0
    for feature in airspace_features:
        atype = feature.airspace_type.value
        risk = float(airspace_values.get(atype, 0.0))
        decay = quadratic_bspline_decay(feature.distance, max_distance)
        w = _lookup_weight(weights_root, "airspace_polygons", atype, default=default_w)
        weighted_sum += w * risk * decay
        weight_sum += w

    if weight_sum == 0.0:
        return None
    return (weighted_sum, weight_sum)


def get_osm_lines_risk(
    line_features: Optional[list[OSMLineResult]],
    max_distance: float,
    risk_classifications: dict,
) -> LayerResult:
    if not line_features:
        return None

    osm_lines_values = risk_classifications["osm_lines"]
    weights_root = _weights_root(risk_classifications)
    default_w = float(weights_root.get("_default", 0.5))

    weighted_sum = 0.0
    weight_sum = 0.0
    for feature in line_features:
        ftype = feature.feature_type.value
        fsubtype = feature.feature_value
        type_dict = osm_lines_values.get(ftype, {})
        risk = float(type_dict.get(fsubtype, 0.0))
        decay = quadratic_bspline_decay(feature.distance, max_distance)
        w = _lookup_weight(
            weights_root, "osm_lines", ftype, fsubtype, default=default_w
        )
        weighted_sum += w * risk * decay
        weight_sum += w

    if weight_sum == 0.0:
        return None
    return (weighted_sum, weight_sum)


def get_osm_multilinestrings_risk(
    mline_features: Optional[list[OSMMultiLineStringResult]],
    max_distance: float,
    risk_classifications: dict,
) -> LayerResult:
    if not mline_features:
        return None

    mlines_values = risk_classifications["osm_multilinestrings"]
    weights_root = _weights_root(risk_classifications)
    default_w = float(weights_root.get("_default", 0.5))

    weighted_sum = 0.0
    weight_sum = 0.0
    for feature in mline_features:
        matches = re.search(r'"route"=>"([^"]+)"', feature.feature_value)
        if not matches:
            continue

        route_type = matches.group(1)
        risk = float(mlines_values.get(route_type, 0.0))
        decay = quadratic_bspline_decay(feature.distance, max_distance)
        w = _lookup_weight(
            weights_root, "osm_multilinestrings", route_type, default=default_w
        )
        weighted_sum += w * risk * decay
        weight_sum += w

    if weight_sum == 0.0:
        return None
    return (weighted_sum, weight_sum)


def get_osm_points_risk(
    point_features: Optional[list[OSMPointResult]],
    max_distance: float,
    risk_classifications: dict,
) -> LayerResult:
    if not point_features:
        return None

    osm_points_values = risk_classifications["osm_points"]
    weights_root = _weights_root(risk_classifications)
    default_w = float(weights_root.get("_default", 0.5))

    weighted_sum = 0.0
    weight_sum = 0.0
    for feature in point_features:
        ftype = feature.feature_type.value
        fsubtype = feature.feature_value
        type_dict = osm_points_values.get(ftype, {})

        if fsubtype == "other":
            risk = float(type_dict.get("other", 0.0))
        else:
            risk = float(type_dict.get(fsubtype, 0.0))

        decay = quadratic_bspline_decay(feature.distance, max_distance)
        w = _lookup_weight(
            weights_root, "osm_points", ftype, fsubtype, default=default_w
        )
        weighted_sum += w * risk * decay
        weight_sum += w

    if weight_sum == 0.0:
        return None
    return (weighted_sum, weight_sum)


def get_osm_polygons_risk(
    polygon_features: Optional[list[OSMPolygonResult]],
    sample_point: Point3D,
    max_distance: float,
    risk_classifications: dict,
) -> LayerResult:
    if not polygon_features:
        return None

    from config.risk_parameters import get_risk_parameters
    bldg_radius = float(get_risk_parameters().building_distance_threshold_m)

    osm_polygons_values = risk_classifications["osm_polygons"]
    default_heights = osm_polygons_values["default_heights"]
    weights_root = _weights_root(risk_classifications)
    default_w = float(weights_root.get("_default", 0.5))

    weighted_sum = 0.0
    weight_sum = 0.0

    for feature in polygon_features:
        ftype = feature.feature_type.value
        type_dict = osm_polygons_values.get(ftype, {})
        fsubtype = feature.feature_value
        if fsubtype in type_dict:
            base_risk = float(type_dict[fsubtype])
        else:
            base_risk = float(type_dict.get("other", type_dict.get("_default", 0.5)))

        polygon_height = _get_polygon_height(feature, default_heights)

        if polygon_height is None:
            decay = quadratic_bspline_decay(feature.distance, max_distance)
            risk = base_risk * decay
        else:
            uav_below_building_top = sample_point.z < polygon_height + 1.0
            sample_inside_footprint = feature.distance < 1.0
            if uav_below_building_top and sample_inside_footprint:
                return -1.0

            d_h = feature.distance
            d_v = max(0.0, sample_point.z - polygon_height)
            d_3d = math.hypot(d_h, d_v)
            risk = min(1.0, base_risk * quadratic_bspline_decay(d_3d, bldg_radius))

        w = _lookup_weight(
            weights_root,
            "osm_polygons",
            feature.feature_type.value,
            feature.feature_value,
            default=default_w,
        )
        weighted_sum += w * risk
        weight_sum += w

    if weight_sum == 0.0:
        return None
    return (weighted_sum, weight_sum)


def _get_polygon_height(
    polygon: OSMPolygonResult, default_heights: dict
) -> Optional[float]:
    tags = polygon.tags or ""

    if "height" in tags:
        height_match = re.search(r'height"=>"([\d.]+)"', tags)
        if height_match:
            return float(height_match.group(1))

    default_height = float(default_heights.get("building", 10.0))
    if polygon.feature_type == OSMPolygonType.BUILDING and "house" in polygon.feature_value:
        default_height = float(default_heights.get("house", 6.0))

    if "levels" in tags:
        levels_match = re.search(r'levels"=>"([\d]+)"', tags)
        if levels_match:
            meters_per_level = float(default_heights.get("_meters_per_level", 3.5))
            return float(int(levels_match.group(1))) * meters_per_level

    if polygon.feature_type == OSMPolygonType.BUILDING:
        return default_height

    if polygon.feature_type == OSMPolygonType.NATURAL and "wood" in polygon.feature_value:
        return float(default_heights.get("tree", 15.0))

    if polygon.feature_type == OSMPolygonType.LEISURE and (
        "park" in polygon.feature_value or "golf_course" in polygon.feature_value
    ):
        return float(default_heights.get("tree", 15.0))

    return None
