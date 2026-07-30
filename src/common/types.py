from dataclasses import dataclass
from enum import Enum
from typing import Optional


@dataclass
class Point3D:
    x: float
    y: float
    z: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def as_list_2d(self) -> list[float]:
        return [self.x, self.y]

    def as_list_3d(self) -> list[float]:
        return [self.x, self.y, self.z]

    def copy_with_altitude(self, new_z: float) -> "Point3D":
        return Point3D(x=self.x, y=self.y, z=new_z)


@dataclass
class SpatialBounds:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2, (self.y_min + self.y_max) / 2)

    def contains(self, x: float, y: float) -> bool:
        return self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max


@dataclass
class SamplePoint:
    point: Point3D
    size: float
    cartesian_size: Optional[float] = None


@dataclass
class NodeRiskIndices:

    mean_risk: Optional[float]
    max_risk: Optional[float]
    cv: Optional[float]
    sample_count: int


@dataclass
class RiskAndVariationResult:
    risk: Optional[float]
    variation: Optional[float]


@dataclass
class FeatureRiskResult:
    feature_id: str
    feature_type: str
    risk_value: float
    distance: float
    weight: float
    decay_factor: float

    @property
    def weighted_risk(self) -> float:
        return self.weight * self.risk_value * self.decay_factor


@dataclass
class PopulationDensityResult:

    distance: float
    population_density: float
    normalized_density: float


class AirspaceType(Enum):

    ADVISORY = "advisory"
    CONTROL_ZONE = "control_zone"
    NO_FLY_ZONE = "no_fly_zone"


@dataclass
class AirspaceResult:

    distance: float
    airspace_type: AirspaceType


class OSMLineType(Enum):

    HIGHWAY = "highway"
    WATERWAY = "waterway"
    AERIALWAY = "aerialway"
    BARRIER = "barrier"
    MAN_MADE = "man_made"
    OTHER = "other"


@dataclass
class OSMLineResult:

    distance: float
    feature_value: str
    feature_type: OSMLineType


@dataclass
class OSMMultiLineStringResult:

    distance: float
    feature_value: str


class OSMPointType(Enum):

    BARRIER = "barrier"
    HIGHWAY = "highway"
    PLACE = "place"
    MAN_MADE = "man_made"
    OTHER = "other"


@dataclass
class OSMPointResult:

    distance: float
    feature_value: str
    feature_type: OSMPointType


class OSMPolygonType(Enum):

    AEROWAY = "aeroway"
    AMENITY = "amenity"
    BARRIER = "barrier"
    BOUNDARY = "boundary"
    BUILDING = "building"
    CRAFT = "craft"
    GEOLOGICAL = "geological"
    HISTORIC = "historic"
    LANDUSE = "landuse"
    LEISURE = "leisure"
    MAN_MADE = "man_made"
    MILITARY = "military"
    NATURAL = "natural"
    OFFICE = "office"
    PLACE = "place"
    SHOP = "shop"
    SPORT = "sport"
    TOURISM = "tourism"
    OTHER = "other"


@dataclass
class OSMPolygonResult:

    distance: float
    feature_value: str
    feature_type: OSMPolygonType
    tags: str = ""
