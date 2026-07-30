from dataclasses import dataclass
from typing import Dict

from common.types import SpatialBounds


@dataclass
class RegionDefinition:
    name: str
    description: str
    center_lat: float
    center_lon: float
    width_km: float
    height_km: float
    altitudes: list[float]


REGIONS = {
    'calgary': RegionDefinition(
        name='calgary',
        description='Calgary urban area',
        center_lat=51.0447,
        center_lon=-114.0719,
        width_km=20.0,
        height_km=20.0,
        altitudes=[30, 60, 90, 120],
    ),

    'calgary_small': RegionDefinition(
        name='calgary_small',
        description='Calgary downtown core (for quick testing)',
        center_lat=51.0447,
        center_lon=-114.0719,
        width_km=5.0,
        height_km=5.0,
        altitudes=[60, 120],
    ),

    'fort_mac': RegionDefinition(
        name='fort_mac',
        description='Fort McMurray area',
        center_lat=56.7267,
        center_lon=-111.3790,
        width_km=15.0,
        height_km=15.0,
        altitudes=[30, 60, 90, 120],
    ),

    'southern_alberta': RegionDefinition(
        name='southern_alberta',
        description='Southern Alberta low-density corridor',
        center_lat=50.5,
        center_lon=-113.5,
        width_km=60.0,
        height_km=60.0,
        altitudes=[30, 60, 90, 120],
    ),

    'calgary_banff_corridor': RegionDefinition(
        name='calgary_banff_corridor',
        description='Calgary -> Cochrane -> Kananaskis -> Canmore -> Banff corridor (wide risk dynamic range)',
        center_lat=51.07,
        center_lon=-114.90,
        width_km=150.0,
        height_km=50.0,
        altitudes=[30, 60, 90, 120],
    ),

    'bow_valley': RegionDefinition(
        name='bow_valley',
        description='Bow Valley between Canmore and Banff townsites (steep terrain, multi-altitude routing)',
        center_lat=51.13,
        center_lon=-115.45,
        width_km=35.0,
        height_km=35.0,
        altitudes=[30, 60, 90, 120, 150],
    ),
}


def get_region(region_name: str) -> RegionDefinition:
    if region_name not in REGIONS:
        available = ', '.join(REGIONS.keys())
        raise KeyError(f"Region '{region_name}' not found. Available: {available}")

    return REGIONS[region_name]


def get_bounds_3857(region: RegionDefinition) -> SpatialBounds:
    from pyproj import Transformer

    transformer = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)

    center_x, center_y = transformer.transform(region.center_lon, region.center_lat)

    width_m = region.width_km * 1000
    height_m = region.height_km * 1000

    x_min = center_x - width_m / 2
    x_max = center_x + width_m / 2
    y_min = center_y - height_m / 2
    y_max = center_y + height_m / 2

    return SpatialBounds(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max
    )


def get_cache_path(region_name: str, tau_cv: float, suffix: str = '') -> str:
    from pathlib import Path

    cache_dir = Path('src/data/lsq_cache')
    cache_dir.mkdir(parents=True, exist_ok=True)

    filename = f"lsq_{region_name}_cv{tau_cv:.2f}{suffix}.pkl"
    return str(cache_dir / filename)
