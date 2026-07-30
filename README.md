# multires-uav-risk-map-path-planning

Risk-aware path planning for BVLOS UAV flights over a multiresolution ground-risk
map. Geospatial features are aggregated into a bounded composite risk, stored in a
layered sampling quadtree that subdivides on the coefficient of variation of risk
samples, and searched with a multiplicative risk-aware A* variant.

## Requirements

Python 3.12 and PostgreSQL with PostGIS. Install dependencies with:

    poetry install

## Database

The risk model reads these tables from a PostGIS database:

    osm_polygons
    osm_lines
    osm_multilinestrings
    osm_points
    popdensity_polygons
    airspace_polygons
    elevation_rasters

Sources are OpenStreetMap, Statistics Canada census population density, airspace
classification polygons, and SRTM elevation rasters, loaded in EPSG:3857.

Set the connection details in the environment; no credentials are stored in the
code. `DatabaseConnector` reads `UAV_RISK_DB_URL` (a SQLAlchemy URL) and the index
script reads `UAV_RISK_DB_DSN` (a libpq DSN):

    export UAV_RISK_DB_URL=postgresql+psycopg2://USER:PASSWORD@localhost:5432/AlbertaData
    export UAV_RISK_DB_DSN="dbname=AlbertaData user=USER password=PASSWORD"

Either can also be passed as an argument. After loading, build the spatial
indexes:

    python -m database.create_spatial_indexes

## Running

All commands run from `src/`.

Build environments and plan paths for a region:

    python -m experiments.runner \
        --regions calgary_small \
        --thresholds 0.20 0.30 \
        --algorithms base_astar risk_astar_additive risk_astar_mult \
        --max-depth 6 \
        --lsg-grid-size 20 \
        --num-workers 4 \
        --results-dir ../results/calgary_small

Regions are `calgary`, `calgary_small`, `bow_valley`, `calgary_banff_corridor`,
`fort_mac` and `southern_alberta`. Start and end points are defined in
`experiments/scenarios.yaml`.

Supporting experiments:

    python -m experiments.kr_sensitivity      # risk-sensitivity sweep
    python -m experiments.additive_sweep      # additive cost weight sweep
    python -m experiments.lsg_paths           # planning on the uniform grid
    python -m experiments.determinism_check   # repeat-build comparison

Analysis over a results directory:

    python -m analysis.combine_results --base-dir ../results/calgary_small
    python -m analysis.statistics ../results/calgary_small
    python -m analysis.tables ../results/calgary_small
    python -m analysis.efr ../results/calgary_small

`combine_results` merges per-region output into one dataset, `statistics` writes
`statistics.json`, `tables` writes LaTeX tables, and `efr` converts path risk to
an expected fatality rate.

## Layout

    src/risk           composite risk model and database queries
    src/quadtree       layered sampling quadtree and neighbour finding
    src/pathfinding    A*, risk-aware cost functions, path metrics
    src/baseline       layered uniform grid baseline
    src/experiments    experiment runners and scenario definitions
    src/analysis       statistics, tables, expected fatality rate
    src/config         region and risk parameters
