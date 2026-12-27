# Open Anchorages

**Global anchorage intelligence, open to everyone.**

Open Anchorages is a deterministic, globally uniform, reproducible open-data pipeline that discovers and names maritime anchorages worldwide (`-60°` to `+80°` latitude) exclusively from openly licensed hydrographic, earth-observation, vessel-density, and coastal-geometry datasets.

> **Important Notice:** All outputs are informational and research datasets only. **DO NOT USE FOR NAVIGATION.** Always consult official up-to-date nautical charts, Notices to Mariners, and local piloting conditions.

## Global Dataset Status

The global dataset (`global-anchorages-odbl.geojson`) covers all **1,964 canonical coastal tiles** worldwide (`-60°` to `+80°` latitude) with **181,504 reconciled coastal anchorages** (`100%` verified water positions, `85,583` resolved bathymetry depths in `1.5–30.0 m`, `70.0%` direct named features, `99.66%` Latin/romanized names).

## Overview

The pipeline applies a single uniform, location-independent method to every coastline on Earth:

1. **Physical Coastal Analysis**: Constructs a 75 m nearshore water lattice with 37.5 m exact ocean connectivity (carving sea-connected navigable estuaries/tidal rivers while eliminating disconnected inland lakes and preserving narrow fjord/harbor entrances), full 360° ray-cast fetch shelter (including mapped coral/rock reefs as wave barriers), and directional wave exposure from 30-year global surface wind climatology.
2. **Dual Satellite Land, Intertidal & Commercial Port Guards**: Combines OSM coastline polygons with 10 m multi-temporal Copernicus Sentinel-2 permanent/intertidal optical land detection, 30 m Copernicus DEM GLO-30 elevation, commercial/tanker anchorage category filtering, and onshore ocean-surf / cliff drop-off rejection — ensuring zero points fall on unmapped skerries, piers, drying mudflats, or industrial shipping channels.
3. **Orthogonal Evidence Fusion**: Max-pools signals within strictly separated evidence families (official charted anchorages, multi-resolution AIS vessel density, multi-season Sentinel-2 L2A boat groups and shifting-position recurrence, hydrographic/coastal infrastructure, and natural cove geomorphology) and sums across 450 m water-visible basins.
4. **Water-Geodesic Deduplication & Global Seam Reconciliation**: Collapses duplicate detections along curving bays via 8-connected shortest-water-path Dijkstra on the non-inflated navigable water mask (never crossing land or merging opposite sides of a peninsula), both within each tile (Pass 1) and across tile seams including the `±180°` antimeridian (Pass 2).
5. **Deterministic IDs, English/Latin Priority Naming & Full Provenance**: Emits deterministic WGS84 GeoJSON with coordinate-derived geohash IDs, priority-ordered internationally readable naming (official nautical sources → OpenStreetMap `name:en`/`int_name`/romanized → GeoNames/Wikidata → explicit cardinal geometric fallback), depth where resolved (`1.5–30.0 m`, preferring EMODnet 115 m DTM in Europe with GEBCO 2024 global fallback), and exact SHA-256 input provenance with zero personal or vessel-identifying data (no MMSI, IMO, or callsigns).

See [METHODOLOGY.md](METHODOLOGY.md) for the complete algorithmic specification.

## Open Data Sources

Every anchorage is derived strictly from openly licensed public datasets (full license details and attributions in [DATA_LICENSE.md](DATA_LICENSE.md)):

| Category | Dataset | Coverage | License |
|---|---|---|---|
| **Vessel Traffic (AIS)** | [World Bank / IMF Global Shipping Traffic Density (`0037580`)](https://datacatalog.worldbank.org/search/dataset/0037580/Global-Shipping-Traffic-Density) — Leisure layer (`0.005°` satellite AIS) | Global | CC BY 4.0 |
| **Vessel Traffic (AIS)** | [EMODnet Human Activities](https://emodnet.ec.europa.eu/en/human-activities) — Multi-year Sailing, Pleasure & Route Density (`1 km` AIS) | European seas | CC BY 4.0 |
| **Earth Observation** | [Copernicus Sentinel-2 L2A](https://earth-search.aws.element84.com/v1) (`10 m` B08/B04 + `20 m` SCL, multi-season) | Global | Copernicus Open Data |
| **Elevation / Land Guard** | [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/) (`30 m` surface elevation) | Global | Copernicus Open Data |
| **Bathymetry** | [EMODnet Bathymetry DTM](https://emodnet.ec.europa.eu/en/bathymetry) (`~115 m` European seas) & [GEBCO 2024 Grid](https://www.gebco.net/data_and_products/gridded_bathymetry_data/) (`15"` global) | Europe / Global | CC BY 4.0 / Public Domain |
| **Coastline & Maritime Map** | [OpenStreetMap](https://www.openstreetmap.org/) (`planet-latest.osm.pbf`, `land-polygons-split-4326`) | Global | ODbL 1.0 |
| **Wind Climatology** | [NOAA PSL NCEP Reanalysis](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.derived.html) (`1991–2020` monthly 10 m wind) | Global | Public Domain |
| **Official Hydrography & Names** | [NOAA S-57 ENCs & Coast Pilot](https://charts.noaa.gov/), [NGA World Port Index (Pub 150)](https://msi.nga.mil/), [Kartverket Ankerplasser](https://www.geonorge.no/), [GeoNames](https://www.geonames.org/) | Global / National | Public Domain / NLOD 2.0 / CC BY 4.0 |

## Output Schema

Each generated file is a WGS84 `FeatureCollection` of `Point` features:

```json
{
  "type": "Feature",
  "id": "anc-gh-sqw5z8k2m1",
  "geometry": { "type": "Point", "coordinates": [20.72415, 37.81243] },
  "properties": {
    "id": "anc-gh-sqw5z8k2m1",
    "lat": 37.81243,
    "lon": 20.72415,
    "name": "Example Bay",
    "name_source": "OpenStreetMap",
    "shelter_score": 0.7421,
    "sheltered_sectors": [0, 10, 20, 30, 250, 260, 270, 280, 290, 300, 310, 320, 330, 340, 350],
    "depth_m": 7.4,
    "provenance": [ ... ]
  }
}
```

- `id`: Deterministic 10-character geohash derived solely from `(lon, lat)` (`anc-gh-...`).
- `lat`, `lon`: Identical to `geometry.coordinates` (`[lon, lat]`).
- `name`, `name_source`: Resolved in fixed source precedence (`NOAA ENC` / `NOAA Coast Pilot` / `NGA WPI` / `Kartverket` → `OpenStreetMap` → `GeoNames` / `Wikidata` → `geometry` cardinal fallback).
- `shelter_score`, `sheltered_sectors`: Full 360° (10° step, 3 km fetch) shelter index `[0, 1]` and list of sheltered bearings in degrees.
- `depth_m`: Present when resolved bathymetry lies in `[1.5, 30.0]` m; omitted (with `depth_unresolved: true` recorded in provenance) when coarse bathymetry is land-averaged along steep shorelines.
- `provenance`: Array of source names, versions, object/tile identifiers, SHA-256 digests, and algorithm parameters.

## Quick Start

### 1. Run via Docker (Recommended)

```bash
docker build -t open-anchorages:latest .

# Run a single coastal tile (fast smoke test using a regional OSM PBF)
docker run --rm \
  -v /path/to/work:/data \
  -e DATA_DIR=/data \
  -e WORKERS=8 \
  -e TILE_IDS=t_N36_E0200 \
  -e OSM_PBF_URL=https://download.geofabrik.de/europe/greece-latest.osm.pbf \
  -e EMODNET_BBOX=19.5,35.5,23.0,38.5 \
  open-anchorages:latest

# Run the complete global build across all 1,964 coastal tiles (resumable)
docker run --rm \
  -v /path/to/work:/data \
  -e DATA_DIR=/data \
  -e WORKERS=16 \
  open-anchorages:latest
```

### 2. Local Python Installation & Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install --no-deps -e .
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

### 3. Independent Output Verification

```bash
python3 -m open_anchorages.verify /path/to/global-anchorages-odbl.geojson \
  --land-shp /path/to/land_polygons.shp
```

## License & Attribution

- **Code**: [MIT License](LICENSE)
- **Generated Dataset**: **ODbL 1.0** — see [DATA_LICENSE.md](DATA_LICENSE.md) for full attribution of every open dataset used.
