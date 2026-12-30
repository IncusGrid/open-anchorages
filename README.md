# Open Anchorages

**Global anchorage, harbour, boatyard, and mooring intelligence — open to everyone.**

Open Anchorages is a deterministic, globally uniform, reproducible open-data suite that discovers and names coastal anchorages, harbours/marinas, dry docks/boatyards, and mooring buoy fields worldwide (`-60°` to `+80°` latitude) exclusively from openly licensed hydrographic, earth-observation, vessel-density, place, and coastal-geometry datasets.

> **Important Notice:** All outputs are informational and research datasets only. **DO NOT USE FOR NAVIGATION.** Always consult official up-to-date nautical charts, Notices to Mariners, and local piloting conditions.

## Release 1.2.0 Global Dataset Summary

Built uniformly across all **1,964 canonical coastal tiles** worldwide (`-60°` to `+80°` latitude), Release `1.2.0` comprises **168,754** verified global coastal maritime places across four independent open-data pipelines with Stage-2 plausibility verification and self-retiring cross-release carryover patches:

| Dataset | Release Asset | Count | Methodology & Sources | License |
|---|---|---:|---|---|
| **Coastal Anchorages** | `global-anchorages-v1.2.0-odbl.geojson.zst` | **139,070** | Multi-season Sentinel-2 L2A + World Bank/EMODnet/NOAA MarineCadastre AIS + multi-tier high-res bathymetry (NOAA CUDEM 37 m US / EMODnet 2024 115 m EU / GEBCO 2024) + GLO-30 + fresh OSM planet + official registries; Pareto noise pruning (`−35,803` vs `v1.1.0`), Stage-2 verification, and `1,138` self-retiring `v1.0.0`/`v1.1.0` carryover bays with full `source_release` provenance | ODbL 1.0 |
| **Harbours & Marinas** | `global-marinas-odbl.geojson` | **21,146** | OSM marinas, harbours, breakwater + entrance-light town-harbour detector, waterfront piers, strict inland (`≤ 550 m`) & lone-node infrastructure guards, Stage-2 verification, Overture maritime places, and NOAA S-57 ENCs (`HRBFAC`/`SMCFAC`/`PONTON`) | ODbL 1.0 |
| **Dry Docks & Boatyards** | `global-boatyards-odbl.geojson` | **6,475** | OSM boatyards, dry docks, travel-lifts, haul-out cranes, NOAA ENCs (`DRYDOC`/`GRIDRN`/`CRANES`), waterfront-corroborated Overture Maps Places, and official open registries (Balearics PortsIB Zona Varada) | ODbL 1.0 + CDLA-Permissive-2.0 |
| **Mooring Buoy Fields** | `global-moorings-odbl.geojson` | **2,063** | OpenSeaMap/OSM recreational mooring buoys & small-craft mooring areas, NOAA ENCs (`MORFAC` `CATMOR=7`, `ACHARE` `CATACH=8`), Overture mooring fields, and official public visitor mooring registries (QLD QPWS, NSW Maritime, Balearics Posidonia, NL Marrekrite) | ODbL 1.0 + CDLA-Permissive-2.0 |

All four datasets include verified `SHA256SUMS.txt` checksums and zero personal or vessel-identifying data (no MMSI, IMO, or callsigns).

## Overview

### 1. Coastal Anchorages (`open_anchorages.global_runner`)
1. **Physical Coastal Analysis**: Constructs a 75 m nearshore water lattice with 37.5 m exact ocean connectivity (carving sea-connected navigable estuaries/tidal rivers while eliminating disconnected inland lakes and preserving narrow fjord/harbor entrances), full 360° ray-cast fetch shelter (including mapped coral/rock reefs as wave barriers), and directional wave exposure from 30-year global surface wind climatology.
2. **Dual Satellite Land, Intertidal & Commercial Port Guards**: Combines OSM coastline polygons with 10 m multi-temporal Copernicus Sentinel-2 permanent/intertidal optical land detection, 30 m Copernicus DEM GLO-30 elevation, commercial/tanker anchorage category filtering, and onshore ocean-surf / cliff drop-off rejection — ensuring zero points fall on unmapped skerries, piers, drying mudflats, or industrial shipping channels.
3. **Orthogonal Evidence Fusion**: Max-pools signals within strictly separated evidence families (official charted anchorages, multi-resolution AIS vessel density, multi-season Sentinel-2 L2A boat groups and shifting-position recurrence, hydrographic/coastal infrastructure, and natural cove geomorphology) and sums across 450 m water-visible basins.
4. **Water-Geodesic Deduplication, Global Seam Reconciliation & Local Compass Disambiguation**: Collapses duplicate detections along curving bays via 8-connected shortest-water-path Dijkstra on the non-inflated navigable water mask (never crossing land or merging opposite sides of a peninsula), both within each tile (Pass 1) and across tile seams including the `±180°` antimeridian (Pass 2), and appends compact compass suffixes (`(N)`, `(SW)`, `(E)`, …) when multiple anchorages within 8 km share the same name.
5. **Deterministic IDs, English/Latin Priority Naming & Full Provenance**: Emits deterministic WGS84 GeoJSON with coordinate-derived geohash IDs, priority-ordered internationally readable naming (official nautical sources → OpenStreetMap `name:en`/`int_name`/romanized → GeoNames/Wikidata → explicit cardinal geometric fallback), depth where resolved (`1.5–30.0 m`, preferring pan-European 115 m EMODnet Bathymetry DTM with GEBCO 2024 global fallback), and exact SHA-256 input provenance.

### 2. Harbours/Marinas, Boatyards & Mooring Buoy Fields (`open_anchorages.global_facilities`)
Three dedicated, mutually independent open-data pipelines stream a single OSM PBF (`osmium tags-filter` + `osmium export`) alongside NOAA S-57 ENCs and Overture Maps Places (`CDLA-Permissive-2.0`) across all 1,964 coastal tiles with 3D ECEF cross-tile deduplication and strict naming/duplicate Quality Gates:
- **Harbours & Marinas (`discover_marinas.py`)**: Fuses explicit marinas/harbours, pontoon basins, NOAA ENCs, and a breakwater + entrance-light town-harbour detector (recovering unmapped Mediterranean/coastal town quays while rejecting beach groynes, rock riprap, cargo terminals, and naval bases).
- **Dry Docks & Boatyards (`discover_boatyards.py`)**: Targets haul-out yards, dry docks, travel-lifts, waterfront hardstands, NOAA `DRYDOC`/`GRIDRN`/`CRANES`, and waterfront-corroborated Overture Maps shipyards/boatyards with polygon-edge coastline & harbour-basin proximity (`CoastProximity.bbox_dist_m`).
- **Mooring Buoy Fields (`discover_moorings.py`)**: Clusters recreational mooring buoys (`seamark:type=mooring` `category=buoy`, `MORFAC` `CATMOR=7`), `small_craft_mooring` areas (`ACHARE` `CATACH=8`), and explicit mooring fields with diameter-bounded anti-chaining clustering while excluding inland canal bollards/posts/dolphins, industrial ports, marina interiors, private/research/lighted buoys, and military moorings.

See [METHODOLOGY.md](METHODOLOGY.md) for the complete algorithmic specification.

## Open Data Sources

Every place is derived strictly from openly licensed public datasets (full license details and attributions in [DATA_LICENSE.md](DATA_LICENSE.md)):

| Category | Dataset | Coverage | License |
|---|---|---|---|
| **Vessel Traffic (AIS)** | [World Bank / IMF Global Shipping Traffic Density (`0037580`)](https://datacatalog.worldbank.org/search/dataset/0037580/Global-Shipping-Traffic-Density) — Leisure layer (`0.005°` satellite AIS) | Global | CC BY 4.0 |
| **Vessel Traffic (AIS)** | [EMODnet Human Activities](https://emodnet.ec.europa.eu/en/human-activities) — Multi-year Sailing, Pleasure & Route Density (`1 km` AIS) | European seas | CC BY 4.0 |
| **Earth Observation** | [Copernicus Sentinel-2 L2A](https://earth-search.aws.element84.com/v1) (`10 m` B08/B04 + `20 m` SCL, multi-season) | Global | Copernicus Open Data |
| **Elevation / Land Guard** | [Copernicus DEM GLO-30](https://dataspace.copernicus.eu/) (`30 m` surface elevation) | Global | Copernicus Open Data |
| **Vessel Traffic (AIS)** | [NOAA MarineCadastre AIS](https://marinecadastre.gov/ais/) — Recreational anchored vessel bouts (hashed vessel keys, zero raw MMSI) | United States | Public Domain |
| **Bathymetry** | [NOAA CUDEM](https://coast.noaa.gov/htdata/raster2/elevation/NCEI_ninth_Topobathy_2014_8483/) (`~37 m` US lidar), [EMODnet Bathymetry DTM 2024](https://emodnet.ec.europa.eu/en/bathymetry) (`~115 m` Europe) & [GEBCO 2024 Grid](https://www.gebco.net/data_and_products/gridded_bathymetry_data/) (`15"` global) | US / Europe / Global | Public Domain / CC BY 4.0 |
| **Official Mooring & Boatyard Registries** | QLD QPWS Public Moorings, NSW Maritime Moorings, Balearics Posidonia Moorings & PortsIB Zona Varada, NL Friesland Marrekrite | AU / ES / NL | CC BY 4.0 / Open Gov |
| **Coastline & Maritime Map** | [OpenStreetMap](https://www.openstreetmap.org/) (`planet-latest.osm.pbf`, `land-polygons-split-4326`) | Global | ODbL 1.0 |
| **Maritime Places** | [Overture Maps Foundation Places](https://overturemaps.org/) (`2026-12-16.0` GeoParquet) | Global | CDLA-Permissive-2.0 |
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

### 3. Global Harbours, Boatyards & Mooring Buoy Fields

```bash
# Optional: fetch global maritime Overture Maps Places (CDLA-Permissive-2.0, requires duckdb)
python3 -m open_anchorages.fetch_overture_places \
  --out /path/to/work/raw/overture-maritime.jsonl

# Build global-marinas-odbl.geojson, global-boatyards-odbl.geojson, and global-moorings-odbl.geojson
python3 -m open_anchorages.global_facilities \
  --pbf /path/to/work/raw/planet-latest.osm.pbf \
  --mooring-pbf /path/to/work/raw/maritime-planet.osm.pbf \
  --noaa-encs-zip /path/to/work/raw/All_ENCs.zip \
  --overture-jsonl /path/to/work/raw/overture-maritime.jsonl \
  --tiles /path/to/work/global_tiles.json \
  --land-shp /path/to/work/land_polygons/land_polygons.shp \
  --tiles-dir /path/to/work/tiles_fac \
  --out /path/to/work/output \
  --workers 16
```

### 4. Independent Output Verification

```bash
python3 -m open_anchorages.verify /path/to/global-anchorages-odbl.geojson \
  --land-shp /path/to/land_polygons.shp
```

### 5. Publishing a Dataset Release

Use `scripts/publish_release.sh` to validate all four global GeoJSON/Zstd datasets (JSON schema + zero-PII check), regenerate and verify `SHA256SUMS.txt`, and upload a tagged GitHub Release:

```bash
# Dry run first
./scripts/publish_release.sh v1.0.0 /path/to/release_dir --dry-run

# Create & publish GitHub Release (uses RELEASE_NOTES_<tag>.md if present, or auto-generates notes)
./scripts/publish_release.sh v1.0.0 /path/to/release_dir
```

## License & Attribution

- **Code**: [MIT License](LICENSE)
- **Generated Datasets**: **ODbL 1.0** (with Overture Maps Foundation Places under **CDLA-Permissive-2.0** for boatyards and mooring fields) — see [DATA_LICENSE.md](DATA_LICENSE.md) for full attribution of every open dataset used.
