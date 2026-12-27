# Open Anchorages — Methodology

This document specifies the global open-data anchorage discovery algorithm implemented in `src/open_anchorages/`.

## 1. Design Principles

1. **Globally Uniform & Location-Independent**: Every coastline between `-60°` and `+80°` latitude is processed with the same algorithm and parameters. No regional overrides or hand-curated coordinate lists are used.
2. **Strictly Open Data & Cryptographic Provenance**: Every coordinate, name, depth, and evidence tag is derived programmatically from openly licensed datasets (see [DATA_LICENSE.md](DATA_LICENSE.md)), with SHA-256 hashes recorded per input. No personal data or vessel identifiers (MMSI, IMO, callsigns) are emitted.
3. **Determinism**: Canonical sorting, fixed seeds (`PYTHONHASHSEED=0`), and deterministic spatial tie-breaking guarantee byte-identical outputs across fresh runs.

## 2. Global Coastal Tiling & Antimeridian Handling

Earth's navigable coastlines (`-60°` to `+80°` latitude) are partitioned into canonical non-overlapping WGS84 tiles (`src/open_anchorages/tiler.py`):

- **Latitude bands**: `2.0°` height (`70` bands).
- **Longitude width**: Chosen from clean divisors of `360°` (`2.0°, 2.5°, 3.0°, 4.0°, 5.0°, 6.0°, 8.0°, 9.0°, 10.0°, 12.0°, 15.0°`) closest to `2.0° / cos(lat)` so tile areas remain roughly equal from the equator to the Arctic.
- **Coastal filtering**: Intersecting the `9,769` grid cells against global OSM land polygons (using clipped land-area fraction to reject solid continental interiors even across split 1°×1° land polygons) retains exactly **`1,964` active coastal tiles**, skipping pure open ocean and deep inland deserts/continents.
- **Halo padding**: Each tile is evaluated with an `8.0 km` halo around its core bounds so 3 km fetch rays, 450 m basin pooling, naming, and suppression have zero border artifacts.

## 3. Physical Coastal Grid, Connectivity & Dual Satellite Land Guards

For each tile (`src/open_anchorages/coast.py`, `src/open_anchorages/geomorph.py`), a local Azimuthal Equidistant (AEQD) projection centered on the tile defines the physical lattice:

- **Water & Reef Fetch Lattice (`75 m`)**: Land polygons are rasterized conservatively (`all_touched=True`) for land clearance and ray-casting. Mapped coral and rock reefs (`natural=reef`, `seamark:type=reef|rock`) are added to the fetch barrier mask so outer reef lagoons accurately reflect wave shelter.
- **360° Fetch & Prevailing Wind Exposure**: 36 rays (10° step, up to `3,000 m`) compute isotropic shelter `mean((41 - r) / 40)`, longest contiguous sheltered arc (`0–360°`), and opposed-sector counts. Directional wave exposure (`src/open_anchorages/prevailing.py`) weights `sqrt(fetch / 3 km)` against 12-month NCEP 10 m wind climatology (`75%` directional `proj^4`, `25%` isotropic).
- **Exact Ocean Connectivity & Navigable Estuaries (`37.5 m` + `75 m`)**: A 4-connected component flood-fill from open sea (`>= 1.5 km` offshore) on a 2× finer (`37.5 m`) non-inflated water mask disconnects inland ponds and lakes while keeping narrow (`50–90 m`) navigable fjord and harbor entrances open. Sea-connected OSM tidal rivers, estuaries, and coastal lagoons (`>= 75 m` navigable width) are carved into the water lattice and marked as depth-unresolved river water where coarse bathymetry reports inland elevation.
- **Dual Independent Satellite Land Guards**:
  1. **10 m Multi-Temporal Sentinel-2 Optical Land (`src/open_anchorages/s2_stream_worker.py`)**: Across multi-season clear passes (`SCL in {4, 5, 6, 7}`, excluding snow/ice `SCL == 11`), flags unmapped rocky islets, piers, and intertidal drying flats that exhibit persistent NIR excess or vegetated NDVI above the local `±90 m` dark-water background ring, stored as a compact 2-bit DEFLATE GeoTIFF (`<tile_id>_optland.tif`).
  2. **30 m Copernicus DEM GLO-30 (`src/open_anchorages/glo30.py`)**: Flags any coastal cell with radar surface elevation `> 0.0 m`.
- **Bathymetry Validity & Exposed Drop-Off Guard (`src/open_anchorages/bathymetry.py`)**: Resolves depths in `[1.5, 30.0]` m, preferring pan-European EMODnet DTM (~115 m) where available with seamless GEBCO 2024 global fallback. Where coarse pixels average steep cliffs with land (`<= 0 m`), cells within the grid's land-averaging reach (`1,200 m` for GEBCO; `240 m` for finer grids) of wet water `<= 45 m` — or inside carved sea-connected estuaries — remain eligible as `depth_unresolved` without ever emitting a depth below `1.5 m`. Non-official candidates deeper than `18.5 m` along exposed/semi-exposed coasts (`shelter < 0.65`) or with `shelter < 0.38` are rejected (preserving deep sheltered fjords and volcanic calderas at `shelter >= 0.65`).
- **Navigational Hazard & Commercial Port Exclusions (`src/open_anchorages/hazards.py`, `src/open_anchorages/osm_features.py`)**: Excludes ENC restricted/traffic/cable/fairway areas and areal OSM hazards (`150 m` buffer), heavy commercial/container/bulk ports and vehicle ferry terminals (`240 m`), generic port quays (`70 m`), commercial ferry routes and submarine cables (`80 m`, distinguishing vehicle ferries and multi-route ferry hubs from single foot-only excursion shuttles), mapped drying tidal wetlands (`5 m`), reefs (`65 m`), commercial/tanker/cargo `seamark:anchorage:category` and commercial `anchor_berth` circles, and explicit no-anchoring or commercial marina interiors.

## 4. Multi-Season Sentinel-2 Boat & Flotilla Detection

`src/open_anchorages/s2_multiband.py` and `src/open_anchorages/s2_stream_worker.py` stream clipped 10 m Sentinel-2 L2A `B08` (NIR), `B04` (Red), and 20 m `SCL` windows directly over `/vsicurl/` without storing raw imagery on disk:

- **Spectral Disambiguation**: Requires pure `3×3` water (`SCL == 6`), positive contrast above the robust `11×11` ring median/MAD (excluding `3×3` center so crowded anchorages do not self-suppress) in **both** NIR and Red, low NDVI (`< 0.28`, rejecting floating kelp/algae), balanced NIR/Red contrast ratio (`0.35–2.8`, rejecting shallow sand/coral shoals), compact target area (`<= 6` pixels), and scene-level offshore glint/whitecap rejection.
- **Temporal & Geometric Classification**:
  - Removes static returns appearing within `18 m` across `>= 2` dates (rocks, fixed buoys, pilings).
  - Identifies **same-pass boat groups** (`>= 2` and `>= 3` moving vessels within `220 m` and `120 s`, separated by `>= 18 m`, with 2D principal width ratio `>= 0.12` for 3+ boat flotillas to separate swinging anchorages from linear pier rows).
  - Identifies **shifting-position multi-date recurrence** (`>= 2`, `>= 3`, and `>= 4` distinct dates within `200 m` at shifting individual positions).

## 5. Orthogonal 5-Family Evidence Fusion

To prevent intra-sensor double counting, signals are **max-pooled within each family** and **summed across independent families** within `450 m` water-visible basins (`src/open_anchorages/pipeline.py`):

| Family | Signal Sources | Role |
|---|---|---|
| **A — Official & Charted** | NOAA ENC (`ACHARE`/`ACHBRT`), OSM `seamark:type=anchorage`, GeoNames `ANCH`, Kartverket | Direct hydrographic anchorage designations |
| **B — Multi-Resolution AIS** | EMODnet Human Activities (multi-year climate-neutral `max(summer, winter)` & `|summer - winter|` local spatial excess + dwell/route ratio), World Bank Global Satellite AIS | Observed leisure/sailing vessel dwell separated from transit lanes |
| **C — Earth Observation** | Multi-season Sentinel-2 L2A same-pass flotillas, shifting-position recurrences, and sheltered moving vessels | Direct optical evidence of anchored boats worldwide |
| **D — Hydrography & Waterfront Access** | NGA World Port Index, NOAA Coast Pilot, GeoNames harbors/bays/coves, Wikidata, OSM bays with moorings/piers/services & active charter hubs | Mapped sheltered bays and marine access corroboration |
| **E — Coastal Geomorphology** | Enclosed navigable coves (`>= 210°–340°` shelter arc, swing room `>= 0.35`) | Natural pocket-cove corroboration in sparsely monitored waters |

Candidates require combined cross-family evidence `>= 3.55`. Dead-onshore ocean surf coasts (`wind_shelter < 0.22` without AIS context or near-360° enclosure) are rejected from optical detections to prevent breaking white surf foam from generating false positives, and uncorroborated optical-only candidates additionally require strong multi-date recurrence or calm anchored flotillas inside sheltered water (`<= 420 m` offshore).

## 6. Two-Pass Water-Geodesic Deduplication

- **Pass 1 (Per Tile)**: Candidates are ranked by vessel observation confirmation, cross-family evidence score, local signal anchoring, directional/isotropic shelter, swing room, depth-gradient preference (`2.5–10 m` ideal), and shore-standoff (penalizing shore-hugging cells only along open coasts `shelter < 0.65` so tight sheltered coves remain accurately centered). They are then suppressed by **8-connected shortest-water-path Dijkstra** (`800–1,650 m` depending on shelter and evidence strength) on the non-inflated navigable water mask (`nav_mask == 0`) with diagonal land corner-cutting strictly forbidden, collapsing duplicate pins within `520 m`, unobstructed sightline, or low path detour (`<= 650 m` and `d / eu <= 1.25`) while never merging distinct coves across headlands or opposite sides of a peninsula.
- **Pass 2 (Global Seam Reconciliation)**: Each tile retains points strictly inside its core bounds; points within `2.2 km` of any tile boundary are indexed on a 3D unit-sphere chord KDTree (handling `±180°` antimeridian wrap seamlessly) and reconciled using the identical 8-connected water-geodesic check against global coastline polygons.

## 7. Naming Precedence, Verification & Compute Profile

- **Naming (`src/open_anchorages/geo_utils.py`, `src/open_anchorages/inputs.py`)**: Within `1,450 m`, direct names resolve in strict priority: (1) official nautical agencies, (2) OpenStreetMap seamarks/bays/beaches (`name:en` → `int_name` → Latin local `name` → romanized tags → local fallback), (3) GeoNames/Wikidata (retaining Latin diacritics and romanizing non-Latin scripts). Latin-script direct names take precedence over non-Latin scripts and pure-digit labels are ignored. Between `1,450 m` and `5,000 m`, the nearest named feature receives a cardinal direction (`name_source="geometry"`); beyond `5,000 m`, an explicit `Unnamed <geohash>` fallback is emitted.
- **Verification (`src/open_anchorages/verify.py`)**: Independently verifies coordinate-derived geohash IDs, exact geometry/property parity, `[1.5, 30.0]` m depth bounds, zero land intersections against the coastline mask, required provenance fields, and absence of any vessel identifier keys.
- **Global Resource Profile**:
  - **OSM extraction**: `osmium tags-filter` + streaming GeoJSONSeq slicer uses `< 500 MB` RAM on the full ~89 GB OSM planet; the raw planet file is discarded immediately after extracting compact maritime tile layers.
  - **Sentinel-2 streaming**: Direct `/vsicurl/` windowed reads store **0 TB** of raw imagery on disk, persisting only `~2–4 GB` of compact detections and 2-bit `optland` GeoTIFFs across all `1,964` global tiles.
  - **End-to-end runtime**: ~12–20 hours on a single 16-core / 64 GB RAM machine with 350 GB NVMe storage (linearly shardable across multiple workers via `--shard i/N`).

---

## 9. V4 Anchorage Refinements & Local Compass Disambiguation

- **Pan-European 115 m EMODnet Bathymetry (`fetch_emodnet_bathy_eu.py`)**: All 186 European coastal 4° × 4° EMODnet DTM quads are assembled into a zero-copy VRT (`emodnet_bathy_eu.vrt`), substantially increasing depth resolution along steep Mediterranean, Atlantic, and Nordic coastlines while retaining GEBCO 2024 globally.
- **Local Compass Disambiguation (`tiler.disambiguate_local_names`)**: Whenever two or more reconciled anchorages within `8 km` share an identical normalized name (e.g., multiple sheltered coves around one island inheriting the island name), Pass 2 appends compact nautical compass suffixes `(N)`, `(NE)`, `(E)`, `(SE)`, `(S)`, `(SW)`, `(W)`, `(NW)` (refining to 16-wind sectors when needed) without modifying unrelated same-named places farther apart.

## 10. Independent Harbours/Marinas, Dry Docks/Boatyards & Mooring Buoy Field Pipelines

In addition to coastal anchorages, `open_anchorages.global_facilities` executes three mutually independent discovery methodologies across the same 1,964 coastal tiles from a single streaming OSM PBF pass (`osmium tags-filter` + `osmium export`), NOAA S-57 ENCs, and Overture Maps Places (`CDLA-Permissive-2.0`), followed by 3D ECEF cross-tile deduplication and strict naming/duplicate Quality Gates:

1. **Harbours & Marinas (`discover_marinas.py`)**:
   - Combines explicit OSM marinas/harbours, pontoon basins, harbourmasters, yacht clubs, and NOAA S-57 ENCs (`HRBFAC`, `SMCFAC`, `PONTON`) with a physical **Breakwater + Entrance-Light Town-Harbour detector** (paired breakwater/concrete mole + piers or red/green harbour entrance lights) to recover unmapped town quays and fishing harbours while rejecting beach groynes, rock riprap breakwaters, cargo/ferry terminals, and naval bases.
2. **Dry Docks & Boatyards (`discover_boatyards.py`)**:
   - Targets recreational and commercial yacht haul-out facilities (`waterway=boatyard`, `dock=drydock|floating|graving`, `industrial=shipyard|boatyard`, `crane:type=travel_lift|boat_hoist`, waterfront `boat_storage` hardstands, waterfront industrial boat workshops, NOAA `DRYDOC`/`GRIDRN`/`CRANES`), fused with strictly waterfront-corroborated **Overture Maps Places** (`CDLA-Permissive-2.0`).
   - Measures waterfront proximity across polygon edges and coastal dredged harbour basins (`CoastProximity.bbox_dist_m` + `_extract_harbour_basin_lines`) so large 500–750 m hardstands and canal-basin shipyards measure true water-edge distance while inland workshops, offices, clubs, and military dockyards are rejected.
3. **Mooring Buoy Fields (`discover_moorings.py`)**:
   - Strictly separates recreational mooring buoy fields from free anchorages by fusing explicit OpenSeaMap/OSM mooring buoys (`seamark:type=mooring` with `category=buoy`, `mooring=buoy|visitor`), designated `small_craft_mooring` areas, official NOAA S-57 ENCs (`MORFAC` `CATMOR=7` excluding `STATUS=8` private buoys; `ACHARE` `CATACH=8`), and explicitly named Overture mooring fields.
   - Clusters individual buoys using diameter-bounded anti-chaining clustering (`merge_m=220 m`, max cluster span `520 m`) centered on the buoy medoid, while excluding inland canal bollards/posts/dolphins, industrial ports, pier-equipped marina interiors, private/research/lighted buoys, and military moorings.
