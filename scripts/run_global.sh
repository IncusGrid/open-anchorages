#!/usr/bin/env bash
# End-to-end resumable global Open Anchorages build across all 1,964 coastal tiles (-60..+80 deg).
# Every step skips already-completed artifacts so interrupted runs resume cleanly.
set -euo pipefail

DATA_DIR="${DATA_DIR:-/data}"
WORKERS="${WORKERS:-$(nproc)}"
S2_WORKERS="${S2_WORKERS:-${WORKERS}}"
SHARD="${SHARD:-0/1}"
TILE_IDS="${TILE_IDS:-}"
TILE_LIMIT="${TILE_LIMIT:-0}"
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-0}"
SKIP_S2="${SKIP_S2:-0}"
SKIP_EMODNET="${SKIP_EMODNET:-0}"
RECONCILE="${RECONCILE:-1}"
OSM_SNAPSHOT_DATE="${OSM_SNAPSHOT_DATE:-$(date -u +%Y-%m-%d)}"
OSM_PBF_URL="${OSM_PBF_URL:-https://planet.openstreetmap.org/pbf/planet-latest.osm.pbf}"

RAW="${DATA_DIR}/raw"
TILES_JSON="${DATA_DIR}/global_tiles.json"
LAND_DIR="${DATA_DIR}/land_polygons"
OSM_TILES_DIR="${DATA_DIR}/tiles_osm"
S2_TILES_DIR="${DATA_DIR}/tiles_s2"
GLO30_DIR="${RAW}/glo30"
OUT_DIR="${DATA_DIR}/output"

mkdir -p "${RAW}" "${LAND_DIR}" "${OSM_TILES_DIR}" "${S2_TILES_DIR}" "${GLO30_DIR}" "${OUT_DIR}"

echo "=== [Open Anchorages Global Build] DATA_DIR=${DATA_DIR} WORKERS=${WORKERS} SHARD=${SHARD} TILE_IDS=${TILE_IDS:-ALL} ==="

fetch_if_missing() {
  local url="$1" dst="$2"
  if [[ ! -f "${dst}" ]]; then
    echo "Downloading $(basename "${dst}") ..."
    aria2c -x 8 -s 8 -c --max-tries=5 --retry-wait=10 -d "$(dirname "${dst}")" -o "$(basename "${dst}")" "${url}" \
      || curl -fSL --retry 5 --retry-delay 10 -C - -o "${dst}" "${url}"
  fi
}

# Step 1: Acquire open global datasets (resumable, zero credentials)
if [[ "${SKIP_DOWNLOAD}" != "1" ]]; then
  echo "--- Step 1/6: Acquiring public global open datasets ---"
  fetch_if_missing "https://osmdata.openstreetmap.de/download/land-polygons-split-4326.zip" "${RAW}/land-polygons-split-4326.zip"
  fetch_if_missing "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.derived/surface_gauss/uwnd.10m.mon.ltm.1991-2020.nc" "${RAW}/uwnd.10m.mon.ltm.1991-2020.nc"
  fetch_if_missing "https://downloads.psl.noaa.gov/Datasets/ncep.reanalysis.derived/surface_gauss/vwnd.10m.mon.ltm.1991-2020.nc" "${RAW}/vwnd.10m.mon.ltm.1991-2020.nc"
  fetch_if_missing "https://datacatalogfiles.worldbank.org/ddh-published/0037580/5/DR0045401/ShipDensity_Leisure.zip" "${RAW}/traffic-leisure.zip"
  fetch_if_missing "https://download.geonames.org/export/dump/allCountries.zip" "${RAW}/allCountries.zip"
  fetch_if_missing "https://msi.nga.mil/apology_objects/WPI.zip" "${RAW}/WPI.zip" || true
  fetch_if_missing "https://nedlasting.geonorge.no/geonorge/KystOgFiskeri/Ankerplasser/GML/KystOgFiskeri_0000_Norge_25833_Ankerplasser_GML.zip" "${RAW}/Ankerplasser.zip" || true
  fetch_if_missing "https://charts.noaa.gov/ENCs/All_ENCs.zip" "${RAW}/All_ENCs.zip" || true
  fetch_if_missing "https://charts.noaa.gov/ENCs/ENCProdCat.xml" "${RAW}/ENCProdCat.xml" || true

  if [[ ! -f "${RAW}/gebco_2024_global.vrt" ]]; then
    fetch_if_missing "https://www.bodc.ac.uk/data/open_download/gebco/gebco_2024/geotiff/" "${RAW}/gebco_2024_geotiff.zip"
    mkdir -p "${RAW}/gebco"
    unzip -q -o "${RAW}/gebco_2024_geotiff.zip" -d "${RAW}/gebco"
    gdalbuildvrt "${RAW}/gebco_2024_global.vrt" "${RAW}/gebco"/*.tif
    rm -f "${RAW}/gebco_2024_geotiff.zip"
  fi

  if [[ ! -f "${RAW}/shipdensity_leisure.tif" && -f "${RAW}/traffic-leisure.zip" ]]; then
    mkdir -p "${RAW}/wb_tmp"
    unzip -q -o "${RAW}/traffic-leisure.zip" -d "${RAW}/wb_tmp"
    TIF_WB="$(find "${RAW}/wb_tmp" -iname '*.tif' | head -n 1)"
    mv "${TIF_WB}" "${RAW}/shipdensity_leisure.tif"
    rm -rf "${RAW}/wb_tmp" "${RAW}/traffic-leisure.zip"
  fi

  if [[ ! -f "${OSM_TILES_DIR}/.done" && ! -f "${RAW}/maritime-planet.osm.pbf" ]]; then
    fetch_if_missing "${OSM_PBF_URL}" "${RAW}/input.osm.pbf"
  fi

  if [[ "${SKIP_EMODNET}" != "1" && ! -f "${RAW}/emodnet/.done" ]]; then
    mkdir -p "${RAW}/emodnet"
    EM_ARGS=(--out "${RAW}/emodnet" --workers 4)
    [[ -n "${EMODNET_BBOX:-}" ]] && EM_ARGS+=(--bbox "${EMODNET_BBOX}")
    python3 -m open_anchorages.fetch_emodnet_eu "${EM_ARGS[@]}" && touch "${RAW}/emodnet/.done" || true
  fi
fi

LAND_SHP="$(find "${LAND_DIR}" -name 'land_polygons.shp' | head -n 1 || true)"
if [[ -z "${LAND_SHP}" ]]; then
  echo "--- Extracting OSM coastline polygons ---"
  unzip -q -o "${RAW}/land-polygons-split-4326.zip" -d "${LAND_DIR}"
  LAND_SHP="$(find "${LAND_DIR}" -name 'land_polygons.shp' | head -n 1)"
  ogrinfo "${LAND_SHP}" -sql "CREATE SPATIAL INDEX ON land_polygons" >/dev/null 2>&1 || true
fi

# Step 2: Generate canonical global coastal tile manifest (1,964 tiles, -60..+80)
if [[ ! -f "${TILES_JSON}" ]]; then
  echo "--- Step 2/6: Generating canonical coastal tile manifest ---"
  python3 -m open_anchorages.tiler --land-shp "${LAND_SHP}" --out "${TILES_JSON}"
fi

# Step 3: Extract maritime OSM layers from PBF with bounded RAM
if [[ ! -f "${OSM_TILES_DIR}/.done" ]]; then
  echo "--- Step 3/6: Extracting maritime OSM layers from PBF ---"
  SRC_PBF="${RAW}/maritime-planet.osm.pbf"
  SAVE_ARGS=()
  if [[ ! -f "${SRC_PBF}" ]]; then
    SRC_PBF="${RAW}/input.osm.pbf"
    SAVE_ARGS=(--save-filtered-pbf "${RAW}/maritime-planet.osm.pbf")
  fi
  python3 -m open_anchorages.osm_pbf_extract \
    --pbf "${SRC_PBF}" \
    "${SAVE_ARGS[@]}" \
    --tiles "${TILES_JSON}" \
    --out "${OSM_TILES_DIR}" \
    --version "${OSM_SNAPSHOT_DATE}"
  rm -f "${OSM_TILES_DIR}/maritime_filtered.geojsonseq" "${RAW}/input.osm.pbf"
  touch "${OSM_TILES_DIR}/.done"
fi

# Step 4: Zero-disk-bloat streaming Sentinel-2 MultiBand + optical land mask
if [[ "${SKIP_S2}" != "1" ]]; then
  echo "--- Step 4/6: Streaming Sentinel-2 MultiBand (workers=${S2_WORKERS}) ---"
  S2_ARGS=(
    --tiles "${TILES_JSON}"
    --out "${S2_TILES_DIR}"
    --coast-shp "${LAND_SHP}"
    --workers "${S2_WORKERS}"
    --shard "${SHARD}"
  )
  [[ -n "${TILE_IDS}" ]] && S2_ARGS+=(--tile-ids "${TILE_IDS}")
  [[ "${TILE_LIMIT}" -gt 0 ]] && S2_ARGS+=(--limit "${TILE_LIMIT}")
  python3 -m open_anchorages.s2_stream_worker "${S2_ARGS[@]}"
fi

# Step 5: Global discovery (Pass 1) + water-geodesic seam reconciliation (Pass 2)
echo "--- Step 5/6: Running global tiled discovery ---"
RUNNER_ARGS=(
  --tiles "${TILES_JSON}"
  --out "${OUT_DIR}"
  --raw-dir "${RAW}"
  --osm-dir "${OSM_TILES_DIR}"
  --osm-version "${OSM_SNAPSHOT_DATE}"
  --s2-dir "${S2_TILES_DIR}"
  --glo30-dir "${GLO30_DIR}"
  --glo30-fetch
  --land-shp "${LAND_SHP}"
  --land-zip "${RAW}/land-polygons-split-4326.zip"
  --workers "${WORKERS}"
  --shard "${SHARD}"
)
[[ -f "${RAW}/gebco_2024_global.vrt" ]] && RUNNER_ARGS+=(--global-bathy "${RAW}/gebco_2024_global.vrt")
[[ -f "${RAW}/shipdensity_leisure.tif" ]] && RUNNER_ARGS+=(--wb-leisure-tif "${RAW}/shipdensity_leisure.tif")
[[ -f "${RAW}/allCountries.zip" ]] && RUNNER_ARGS+=(--geonames-zip "${RAW}/allCountries.zip")
[[ -d "${RAW}/emodnet" ]] && RUNNER_ARGS+=(--emodnet-dir "${RAW}/emodnet")
[[ -n "${TILE_IDS}" ]] && RUNNER_ARGS+=(--tile-ids "${TILE_IDS}")
[[ "${TILE_LIMIT}" -gt 0 ]] && RUNNER_ARGS+=(--limit "${TILE_LIMIT}")
[[ "${RECONCILE}" == "1" ]] && RUNNER_ARGS+=(--reconcile)

python3 -m open_anchorages.global_runner "${RUNNER_ARGS[@]}"

# Step 6: Verify output integrity & record SHA-256 manifest
echo "--- Step 6/6: Verifying output integrity & SHA-256 ---"
if [[ -f "${OUT_DIR}/global-anchorages-odbl.geojson" ]]; then
  python3 -m open_anchorages.verify "${OUT_DIR}/global-anchorages-odbl.geojson" --land-shp "${LAND_SHP}"
fi
(cd "${OUT_DIR}" && sha256sum global-anchorages-*.geojson > SHA256SUMS.txt 2>/dev/null || true)
echo "=== Global build complete ==="
