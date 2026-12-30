#!/usr/bin/env python3
"""Fetch & assemble high-resolution Open-Data coastal bathymetry VRTs for `global_runner.py`.

Supports two verified, key-free public bathymetry archives:
  1. `cudem` (NOAA NCEI CUDEM 1/3-arcsec ~10 m Topobathy, Public Domain, anonymous AWS S3
     `noaa-nos-coastal-lidar-pds`):
     - Covers CONUS East/Gulf/West Coast, Alaska, Hawaii, Puerto Rico, USVI, Guam, CNMI, AmSam.
     - `--mode vsicurl` (default): writes a zero-disk-space GDAL VRT referencing the S3 COGs
       directly via `/vsicurl/`; `coast.py` auto-downsamples via built-in COG overviews on read!
     - `--mode download`: downloads & resamples tiles to compact ~35 m LZW GeoTIFFs + local VRT
       for zero-network-latency production runs on the compute server.
  2. `emodnet2024` (EMODnet Bathymetry DTM 2024 ~115 m pan-European, CC-BY-4.0, WCS 2.0.1
     `https://ows.emodnet-bathymetry.eu/wcs`, coverage `emodnet__mean`):
     - Fetches clean 4°x4° coastal GeoTIFF blocks across Europe (clipped to active coastal tiles
       when `--tiles` is supplied) and builds `emodnet_bathy_2024_eu.vrt`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds as tf_from_bounds

USER_AGENT = "OpenAnchorages/1.2 (open-data-bathymetry)"

S3_BUCKET_URL = "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com"
CUDEM_THIRD_PREFIXES: tuple[str, ...] = (
    "dem/NCEI_third_Topobathy_2014_8580/",
    "dem/NCEI_third_Topobathy_Hawaii_9429/",
    "dem/NCEI_third_Topobathy_PuertoRico_9524/",
    "dem/NCEI_third_Topobathy_USVI_9528/",
    "dem/NCEI_third_Topobathy_Guam_9463/",
    "dem/NCEI_third_Topobathy_CNMI_9561/",
    "dem/NCEI_third_Topobathy_AmSam_9461/",
)
# Nearshore 1/9-arcsec (~3 m) collections cover actual islands, harbours & bays where 1/3-arcsec has holes!
CUDEM_NINTH_PREFIXES: tuple[str, ...] = (
    "dem/NCEI_ninth_Topobathy_2014_8483/",
    "dem/NCEI_ninth_Topobathy_Hawaii_9428/",
    "dem/NCEI_ninth_Topobathy_PuertoRico_9525/",
    "dem/NCEI_ninth_Topobathy_USVI_9529/",
    "dem/NCEI_ninth_Topobathy_Guam_9462/",
    "dem/NCEI_ninth_Topobathy_CNMI_9560/",
    "dem/NCEI_ninth_Topobathy_AmSam_9460/",
)
CUDEM_ALL_PREFIXES: tuple[str, ...] = CUDEM_THIRD_PREFIXES + CUDEM_NINTH_PREFIXES

EMODNET_WCS_URL = "https://ows.emodnet-bathymetry.eu/wcs"
EMODNET_COVERAGE = "emodnet__mean"
# Pan-European EMODnet Bathymetry 2024 bounding envelope
EMODNET_EU_BBOX = (-36.0, 15.0, 43.0, 82.0)

_CUDEM_TILE_RE = re.compile(
    r"_(?P<ns>[ns])(?P<lat>\d{2})x(?P<latf>\d{2})_(?P<ew>[ew])(?P<lon>\d{3})x(?P<lonf>\d{2})_",
    re.I,
)


def parse_cudem_tile_bounds(key: str) -> tuple[float, float, float, float] | None:
    """Parse exact 0.25°x0.25° WGS84/NAD83 bbox `(w, s, e, n)` from a NOAA CUDEM tile key.

    NOAA CUDEM naming encodes the NW corner (`nXXxYY_wZZZxWW`), e.g.:
    `ncei13_n17x50_w064x50_2022v1.tif` -> `w=-64.50, s=17.25, e=-64.25, n=17.50`.
    """
    m = _CUDEM_TILE_RE.search(key)
    if not m:
        return None
    lat_n = int(m.group("lat")) + int(m.group("latf")) / 100.0
    if m.group("ns").lower() == "s":
        lat_n = -lat_n
    lon_w = int(m.group("lon")) + int(m.group("lonf")) / 100.0
    if m.group("ew").lower() == "w":
        lon_w = -lon_w
    return (lon_w, lat_n - 0.25, lon_w + 0.25, lat_n)


def _boxes_intersect(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def list_cudem_s3_tiles(
    prefixes: tuple[str, ...] = CUDEM_ALL_PREFIXES,
    *,
    bbox: tuple[float, float, float, float] | None = None,
    tile_boxes: list[tuple[float, float, float, float]] | None = None,
) -> list[dict[str, Any]]:
    """List all public NOAA CUDEM (1/3-arcsec + nearshore 1/9-arcsec) GeoTIFF tiles on S3."""
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    found: list[dict[str, Any]] = []
    for pfx in prefixes:
        token: str | None = None
        while True:
            params = {"list-type": "2", "prefix": pfx, "max-keys": "1000"}
            if token:
                params["continuation-token"] = token
            url = f"{S3_BUCKET_URL}/?{urllib.parse.urlencode(params)}"
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                root = ET.fromstring(resp.read())
            for item in root.findall(".//s3:Contents", ns):
                key_el = item.find("s3:Key", ns)
                size_el = item.find("s3:Size", ns)
                if key_el is None or not key_el.text or not key_el.text.lower().endswith(".tif"):
                    continue
                key = key_el.text
                tb = parse_cudem_tile_bounds(key)
                if tb is None:
                    continue
                if bbox is not None and not _boxes_intersect(tb, bbox):
                    continue
                if tile_boxes is not None and not any(_boxes_intersect(tb, cb) for cb in tile_boxes):
                    continue
                found.append(
                    {
                        "key": key,
                        "url": f"{S3_BUCKET_URL}/{key}",
                        "vsicurl": f"/vsicurl/{S3_BUCKET_URL}/{key}",
                        "bounds": tb,
                        "size_bytes": int(size_el.text) if size_el is not None and size_el.text else 0,
                    }
                )
            trunc = root.find(".//s3:IsTruncated", ns)
            nxt = root.find(".//s3:NextContinuationToken", ns)
            if trunc is not None and trunc.text == "true" and nxt is not None and nxt.text:
                token = nxt.text
            else:
                break
    # Deduplicate same 0.25° footprint: prefer higher-res 1/9-arcsec (`ncei19`) over 1/3-arcsec (`ncei13`),
    # and newer vintage year within the same resolution.
    by_box: dict[tuple[float, float, float, float], dict[str, Any]] = {}
    for rec in sorted(found, key=lambda r: ("ncei19" in r["key"].lower(), r["key"])):
        by_box[rec["bounds"]] = rec
    return sorted(by_box.values(), key=lambda r: (r["bounds"][1], r["bounds"][0]))


def build_gdal_vrt(sources: list[str], vrt_path: pathlib.Path, *, src_nodata: float = -9999.0) -> pathlib.Path:
    """Build a GDAL VRT from local GeoTIFFs or `/vsicurl/` COG paths (uses `gdalbuildvrt`)."""
    vrt_path.parent.mkdir(parents=True, exist_ok=True)
    if not sources:
        raise ValueError("No raster sources provided for VRT build")
    gdalbuildvrt = shutil.which("gdalbuildvrt")
    if gdalbuildvrt:
        list_file = vrt_path.with_suffix(".txt")
        list_file.write_text("\n".join(sources) + "\n")
        cmd = [
            gdalbuildvrt,
            "-overwrite",
            "-srcnodata",
            str(src_nodata),
            "-vrtnodata",
            str(src_nodata),
            "-input_file_list",
            str(list_file),
            str(vrt_path),
        ]
        subprocess.run(cmd, check=True)
        list_file.unlink(missing_ok=True)
        return vrt_path
    raise RuntimeError("`gdalbuildvrt` not found in PATH; install gdal-bin to build VRTs.")


def download_and_resample_cudem_tile(
    rec: dict[str, Any],
    out_dir: pathlib.Path,
    *,
    target_res_deg: float = 0.0003333333,
    force: bool = False,
    retries: int = 3,
) -> pathlib.Path | None:
    """Read a CUDEM 1/9 or 1/3-arcsec COG via `/vsicurl/` at ~37 m overview resolution and save compact GeoTIFF."""
    fname = pathlib.Path(rec["key"]).name
    out_p = out_dir / fname
    if out_p.exists() and out_p.stat().st_size > 512 and not force:
        return out_p
    out_dir.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with rasterio.open(rec["vsicurl"]) as ds:
                b = ds.bounds
                out_w = max(4, int(round((b.right - b.left) / target_res_deg)))
                out_h = max(4, int(round((b.top - b.bottom) / target_res_deg)))
                arr = ds.read(1, out_shape=(out_h, out_w), resampling=Resampling.average, masked=True)
                data = arr.astype(np.float32).filled(-9999.0)
                tf = tf_from_bounds(b.left, b.bottom, b.right, b.top, out_w, out_h)
                profile = {
                    "driver": "GTiff",
                    "height": out_h,
                    "width": out_w,
                    "count": 1,
                    "dtype": "float32",
                    "crs": "EPSG:4326",
                    "transform": tf,
                    "nodata": -9999.0,
                    "compress": "deflate",
                    "predictor": 3,
                    "tiled": True,
                    "blockxsize": 256,
                    "blockysize": 256,
                }
                tmp_p = out_p.with_suffix(".tmp.tif")
                with rasterio.open(tmp_p, "w", **profile) as dst:
                    dst.write(data, 1)
                tmp_p.replace(out_p)
            return out_p
        except Exception as err:
            last_err = err
            time.sleep(2.0 * (attempt + 1))
    print(f"  WARN: skipping CUDEM tile {fname} after {retries} attempts: {last_err}", file=sys.stderr, flush=True)
    return None


def fetch_emodnet_2024_block(
    box: tuple[float, float, float, float],
    out_dir: pathlib.Path,
    *,
    force: bool = False,
    timeout: int = 90,
    retries: int = 3,
) -> pathlib.Path | None:
    """Fetch one WGS84 GeoTIFF block from official EMODnet Bathymetry 2024 WCS (`emodnet__mean`)."""
    w, s, e, n = box
    def _fmt_deg(v: float, pos: str, neg: str) -> str:
        return f"{pos if v >= 0 else neg}{abs(v):06.2f}".replace(".", "p")
    tag = f"emodnet2024_{_fmt_deg(s, 'N', 'S')}_{_fmt_deg(w, 'E', 'W')}_{_fmt_deg(n, 'N', 'S')}_{_fmt_deg(e, 'E', 'W')}.tif"
    out_p = out_dir / tag
    if out_p.exists() and out_p.stat().st_size > 1024 and not force:
        return out_p
    out_dir.mkdir(parents=True, exist_ok=True)
    url = (
        f"{EMODNET_WCS_URL}?service=WCS&version=2.0.1&request=GetCoverage"
        f"&coverageId={EMODNET_COVERAGE}"
        f"&subset=Long({w:.4f},{e:.4f})&subset=Lat({s:.4f},{n:.4f})"
        f"&format=image/tiff"
    )
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                body = resp.read()
            if "tiff" not in ctype and not body[:4] in (b"II*\x00", b"MM\x00*"):
                raise RuntimeError(f"EMODnet WCS returned non-TIFF ({ctype}): {body[:160]!r}")
            tmp_p = out_p.with_suffix(".tmp.tif")
            tmp_p.write_bytes(body)
            with rasterio.open(tmp_p) as ds:
                arr = ds.read(1, masked=True)
                if not np.isfinite(arr.astype(np.float32).filled(np.nan)).any():
                    tmp_p.unlink(missing_ok=True)
                    return None
            tmp_p.replace(out_p)
            return out_p
        except Exception as err:
            last_err = err
            time.sleep(3.0 * (attempt + 1))
    print(f"  WARN: skipping EMODnet 2024 block {box} after {retries} attempts: {last_err}", file=sys.stderr, flush=True)
    return None


def plan_emodnet_blocks(
    bbox: tuple[float, float, float, float] = EMODNET_EU_BBOX,
    *,
    block_deg: float = 4.0,
    tile_boxes: list[tuple[float, float, float, float]] | None = None,
) -> list[tuple[float, float, float, float]]:
    w0, s0, e0, n0 = bbox
    blocks: list[tuple[float, float, float, float]] = []
    lat = math.floor(s0 / block_deg) * block_deg
    while lat < n0 - 1e-6:
        lon = math.floor(w0 / block_deg) * block_deg
        while lon < e0 - 1e-6:
            b = (
                max(w0, lon),
                max(s0, lat),
                min(e0, lon + block_deg),
                min(n0, lat + block_deg),
            )
            if tile_boxes is None or any(_boxes_intersect(b, cb) for cb in tile_boxes):
                blocks.append(b)
            lon += block_deg
        lat += block_deg
    return blocks


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch NOAA CUDEM & EMODnet 2024 high-res coastal bathymetry VRTs.")
    ap.add_argument("--source", choices=("cudem", "emodnet2024"), required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory for tiles + VRT")
    ap.add_argument("--vrt-out", type=pathlib.Path, default=None, help="Optional explicit VRT path")
    ap.add_argument("--mode", choices=("vsicurl", "download"), default="download", help="CUDEM mode: download compact ~37m GeoTIFFs (default) or instant /vsicurl/ VRT")
    ap.add_argument("--bbox", default="", help="Optional W,S,E,N filter (use --bbox=W,S,E,N when W is negative)")
    ap.add_argument("--tiles", type=pathlib.Path, default=None, help="Optional coastal tiles JSON (limits blocks to active coastal tiles)")
    ap.add_argument("--block-deg", type=float, default=4.0, help="EMODnet 2024 WCS block size in degrees (default: 4.0)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    bbox = tuple(float(x) for x in args.bbox.split(",")) if args.bbox.strip() else None
    tile_boxes = None
    if args.tiles and args.tiles.is_file():
        tdoc = json.loads(args.tiles.read_text())
        tile_boxes = [tuple(float(v) for v in t["padded"]) for t in tdoc.get("coastal_tiles", [])]

    if args.source == "cudem":
        recs = list_cudem_s3_tiles(bbox=bbox, tile_boxes=tile_boxes)
        print(f"Found {len(recs)} NOAA CUDEM (1/9 + 1/3-arcsec) tiles matching scope", flush=True)
        vrt_path = args.vrt_out or (args.out_dir / "noaa_cudem_us.vrt")
        if args.mode == "vsicurl":
            build_gdal_vrt([r["vsicurl"] for r in recs], vrt_path)
            print(f"Wrote zero-disk /vsicurl/ CUDEM VRT -> {vrt_path}", flush=True)
        else:
            tiles_dir = args.out_dir / "cudem_37m_tiles"
            local_tifs: list[str] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {
                    pool.submit(download_and_resample_cudem_tile, r, tiles_dir, force=args.force): r["key"]
                    for r in recs
                }
                for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    p = fut.result()
                    if p is not None:
                        local_tifs.append(str(p))
                    if done_i % 50 == 0 or done_i == len(recs):
                        print(f"  downloaded/resampled {done_i}/{len(recs)} CUDEM tiles ({len(local_tifs)} ok)", flush=True)
            build_gdal_vrt(sorted(local_tifs), vrt_path)
            print(f"Wrote compact local CUDEM VRT ({len(local_tifs)} tiles) -> {vrt_path}", flush=True)
        return 0

    if args.source == "emodnet2024":
        eu_box = bbox or EMODNET_EU_BBOX
        blocks = plan_emodnet_blocks(eu_box, block_deg=args.block_deg, tile_boxes=tile_boxes)
        print(f"Planned {len(blocks)} EMODnet 2024 WCS blocks ({args.block_deg}°)", flush=True)
        tiles_dir = args.out_dir / "emodnet_2024_tiles"
        local_tifs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.workers, 4)) as pool:
            futs = {
                pool.submit(fetch_emodnet_2024_block, b, tiles_dir, force=args.force): b
                for b in blocks
            }
            for done_i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                p = fut.result()
                if p is not None:
                    local_tifs.append(str(p))
                if done_i % 20 == 0 or done_i == len(blocks):
                    print(f"  fetched {done_i}/{len(blocks)} EMODnet 2024 blocks ({len(local_tifs)} valid)", flush=True)
        vrt_path = args.vrt_out or (args.out_dir / "emodnet_bathy_2024_eu.vrt")
        build_gdal_vrt(sorted(local_tifs), vrt_path, src_nodata=-32768.0)
        print(f"Wrote EMODnet 2024 Bathymetry VRT ({len(local_tifs)} blocks) -> {vrt_path}", flush=True)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
