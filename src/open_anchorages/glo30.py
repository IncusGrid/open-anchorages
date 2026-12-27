"""Copernicus DEM GLO-30 (30 m) global surface-elevation land guard (free & ODbL-free)."""

import math
import os
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import rasterio

SOURCE = "Copernicus GLO-30"
GLO30_BASE = "https://copernicus-dem-30m.s3.amazonaws.com"


def _tile_name(lat_floor, lon_floor):
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_{ew}{abs(lon_floor):03d}_00_DEM"


def _fetch_glo30_tile(glo30_dir, lat_floor, lon_floor):
    """Fetch and cache one 1x1 deg Copernicus GLO-30 COG tile (marks ocean 404s so they are skipped)."""
    tname = _tile_name(lat_floor, lon_floor)
    glo30_dir = Path(glo30_dir)
    tif = glo30_dir / f"{tname}.tif"
    miss = glo30_dir / f"{tname}.404"
    if tif.exists():
        return tif
    if miss.exists():
        return None
    glo30_dir.mkdir(parents=True, exist_ok=True)
    url = f"{GLO30_BASE}/{tname}/{tname}.tif"
    req = urllib.request.Request(url, headers={"User-Agent": "OpenAnchoragesGlobal/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read()
        tmp = tif.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, tif)
        return tif
    except urllib.error.HTTPError as e:
        if e.code == 404:
            miss.touch()
            return None
        return None
    except Exception:
        return None


def _sample_tif(path, lon, lat, elev):
    with rasterio.open(path) as ds:
        w, s, e, n_b = ds.bounds
        idx = np.flatnonzero(
            (lon >= w) & (lon < e) & (lat > s) & (lat <= n_b) & np.isnan(elev)
        )
        if not len(idx):
            return False
        rows, cols = rasterio.transform.rowcol(ds.transform, lon[idx], lat[idx])
        rows = np.clip(np.asarray(rows, dtype=np.int32), 0, ds.height - 1)
        cols = np.clip(np.asarray(cols, dtype=np.int32), 0, ds.width - 1)
        arr = ds.read(1, masked=True).filled(np.nan).astype(np.float32)
        elev[idx] = arr[rows, cols]
        return True


def land_mask(files, ll, glo30_dir=None, auto_fetch=False):
    """Return boolean mask of WGS84 (lon, lat) points with positive GLO-30 surface elevation (> 0 m).

    Water pixels in Copernicus GLO-30 are flattened to exactly 0.0 m; any positive elevation
    indicates dry land, an unmapped islet, or a coastal headland missing from GSHHG/OSM.
    """
    n = len(ll)
    if n == 0:
        return np.zeros(0, dtype=bool), []
    lon = np.asarray(ll[:, 0], dtype=np.float64)
    lat = np.asarray(ll[:, 1], dtype=np.float64)
    elev = np.full(n, np.nan, dtype=np.float32)
    used_ev = []
    for key, (path, ev) in sorted(files.items()):
        if ev.get("source") != SOURCE or not key.endswith(".tif"):
            continue
        if _sample_tif(path, lon, lat, elev):
            used_ev.append(dict(ev, id=key))

    if glo30_dir is not None and np.isnan(elev).any():
        glo30_dir = Path(glo30_dir)
        lat_lo = int(math.floor(float(np.min(lat))))
        lat_hi = int(math.floor(float(np.max(lat))))
        lon_lo = int(math.floor(float(np.min(lon))))
        lon_hi = int(math.floor(float(np.max(lon))))
        for la in range(lat_lo, lat_hi + 1):
            for lo in range(lon_lo, lon_hi + 1):
                if lo < -180 or lo >= 180 or la < -90 or la >= 90:
                    continue
                tname = _tile_name(la, lo)
                tif = glo30_dir / f"{tname}.tif"
                if not tif.exists() and auto_fetch:
                    tif = _fetch_glo30_tile(glo30_dir, la, lo)
                if tif is not None and tif.exists():
                    if _sample_tif(tif, lon, lat, elev):
                        used_ev.append(
                            {
                                "source": SOURCE,
                                "version": "GLO-30",
                                "id": tif.name,
                            }
                        )
    is_land = np.isfinite(elev) & (elev > 0.0)
    return is_land, used_ev
