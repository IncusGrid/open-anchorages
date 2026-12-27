#!/usr/bin/env python3
"""Fetch pan-European EMODnet Human Activities 1 km AIS density rasters (CC-BY-4.0) via WCS 2.0.1.

Downloads each sailing/pleasure/route-density layer in manageable Web-Mercator tiles
covering European waters (-35..+45 deg lon, 25..73 deg lat) and builds zero-copy
`emodnet_<tag>_global.vrt` files consumed directly by `emodnet_activity.py`.
Can also restrict download to a custom `--bbox w,s,e,n` for targeted pilot runs.
"""

import argparse
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from pyproj import Transformer

WCS = "https://ows.emodnet-humanactivities.eu/wcs"
UA = {"User-Agent": "OpenAnchoragesGlobal/1.0"}

# (tag, coverageId, iso_time)
LAYERS = [
    ("sailing_2024", "emodnet__vesseldensity_04", "2024-01-01T00:00:00.000Z"),
    ("pleasure_2024", "emodnet__vesseldensity_05", "2024-01-01T00:00:00.000Z"),
    ("routedens_2024", "emodnet__routedensity_all", "2024-01-01T00:00:00.000Z"),
]
for yr in ("2022", "2023", "2024"):
    for mo in ("01", "07", "08"):
        LAYERS.append((f"sailing_{yr}_{mo}", "emodnet__vesseldensity_04", f"{yr}-{mo}-01T00:00:00.000Z"))
        LAYERS.append((f"pleasure_{yr}_{mo}", "emodnet__vesseldensity_05", f"{yr}-{mo}-01T00:00:00.000Z"))

# 4x3 quadrant split across European waters (avoids WCS single-request pixel limits)
EU_QUADS = [
    (w, s, w + 20.0, s + 16.0)
    for w in (-35.0, -15.0, 5.0, 25.0)
    for s in (25.0, 41.0, 57.0)
]


def _fetch_one(cov, iso_time, box_4326, dst_tif):
    if dst_tif.exists() and dst_tif.stat().st_size > 1000:
        return dst_tif
    to3857 = Transformer.from_crs(4326, 3857, always_xy=True).transform
    w, s, e, n = box_4326
    x0, y0 = to3857(w, s)
    x1, y1 = to3857(e, n)
    params = [
        ("service", "WCS"),
        ("version", "2.0.1"),
        ("request", "GetCoverage"),
        ("coverageId", cov),
        ("format", "image/tiff"),
        ("subset", f"X({x0:.1f},{x1:.1f})"),
        ("subset", f"Y({y0:.1f},{y1:.1f})"),
        ("subset", f'time("{iso_time}")'),
    ]
    url = WCS + "?" + urllib.parse.urlencode(params, safe="(),")
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if data[:2] in (b"II", b"MM"):
                tmp = dst_tif.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.rename(dst_tif)
                return dst_tif
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def fetch_all(out_dir, quads, workers=4):
    out_dir = Path(out_dir)
    qdir = out_dir / "quads"
    qdir.mkdir(parents=True, exist_ok=True)
    ok_layers = 0
    for tag, cov, iso_time in LAYERS:
        vrt = out_dir / f"emodnet_{tag}_global.vrt"
        if vrt.exists():
            ok_layers += 1
            continue
        tifs = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {}
            for qi, qbox in enumerate(quads):
                dst = qdir / f"{tag}_q{qi:02d}.tif"
                futs[pool.submit(_fetch_one, cov, iso_time, qbox, dst)] = dst
            for fut in as_completed(futs):
                res = fut.result()
                if res is not None:
                    tifs.append(str(res))
        if tifs:
            subprocess.run(["gdalbuildvrt", "-q", str(vrt), *sorted(tifs)], check=True)
            ok_layers += 1
            print(f"EMODnet {tag}: {len(tifs)}/{len(quads)} quads -> {vrt.name}", flush=True)
    return ok_layers


def main():
    ap = argparse.ArgumentParser(description="Fetch pan-European EMODnet Human Activities WCS rasters.")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for emodnet_*_global.vrt")
    ap.add_argument("--bbox", default="", help="Optional single w,s,e,n bbox (for fast regional pilots)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.bbox.strip():
        w, s, e, n = map(float, args.bbox.split(","))
        quads = [(w - 0.5, s - 0.5, e + 0.5, n + 0.5)]
    else:
        quads = EU_QUADS
    n_ok = fetch_all(args.out, quads, workers=args.workers)
    print(f"EMODnet fetch complete: {n_ok}/{len(LAYERS)} layers ready in {args.out}")


if __name__ == "__main__":
    main()
