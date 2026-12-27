#!/usr/bin/env python3
"""Fetch pan-European EMODnet Bathymetry DTM (~115 m, CC-BY-4.0) via WCS 2.0.1 into a zero-copy VRT.

Queries ONLY European coastal 4x4 deg quads intersecting `global_tiles.json` (skipping inland
continental quads and open North Atlantic), caching each GeoTIFF idempotently and building
`emodnet_bathy_eu.vrt` consumed directly by `coast.py` (with automatic fallback to global GEBCO).
"""

import argparse
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

WCS = "https://ows.emodnet-bathymetry.eu/wcs"
EU_BOUNDS = (-32.0, 26.0, 42.0, 80.0)


def _eu_quads(tiles_path, step=4.0):
    tiles = json.loads(Path(tiles_path).read_text())["coastal_tiles"]
    w0, s0, e0, n0 = EU_BOUNDS
    quads = set()
    for t in tiles:
        tw, ts, te, tn = t["core"]
        if te <= w0 or tw >= e0 or tn <= s0 or ts >= n0:
            continue
        qx0 = int((max(w0, tw) - w0) // step)
        qx1 = int((min(e0 - 1e-6, te) - w0) // step)
        qy0 = int((max(s0, ts) - s0) // step)
        qy1 = int((min(n0 - 1e-6, tn) - s0) // step)
        for qx in range(qx0, qx1 + 1):
            for qy in range(qy0, qy1 + 1):
                qw = w0 + qx * step
                qs = s0 + qy * step
                quads.add((qw, qs, min(e0, qw + step), min(n0, qs + step)))
    return sorted(quads)


def _fetch_quad(quad, out_dir):
    w, s, e, n = quad
    name = f"emodnet_dtm_{'N' if s>=0 else 'S'}{abs(int(s)):02d}_{'E' if w>=0 else 'W'}{abs(int(w)):03d}.tif"
    dst = out_dir / name
    if dst.exists() and dst.stat().st_size > 2048:
        return dst, "cached"
    url = (
        f"{WCS}?service=WCS&version=2.0.1&request=GetCoverage&coverageId=emodnet__mean"
        f"&subset=Lat({s},{n})&subset=Long({w},{e})&format=image/tiff"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "OpenAnchorages/1.0"})
    tmp = dst.with_suffix(".tmp.tif")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if data[:2] not in (b"II", b"MM"):
                return None, f"non-tiff({len(data)}B)"
            tmp.write_bytes(data)
            tmp.rename(dst)
            return dst, f"ok({len(data)//1024}KB)"
        except Exception as err:
            if attempt == 3:
                return None, f"err({err})"
            time.sleep(2.0 * (2**attempt))
    return None, "err"


def main():
    ap = argparse.ArgumentParser(description="Fetch pan-European EMODnet 115 m Bathymetry VRT.")
    ap.add_argument("--tiles", type=Path, required=True, help="global_tiles.json")
    ap.add_argument("--out", type=Path, required=True, help="Output directory (writes emodnet_bathy_eu.vrt)")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    qdir = args.out / "emodnet_bathy_quads"
    qdir.mkdir(parents=True, exist_ok=True)
    quads = _eu_quads(args.tiles)
    print(f"Fetching {len(quads)} European coastal EMODnet 115 m DTM quads (workers={args.workers})...", flush=True)
    tifs = []
    ok = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_fetch_quad, q, qdir): q for q in quads}
        for i, fut in enumerate(as_completed(futs), 1):
            p, msg = fut.result()
            if p is not None:
                tifs.append(str(p))
                ok += 1
            if i % 10 == 0 or i == len(quads):
                print(f"[{i:3d}/{len(quads)}] ok={ok} last={msg}", flush=True)
    tifs.sort()
    vrt = args.out / "emodnet_bathy_eu.vrt"
    if tifs:
        subprocess.run(["gdalbuildvrt", "-overwrite", str(vrt), *tifs], check=True)
        print(f"Built {vrt} from {len(tifs)} EMODnet 115 m GeoTIFFs", flush=True)
    else:
        raise SystemExit("No EMODnet Bathymetry quads downloaded!")


if __name__ == "__main__":
    main()
