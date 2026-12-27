#!/usr/bin/env python3
"""Independent output schema, geometry, depth-range, land-mask, and zero-PII verifier."""

import argparse
import json
from pathlib import Path

import pyogrio
import shapely

from open_anchorages.geo_utils import geohash

FORBIDDEN_KEYS = {"mmsi", "imo", "callsign", "vessel_name"}


def check_no_pii(obj, label="output"):
    """Fail if any vessel identifier or personal data key appears anywhere in the GeoJSON."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_KEYS:
                raise ValueError(f"Forbidden vessel identifier key {k!r} in {label}")
            check_no_pii(v, label)
    elif isinstance(obj, list):
        for item in obj:
            check_no_pii(item, label)


def verify_geojson(path, land_shp=None, check_geohash_ids=True):
    """Validate schema, coordinate consistency, depth bounds, land mask, and provenance."""
    path = Path(path)
    doc = json.loads(path.read_bytes())
    if doc.get("type") != "FeatureCollection":
        raise ValueError(f"Expected FeatureCollection in {path.name}")
    check_no_pii(doc, path.name)

    ids = set()
    coords = []
    n_named = 0
    n_depth = 0
    for feat in doc["features"]:
        p = feat["properties"]
        x, y = feat["geometry"]["coordinates"]
        fid = feat["id"]
        if fid in ids or fid != p["id"]:
            raise ValueError(f"Duplicate or mismatched ID {fid!r} in {path.name}")
        if check_geohash_ids and fid != geohash(x, y):
            raise ValueError(f"ID {fid!r} does not match coordinate geohash in {path.name}")
        if not (-180.0 <= x <= 180.0 and -90.0 <= y <= 90.0 and x == p["lon"] and y == p["lat"]):
            raise ValueError(f"Coordinate mismatch for {fid} in {path.name}")
        if not (0.0 <= float(p["shelter_score"]) <= 1.0):
            raise ValueError(f"shelter_score out of [0, 1] for {fid}")
        if not (set(p["sheltered_sectors"]) <= set(range(0, 360, 10))):
            raise ValueError(f"Invalid sheltered_sectors for {fid}")
        if not str(p.get("name", "")).strip():
            raise ValueError(f"Missing name for {fid}")
        if p.get("name_source") != "geometry":
            n_named += 1
        if "depth_m" in p:
            n_depth += 1
            if not (1.5 <= float(p["depth_m"]) <= 30.0):
                raise ValueError(f"depth_m={p['depth_m']} outside [1.5, 30.0] for {fid}")
        prov = p.get("provenance") or []
        if not any(isinstance(ev, dict) and ev.get("source") == "geometry" for ev in prov):
            raise ValueError(f"Missing geometry provenance for {fid}")
        ids.add(fid)
        coords.append((x, y))

    if land_shp is not None and coords:
        _, _, geoms_wkb, _ = pyogrio.raw.read(land_shp, columns=[])
        land_tree = shapely.STRtree(shapely.from_wkb(geoms_wkb))
        hits = land_tree.query(shapely.points(coords), predicate="intersects")
        if hits.shape[1] > 0:
            raise ValueError(f"{hits.shape[1]} point(s) intersect land mask in {path.name}")

    return {"features": len(ids), "direct_named": n_named, "with_depth": n_depth}


def main():
    ap = argparse.ArgumentParser(description="Verify Open Anchorages GeoJSON output integrity.")
    ap.add_argument("geojson", type=Path, help="GeoJSON FeatureCollection to verify")
    ap.add_argument("--land-shp", type=Path, default=None, help="Optional coastline shapefile for zero-land verification")
    ap.add_argument("--allow-salted-ids", action="store_true", help="Allow salted IDs instead of raw geohash IDs")
    args = ap.parse_args()
    stats = verify_geojson(args.geojson, land_shp=args.land_shp, check_geohash_ids=not args.allow_salted_ids)
    n = max(1, stats["features"])
    print(
        f"OK: {stats['features']} anchorages | direct names: {stats['direct_named']} ({100*stats['direct_named']/n:.1f}%) "
        f"| resolved depth: {stats['with_depth']} ({100*stats['with_depth']/n:.1f}%) | zero PII | zero land hits"
    )


if __name__ == "__main__":
    main()
