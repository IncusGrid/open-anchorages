#!/usr/bin/env python3
"""Global coastal tiling, antimeridian handling, 2-pass seam reconciliation, and salted IDs.

Partitions Earth's navigable coastline (-60..+80 deg lat) into roughly equal-area
canonical WGS84 tiles (2 deg lat x ~2/cos(lat) deg lon, dividing 360 deg cleanly),
runs discovery on halo-padded boxes so fetch/pooling/naming/suppression have zero
edge artifacts, and reconciles tile seams via water-geodesic non-maximum suppression.
"""

import argparse
import hashlib
import heapq
import hmac
import json
import math
import re
import sys
import unicodedata
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyogrio
import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.spatial import cKDTree

from open_anchorages.coast import STEP

R_EARTH = 6371008.8
_DLON_DIVISORS = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0, 12.0, 15.0)
_DIAG = float(STEP * np.sqrt(2.0))
_CARD = float(STEP)
_NEIGHBORS_8 = (
    (-1, 0, _CARD, False),
    (1, 0, _CARD, False),
    (0, -1, _CARD, False),
    (0, 1, _CARD, False),
    (-1, -1, _DIAG, True),
    (-1, 1, _DIAG, True),
    (1, -1, _DIAG, True),
    (1, 1, _DIAG, True),
)


def haversine_m(lon1, lat1, lon2, lat2):
    a, b, c, d = map(math.radians, (lon1, lat1, lon2, lat2))
    x = math.sin((d - b) / 2) ** 2 + math.cos(b) * math.cos(d) * math.sin((c - a) / 2) ** 2
    return 2.0 * R_EARTH * math.asin(min(1.0, math.sqrt(x)))


def _choose_dlon(lat_c, target_deg=2.0):
    raw = target_deg / max(0.15, math.cos(math.radians(lat_c)))
    return min(_DLON_DIVISORS, key=lambda d: abs(d - raw))


def generate_global_tile_grid(lat_min=-60.0, lat_max=80.0, dlat=2.0):
    """Generate canonical non-overlapping WGS84 tiles dividing [-180, 180) cleanly."""
    tiles = []
    lat = float(lat_min)
    row_idx = 0
    while lat < lat_max - 1e-9:
        s = round(lat, 6)
        n = round(min(lat_max, lat + dlat), 6)
        lat_c = 0.5 * (s + n)
        dlon = _choose_dlon(lat_c, target_deg=dlat)
        n_cols = int(round(360.0 / dlon))
        for col_idx in range(n_cols):
            w = round(-180.0 + col_idx * dlon, 6)
            e = round(min(180.0, w + dlon), 6)
            tid = f"t_{'N' if s >= 0 else 'S'}{abs(int(round(s))):02d}_{'E' if w >= 0 else 'W'}{abs(int(round(w * 10))):04d}"
            tiles.append({"id": tid, "row": row_idx, "col": col_idx, "core": [w, s, e, n]})
        lat += dlat
        row_idx += 1
    return tiles


def pad_box(core, halo_km=8.0):
    """Expand a core [w, s, e, n] tile by `halo_km` for artifact-free border calculation."""
    w, s, e, n = core
    lat_c = 0.5 * (s + n)
    dlat = halo_km / 111.32
    dlon = halo_km / max(15.0, 111.32 * math.cos(math.radians(lat_c)))
    return [
        round(w - dlon, 6),
        round(max(-89.5, s - dlat), 6),
        round(e + dlon, 6),
        round(min(89.5, n + dlat), 6),
    ]


def filter_coastal_tiles_from_geoms(tiles, geoms, halo_km=5.0, inland_water_geoms=None):
    """Keep tiles intersecting an actual coastline (and optionally major navigable inland
    waterbodies like Great Lakes, IJsselmeer, Alpine lakes, ICW), skipping pure open ocean
    and dry deep-inland tiles.

    Uses clipped land-area fraction rather than single-polygon ``covers`` because
    OSM ``land-polygons-split-4326`` splits continents into 1x1 deg squares, so a
    2x2 deg solid-inland tile is covered by the *union* of multiple land polygons
    even though no single polygon covers it.
    """
    geoms_arr = np.asarray(geoms, dtype=object)
    tree = shapely.STRtree(geoms_arr)
    inland_tree = shapely.STRtree(np.asarray(inland_water_geoms, dtype=object)) if inland_water_geoms else None

    coastal = []
    for t in tiles:
        pb = pad_box(t["core"], halo_km=halo_km)
        # Handle antimeridian wrap if padded box crosses +-180
        boxes = []
        if pb[0] < -180.0:
            boxes.append((-180.0, pb[1], pb[2], pb[3]))
            boxes.append((pb[0] + 360.0, pb[1], 180.0, pb[3]))
        elif pb[2] > 180.0:
            boxes.append((pb[0], pb[1], 180.0, pb[3]))
            boxes.append((-180.0, pb[1], pb[2] - 360.0, pb[3]))
        else:
            boxes.append(tuple(pb))

        has_coast = False
        for w, s, e, n in boxes:
            bpoly = shapely.box(w, s, e, n)
            cand_idx = tree.query(bpoly, predicate="intersects")
            if len(cand_idx):
                clipped = shapely.clip_by_rect(geoms_arr[cand_idx], w, s, e, n)
                land_area = float(np.sum(shapely.area(clipped)))
                # Keep narrow fjord heads and small coastal corners (down to 0.005% water, ~2 km² per 2° tile)
                if land_area < bpoly.area * 0.99995:
                    has_coast = True
                    break
            if inland_tree is not None and len(inland_tree.query(bpoly, predicate="intersects")):
                has_coast = True
                break
        if has_coast:
            t_out = dict(t, padded=pad_box(t["core"], halo_km=8.0))
            coastal.append(t_out)
    return coastal


def filter_coastal_tiles(tiles, land_shp_path, halo_km=5.0):
    """Keep only tiles intersecting an actual coastline (skipping pure open ocean & deep inland)."""
    pyogrio.read_info(land_shp_path)
    _, _, geoms_wkb, _ = pyogrio.raw.read(land_shp_path, columns=[])
    geoms = shapely.from_wkb(geoms_wkb)
    return filter_coastal_tiles_from_geoms(tiles, geoms, halo_km=halo_km)


def split_box_subtiles(box, nx=2, ny=2, halo_km=4.5):
    """Split an arbitrary region [w, s, e, n] into nx x ny canonical non-overlapping core sub-tiles."""
    w, s, e, n = box
    xs = np.linspace(w, e, nx + 1)
    ys = np.linspace(s, n, ny + 1)
    out = []
    for iy in range(ny):
        for ix in range(nx):
            core = [round(float(xs[ix]), 6), round(float(ys[iy]), 6), round(float(xs[ix + 1]), 6), round(float(ys[iy + 1]), 6)]
            out.append(
                {
                    "id": f"sub_{iy}_{ix}",
                    "core": core,
                    "padded": pad_box(core, halo_km=halo_km),
                    "is_east_edge": ix == nx - 1,
                    "is_north_edge": iy == ny - 1,
                }
            )
    return out


def _feature_rank_and_merge(feat):
    """Extract deterministic (priority, merge_m, families) from Stage-300 provenance."""
    prio = float(feat["properties"].get("shelter_score", 0.0))
    mm = 950.0
    fams = ()
    for pr in feat["properties"].get("provenance", []):
        if isinstance(pr, dict) and pr.get("source") == "geometry":
            if "priority" in pr:
                prio = float(pr["priority"])
            if "merge_m" in pr:
                mm = float(pr["merge_m"])
            if "families" in pr:
                fams = tuple(pr["families"])
            break
    return prio, mm, fams


def _distinct_named_bay_seam_limit(feat_cand, feat_kept, base_limit_m, cand_fams):
    """Preserve Pass-1 Rule 2 (V5) and Pareto R2_tight (`local_strong_cluster`) across tile seams."""
    pr_c = feat_cand.get("properties") or {}
    pr_k = feat_kept.get("properties") or {}
    k_c = _norm_label_key(pr_c.get("name") or "") if pr_c.get("name_source") != "geometry" else ""
    k_k = _norm_label_key(pr_k.get("name") or "") if pr_k.get("name_source") != "geometry" else ""
    distinct_named = bool(k_c and k_k and k_c != k_k)

    # Check Stage-300 geometry provenance metadata for strong local boat cluster (`R2_tight`)
    local_strong = False
    ev_score = 0.0
    strong_c_cluster = False
    for pv in pr_c.get("provenance") or ():
        if isinstance(pv, dict) and pv.get("source") == "geometry":
            local_strong = bool(pv.get("local_strong_cluster"))
            ev_score = float(pv.get("ev_score") or 0.0)
            strong_c_cluster = bool(set(pv.get("signals") or ()) & {"s2_group3_calm5", "s2_recurrent_4"})
            break

    limit = base_limit_m
    if distinct_named and (({"A", "B"} & set(cand_fams)) or strong_c_cluster):
        limit = max(520.0, 0.6 * base_limit_m)
    if local_strong and ev_score >= 5.5 and (not k_c or k_c != k_k):
        limit = min(limit, 600.0)
    return limit


def _water_geodesic_within(lon1, lat1, lon2, lat2, max_m, land_geoms, land_tree):
    """Return True iff (lon1, lat1) and (lon2, lat2) are connected by a water path <= max_m.

    Fast path: if great-circle distance > max_m -> False; if straight segment in water -> True.
    Curving-cove path: rasterize local 75 m water mask around midpoint and run 8-connected
    non-corner-cutting Dijkstra (identical to unified.water_geodesic_suppress).
    """
    d_gc = haversine_m(lon1, lat1, lon2, lat2)
    if d_gc > max_m:
        return False
    seg = shapely.LineString([(lon1, lat1), (lon2, lat2)])
    if not len(land_tree.query(seg, predicate="intersects")):
        return True
    # Local 75 m AEQD Dijkstra around circular midpoint (handles antimeridian +/-180 deg cleanly!)
    r1, r2 = math.radians(lon1), math.radians(lon2)
    lon0 = math.degrees(math.atan2(math.sin(r1) + math.sin(r2), math.cos(r1) + math.cos(r2)))
    lat0 = 0.5 * (lat1 + lat2)
    crs = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m"
    fwd = Transformer.from_crs(4326, crs, always_xy=True).transform
    pad_m = max_m + 600.0
    half_px = int(math.ceil(pad_m / STEP))
    size = 2 * half_px
    tf = from_origin(-half_px * STEP, half_px * STEP, STEP, STEP)
    deg_pad = pad_m / max(15000.0, 111320.0 * math.cos(math.radians(lat0)))
    clip_box = shapely.box(lon0 - deg_pad, lat0 - pad_m / 111320.0, lon0 + deg_pad, lat0 + pad_m / 111320.0)
    local_idx = land_tree.query(clip_box, predicate="intersects")
    local_geoms = [shapely.transform(land_geoms[k].intersection(clip_box), fwd, interleaved=False) for k in local_idx]
    local_geoms = [g for g in local_geoms if not g.is_empty]
    mask = (
        rasterize(local_geoms, out_shape=(size, size), transform=tf, all_touched=True, dtype="uint8")
        if local_geoms
        else np.zeros((size, size), dtype=np.uint8)
    )

    def to_rc(lo, la):
        x, y = fwd(lo, la)
        c = int(np.clip(round(x / STEP + half_px - 0.5), 0, size - 1))
        r = int(np.clip(round(half_px - y / STEP - 0.5), 0, size - 1))
        return r, c

    r0, c0 = to_rc(lon1, lat1)
    r1, c1 = to_rc(lon2, lat2)
    # Ensure endpoints themselves are startable water cells
    mask[r0, c0] = 0
    mask[r1, c1] = 0
    dist = {(r0, c0): 0.0}
    heap = [(0.0, r0, c0)]
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist.get((r, c), 1e18):
            continue
        if r == r1 and c == c1:
            return d <= max_m
        for dr, dc, step_m, is_diag in _NEIGHBORS_8:
            nd = d + step_m
            if nd > max_m:
                continue
            nr, nc = r + dr, c + dc
            if not (0 <= nr < size and 0 <= nc < size) or mask[nr, nc] != 0:
                continue
            if is_diag and (mask[r + dr, c] != 0 or mask[r, c + dc] != 0):
                continue
            if nd < dist.get((nr, nc), 1e18):
                dist[(nr, nc)] = nd
                heapq.heappush(heap, (nd, nr, nc))
    return False


_COMPASS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
_COMPASS_16 = ("N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW")
_ALREADY_COMPASS_RE = re.compile(
    r"(\s*\((N|NE|E|SE|S|SW|W|NW|NNE|ENE|ESE|SSE|SSW|WSW|WNW|NNW|North|South|East|West)\)|\s+(North|South|East|West))$",
    re.I,
)


def _norm_label_key(name):
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name).strip())
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"\s+", " ", s).strip()


def disambiguate_local_names(features, max_pair_m=8000.0):
    """Append compact nautical compass suffixes `(NW)`, `(SW)`, `(SE)`, etc. when two or more
    anchorages within `max_pair_m` (default 8 km) share the exact same name (e.g. three bays
    around the same island all falling back to `Palaió Tríkeri`), without touching unrelated
    same-named places farther apart."""
    by_key = {}
    for idx, f in enumerate(features):
        nm = (f.get("properties", {}).get("name") or "").strip()
        if not nm or nm.lower().startswith("unnamed") or _ALREADY_COMPASS_RE.search(nm):
            continue
        k = _norm_label_key(nm)
        if k:
            by_key.setdefault(k, []).append(idx)

    for idxs in by_key.values():
        if len(idxs) < 2:
            continue
        visited = set()
        for start in idxs:
            if start in visited:
                continue
            comp = []
            stack = [start]
            visited.add(start)
            while stack:
                cur = stack.pop()
                comp.append(cur)
                lo1 = float(features[cur]["properties"]["lon"])
                la1 = float(features[cur]["properties"]["lat"])
                for other in idxs:
                    if other in visited:
                        continue
                    lo2 = float(features[other]["properties"]["lon"])
                    la2 = float(features[other]["properties"]["lat"])
                    if haversine_m(lo1, la1, lo2, la2) <= max_pair_m:
                        visited.add(other)
                        stack.append(other)
            if len(comp) < 2:
                continue

            clat = sum(float(features[i]["properties"]["lat"]) for i in comp) / len(comp)
            clon = sum(float(features[i]["properties"]["lon"]) for i in comp) / len(comp)
            cos_lat = max(0.1, math.cos(math.radians(clat)))

            az_by_i = {}
            sec8_groups = {}
            for i in comp:
                dlat = float(features[i]["properties"]["lat"]) - clat
                dlon = (float(features[i]["properties"]["lon"]) - clon) * cos_lat
                az = (math.degrees(math.atan2(dlon, dlat)) + 360.0) % 360.0
                az_by_i[i] = az
                s8 = _COMPASS_8[int((az + 22.5) // 45.0) % 8]
                sec8_groups.setdefault(s8, []).append(i)

            labels = {}
            for s8, members in sec8_groups.items():
                if len(members) == 1:
                    labels[members[0]] = s8
                    continue
                sec16_groups = {}
                for i in members:
                    s16 = _COMPASS_16[int((az_by_i[i] + 11.25) // 22.5) % 16]
                    sec16_groups.setdefault(s16, []).append(i)
                for s16, m16 in sec16_groups.items():
                    if len(m16) == 1:
                        labels[m16[0]] = s16
                    else:
                        m16_sorted = sorted(
                            m16,
                            key=lambda j: (float(features[j]["properties"]["lon"]), float(features[j]["properties"]["lat"])),
                        )
                        for rank, j in enumerate(m16_sorted, 1):
                            labels[j] = f"{s16} {rank}"

            for i in comp:
                base_nm = features[i]["properties"]["name"].strip()
                features[i]["properties"]["name"] = f"{base_nm} ({labels[i]})"
    return features


def reconcile_tiled_features(tile_runs, land_geoms, seam_collar_m=2200.0):
    """Pass-2 deterministic cross-tile seam reconciliation.

    Args:
        tile_runs: list of dicts {"tile": tile_dict, "features": list[GeoJSON Feature]}
        land_geoms: array/list of WGS84 land polygons covering the union extent.
    Returns:
        Sorted, deduplicated list of GeoJSON features with zero seam duplicates and
        zero cross-peninsula false merges.
    """
    land_tree = shapely.STRtree(land_geoms)
    by_id = {}
    seam_flags = {}

    for run in tile_runs:
        t = run["tile"]
        w, s, e, n = t["core"]
        e_inc = t.get("is_east_edge", False)
        n_inc = t.get("is_north_edge", False)
        lat_c = 0.5 * (s + n)
        m_per_lon = max(15000.0, 111320.0 * math.cos(math.radians(lat_c)))
        for f in run["features"]:
            lon = float(f["properties"]["lon"])
            lat = float(f["properties"]["lat"])
            in_x = (w <= lon <= e) if e_inc else (w <= lon < e)
            in_y = (s <= lat <= n) if n_inc else (s <= lat < n)
            if not (in_x and in_y):
                continue
            fid = f["id"]
            prio, mm, fams = _feature_rank_and_merge(f)
            prev = by_id.get(fid)
            if prev is None or prio > prev[0]:
                by_id[fid] = (prio, mm, f, fams)
            # Distance to nearest tile seam in meters
            d_seam = min(
                abs(lon - w) * m_per_lon,
                abs(e - lon) * m_per_lon,
                abs(lat - s) * 111320.0,
                abs(n - lat) * 111320.0,
            )
            if d_seam <= seam_collar_m:
                seam_flags[fid] = True

    if not by_id:
        return []

    # Sort all core features deterministically by (-priority, id)
    ordered = sorted(by_id.values(), key=lambda item: (-item[0], item[2]["id"]))
    # Build approximate metric KDTree for fast neighbor lookup across seam
    lons = np.array([it[2]["properties"]["lon"] for it in ordered], dtype=np.float64)
    lats = np.array([it[2]["properties"]["lat"] for it in ordered], dtype=np.float64)
    lat_ref = float(np.median(lats))
    lon_ref = float(np.median(lons))
    # Use 3D unit-sphere chord coordinates so KDTree works cleanly even across +-180 antimeridian!
    rlon = np.radians(lons)
    rlat = np.radians(lats)
    xyz = np.column_stack([np.cos(rlat) * np.cos(rlon), np.cos(rlat) * np.sin(rlon), np.sin(rlat)]) * R_EARTH
    tree = cKDTree(xyz)

    kept_idx = []
    kept_set = set()
    for idx, (prio, mm, feat, fams) in enumerate(ordered):
        fid = feat["id"]
        if not seam_flags.get(fid, False):
            # Strictly interior (> 2.2 km from every seam) -> already locally suppressed in Pass 1
            kept_idx.append(idx)
            kept_set.add(idx)
            continue
        # Check against already-kept higher-priority features within max possible merge radius (2000 m)
        nbrs = tree.query_ball_point(xyz[idx], 2000.0)
        suppressed = False
        lon1, lat1 = float(lons[idx]), float(lats[idx])
        for j in nbrs:
            if j not in kept_set:
                continue
            _, mm_j, feat_j, _ = ordered[j]
            limit_m = _distinct_named_bay_seam_limit(feat, feat_j, max(mm, mm_j), fams)
            if _water_geodesic_within(lon1, lat1, float(lons[j]), float(lats[j]), limit_m, land_geoms, land_tree):
                suppressed = True
                break
        if not suppressed:
            kept_idx.append(idx)
            kept_set.add(idx)

    final_feats = [ordered[i][2] for i in kept_idx]
    final_feats.sort(key=lambda f: f["id"])
    disambiguate_local_names(final_feats)
    return final_feats


def apply_salted_ids(feature_collection, salt, prefix="b-", length=10):
    """Replace public coordinate-derived IDs with deterministic salted HMAC IDs (never stored in provenance).

    Returns (new_feature_collection, mapping_list) where mapping_list records
    {"public_id": ..., "salted_id": ..., "lat": ..., "lon": ...} for private concordance.
    """
    if not salt or len(salt) < 8:
        raise ValueError("Salt must be at least 8 characters long")
    key = salt.encode("utf-8")
    new_feats = []
    mapping = []
    for f in feature_collection["features"]:
        pub_id = f["id"]
        digest = hmac.new(key, pub_id.encode("utf-8"), hashlib.sha256).hexdigest()[:length]
        sid = f"{prefix}{digest}"
        nf = json.loads(json.dumps(f))
        nf["id"] = sid
        nf["properties"]["id"] = sid
        new_feats.append(nf)
        mapping.append(
            {
                "public_id": pub_id,
                "salted_id": sid,
                "lat": f["properties"]["lat"],
                "lon": f["properties"]["lon"],
            }
        )
    new_feats.sort(key=lambda x: x["id"])
    out = dict(feature_collection, features=new_feats)
    return out, mapping


def main():
    ap = argparse.ArgumentParser(description="Global coastal tile grid planner & seam-merge pilot.")
    ap.add_argument("--count-global", action="store_true", help="Compute exact global coastal tile count from OSM land polygons")
    ap.add_argument("--out", type=Path, help="Optional JSON path to write coastal tile manifest")
    args = ap.parse_args()

    if args.count_global:
        from inputs import snapshot
        files = snapshot(False, source="OpenStreetMap")
        archive = files["land-polygons-split-4326.zip"][0]
        grid = generate_global_tile_grid()
        with TemporaryDirectory() as tmp:
            with zipfile.ZipFile(archive) as z:
                z.extractall(tmp)
            shp = Path(tmp) / archive.stem / "land_polygons.shp"
            coastal = filter_coastal_tiles(grid, shp)
        print(f"Global grid: {len(grid)} total tiles (-60..+80 deg) -> {len(coastal)} active coastal tiles")
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({"total_grid": len(grid), "coastal_tiles": coastal}, indent=2) + "\n")
            print(f"Wrote coastal tile manifest to {args.out}")


if __name__ == "__main__":
    main()
