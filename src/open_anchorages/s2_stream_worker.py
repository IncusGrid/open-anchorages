#!/usr/bin/env python3
"""Zero-disk-bloat streaming Sentinel-2 L2A multi-season boat & optical-land worker.

Streams only the clipped B08 (NIR), B04 (Red), and SCL windows via `/vsicurl/` directly
into memory — never storing raw Sentinel-2 COGs on disk — and emits compact per-tile
detections (`<tile_id>_s2det.json`) plus a compressed 2-bit coastal permanent/intertidal
optical-land mask (`<tile_id>_optland.tif`).
"""

import argparse
import json
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyogrio
import rasterio
import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, from_bounds
from scipy import ndimage

from open_anchorages import s2_multiband

CATALOG = "https://earth-search.aws.element84.com/v1/search"
_BG_DR = s2_multiband._BG_RING_OFFSETS[:, 0]
_BG_DC = s2_multiband._BG_RING_OFFSETS[:, 1]


def choose_multiseason(features, box, dst_tf=None, active_mask=None, per_quarter=2, max_scenes=16):
    """Uniform global selection over actual coastline pixels (up to `per_quarter` clear passes per quarter)."""
    pts = None
    if active_mask is not None and dst_tf is not None and active_mask.any():
        rr, cc = np.nonzero(active_mask)
        stride = max(1, len(rr) // 400)
        rr_s, cc_s = rr[::stride][:400], cc[::stride][:400]
        lons = dst_tf.c + (cc_s + 0.5) * dst_tf.a
        lats = dst_tf.f + (rr_s + 0.5) * dst_tf.e
        pts = shapely.points(lons, lats)
    if pts is None or len(pts) == 0:
        w, s, e, n = box
        x, y = np.meshgrid(np.linspace(w, e, 20), np.linspace(s, n, 20))
        pts = shapely.points(x.ravel(), y.ravel())
    selected = []
    seen_ids = set()
    for q in (1, 2, 3, 4):
        q_feats = [
            f
            for f in features
            if (int(f["properties"]["datetime"][5:7]) - 1) // 3 + 1 == q
            and "nir" in f["assets"]
            and "red" in f["assets"]
            and "scl" in f["assets"]
        ]
        if not q_feats:
            continue
        cover = np.array([shapely.covers(shapely.geometry.shape(f["geometry"]), pts) for f in q_feats])
        cloud = np.array([f["properties"]["eo:cloud_cover"] for f in q_feats])
        days = np.array([f["properties"]["datetime"][:10] for f in q_feats])
        need = np.full(len(pts), per_quarter)
        q_picked = 0
        q_cap = max(4, max_scenes // 4 + 2)
        while need.max() > 0 and q_picked < q_cap and len(selected) < max_scenes:
            util = (cover @ (need > 0).astype(float)) * ((1.0 - cloud / 100.0) ** 3)
            i = int(util.argmax())
            if util[i] < 1.5:
                break
            f = q_feats[i]
            if f["id"] not in seen_ids:
                seen_ids.add(f["id"])
                selected.append(f)
                q_picked += 1
            mask = cover[i].copy()
            need[mask] -= 1
            cover[np.ix_(days == days[i], mask)] = False
    return selected


def make_optland_grid(box, res_m=25.0):
    """Build a compact EPSG:4326 grid (~res_m spacing) covering `box = [w, s, e, n]`."""
    w, s, e, n = box
    lat_c = 0.5 * (s + n)
    dlat = res_m / 111320.0
    dlon = res_m / max(15000.0, 111320.0 * np.cos(np.radians(lat_c)))
    width = max(1, int(np.ceil((e - w) / dlon)))
    height = max(1, int(np.ceil((n - s) / dlat)))
    tf = from_origin(w, n, dlon, dlat)
    return tf, (height, width)


def build_coastal_strip_mask(box, dst_tf, dst_shape, land_shp_path, buffer_km=1.2):
    """Return boolean mask of pixels within `buffer_km` of the coastline."""
    if not land_shp_path:
        return None
    w, s, e, n = box
    _, _, geoms_wkb, _ = pyogrio.raw.read(land_shp_path, bbox=(w, s, e, n), columns=[])
    if not len(geoms_wkb):
        return np.zeros(dst_shape, dtype=bool)
    land = rasterize(
        shapely.from_wkb(geoms_wkb),
        out_shape=dst_shape,
        transform=dst_tf,
        all_touched=True,
        dtype="uint8",
    )
    pad_px = max(4, int(round(buffer_km * 1000.0 / max(5.0, abs(dst_tf.e) * 111320.0))))
    dil = ndimage.binary_dilation(land > 0, iterations=pad_px)
    ero = ndimage.binary_erosion(land > 0, iterations=max(2, pad_px // 2))
    return dil & ~ero


def new_optland_accumulator(dst_shape):
    """Create uint8 streaming accumulators for permanent/intertidal optical land detection."""
    return {
        k: np.zeros(dst_shape, dtype=np.uint8)
        for k in ("n_r2", "dry_r2", "em_r2", "med_r2", "n_r1", "dry_r1", "med_r1")
    }


def _accum_patch_mode(b08, b04, scl, rr, cc, dr_out, dc_out, radius_px, kth, acc, suffix):
    dr, dc = np.mgrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    p_dr, p_dc = dr.ravel().astype(np.int32), dc.ravel().astype(np.int32)
    sc_c = scl[rr, cc]
    dry_here = (sc_c == 4) | (sc_c == 5)
    if dry_here.any():
        r_d, c_d = dr_out[dry_here], dc_out[dry_here]
        acc[f"dry_{suffix}"][r_d, c_d] = np.minimum(255, acc[f"dry_{suffix}"][r_d, c_d].astype(np.uint16) + 1).astype(np.uint8)
    clear = ((sc_c == 4) | (sc_c == 5) | (sc_c == 6) | (sc_c == 7)) & ((b08[rr, cc] > 0) | (b04[rr, cc] > 0))
    if not clear.any():
        return
    rr, cc, dr_c, dc_c = rr[clear], cc[clear], dr_out[clear], dc_out[clear]
    sc_p = scl[rr[:, None] + p_dr[None, :], cc[:, None] + p_dc[None, :]]
    no_ice = ~np.any(sc_p == 11, axis=1)
    if not no_ice.any():
        return
    rr, cc, dr_c, dc_c = rr[no_ice], cc[no_ice], dr_c[no_ice], dc_c[no_ice]
    acc[f"n_{suffix}"][dr_c, dc_c] = np.minimum(255, acc[f"n_{suffix}"][dr_c, dc_c].astype(np.uint16) + 1).astype(np.uint8)

    p8 = b08[rr[:, None] + p_dr[None, :], cc[:, None] + p_dc[None, :]].astype(np.float32)
    p4 = b04[rr[:, None] + p_dr[None, :], cc[:, None] + p_dc[None, :]].astype(np.float32)
    k_pos = p8.shape[1] - kth
    idx_k = np.argpartition(p8, k_pos, axis=1)[:, k_pos]
    ar = np.arange(len(rr))
    v8 = p8[ar, idx_k]
    v4 = p4[ar, idx_k]
    bg_ring = b08[rr[:, None] + _BG_DR[None, :], cc[:, None] + _BG_DC[None, :]].astype(np.float32)
    bg = np.percentile(bg_ring, 15, axis=1)
    exc = v8 - bg
    nd = (v8 - v4) / (v8 + v4 + 1.0)

    med_hit = ((exc >= 450.0) & (v8 >= 550.0)) | ((v8 >= 350.0) & (nd >= 0.25) & (exc >= 200.0))
    if med_hit.any():
        rm, cm = dr_c[med_hit], dc_c[med_hit]
        acc[f"med_{suffix}"][rm, cm] = np.minimum(255, acc[f"med_{suffix}"][rm, cm].astype(np.uint16) + 1).astype(np.uint8)

    if radius_px >= 2:
        em_hit = (v8 <= 3800.0) & (
            ((v8 >= 480.0) & (exc >= 320.0))
            | ((v8 >= 340.0) & (nd >= 0.22) & (exc >= 200.0))
            | (v8 >= 850.0)
        )
        if em_hit.any():
            re, ce = dr_c[em_hit], dc_c[em_hit]
            acc["em_r2"][re, ce] = np.minimum(255, acc["em_r2"][re, ce].astype(np.uint16) + 1).astype(np.uint8)


def accumulate_optland_scene(b08, b04, scl, src_tf, src_crs, dst_tf, acc, active_mask=None, strip_rows=256):
    """Stream one 10 m Sentinel-2 scene into the tile-level optical-land uint8 accumulators."""
    dst_h, dst_w = acc["n_r2"].shape
    h, w = b08.shape
    margin = 10
    fwd = Transformer.from_crs(4326, src_crs, always_xy=True).transform

    for r0 in range(0, dst_h, strip_rows):
        r1 = min(dst_h, r0 + strip_rows)
        if active_mask is not None:
            sub = active_mask[r0:r1]
            if not sub.any():
                continue
            lr, lc = np.nonzero(sub)
            dr_out = lr + r0
            dc_out = lc
        else:
            rr_g, cc_g = np.mgrid[r0:r1, 0:dst_w]
            dr_out = rr_g.ravel()
            dc_out = cc_g.ravel()
        lons = dst_tf.c + (dc_out + 0.5) * dst_tf.a
        lats = dst_tf.f + (dr_out + 0.5) * dst_tf.e
        xs, ys = fwd(lons, lats)
        sr_f, sc_f = rasterio.transform.rowcol(src_tf, xs, ys, op=np.floor)
        sr = np.asarray(sr_f, dtype=np.int32)
        sc = np.asarray(sc_f, dtype=np.int32)
        ok = (sr >= margin) & (sr < h - margin) & (sc >= margin) & (sc < w - margin)
        if not ok.any():
            continue
        sr, sc, dr_o, dc_o = sr[ok], sc[ok], dr_out[ok], dc_out[ok]
        for start in range(0, len(sr), 16384):
            sl = slice(start, start + 16384)
            _accum_patch_mode(b08, b04, scl, sr[sl], sc[sl], dr_o[sl], dc_o[sl], 2, 4, acc, "r2")
            _accum_patch_mode(b08, b04, scl, sr[sl], sc[sl], dr_o[sl], dc_o[sl], 1, 2, acc, "r1")


def finalize_optland_mask(acc):
    """Collapse uint8 scene counters into a single 2-bit optical-land summary mask."""
    r2 = (
        (acc["dry_r2"] >= 2)
        | (acc["em_r2"] >= 2)
        | ((acc["dry_r2"] == 1) & (acc["n_r2"] == 1))
        | ((acc["n_r2"] >= 2) & (2 * acc["med_r2"].astype(np.uint16) >= acc["n_r2"]))
    )
    r1 = (
        (acc["dry_r1"] >= 2)
        | ((acc["dry_r1"] == 1) & (acc["n_r1"] == 1))
        | ((acc["n_r1"] >= 2) & (2 * acc["med_r1"].astype(np.uint16) >= acc["n_r1"]))
    )
    out = np.zeros(r2.shape, dtype=np.uint8)
    out[r2] |= 1
    out[r1] |= 2
    return out


def write_optland_tif(path, mask_u8, dst_tf):
    """Write compact DEFLATE-compressed single-band EPSG:4326 GeoTIFF."""
    path = Path(path)
    tmp = path.with_suffix(".tmp.tif")
    h, w = mask_u8.shape
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "uint8",
        "crs": "EPSG:4326",
        "transform": dst_tf,
        "compress": "DEFLATE",
        "zlevel": 6,
        "nodata": 0,
    }
    if h >= 256 and w >= 256:
        profile.update({"tiled": True, "blockxsize": 256, "blockysize": 256})
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(mask_u8, 1)
    tmp.rename(path)


def _stac_query(bbox, dt_range, max_cloud=30, limit=80):
    payload = json.dumps(
        {
            "collections": ["sentinel-2-l2a"],
            "bbox": bbox,
            "datetime": dt_range,
            "limit": limit,
            "query": {"eo:cloud_cover": {"lt": max_cloud}},
            "sortby": [{"field": "properties.eo:cloud_cover", "direction": "asc"}],
        }
    ).encode()
    req = urllib.request.Request(
        CATALOG,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": "OpenAnchorages/1.0"},
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read())["features"]
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2.0 * (2**attempt))
    return []


def _search_tile(box, dst_tf=None, active_mask=None):
    quarters = [
        ("2024-01-01T00:00:00Z", "2024-03-31T23:59:59Z"),
        ("2024-04-01T00:00:00Z", "2024-06-30T23:59:59Z"),
        ("2024-07-01T00:00:00Z", "2024-09-30T23:59:59Z"),
        ("2024-10-01T00:00:00Z", "2024-12-31T23:59:59Z"),
        ("2025-01-01T00:00:00Z", "2025-03-31T23:59:59Z"),
        ("2025-04-01T00:00:00Z", "2025-06-30T23:59:59Z"),
        ("2025-07-01T00:00:00Z", "2025-09-30T23:59:59Z"),
    ]
    by_id = {}
    for start, end in quarters:
        for feat in _stac_query(box, f"{start}/{end}", max_cloud=30, limit=80):
            by_id[feat["id"]] = feat
    feats = sorted(by_id.values(), key=lambda f: (f["properties"]["eo:cloud_cover"], f["id"]))
    selected = choose_multiseason(feats, box, dst_tf=dst_tf, active_mask=active_mask, per_quarter=2, max_scenes=16)

    if active_mask is not None and dst_tf is not None and active_mask.any():
        rr, cc = np.nonzero(active_mask)
        stride = max(1, len(rr) // 400)
        rr_s, cc_s = rr[::stride][:400], cc[::stride][:400]
        pts = shapely.points(dst_tf.c + (cc_s + 0.5) * dst_tf.a, dst_tf.f + (rr_s + 0.5) * dst_tf.e)
        cov_cnt = np.zeros(len(pts), dtype=int)
        for f in selected:
            cov_cnt += shapely.covers(shapely.geometry.shape(f["geometry"]), pts).astype(int)
        gap_mask = cov_cnt < 2
        if int(gap_mask.sum()) >= 8:
            gap_pts = pts[gap_mask]
            xs, ys = shapely.get_x(gap_pts), shapely.get_y(gap_pts)
            gap_box = [float(xs.min()) - 0.02, float(ys.min()) - 0.02, float(xs.max()) + 0.02, float(ys.max()) + 0.02]
            extra_raw = _stac_query(gap_box, "2024-01-01T00:00:00Z/2025-09-30T23:59:59Z", max_cloud=55, limit=60)
            seen_ids = {f["id"] for f in selected}
            extra_feats = [
                f for f in extra_raw
                if f["id"] not in seen_ids and "nir" in f["assets"] and "red" in f["assets"] and "scl" in f["assets"]
            ]
            if extra_feats:
                cover = np.array([shapely.covers(shapely.geometry.shape(f["geometry"]), gap_pts) for f in extra_feats])
                cloud = np.array([f["properties"]["eo:cloud_cover"] for f in extra_feats])
                days = np.array([f["properties"]["datetime"][:10] for f in extra_feats])
                need = np.maximum(0, 3 - cov_cnt[gap_mask])
                added = 0
                while need.max() > 0 and added < 4 and len(selected) < 20:
                    util = (cover @ (need > 0).astype(float)) * ((1.0 - cloud / 100.0) ** 2)
                    i = int(util.argmax())
                    if util[i] < 1.5:
                        break
                    f = extra_feats[i]
                    if f["id"] not in seen_ids:
                        seen_ids.add(f["id"])
                        selected.append(f)
                        added += 1
                    m = cover[i].copy()
                    need[m] -= 1
                    cover[np.ix_(days == days[i], m)] = False
    return selected


def _stream_window(url, bounds_crs, dst_crs, dst_transform=None, dst_shape=None, resampling=Resampling.nearest):
    with rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF",
        CPL_VSIL_CURL_CHUNK_SIZE="4194304",
        GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
        GDAL_HTTP_MULTIPLEX="YES",
        GDAL_HTTP_VERSION="2",
        GDAL_HTTP_MAX_RETRY="3",
        GDAL_HTTP_RETRY_DELAY="2",
    ):
        with rasterio.open(url) as src:
            if dst_transform is None:
                sb = transform_bounds("EPSG:4326", src.crs, *bounds_crs, densify_pts=8)
                win = from_bounds(*sb, transform=src.transform).round_offsets().round_lengths()
                win = win.intersection(Window(0, 0, src.width, src.height))
                if win.width < 15 or win.height < 15:
                    return None, None, None
                arr = src.read(1, window=win)
                tf = src.window_transform(win)
                return arr, tf, src.crs
            if src.crs == dst_crs:
                dst_h, dst_w = dst_shape
                left = dst_transform.c
                top = dst_transform.f
                right = left + dst_w * dst_transform.a
                bottom = top + dst_h * dst_transform.e
                win = from_bounds(left, bottom, right, top, transform=src.transform)
                arr = src.read(
                    1,
                    window=win,
                    out_shape=dst_shape,
                    resampling=resampling,
                    boundless=True,
                    fill_value=0,
                )
                return arr, dst_transform, dst_crs
            out = np.zeros(dst_shape, dtype=src.dtypes[0])
            reproject(
                source=rasterio.band(src, 1),
                destination=out,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                resampling=resampling,
            )
            return out, dst_transform, dst_crs


def process_tile(tile, out_dir, coast_shp=None, optland_res_m=25.0):
    tid = tile["id"]
    box = tile["padded"]
    out_dir = Path(out_dir)
    out_file = out_dir / f"{tid}_s2det.json"
    opt_file = out_dir / f"{tid}_optland.tif"
    if out_file.exists() and opt_file.exists():
        return tid, "cached", 0

    t0 = time.monotonic()
    all_scenes = []
    tot_det = 0
    w, s, e, n = box

    dst_tf, dst_shape = make_optland_grid(box, res_m=optland_res_m)
    active_mask = build_coastal_strip_mask(box, dst_tf, dst_shape, coast_shp) if coast_shp else None
    picks = _search_tile(box, dst_tf=dst_tf, active_mask=active_mask)
    acc = new_optland_accumulator(dst_shape)

    for feat in picks:
        assets = feat["assets"]
        nir_url = assets["nir"]["href"]
        red_url = assets["red"]["href"]
        scl_url = assets["scl"]["href"]
        try:
            b08, tf, crs = _stream_window(nir_url, box, None)
            if b08 is None:
                continue
            b04, _, _ = _stream_window(red_url, box, crs, tf, b08.shape, Resampling.nearest)
            scl, _, _ = _stream_window(scl_url, box, crs, tf, b08.shape, Resampling.nearest)
        except Exception:
            continue

        accumulate_optland_scene(b08, b04, scl, tf, crs, dst_tf, acc, active_mask=active_mask)

        r, c, snr = s2_multiband.detect_multiband(b08, b04, scl)
        pts = []
        if len(r):
            inv = Transformer.from_crs(crs, 4326, always_xy=True).transform
            x, y = tf * (c + 0.5, r + 0.5)
            lon, lat = inv(x, y)
            ok = (w <= lon) & (lon <= e) & (s <= lat) & (lat <= n)
            for lx, ly, ri, ci, si in zip(lon[ok], lat[ok], r[ok], c[ok], snr[ok]):
                pts.append([round(float(lx), 7), round(float(ly), 7), int(ri), int(ci), round(float(si), 2)])
        tot_det += len(pts)
        all_scenes.append(
            {
                "id": feat["id"],
                "version": feat["properties"]["datetime"],
                "cloud_cover": feat["properties"]["eo:cloud_cover"],
                "url": nir_url,
                "count": len(pts),
                "detections": pts,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    opt_mask = finalize_optland_mask(acc)
    write_optland_tif(opt_file, opt_mask, dst_tf)

    tmp = out_file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "tile_id": tid,
                "bbox": box,
                "license": "Copernicus Sentinel Data Legal Notice",
                "optland_tif": opt_file.name,
                "scenes": all_scenes,
            },
            separators=(",", ":"),
        )
    )
    tmp.rename(out_file)
    return tid, f"{len(all_scenes)} scenes ({time.monotonic()-t0:.1f}s)", tot_det


def main():
    ap = argparse.ArgumentParser(description="Streaming global Sentinel-2 boat & optical-land worker.")
    ap.add_argument("--tiles", type=Path, required=True, help="Coastal tiles JSON from tiler.py")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--coast-shp", type=Path, default=None, help="OSM land_polygons.shp to restrict optical land to 1.2 km coastal strip")
    ap.add_argument("--optland-res-m", type=float, default=25.0, help="Optical-land summary raster spacing in meters")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    ap.add_argument("--shard", default="0/1", help="Shard index/total (e.g. 0/4)")
    ap.add_argument("--tile-ids", default="", help="Optional comma-separated tile IDs")
    ap.add_argument("--limit", type=int, default=0, help="Optional max tiles")
    args = ap.parse_args()

    all_tiles = json.loads(args.tiles.read_text())["coastal_tiles"]
    if args.tile_ids.strip():
        want = {x.strip() for x in args.tile_ids.split(",") if x.strip()}
        my_tiles = [t for t in all_tiles if t["id"] in want]
    else:
        shard_i, shard_n = map(int, args.shard.split("/"))
        my_tiles = [t for idx, t in enumerate(all_tiles) if idx % shard_n == shard_i]
        if args.limit > 0:
            my_tiles = my_tiles[: args.limit]
    print(f"Processing {len(my_tiles)} coastal tiles with {args.workers} workers", flush=True)

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(process_tile, t, args.out, args.coast_shp, args.optland_res_m): t["id"]
            for t in my_tiles
        }
        for fut in as_completed(futs):
            done += 1
            tid = futs[fut]
            try:
                _, info, n_det = fut.result()
                print(f"[{done:4d}/{len(my_tiles)}] {tid}: {info}, det={n_det}", flush=True)
            except Exception as err:
                print(f"[{done:4d}/{len(my_tiles)}] {tid}: FAILED ({err})", flush=True)


if __name__ == "__main__":
    main()
