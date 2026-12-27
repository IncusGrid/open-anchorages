"""Multi-band (B08 NIR + B04 Red + SCL) Sentinel-2 boat, flotilla & optical land detector.

Physics-based spectral disambiguation:
- SCL == 6 (verified water across a 3x3 neighborhood) suppresses clouds, cloud shadows,
  land edges, snow, and nodata.
- Robust 11x11 ring median & MAD (excluding 3x3 center) in both B08 and B04 preserves
  closely spaced anchored boats without self-suppression.
- Positive contrast in both Red (B04) and NIR (B08) combined with low NDVI suppresses
  floating kelp/algae (high NIR, dark Red) and shallow sand/coral shoals (bright Red, dark NIR).
"""

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from open_anchorages.coast import STEP
from open_anchorages.inputs import digest

_BG_RING_OFFSETS = np.array(
    [
        (-9, -9), (-9, -3), (-9, 3), (-9, 9),
        (-3, -9), (-3, 9), (3, -9), (3, 9),
        (9, -9), (9, -3), (9, 3), (9, 9),
        (-6, -6), (-6, 6), (6, -6), (6, 6),
    ],
    dtype=np.int32,
)


def detect_multiband(b08, b04, scl):
    """Detect small neutral-white bright targets over verified dark water."""
    nir = b08.astype(np.float32)
    red = b04.astype(np.float32)

    is_water = scl == 6
    pure_water = ndimage.minimum_filter(is_water.astype(np.uint8), size=3) == 1

    comb = 0.5 * (nir + red)
    avg_nir = ndimage.uniform_filter(nir, 11)
    avg_red = ndimage.uniform_filter(red, 11)
    cand = (
        pure_water
        & (nir >= 180)
        & (red >= 180)
        & (nir < 8500)
        & (red < 8500)
        & (avg_nir < 1400)
        & (avg_red < 1600)
        & (nir >= avg_nir + 110)
        & (red >= avg_red + 110)
        & (comb == ndimage.maximum_filter(comb, 3))
    )
    r, c = np.nonzero(cand)
    interior = (r >= 5) & (c >= 5) & (r < nir.shape[0] - 5) & (c < nir.shape[1] - 5)
    r, c = r[interior], c[interior]
    if not len(r):
        return r, c, np.empty(0, np.float32)

    dr, dc = np.mgrid[-5:6, -5:6]
    ring = (abs(dr) > 1) | (abs(dc) > 1)
    inner = ~ring
    keep_r, keep_c, keep_s = [], [], []
    for start in range(0, len(r), 8192):
        rr, cc = r[start : start + 8192], c[start : start + 8192]
        bg_n = nir[rr[:, None] + dr[ring], cc[:, None] + dc[ring]]
        bg_r = red[rr[:, None] + dr[ring], cc[:, None] + dc[ring]]
        bg_w = is_water[rr[:, None] + dr[ring], cc[:, None] + dc[ring]]
        cen_n = nir[rr[:, None] + dr[inner], cc[:, None] + dc[inner]]
        cen_r = red[rr[:, None] + dr[inner], cc[:, None] + dc[inner]]

        water_frac = bg_w.mean(axis=1)
        med_n = np.median(bg_n, axis=1)
        mad_n = np.median(np.abs(bg_n - med_n[:, None]), axis=1)
        med_r = np.median(bg_r, axis=1)
        mad_r = np.median(np.abs(bg_r - med_r[:, None]), axis=1)

        dn = nir[rr, cc] - med_n
        dr_c = red[rr, cc] - med_r
        thr_n = np.maximum(160.0, 6.5 * mad_n)
        thr_r = np.maximum(160.0, 6.5 * mad_r)

        ndvi = (nir[rr, cc] - red[rr, cc]) / (nir[rr, cc] + red[rr, cc] + 1.0)
        nir_to_red_contrast = dn / np.maximum(dr_c + 1.0, 1.0)
        bright_ring = ((bg_n >= (med_n + thr_n)[:, None]) & (bg_r >= (med_r + thr_r)[:, None])).sum(axis=1)
        area = ((cen_n >= (med_n + 0.45 * dn)[:, None]) & (cen_r >= (med_r + 0.45 * dr_c)[:, None])).sum(axis=1)

        ok = (
            (water_frac >= 0.75)
            & (bg_n.min(axis=1) > 0)
            & (bg_r.min(axis=1) > 0)
            & (med_n < 900)
            & (med_r < 1100)
            & (dn >= thr_n)
            & (dr_c >= thr_r)
            & (ndvi < 0.28)
            & (nir_to_red_contrast >= 0.35)
            & (nir_to_red_contrast <= 2.8)
            & (bright_ring <= 14)
            & (area <= 6)
        )
        if ok.any():
            keep_r.append(rr[ok])
            keep_c.append(cc[ok])
            snr = np.minimum(dn[ok] / np.maximum(mad_n[ok], 20.0), dr_c[ok] / np.maximum(mad_r[ok], 20.0))
            keep_s.append(snr.astype(np.float32))
    if not keep_r:
        return np.empty(0, int), np.empty(0, int), np.empty(0, np.float32)
    return np.concatenate(keep_r), np.concatenate(keep_c), np.concatenate(keep_s)


def load_streamed_detections(s2det_json_path):
    """Load compact detections written by `s2_stream_worker` into `(lon, lat, '', ev)` tuples."""
    p = Path(s2det_json_path)
    if not p.exists():
        return []
    doc = json.loads(p.read_text())
    file_sha = digest(p)
    out = []
    for sc in doc.get("scenes", []):
        ev_base = {
            "source": "Sentinel-2 MultiBand",
            "version": sc["version"],
            "sha256": file_sha,
            "scene_url": sc.get("url", ""),
        }
        sid = sc["id"]
        for lon, lat, r, c, snr in sc.get("detections", []):
            out.append((lon, lat, "", dict(ev_base, id=f"{sid}/{r}/{c}", kind="optical_mb", snr=snr)))
    return out


def classify_permanent_land_stacks(b08_list, b04_list, scl_list, rows, cols, radius_px=2, kth=4):
    """Identify unmapped permanent land, islets, piers, and intertidal drying flats from multi-date stacks."""
    n_pts = len(rows)
    n_sc = len(b08_list)
    if n_pts == 0 or n_sc == 0:
        return np.zeros(n_pts, dtype=bool)
    rows = np.asarray(rows, dtype=np.int32)
    cols = np.asarray(cols, dtype=np.int32)
    dr, dc = np.mgrid[-radius_px : radius_px + 1, -radius_px : radius_px + 1]
    p_dr, p_dc = dr.ravel().astype(np.int32), dc.ravel().astype(np.int32)
    bg_dr, bg_dc = _BG_RING_OFFSETS[:, 0], _BG_RING_OFFSETS[:, 1]

    v8_arr = np.full((n_sc, n_pts), np.nan, dtype=np.float32)
    exc_arr = np.full((n_sc, n_pts), np.nan, dtype=np.float32)
    nd_arr = np.full((n_sc, n_pts), np.nan, dtype=np.float32)
    dry_cnt = np.zeros(n_pts, dtype=np.int32)
    emergent_cnt = np.zeros(n_pts, dtype=np.int32)

    for si, (b08, b04, scl) in enumerate(zip(b08_list, b04_list, scl_list)):
        h, w = b08.shape
        margin = max(10, radius_px + 1)
        ok = (rows >= margin) & (rows < h - margin) & (cols >= margin) & (cols < w - margin)
        idx_ok = np.flatnonzero(ok)
        if not len(idx_ok):
            continue
        rr, cc = rows[idx_ok], cols[idx_ok]
        sc_c = scl[rr, cc]
        dry_here = (sc_c == 4) | (sc_c == 5)
        if dry_here.any():
            dry_cnt[idx_ok[dry_here]] += 1
        clear = ((sc_c == 4) | (sc_c == 5) | (sc_c == 6) | (sc_c == 7)) & (
            (b08[rr, cc] > 0) | (b04[rr, cc] > 0)
        )
        if not clear.any():
            continue
        idx_c = idx_ok[clear]
        rr, cc = rr[clear], cc[clear]
        sc_p = scl[rr[:, None] + p_dr[None, :], cc[:, None] + p_dc[None, :]]
        no_ice = ~np.any(sc_p == 11, axis=1)
        if not no_ice.any():
            continue
        idx_c, rr, cc = idx_c[no_ice], rr[no_ice], cc[no_ice]
        p8 = b08[rr[:, None] + p_dr[None, :], cc[:, None] + p_dc[None, :]].astype(np.float32)
        p4 = b04[rr[:, None] + p_dr[None, :], cc[:, None] + p_dc[None, :]].astype(np.float32)
        k_pos = p8.shape[1] - kth
        idx_k = np.argpartition(p8, k_pos, axis=1)[:, k_pos]
        ar = np.arange(len(rr))
        v8 = p8[ar, idx_k]
        v4 = p4[ar, idx_k]
        bg_ring = b08[rr[:, None] + bg_dr[None, :], cc[:, None] + bg_dc[None, :]].astype(np.float32)
        bg = np.percentile(bg_ring, 15, axis=1)
        exc = v8 - bg
        nd = (v8 - v4) / (v8 + v4 + 1.0)
        v8_arr[si, idx_c] = v8
        exc_arr[si, idx_c] = exc
        nd_arr[si, idx_c] = nd
        if radius_px >= 2:
            em_hit = (v8 <= 3800.0) & (
                ((v8 >= 480.0) & (exc >= 320.0))
                | ((v8 >= 340.0) & (nd >= 0.22) & (exc >= 200.0))
                | (v8 >= 850.0)
            )
            if em_hit.any():
                emergent_cnt[idx_c[em_hit]] += 1

    n_clear_pts = np.sum(np.isfinite(v8_arr), axis=0)
    is_land = (dry_cnt >= 2) | (emergent_cnt >= 2) | ((dry_cnt == 1) & (n_clear_pts == 1))
    valid = n_clear_pts >= 2
    if valid.any():
        m8 = np.nanmedian(v8_arr[:, valid], axis=0)
        me = np.nanmedian(exc_arr[:, valid], axis=0)
        mnd = np.nanmedian(nd_arr[:, valid], axis=0)
        is_land[valid] |= ((me >= 450.0) & (m8 >= 550.0)) | (
            (m8 >= 350.0) & (mnd >= 0.25) & (me >= 200.0)
        )
    return is_land


def sample_optland_raster(tif_path, lons, lats, bit=0):
    """Sample compact 2-bit `<tile_id>_optland.tif` optical land summary raster."""
    lons = np.asarray(lons, dtype=np.float64)
    lats = np.asarray(lats, dtype=np.float64)
    out = np.zeros(len(lons), dtype=bool)
    if not len(lons) or tif_path is None or not Path(tif_path).exists():
        return out
    with rasterio.open(tif_path) as ds:
        rows, cols = rasterio.transform.rowcol(ds.transform, lons, lats)
        rows = np.asarray(rows, dtype=np.int32)
        cols = np.asarray(cols, dtype=np.int32)
        ok = (rows >= 0) & (rows < ds.height) & (cols >= 0) & (cols < ds.width)
        if not ok.any():
            return out
        band = ds.read(1)
        mask_bit = np.uint8(1 << bit)
        out[ok] = (band[rows[ok], cols[ok]] & mask_bit) != 0
    return out


def analyze_tile(coast, records, det_land_mask=None, max_offshore_per_scene=1200, max_scene_total=3500):
    """Classify multi-band detections into moving boats, shifting-position recurrences, and same-pass groups."""
    if not records:
        return [], [], [], [], []
    xy_all = np.array([coast.forward(r[0], r[1]) for r in records])
    pts_ll = shapely.points([(r[0], r[1]) for r in records])
    land_tree = shapely.STRtree(coast.land)
    on_land = set(land_tree.query(pts_ll, predicate="intersects")[0].tolist())
    water_all = np.array([k not in on_land for k in range(len(records))], dtype=bool)
    if det_land_mask is not None and len(det_land_mask) == len(records):
        water_all &= ~np.asarray(det_land_mask, dtype=bool)
    dist_all, _ = cKDTree(coast.xy_m).query(xy_all)

    water_km2 = max(1000.0, float(np.sum(coast.mask == 0)) * (STEP * STEP) / 1e6)
    area_scale = max(1.0, water_km2 / 2500.0)
    eff_offshore = max_offshore_per_scene * area_scale
    eff_total = max_scene_total * area_scale

    scene_tot = Counter()
    scene_offshore = Counter()
    scene_ids = [r[3]["id"].split("/")[0] for r in records]
    for sid, w_ok, d_m in zip(scene_ids, water_all, dist_all):
        scene_tot[sid] += 1
        if w_ok and d_m > 500.0:
            scene_offshore[sid] += 1
    clean_scenes = {
        sid
        for sid, tot in scene_tot.items()
        if tot <= eff_total and scene_offshore[sid] <= eff_offshore
    }

    keep = np.flatnonzero(
        water_all & (dist_all <= 250.0) & np.array([sid in clean_scenes for sid in scene_ids], dtype=bool)
    )
    if not len(keep):
        return [], [], [], [], []

    rows = [records[i] for i in keep]
    xy = xy_all[keep]
    dates = [r[3]["version"][:10] for r in rows]
    times = np.array([datetime.fromisoformat(r[3]["version"]).timestamp() for r in rows])

    tree = cKDTree(xy)
    taken = set()
    uniq_idx = []
    for i in range(len(rows)):
        if i in taken:
            continue
        uniq_idx.append(i)
        for j in tree.query_ball_point(xy[i], 15):
            if dates[j] == dates[i]:
                taken.add(j)

    u_xy = xy[uniq_idx]
    u_dates = [dates[i] for i in uniq_idx]
    u_times = times[uniq_idx]
    u_rows = [rows[i] for i in uniq_idx]
    u_tree = cKDTree(u_xy)

    moving_idx = [
        i
        for i in range(len(u_rows))
        if not any(u_dates[j] != u_dates[i] for j in u_tree.query_ball_point(u_xy[i], 18))
    ]
    m_xy = u_xy[moving_idx]
    m_dates = [u_dates[i] for i in moving_idx]
    m_rows = [u_rows[i] for i in moving_idx]

    recurrent = []
    if len(m_rows):
        m_tree = cKDTree(m_xy)
        for i in range(len(m_rows)):
            nbrs = m_tree.query_ball_point(m_xy[i], 200)
            other_dates = sorted({m_dates[j] for j in nbrs if m_dates[j] != m_dates[i]})
            if other_dates:
                other_js = [j for j in nbrs if m_dates[j] != m_dates[i]]
                nearest = min(other_js, key=lambda j: (float(np.linalg.norm(m_xy[i] - m_xy[j])), j))
                x, y, nm, ev = m_rows[i]
                recurrent.append(
                    (
                        x, y, nm,
                        dict(
                            ev,
                            distinct_dates=1 + len(other_dates),
                            corroborating_pixel=m_rows[nearest][3]["id"],
                            corroborating_sha256=m_rows[nearest][3]["sha256"],
                        ),
                    )
                )

    groups2 = []
    groups3 = []
    if len(m_rows) >= 2:
        m_times = u_times[moving_idx]
        m_tree = cKDTree(m_xy)
        seen_groups = set()
        for i, nbrs in enumerate(m_tree.query_ball_tree(m_tree, 220)):
            cands = sorted(j for j in nbrs if abs(m_times[j] - m_times[i]) <= 120)
            members = [i]
            for j in cands:
                if j == i or any(abs(m_times[j] - m_times[m]) > 120 for m in members):
                    continue
                if all(np.linalg.norm(m_xy[j] - m_xy[m]) >= 18 for m in members):
                    members.append(j)
            if len(members) < 2:
                continue
            key = tuple(sorted(members))
            if key in seen_groups:
                continue
            seen_groups.add(key)
            pts = m_xy[list(key)]
            center = pts.mean(axis=0)
            if len(pts) >= 3:
                sv = np.linalg.svd(pts - center, compute_uv=False)
                width_ratio = float(sv[1] / sv[0]) if sv[0] > 0 else 0.0
            else:
                width_ratio = 0.0
            lon_c = float(np.mean([m_rows[k][0] for k in key]))
            lat_c = float(np.mean([m_rows[k][1] for k in key]))
            ev0 = dict(
                m_rows[key[0]][3],
                kind="optical_group",
                group_size=len(key),
                width_ratio=round(width_ratio, 4),
                member_ids=[m_rows[k][3]["id"] for k in key[:6]],
            )
            entry = (lon_c, lat_c, "", ev0, [m_rows[k] for k in key])
            groups2.append(entry)
            if len(key) >= 3 and width_ratio >= 0.12:
                groups3.append(entry)

    return u_rows, m_rows, recurrent, groups2, groups3
