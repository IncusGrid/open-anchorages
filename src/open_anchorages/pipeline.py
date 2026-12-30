"""Unified Global 4-Family Maritime Anchorage Discovery Pipeline.

A single globally uniform, deterministic, location-independent method across all
navigable coastlines (-60 to +80 deg latitude).

Core pipeline stages:
1. Coastal water grid (75 m fetch/shelter lattice + 37.5 m ocean connectivity) with
   dual independent satellite land guards (10 m multi-temporal Sentinel-2 optical land
   & intertidal flats + 30 m Copernicus GLO-30 DEM), bathymetry validity masking, and
   dual-buffer navigational hazard exclusion (150 m areal, 80 m commercial corridors, 50 m reefs).
2. Orthogonal multi-family evidence fusion (max-pooled within each family to prevent
   intra-sensor double counting, summed across 450 m water-visible basins):
   - A: Official & charted anchorages (NOAA ENC, OSM seamarks, GeoNames ANCH, Kartverket)
   - B: Multi-resolution AIS vessel presence (EMODnet Sailing+Pleasure seasonal excess,
        World Bank Global Satellite AIS)
   - C: Multi-season Sentinel-2 L2A Earth Observation (same-pass boat groups, shifting-position
        recurrence, non-fixed moving vessel detections)
   - D: Hydrographic literature, named sheltered bays, waterfront access & active cruising hubs
   - E: Coastal geomorphology (enclosed navigable pocket coves & natural shelter corroboration)
3. Exact 8-connected water-geodesic non-maximum suppression on the 75 m water mask,
   merging duplicate detections along curving bays while strictly never merging opposite
   sides of a peninsula.
"""

import heapq
import json

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from open_anchorages import attendance, emodnet_activity, geomorph, glo30, prevailing, s2_multiband
from open_anchorages.bathymetry import bathy_valid_mask
from open_anchorages.coast import BEARINGS, STEP, Coast
from open_anchorages.geo_utils import geohash, label
from open_anchorages.hazards import excluded_hazards
from open_anchorages.inputs import SETTLEMENTS, access, recreation, tags, wikidata
from open_anchorages.marine import charts
from open_anchorages.osm_features import osm_extra_corroborators, osm_maritime_features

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

MIN_EVIDENCE = 3.55
STRONG_EVIDENCE = 4.65


def compute_noaa_dense_mask(
    xy_m,
    noaa_rec_stops,
    noaa_tree,
    radius_m=20000.0,
    min_vessels=15,
    bucket_m=5000.0,
):
    """Per-cell boolean mask identifying dense regional AIS coverage.

    Replaces tile-wide ``noaa_tree is not None`` for negative suppression rules so
    sparse stray tracks in fringe tiles or the non-US side of split border tiles
    never suppress valid remote anchorages while dense US waters retain clutter control.
    """
    n = len(xy_m)
    out = np.zeros(n, dtype=bool)
    if noaa_tree is None or not noaa_rec_stops or n == 0:
        return out
    all_vids = {r[2] for r in noaa_rec_stops}
    if len(all_vids) < min_vessels:
        return out
    vids_arr = [r[2] for r in noaa_rec_stops]
    bx = np.floor(xy_m[:, 0] / bucket_m).astype(np.int64)
    by = np.floor(xy_m[:, 1] / bucket_m).astype(np.int64)
    buckets = {}
    for idx, key in enumerate(zip(bx.tolist(), by.tolist())):
        buckets.setdefault(key, []).append(idx)
    for (gx, gy), idxs in buckets.items():
        cx = (gx + 0.5) * bucket_m
        cy = (gy + 0.5) * bucket_m
        nbrs = noaa_tree.query_ball_point((cx, cy), radius_m)
        if len(nbrs) >= min_vessels and len({vids_arr[k] for k in nbrs}) >= min_vessels:
            out[idxs] = True
    return out


def enclosed(ranges):
    """True when at least 200 deg of horizon is blocked or two opposed sectors sit within 900 m."""
    walls = (ranges[:18] <= 12) & (ranges[18:] <= 12)
    return (ranges <= 40).sum() >= 20 or walls.sum() >= 2


def bay_key(signal, row):
    """Identity of the named bay behind named-place evidence; None for beaches, harbours and moorings.

    The name comes first, so one bay known to several sources stays one bay.
    """
    ev = row[3]
    if signal == "osm_named_bay":
        if not ev.get("bay"):
            return None
    elif signal == "gn_bay_cove":
        if ev.get("feature_code") in ("BCH", "BCHS"):
            return None
    elif signal != "wd_bay_cove":
        return None
    return (row[2] or "").strip().lower() or ev.get("id")


def water_geodesic_suppress(coast, proposals, score, bays=None):
    """Greedy non-maximum suppression by shortest-water-path distance on non-inflated `nav_mask == 0`.

    Never crosses land or cuts diagonal land corners, so opposite sides of a peninsula
    are never merged while duplicate detections along the same curving cove collapse cleanly.
    """
    if not proposals:
        return []
    ids = sorted(proposals, key=lambda i: (-proposals[i][0], i))
    mask = getattr(coast, "nav_mask", coast.mask)
    h, w = mask.shape
    cell_to_cand = {(int(coast.cells[i, 0]), int(coast.cells[i, 1])): i for i in ids}
    taken = set()
    out = []
    for i in ids:
        if i in taken:
            continue
        rank, parents, settings = proposals[i]
        out.append((i, parents, float(score[i]), dict(settings, priority=round(float(rank), 6))))
        merge_m = float(settings.get("merge_m", 800))
        if merge_m <= 0:
            continue
        r0, c0 = int(coast.cells[i, 0]), int(coast.cells[i, 1])
        dist = {(r0, c0): 0.0}
        heap = [(0.0, r0, c0)]
        while heap:
            d, r, c = heapq.heappop(heap)
            if d > dist.get((r, c), 1e18):
                continue
            cand = cell_to_cand.get((r, c))
            if cand is not None and cand != i:
                eu = float(np.hypot(r - r0, c - c0) * STEP)
                vis_fn = getattr(coast, "visible_nav", getattr(coast, "visible", None))
                is_vis = vis_fn(i, cand) if vis_fn is not None else False
                # Separate named bay with AIS (B) or chart (A) evidence, or a tight strong local
                # vessel/chart cluster >= 600 m apart, keeps its own anchorage.
                limit = merge_m
                cand_meta = proposals[cand][2]
                cand_fams = set(cand_meta.get("families", ()))
                diff_named_bay = (
                    bays is not None
                    and bool(bays[cand][0])
                    and not (bays[cand][0] & bays[i][1])
                )
                if diff_named_bay and ({"A", "B"} & cand_fams):
                    limit = max(520.0, 0.6 * merge_m)
                elif cand_meta.get("local_strong_cluster"):
                    limit = min(limit, 600.0)
                if d <= limit and (d <= 520.0 or is_vis or (d <= 650.0 and eu > 0.0 and d <= 1.25 * eu)):
                    taken.add(cand)
            for dr, dc, step_m, is_diag in _NEIGHBORS_8:
                nd = d + step_m
                if nd > merge_m:
                    continue
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w) or mask[nr, nc] != 0:
                    continue
                if is_diag and (mask[r + dr, c] != 0 or mask[r, c + dc] != 0):
                    continue
                if nd < dist.get((nr, nc), 1e18):
                    dist[(nr, nc)] = nd
                    heapq.heappush(heap, (nd, nr, nc))
    return out


def snap_smart(coast, val, res_depth, v_ids, v_tree, score, wind, lon, lat, limit=600, shelter_w=220, shore_dist_m=None):
    """Snap observation to best valid coastal water cell within `limit`, preferring resolved 2-20 m depth
    with realistic swing-room standoff along open coasts while preserving tight sheltered cove pockets."""
    xy = coast.forward(lon, lat)
    near = v_ids[v_tree.query_ball_point(xy, limit)]
    if not len(near):
        return None
    dist = np.linalg.norm(coast.xy_m[near] - xy, axis=1)
    q = 0.5 * np.minimum(score[near], 0.82) + 0.5 * wind[near]
    prime = val[near] & res_depth[near] & (coast.depth[near] >= 2.0) & (coast.depth[near] <= 20.0)
    sheltered_unres = val[near] & (~res_depth[near]) & (score[near] >= 0.68)
    pen = np.where(prime, 0.0, np.where(sheltered_unres, 35.0, np.where(val[near], 120.0, 280.0)))
    if shore_dist_m is not None:
        sd = shore_dist_m[near]
        open_coast = score[near] < 0.65
        pen = pen + np.where(open_coast & (sd < 100.0), 140.0, np.where(open_coast & (sd < 135.0), 55.0, 0.0))
    return int(near[np.lexsort((near, dist + pen - shelter_w * q))[0]])


def coastal_labels_valid(coast, val, records, max_dist_m=650.0):
    """Retain settlement labels near valid navigable coastal water."""
    v_ids = np.flatnonzero(val)
    if not len(v_ids) or not records:
        return []
    water = cKDTree(coast.xy_m[v_ids])
    return [r for r in records if water.query(coast.forward(*r[:2]))[0] <= max_dist_m]


def build_geojson(coast, seeds, picks, mode, resolved_depth, mask_ev, tile_id, extra_ev=()):
    """Assemble deterministic WGS84 GeoJSON FeatureCollection with rounded coordinates & provenance."""
    coast.labels = cKDTree(
        np.array([coast.forward(*seed[:2]) for seed in seeds]).reshape(-1, 2)
        if seeds
        else np.empty((0, 2))
    )
    land_tree = shapely.STRtree(coast.land)
    est_geoms = getattr(coast, "estuary_geoms_wgs84", ())
    est_tree = shapely.STRtree(est_geoms) if est_geoms else None
    features = []
    ids = set()
    for i, parents, sc, settings in picks:
        lon = round(float(coast.ll[i, 0]), 6)
        lat = round(float(coast.ll[i, 1]), 6)
        pt_r = shapely.Point(lon, lat)
        on_l = land_tree.query(pt_r, predicate="intersects").size > 0
        if on_l and (est_tree is None or est_tree.query(pt_r, predicate="intersects").size == 0):
            lon, lat = float(coast.ll[i, 0]), float(coast.ll[i, 1])
            pt_f = shapely.Point(lon, lat)
            on_l2 = land_tree.query(pt_f, predicate="intersects").size > 0
            if on_l2 and (est_tree is None or est_tree.query(pt_f, predicate="intersects").size == 0):
                continue
        uid = geohash(lon, lat)
        if uid in ids:
            continue
        ids.add(uid)
        name, source, named = label(coast, i, seeds)

        geom_ev = dict(
            {
                "source": "geometry",
                "version": "1.0",
                "bbox": coast.box,
                "cell": coast.cells[i].tolist(),
                "step_m": STEP,
                "ray_step_deg": 10,
                "fetch_m": 3000,
                "merge_metric": "water_geodesic_8conn",
                "license_mode": mode,
            },
            **settings,
        )
        evidence = [geom_ev] if getattr(coast, "osm_only_land", False) else [dict(coast.evidence, id="GSHHS_f_L1"), geom_ev]
        if coast.bathy:
            b_ev = dict(coast.bathy, id=coast.bathy["version"])
            if not resolved_depth[i]:
                b_ev["depth_unresolved"] = True
            evidence.append(b_ev)
        if getattr(coast, "climate", None):
            evidence.extend(coast.climate[1])
        evidence.extend(coast.chart_evidence + coast.extra + list(extra_ev))
        if mask_ev:
            evidence.append(dict(mask_ev, id=f"hazards_{tile_id}", buffer_m=150, linear_corridor_buffer_m=80))
        for ev in [p[3] for p in parents] + ([named] if named else []):
            if ev and ev not in evidence:
                evidence.append(ev)

        props = {
            "id": uid,
            "lat": lat,
            "lon": lon,
            "name": name,
            "name_source": source,
            "shelter_score": round(float(sc), 6),
            "sheltered_sectors": BEARINGS[coast.ranges[i] <= 40].tolist(),
            "provenance": evidence,
        }
        if coast.bathy and resolved_depth[i]:
            props["depth_m"] = round(float(coast.depth[i]), 2)
        features.append(
            {
                "type": "Feature",
                "id": uid,
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": props,
            }
        )
    features.sort(key=lambda f: f["id"])
    if features:
        pts = shapely.points([f["geometry"]["coordinates"] for f in features])
        on_land_idx = land_tree.query(pts, predicate="intersects")[0]
        if len(on_land_idx):
            if est_tree is None:
                raise ValueError(f"Output point intersects land mask in tile {tile_id}")
            in_est_idx = set(est_tree.query(pts, predicate="intersects")[0].tolist())
            if any(int(k) not in in_est_idx for k in on_land_idx):
                raise ValueError(f"Output point intersects land mask outside estuary in tile {tile_id}")
    return {
        "type": "FeatureCollection",
        "features": features,
        "notice": "Research and informational dataset only. DO NOT USE FOR NAVIGATION.",
    }


def discover_tile(ctx, tile_id, box, osm_land_shp, no_odbl=False):
    """Run unified global anchorage discovery on one halo-padded coastal tile."""
    mode = "no-odbl" if no_odbl else "odbl"
    use_osm = not no_odbl
    files = dict(ctx["common"]) if no_odbl else {**ctx["common"], **ctx["osm_files"]}

    official, chart_zones = charts(files, box)
    chart_ev = (
        [dict(files[k][1], id=k) for k in ("All_ENCs.zip", "ENCProdCat.xml") if k in files]
        if chart_zones or official
        else []
    )
    coast = Coast(
        box,
        files,
        tile_id,
        osm_land_shp if use_osm else None,
        nearshore=True,
        osm_only_land=use_osm,
        use_dtm2024=True,
    )
    coast.chart_evidence = chart_ev
    coast.climate = ctx["climate"]
    if len(coast.ll) == 0:
        return {"type": "FeatureCollection", "features": [], "notice": "DO NOT USE FOR NAVIGATION."}

    hazards, mask_ev = excluded_hazards(coast, files, tile_id, chart_zones)
    val_bathy, res_depth = bathy_valid_mask(coast, allow_unresolved=True)
    shoal_placeholder = (~coast.chart_land) & (~hazards) & (~val_bathy) & (np.isnan(coast.depth) | (coast.depth < 1.5))
    val = val_bathy & ~hazards

    ag_all = ctx["agencies"].get(tile_id, [])
    retired = [r for r in ag_all if r[3].get("kind") == "retired"]
    if retired:
        r_pts = [coast.forward(*r[:2]) for r in retired]
        not_ret = cKDTree(r_pts).query(coast.xy_m)[0] > 150
        val &= not_ret
        shoal_placeholder &= not_ret

    wind = prevailing.exposure(coast, ctx["climate"])
    feats = geomorph.compute_features(coast, val | shoal_placeholder, res_depth, wind)

    opt_tif = ctx.get("optland_tifs", {}).get(tile_id)
    opt_land_cells = s2_multiband.sample_optland_raster(opt_tif, coast.ll[:, 0], coast.ll[:, 1], bit=0)
    glo_land_cells, glo_ev = glo30.land_mask(
        files,
        coast.ll,
        glo30_dir=ctx.get("glo30_dir"),
        auto_fetch=bool(ctx.get("glo30_fetch", False)),
    )
    sat_land = opt_land_cells | glo_land_cells
    val &= feats["connected"] & ~sat_land
    shoal_placeholder &= feats["connected"] & ~sat_land
    score = feats["shelter"]

    snap_mask = val | shoal_placeholder
    v_ids = np.flatnonzero(snap_mask)
    if len(v_ids) == 0:
        return {"type": "FeatureCollection", "features": [], "notice": "DO NOT USE FOR NAVIGATION."}
    v_tree = cKDTree(coast.xy_m[v_ids])

    ag_active = [r for r in ag_all if r[3].get("kind") != "retired"]
    ag_named = [
        r for r in ag_active
        if r[2].strip() and r[3]["source"] in ("NOAA Coast Pilot", "NGA WPI", "Kartverket")
    ]
    gn_reg = ctx["gn_names"].get(tile_id, [])
    base_seeds = sorted(
        official
        + ag_named
        + [r for r in gn_reg if r[3].get("feature_code") != "INLT"]
        + (list(tags(files, tile_id)) if use_osm else []),
        key=lambda p: (p[3]["source"], p[3]["id"]),
    )
    settlements = [p for p in base_seeds if p[3].get("feature_code") in SETTLEMENTS]
    seeds = [p for p in base_seeds if p[3].get("feature_code") not in SETTLEMENTS]
    coastal_setts = coastal_labels_valid(coast, val, settlements, max_dist_m=650.0)
    wd_list = list(wikidata(files, tile_id))
    seeds = seeds + coastal_setts + wd_list
    if use_osm:
        seeds = seeds + list(access(files, tile_id)) + list(recreation(files, tile_id))
    seeds = seeds + [r for r in gn_reg if r[3].get("feature_code") == "INLT"]

    s2_stream_path = ctx.get("s2_det_files", {}).get(tile_id)
    s2_recs = s2_multiband.load_streamed_detections(s2_stream_path) if s2_stream_path else []
    s2_det_land = (
        s2_multiband.sample_optland_raster(opt_tif, [r[0] for r in s2_recs], [r[1] for r in s2_recs], bit=1)
        if s2_recs
        else np.zeros(0, dtype=bool)
    )
    _, s2_m, s2_rec, s2_g2, s2_g3 = s2_multiband.analyze_tile(coast, s2_recs, det_land_mask=s2_det_land)
    rec_pts = [coast.forward(*r[:2]) for r in s2_rec]
    rec_tree = cKDTree(np.array(rec_pts).reshape(-1, 2)) if rec_pts else None

    em = emodnet_activity.EmodnetActivity(files, tile_id, box=box)
    em_v = em.sample(coast.ll) if em.available else {}
    if em.available:
        z0 = np.zeros(len(coast.ll), np.float32)
        ls24 = 0.5 * (
            em_v.get("sailing_2024_07", z0)
            + em_v.get("sailing_2024_08", z0)
            + em_v.get("pleasure_2024_07", z0)
            + em_v.get("pleasure_2024_08", z0)
        )
        ls_eff = np.maximum(ls24, em_v["leisure_summer"])
        dr_eff = ls_eff / (1.0 + 0.02 * em_v["route"])
        sail24 = 0.5 * (em_v.get("sailing_2024_07", z0) + em_v.get("sailing_2024_08", z0))
        sail_eff = np.maximum(sail24, em_v["sailing_summer"])
        sail_dr = sail_eff / (1.0 + 0.02 * em_v["route"])
        act_mo = em_v["active_months"]
        exc_med = em_v["excess_med"]
        exc_max = em_v["excess_max"]
        exc_y2 = em_v["excess_years_2h"]
        peak_sum = em_v["peak_season"]
        peak_near = em_v["peak_near"]
    else:
        ls_eff = dr_eff = sail_eff = sail_dr = act_mo = exc_med = exc_max = exc_y2 = peak_sum = peak_near = None

    def em_has_activity(i):
        if not em.available:
            return True
        if em.has_winter:
            return bool((peak_sum[i] >= 2.0 and (exc_max[i] >= 0.8 or sail_eff[i] >= 1.2)) or sail_eff[i] >= 2.0 or ls_eff[i] >= 3.5)
        return bool(ls_eff[i] >= 3.5 or sail_eff[i] >= 2.0)

    wb = ctx["grids"].get(tile_id, {}).get("leisure")
    wb_near_mask = np.zeros(len(coast.ll), dtype=bool)
    wb_dist_m = np.full(len(coast.ll), np.inf)
    if wb is not None and wb.values.size:
        occ = wb.values > 0
        local = ndimage.convolve(occ.astype(int), np.ones((3, 3), int), mode="constant")
        rows, cols = np.nonzero(occ)
        xs, ys = wb.position(rows, cols)
        if len(xs):
            wb_xy_all = np.array([coast.forward(lon, lat) for lon, lat in zip(xs, ys)]).reshape(-1, 2)
            wb_dist_m = cKDTree(wb_xy_all).query(coast.xy_m)[0]
            wb_near_mask = wb_dist_m <= 900.0
    else:
        local = np.zeros((0, 0), dtype=int)
        rows = cols = np.empty(0, dtype=int)
        xs = ys = np.empty(0, dtype=float)

    def em_has_approach(i, min_peak=0.15):
        if not em.available:
            return True
        return bool(peak_near[i] >= min_peak or ls_eff[i] >= min_peak or sail_eff[i] >= min_peak or wb_near_mask[i])

    # Optional regional recreational AIS stops (NOAA MarineCadastre / DMA / AMSA)
    noaa_stops = (ctx.get("annotated_ais") or {}).get(tile_id, [])
    noaa_rec_stops = [
        r
        for r in noaa_stops
        if (
            r[3].get("vessel_type", 0) in (36, 37)
            or (60 <= r[3].get("vessel_type", 0) < 70 and r[3].get("reported_status") == "1")
        )
        and r[3].get("reported_status") != "5"
    ]
    noaa_xy = np.array([coast.forward(*r[:2]) for r in noaa_rec_stops]) if noaa_rec_stops else None
    noaa_tree = cKDTree(noaa_xy) if noaa_rec_stops else None
    noaa_dense = compute_noaa_dense_mask(coast.xy_m, noaa_rec_stops, noaa_tree)
    travellers = set()
    if noaa_rec_stops:
        by_v = {}
        for idx_r, r in enumerate(noaa_rec_stops):
            by_v.setdefault(r[2], []).append(noaa_xy[idx_r])
        for vid, pts_v in by_v.items():
            if len(pts_v) >= 2:
                arr_v = np.asarray(pts_v)
                if float(np.max(np.linalg.norm(arr_v - arr_v[0], axis=1))) >= 500.0:
                    travellers.add(vid)

    restricted_tree = None
    marina_tree = None
    if use_osm:
        r_pts_b, m_pts_b = [], []
        for bkey in (f"access_{tile_id}.json", f"osm_{tile_id}.json"):
            if bkey not in files:
                continue
            for el in json.loads(files[bkey][0].read_bytes()).get("elements", []):
                tg = el.get("tags", {})
                pos = el.get("center", el)
                if "lon" not in pos or "lat" not in pos:
                    continue
                st = tg.get("seamark:type")
                if (
                    tg.get("anchoring") == "no"
                    or tg.get("anchorage") == "no"
                    or tg.get("mooring") in ("private", "no", "commercial")
                    or (
                        tg.get("access") in ("private", "no")
                        and (st in ("mooring", "harbour", "small_craft_facility") or tg.get("man_made") in ("pier", "jetty", "quay"))
                    )
                ):
                    r_pts_b.append(coast.forward(pos["lon"], pos["lat"]))
                elif (
                    tg.get("leisure") == "marina"
                    or tg.get("landuse") == "harbour"
                    or tg.get("amenity") == "ferry_terminal"
                    or tg.get("harbour") in ("marina", "commercial", "military", "ferry")
                ):
                    m_pts_b.append(coast.forward(pos["lon"], pos["lat"]))
        if r_pts_b:
            restricted_tree = cKDTree(np.asarray(r_pts_b))
        if m_pts_b:
            marina_tree = cKDTree(np.asarray(m_pts_b))

    kart_anchors = [r for r in ag_active if r[3]["source"] == "Kartverket"]
    _, osm_anchors, osm_corrob, osm_busy = (
        osm_maritime_features(files, tile_id, coast) if use_osm else (None, [], [], [])
    )
    osm_islets, osm_tavern_piers = (
        osm_extra_corroborators(files, tile_id, coast) if use_osm else ([], [])
    )
    att = attendance.Attendance(coast, files, tile_id) if use_osm else None

    pool = {}

    def put(i, fam, name, wv, parents, vessel_obs=False):
        if i is None:
            return
        rec = pool.setdefault(i, {"fam": {}, "names": set(), "parents": [], "vobs": False})
        rec["fam"][fam] = max(rec["fam"].get(fam, 0.0), float(wv))
        rec["names"].add(name)
        if vessel_obs:
            rec["vobs"] = True
        for p in parents:
            if p not in rec["parents"] and len(rec["parents"]) < 6:
                rec["parents"].append(p)
        key = bay_key(name, parents[0]) if parents else None
        if key:
            rec.setdefault("bays", set()).add(key)

    def snap(lon, lat, limit=600):
        return snap_smart(
            coast, val, res_depth, v_ids, v_tree, score, wind, lon, lat, limit,
            shore_dist_m=feats["shore_dist_m"],
        )

    # Family A: Official & charted anchorages
    for r in official:
        put(snap(*r[:2], 450), "A", "noaa_enc", 4.5, [r], vessel_obs=True)
    for r in osm_anchors:
        put(snap(*r[:2], 450), "A", "osm_anchor", 3.8, [r])
    for r in gn_reg:
        if r[3].get("feature_code") == "ANCH":
            put(snap(*r[:2], 650), "A", "gn_anchor", 3.4, [r])
    for r in kart_anchors:
        i = snap(*r[:2], 350)
        if i is not None and (score[i] >= 0.48 or wind[i] >= 0.50):
            put(i, "A", "kartverket", 1.9, [r])

    # Family B: AIS vessel presence (Regional AIS stops + EMODnet seasonal excess + World Bank Satellite AIS)
    if noaa_rec_stops:
        for idx_r, r in enumerate(noaa_rec_stops):
            ev = r[3]
            i = snap(*r[:2], 350)
            if i is None:
                continue
            nbrs = noaa_tree.query_ball_point(noaa_xy[idx_r], 300)
            vids = {noaa_rec_stops[k][2] for k in nbrs}
            n_ves = len(vids)
            n_trav = len(vids & travellers)
            n_days = len({noaa_rec_stops[k][3]["version"][:10] for k in nbrs})
            is_anchor_status = ev.get("reported_status") == "1"
            if is_anchor_status or n_trav >= 2 or (n_trav >= 1 and n_ves >= 3):
                w_ais = 4.1 + 0.35 * np.log1p(n_ves)
            elif n_trav >= 1 and (n_ves >= 2 or n_days >= 2):
                w_ais = 2.4
            elif n_ves >= 2 or n_days >= 2:
                w_ais = 1.2
            else:
                w_ais = 0.7
            put(i, "B", "noaa_ais_anchor" if is_anchor_status else "noaa_ais", w_ais, [r], vessel_obs=True)

    if em.available:
        sig = (
            np.log1p(sail_eff)
            + 0.5 * np.log1p(ls_eff)
            + 0.8 * np.log1p(dr_eff)
            + (0.9 * np.log1p(exc_med) if em.has_winter else 0.0)
            + 1.5 * (0.5 * np.minimum(score, 0.85) + 0.5 * wind)
            + np.where(res_depth & (coast.depth >= 3.0) & (coast.depth <= 20.0), 0.4, 0.0)
        )
        seasonal_peak = (
            (exc_y2 >= 2) & (dr_eff >= 2.0) & (em_v["route"] <= 80.0) & (score >= 0.50)
            & res_depth & (coast.depth >= 2.0) & (coast.depth <= 25.0)
        ) if em.has_winter else np.zeros(len(coast.ll), dtype=bool)
        quiet_natural = (
            (em_v["route"] <= 15.0) & (ls_eff >= 10.0) & (sail_eff >= 3.5) & (dr_eff >= 8.0)
            & (act_mo >= 2) & (score >= 0.58) & (feats["max_arc_deg"] >= 200.0)
            & res_depth & (coast.depth >= 2.0) & (coast.depth <= 20.0)
        )
        strong_em = (
            (em_v["route"] <= 80.0) & res_depth & (coast.depth >= 2.0) & (coast.depth <= 25.0)
            & (((sail_eff >= 14.0) & (sail_dr >= 4.5)) | ((ls_eff >= 22.0) & (dr_eff >= 7.0) & (act_mo >= 3)))
            & ((peak_sum >= 6.0) if em.has_winter else True)
        ) | quiet_natural | seasonal_peak
        c_ids = np.flatnonzero(val & strong_em & ((score >= 0.45) | (wind >= 0.48)))
        if len(c_ids):
            gv = np.full(coast.mask.shape, -1.0, np.float32)
            rc_c = tuple(coast.cells[c_ids].T)
            gv[rc_c] = sig[c_ids]
            mx = gv[rc_c] == ndimage.maximum_filter(gv, size=21)[rc_c]
            for i in c_ids[mx]:
                e0 = dict(em.evidence[0], id=f"em/{coast.cells[i][0]}/{coast.cells[i][1]}", hrs=round(float(ls_eff[i]), 2))
                put(int(i), "B", "emodnet_peak", 3.7, [(coast.ll[i, 0], coast.ll[i, 1], "", e0)], vessel_obs=True)

    for lon, lat, r0, c0 in zip(xs, ys, rows, cols):
        loc = int(local[r0, c0])
        i = snap(lon, lat, 500)
        if i is None or not (score[i] >= 0.45 or feats["opposed_900"][i] >= 2 or (score[i] >= 0.40 and feats["max_arc_deg"][i] >= 155.0)):
            continue
        if em.available:
            if loc >= 4 and score[i] >= 0.48 and ls_eff[i] >= 7.0 and dr_eff[i] >= 2.0:
                w_wb = 3.55
            elif loc >= 3 and (em_has_activity(i) or em_has_approach(i, 0.25)):
                w_wb = 2.3
            elif peak_near[i] >= 0.20 or ls_eff[i] >= 0.20 or sail_eff[i] >= 0.20:
                w_wb = 1.2
            elif loc >= 1 and score[i] >= 0.55 and wind[i] >= 0.55:
                w_wb = 1.9
            else:
                w_wb = 0.0
        else:
            w_wb = 2.8 if loc >= 3 else (2.2 if loc == 2 else (1.5 if score[i] >= 0.52 else 0.9))
        if w_wb > 0:
            put(i, "B", "wb_leisure", w_wb, [(lon, lat, "", wb.evidence(r0, c0, "leisure"))], vessel_obs=True)

    # Family C: Multi-season Sentinel-2 L2A boat groups & shifting-position recurrence
    def sat_sheltered(i, min_score=0.44, min_wind=0.48):
        has_ais_ctx = bool(wb_near_mask[i] or (em.available and em_has_approach(i, 0.20)))
        if wind[i] < 0.22 and not has_ais_ctx and not (score[i] >= 0.80 and feats["max_arc_deg"][i] >= 300.0):
            return False
        return (
            (enclosed(coast.ranges[i]) and (score[i] >= min_score or wind[i] >= min_wind))
            or (wind[i] >= max(0.50, min_wind) and feats["max_arc_deg"][i] >= 120.0 and score[i] >= 0.30)
            or (
                feats["max_arc_deg"][i] >= 155.0
                and score[i] >= max(0.42, min_score - 0.06)
                and (wind[i] >= 0.35 or (score[i] >= 0.62 and feats["max_arc_deg"][i] >= 210.0) or has_ais_ctx)
            )
        )

    for lon, lat, _, _, members in s2_g3:
        i = snap(lon, lat, 220)
        if i is not None and sat_sheltered(i, 0.42, 0.45):
            if em.available and not em_has_approach(i, 0.05):
                continue
            has_rec = rec_tree is not None and rec_tree.query(coast.forward(lon, lat))[0] <= 300.0
            not_surf_bar = (not res_depth[i]) or (coast.depth[i] > 2.5)
            calm_crowded = (
                not_surf_bar
                and float(feats["shore_dist_m"][i]) <= 400.0
                and (
                    (len(members) >= 4 and score[i] >= 0.56 and wind[i] >= 0.50)
                    or (len(members) >= 3 and score[i] >= 0.68 and wind[i] >= 0.52)
                )
            )
            put(i, "C", "s2_group3_calm5" if calm_crowded else "s2_group3", 3.9 if (has_rec or calm_crowded) else 2.8, members[:3], vessel_obs=True)

    for lon, lat, _, _, members in s2_g2:
        i = snap(lon, lat, 220)
        if i is not None and sat_sheltered(i, 0.44, 0.48):
            if em.available and not em_has_approach(i, 0.05):
                continue
            w_s2_g2 = 1.85 if noaa_dense[i] else 2.7
            put(i, "C", "s2_group2", w_s2_g2, members[:2], vessel_obs=True)

    for r in s2_rec:
        nd = r[3].get("distinct_dates", 2)
        i = snap(*r[:2], 220)
        if i is not None and sat_sheltered(i, 0.44, 0.48):
            if em.available and not em_has_approach(i, 0.05):
                continue
            put(i, "C", "s2_recurrent_4" if nd >= 4 else "s2_recurrent", 3.7 if nd >= 3 else 2.6, [r], vessel_obs=True)

    for r in s2_m:
        i = snap(*r[:2], 200)
        if i is not None and sat_sheltered(i, 0.48, 0.45):
            if em.available and not em_has_approach(i, 0.15):
                continue
            w_s2_single = 1.4 if noaa_dense[i] else 1.9
            put(i, "C", "s2_boat", w_s2_single, [r], vessel_obs=True)

    # Family D & E: Hydrographic names, coastal infrastructure, and sheltered cove geomorphology
    def add_geomorph_if_textbook_cove(i, r):
        if not val[i] or feats["swing150"][i] < 0.35:
            return
        extreme_pocket = (
            (not noaa_dense[i])
            and score[i] >= 0.85 and feats["max_arc_deg"][i] >= 330.0 and wind[i] >= 0.70
            and (not em.available or em_has_approach(i, 0.40))
        )
        if noaa_dense[i]:
            strong_remote_cove = False
        elif em.available:
            strong_remote_cove = (
                (ls_eff[i] >= 1.5 or sail_eff[i] >= 0.8 or peak_near[i] >= 4.0)
                and score[i] >= 0.65 and feats["max_arc_deg"][i] >= 220.0 and wind[i] >= 0.45 and res_depth[i]
            )
        else:
            strong_remote_cove = score[i] >= 0.64 and feats["max_arc_deg"][i] >= 210.0 and wind[i] >= 0.50
        if extreme_pocket or strong_remote_cove:
            put(i, "E", "geomorph_cove", 2.0, [r])

    for r in ag_active:
        if r[3].get("kind") in ("port_anchor", "pilot_water"):
            i = snap(*r[:2], 650)
            if i is not None and (score[i] >= 0.45 or feats["opposed_900"][i] >= 2):
                put(i, "D", "pilot_official", 2.1, [r])

    for r in gn_reg:
        fc = r[3].get("feature_code")
        if fc == "HBR":
            i = snap(*r[:2], 700)
            if i is not None and (score[i] >= 0.48 or feats["opposed_900"][i] >= 2):
                put(i, "D", "gn_harbor", 1.8, [r])
                add_geomorph_if_textbook_cove(i, r)
        elif fc in ("BAY", "BAYS", "COVE", "COVES", "BCH", "BCHS", "INLT"):
            i = snap(*r[:2], 550)
            if i is not None and (
                score[i] >= 0.46
                or (wind[i] >= 0.52 and feats["max_arc_deg"][i] >= 120.0)
                or (score[i] >= 0.40 and feats["max_arc_deg"][i] >= 155.0)
            ):
                put(i, "D", "gn_bay_cove", 1.65, [r])
                if fc != "INLT":
                    add_geomorph_if_textbook_cove(i, r)

    for r in wd_list:
        if r[3].get("feature_code") == "WATER":
            i = snap(*r[:2], 550)
            if i is not None and (
                score[i] >= 0.46
                or (wind[i] >= 0.52 and feats["max_arc_deg"][i] >= 120.0)
                or (score[i] >= 0.40 and feats["max_arc_deg"][i] >= 155.0)
            ):
                put(i, "D", "wd_bay_cove", 1.65, [r])
                add_geomorph_if_textbook_cove(i, r)

    if use_osm:
        for r in osm_corrob:
            i = snap(*r[:2], 450)
            if i is not None and (score[i] >= 0.44 or wind[i] >= 0.46):
                put(i, "D", "osm_bay_fac", 2.3, [r])
        for r in list(tags(files, tile_id)):
            i = snap(*r[:2], 500)
            if i is None:
                continue
            if (
                score[i] >= 0.45
                or (wind[i] >= 0.50 and feats["max_arc_deg"][i] >= 120.0)
                or (score[i] >= 0.40 and feats["max_arc_deg"][i] >= 155.0)
            ):
                put(i, "D", "osm_named_bay", 1.65, [r])
                add_geomorph_if_textbook_cove(i, r)
            if r[3].get("kind") in ("bay", "cove", "beach") and score[i] >= 0.48:
                sup = att.inspect(coast.xy_m[i], 18520)
                cnt = {k: len(v) for k, v in sup.items()}
                if cnt.get("rental", 0) >= 4 and any(k in cnt for k in ("recreation", "pier", "mooring", "service")):
                    put(i, "D", "active_market", 3.6, [r])
        for r in osm_busy:
            i = snap(*r[:2], 450)
            if i is not None and (score[i] >= 0.42 or wind[i] >= 0.44):
                put(i, "D", "osm_busy", 1.4, [r])
        for r in osm_islets:
            i = snap(*r[:2], 450)
            if i is not None and (score[i] >= 0.40 or (wind[i] >= 0.45 and feats["max_arc_deg"][i] >= 110.0)):
                put(i, "D", "osm_islet", 1.45, [r])
        for r in osm_tavern_piers:
            i = snap(*r[:2], 400)
            if i is not None and (score[i] >= 0.36 or (wind[i] >= 0.42 and feats["max_arc_deg"][i] >= 100.0)):
                put(i, "D", "osm_tavern_pier", 1.55, [r])

    if not em.available:
        pocket_depth_ok = ~(res_depth & (coast.depth <= 2.2)) if coast.depth is not None else np.ones(len(coast.ll), dtype=bool)
        pocket_mask = val & (~noaa_dense) & pocket_depth_ok & (score >= 0.85) & (feats["max_arc_deg"] >= 340.0) & (wind >= 0.72) & (feats["swing150"] >= 0.35)
        p_ids = np.flatnonzero(pocket_mask)
        if len(p_ids):
            psig = score + 0.6 * wind + 0.25 * feats["swing150"] + np.where(res_depth, 0.3, 0.0)
            gv = np.full(coast.mask.shape, -1.0, np.float32)
            rc_p = tuple(coast.cells[p_ids].T)
            gv[rc_p] = psig[p_ids]
            mx = gv[rc_p] == ndimage.maximum_filter(gv, size=27)[rc_p]
            for i in p_ids[mx]:
                # Pareto Rule P1: pocket coves corroborate named bays, AIS, or satellite boats (never E-only noise).
                put(int(i), "E", "geomorph_pocket_peak", 2.15, [])

    for i in list(pool):
        if noaa_dense[i]:
            continue
        if not (pool[i]["vobs"] and val[i] and feats["swing150"][i] >= 0.15):
            continue
        if em.available:
            strong_obs = bool(pool[i]["names"] & {"s2_group2", "s2_group3", "s2_group3_calm5", "s2_recurrent", "s2_recurrent_4"}) or em_has_activity(i)
            ultra_cove_boat = (
                score[i] >= 0.75 and feats["max_arc_deg"][i] >= 320.0 and wind[i] >= 0.45
                and em_has_approach(i, 0.40)
                and ((res_depth[i] and 2.0 <= coast.depth[i] <= 20.0) or feats["swing150"][i] >= 0.35)
            )
            if (strong_obs and em_has_approach(i, 0.10) and score[i] >= 0.72 and feats["max_arc_deg"][i] >= 300.0 and wind[i] >= 0.55) or ultra_cove_boat:
                put(i, "E", "geomorph_cove", 1.85, [])
        else:
            if (score[i] >= 0.71 and feats["max_arc_deg"][i] >= 260.0 and wind[i] >= 0.52) or (score[i] >= 0.72 and feats["max_arc_deg"][i] >= 340.0 and wind[i] >= 0.34):
                put(i, "E", "geomorph_cove", 1.85, [])

    # Basin-level cross-family water-visible pooling (450 m)
    pooled = {}
    bays = {}
    named_xy = [coast.forward(r[0], r[1]) for r in seeds if r[2] and r[2].strip()]
    name_dist_m = (
        cKDTree(np.array(named_xy).reshape(-1, 2)).query(coast.xy_m)[0]
        if named_xy
        else np.full(len(coast.ll), np.inf)
    )
    if pool:
        p_keys = sorted(pool)
        p_tree = cKDTree(coast.xy_m[p_keys])
        for idx_a, i in enumerate(p_keys):
            fams = dict(pool[i]["fam"])
            names = set(pool[i]["names"])
            mp = list(pool[i]["parents"])
            vobs = bool(pool[i]["vobs"])
            nbrs = [i]
            for j_pos in p_tree.query_ball_point(coast.xy_m[i], 450):
                j = p_keys[j_pos]
                if j == i or not coast.visible(i, j):
                    continue
                nbrs.append(j)
                for fk, fv in pool[j]["fam"].items():
                    fams[fk] = max(fams.get(fk, 0.0), fv)
                names |= pool[j]["names"]
                vobs = vobs or bool(pool[j]["vobs"])
                for p in pool[j]["parents"]:
                    if p not in mp and len(mp) < 6:
                        mp.append(p)
            pooled[i] = (sum(fams.values()), len(fams), fams, names, mp, vobs)
            bays[i] = (
                pool[i].get("bays", set()),
                set().union(*(pool[j].get("bays", set()) for j in nbrs)),
            )

    props = {}
    for i, (ev_sum, n_fam, fams, names, mp, vobs) in pooled.items():
        if ev_sum < MIN_EVIDENCE:
            continue
        # Pareto Rule P4: forbid D-only (uncorroborated name/active_market) candidates.
        if fams and set(fams) == {"D"}:
            continue
        # Pareto Rule P5: forbid Kartverket-only A+D without vessel or physical-cove corroboration.
        if (
            fams
            and set(fams) == {"A", "D"}
            and "kartverket" in names
            and not (names & {"noaa_enc", "osm_anchor", "gn_anchor"})
        ):
            continue
        explicit_anchor = bool(names & {"noaa_enc", "osm_anchor", "gn_anchor", "noaa_ais_anchor"})
        if not explicit_anchor:
            if restricted_tree is not None and restricted_tree.query(coast.xy_m[i])[0] <= 100.0:
                continue
            if marina_tree is not None:
                d_mar = marina_tree.query(coast.xy_m[i])[0]
                strong_vobs_outside_basin = bool(
                    vobs
                    and (
                        ("B" in fams and fams.get("B", 0.0) >= 2.3)
                        or bool(names & {"s2_group2", "s2_group3", "s2_group3_calm5", "s2_recurrent", "s2_recurrent_4"})
                    )
                )
                if d_mar <= 120.0 or (
                    d_mar <= 240.0 and not strong_vobs_outside_basin and (score[i] >= 0.88 or not res_depth[i])
                ):
                    continue
        if not val[i] and not (vobs and n_fam >= 2):
            continue
        sd_i = float(feats["shore_dist_m"][i])
        if not explicit_anchor:
            if sd_i > 450.0 and score[i] < 0.56 and feats["max_arc_deg"][i] < 210.0:
                continue
            if sd_i > 580.0 and score[i] < 0.66:
                continue
            if score[i] < 0.38:
                continue
            if score[i] < 0.44 and wind[i] < 0.55:
                continue
            if res_depth[i] and float(coast.depth[i]) > 18.5 and score[i] < 0.65:
                continue
            if (not res_depth[i]) and ("A" not in fams) and score[i] < 0.50 and wind[i] < 0.55:
                continue
            if (
                ("A" not in fams)
                and ("B" not in fams)
                and (not wb_near_mask[i])
                and score[i] < 0.60
                and wind[i] < 0.42
                and ((res_depth[i] and coast.depth[i] <= 2.5) or sd_i < 110.0)
            ):
                continue
        # Pareto Rule P3: uncorroborated satellite-only (C-only) candidates require BOTH 4+ date
        # recurrence and a same-pass boat group inside a well-sheltered cove, and are suppressed in dense NOAA AIS.
        if fams and set(fams) == {"C"}:
            if noaa_dense[i]:
                continue
            if em.available and not em_has_approach(i, 0.05):
                continue
            has_grp_sig = bool(names & {"s2_group2", "s2_group3", "s2_group3_calm5"})
            sheltered_c = sd_i <= 380.0 and score[i] >= 0.65 and wind[i] >= 0.55 and feats["max_arc_deg"][i] >= 220.0
            if not (("s2_recurrent_4" in names and has_grp_sig) and sheltered_c):
                continue
        # Points resting only on coast geometry and/or satellite detections are speculation
        # where no leisure AIS exists within 8 km and no named place within 5 km.
        if set(fams) <= {"C", "E"} and wb_dist_m[i] > 8000.0 and name_dist_m[i] > 5000.0:
            continue

        if res_depth[i]:
            d_m = float(coast.depth[i])
            dep_bonus = 0.95 if 2.5 <= d_m <= 10.0 else (0.50 if d_m <= 15.0 else (0.10 if d_m <= 20.0 or d_m >= 1.5 else -0.30))
        else:
            dep_bonus = 0.0
        in_sheltered_cove = (score[i] >= 0.65) or (feats["max_arc_deg"][i] >= 210.0)
        if sd_i < 110.0 and not in_sheltered_cove:
            offshore_bonus = -0.85
        elif 145.0 <= sd_i <= 340.0 and score[i] >= 0.42:
            offshore_bonus = 0.35 if in_sheltered_cove else 0.55
        elif sd_i > 550.0:
            offshore_bonus = -1.60
        elif sd_i > 420.0:
            offshore_bonus = -0.75
        else:
            offshore_bonus = 0.25 if in_sheltered_cove else 0.15
        local_ev = sum(pool[i]["fam"].values())
        local_boat_hit = bool(
            pool[i]["names"]
            & {"s2_group2", "s2_group3", "s2_group3_calm5", "s2_recurrent", "s2_recurrent_4", "osm_anchor", "noaa_enc"}
        )
        local_bonus = 0.45 * min(local_ev, 4.0) + (0.65 if local_boat_hit else 0.0)
        rk = (
            (1.6 if vobs else 0.0)
            + ev_sum
            + local_bonus
            + 1.8 * (0.55 * min(float(score[i]), 0.88) + 0.45 * wind[i])
            + 0.25 * feats["swing150"][i]
            + dep_bonus
            + offshore_bonus
        )
        geomorph_only = (not vobs) and (set(fams) <= {"D", "E"})
        is_straight_open = (feats["max_arc_deg"][i] <= 200.0) and (score[i] < 0.58)
        if geomorph_only:
            mm = 1650 if ("geomorph_pocket_peak" in names and "D" not in fams) else (1300 if score[i] >= 0.84 else 1650)
        elif is_straight_open:
            mm = 1250
        elif score[i] < 0.72:
            mm = 900 if ev_sum >= STRONG_EVIDENCE else 1150
        else:
            mm = 800 if ev_sum >= STRONG_EVIDENCE else 1050
        local_strong_cluster = bool(
            pool[i]["names"] & {"s2_group3_calm5", "s2_recurrent_4", "noaa_ais_anchor", "osm_anchor", "noaa_enc"}
        ) and n_fam >= 2 and ev_sum >= STRONG_EVIDENCE
        props[i] = (
            float(rk),
            mp,
            {
                "merge_m": mm,
                "ev_score": round(ev_sum, 3),
                "families": sorted(fams),
                "signals": sorted(names),
                "local_strong_cluster": local_strong_cluster,
            },
        )

    picks = water_geodesic_suppress(coast, props, score, bays)
    return build_geojson(coast, seeds, picks, mode, res_depth, mask_ev, tile_id, extra_ev=list(em.evidence) + list(glo_ev))
