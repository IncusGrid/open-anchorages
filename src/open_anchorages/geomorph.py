"""Physical coastal geomorphology, ocean connectivity, and basin geometry."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from open_anchorages.coast import STEP


def longest_blocked_arc(blocked):
    """Longest contiguous arc of blocked bearings (in degrees, 0..360) per cell."""
    # blocked: (N, 36) bool
    n, k = blocked.shape
    out = np.zeros(n, dtype=np.float32)
    if n == 0:
        return out
    # Double along angular axis to handle wrap-around across North
    dbl = np.concatenate([blocked, blocked], axis=1)
    # Vectorized run-length scan
    run = np.zeros(n, dtype=np.int32)
    best = np.zeros(n, dtype=np.int32)
    for col in range(2 * k):
        b = dbl[:, col]
        run = np.where(b, run + 1, 0)
        best = np.maximum(best, run)
    return np.minimum(best, k).astype(np.float32) * (360.0 / k)


def ocean_access_fields(coast):
    """Compute ocean connectivity and geodesic water distance from open sea on the 75 m mask.

    Open sea seeds are water pixels >= 20 cells (1.5 km) away from any land pixel
    (or border water pixels if the box is very tight). A simple multi-source BFS
    on 8-connected water cells gives exact sailing distance from open water and
    automatically rejects disconnected inland lakes/ponds.
    """
    # Use center-pixel nav_mask when available so tiny skerries / breakwaters in high-res
    # shorelines do not seal navigable harbor entrances on the 75 m raster; land distance
    # still uses conservative coast.mask.
    nav = getattr(coast, "nav_mask", coast.mask)
    water = nav == 0
    h, w = water.shape
    # Distance from land in pixels (1 px = 75 m) on conservative mask
    land_dist = ndimage.distance_transform_edt(coast.mask == 0)
    border = np.zeros_like(water)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    open_sea = water & ((land_dist >= 20) | (border & (land_dist >= 4)))
    if not open_sea.any():
        open_sea = water & (land_dist >= max(2, float(land_dist.max()) * 0.5))

    # Exact 4-connected ocean components: use 2x finer (37.5 m) non-inflated mask when available
    # so narrow 50-90 m navigable granite fjord/harbor entrances never pinch off, while strictly
    # forbidding diagonal corner-cutting and keeping inland ponds 100% disconnected.
    nav_2x = getattr(coast, "nav_mask_2x", None)
    if nav_2x is not None and nav_2x.shape == (h * 2, w * 2):
        w2x = nav_2x == 0
        os2x = np.repeat(np.repeat(open_sea, 2, axis=0), 2, axis=1) & w2x
        lbl2x, _ = ndimage.label(w2x)
        ol2x = set(np.unique(lbl2x[os2x])) - {0}
        om2x = np.isin(lbl2x, list(ol2x))
        ocean_mask = (
            om2x[0::2, 0::2] | om2x[0::2, 1::2] | om2x[1::2, 0::2] | om2x[1::2, 1::2]
        ) & water
    else:
        labels, _ = ndimage.label(water)
        ocean_labels = set(np.unique(labels[open_sea])) - {0}
        ocean_mask = np.isin(labels, list(ocean_labels))

    # Fast 2x downsampled (150 m) wavefront BFS for geodesic water distance from open sea (~1 s)
    w2 = ocean_mask[::2, ::2]
    s2 = open_sea[::2, ::2]
    if not s2.any():
        s2 = w2 & (land_dist[::2, ::2] >= max(2, float(land_dist.max()) * 0.4))
    dist2 = np.full(w2.shape, -1, dtype=np.int32)
    dist2[s2] = 0
    frontier = s2.copy()
    step = 0
    max_steps = 160  # 24 km inland along water
    struct = np.ones((3, 3), dtype=bool)
    while frontier.any() and step < max_steps:
        step += 1
        nxt = ndimage.binary_dilation(frontier, structure=struct) & w2 & (dist2 < 0)
        if not nxt.any():
            break
        dist2[nxt] = step
        frontier = nxt

    rc = tuple(coast.cells.T)
    connected = ocean_mask[rc]
    r2 = np.minimum(coast.cells[:, 0] // 2, dist2.shape[0] - 1)
    c2 = np.minimum(coast.cells[:, 1] // 2, dist2.shape[1] - 1)
    d_step = dist2[r2, c2]
    dist_sea_km = np.where(
        connected & (d_step >= 0),
        d_step * (2 * STEP) / 1000.0,
        np.where(connected, max_steps * (2 * STEP) / 1000.0, 99.0),
    ).astype(np.float32)
    shore_dist_m = (land_dist[rc] * STEP).astype(np.float32)
    return connected, dist_sea_km, shore_dist_m


def compute_features(coast, valid_fixed, resolved_depth, wind):
    """Compute a uniform, location-independent physical feature dictionary for every lattice cell."""
    ranges = coast.ranges  # (N, 36), 1..40 hit at k*75m, 41 = clear (>3km)
    blocked = ranges <= 40
    near_750 = ranges <= 10
    near_1500 = ranges <= 20

    shelter = np.mean((41 - ranges) / 40.0, axis=1).astype(np.float32)
    blocked_frac = blocked.mean(axis=1).astype(np.float32)
    near750_frac = near_750.mean(axis=1).astype(np.float32)
    near1500_frac = near_1500.mean(axis=1).astype(np.float32)
    opposed_900 = ((ranges[:, :18] <= 12) & (ranges[:, 18:] <= 12)).sum(axis=1).astype(np.float32)
    opposed_1500 = ((ranges[:, :18] <= 20) & (ranges[:, 18:] <= 20)).sum(axis=1).astype(np.float32)
    max_arc_deg = longest_blocked_arc(blocked)
    open_rays = (ranges > 40).sum(axis=1).astype(np.float32)

    connected, dist_sea_km, shore_dist_m = ocean_access_fields(coast)

    # Swing room in valid navigable water at 150 m and 300 m radius
    n = len(coast.cells)
    swing150 = np.zeros(n, dtype=np.float32)
    swing300 = np.zeros(n, dtype=np.float32)
    v_ids = np.flatnonzero(valid_fixed & connected)
    if len(v_ids):
        v_tree = cKDTree(coast.xy_m[v_ids])
        swing150[v_ids] = v_tree.query_ball_point(v_tree.data, 2 * STEP, return_length=True) / 13.0
        swing300[v_ids] = v_tree.query_ball_point(v_tree.data, 4 * STEP, return_length=True) / 49.0

    # Depth preference (peak around 6..12 m, gentle roll-off; neutral 0.55 if unresolved)
    d = coast.depth
    depth_q = np.where(
        resolved_depth,
        np.clip(1.0 - np.abs(d - 8.5) / 18.0, 0.1, 1.0),
        0.55,
    ).astype(np.float32)

    # Composite navigable bay quality (penalizes extreme inland creeks & tiny zero-swing ditches)
    # Ideal anchorage: sheltered (wind + isotropic + contiguous arc), moderate swing room, accessible from sea
    access_q = np.exp(-np.maximum(dist_sea_km - 4.0, 0.0) / 12.0).astype(np.float32)
    basin_q = (
        0.30 * wind
        + 0.25 * shelter
        + 0.15 * np.clip(max_arc_deg / 270.0, 0, 1)
        + 0.15 * np.clip(swing150, 0, 1)
        + 0.15 * depth_q
    ) * (0.65 + 0.35 * access_q)

    return {
        "shelter": shelter,
        "wind": wind.astype(np.float32),
        "blocked_frac": blocked_frac,
        "near750_frac": near750_frac,
        "near1500_frac": near1500_frac,
        "opposed_900": opposed_900,
        "opposed_1500": opposed_1500,
        "max_arc_deg": max_arc_deg,
        "open_rays": open_rays,
        "connected": connected,
        "dist_sea_km": dist_sea_km,
        "shore_dist_m": shore_dist_m,
        "swing150": swing150,
        "swing300": swing300,
        "depth_q": depth_q,
        "access_q": access_q,
        "basin_q": basin_q.astype(np.float32),
    }
