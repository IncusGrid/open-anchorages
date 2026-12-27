"""Bathymetry validity filtering and shelter-aware coastal cell snapping."""

import numpy as np
from scipy.spatial import cKDTree


def bathy_valid_mask(coast, allow_unresolved=True):
    """Identify navigable anchoring depths (1.5-30 m), accounting for coarse-grid shoreline averaging.

    When a verified water cell falls inside a coarse bathymetry pixel averaged with adjacent
    land (depth <= 0 or < 1.5 m), it is treated as depth-unresolved (never emitting depth_m < 1.5 m)
    only when the nearest wet cell (>= 2.0 m) lies within the grid's land-averaging reach
    (1,200 m for 15-arcsecond GEBCO; 240 m for finer bathymetry) and is not abyssal (<= 45 m).
    """
    d = coast.depth
    resolved = (~coast.chart_land) & np.isfinite(d) & (d >= 1.5) & (d <= 30.0)
    if not allow_unresolved:
        return resolved, resolved
    land_avg = (~coast.chart_land) & (np.isnan(d) | (d < 1.5))
    wet = (~coast.chart_land) & np.isfinite(d) & (d >= 2.0)
    if not wet.any() or not land_avg.any():
        return resolved, resolved
    wet_ids = np.flatnonzero(wet)
    tree = cKDTree(coast.xy_m[wet_ids])
    la_ids = np.flatnonzero(land_avg)
    dist, nn = tree.query(coast.xy_m[la_ids])
    near_depth = d[wet_ids[nn]]
    is_coarse_gebco = bool(getattr(coast, "bathy", None) and coast.bathy.get("source") == "GEBCO")
    max_dist_m = 1200.0 if is_coarse_gebco else 240.0
    ok_unresolved = (dist <= max_dist_m) & (near_depth <= 45.0)
    valid = resolved.copy()
    valid[la_ids[ok_unresolved]] = True
    # Carved sea-connected navigable estuaries/rivers sit over coarse land-elevation pixels
    # inland from ocean bathymetry; retain as valid depth-unresolved river water.
    in_est = getattr(coast, "in_estuary", None)
    if in_est is not None and np.any(in_est):
        valid |= in_est & (~coast.chart_land) & (np.isnan(d) | (d < 1.5))
    return valid, resolved


def snap_best(coast, valid_ids, valid_tree, score, wind, lon, lat, limit=600, shelter_w=250):
    """Snap a WGS84 observation onto the best nearby navigable coastal water cell."""
    xy = coast.forward(lon, lat)
    near = valid_ids[valid_tree.query_ball_point(xy, limit)]
    if not len(near):
        return None
    dist = np.linalg.norm(coast.xy_m[near] - xy, axis=1)
    q = 0.5 * score[near] + 0.5 * wind[near]
    return int(near[np.lexsort((near, dist - shelter_w * q))[0]])
