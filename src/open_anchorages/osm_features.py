"""OpenStreetMap maritime feature extraction (marinas, moorings, piers, bays, beaches)."""

import json

import numpy as np
from scipy.spatial import cKDTree


def osm_maritime_features(files, tile_id, coast):
    """Extract marina/port exclusion points, explicit anchorages, and corroborated coastal coves."""
    acc_key = f"access_{tile_id}.json"
    osm_key = f"osm_{tile_id}.json"
    rec_key = f"recreation_{tile_id}.json"
    if acc_key not in files or osm_key not in files:
        return None, [], [], []

    acc_els = json.loads(files[acc_key][0].read_bytes())["elements"]
    osm_els = json.loads(files[osm_key][0].read_bytes())["elements"]
    rec_els = json.loads(files[rec_key][0].read_bytes())["elements"] if rec_key in files else []
    acc_ev = files[acc_key][1]
    osm_ev = files[osm_key][1]

    marina_xy = []
    anchors = []
    mooring_xy = []
    service_xy = []
    pier_xy = []
    bays = []
    beaches = []
    rentals = 0

    _BAD_ANCH_CATS = frozenset({
        "tanker", "deep_water", "deep_draft", "cargo", "container", "commercial",
        "large_vessels", "merchant", "quarantine", "explosives", "dangerous_cargo",
        "naval", "military", "seaplane", "bunkering", "lightering", "waiting",
        "laid_up", "prohibited", "restricted", "no_anchoring",
    })
    _REC_ANCH_CATS = frozenset({"small_craft", "pleasure_craft", "yacht", "leisure"})

    for obj in acc_els + osm_els:
        t = obj.get("tags", {})
        pos = obj.get("center", obj)
        lon, lat = pos["lon"], pos["lat"]
        xy = coast.forward(lon, lat)
        if t.get("amenity") in ("boat_rental", "boat_sharing"):
            rentals += 1
        if t.get("leisure") == "marina" or t.get("industrial") == "port":
            marina_xy.append(xy)
        st = t.get("seamark:type")
        is_explicit_anch = st == "anchorage" or t.get("anchorage") == "yes"
        is_berth_anch = st == "anchor_berth"
        if is_explicit_anch or is_berth_anch:
            cat_str = (
                str(t.get("seamark:anchorage:category", ""))
                + ";"
                + str(t.get("seamark:anchor_berth:category", ""))
            ).lower()
            cats = {c.strip() for c in cat_str.replace(",", ";").split(";") if c.strip()}
            restr = str(t.get("seamark:anchorage:restriction", "")).lower()
            is_bad_cat = bool(cats & _BAD_ANCH_CATS) or any(
                k in restr for k in ("no_anchoring", "prohibited", "restricted", "entry_prohibited")
            )
            if not is_bad_cat and (is_explicit_anch or bool(cats & _REC_ANCH_CATS)):
                anchors.append((lon, lat, t.get("name", ""), dict(acc_ev, id=f"{obj['type']}/{obj['id']}", kind="anchor")))
        if t.get("seamark:type") == "mooring" or t.get("mooring", "no") not in ("no", "private"):
            mooring_xy.append(xy)
        if t.get("leisure") in ("marina", "slipway") or t.get("seamark:type") in ("harbour", "small_craft_facility"):
            service_xy.append(xy)
        if t.get("man_made") in ("pier", "jetty", "quay"):
            pier_xy.append(xy)
        if t.get("natural") in ("bay", "cove"):
            bays.append((lon, lat, t.get("name", ""), dict(osm_ev, id=f"{obj['type']}/{obj['id']}", kind="bay")))
        elif t.get("natural") == "beach":
            beaches.append((lon, lat, t.get("name", ""), dict(osm_ev, id=f"{obj['type']}/{obj['id']}", kind="beach")))

    rec_xy = [coast.forward(o.get("center", o)["lon"], o.get("center", o)["lat"]) for o in rec_els]
    marina_tree = cKDTree(np.asarray(marina_xy).reshape(-1, 2)) if marina_xy else None
    moor_tree = cKDTree(np.asarray(mooring_xy).reshape(-1, 2)) if mooring_xy else None
    serv_tree = cKDTree(np.asarray(service_xy).reshape(-1, 2)) if service_xy else None
    pier_tree = cKDTree(np.asarray(pier_xy).reshape(-1, 2)) if pier_xy else None
    rec_tree = cKDTree(np.asarray(rec_xy).reshape(-1, 2)) if rec_xy else None

    corrob_coves = []
    busy_coves = []
    for rec in bays:
        xy = coast.forward(rec[0], rec[1])
        has_m = moor_tree is not None and moor_tree.query(xy)[0] <= 650
        has_s = serv_tree is not None and serv_tree.query(xy)[0] <= 650
        has_p = pier_tree is not None and pier_tree.query(xy)[0] <= 650
        n_rec = len(rec_tree.query_ball_point(xy, 650)) if rec_tree is not None else 0
        if has_m or (has_s and has_p):
            corrob_coves.append(rec)
        elif (has_s or has_p) and n_rec >= 2:
            busy_coves.append(rec)
    if rentals >= 3 and len(beaches) >= 30 and rec_tree is not None:
        for rec in beaches:
            xy = coast.forward(rec[0], rec[1])
            if len(rec_tree.query_ball_point(xy, 650)) >= 2:
                busy_coves.append(rec)

    return marina_tree, anchors, corrob_coves, busy_coves


def osm_extra_corroborators(files, tile_id, coast):
    """Extract low-weight Family-D corroborators (never standalone) for coastal lee-side
    islets (`place=islet`) and waterfront pier+tavern/restaurant coves."""
    acc_key = f"access_{tile_id}.json"
    osm_key = f"osm_{tile_id}.json"
    rec_key = f"recreation_{tile_id}.json"
    if acc_key not in files and osm_key not in files:
        return [], []
    acc_els = json.loads(files[acc_key][0].read_bytes())["elements"] if acc_key in files else []
    osm_els = json.loads(files[osm_key][0].read_bytes())["elements"] if osm_key in files else []
    rec_els = json.loads(files[rec_key][0].read_bytes())["elements"] if rec_key in files else []
    acc_ev = files[acc_key][1] if acc_key in files else files[osm_key][1]

    islets = []
    piers = []
    taverns_xy = []
    for obj in rec_els:
        t = obj.get("tags", {})
        if t.get("amenity") in ("restaurant", "bar", "cafe"):
            pos = obj.get("center", obj)
            if "lon" in pos and "lat" in pos:
                taverns_xy.append(coast.forward(pos["lon"], pos["lat"]))

    seen_ids = set()
    for obj in acc_els + osm_els:
        key = (obj.get("type"), obj.get("id"))
        if key in seen_ids:
            continue
        seen_ids.add(key)
        t = obj.get("tags", {})
        pos = obj.get("center", obj)
        if "lon" not in pos or "lat" not in pos:
            continue
        lon, lat = pos["lon"], pos["lat"]
        if t.get("place") == "islet":
            nm = t.get("name:en") or t.get("name") or ""
            islets.append((lon, lat, nm, dict(acc_ev, id=f"{obj['type']}/{obj['id']}", kind="islet")))
        elif (
            t.get("man_made") in ("pier", "jetty", "quay")
            and t.get("access") not in ("private", "no")
            and t.get("mooring") != "commercial"
        ):
            nm = t.get("name:en") or t.get("name") or ""
            piers.append((lon, lat, nm, dict(acc_ev, id=f"{obj['type']}/{obj['id']}", kind="tavern_pier")))

    tavern_piers = []
    if piers and taverns_xy:
        ttree = cKDTree(np.asarray(taverns_xy).reshape(-1, 2))
        for rec in piers:
            if ttree.query(coast.forward(rec[0], rec[1]))[0] <= 250.0:
                tavern_piers.append(rec)
    return islets, tavern_piers
