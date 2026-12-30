#!/usr/bin/env python3
"""Independent, strictly open-data global discovery methodology for Mooring Buoy Fields (V1).

Specifically targets recreational yacht mooring buoy fields & designated small-craft mooring
areas — completely independent from Free Anchorages, Marinas, and Boatyards — by fusing:
  1. Explicit OpenSeaMap / OSM mooring buoys (`seamark:type=mooring` with `category=buoy`,
     `seamark:small_craft_facility:category=buoy`, `mooring=buoy|buoys|visitor|guests`)
     — strictly excluding inland CEVNI canal bollards, posts, piles, dolphins, walls,
     commercial ship/ferry/tanker moorings, and marina pontoon slips.
  2. Explicit OSM / OpenSeaMap designated small-craft mooring areas (`seamark:type=anchorage`
     with `seamark:anchorage:category=*mooring*`, `seamark:type=restricted_area` named
     small-craft moorings, `amenity|leisure=mooring`, multilingual mooring-field names).
  3. Official hydrographic S-57 ENC mooring layers (`MORFAC` `CATMOR=7` mooring buoy ONLY,
     `ACHARE` `CATACH=8` small craft mooring area).
  4. Corroborated coastal Overture Maps Places (`CDLA-Permissive-2.0`) explicit mooring fields
     (e.g. `Mala Lamjana Boyas`, `*Bojenfeld*`, `*Campo de Boyas*`, `*Mooring Field*`).

Clusters individual buoys within a bay (`merge_m=340 m`) into a single Mooring Field pin
centered on the buoy cluster's geometric medoid, reporting `buoy_count` and resolving clean
Latin geographic names via `SpatialNamer` (`<Bay/Place> Moorings`).
"""
import argparse
import json
import math
import pathlib
import re
import sys

from open_anchorages.facility_common import (
    CoastProximity,
    SpatialNamer,
    _GREEK_LATIN,
    clean_facility_name,
    cluster_candidates,
    element_pos,
    hav_m,
    is_latin_text,
    is_usable_facility_name,
    pick_best_name,
    to_feature_collection,
)

MOORING_FIELD_NAME_RE = re.compile(
    r"\b(mooring\s*(field|buoys?|area|zone|balls?|bay)|small[\s-]*craft\s+moorings?|"
    r"visitor\s+moorings?|guest\s+moorings?|swing\s+moorings?|eco[\s-]*moorings?|"
    r"bojenfeld|bojen|campo\s+de\s+boyas|camp\s+de\s+boies|boyas\b|"
    r"champ\s+de\s+bou[eé]es|champ\s+de\s+mouillage|zone\s+de\s+mouillage|zmel|"
    r"mouillage\s+(?:de\s+|du\s+|des\s+|d')|"
    r"boeienveld|campo\s+boe|boe\s+di\s+ormeggio|pluta[cč]e)\b",
    re.I,
)

NON_MOORING_NAME_RE = re.compile(
    r"\b(the\s+moorings|charter|rental|hire|boat\s*yard|ship\s*yard|boat\s*ramp|launch\s*ramp|"
    r"ferry|cruise|cargo|tanker|oil\s+terminal|container|barge|commercial|navy|naval|military|"
    r"shipping\s+anchorage|quarantine|explosive|restaurant|cafe|bar|pub|hotel|resort|"
    r"apartments?|condo|estates?|subdivision|parking|school|museum|lifeboat|rescue|"
    r"yacht\s+club|sailing\s+club|marina\s+village|store|shop|chandlery|broker|dealer|repair)\b",
    re.I,
)

GENERIC_MOORING_NAME_RE = re.compile(
    r"^(mooring|moorings|buoy|buoys|mooring\s+buoy|mooring\s+field|visitor|visitors|"
    r"visitor\s+buoy|visitors?\s+moorings?|guest|guests|small\s+craft\s+moorings?(\s*\([^)]*\))?|"
    r"private|public|free|reserved|yellow|white|blue|red|green|boje|bojen|boya|boyas|"
    r"bou[eé]e|boa|boe|bova|bove|pluta[cč]a|mb\d+|m\d+|b\d+|[a-z]?\d+[a-z]?|.*\s+\d{1,3})$",
    re.I,
)

EXCL_MOORING_CATS = {
    "dolphin", "deviation_dolphin", "bollard", "wall", "post", "pile", "chain",
    "shore", "tie_up_wall", "trot",
}

COMMERCIAL_MOORING_RE = re.compile(
    r"\b(ferry|cruise|cargo|commercial|tanker|barge|ship|navy|naval|usna|military|"
    r"militare|militair|militaire|milit[äa]r|hurricane\s+mooring|oil|gas|spm|calms|pilot|tug|"
    r"monitor|sensor|research|profile|scientific|construction|dredg|stevedor|steel|hoogoven|"
    r"tata|defensie|munitions|armaments|kanaal|canal|university|eel\s*grass)\b",
    re.I,
)

OVERTURE_BAD_BCATS = {
    "real_estate_service", "real_estate", "corporate_or_business_office", "b2b_service",
    "event_or_party_service", "recreational_equipment_rental", "historic_site", "military_site",
    "restaurant", "bar", "cafe", "lodging", "hotel", "resort", "professional_service",
    "home_service", "vehicle_parts_store", "retail", "shopping", "financial_service",
    "legal_service", "medical_service", "education", "transportation_service", "travel_service",
}


def extract_enc_moorings(enc_doc, coast):
    """Extract official S-57 ENC mooring buoys (`MORFAC` `CATMOR=7`) and small-craft
    mooring areas (`ACHARE` `CATACH=8`)."""
    if not enc_doc:
        return []
    out = []
    seen = set()
    for f in enc_doc.get("features") or []:
        layer = f.get("layer", "")
        lat, lon = float(f["lat"]), float(f["lon"])
        props = f.get("props") or {}
        name = clean_facility_name(props.get("OBJNAM") or props.get("NOBJNM") or "")
        inform = props.get("INFORM") or ""
        text = f"{name} {inform}"
        if COMMERCIAL_MOORING_RE.search(text) or NON_MOORING_NAME_RE.search(name):
            continue
        cd = coast.dist_m(lat, lon)
        nd = coast.nav_dist_m(lat, lon)
        if nd > 1500.0:
            continue

        # Dedup identical ENC buoys across overlapping chart scales (US4 + US5)
        dkey = (layer, round(lat, 5), round(lon, 5))
        if dkey in seen:
            continue

        if layer == "MORFAC":
            catmor = str(props.get("CATMOR", "")).strip()
            status = str(props.get("STATUS", "")).strip()
            # Reject IHO S-57 STATUS=8 (Private) buoys (bridge contractors, private commercial buoys)
            if status == "8" or "'8'" in status or '"8"' in status:
                continue
            # IHO S-57 CATMOR=7 is strictly "mooring buoy" (1=dolphin, 3=bollard, 5=post/pile)
            if catmor == "7" or "'7'" in catmor:
                seen.add(dkey)
                out.append(
                    {
                        "lat": lat, "lon": lon, "diag_m": 15.0, "bounds": (lon, lat, lon, lat),
                        "name": name, "score": 4.2, "signals": ["enc_morfac_buoy"],
                        "is_buoy": True, "anchor_priority": 5,
                        "coast_dist_m": cd, "nav_dist_m": nd,
                        "osm_ref": f"enc/{f.get('cell', '')}/MORFAC", "tags": props,
                    }
                )
        elif layer == "ACHARE":
            catach = str(props.get("CATACH", "")).strip()
            # IHO S-57 CATACH=8 is strictly "small craft mooring area"
            if catach == "8" or "'8'" in catach or '"8"' in catach or re.search(r"small\s+craft\s+moor|mooring\s+(field|buoy|area)", text, re.I):
                seen.add(dkey)
                bb = f.get("bbox") or [lon, lat, lon, lat]
                diag_m = hav_m(bb[1], bb[0], bb[3], bb[2])
                out.append(
                    {
                        "lat": lat, "lon": lon, "diag_m": diag_m, "bounds": tuple(bb),
                        "name": name, "score": 4.4, "signals": ["enc_achare_mooring"],
                        "is_buoy": False, "anchor_priority": 4,
                        "coast_dist_m": cd, "nav_dist_m": nd,
                        "osm_ref": f"enc/{f.get('cell', '')}/ACHARE", "tags": props,
                    }
                )
    return out


def extract_overture_moorings(overture_doc, coast):
    """Extract explicitly named coastal mooring buoy fields from Overture Maps Places."""
    if not overture_doc:
        return []
    out = []
    for f in overture_doc.get("features") or []:
        raw_nm = (f.get("name_en") or f.get("name") or "").strip()
        if not raw_nm or not MOORING_FIELD_NAME_RE.search(raw_nm):
            continue
        if NON_MOORING_NAME_RE.search(raw_nm):
            continue
        bcat = (f.get("basic_category") or "").strip().lower()
        if bcat in OVERTURE_BAD_BCATS:
            continue
        conf = float(f.get("confidence") or 0.0)
        if conf < 0.55:
            continue
        lat, lon = float(f["lat"]), float(f["lon"])
        cd = coast.dist_m(lat, lon)
        nd = coast.nav_dist_m(lat, lon)
        if cd > 220.0 or nd > 500.0:
            continue
        nm = raw_nm if is_latin_text(raw_nm) else raw_nm.translate(_GREEK_LATIN)
        nm = clean_facility_name(nm)
        if not is_usable_facility_name(nm):
            continue
        out.append(
            {
                "lat": lat, "lon": lon, "diag_m": 60.0, "bounds": (lon, lat, lon, lat),
                "name": nm, "score": 4.0, "signals": ["overture_mooring_field"],
                "is_buoy": False, "anchor_priority": 3,
                "coast_dist_m": cd, "nav_dist_m": nd,
                "osm_ref": f"overture/{f.get('id', '')}", "tags": {"overture_category": bcat, "confidence": conf},
            }
        )
    return out


def score_mooring_element(el, coast_dist_m, nav_dist_m):
    """Score a single OSM / OpenSeaMap element as a recreational Mooring Buoy or Mooring Field."""
    tags = el.get("tags") or {}
    if not tags:
        return None
    # Strictly ignore land infrastructure, roads, buildings, places, shops, marinas, piers, commercial notices
    if tags.get("highway") or tags.get("railway") or tags.get("building") or tags.get("place"):
        return None
    if tags.get("shop") or tags.get("tourism") or tags.get("historic") or tags.get("military"):
        return None
    if tags.get("seamark:type") in ("notice", "buoy_lateral", "buoy_cardinal", "buoy_safe_water", "buoy_isolated_danger", "beacon_lateral", "beacon_cardinal", "beacon_special_purpose", "rescue_station", "harbour"):
        return None
    if tags.get("leisure") in ("slipway", "park", "nature_reserve", "swimming_area", "beach_resort"):
        return None
    if tags.get("leisure") == "marina":
        # Only admit French/global official buoy fields tagged `leisure=marina` with an explicit
        # mooring-field name (e.g. "Mouillage de Lanvéoc", "Zone de mouillage ...", "Bojenfeld ...").
        raw_nm = clean_facility_name(pick_best_name(tags))
        if not (raw_nm and MOORING_FIELD_NAME_RE.search(raw_nm)):
            return None
        if re.search(r"\b(marina|harbou?r|port\s+de\s+plaisance|yacht\s+club)\b", raw_nm, re.I):
            return None
    if tags.get("man_made") in ("pier", "breakwater", "groyne", "quay", "jetty", "crane"):
        return None
    if tags.get("amenity") in ("ferry_terminal", "restaurant", "cafe", "bar", "pub", "parking", "boat_rental", "car_rental", "fuel"):
        return None
    # Exclude inland CEVNI waterway notices & inland canal moorings far from navigable coastal waters
    if any(k.startswith("seamark:notice") or k.startswith("seamark:light") for k in tags):
        return None
    if tags.get("access") in ("private", "no", "military") or tags.get("vessel") or tags.get("vessel:mmsi"):
        return None
    if nav_dist_m > 1200.0 or coast_dist_m > 1600.0:
        return None

    pos = element_pos(el)
    if pos is None:
        return None
    lat, lon, diag_m, bounds = pos
    name = clean_facility_name(pick_best_name(tags))
    info = " ".join(
        str(tags.get(k, ""))
        for k in ("seamark:information", "seamark:source", "source", "operator", "description", "note", "mooring")
    ).lower()

    if name and NON_MOORING_NAME_RE.search(name):
        return None
    if COMMERCIAL_MOORING_RE.search(info) or (name and COMMERCIAL_MOORING_RE.search(name)):
        return None

    st = (tags.get("seamark:type") or "").strip().lower()
    mc = (tags.get("seamark:mooring:category") or "").strip().lower()
    scf_cat = (tags.get("seamark:small_craft_facility:category") or "").strip().lower()
    ac = (tags.get("seamark:anchorage:category") or "").strip().lower()
    mo = (tags.get("mooring") or "").strip().lower()
    amenity = (tags.get("amenity") or "").strip().lower()
    leisure = (tags.get("leisure") or "").strip().lower()

    if mc in EXCL_MOORING_CATS:
        return None
    if mo in ("no", "private", "commercial", "ferry", "cruise", "cargo", "barge", "ship"):
        return None

    score = 0.0
    signals = []
    is_buoy = False
    anchor_priority = 0

    # 1. Explicit OpenSeaMap / OSM Mooring Buoy
    if st == "mooring" and (mc == "buoy" or scf_cat == "buoy" or mo in ("buoy", "buoys", "visitor", "guests")):
        score = max(score, 4.3)
        signals.append("osm_seamark_mooring_buoy")
        is_buoy = True
        anchor_priority = max(anchor_priority, 5)
    elif mo in ("buoy", "buoys", "visitor", "guests"):
        score = max(score, 4.1)
        signals.append("osm_mooring_buoy_tag")
        is_buoy = True
        anchor_priority = max(anchor_priority, 5)

    # 2. Explicit Small-Craft Mooring Area (`seamark:type=anchorage` + `small_craft_mooring` / `mooring`)
    if st == "anchorage" and ("mooring" in ac or "buoy" in ac or (name and MOORING_FIELD_NAME_RE.search(name))):
        score = max(score, 4.4)
        signals.append("osm_small_craft_mooring_area")
        anchor_priority = max(anchor_priority, 4)

    # 3. Explicitly named Mooring Restricted Area (e.g. UK Solent "Small Craft Moorings")
    if st == "restricted_area" and name and MOORING_FIELD_NAME_RE.search(name):
        score = max(score, 4.2)
        signals.append("osm_mooring_restricted_area")
        anchor_priority = max(anchor_priority, 4)

    # 4. Explicit `amenity=mooring` or `leisure=mooring` on navigable coastal water (not inland canal banks)
    if (amenity == "mooring" or leisure == "mooring") and nav_dist_m <= 300.0 and coast_dist_m <= 350.0:
        if mo in ("buoy", "buoys", "visitor", "guests") or (name and MOORING_FIELD_NAME_RE.search(name)):
            score = max(score, 4.1)
            signals.append("osm_amenity_mooring")
            anchor_priority = max(anchor_priority, 4)

    # 5. Explicitly named mooring field on maritime/water feature (including French ZMEL/Mouillage tagged leisure=marina)
    if not signals and name and MOORING_FIELD_NAME_RE.search(name):
        if st in ("mooring", "anchorage", "small_craft_facility") or leisure == "marina" or tags.get("natural") in ("bay", "water", "strait"):
            score = max(score, 4.1 if leisure == "marina" else 3.9)
            signals.append("osm_named_mooring_field")
            anchor_priority = max(anchor_priority, 4 if leisure == "marina" else 3)

    if not signals:
        return None

    # Inland canal penalty: allow open-bay small-craft mooring polygons up to 900 m from shore,
    # while rejecting inland/non-buoy tags far from navigable coastal waters.
    is_charted_area = bool(
        {"osm_small_craft_mooring_area", "osm_mooring_restricted_area"} & set(signals)
    )
    if nav_dist_m > (950.0 if is_charted_area else 350.0) and not is_buoy:
        return None

    return {
        "lat": lat,
        "lon": lon,
        "diag_m": diag_m,
        "bounds": bounds,
        "name": name,
        "score": score,
        "signals": signals,
        "is_buoy": is_buoy,
        "is_barrel": (tags.get("seamark:mooring:shape") or "").strip().lower() == "barrel",
        "anchor_priority": anchor_priority,
        "coast_dist_m": coast_dist_m,
        "nav_dist_m": nav_dist_m,
        "osm_ref": f"{el.get('type', 'n')}/{el.get('id', 0)}",
        "tags": tags,
    }


def _extract_exclusion_boxes(fac_doc):
    """Extract bounding boxes of industrial/commercial port zones and real pier-equipped marina
    basins from `fac_doc` so moorings inside industrial ports or marina slips are suppressed."""
    if not fac_doc:
        return [], []
    els = fac_doc.get("elements", [])
    piers = []
    for el in els:
        if (el.get("tags") or {}).get("man_made") == "pier":
            p = element_pos(el)
            if p:
                piers.append((p[0], p[1]))
    ind_boxes = []
    marina_boxes = []
    for el in els:
        tg = el.get("tags") or {}
        bb = el.get("bounds")
        if not bb:
            continue
        box = (float(bb["minlon"]), float(bb["minlat"]), float(bb["maxlon"]), float(bb["maxlat"]))
        if tg.get("landuse") == "industrial" or tg.get("seamark:harbour:category") in ("cargo", "industrial", "commercial", "tanker", "ferry"):
            ind_boxes.append(box)
        elif tg.get("leisure") == "marina":
            nm = clean_facility_name(pick_best_name(tg))
            if nm and MOORING_FIELD_NAME_RE.search(nm):
                continue
            # Only treat as a real marina basin if it contains/abuts at least one pier or explicit marina harbour tag
            w, s, e, n = box
            has_pier = any(w - 0.0008 <= plo <= e + 0.0008 and s - 0.0008 <= pla <= n + 0.0008 for pla, plo in piers)
            if has_pier or tg.get("seamark:harbour:category") == "marina":
                marina_boxes.append(box)
        elif tg.get("seamark:type") == "harbour" and tg.get("seamark:harbour:category") == "marina":
            marina_boxes.append(box)
    # Also include node-mapped marinas that have nearby piers (e.g. Watersportcentrum Muiderberg)
    for el in els:
        tg = el.get("tags") or {}
        if el.get("bounds"):
            continue
        if tg.get("leisure") == "marina" or (tg.get("seamark:type") == "harbour" and tg.get("seamark:harbour:category") == "marina"):
            p = element_pos(el)
            if p:
                la, lo = p[0], p[1]
                if any(abs(pla - la) < 0.0012 and abs(plo - lo) < 0.0018 for pla, plo in piers):
                    marina_boxes.append((lo - 0.0008, la - 0.0006, lo + 0.0008, la + 0.0006))
    return ind_boxes, marina_boxes


def _in_any_box(lat, lon, boxes, pad_deg=0.0):
    return any(w - pad_deg <= lon <= e + pad_deg and s - pad_deg <= lat <= n + pad_deg for w, s, e, n in boxes)


def _split_long_cluster(grp, max_span_m=520.0, sub_radius_m=240.0):
    """Prevent single-linkage chaining across adjacent bays/creeks (e.g. Annapolis Harbor ->
    Spa Creek -> Truxtun Park) by partitioning any cluster wider than `max_span_m` into
    compact sub-clusters centered on local density peaks."""
    if len(grp) <= 1:
        return [grp]
    # Fast bbox span check
    min_la = min(x["lat"] for x in grp)
    max_la = max(x["lat"] for x in grp)
    min_lo = min(x["lon"] for x in grp)
    max_lo = max(x["lon"] for x in grp)
    if hav_m(min_la, min_lo, max_la, max_lo) <= max_span_m:
        return [grp]
    remaining = list(grp)
    subs = []
    while remaining:
        # Pick point with most neighbors within `sub_radius_m`
        best_idx = max(
            range(len(remaining)),
            key=lambda i: (
                sum(1 for j, y in enumerate(remaining) if hav_m(remaining[i]["lat"], remaining[i]["lon"], y["lat"], y["lon"]) <= sub_radius_m),
                remaining[i]["score"],
            ),
        )
        seed = remaining[best_idx]
        chunk = [y for y in remaining if hav_m(seed["lat"], seed["lon"], y["lat"], y["lon"]) <= sub_radius_m]
        subs.append(chunk)
        chunk_ids = {id(y) for y in chunk}
        remaining = [y for y in remaining if id(y) not in chunk_ids]
    return subs


def _medoid(items):
    """Pick the actual buoy/element closest to the geometric centroid of the cluster."""
    if len(items) == 1:
        return items[0]
    clat = sum(x["lat"] for x in items) / len(items)
    clon = sum(x["lon"] for x in items) / len(items)
    return min(items, key=lambda x: hav_m(x["lat"], x["lon"], clat, clon))


def extract_registry_moorings(registry_doc, coast=None, coast_doc=None):
    """Extract official government Open-Data mooring fields (e.g. QLD QPWS, NSW Maritime,
    Balearics Posidonia, Friesland Marrekrite) normalized by `fetch_mooring_registries.py`.

    When `coast` / `coast_doc` is supplied for a regional or tiled run, only features within
    the local region bounding box and coastal proximity (`<= 2500 m`) are admitted so global
    registry files never leak across tiles.
    """
    if not registry_doc:
        return []
    bbox = None
    if coast_doc and coast_doc.get("lines"):
        min_la = min_lo = 1e9
        max_la = max_lo = -1e9
        for ln in coast_doc["lines"]:
            for p in ln.get("pts") or ():
                la, lo = float(p[0]), float(p[1])
                if la < min_la:
                    min_la = la
                if la > max_la:
                    max_la = la
                if lo < min_lo:
                    min_lo = lo
                if lo > max_lo:
                    max_lo = lo
        if min_la <= max_la:
            pad = 0.05
            bbox = (min_lo - pad, min_la - pad, max_lo + pad, max_la + pad)
    out = []
    for f in registry_doc.get("features") or []:
        props = f.get("properties") or {}
        coords = (f.get("geometry") or {}).get("coordinates") or []
        if len(coords) >= 2:
            lon, lat = float(coords[0]), float(coords[1])
        elif "lon" in props and "lat" in props:
            lon, lat = float(props["lon"]), float(props["lat"])
        else:
            continue
        if bbox is not None and not (bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]):
            continue
        cd = coast.dist_m(lat, lon) if coast is not None else 0.0
        nd = coast.nav_dist_m(lat, lon) if coast is not None else 0.0
        if coast is not None and coast.tree is not None and cd > 2500.0:
            continue
        nm = clean_facility_name(props.get("name") or "")
        sigs = list(props.get("signals") or ["official_mooring_registry"])
        buoy_cnt = max(1, int(props.get("buoy_count") or 1))
        out.append(
            {
                "lat": lat,
                "lon": lon,
                "diag_m": 60.0,
                "bounds": (lon, lat, lon, lat),
                "name": nm,
                "score": max(4.6, float(props.get("score") or 4.6)),
                "signals": sigs,
                "is_buoy": False,
                "is_official_registry": True,
                "official_buoy_count": buoy_cnt,
                "anchor_priority": 6,
                "coast_dist_m": cd,
                "nav_dist_m": nd,
                "osm_ref": (props.get("osm_refs") or [f"registry/{f.get('id', '')}"])[0],
                "tags": {"license": props.get("license", ""), "attribution": props.get("attribution", "")},
            }
        )
    return out


def discover_moorings_region(
    moor_osm_doc,
    coast_doc,
    fac_doc=None,
    places_doc=None,
    enc_moor_doc=None,
    overture_doc=None,
    registry_doc=None,
    region="",
    min_score=3.8,
):
    coast = CoastProximity(coast_doc)
    namer = SpatialNamer(fac_doc, places_doc)
    ind_boxes, marina_boxes = _extract_exclusion_boxes(fac_doc)
    items = []
    items.extend(extract_enc_moorings(enc_moor_doc, coast))
    items.extend(extract_overture_moorings(overture_doc, coast))
    items.extend(extract_registry_moorings(registry_doc, coast, coast_doc=coast_doc))
    for el in (moor_osm_doc or {}).get("elements", []):
        pos = element_pos(el)
        if pos is None:
            continue
        # Pre-filter individual buoys inside industrial/commercial ports or pier-equipped marina basins
        # BEFORE clustering so marina slips can never merge with or rescue adjacent non-buoy items.
        if _in_any_box(pos[0], pos[1], ind_boxes, pad_deg=0.0005):
            continue
        if _in_any_box(pos[0], pos[1], marina_boxes, pad_deg=0.0003):
            continue
        cd = coast.dist_m(pos[0], pos[1])
        nd = coast.nav_dist_m(pos[0], pos[1])
        cand = score_mooring_element(el, cd, nd)
        if cand is not None:
            items.append(cand)

    # Cluster individual mooring buoys inside a bay into ONE Mooring Field pin,
    # while preventing single-linkage over-chaining across separate creeks/bays.
    raw_clusters = cluster_candidates(items, merge_m=220.0, same_name_m=320.0)
    clusters = []
    for g in raw_clusters:
        clusters.extend(_split_long_cluster(g, max_span_m=520.0, sub_radius_m=240.0))

    out = []
    for grp in clusters:
        all_sigs = set()
        for it in grp:
            all_sigs.update(it["signals"])
        buoy_items = [x for x in grp if x.get("is_buoy")]
        buoy_count = len(buoy_items) + sum(int(x.get("official_buoy_count") or 0) for x in grp if x.get("is_official_registry"))
        best_single = max(x["score"] for x in grp)
        total_score = best_single + min(1.5, 0.25 * math.log1p(buoy_count))
        if len(all_sigs) >= 2:
            total_score += 0.45
        if total_score < min_score:
            continue

        # Representative position: medoid of actual mooring buoys if present, else highest-priority area
        if buoy_items:
            rep = _medoid(buoy_items)
        else:
            rep = sorted(grp, key=lambda x: (-x["anchor_priority"], -x["score"], x["diag_m"]))[0]

        min_cd = min(x["coast_dist_m"] for x in grp)
        # Reject isolated single offshore buoy (> 400 m from shore) or isolated single naval/ship barrel buoy
        has_charted_area = bool(
            all_sigs & {"osm_small_craft_mooring_area", "osm_mooring_restricted_area", "enc_achare_mooring", "overture_mooring_field"}
        ) or any(x.get("is_official_registry") for x in grp)
        if buoy_count == 1 and not has_charted_area:
            if min_cd > 400.0 or any(x.get("is_barrel") for x in buoy_items):
                continue

        # Reject mooring pins inside industrial/commercial ports or inside pier-equipped marina basins
        if _in_any_box(rep["lat"], rep["lon"], ind_boxes, pad_deg=0.0005):
            continue
        if _in_any_box(rep["lat"], rep["lon"], marina_boxes, pad_deg=0.0003):
            continue

        # Clean naming: reject generic words like "Visitors", "Buoy", "1", "M1" so SpatialNamer gives "<Bay> Moorings"
        usable_names = [
            x for x in grp
            if x["name"]
            and is_usable_facility_name(x["name"])
            and not GENERIC_MOORING_NAME_RE.match(x["name"])
            and is_latin_text(x["name"])
        ]
        if usable_names:
            raw_best = sorted(
                usable_names,
                key=lambda x: (not bool(MOORING_FIELD_NAME_RE.search(x["name"])), -x["score"], len(x["name"])),
            )[0]["name"]
            raw_best = re.sub(r"\s+[A-Z]$", "", raw_best).strip()
            best_name = raw_best if MOORING_FIELD_NAME_RE.search(raw_best) else f"{raw_best} Moorings"
            name_source = "direct"
        else:
            best_name, name_source = namer.resolve(rep["lat"], rep["lon"], "mooring")

        # Reject inland Dutch/European canal moorings resolved to a compound canal name (e.g. Johan Frisokanaal)
        if re.search(r"(kanaal|canal)\b", best_name, re.I) and not has_charted_area:
            continue

        out.append(
            {
                "lat": rep["lat"],
                "lon": rep["lon"],
                "name": best_name,
                "name_source": name_source,
                "score": total_score,
                "signals": sorted(all_sigs),
                "coast_dist_m": min_cd,
                "buoy_count": buoy_count,
                "osm_refs": [x["osm_ref"] for x in grp[:8]],
                "region": region,
            }
        )
    return out


def run_benchmark(cache_dir, out_dir, ref_path, match_m=500.0, min_score=3.8):
    regions = json.loads(REGIONS_PATH.read_bytes())
    cache = pathlib.Path(cache_dir)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_records = []
    all_refs = []
    print(f"{'Region':22s} | {'Ref':>4s} {'Gen':>4s} {'Rat':>5s} | {'Recall':>7s} {'Prec':>6s} {'Med':>5s} {'Disp':>4s} {'Miss':>4s}")
    print("-" * 82)
    for reg, bbox in regions.items():
        mp = cache / f"{reg}_moorings_osm.json"
        cp = cache / f"{reg}_coast.json"
        if not mp.exists():
            print(f"{reg:22s} | [missing cache]")
            continue
        moor_doc = json.loads(mp.read_bytes())
        coast_doc = json.loads(cp.read_bytes()) if cp.exists() else {}
        fp = cache / f"{reg}_facilities.json"
        fac_doc = json.loads(fp.read_bytes()) if fp.exists() else None
        pp = cache / f"{reg}_places.json"
        places_doc = json.loads(pp.read_bytes()) if pp.exists() else None
        ep = cache / f"{reg}_enc_moorings.json"
        enc_doc = json.loads(ep.read_bytes()) if ep.exists() else None
        op = cache / f"{reg}_overture.json"
        ov_doc = json.loads(op.read_bytes()) if op.exists() else None

        recs = discover_moorings_region(
            moor_doc,
            coast_doc,
            fac_doc=fac_doc,
            places_doc=places_doc,
            enc_moor_doc=enc_doc,
            overture_doc=ov_doc,
            region=reg,
            min_score=min_score,
        )
        fc = to_feature_collection(recs, "mooring", notice="Open-data mooring buoy field discovery.", disambiguate_direct=True)
        for feat, rec in zip(
            fc["features"],
            sorted(recs, key=lambda x: (-x["score"], x["lat"], x["lon"])),
        ):
            feat["properties"]["buoy_count"] = rec.get("buoy_count", 0)
        (out / f"{reg}_moorings.geojson").write_text(json.dumps(fc, indent=1))
        refs = load_ref(ref_path, "mooring", bbox=bbox)
        ev = evaluate_set(fc["features"], refs, match_m=match_m)
        print(
            f"{reg:22s} | {ev['ref']:4d} {ev['gen']:4d} {ev['ratio']:4.2f}x "
            f"| {ev['recall']*100:6.1f}% {ev['precision']*100:5.1f}% {ev['median_m']:4.0f}m "
            f"{len(ev['displaced']):4d} {len(ev['misses']):4d}"
        )
        all_records.extend(recs)
        all_refs.extend(refs)

    all_fc = to_feature_collection(all_records, "mooring", notice="Open-data mooring buoy field discovery.", disambiguate_direct=True)
    for feat, rec in zip(
        all_fc["features"],
        sorted(all_records, key=lambda x: (-x["score"], x["lat"], x["lon"])),
    ):
        feat["properties"]["buoy_count"] = rec.get("buoy_count", 0)
    (out / "all_moorings.geojson").write_text(json.dumps(all_fc, indent=1))
    tot = evaluate_set(all_fc["features"], all_refs, match_m=match_m)
    print("-" * 82)
    print(
        f"{'TOTAL 10 REGIONS':22s} | {tot['ref']:4d} {tot['gen']:4d} {tot['ratio']:4.2f}x "
        f"| {tot['recall']*100:6.1f}% {tot['precision']*100:5.1f}% {tot['median_m']:4.0f}m "
        f"{len(tot['displaced']):4d} {len(tot['misses']):4d}"
    )
    return tot
