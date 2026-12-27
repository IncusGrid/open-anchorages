#!/usr/bin/env python3
"""Independent, strictly open-data global discovery methodology for Marinas & Yacht Harbours (V2).

Combines three orthogonal open-data signals:
  1. Explicit maritime tags (`leisure=marina`, `seamark:type=harbour` marina categories,
     `harbour=marina|yacht`, `landuse=harbour`).
  2. Supporting yacht infrastructure (`amenity=harbourmaster|boat_storage|boat_rental`,
     `club=sailing|yacht`, `seamark:type=small_craft_facility|mooring`, multilingual marina
     & yacht-club names strictly excluding roads/addresses).
  3. Geometric waterfront pier/pontoon networks (clusters of `man_made=pier` / `floating=yes`
     finger piers — the universal physical footprint of a marina basin even where OSM lacks
     a `leisure=marina` polygon!).

Applies strictly global physical & semantic guards (rejecting roads, paddle/rowing clubs,
pure commercial cargo/ferry terminals, residential single-house backyard docks, and narrow
inland non-navigable canals) and basin-level clustering with water-side pin placement.
"""
import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np
from scipy.spatial import cKDTree

from open_anchorages.facility_common import (
    CoastProximity,
    SpatialNamer,
    clean_facility_name,
    cluster_candidates,
    element_pos,
    hav_m,
    is_usable_facility_name,
    pick_best_name,
    to_feature_collection,
)

MARINA_NAME_RE = re.compile(
    r"\b(marina|yacht\s*club|sailing\s*club|boat\s*club|yacht\s*harbou?r|boat\s*basin|"
    r"yacht\s*basin|yachthaven|jachthaven|sportboothafen|port\s+de\s+plaisance|"
    r"porto\s+turistico|puerto\s+deportivo|club\s+n[aá]utico|club\s+mar[ií]timo|"
    r"club\s+nautique|circolo\s+(velico|nautico)|watersportvereniging|zeilvereniging|"
    r"yacht\s*haven|boatharbou?r|ports?\s*ib|darsena|lystb[aå]dehavn|g[aä]sthamn|"
    r"sm[aå]b[aå]tshamn|μαρ[ιί]να)\b",
    re.I,
)
PADDLE_ONLY_RE = re.compile(
    r"\b(canoe|kayak|rowing|paddle|sup|surf|windsurf|kitesurf|dragon\s*boat|scull|"
    r"kanu|ruder|kajak|aviron|roei|kano|waterski|water\s*ski|angling|fishing\s*pier)\b",
    re.I,
)
COMMERCIAL_ONLY_RE = re.compile(
    r"\b(container\s+terminal|oil\s+terminal|oil\s+refinery|cargo\s+terminal|ferry\s+terminal|"
    r"cruise\s+terminal|cruise\s+port|passenger\s+port|ferry\s+wharf|ferry\s+pier|"
    r"naval\s+base|navy\s+yard|military\s+port|bulk\s+terminal|lng\s+terminal|"
    r"vissershaven|visserijhaven|pistoolhaven|industriehaven)\b",
    re.I,
)
YARD_ONLY_RE = re.compile(
    r"\b(boatyard|boat\s*yard|shipyard|dry\s*dock|drydock|werft|cantiere|cantieri|"
    r"astillero|chantier\s+naval|scheepswerf|jachtwerf)\b",
    re.I,
)
NON_MARINA_POI_RE = re.compile(
    r"\b(cafe|caf[eé]|restaurant|bar|grill|pizza|pub|bistro|lounge|hotel|apartments?|condo|"
    r"terraces?|security|office|parking|car\s*park|bus\s*stop|station|supermarket|grocery|"
    r"pharmacy|real\s*estate|realtor|street|road|lane|drive|avenue|boulevard|carrer|calle|"
    r"via|straat|weg|homeowners?\s+assoc|hoa\b|civic\s+assoc|community\s+pier|"
    r"state\s+park|boat\s+ramp|launch\s+ramp|boat\s+rental|yacht\s+charters?|charters?|"
    r"youth|sails\b|eko\b|ina\b|shell\b|bp\b|mobile\s+home|mhp\b|camping|campground|"
    r"scouting|zeeverkenners|sea\s*scouts?|waterscout|veld\s*\d+)\b|^priv[eé]$|^private$",
    re.I,
)
ANCHORAGE_COVE_NOTE_RE = re.compile(r"\b(bucht|insel|anchorage|ankerplatz|anker|mooring\s+buoy)\b", re.I)
INDUSTRIAL_LIGHT_INFO_RE = re.compile(
    r"\b(chimney|power\s*plant|refinery|oil|pipeline|private\s*light|bridge|sewer|outfall|tanker|cargo|ferry\s+berth)\b",
    re.I,
)
NAVAL_EXCL_RE = re.compile(r"\b(navy|naval|military|warship|coast\s*guard|submarine|arsenal)\b", re.I)
MARINA_LIGHT_INFO_RE = re.compile(r"\b(marina|harbou?r|yacht|small\s+craft|basin)\b", re.I)
NON_MARINA_ALWAYS_RE = re.compile(
    r"\b(scouting|zeeverkenners|sea\s*scouts?|waterscout|camping|campground|"
    r"mobile\s+home|mhp\b|veld\s*\d+)\b|^priv[eé]$|^private$|^\d{4,6}\s+marina$",
    re.I,
)


PLEASURE_PIER_RE = re.compile(r"\b(pleasure|promenade|parade|palace|pavilion|beach\s+pier|fishing\s+pier)\b", re.I)
FINGER_PIER_NAME_RE = re.compile(r"^([A-Z]\d?|pantal[aà].*|pontoon.*|dock\s*[a-z0-9]+|finger\s*[a-z0-9]+)$", re.I)


def build_commercial_filter(elements):
    """Build a fast predicate identifying commercial/cargo/cruise/ferry/naval/oil-terminal zones."""
    comm_pts = []
    ferry_pts = []
    for el in elements:
        tg = el.get("tags") or {}
        if not tg:
            continue
        pos = element_pos(el)
        if pos is None:
            continue
        lat, lon, diag_m, _ = pos
        op_nm = f"{tg.get('operator', '')} {tg.get('name', '')}"
        if (
            tg.get("harbour") in ("commercial", "ferry", "military", "industrial")
            or tg.get("seamark:harbour:category") in ("cargo", "container", "roro", "tanker", "ferry", "military", "passenger")
            or tg.get("seamark:mooring:category") in ("dolphin", "bollard")
            or tg.get("mooring") == "commercial"
            or tg.get("landuse") in ("industrial", "military")
            or tg.get("industrial")
            or tg.get("military")
            or NAVAL_EXCL_RE.search(op_nm)
            or COMMERCIAL_ONLY_RE.search(op_nm)
        ):
            comm_pts.append((lat, lon, diag_m))
        if tg.get("amenity") == "ferry_terminal":
            ferry_pts.append((lat, lon))

    def is_commercial(lat, lon):
        for clat, clon, cdiag in comm_pts:
            if hav_m(lat, lon, clat, clon) <= max(280.0, min(600.0, cdiag * 0.55)):
                return True
        if sum(1 for flat, flon in ferry_pts if hav_m(lat, lon, flat, flon) <= 350.0) >= 2:
            return True
        return False

    return is_commercial


def extract_pier_clusters(elements, coast, is_commercial=None):
    """Identify geometric marina finger-pier/pontoon basins from `man_made=pier` ways.

    Distinguishes real marina basins (dense parallel/grouped piers or floating pontoons)
    from residential single-house backyard docks by requiring dense multi-pier geometry
    (>= 5 piers within 150 m with >= 45 m total pier span, or >= 3 floating pontoons).
    Returns both:
      - `pier_tree`, `pier_pts`: for fast corroboration of nearby named marinas/clubs
      - `basins`: standalone geometric pier-cluster candidates.
    """
    piers = []
    for el in elements:
        tg = el.get("tags") or {}
        if tg.get("man_made") != "pier":
            continue
        if (tg.get("access") == "private" or tg.get("mooring") == "private") and tg.get("floating") != "yes" and not tg.get("name"):
            continue
        if tg.get("ferry") == "yes" or tg.get("cargo") or tg.get("industrial") or tg.get("mooring") == "commercial":
            continue
        if tg.get("leisure") == "pitch" or tg.get("sport") in ("water_ski", "canoe", "kayak", "rowing", "surfing", "swimming"):
            continue
        pos = element_pos(el)
        if pos is None:
            continue
        lat, lon, diag_m, bounds = pos
        if diag_m < 6.0 or diag_m > 650.0:
            continue
        cd = coast.dist_m(lat, lon)
        if cd > 250.0:
            continue
        piers.append(
            {
                "lat": lat,
                "lon": lon,
                "diag_m": diag_m,
                "bounds": bounds,
                "floating": tg.get("floating") == "yes" or tg.get("pier") == "floating",
                "mooring": tg.get("mooring") in ("yes", "public", "customers") or tg.get("boat") == "yes",
                "area": tg.get("area") == "yes",
                "name": pick_best_name(tg),
                "coast_dist_m": cd,
                "nav_dist_m": coast.nav_dist_m(lat, lon),
                "osm_ref": f"{el.get('type','w')}/{el.get('id',0)}",
            }
        )
    if not piers:
        return None, [], []

    lat0 = sum(p["lat"] for p in piers) / len(piers)
    cos_lat = math.cos(math.radians(lat0))
    xy = np.array([[p["lon"] * 111320.0 * cos_lat, p["lat"] * 110540.0] for p in piers])
    tree = cKDTree(xy)

    # Cluster tightly spaced piers (<= 85 m centroid-to-centroid -> same marina basin, NOT 1 km residential shoreline!)
    n = len(piers)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, nbrs in enumerate(tree.query_ball_tree(tree, 85.0)):
        for j in nbrs:
            if j > i:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(piers[i])

    basins = []
    for grp in groups.values():
        cnt = len(grp)
        n_float = sum(1 for p in grp if p["floating"])
        n_named_finger = sum(1 for p in grp if p["name"] and FINGER_PIER_NAME_RE.match(p["name"].strip()))
        avg_len = sum(p["diag_m"] for p in grp) / cnt
        max_len = max(p["diag_m"] for p in grp)
        total_len = sum(p["diag_m"] for p in grp)
        # Measure compactness: marina basins have dense multi-pier rows (high piers per 100 m span)
        # whereas suburban waterfront houses form a sparse 1D line of tiny 15 m backyard docks!
        w = min(p["bounds"][0] for p in grp)
        s = min(p["bounds"][1] for p in grp)
        e = max(p["bounds"][2] for p in grp)
        n_b = max(p["bounds"][3] for p in grp)
        span_m = max(1.0, hav_m(s, w, n_b, e))
        # Large marina basin signature:
        #   - Standalone uncorroborated pier basins must be unmistakably marina-scale finger-pier networks
        #     (>= 14 piers tightly packed, OR >= 4 floating/mooring pontoons, OR >= 3 named finger piers),
        #     so rows of residential backyard docks in suburban waterways never fire standalone.
        #   - Smaller compact pier clusters (>= 4 piers) still act as strong corroborators when paired
        #     with a marina name, yacht club, boat storage, slipway, or harbour tag.
        n_moor = sum(1 for p in grp if p["mooring"])
        # Standalone uncorroborated pier basins require >= 5 explicit floating marina pontoons
        # OR >= 4 lettered/pontoon yacht finger piers (A, B, C, D, Pantalà, Dock A — never Wharf/Berth/Cruise!).
        dense_marina_scale = (
            (cnt >= 5 and n_float >= 5 and max_len >= 22.0 and span_m <= 420.0)
            or (cnt >= 4 and n_named_finger >= 4 and max_len >= 22.0 and span_m <= 420.0)
        )
        corrob_cluster = (
            (cnt >= 4 and max_len >= 25.0 and total_len >= 120.0 and span_m <= 360.0)
            or (cnt >= 2 and (n_float >= 2 or n_moor >= 2))
        )
        if not (dense_marina_scale or corrob_cluster):
            continue
        clat = sum(p["lat"] * p["diag_m"] for p in grp) / total_len
        clon = sum(p["lon"] * p["diag_m"] for p in grp) / total_len
        cd = coast.dist_m(clat, clon)
        nd = coast.nav_dist_m(clat, clon)
        if nd > (220.0 if dense_marina_scale else 500.0):
            continue
        if dense_marina_scale and is_commercial is not None and is_commercial(clat, clon):
            continue
        sc = 3.65 if dense_marina_scale else 2.55
        basins.append(
            {
                "lat": clat,
                "lon": clon,
                "diag_m": span_m,
                "bounds": (w, s, e, n_b),
                "name": "",
                "score": sc,
                "signals": ["pier_basin_dense" if dense_marina_scale else "pier_cluster"],
                "anchor_priority": 4,
                "coast_dist_m": cd,
                "nav_dist_m": nd,
                "is_explicit": False,
                "is_pier_basin": True,
                "osm_ref": grp[0]["osm_ref"],
                "tags": {"pier_count": cnt},
            }
        )
    return (tree, cos_lat), piers, basins


def score_marina_element(el, coast_dist_m, nav_dist_m):
    """Score a single OSM element as a Marina / Yacht Harbour candidate or corroborator."""
    tags = el.get("tags") or {}
    if not tags:
        return None
    # Strictly ignore streets/roads/addresses/non-maritime buildings/hotels/offices/fuel stations/parks
    if tags.get("highway") or tags.get("railway") or tags.get("boundary") or tags.get("place") or tags.get("office"):
        return None
    if tags.get("amenity") in (
        "restaurant", "cafe", "bar", "pub", "fast_food", "parking", "toilets", "bank", "atm",
        "pharmacy", "school", "fuel", "ferry_terminal", "boat_rental", "fire_station", "police",
        "townhall", "post_office", "hospital", "clinic", "community_centre", "library",
        "kindergarten", "place_of_worship", "waste_disposal", "recycling",
    ):
        return None
    if tags.get("shop") and tags.get("leisure") != "marina" and tags.get("seamark:type") != "harbour":
        return None
    if tags.get("tourism") and tags.get("leisure") != "marina" and tags.get("seamark:type") != "harbour":
        return None
    if tags.get("building") in ("apartments", "residential", "house", "hotel", "office", "commercial", "retail", "garage", "hut"):
        if tags.get("leisure") != "marina" and tags.get("seamark:type") != "harbour":
            return None
    if tags.get("leisure") in ("park", "nature_reserve", "playground", "pitch", "swimming_pool"):
        return None

    pos = element_pos(el)
    if pos is None:
        return None
    lat, lon, diag_m, bounds = pos
    name = clean_facility_name(pick_best_name(tags))
    if name and NON_MARINA_ALWAYS_RE.search(name):
        return None
    if name and NON_MARINA_POI_RE.search(name):
        # Reject fuel brands, parks, ramps, hotels, lounges, charter offices even if tagged leisure=marina
        if not (tags.get("leisure") == "marina" and diag_m >= 120.0):
            return None
    if name and ANCHORAGE_COVE_NOTE_RE.search(name) and not MARINA_NAME_RE.search(name):
        # Reject German anchorage/buoy cove notes ("Bucht Soline 1", "Insel Vrgada A u. B") mis-tagged leisure=marina
        return None

    leisure = tags.get("leisure", "")
    harbour = tags.get("harbour", "")
    landuse = tags.get("landuse", "")
    seamark = tags.get("seamark:type", "")
    sm_cat = tags.get("seamark:harbour:category", "")
    sm_scf = tags.get("seamark:small_craft_facility:category", "")
    amenity = tags.get("amenity", "")
    club = tags.get("club", "")
    waterway = tags.get("waterway", "")
    dock = tags.get("dock", "")
    sport = tags.get("sport", "")
    access = tags.get("access", "")
    industrial = tags.get("industrial", "")
    man_made = tags.get("man_made", "")

    if man_made == "pier":
        # Handled geometrically by extract_pier_clusters, except explicitly marina-named piers
        if not (name and MARINA_NAME_RE.search(name)):
            return None

    is_explicit_marina = (
        leisure == "marina"
        or harbour in ("marina", "yacht")
        or (seamark == "harbour" and sm_cat in ("marina", "marina_no_facilities", "yacht_harbour"))
    )

    # Hard negative filters (global physical & semantic guards)
    if coast_dist_m > 550.0:
        return None
    # Reject narrow inland urban canal marinas > 900 m from sea/estuary/fairway/major lake/river
    if nav_dist_m > 900.0 and not (seamark == "harbour" and sm_cat in ("marina", "yacht_harbour")):
        return None

    # Always reject commercial/ferry/cruise/military ports even if mis-tagged leisure=marina
    # (e.g. OSM Passenger Port of Piraeus has both leisure=marina AND seamark:harbour:category=ferry)
    if harbour in ("commercial", "military", "ferry", "industrial"):
        return None
    if seamark == "harbour" and sm_cat in ("cargo", "container", "roro", "tanker", "military", "ferry", "passenger"):
        return None
    if name and COMMERCIAL_ONLY_RE.search(name):
        return None

    if not is_explicit_marina:
        if dock in ("drydock", "floating", "graving", "tidal"):
            return None
        if waterway == "boatyard" and not (name and MARINA_NAME_RE.search(name)):
            return None
        if industrial in ("shipyard", "boatyard", "ship_building", "boat_building"):
            return None
        if YARD_ONLY_RE.search(name) and not MARINA_NAME_RE.search(name):
            return None
        if NON_MARINA_POI_RE.search(name) and leisure != "marina" and seamark != "harbour":
            return None

    # Reject pure paddle/rowing/surf clubs (even if mis-tagged leisure=marina as a tiny dock)
    if sport in ("canoe", "kayak", "rowing", "surfing", "windsurfing", "kitesurfing", "swimming", "water_ski"):
        if not (leisure == "marina" and diag_m >= 120.0):
            return None
    if PADDLE_ONLY_RE.search(name) and not MARINA_NAME_RE.search(name):
        return None

    # Reject tiny private residential single-boat docks
    if access in ("private", "no") and diag_m < 45.0 and not name and seamark != "harbour":
        return None

    score = 0.0
    signals = []
    anchor_priority = 0

    if leisure == "marina":
        score = max(score, 4.0)
        signals.append("osm_leisure_marina")
        anchor_priority = max(anchor_priority, 4 if el.get("type") in ("way", "relation") else 3)
        if diag_m >= 75.0:
            score += 0.5
            signals.append("polygon_basin")
        if diag_m >= 180.0:
            score += 0.3
        if tags.get("capacity") or tags.get("website") or tags.get("vhf") or tags.get("fuel"):
            score += 0.4
            signals.append("marina_metadata")

    if seamark == "harbour" and sm_cat in ("marina", "marina_no_facilities", "yacht_harbour"):
        score = max(score, 4.3)
        signals.append(f"seamark_harbour_{sm_cat}")
        anchor_priority = max(anchor_priority, 5)
    elif seamark == "harbour" and sm_cat in ("", "fishing", "unknown", "small") and leisure != "slipway":
        score = max(score, 2.2)
        signals.append("seamark_harbour_gen")
        anchor_priority = max(anchor_priority, 3)

    if harbour in ("marina", "yacht"):
        score = max(score, 3.8)
        signals.append("osm_harbour_marina")
        anchor_priority = max(anchor_priority, 4)
    elif harbour in ("yes", "small", "fishing") or landuse == "harbour":
        score = max(score, 1.9)
        signals.append("osm_harbour_gen")
        anchor_priority = max(anchor_priority, 2)

    if amenity in ("harbourmaster", "harbor_master"):
        score = max(score, 3.0)
        signals.append("harbourmaster")
        anchor_priority = max(anchor_priority, 3)
    elif amenity in ("boat_storage", "boat_rental") and coast_dist_m <= 200.0:
        score = max(score, 1.5)
        signals.append(f"amenity_{amenity}")
        anchor_priority = max(anchor_priority, 2)

    if seamark == "small_craft_facility":
        cats = {c.strip() for c in sm_scf.split(";") if c.strip()}
        if cats & {"visitor_berth", "visitors_berth", "harbourmaster", "nautical_club", "fuel_station", "water_tap", "electricity"}:
            score = max(score, 1.9)
            signals.append("seamark_scf_berth")
            anchor_priority = max(anchor_priority, 2)

    if club in ("sailing", "yacht", "boating", "marine") or (club == "yes" and name and MARINA_NAME_RE.search(name)):
        base_c = 2.5 if club in ("sailing", "yacht") else 2.0
        score = max(score, base_c)
        signals.append(f"club_{club}")
        anchor_priority = max(anchor_priority, 1)

    if waterway == "dock" and dock not in ("drydock", "floating", "graving", "tidal"):
        score = max(score, 1.8)
        signals.append("waterway_dock")
        anchor_priority = max(anchor_priority, 2)
    elif waterway == "fuel":
        score = max(score, 1.4)
        signals.append("marine_fuel")
        anchor_priority = max(anchor_priority, 3)

    if man_made in ("pier", "breakwater") and name and MARINA_NAME_RE.search(name):
        score = max(score, 2.5)
        signals.append("named_marina_pier")
        anchor_priority = max(anchor_priority, 3)

    if name and MARINA_NAME_RE.search(name) and coast_dist_m <= 260.0:
        if score == 0.0:
            score = 2.7
        else:
            score += 0.55
        signals.append("marina_name")

    if not signals:
        return None

    if name:
        score += 0.3

    if coast_dist_m > 280.0:
        score -= 0.7

    return {
        "lat": lat,
        "lon": lon,
        "diag_m": diag_m,
        "bounds": bounds,
        "name": name,
        "score": score,
        "signals": signals,
        "anchor_priority": anchor_priority,
        "coast_dist_m": coast_dist_m,
        "nav_dist_m": nav_dist_m,
        "is_explicit": is_explicit_marina,
        "is_pier_basin": False,
        "osm_ref": f"{el.get('type','n')}/{el.get('id',0)}",
        "tags": tags,
    }


def extract_enc_marinas(enc_doc, coast):
    """Extract official hydrographic S-57 ENC marina & pontoon basin signals when available."""
    if not enc_doc:
        return []
    feats = enc_doc.get("features") or []
    out = []
    pontons = []
    for f in feats:
        layer = f.get("layer", "")
        lat, lon = float(f["lat"]), float(f["lon"])
        props = f.get("props") or {}
        name = (props.get("OBJNAM") or "").strip()
        cd = coast.dist_m(lat, lon)
        nd = coast.nav_dist_m(lat, lon)
        if layer == "HRBFAC":
            cat = props.get("CATHAF", "")
            if any(c in cat for c in ("'5'", '"5"', " 5", "[5")):
                out.append(
                    {
                        "lat": lat, "lon": lon, "diag_m": 100.0,
                        "bounds": (lon, lat, lon, lat), "name": name,
                        "score": 4.4, "signals": ["enc_hrbfac_marina"],
                        "anchor_priority": 5, "coast_dist_m": cd, "nav_dist_m": nd,
                        "is_explicit": True, "is_pier_basin": False,
                        "osm_ref": f"enc/{f.get('cell','')}/HRBFAC", "tags": props,
                    }
                )
        elif layer == "SMCFAC":
            cat = props.get("CATSCF", "")
            # S-57 CATSCF: 1=visitor's berth, 2=nautical club, 26=marina/small-craft facility
            if any(f"'{c}'" in cat for c in ("1", "2", "26")):
                out.append(
                    {
                        "lat": lat, "lon": lon, "diag_m": 60.0,
                        "bounds": (lon, lat, lon, lat), "name": name,
                        "score": 3.85, "signals": ["enc_smcfac_marina"],
                        "anchor_priority": 4, "coast_dist_m": cd, "nav_dist_m": nd,
                        "is_explicit": True, "is_pier_basin": False,
                        "osm_ref": f"enc/{f.get('cell','')}/SMCFAC", "tags": props,
                    }
                )
        elif layer == "PONTON":
            pontons.append((lat, lon, f.get("cell", "")))

    # Cluster official ENC floating pontoons (>= 3 within 130 m -> true charted marina basin)
    if len(pontons) >= 3:
        lat0 = sum(p[0] for p in pontons) / len(pontons)
        cos_lat = math.cos(math.radians(lat0))
        xy = np.array([[p[1] * 111320.0 * cos_lat, p[0] * 110540.0] for p in pontons])
        tree = cKDTree(xy)
        n = len(pontons)
        par = list(range(n))

        def find(a):
            while par[a] != a:
                par[a] = par[par[a]]
                a = par[a]
            return a

        for i, nbrs in enumerate(tree.query_ball_tree(tree, 130.0)):
            for j in nbrs:
                if j > i:
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        par[rb] = ra
        grps = {}
        for i in range(n):
            grps.setdefault(find(i), []).append(pontons[i])
        for g in grps.values():
            if len(g) < 3:
                continue
            clat = sum(p[0] for p in g) / len(g)
            clon = sum(p[1] for p in g) / len(g)
            cd = coast.dist_m(clat, clon)
            nd = coast.nav_dist_m(clat, clon)
            if cd > 450.0 or nd > 600.0:
                continue
            out.append(
                {
                    "lat": clat, "lon": clon, "diag_m": 120.0,
                    "bounds": (min(p[1] for p in g), min(p[0] for p in g), max(p[1] for p in g), max(p[0] for p in g)),
                    "name": "", "score": 3.8, "signals": ["enc_ponton_basin"],
                    "anchor_priority": 4, "coast_dist_m": cd,
                    "nav_dist_m": nd,
                    "is_explicit": True, "is_pier_basin": True,
                    "osm_ref": f"enc/{g[0][2]}/PONTON", "tags": {"pontons": len(g)},
                }
            )
    return out


def extract_breakwater_harbours(elements, piers, coast, is_commercial=None):
    """Detect breakwater-enclosed town harbours & fishing/yacht basins even when OSM
    lacks `leisure=marina` or `harbour=*` tags (e.g. Greek/Mediterranean town quays
    like Oreoi, Methana, Sutivan).

    Three strictly corroborated global physical signatures (never lone beach groynes,
    straight cargo piers, or commercial/naval ports):
      1. Breakwater (55..450 m) + red/green `seamark:type=light_minor` harbour entrance light (<= 165 m)
         corroborated by >= 1 inner pier (>= 15 m).
      2. Non-rock-riprap breakwater (65..450 m) + enclosed concrete/polygon piers (>= 2 `area=yes`
         piers >= 25 m, total >= 80 m within 165 m).
      3. Red/green `seamark:type=light_minor` whose `seamark:information` explicitly marks a
         marina/harbour entrance.
    Strictly rejects commercial/cargo/military/naval/industrial ports, barge mooring dolphins,
    and major multi-terminal ferry ports.
    """
    if is_commercial is None:
        is_commercial = build_commercial_filter(elements)
    lights = []
    breakwaters = []

    for el in elements:
        tg = el.get("tags") or {}
        if not tg:
            continue
        pos = element_pos(el)
        if pos is None:
            continue
        lat, lon, diag_m, bounds = pos

        if tg.get("seamark:type") == "light_minor":
            col = (tg.get("seamark:light:colour") or "").lower()
            info = tg.get("seamark:information") or ""
            if ("red" in col or "green" in col) and not INDUSTRIAL_LIGHT_INFO_RE.search(info):
                nm = clean_facility_name(pick_best_name(tg))
                if nm and (COMMERCIAL_ONLY_RE.search(nm) or NON_MARINA_POI_RE.search(nm)):
                    nm = ""
                lights.append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "colour": "red" if "red" in col else "green",
                        "name": nm,
                        "info": info,
                        "marina_info": bool(MARINA_LIGHT_INFO_RE.search(info)),
                        "osm_ref": f"{el.get('type','n')}/{el.get('id',0)}",
                    }
                )

        if tg.get("man_made") == "breakwater":
            if tg.get("groyne") or tg.get("bridge") or tg.get("barrier"):
                continue
            if not (55.0 <= diag_m <= 450.0):
                continue
            cd = coast.dist_m(lat, lon)
            nd = coast.nav_dist_m(lat, lon)
            if cd > 220.0 or nd > 450.0:
                continue
            breakwaters.append(
                {
                    "lat": lat,
                    "lon": lon,
                    "diag_m": diag_m,
                    "bounds": bounds,
                    "is_rock": (tg.get("material") or "").lower() in ("rock", "stone", "rubble", "boulders"),
                    "name": clean_facility_name(pick_best_name(tg)),
                    "coast_dist_m": cd,
                    "nav_dist_m": nd,
                    "osm_ref": f"{el.get('type','w')}/{el.get('id',0)}",
                }
            )

    out = []
    # Path 1 & 2: Breakwater + entrance light (corroborated) OR Breakwater + enclosed concrete piers
    for bw in breakwaters:
        if is_commercial(bw["lat"], bw["lon"]):
            continue
        near_lights = [l for l in lights if hav_m(bw["lat"], bw["lon"], l["lat"], l["lon"]) <= 165.0]
        near_piers_all = [
            p for p in piers
            if p["diag_m"] >= 15.0
            and not PLEASURE_PIER_RE.search(p["name"] or "")
            and hav_m(bw["lat"], bw["lon"], p["lat"], p["lon"]) <= 165.0
        ]
        area_piers = [p for p in near_piers_all if p["area"] and p["diag_m"] >= 25.0]
        area_pier_len = sum(p["diag_m"] for p in area_piers)
        # Require >= 1 actual inner pier (>= 15 m) so open MPA rocky coves with stub groynes
        # (e.g. Porticciolo / Tavolara) never trigger without inner berthing piers.
        has_light_basin = bool(near_lights) and bool(near_piers_all)
        has_concrete_basin = (not bw["is_rock"]) and bw["diag_m"] >= 65.0 and len(area_piers) >= 2 and area_pier_len >= 80.0
        if not (has_light_basin or has_concrete_basin):
            continue

        # Place representative pin INSIDE the sheltered harbour basin (weight inner piers 2x
        # over the outer breakwater/entrance light so pins don't sit on outer breakwater tips!)
        pts_lat = [bw["lat"]]
        pts_lon = [bw["lon"]]
        for p in (area_piers or near_piers_all)[:4]:
            pts_lat.extend([p["lat"], p["lat"]])
            pts_lon.extend([p["lon"], p["lon"]])
        clat = sum(pts_lat) / len(pts_lat)
        clon = sum(pts_lon) / len(pts_lon)

        sigs = ["breakwater_harbour_basin"]
        if has_light_basin:
            sigs.append("harbour_entrance_light")
        if has_concrete_basin or len(near_piers_all) >= 2:
            sigs.append("pier_cluster")

        cand_name = ""
        for l in near_lights:
            if is_usable_facility_name(l["name"]):
                cand_name = l["name"]
                break
        if not cand_name and is_usable_facility_name(bw["name"]):
            cand_name = bw["name"]

        out.append(
            {
                "lat": clat,
                "lon": clon,
                "diag_m": bw["diag_m"],
                "bounds": bw["bounds"],
                "name": cand_name,
                "score": 3.85 if has_light_basin else 3.65,
                "signals": sigs,
                "anchor_priority": 4,
                "coast_dist_m": coast.dist_m(clat, clon),
                "nav_dist_m": coast.nav_dist_m(clat, clon),
                "is_explicit": True,
                "is_pier_basin": False,
                "is_town_harbour": True,
                "osm_ref": bw["osm_ref"],
                "tags": {"breakwater_m": round(bw["diag_m"], 1)},
            }
        )

    # Path 3: Official charted red/green entrance light whose `seamark:information` explicitly
    # identifies a marina / yacht harbour entrance (e.g. NGA Pub. 113 "mark marina entrance").
    slipways = []
    for el in elements:
        tg = el.get("tags") or {}
        if tg.get("leisure") == "slipway":
            pos = element_pos(el)
            if pos:
                slipways.append((pos[0], pos[1]))

    for l in lights:
        if not l["marina_info"]:
            continue
        if is_commercial(l["lat"], l["lon"]):
            continue
        if any(hav_m(l["lat"], l["lon"], h["lat"], h["lon"]) <= 240.0 for h in out):
            continue
        cd = coast.dist_m(l["lat"], l["lon"])
        nd = coast.nav_dist_m(l["lat"], l["lon"])
        if cd > 220.0 or nd > 450.0:
            continue
        area_moles = [
            p for p in piers
            if p["area"] and p["diag_m"] >= 50.0
            and not PLEASURE_PIER_RE.search(p["name"] or "")
            and hav_m(l["lat"], l["lon"], p["lat"], p["lon"]) <= max(200.0, p["diag_m"] * 1.15)
        ]
        near_slips = [s for s in slipways if hav_m(l["lat"], l["lon"], s[0], s[1]) <= 460.0]
        if area_moles:
            mole = max(area_moles, key=lambda p: p["diag_m"])
            clat = 0.5 * (l["lat"] + mole["lat"])
            clon = 0.5 * (l["lon"] + mole["lon"])
            diag = mole["diag_m"]
            bnds = mole["bounds"]
        elif near_slips:
            # Pull pin inward from outer headland entrance light into the sheltered inner basin (e.g. Methana)
            sl = min(near_slips, key=lambda s: hav_m(l["lat"], l["lon"], s[0], s[1]))
            clat, clon = sl[0], sl[1]
            diag = 100.0
            bnds = (clon, clat, clon, clat)
        else:
            clat, clon = l["lat"], l["lon"]
            diag = 80.0
            bnds = (clon, clat, clon, clat)
        out.append(
            {
                "lat": clat,
                "lon": clon,
                "diag_m": diag,
                "bounds": bnds,
                "name": l["name"] if is_usable_facility_name(l["name"]) else "",
                "score": 3.85,
                "signals": ["harbour_entrance_light", "breakwater_harbour_basin"],
                "anchor_priority": 4,
                "coast_dist_m": coast.dist_m(clat, clon),
                "nav_dist_m": coast.nav_dist_m(clat, clon),
                "is_explicit": True,
                "is_pier_basin": False,
                "is_town_harbour": True,
                "osm_ref": l["osm_ref"],
                "tags": {"light_marina_info": True},
            }
        )
    return out


def discover_marinas_region(fac_doc, coast_doc, region="", min_score=3.4, enc_doc=None, places_doc=None):
    coast = CoastProximity(coast_doc)
    namer = SpatialNamer(fac_doc, places_doc)
    elements = fac_doc.get("elements", [])
    is_commercial = build_commercial_filter(elements)
    pier_idx, piers, pier_basins = extract_pier_clusters(elements, coast, is_commercial=is_commercial)

    items = (
        list(pier_basins)
        + extract_breakwater_harbours(elements, piers, coast, is_commercial=is_commercial)
        + extract_enc_marinas(enc_doc, coast)
    )
    for el in elements:
        pos = element_pos(el)
        if pos is None:
            continue
        cd = coast.dist_m(pos[0], pos[1])
        nd = coast.nav_dist_m(pos[0], pos[1])
        cand = score_marina_element(el, cd, nd)
        if cand is not None:
            # Corroborate waterfront clubs/named marinas with nearby pier geometry!
            if pier_idx is not None and not cand["is_explicit"]:
                ptree, cos_lat = pier_idx
                nbrs = ptree.query_ball_point([cand["lon"] * 111320.0 * cos_lat, cand["lat"] * 110540.0], 180.0)
                if len(nbrs) >= 2:
                    cand["signals"].append("nearby_piers")
                    cand["score"] += 0.9 if len(nbrs) >= 4 else 0.55
                    # Snap inland clubhouse pin toward the water-side pier centroid!
                    if cand["anchor_priority"] <= 2:
                        plat = sum(piers[k]["lat"] for k in nbrs) / len(nbrs)
                        plon = sum(piers[k]["lon"] for k in nbrs) / len(nbrs)
                        cand["lat"], cand["lon"] = plat, plon
                        cand["anchor_priority"] = 3
            items.append(cand)

    clusters = cluster_candidates(items, merge_m=155.0, same_name_m=360.0)
    out = []
    for grp in clusters:
        all_sigs = set()
        for it in grp:
            all_sigs.update(it["signals"])
        best_single = max(it["score"] for it in grp)
        has_explicit = any(it["is_explicit"] for it in grp)
        has_seamark_marina = bool(
            all_sigs & {"seamark_harbour_marina", "seamark_harbour_marina_no_facilities", "seamark_harbour_yacht_harbour"}
        )
        has_pier_basin = any(it.get("is_pier_basin") for it in grp)

        # Count orthogonal evidence families (treating OSM leisure, Seamark harbour, Pier geometry,
        # Harbourmaster/SCF, Sailing Club, and Marina Naming as distinct layers)
        fams = 0
        if "osm_leisure_marina" in all_sigs or "osm_harbour_marina" in all_sigs:
            fams += 1
        if has_seamark_marina or "seamark_harbour_gen" in all_sigs:
            fams += 1
        if all_sigs & {"pier_basin_dense", "pier_cluster", "nearby_piers", "named_marina_pier", "breakwater_harbour_basin"}:
            fams += 1
        if "harbour_entrance_light" in all_sigs:
            fams += 1
        if all_sigs & {"harbourmaster", "seamark_scf_berth", "marine_fuel", "amenity_boat_storage", "amenity_boat_rental"}:
            fams += 1
        if all_sigs & {"club_sailing", "club_yacht", "club_boating", "club_marine", "club_yes"}:
            fams += 1
        if "marina_name" in all_sigs:
            fams += 1

        total_score = best_single + 0.55 * max(0, fams - 1)
        # Require either explicit marina tag, strong dense pier basin, or >= 2 corroborating families
        if not has_explicit and not ("pier_basin_dense" in all_sigs) and fams < 2:
            continue
        if total_score < min_score:
            continue

        # Require real basin/pier/seamark corroboration for bare single-node `osm_leisure_marina`
        # (eliminates empty Croatian anchorage coves mis-tagged as a lone leisure=marina node!)
        named = [x for x in grp if x["name"]]
        max_diag = max(x["diag_m"] for x in grp)
        has_infra = bool(all_sigs & {"pier_basin_dense", "pier_cluster", "nearby_piers", "harbourmaster", "marina_metadata", "seamark_scf_berth", "marine_fuel", "amenity_boat_storage", "enc_hrbfac_marina", "enc_smcfac_marina", "enc_ponton_basin", "breakwater_harbour_basin", "harbour_entrance_light", "seamark_harbour_marina", "seamark_harbour_marina_no_facilities", "seamark_harbour_yacht_harbour"})
        if all_sigs <= {"osm_leisure_marina"} and max_diag < 45.0:
            continue
        if not named and max_diag < 90.0 and not has_infra:
            continue

        # Pick best water-side representative pin (seamark harbour > marina polygon / pier basin > piers > club)
        rep = sorted(
            grp,
            key=lambda x: (-x["anchor_priority"], x["coast_dist_m"] > 100.0, -x["score"], -x["diag_m"]),
        )[0]

        is_town_harbour = any(x.get("is_town_harbour") for x in grp) and "osm_leisure_marina" not in all_sigs
        usable_named = [x for x in grp if is_usable_facility_name(x["name"])]
        if usable_named:
            best_name = sorted(
                usable_named,
                key=lambda x: (
                    not x["is_explicit"],
                    not bool(MARINA_NAME_RE.search(x["name"])),
                    -x["score"],
                    len(x["name"]),
                ),
            )[0]["name"]
            name_source = "direct"
        else:
            best_name, name_source = namer.resolve(rep["lat"], rep["lon"], "harbour" if is_town_harbour else "marina")
        if NON_MARINA_ALWAYS_RE.search(best_name) or COMMERCIAL_ONLY_RE.search(best_name):
            continue

        out.append(
            {
                "lat": rep["lat"],
                "lon": rep["lon"],
                "name": best_name,
                "name_source": name_source,
                "score": total_score,
                "signals": sorted(all_sigs),
                "coast_dist_m": min(x["coast_dist_m"] for x in grp),
                "osm_refs": [x["osm_ref"] for x in grp],
                "region": region,
                "_bw_only": is_town_harbour and not has_seamark_marina and "osm_harbour_marina" not in all_sigs,
                "_max_diag": max_diag,
            }
        )

    # 1. Drop breakwater-only hits that are simply the outer breakwater/entrance light (<= 520 m
    #    or within 1.1x marina diagonal) of an already-discovered marina (e.g. Limin Zeas -> Zea Marina,
    #    Yarmouth Pier -> Yarmouth Harbour).
    regular = [r for r in out if not r["_bw_only"]]
    kept = []
    for r in out:
        if r["_bw_only"] and any(
            hav_m(r["lat"], r["lon"], m["lat"], m["lon"]) <= max(520.0, min(850.0, m["_max_diag"] * 1.1))
            for m in regular
        ):
            continue
        kept.append(r)

    # 2. Post-naming deduplication: merge same-name / parent_facility duplicates within 480 m,
    #    and absorb synthetic-named secondary clusters within 260 m of a direct-named marina.
    from open_anchorages.facility_common import norm_tokens
    kept.sort(key=lambda r: (r["name_source"] != "direct", -r["score"], -r["_max_diag"]))
    final = []
    for r in kept:
        rtoks = norm_tokens(r["name"])
        merged = False
        for m in final:
            d = hav_m(r["lat"], r["lon"], m["lat"], m["lon"])
            mtoks = norm_tokens(m["name"])
            same_nm = bool(rtoks and mtoks and (rtoks == mtoks or r["name"].lower() == m["name"].lower()))
            synth_near_direct = (
                r["name_source"] != "direct"
                and m["name_source"] == "direct"
                and d <= (220.0 if r["_max_diag"] < 10.0 else 150.0)
            )
            synth_pair = (r["name_source"] != "direct" and m["name_source"] != "direct" and d <= 220.0)
            if (same_nm and d <= 480.0) or synth_near_direct or synth_pair:
                m["signals"] = sorted(set(m["signals"]) | set(r["signals"]))
                merged = True
                break
        if not merged:
            r.pop("_bw_only", None)
            r.pop("_max_diag", None)
            final.append(r)
    return final
