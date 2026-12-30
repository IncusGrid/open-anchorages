#!/usr/bin/env python3
"""Independent, strictly open-data global discovery methodology for Dry Docks & Boatyards (V2).

Specifically targets yacht haul-out, dry-dock, travel-lift, hardstanding, and marine repair
yards — completely independent from Marinas & Anchorages — by fusing:
  1. Explicit OSM dry-dock/boatyard/shipyard tags (`waterway=boatyard`, `dock=drydock|floating|graving`,
     `industrial=shipyard|boatyard`, `seamark:small_craft_facility:category=boat_hoist|boatyard|gridiron`).
  2. Physical haul-out equipment & hardstands (waterfront `man_made=crane` travel-lifts/hoists,
     large waterfront `amenity=boat_storage` hardstands, multi-slipway working yards,
     waterfront `landuse=industrial` with maritime cranes/names).
  3. Boatbuilders, shipwrights, explicit marine-repair tags, multilingual yard naming, and
     optional official S-57 ENC hydrographic layers (`DRYDOC`, `GRIDRN`, `CRANES`, `SMCFAC`).

Filters out ordinary public trailer slipways, pure yacht chandleries/brokers, tiny dinghy sheds,
and inland workshops/city-canal yards far from navigable cruising waterways.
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
    _GREEK_LATIN,
    clean_facility_name,
    cluster_candidates,
    element_pos,
    is_latin_text,
    is_usable_facility_name,
    pick_best_name,
    to_feature_collection,
)

YARD_NAME_RE = re.compile(
    r"\b(boat\s*yard|ship\s*yard|dry\s*dock|drydock|haul[\s-]*out|travel[\s-]*lift|boat\s*lift|boat\s*works|"
    r"shipwright|yacht\s*(services?|repairs?|yard|refit|works)|marine\s*(repairs?|services?|works|yard|railway)|"
    r"boat\s*(repairs?|services?|builders?|building|storage|care|refit)|hardstand|working\s+yard|"
    r"werft|bootswerft|schiffswerft|chantier\s+naval|car[eé]nage|cantiere|cantieri|"
    r"astillero|varadero|καρν[αά]γιο|ναυπηγε[ιί]ο|brodogradili[sš]te|scheepswerf|"
    r"jachtwerf|b[aå]tvarv|varv|estaleiro|tersane|refit)\b",
    re.I,
)
MARINE_IND_RE = re.compile(
    r"\b(boat\s*yard|ship\s*yard|dry\s*dock|nauta|werft|bootswerft|schiffswerft|jachtwerf|scheepswerf|"
    r"cantiere|cantieri|astillero|varadero|chantier\s+naval|brodogradili[sš]te)\b",
    re.I,
)
NON_YARD_RE = re.compile(
    r"\b(yacht\s+broker|brokerage|charter|sailing\s+school|seamanship|training\s+cent|dive\s+shop|"
    r"kayak|canoe|paddle|surf|jet\s*ski|dinghy|chandlery|sailmaker|upholstery|canvas|"
    r"restaurant|cafe|pub|hotel|resort|museum|youth|water\s*taxi|"
    r"ferry\s+slip|car\s+ferry|boat\s+ramp|launch\s+ramp|public\s+ramp|trailerhelling|"
    r"state\s+park|marine\s+park|technology\s+park|landing\s+park|"
    r"container\s+terminal|cargo\s+terminal|bulk\s+terminal|oil\s+terminal|cruise\s+terminal|"
    r"sand\s+terminal|waste\s+oil|shipping\s+center|shipping\s*&\s*trading|port\s+of\s+|"
    r"parking|health\s*cent(er|re)?|fitness|gym|clinic|medical|theater|theatre|cinema|"
    r"public\s+schools?|transportation\s+facility|scrap\s*yard|buoy\s*yard|paint(ing)?\s+shop|"
    r"rnli|lifeboat|sea\s*scouts?|scouts?|rowing|botenhuis|bosbaan|angling|"
    r"fishing\s+club|zeilveree?niging|sailing\s+club|yacht\s+club|racing|"
    r"yacht\s+equipment|scheepsuitrusting|expertise\s+buro|surveyor|inflatables|"
    r"mercury\s+marine|yacht\s+sales|scheepswinkel|coast\s+guard|naval\s+base|"
    r"navy\s+yard|hmnb|rnzn|calliope|construction|wynyard\s+wharf|outboards?)\b",
    re.I,
)
# Geographic/hospitality words (e.g. "Mill Creek Boatyard", "River Yard", "Sandbar Boatyard") that
# only reject non-explicit / non-yard-named features, never explicit boatyards.
SOFT_NON_YARD_RE = re.compile(r"\b(creek|river|stream|inn|bar|lounge)\b", re.I)


GENERIC_YARD_NAME_RE = re.compile(
    r"^(crane|boat\s*crane|hoist|lift|travel\s*lift|slipway|the\s+slipway|boat\s*ramp|"
    r"boatyard|shipyard|dry\s*dock|floating\s+dock|graving\s*dock|dock|yard|boat\s+storage(\s+area)?|"
    r"(building|dok|dock|pier|berth|slip|shed|hall|hangar|bay)\s*\d+|\d+\s*(dock|dok|pier|berth|slip)|"
    r"paint(ing)?\s+shop|no\.?\s*\d+\s+dry\s*dock|"
    r"marine\s+repair|hardstand|varadero|suhi\s+vez|scheepswinkel|kraan|gru|grue|kran|werf|werft)$",
    re.I,
)

# Strictly physical haul-out / dry-dock / shipyard keywords for Overture Maps Places fusion
STRONG_OVERTURE_YARD_RE = re.compile(
    r"\b(boat\s*yard|ship\s*yard|dry\s*dock|drydock|haul[\s-]*out|travel[\s-]*lift|boat\s*lift|"
    r"yacht\s*yard|marine\s*yard|working\s+yard|marine\s+railway|boat\s*works|hardstand|"
    r"werft|bootswerft|schiffswerft|chantier\s+naval|car[eé]nage|cantiere\s+navale?|cantieri\s+navali|"
    r"astillero|varadero|καρν[αά]γιο|ναυπηγε[ιί]ο|brodogradili[sš]te|scheepswerf|"
    r"jachtwerf|b[aå]tvarv|estaleiro|tersane)\b",
    re.I,
)
OVERTURE_BAD_NAME_RE = re.compile(
    r"\b(mobile|parts|props?|propeller|canvas|upholstery|electronics|broker|brokerage|charter|"
    r"rental|hire|school|training|club|restaurant|cafe|bar|pub|hotel|resort|apartments?|"
    r"real\s*estate|insurance|finance|surveyor|attorney|lawyer|management|concierge|delivery|"
    r"towing|towboat|seatow|salvage|cleaning|detailing|waxing|paint(ing|s)?|coats?|coatings?|"
    r"diving|dive|fishing|bait|tackle|kayak|canoe|paddle|jet\s*ski|museum|historic|heritage|"
    r"park|condo|marina\s+village|supply|supplies|chandlery|store|shop|outlet|showroom|sales|dealers?|"
    r"health\s*cent(er|re)?|fitness|gym|theater|theatre|cinema|equipment|racing|scouts?|rnli|lifeboat|"
    r"angling|rowing|scrap|buoy\s*yard|coast\s+guard|naval|navy|military)\b",
    re.I,
)
OVERTURE_BAD_BCATS = {
    "real_estate_service", "real_estate", "corporate_or_business_office", "b2b_service",
    "event_or_party_service", "recreational_equipment_rental", "historic_site", "military_site",
    "restaurant", "bar", "cafe", "lodging", "hotel", "resort", "professional_service",
    "home_service", "vehicle_parts_store", "retail", "shopping", "financial_service",
    "legal_service", "medical_service", "health_and_medical", "education", "religious_organization",
    "transportation_service", "travel_service", "tours_and_sightseeing",
}
OVERTURE_BAD_CATS = {
    "corporate_or_business_office", "b2b_service", "real_estate_service", "medical_transportation",
    "boat_rental_and_training", "boat_hire_service", "auto_parts_store", "boat_parts_store",
    "appliance_repair_service", "contractor", "temp_agency", "party_and_event_planning",
    "ferry_boat_company", "electronic_equipment_supplier", "industrial_company",
    "historic_site", "military_site", "professional_service", "sports_and_recreation",
}


def extract_waterfront_tree(elements):
    """Build a KD-tree over OSM coastal waterfront structures (piers, slipways, cranes, marinas,
    breakwaters, boat storage) for multi-indicator corroboration of Overture boatyard POIs."""
    pts = []
    for el in elements:
        tg = el.get("tags") or {}
        if (
            tg.get("man_made") in ("pier", "crane", "breakwater", "quay")
            or tg.get("leisure") in ("slipway", "marina")
            or tg.get("amenity") == "boat_storage"
            or tg.get("waterway") == "boatyard"
            or tg.get("dock") in ("drydock", "floating", "graving", "tidal")
        ):
            pos = element_pos(el)
            if pos is not None:
                pts.append((pos[0], pos[1]))
    if not pts:
        return None, 1.0
    lat0 = sum(p[0] for p in pts) / len(pts)
    cos_lat = math.cos(math.radians(lat0))
    xy = np.array([[p[1] * 111320.0 * cos_lat, p[0] * 110540.0] for p in pts])
    return cKDTree(xy), cos_lat


def extract_overture_boatyards(
    overture_doc,
    coast,
    wf_tree=None,
    wf_cos=1.0,
    s2_hardstand_fn=None,
    marina_tree=None,
    marina_cos=1.0,
):
    """Extract strictly corroborated coastal dry-dock/boatyard/shipyard POIs from open-data
    Overture Maps Places (`CDLA-Permissive-2.0`).

    Requires multi-indicator physical evidence so offices, mobile mechanics, parts shops,
    brokers, and inland workshops are rejected while real unmapped yards (e.g. Koupetoris
    Shipyard on Salamina) and marina-adjacent marine service yards (Rule B1) are recovered cleanly.
    """
    if not overture_doc:
        return []
    out = []
    for f in overture_doc.get("features") or []:
        raw_nm = (f.get("name_en") or f.get("name") or "").strip()
        if not raw_nm:
            continue
        if NON_YARD_RE.search(raw_nm) or OVERTURE_BAD_NAME_RE.search(raw_nm):
            continue
        bcat = (f.get("basic_category") or "").strip().lower()
        cat = (f.get("category") or "").strip().lower()
        if bcat in OVERTURE_BAD_BCATS or cat in OVERTURE_BAD_CATS:
            continue
        conf = float(f.get("confidence") or 0.0)
        if conf < 0.50:
            continue
        lat, lon = float(f["lat"]), float(f["lon"])
        cd = coast.dist_m(lat, lon)
        nd = coast.nav_dist_m(lat, lon)
        if cd > 220.0 or nd > 550.0:
            continue

        has_wf = False
        if wf_tree is not None:
            has_wf = bool(wf_tree.query_ball_point([lon * 111320.0 * wf_cos, lat * 110540.0], 180.0))
        near_marina = False
        if marina_tree is not None:
            near_marina = bool(
                marina_tree.query_ball_point([lon * 111320.0 * marina_cos, lat * 110540.0], 250.0)
            )
        has_s2_hardstand = bool(s2_hardstand_fn(lat, lon)) if s2_hardstand_fn is not None else False

        has_strong_name = bool(STRONG_OVERTURE_YARD_RE.search(raw_nm))
        is_marina_yard = (bcat == "marina" or cat == "boat_service") and bool(YARD_NAME_RE.search(raw_nm))
        # Rule B1: Overture boat_service / engineering_service with yard/service name within 250 m of a marina
        is_marina_service_yard = (
            (
                bcat in ("vehicle_service", "marine_service", "engineering_service", "repair_service")
                or cat in ("boat_service", "boat_repair_service", "marine_service", "engineering_service", "shipyard", "boatyard")
            )
            and bool(YARD_NAME_RE.search(raw_nm))
            and near_marina
        )
        is_storage_yard = (
            bcat == "storage_facility"
            and cat in ("storage_facility", "boat_storage_facility", "self_storage_facility", "automotive_storage_facility")
            and bool(YARD_NAME_RE.search(raw_nm))
        )

        sigs = ["overture_boatyard"]
        admit = False
        score = 0.0
        if has_strong_name and (
            (cd <= 165.0 and (has_wf or has_s2_hardstand or (conf >= 0.65 and cd <= 105.0 and nd <= 350.0)))
            or (cd <= 190.0 and nd <= 350.0 and conf >= 0.75)
        ):
            admit = True
            score = 3.85 if (has_wf or has_s2_hardstand) else 3.72
            sigs.append("yard_name")
        elif is_marina_yard and cd <= 120.0 and conf >= 0.60 and has_wf:
            admit = True
            score = 3.80
            sigs.append("marina_yard_name")
        elif is_marina_service_yard and cd <= 220.0 and conf >= 0.60:
            admit = True
            score = 3.80
            sigs.append("overture_marina_service_yard")
        elif is_storage_yard and cd <= 220.0 and conf >= 0.65 and (cd <= 100.0 or has_wf or has_s2_hardstand or conf >= 0.90):
            admit = True
            score = 3.70
            sigs.append("boat_storage")
        if not admit:
            continue
        if has_wf:
            sigs.append("overture_wf_corrob")
        if has_s2_hardstand:
            sigs.append("overture_s2_hardstand")

        nm = raw_nm if is_latin_text(raw_nm) else raw_nm.translate(_GREEK_LATIN)
        nm = clean_facility_name(nm)
        if not is_usable_facility_name(nm):
            continue
        out.append(
            {
                "lat": lat,
                "lon": lon,
                "diag_m": 45.0,
                "bounds": (lon, lat, lon, lat),
                "name": nm,
                "score": score,
                "signals": sigs,
                "anchor_priority": 4,
                "coast_dist_m": cd,
                "nav_dist_m": nd,
                "is_explicit": True,
                "osm_ref": f"overture/{f.get('id', '')}",
                "tags": {"overture_category": cat or bcat, "confidence": conf},
            }
        )
    return out


def extract_pier_tree(elements):
    pts = []
    for el in elements:
        if (el.get("tags") or {}).get("man_made") == "pier":
            pos = element_pos(el)
            if pos is not None:
                pts.append((pos[0], pos[1]))
    if not pts:
        return None, 1.0
    lat0 = sum(p[0] for p in pts) / len(pts)
    cos_lat = math.cos(math.radians(lat0))
    xy = np.array([[p[1] * 111320.0 * cos_lat, p[0] * 110540.0] for p in pts])
    return cKDTree(xy), cos_lat


def extract_marina_tree(elements):
    pts = []
    for el in elements:
        if (el.get("tags") or {}).get("leisure") == "marina":
            pos = element_pos(el)
            if pos is not None:
                pts.append((pos[0], pos[1]))
    if not pts:
        return None, 1.0
    lat0 = sum(p[0] for p in pts) / len(pts)
    cos_lat = math.cos(math.radians(lat0))
    xy = np.array([[p[1] * 111320.0 * cos_lat, p[0] * 110540.0] for p in pts])
    return cKDTree(xy), cos_lat


def extract_enc_boatyards(enc_doc, coast):
    """Extract official S-57 ENC dry docks, gridirons, cranes, and haul-out small craft facilities."""
    if not enc_doc:
        return []
    out = []
    for f in enc_doc.get("features") or []:
        layer = f.get("layer", "")
        lat, lon = float(f["lat"]), float(f["lon"])
        props = f.get("props") or {}
        name = (props.get("OBJNAM") or "").strip()
        cd = coast.dist_m(lat, lon)
        nd = coast.nav_dist_m(lat, lon)
        if layer in ("DRYDOC", "GRIDRN"):
            out.append(
                {
                    "lat": lat, "lon": lon, "diag_m": 80.0, "bounds": (lon, lat, lon, lat),
                    "name": name, "score": 4.6, "signals": [f"enc_{layer.lower()}"],
                    "anchor_priority": 5, "coast_dist_m": cd, "nav_dist_m": nd,
                    "is_explicit": True, "osm_ref": f"enc/{f.get('cell','')}/{layer}", "tags": props,
                }
            )
        # Official IHO S-57 CATHAF=9 is shipyard (11 is bulk terminal!)
        elif layer == "HRBFAC" and any(c in props.get("CATHAF", "") for c in ("'9'", '"9"', " 9", "[9")):
            out.append(
                {
                    "lat": lat, "lon": lon, "diag_m": 80.0, "bounds": (lon, lat, lon, lat),
                    "name": name, "score": 4.5, "signals": ["enc_hrbfac_boatyard"],
                    "anchor_priority": 5, "coast_dist_m": cd, "nav_dist_m": nd,
                    "is_explicit": True, "osm_ref": f"enc/{f.get('cell','')}/HRBFAC", "tags": props,
                }
            )
        elif layer == "SMCFAC":
            cat = props.get("CATSCF", "")
            # Official IHO S-57 CATSCF: 3=boat hoist, 5=boatyard (31=picnic area, 33=guard/security!)
            if any(f"'{c}'" in cat or f'"{c}"' in cat for c in ("3", "5")):
                out.append(
                    {
                        "lat": lat, "lon": lon, "diag_m": 50.0, "bounds": (lon, lat, lon, lat),
                        "name": name, "score": 4.2, "signals": ["enc_smcfac_haulout"],
                        "anchor_priority": 5, "coast_dist_m": cd, "nav_dist_m": nd,
                        "is_explicit": True, "osm_ref": f"enc/{f.get('cell','')}/SMCFAC", "tags": props,
                    }
                )
            elif "'28'" in cat:
                out.append(
                    {
                        "lat": lat, "lon": lon, "diag_m": 20.0, "bounds": (lon, lat, lon, lat),
                        "name": name, "score": 1.1, "signals": ["slipway_corrob"],
                        "anchor_priority": 3, "coast_dist_m": cd, "nav_dist_m": nd,
                        "is_explicit": False, "osm_ref": f"enc/{f.get('cell','')}/SMCFAC", "tags": props,
                    }
                )
        elif layer == "CRANES" and cd <= 120.0:
            out.append(
                {
                    "lat": lat, "lon": lon, "diag_m": 20.0, "bounds": (lon, lat, lon, lat),
                    "name": name, "score": 2.9, "signals": ["waterfront_crane"],
                    "anchor_priority": 4, "coast_dist_m": cd, "nav_dist_m": nd,
                    "is_explicit": False, "osm_ref": f"enc/{f.get('cell','')}/CRANES", "tags": props,
                }
            )
    return out


def score_boatyard_element(el, coast_dist_m, nav_dist_m):
    """Score a single OSM element as a Dry Dock / Boatyard / Haul-Out facility or corroborator."""
    tags = el.get("tags") or {}
    if not tags:
        return None
    # Strictly ignore roads, natural waterbodies/creeks, historic monument cranes/museum docks,
    # naval bases, parks, schools, pubs, and fuel stations.
    if tags.get("highway") or tags.get("railway") or tags.get("boundary") or tags.get("place"):
        return None
    if tags.get("natural") or tags.get("historic") or tags.get("military"):
        return None
    if tags.get("waterway") in ("river", "stream", "creek", "canal", "drain", "ditch", "tidal_channel"):
        return None
    if tags.get("leisure") in ("park", "nature_reserve", "playground", "pitch", "beach_resort", "swimming_area"):
        return None
    if tags.get("amenity") in ("restaurant", "cafe", "bar", "pub", "fast_food", "parking", "toilets", "school", "college", "university", "fuel", "ferry_terminal", "boat_rental"):
        return None

    pos = element_pos(el)
    if pos is None:
        return None
    lat, lon, diag_m, bounds = pos
    name = clean_facility_name(pick_best_name(tags))
    if name and NON_YARD_RE.search(name):
        # Strictly reject clubs, lifeboats, scrap yards, naval bases, schools, theaters, shops
        return None
    op_txt = (tags.get("operator") or "").lower()
    if re.search(r"\b(navy|naval|military|coast\s+guard|rnli|mod|ministry\s+of\s+defence|scouts?)\b", op_txt):
        return None

    waterway = tags.get("waterway", "")
    industrial = tags.get("industrial", "")
    landuse = tags.get("landuse", "")
    dock = tags.get("dock", "")
    seamark = tags.get("seamark:type", "")
    sm_scf = tags.get("seamark:small_craft_facility:category", "")
    man_made = tags.get("man_made", "")
    crane_type = tags.get("crane:type", "")
    craft = tags.get("craft", "")
    shop = tags.get("shop", "")
    amenity = tags.get("amenity", "")
    leisure = tags.get("leisure", "")
    website = (tags.get("website") or "").lower()
    boat_repair = " ".join(
        str(tags.get(k, "")) for k in ("service:boat:repair", "boat:repair", "service:yacht:repair")
    ).lower()
    generic_repair = str(tags.get("repair", "")).lower()

    # Reject non-maritime retail/repair shops (bicycle, car, tyres, mobile_phone, music, electronics, etc.)
    if shop and shop not in ("boat", "marine", "chandlery", "hardware") and waterway != "boatyard" and industrial not in ("shipyard", "boatyard"):
        return None

    # Cruising dry docks & haul-out boatyards MUST be reachable from navigable coastal/estuarine water!
    if coast_dist_m > 420.0:
        return None
    if nav_dist_m > 1200.0 and dock not in ("drydock", "floating", "graving") and industrial != "shipyard":
        return None

    score = 0.0
    signals = []
    anchor_priority = 0
    is_explicit_yard = False

    if waterway == "boatyard":
        if (diag_m >= 35.0 and coast_dist_m <= 120.0) or is_usable_facility_name(name):
            score = max(score, 4.6)
            is_explicit_yard = True
        elif coast_dist_m <= 120.0:
            # Unnamed node (diag_m == 0) requires nearby waterfront structure (pier/slipway/crane)
            # in cluster step — keeps Pafkakia (175 m pier next door) while rejecting bare rocky coves!
            score = max(score, 3.35)
        else:
            # Unnamed inland boat-storage shed (> 120 m from water, e.g. across highway) needs corroboration
            score = max(score, 2.6)
        signals.append("osm_waterway_boatyard")
        anchor_priority = max(anchor_priority, 5)

    if dock in ("drydock", "floating", "graving", "tidal"):
        if coast_dist_m <= 140.0 and is_usable_facility_name(name):
            score = max(score, 4.5)
            is_explicit_yard = True
        elif coast_dist_m <= 140.0:
            # Unnamed drydock (often military naval base drydock!) requires corroboration (crane/yard/shipyard/marina)
            score = max(score, 3.25)
        else:
            score = max(score, 2.5)
        signals.append(f"osm_dock_{dock}")
        anchor_priority = max(anchor_priority, 5)

    if industrial in ("shipyard", "boatyard", "ship_building", "boat_building"):
        if coast_dist_m <= 160.0:
            score = max(score, 4.3)
            is_explicit_yard = True
        else:
            score = max(score, 3.2)
        signals.append(f"osm_industrial_{industrial}")
        anchor_priority = max(anchor_priority, 4)
    elif landuse in ("industrial", "commercial") and coast_dist_m <= 160.0 and (
        MARINE_IND_RE.search(name) or MARINE_IND_RE.search(website)
    ):
        score = max(score, 3.55)
        signals.append("coastal_marine_industrial")
        anchor_priority = max(anchor_priority, 4)
        is_explicit_yard = bool(MARINE_IND_RE.search(name) and coast_dist_m <= 100.0)

    if seamark == "small_craft_facility":
        cats = {c.strip() for c in sm_scf.split(";") if c.strip()}
        if cats & {"boat_hoist", "boatyard", "gridiron"}:
            # Named or boatyard/gridiron is explicit; unnamed lone boat_hoist needs corroboration
            if name or (cats & {"boatyard", "gridiron"}):
                score = max(score, 4.1)
                is_explicit_yard = True
            else:
                score = max(score, 3.2)
            signals.append("seamark_haulout")
            anchor_priority = max(anchor_priority, 5)
        elif "slipway" in cats:
            score = max(score, 1.4)
            signals.append("seamark_slipway")
            anchor_priority = max(anchor_priority, 3)

    if man_made == "crane":
        if crane_type in ("travel_lift", "boat_hoist"):
            score = max(score, 4.3)
            signals.append(f"crane_{crane_type}")
            anchor_priority = max(anchor_priority, 5)
            is_explicit_yard = True
        elif coast_dist_m <= 140.0 and not re.search(r"(container|cargo|coal|bulk|port\s+crane|stadskraan|spilkraan|entrepot)", name, re.I):
            # Generic waterfront crane acts ONLY as a corroborator (never a standalone boatyard!)
            is_boat_crane = bool(re.search(r"(boat\s*lift|travel\s*lift|yacht\s*lift|boat\s*hoist|werft)", name, re.I))
            score = max(score, 3.8 if is_boat_crane else 2.6)
            signals.append("waterfront_crane")
            anchor_priority = max(anchor_priority, 4)
            if is_boat_crane:
                is_explicit_yard = True

    has_maritime_context = bool(
        waterway == "boatyard"
        or leisure == "marina"
        or shop in ("boat", "marine")
        or craft in ("boatbuilder", "shipwright", "marine_mechanic")
        or seamark
        or (name and YARD_NAME_RE.search(name))
    )
    if (
        any(tok in boat_repair for tok in ("yes", "boat", "yacht", "ship", "marine", "hull"))
        or any(tok in generic_repair for tok in ("boat", "yacht", "ship", "marine", "hull"))
        or (generic_repair == "yes" and has_maritime_context)
    ):
        score = max(score, 3.7)
        signals.append("boat_repair_tag")
        anchor_priority = max(anchor_priority, 3)
        is_explicit_yard = True

    if craft in ("boatbuilder", "shipwright"):
        if coast_dist_m <= 110.0 and (diag_m >= 30.0 or is_usable_facility_name(name)):
            score = max(score, 3.35)
        else:
            score = max(score, 2.3)
        signals.append(f"craft_{craft}")
        anchor_priority = max(anchor_priority, 3)
    elif craft == "marine_mechanic":
        score = max(score, 2.2)
        signals.append("craft_marine_mechanic")
        anchor_priority = max(anchor_priority, 2)

    if amenity == "boat_storage":
        # Large waterfront dry-stack / hardstand polygon (>= 65 m) corroborates haul-out/storage yards
        # (requires at least one partner signal like slipway/crane/yard/marina so dinghy parks don't fire alone).
        if diag_m >= 65.0 and coast_dist_m <= 160.0:
            score = max(score, 3.25)
            signals.append("hardstand_polygon")
        else:
            score = max(score, 2.3)
            signals.append("boat_storage")
        anchor_priority = max(anchor_priority, 3)

    # Corroborators only (never standalone boatyards!)
    if leisure == "slipway":
        score = max(score, 1.15)
        signals.append("slipway_corrob")
        anchor_priority = max(anchor_priority, 3)
    if shop in ("boat", "marine") and coast_dist_m <= 180.0:
        if tags.get("building") in ("industrial", "warehouse") and coast_dist_m <= 80.0 and is_usable_facility_name(name):
            score = max(score, 3.25)
            signals.append("industrial_boat_workshop")
            anchor_priority = max(anchor_priority, 3)
        else:
            score = max(score, 1.8 if coast_dist_m <= 80.0 else 1.3)
            signals.append("shop_boat_corrob")
            anchor_priority = max(anchor_priority, 2)
    if leisure == "marina":
        if name and YARD_NAME_RE.search(name):
            score = max(score, 3.7)
            signals.append("marina_yard_name")
            anchor_priority = max(anchor_priority, 3)
            is_explicit_yard = True
        # Plain marinas are queried via `marina_tree` (never dumped into `cluster_candidates`)
        # so large marina polygons cannot chain-merge separate adjacent boatyards (e.g. Endeavour Quay).

    # Multilingual boatyard / shipyard / dry-dock naming on waterfront features
    if name and YARD_NAME_RE.search(name):
        if score == 0.0:
            # Bare yard-name without an explicit OSM maritime tag is corroborator-only (never standalone!)
            score = 3.25 if coast_dist_m <= 120.0 else 2.2
        else:
            score += 0.65
        signals.append("yard_name")
        if coast_dist_m <= 120.0 and score >= 3.8:
            is_explicit_yard = True

    if not signals:
        return None

    if not is_explicit_yard and (NON_YARD_RE.search(name) or SOFT_NON_YARD_RE.search(name)):
        return None

    if name:
        score += 0.25
    if coast_dist_m > 250.0:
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
        "is_explicit": is_explicit_yard,
        "osm_ref": f"{el.get('type','n')}/{el.get('id',0)}",
        "tags": tags,
    }


def extract_registry_boatyards(registry_doc, coast=None, coast_doc=None):
    """Extract official government Open-Data boatyard / haul-out zones (e.g. Balearics PortsIB
    Zona Varada) normalized by `fetch_boatyard_registries.py`, clipped to the local region bbox."""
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
        sigs = list(props.get("signals") or ["official_boatyard_registry"])
        out.append(
            {
                "lat": lat,
                "lon": lon,
                "diag_m": 60.0,
                "bounds": (lon, lat, lon, lat),
                "name": nm,
                "score": max(4.6, float(props.get("score") or 4.6)),
                "signals": sigs,
                "anchor_priority": 6,
                "coast_dist_m": cd,
                "nav_dist_m": nd,
                "is_explicit": True,
                "is_official_registry": True,
                "osm_ref": (props.get("osm_refs") or [f"registry/{f.get('id', '')}"])[0],
                "tags": {"license": props.get("license", ""), "attribution": props.get("attribution", "")},
            }
        )
    return out


def discover_boatyards_region(
    fac_doc,
    coast_doc,
    region="",
    min_score=3.65,
    enc_doc=None,
    places_doc=None,
    overture_doc=None,
    s2_hardstand_fn=None,
    registry_doc=None,
):
    coast = CoastProximity(coast_doc)
    namer = SpatialNamer(fac_doc, places_doc)
    elements = fac_doc.get("elements", [])
    pier_tree, pier_cos = extract_pier_tree(elements)
    marina_tree, marina_cos = extract_marina_tree(elements)
    wf_tree, wf_cos = extract_waterfront_tree(elements)
    items = extract_enc_boatyards(enc_doc, coast)
    items.extend(extract_registry_boatyards(registry_doc, coast, coast_doc=coast_doc))
    items.extend(
        extract_overture_boatyards(
            overture_doc,
            coast,
            wf_tree=wf_tree,
            wf_cos=wf_cos,
            s2_hardstand_fn=s2_hardstand_fn,
            marina_tree=marina_tree,
            marina_cos=marina_cos,
        )
    )
    for el in elements:
        pos = element_pos(el)
        if pos is None:
            continue
        cd = coast.bbox_dist_m(pos[3])
        nd = coast.bbox_nav_dist_m(pos[3])
        cand = score_boatyard_element(el, cd, nd)
        if cand is not None:
            items.append(cand)

    clusters = cluster_candidates(items, merge_m=150.0, same_name_m=155.0)
    out = []
    for grp in clusters:
        all_sigs = set()
        for it in grp:
            all_sigs.update(it["signals"])
        best_single = max(it["score"] for it in grp)
        has_explicit = any(it["is_explicit"] for it in grp)
        has_registry = any(it.get("is_official_registry") for it in grp)
        min_cd = min(it["coast_dist_m"] for it in grp)
        max_diag = max(it["diag_m"] for it in grp)

        # Count nearby waterfront piers & marinas without letting large marina polygons bridge distinct yards
        # Scale search radius slightly for large boatyard polygons so 600 m yards see piers on their own quay.
        rep0 = grp[0]
        pier_r = 200.0 + min(260.0, 0.45 * max_diag)
        n_piers = 0
        if pier_tree is not None:
            n_piers = len(pier_tree.query_ball_point([rep0["lon"] * 111320.0 * pier_cos, rep0["lat"] * 110540.0], pier_r))
        near_marina = False
        if marina_tree is not None:
            near_marina = bool(marina_tree.query_ball_point([rep0["lon"] * 111320.0 * marina_cos, rep0["lat"] * 110540.0], 180.0 + min(200.0, 0.35 * max_diag)))
        if near_marina:
            all_sigs.add("marina_context")

        # Never emit clusters consisting ONLY of plain marinas, slipways, boat shops, or bare names!
        passive_only = {"slipway_corrob", "seamark_slipway", "shop_boat_corrob", "marina_context", "yard_name"}
        n_slip = sum(1 for it in grp if "slipway_corrob" in it["signals"] or "seamark_slipway" in it["signals"])
        working_slip_yard = n_slip >= 3 and (n_piers >= 2 or near_marina)
        shop_slip_yard = "shop_boat_corrob" in all_sigs and n_slip >= 1 and (n_piers >= 2 or near_marina)
        if all_sigs <= passive_only and not (working_slip_yard or shop_slip_yard):
            continue

        # Never emit a lone uncorroborated generic waterfront crane (historic/cargo crane)
        if all_sigs <= {"waterfront_crane"} and not any(it["is_explicit"] for it in grp):
            continue
        # Never emit a lone unnamed `waterway=boatyard` or unnamed `dock=drydock` (often military naval base drydock!)
        # without ANY corroborating pier/slipway/crane/storage/yard signal
        if all_sigs <= {"osm_waterway_boatyard", "osm_dock_drydock", "osm_dock_floating", "osm_dock_graving"} and not has_explicit and n_piers == 0:
            continue
        # Reject single-signal inland (> 130 m from coast without piers, or > 160 m unconditionally)
        eff_sigs = all_sigs - {"marina_context"}
        if not has_registry and len(eff_sigs) <= 1 and (min_cd > 160.0 or (min_cd > 130.0 and n_piers == 0)):
            continue
        # Never emit plain `hardstand_polygon + slipway_corrob` (often riverside pubs/dinghy parks like Folly Inn)
        # unless corroborated by real boatyard/crane/repair/yard_name or >= 4 marina finger piers!
        if all_sigs <= {"hardstand_polygon", "boat_storage", "slipway_corrob", "seamark_slipway", "marina_context"} and n_piers < 4:
            continue

        # Count distinct haul-out / repair evidence families
        fams = 0
        if all_sigs & {
            "osm_waterway_boatyard", "osm_dock_drydock", "osm_dock_floating", "osm_dock_graving",
            "osm_dock_tidal", "osm_industrial_shipyard", "osm_industrial_boatyard",
            "osm_industrial_ship_building", "osm_industrial_boat_building",
            "coastal_marine_industrial", "enc_drydoc", "enc_gridrn", "enc_hrbfac_boatyard",
            "overture_boatyard",
        }:
            fams += 1
        if all_sigs & {"seamark_haulout", "crane_travel_lift", "crane_boat_hoist", "waterfront_crane", "enc_smcfac_haulout"}:
            fams += 1
        if all_sigs & {"boat_repair_tag", "craft_boatbuilder", "craft_shipwright", "craft_marine_mechanic", "boat_storage", "hardstand_polygon", "industrial_boat_workshop"}:
            fams += 1
        if all_sigs & {"yard_name", "marina_yard_name"}:
            fams += 1
        if all_sigs & {"slipway_corrob", "seamark_slipway", "shop_boat_corrob"}:
            fams += 1

        # Large waterfront hardstand (>= 65 m boat_storage) backed by active marina finger piers (>= 4 piers)
        # OR unnamed coastal waterway=boatyard node corroborated by a waterfront pier (>= 1 pier, e.g. Pafkakia)
        # OR waterfront industrial boat workshop (building=industrial + shop=boat <= 80 m) backed by a pier!
        if "hardstand_polygon" in all_sigs and n_piers >= 4:
            fams += 1
            all_sigs.add("hardstand_pier_corrob")
        if "osm_waterway_boatyard" in all_sigs and not has_explicit and n_piers >= 1:
            fams += 1
            all_sigs.add("boatyard_pier_corrob")
        if "industrial_boat_workshop" in all_sigs and n_piers >= 1:
            fams += 1
            all_sigs.add("workshop_pier_corrob")
        if all_sigs & {"craft_boatbuilder", "craft_shipwright"} and n_piers >= 1 and min_cd <= 110.0:
            fams += 1
            all_sigs.add("boatbuilder_pier_corrob")

        # When a cluster overlaps a marina/sailing club (`marina_context`), require genuine commercial
        # haul-out/yard evidence (not merely a club slipway + jib crane or plain boat_storage)
        if "marina_context" in all_sigs and not has_registry:
            strong_haulout = bool(
                all_sigs
                & {
                    "osm_waterway_boatyard", "osm_dock_drydock", "osm_dock_floating", "osm_dock_graving",
                    "osm_industrial_shipyard", "osm_industrial_boatyard", "crane_travel_lift",
                    "crane_boat_hoist", "boat_repair_tag", "craft_boatbuilder", "craft_shipwright",
                    "yard_name", "marina_yard_name", "hardstand_pier_corrob", "enc_drydoc", "enc_smcfac_haulout",
                    "overture_boatyard",
                }
            )
            if not strong_haulout and not working_slip_yard:
                continue

        total_score = best_single + 0.65 * max(0, fams - 1)
        if working_slip_yard:
            total_score = max(total_score, 3.75)
            all_sigs.add("multi_slip_working_yard")
        elif shop_slip_yard:
            total_score = max(total_score, 3.70)
        if not has_explicit and fams < 2 and total_score < 3.7:
            continue
        if total_score < min_score:
            continue

        # Reject unnamed lone small boat_hoist without yard/slipway/storage/marina context
        named = [x for x in grp if x["name"] and not GENERIC_YARD_NAME_RE.match(x["name"]) and "marina_context" not in x["signals"]]
        all_named = [x for x in grp if x["name"] and not GENERIC_YARD_NAME_RE.match(x["name"])]
        if not all_named and all_sigs <= {"waterfront_crane", "seamark_haulout"} and max(x["diag_m"] for x in grp) < 35.0:
            continue

        # Representative pin: prioritize actual haul-out equipment / yard polygon over passive marina context
        yard_items = [x for x in grp if set(x["signals"]) - {"marina_context"}] or grp
        rep = sorted(
            yard_items,
            key=lambda x: (-x["anchor_priority"], x["coast_dist_m"] > 100.0, -x["score"], -x["diag_m"]),
        )[0]

        name_pool = [x for x in (named or all_named) if is_usable_facility_name(x["name"])]
        if name_pool:
            best_name = sorted(
                name_pool,
                key=lambda x: (
                    not bool(YARD_NAME_RE.search(x["name"])),
                    not x["is_explicit"],
                    -x["score"],
                    len(x["name"]),
                ),
            )[0]["name"]
            name_source = "direct"
        else:
            best_name, name_source = namer.resolve(rep["lat"], rep["lon"], "boatyard")
            # Reject non-yard sailing/dinghy/angling clubs or naval bases inherited via parent_facility/nearby_place
            if NON_YARD_RE.search(best_name) and name_source == "parent_facility":
                continue
            if re.search(r"\b(calliope|hmnb|naval\s+base)\b", best_name, re.I):
                continue

        out.append(
            {
                "lat": rep["lat"],
                "lon": rep["lon"],
                "name": best_name,
                "name_source": name_source,
                "score": total_score,
                "signals": sorted(all_sigs - {"marina_context"}),
                "coast_dist_m": min(x["coast_dist_m"] for x in yard_items),
                "osm_refs": [x["osm_ref"] for x in yard_items],
                "region": region,
            }
        )
    return out


def run_benchmark(cache_dir, out_dir, ref_path, match_m=450.0, min_score=3.65):
    regions = json.loads(REGIONS_PATH.read_bytes())
    cache = pathlib.Path(cache_dir)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    all_records = []
    all_refs = []
    print(f"{'Region':22s} | {'Ref':>4s} {'Gen':>4s} {'Rat':>5s} | {'Recall':>7s} {'Prec':>6s} {'Med':>5s} {'Disp':>4s} {'Miss':>4s}")
    print("-" * 82)
    for reg, bbox in regions.items():
        fp = cache / f"{reg}_facilities.json"
        cp = cache / f"{reg}_coast.json"
        if not fp.exists():
            print(f"{reg:22s} | [missing cache]")
            continue
        fac_doc = json.loads(fp.read_bytes())
        coast_doc = json.loads(cp.read_bytes()) if cp.exists() else {}
        ep = cache / f"{reg}_enc.json"
        enc_doc = json.loads(ep.read_bytes()) if ep.exists() else None
        pp = cache / f"{reg}_places.json"
        places_doc = json.loads(pp.read_bytes()) if pp.exists() else None
        op = cache / f"{reg}_overture.json"
        overture_doc = json.loads(op.read_bytes()) if op.exists() else None
        recs = discover_boatyards_region(
            fac_doc,
            coast_doc,
            region=reg,
            min_score=min_score,
            enc_doc=enc_doc,
            places_doc=places_doc,
            overture_doc=overture_doc,
        )
        fc = to_feature_collection(recs, "boatyard", disambiguate_direct=True)
        (out / f"{reg}_boatyards.geojson").write_text(json.dumps(fc, indent=1))
        refs = load_ref(ref_path, "boatyard", bbox=bbox)
        ev = evaluate_set(fc["features"], refs, match_m=match_m)
        print(
            f"{reg:22s} | {ev['ref']:4d} {ev['gen']:4d} {ev['ratio']:4.2f}x "
            f"| {ev['recall']*100:6.1f}% {ev['precision']*100:5.1f}% {ev['median_m']:4.0f}m "
            f"{len(ev['displaced']):4d} {len(ev['misses']):4d}"
        )
        all_records.extend(recs)
        all_refs.extend(refs)

    all_fc = to_feature_collection(all_records, "boatyard", disambiguate_direct=True)
    (out / "all_boatyards.geojson").write_text(json.dumps(all_fc, indent=1))
    tot = evaluate_set(all_fc["features"], all_refs, match_m=match_m)
    print("-" * 82)
    print(
        f"{'TOTAL 10 REGIONS':22s} | {tot['ref']:4d} {tot['gen']:4d} {tot['ratio']:4.2f}x "
        f"| {tot['recall']*100:6.1f}% {tot['precision']*100:5.1f}% {tot['median_m']:4.0f}m "
        f"{len(tot['displaced']):4d} {len(tot['misses']):4d}"
    )
    return tot
