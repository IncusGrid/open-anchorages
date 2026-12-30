"""Shared deterministic geometry, naming, coastline-proximity, and GeoJSON helpers
for independent Marina and Dry Dock (Boatyard) open-data discovery methodologies.
"""
import hashlib
import json
import math
import pathlib
import re
import unicodedata
from collections import defaultdict

import numpy as np
from scipy.spatial import cKDTree



def hav_m(lat1, lon1, lat2, lon2):
    r = 6371008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    return 2.0 * r * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def element_pos(el):
    """Extract (lat, lon, diag_m, bounds) from an Overpass `out bb tags;` or `out center tags;` element."""
    bb = el.get("bounds")
    if bb:
        s, w, n, e = float(bb["minlat"]), float(bb["minlon"]), float(bb["maxlat"]), float(bb["maxlon"])
        lat, lon = 0.5 * (s + n), 0.5 * (w + e)
        diag_m = hav_m(s, w, n, e)
        bounds = (w, s, e, n)
        return lat, lon, diag_m, bounds
    c = el.get("center") or el
    if "lat" not in c or "lon" not in c:
        return None
    lat, lon = float(c["lat"]), float(c["lon"])
    return lat, lon, 0.0, (lon, lat, lon, lat)


def is_latin_text(s):
    if not s:
        return False
    letters = [ch for ch in s if ch.isalpha()]
    if not letters:
        return True
    latin = sum(1 for ch in letters if "LATIN" in unicodedata.name(ch, ""))
    return latin / len(letters) >= 0.70


_GREEK_LATIN = str.maketrans({
    "α": "a", "ά": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "έ": "e", "ζ": "z",
    "η": "i", "ή": "i", "θ": "th", "ι": "i", "ί": "i", "ϊ": "i", "ΐ": "i", "κ": "k",
    "λ": "l", "μ": "m", "ν": "n", "ξ": "x", "ο": "o", "ό": "o", "π": "p", "ρ": "r",
    "σ": "s", "ς": "s", "τ": "t", "υ": "y", "ύ": "y", "ϋ": "y", "φ": "f", "χ": "ch",
    "ψ": "ps", "ω": "o", "ώ": "o",
    "Α": "A", "Ά": "A", "Β": "V", "Γ": "G", "Δ": "D", "Ε": "E", "Έ": "E", "Ζ": "Z",
    "Η": "I", "Ή": "I", "Θ": "Th", "Ι": "I", "Ί": "I", "Κ": "K", "Λ": "L", "Μ": "M",
    "Ν": "N", "Ξ": "X", "Ο": "O", "Ό": "O", "Π": "P", "Ρ": "R", "Σ": "S", "Τ": "T",
    "Υ": "Y", "Ύ": "Y", "Φ": "F", "Χ": "Ch", "Ψ": "Ps", "Ω": "O", "Ώ": "O",
})


def pick_best_name(tags):
    """Prefer English / international / Latin name for consistent global readability."""
    for key in ("name:en", "int_name", "official_name:en", "short_name:en"):
        val = (tags.get(key) or "").strip()
        if val:
            return val
    raw = (tags.get("name") or tags.get("seamark:name") or tags.get("operator") or "").strip()
    if raw and is_latin_text(raw):
        return raw
    for key in ("name:de", "name:fr", "name:es", "name:it", "name:nl", "name:hr", "alt_name", "loc_name"):
        val = (tags.get(key) or "").strip()
        if val and is_latin_text(val):
            return val
    if raw:
        tr = raw.translate(_GREEK_LATIN)
        if is_latin_text(tr):
            return tr
    return raw


def norm_tokens(name):
    if not name:
        return set()
    s = unicodedata.normalize("NFKD", name.lower())
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    toks = re.findall(r"[a-z0-9]{3,}", s)
    stop = {
        "the", "and", "marina", "yacht", "club", "harbor", "harbour", "port", "porto",
        "puerto", "boat", "yard", "boatyard", "shipyard", "marine", "service", "services",
        "werft", "cantiere", "cantieri", "chantier", "naval", "astillero", "jachthaven",
        "yachthaven", "bay", "cove", "island", "north", "south", "east", "west", "new",
    }
    return {t for t in toks if t not in stop}


class CoastProximity:
    """Fast local metric KD-tree over cached OSM coastline & navigable waterway vertices.
    Maintains both `all_tree` (including canals) and `nav_tree` (coastline, bays/lagoons,
    fairways, docks, and rivers — excluding tiny urban/agricultural canals).
    """

    def __init__(self, coast_doc):
        pts_all = []
        pts_nav = []
        self.lat0 = 0.0
        self.lon0 = 0.0
        self.has_coast_doc = bool(coast_doc and "lines" in coast_doc)
        lines = coast_doc.get("lines", []) if coast_doc else []
        for ln in lines:
            kind = ln.get("kind", "water")
            is_nav = (kind != "canal") or bool(ln.get("navigable"))
            pts = ln.get("pts") or []
            seg_pts = [(float(p[0]), float(p[1])) for p in pts]
            # Densify long straight segments (> 120 m) so distances to straight quays/canals are accurate
            for a, b in zip(pts, pts[1:]):
                d = hav_m(a[0], a[1], b[0], b[1])
                if d > 120.0:
                    steps = min(20, int(d // 80.0))
                    for k in range(1, steps):
                        t = k / steps
                        seg_pts.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            pts_all.extend(seg_pts)
            if is_nav:
                pts_nav.extend(seg_pts)
        if pts_all:
            arr = np.asarray(pts_all, dtype=np.float64)
            self.lat0 = float(np.mean(arr[:, 0]))
            self.lon0 = float(np.mean(arr[:, 1]))
            self.cos_lat = math.cos(math.radians(self.lat0))
            self.tree = cKDTree(self._to_xy_arr(arr[:, 0], arr[:, 1]))
        else:
            self.cos_lat = 1.0
            self.tree = None
        if pts_nav:
            narr = np.asarray(pts_nav, dtype=np.float64)
            self.nav_tree = cKDTree(self._to_xy_arr(narr[:, 0], narr[:, 1]))
        else:
            self.nav_tree = self.tree

    def _to_xy_arr(self, lats, lons):
        x = (lons - self.lon0) * 111320.0 * self.cos_lat
        y = (lats - self.lat0) * 110540.0
        return np.column_stack([x, y])

    def to_xy(self, lat, lon):
        return ((lon - self.lon0) * 111320.0 * self.cos_lat, (lat - self.lat0) * 110540.0)

    def dist_m(self, lat, lon):
        if self.tree is None:
            return 1e9 if self.has_coast_doc else 0.0
        d, _ = self.tree.query(self.to_xy(lat, lon))
        return float(d)

    def nav_dist_m(self, lat, lon):
        if self.nav_tree is None:
            return 1e9 if self.has_coast_doc else 0.0
        d, _ = self.nav_tree.query(self.to_xy(lat, lon))
        return float(d)

    def _bbox_sample_xy(self, bounds):
        w, s, e, n = bounds
        if w == e and s == n:
            return np.array([self.to_xy(s, w)], dtype=np.float64)
        mx, my = 0.5 * (w + e), 0.5 * (s + n)
        lats = np.array([s, s, s, my, my, my, n, n, n], dtype=np.float64)
        lons = np.array([w, mx, e, w, mx, e, w, mx, e], dtype=np.float64)
        return self._to_xy_arr(lats, lons)

    def bbox_dist_m(self, bounds):
        """Minimum distance from a feature's bounding box (edges/corners/centroid) to water,
        so large 500-750 m waterfront boatyards whose centroid sits >150 m back from the quay
        are measured at their actual waterfront edge."""
        if self.tree is None:
            return 1e9 if self.has_coast_doc else 0.0
        dists, _ = self.tree.query(self._bbox_sample_xy(bounds))
        return float(np.min(dists))

    def bbox_nav_dist_m(self, bounds):
        if self.nav_tree is None:
            return 1e9 if self.has_coast_doc else 0.0
        dists, _ = self.nav_tree.query(self._bbox_sample_xy(bounds))
        return float(np.min(dists))


def bounds_overlap(b1, b2, pad_deg=0.0006):
    return not (
        b1[2] + pad_deg < b2[0]
        or b2[2] + pad_deg < b1[0]
        or b1[3] + pad_deg < b2[1]
        or b2[3] + pad_deg < b1[1]
    )


def cluster_candidates(items, merge_m=250.0, same_name_m=380.0):
    """Union-find clustering of maritime facility elements by bounding-box overlap,
    physical proximity, and shared facility name tokens."""
    n = len(items)
    if n == 0:
        return []
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    toks = [norm_tokens(it["name"]) for it in items]
    lat0 = sum(it["lat"] for it in items) / n
    cos_lat = math.cos(math.radians(lat0))
    xy = np.array([[(it["lon"]) * 111320.0 * cos_lat, it["lat"] * 110540.0] for it in items])
    tree = cKDTree(xy)
    max_r = max(merge_m, same_name_m, 450.0)
    for i, nbrs in enumerate(tree.query_ball_tree(tree, max_r)):
        for j in nbrs:
            if j <= i:
                continue
            d = hav_m(items[i]["lat"], items[i]["lon"], items[j]["lat"], items[j]["lon"])
            ov = (
                items[i]["diag_m"] <= 600.0
                and items[j]["diag_m"] <= 600.0
                and bounds_overlap(items[i]["bounds"], items[j]["bounds"], pad_deg=0.00022)
            )
            shared = bool(toks[i] and toks[j] and (toks[i] & toks[j]))
            if ov or d <= merge_m or (shared and d <= same_name_m):
                union(i, j)

    groups = defaultdict(list)
    for i in range(n):
        groups[find(i)].append(items[i])
    return list(groups.values())


def stable_id(prefix, lat, lon):
    key = f"{prefix}:{lat:.5f}:{lon:.5f}".encode("utf-8")
    return f"{prefix}-{hashlib.sha256(key).hexdigest()[:10]}"


GENERIC_FACILITY_NAME_RE = re.compile(
    r"^(\(?unnamed.*|\(?boat\s*lift\)?|\(?travel\s*lift\)?|crane|boat\s*crane|hoist|lift|"
    r"slipway|the\s+slipway|boat\s*ramp|boat\s*yard|boatyard|shipyard|dry\s*dock|floating\s+dock|graving\s*dock|"
    r"dock|yard|marina|harbou?r|old\s+harbou?r|port|pier|quay|jetty|passantenhaven|jachthaven|"
    r"yachthaven|boat\s+storage(\s+area)?|marine\s+repair|hardstand|varadero|suhi\s+vez|"
    r"(building|dok|dock|pier|berth|slip|shed|hall|hangar|bay)\s*\d+|\d+\s*(dock|dok|pier|berth|slip)|"
    r"paint(ing)?\s+shop|"
    r"kraan|kran|gru|grue|werf|werft|scheepswinkel|cantiere|astillero|[0-9#\-_.()]+)$",
    re.I,
)
# Match harbour/haven even inside Dutch/German/Nordic compounds (Binnenhaven, Noorderhaven, Jachthaven, Sportboothafen)
HAS_MARINA_WORD_RE = re.compile(
    r"(marina|harbou?r|haven|hafen|havn|hamn|port|porto|puerto|club|basin|darsena|boatyard|yard|werf|werft)",
    re.I,
)
HAS_YARD_WORD_RE = re.compile(
    r"(boat\s*yard|ship\s*yard|dry\s*dock|yard|werft|werf|cantiere|cantieri|astillero|varadero|chantier|varv|service|repair|haul)",
    re.I,
)
BAD_FALLBACK_PLACE_RE = re.compile(
    r"\b(beach|platja|playa|spiaggia|plage|park|mobile\s+home|mhp|camp|camping|campground|hotel|"
    r"resort|apartments?|condo|estates?|subdivision|parking|school|church|cemetery|hospital|"
    r"museum|shopping|mall|airport|airfield|station|bridge|highway|motorway|industrial\s+park|"
    r"business\s+park|technology\s+park|nature\s+reserve|wildlife|sanctuary|nesting|"
    r"eel\s*grass|seagrass|posidonia|tip\s+top|corner|junction|interchange|factory|"
    r"port\s+authority|harbou?r\s*master|coast\s*guard|customs|police|veld\s*\d+|"
    r"vatrogasci|fire\s*station|habitat\s+for\s+humanity|housing)\b",
    re.I,
)


def clean_facility_name(name):
    """Normalize punctuation, non-ASCII symbols (№ -> No.), Dutch comma inversions
    ('Overmeer, jachthaven' -> 'Jachthaven Overmeer'), ALL-CAPS, and lowercase suffixes."""
    nm = (name or "").strip().replace("№", "No.").replace("  ", " ")
    if not nm:
        return ""
    # Normalize missing space after comma ("Naypigeio,kapogiannatos" -> "Naypigeio Kapogiannatos")
    nm = re.sub(r",(?=\S)", " ", nm)
    # Normalize "Place, jachthaven" / "Place, Scheepswerf" -> "Jachthaven Place"
    m_inv = re.match(r"^([^,]{2,40}),\s*(jachthaven|yachthaven|scheepswerf|jachtwerf|marina|boatyard|harbou?r)$", nm, re.I)
    if m_inv:
        nm = f"{m_inv.group(2).title()} {m_inv.group(1).strip()}"
    # Normalize ALL-CAPS strings (>= 6 letters, no lowercase)
    alpha = [c for c in nm if c.isalpha()]
    if len(alpha) >= 6 and nm == nm.upper():
        nm = " ".join(w if len(w) <= 3 and w.isupper() else w.capitalize() for w in nm.split())
    # Title-case trailing lowercase maritime nouns
    nm = re.sub(r"\b(harbour|harbor|marina|beach|bay|cove|boatyard|shipyard|yard|yacht)\b", lambda m: m.group(1).title() if m.group(1).islower() else m.group(1), nm)
    return nm.strip()


def is_usable_facility_name(name):
    nm = clean_facility_name(name)
    if len(nm) <= 2 or not any(ch.isalpha() for ch in nm):
        return False
    return not bool(GENERIC_FACILITY_NAME_RE.match(nm))


class SpatialNamer:
    """Deterministic multi-tier spatial naming resolver for unnamed Marinas and Boatyards.

    Priority tiers:
      1. Parent maritime facility within 300 m (for boatyards: adjacent marina/harbour;
         for marinas: adjacent harbour only — never another boatyard!)
      2. Nearest geographic locality (bay, cove, harbour, island, hamlet, suburb, village, town)
         within 3,500 m — strictly blacklisting beaches, parks, camps, mobile home parks & hotels.
    Cleanly appends 'Boatyard' or 'Marina' without awkward double-suffixes.
    """

    def __init__(self, fac_doc=None, places_doc=None):
        self.harbours = []
        self.marinas = []
        self.places = []
        seen = set()

        def add_pt(bucket, lat, lon, name, prio):
            nm = clean_facility_name(name)
            if not is_usable_facility_name(nm) or not is_latin_text(nm):
                return
            if BAD_FALLBACK_PLACE_RE.search(nm):
                return
            key = (round(lat, 4), round(lon, 4), nm.lower())
            if key in seen:
                return
            seen.add(key)
            bucket.append((lat, lon, nm, prio))

        for el in (fac_doc or {}).get("elements", []):
            tg = el.get("tags") or {}
            if tg.get("highway") or tg.get("railway") or tg.get("historic") or tg.get("military"):
                continue
            pos = element_pos(el)
            if not pos:
                continue
            nm = pick_best_name(tg)
            if not nm:
                continue
            if tg.get("seamark:type") == "harbour" or tg.get("harbour"):
                add_pt(self.harbours, pos[0], pos[1], nm, 1)
            elif tg.get("leisure") == "marina":
                add_pt(self.marinas, pos[0], pos[1], nm, 1)

        for el in (places_doc or {}).get("elements", []):
            tg = el.get("tags") or {}
            if tg.get("natural") == "beach" or tg.get("leisure") in ("park", "nature_reserve"):
                continue
            pos = element_pos(el)
            if not pos:
                continue
            nm = pick_best_name(tg)
            if not nm:
                continue
            pl = tg.get("place", "")
            nat = tg.get("natural", "")
            if tg.get("harbour") or tg.get("landuse") in ("harbour", "port"):
                add_pt(self.harbours, pos[0], pos[1], nm, 1)
            elif nat in ("bay", "cove", "cape") or pl in ("hamlet", "neighbourhood", "quarter", "suburb", "village", "locality", "island", "islet"):
                add_pt(self.places, pos[0], pos[1], nm, 1)
            elif pl in ("town", "city"):
                add_pt(self.places, pos[0], pos[1], nm, 2)
            elif tg.get("waterway") in ("river", "canal"):
                add_pt(self.places, pos[0], pos[1], nm, 3)

        self.harbour_tree, self.harbour_cos = self._build_tree(self.harbours)
        self.marina_tree, self.marina_cos = self._build_tree(self.marinas)
        self.place_tree, self.place_cos = self._build_tree(self.places)

    @staticmethod
    def _build_tree(pts):
        if not pts:
            return None, 1.0
        lat0 = sum(p[0] for p in pts) / len(pts)
        cos_lat = math.cos(math.radians(lat0))
        xy = np.array([[p[1] * 111320.0 * cos_lat, p[0] * 110540.0] for p in pts])
        return cKDTree(xy), cos_lat

    def _nearest(self, pts, tree, cos_lat, lat, lon, max_m):
        if tree is None:
            return None
        idxs = tree.query_ball_point([lon * 111320.0 * cos_lat, lat * 110540.0], max_m)
        if not idxs:
            return None
        best = None
        for k in idxs:
            pla, plo, nm, prio = pts[k]
            d = hav_m(lat, lon, pla, plo)
            cost = d + (prio - 1) * 350.0
            if best is None or cost < best[0]:
                best = (cost, d, nm)
        return best[2] if best else None

    @staticmethod
    def _format_yard_name(base):
        if HAS_YARD_WORD_RE.search(base):
            return base
        # Strip leading/trailing "Marina" so we produce "Kornati Boatyard" instead of "Marina Kornati Boatyard"
        cleaned = re.sub(r"^\s*marina\s+(di\s+|de\s+|del\s+|d')?", "", base, flags=re.I)
        cleaned = re.sub(r"\s+marina(\s+village)?\s*$", "", cleaned, flags=re.I).strip()
        if len(cleaned) >= 3:
            return f"{cleaned} Boatyard"
        return f"{base} Boatyard"

    def resolve(self, lat, lon, kind):
        """Return (name, name_source) for an unnamed marina, harbour, boatyard, or mooring field."""
        suffix = {"boatyard": "Boatyard", "harbour": "Harbour", "mooring": "Mooring Field"}.get(kind, "Marina")
        if kind != "mooring":
            h = self._nearest(self.harbours, self.harbour_tree, self.harbour_cos, lat, lon, 300.0)
            if h:
                if kind == "boatyard":
                    return self._format_yard_name(h), "parent_facility"
                return (h if HAS_MARINA_WORD_RE.search(h) else f"{h} {suffix}"), "parent_facility"

        if kind == "boatyard":
            m = self._nearest(self.marinas, self.marina_tree, self.marina_cos, lat, lon, 260.0)
            if m:
                return self._format_yard_name(m), "parent_facility"

        pl = self._nearest(self.places, self.place_tree, self.place_cos, lat, lon, 3500.0)
        if pl:
            if kind == "boatyard":
                return self._format_yard_name(pl), "nearby_place"
            if kind == "mooring":
                return (pl if re.search(r"(mooring|buoy|bojen|boyas|bou[eé]es)", pl, re.I) else f"{pl} Moorings"), "nearby_place"
            return (pl if HAS_MARINA_WORD_RE.search(pl) else f"{pl} {suffix}"), "nearby_place"

        pl_far = self._nearest(self.places, self.place_tree, self.place_cos, lat, lon, 12000.0)
        if pl_far:
            if kind == "boatyard":
                return self._format_yard_name(pl_far), "regional_place"
            if kind == "mooring":
                return (pl_far if re.search(r"(mooring|buoy|bojen|boyas|bou[eé]es)", pl_far, re.I) else f"{pl_far} Moorings"), "regional_place"
            return (pl_far if HAS_MARINA_WORD_RE.search(pl_far) else f"{pl_far} {suffix}"), "regional_place"
        return f"Unnamed {suffix}", "fallback"


def disambiguate_names(records, max_pair_m=5000.0, include_direct=False):
    """If two or more facilities within 5 km share the exact same name, add N/S/E/W
    relative to their local centroid so adjacent pins never look like identical duplicates,
    without touching unrelated same-named towns on opposite sides of the globe."""
    by_name = defaultdict(list)
    for idx, r in enumerate(records):
        if (include_direct or r.get("name_source") != "direct") and r.get("name"):
            by_name[r["name"]].append(idx)
    for nm, idxs in by_name.items():
        if len(idxs) < 2:
            continue
        # Partition into local connected components within max_pair_m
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
                for other in idxs:
                    if other not in visited and hav_m(records[cur]["lat"], records[cur]["lon"], records[other]["lat"], records[other]["lon"]) <= max_pair_m:
                        visited.add(other)
                        stack.append(other)
            if len(comp) < 2:
                continue
            clat = sum(records[i]["lat"] for i in comp) / len(comp)
            clon = sum(records[i]["lon"] for i in comp) / len(comp)
            used = set()
            for i in comp:
                dlat = records[i]["lat"] - clat
                dlon = (records[i]["lon"] - clon) * math.cos(math.radians(clat))
                if abs(dlat) >= abs(dlon):
                    card = "North" if dlat >= 0 else "South"
                else:
                    card = "East" if dlon >= 0 else "West"
                cand = f"{nm} ({card})"
                if cand in used:
                    ns = "N" if dlat >= 0 else "S"
                    ew = "E" if dlon >= 0 else "W"
                    cand = f"{nm} ({ns}{ew})"
                used.add(cand)
                records[i]["name"] = cand
    return records


def to_feature_collection(records, kind, notice="Open-data maritime facility discovery.", disambiguate_direct=False):
    disambiguate_names(records, include_direct=disambiguate_direct)
    feats = []
    for r in sorted(records, key=lambda x: (-x["score"], x["lat"], x["lon"])):
        lat = round(float(r["lat"]), 6)
        lon = round(float(r["lon"]), 6)
        uid = stable_id(kind[:3], lat, lon)
        raw_nm = (r.get("name") or "").strip()
        props = {
            "id": uid,
            "kind": kind,
            "lat": lat,
            "lon": lon,
            "name": raw_nm or f"Unnamed {kind.title()}",
            "name_source": r.get("name_source", "direct") if raw_nm else "fallback",
            "score": round(float(r["score"]), 2),
            "signals": sorted(set(r["signals"])),
            "coast_dist_m": round(float(r.get("coast_dist_m", 0.0)), 1),
            "osm_refs": r.get("osm_refs", [])[:8],
            "region": r.get("region", ""),
        }
        feats.append(
            {
                "type": "Feature",
                "id": uid,
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": props,
            }
        )
    return {"type": "FeatureCollection", "features": feats, "notice": notice}

def quality_gates(gen_feats, dup_m=120.0):
    """Compute deterministic hygiene Quality Gates across generated facility features."""
    n = len(gen_feats)
    if n == 0:
        return {"total": 0, "unnamed": 0, "unnamed_pct": 0.0, "non_latin": 0, "non_latin_pct": 0.0,
                "generic": 0, "generic_pct": 0.0, "near_dups": 0, "near_dup_pct": 0.0, "passed": True, "fails": []}
    unnamed = non_latin = generic = 0
    for f in gen_feats:
        p = f["properties"]
        nm = (p.get("name") or "").strip()
        if not nm or nm.lower().startswith("unnamed"):
            unnamed += 1
        else:
            if not is_latin_text(nm):
                non_latin += 1
            if GENERIC_FACILITY_NAME_RE.match(nm):
                generic += 1
    pts = [(f["properties"]["lat"], f["properties"]["lon"]) for f in gen_feats]
    near_dups = 0
    for i in range(n):
        la1, lo1 = pts[i]
        for j in range(i + 1, n):
            la2, lo2 = pts[j]
            if abs(la1 - la2) > 0.004 or abs(lo1 - lo2) > 0.006:
                continue
            if hav_m(la1, lo1, la2, lo2) < dup_m:
                near_dups += 1
    u_pct, nl_pct, g_pct, d_pct = unnamed / n * 100.0, non_latin / n * 100.0, generic / n * 100.0, near_dups / n * 100.0
    fails = []
    if u_pct > 2.0: fails.append(f"unnamed={u_pct:.1f}%>2%")
    if nl_pct > 1.0: fails.append(f"non_latin={nl_pct:.1f}%>1%")
    if g_pct > 1.0: fails.append(f"generic={g_pct:.1f}%>1%")
    if d_pct > 2.5: fails.append(f"near_dups(<{int(dup_m)}m)={d_pct:.1f}%>2.5%")
    return {
        "total": n, "unnamed": unnamed, "unnamed_pct": u_pct,
        "non_latin": non_latin, "non_latin_pct": nl_pct,
        "generic": generic, "generic_pct": g_pct,
        "near_dups": near_dups, "near_dup_pct": d_pct,
        "passed": not fails, "fails": fails,
    }
