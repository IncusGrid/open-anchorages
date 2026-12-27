"""Deterministic coordinate-based IDs, priority naming resolution, and canonical GeoJSON encoding."""

import json
import numpy as np

ALPHABET = "0123456789bcdefghjkmnpqrstuvwxyz"

SOURCE_PRIORITY = {
    "NOAA ENC": 0,
    "NOAA Coast Pilot": 0,
    "NGA WPI": 0,
    "Kartverket": 0,
    "OpenStreetMap": 1,
    "GeoNames": 2,
    "Wikidata": 2,
}


def encode(obj):
    """Canonical compact deterministic JSON serialization."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


def geohash(lon, lat):
    """Return a deterministic 10-character geohash ID derived strictly from WGS84 coordinates."""
    limits = [[-180.0, 180.0], [-90.0, 90.0]]
    result = "anc-gh-"
    value = 0
    for bit in range(50):
        interval = limits[bit % 2]
        mid = sum(interval) / 2
        high = int((lon, lat)[bit % 2] >= mid)
        interval[1 - high] = mid
        value = (value << 1) | high
        if bit % 5 == 4:
            result += ALPHABET[value]
            value = 0
    return result


def label(coast, i, seeds):
    """Resolve an anchorage name in strict source priority order with Latin-script preference.

    Priority within 1,450 m (direct name):
      1. Official nautical sources (NOAA ENC, NOAA Coast Pilot, NGA WPI, Kartverket)
      2. OpenStreetMap seamarks, bays, coves, and beaches
      3. Coastal GeoNames and Wikidata features
    Latin-script names are preferred over non-Latin direct names; pure-digit labels are skipped.
    Beyond 1,450 m (up to 5,000 m): nearest named feature + cardinal bearing (`name_source="geometry"`).
    Otherwise: explicit geometric fallback (`Unnamed <geohash>`).
    """
    from open_anchorages.inputs import is_latin_name

    x, y = coast.xy_m[i]
    direct_m = 1450.0
    options = []
    for k in coast.labels.query_ball_point((x, y), 5000):
        lon, lat, name, ev = seeds[k]
        if not name.strip() or not any(ch.isalpha() for ch in name):
            continue
        a, b = coast.forward(lon, lat)
        d = float(np.hypot(x - a, y - b))
        if d <= 5000.0:
            prio = SOURCE_PRIORITY.get(ev["source"], 2) if d <= direct_m else 0
            non_latin = 0 if is_latin_name(name) else 1
            options.append((d > direct_m, non_latin, prio, d, ev["id"], name, ev, x - a, y - b))
    if not options:
        return "Unnamed " + geohash(*coast.ll[i])[-10:-3], "geometry", None
    far, _, _, _, _, name, ev, dx, dy = min(options, key=lambda o: o[:6])
    if far:
        cardinal = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][
            int(np.floor(np.degrees(np.arctan2(dx, dy)) / 45 + 0.5)) % 8
        ]
        return name + " " + cardinal, "geometry", ev
    return name, ev["source"], ev
