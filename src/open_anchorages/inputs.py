"""Open-data file hashing and per-tile OSM/GeoNames/Wikidata feature readers."""

import hashlib
import json
import re
import unicodedata
from pathlib import Path

CODES = {"BAY", "BAYS", "COVE", "COVES", "HBR", "ANCH", "BCH", "BCHS"}
SETTLEMENTS = {"PPL", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPLC", "PPLX"}
LABEL_ONLY = SETTLEMENTS | {
    "LANDMARK",
    "ISL",
    "ISLT",
    "CAPE",
    "PT",
    "HDLD",
    "FJRD",
    "PEN",
}


def digest(path):
    """Compute SHA-256 hex digest of a file."""
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


_ROMANIZED_OSM_KEYS = (
    "name:el-Latn", "name:gr-Latn", "name:ja_rm", "name:ja-Latn", "name:ko-Latn",
    "name:zh-Latn-pinyin", "name:zh_pinyin", "name:ru-Latn", "name:uk-Latn",
    "name:bg-Latn", "name:sr-Latn", "name:ar-Latn", "name:th-Latn", "name:he-Latn",
)


def is_latin_name(text):
    """True when alphabetic letters in `text` are predominantly Latin script (ignoring modifier letters)."""
    if not text:
        return False
    latin = other = 0
    for ch in text:
        if ch.isalpha():
            if unicodedata.category(ch) == "Lm":
                continue
            if "LATIN" in unicodedata.name(ch, ""):
                latin += 1
            else:
                other += 1
    return latin > 0 and other == 0


def preferred_osm_name(tags_dict):
    """Select an internationally readable name (English -> int_name -> Latin local -> romanized -> local)."""
    for k in ("name:en", "int_name", "seamark:name:en"):
        v = (tags_dict.get(k) or "").strip()
        if v:
            return v
    local = (tags_dict.get("name") or tags_dict.get("seamark:name") or "").strip()
    if local and is_latin_name(local):
        return local
    for k in _ROMANIZED_OSM_KEYS:
        v = (tags_dict.get(k) or "").strip()
        if v:
            return v
    for k, v in tags_dict.items():
        if k.startswith("name:") and k.endswith(("-Latn", "_rm", "pinyin")) and isinstance(v, str) and v.strip():
            return v.strip()
    return local


def preferred_geonames_name(name, asciiname):
    """Keep Latin diacritics when `name` is Latin script; use GeoNames `asciiname` for non-Latin scripts."""
    n = (name or "").strip()
    a = (asciiname or "").strip()
    if n and is_latin_name(n):
        return n
    return a or n


def tags(files, tile_id):
    """Yield bays, coves, beaches, anchorages, harbours, and moorings from an OSM tile JSON."""
    key = f"osm_{tile_id}.json"
    if key not in files:
        return
    path, evidence = files[key]
    data = json.loads(path.read_bytes())
    if "remark" in data:
        raise ValueError("Partial Overpass response")
    for el in data["elements"]:
        pos = el.get("center", el)
        t = el["tags"]
        if (
            t.get("natural") not in ("bay", "cove", "beach")
            and t.get("seamark:type") != "anchorage"
            and all(t.get(k, "no") == "no" for k in ("harbour", "mooring"))
        ):
            continue
        nat = t.get("natural")
        if nat in ("bay", "cove", "beach"):
            kind = nat
        elif t.get("seamark:type") in ("anchorage", "anchor_berth"):
            kind = "anchorage"
        elif t.get("harbour", "no") != "no":
            kind = "harbour"
        else:
            kind = "mooring"
        yield (
            pos["lon"],
            pos["lat"],
            preferred_osm_name(t),
            dict(
                evidence,
                id=f"{el['type']}/{el['id']}",
                kind=kind,
                bay=nat in ("bay", "cove")
                or t.get("seamark:type") in ("anchorage", "anchor_berth"),
            ),
        )


def access(files, tile_id):
    """Yield marine access points (anchorages, moorings, piers, marinas) from an OSM access JSON."""
    key = f"access_{tile_id}.json"
    if key not in files:
        return
    path, evidence = files[key]
    for el in json.loads(path.read_bytes())["elements"]:
        pos = el.get("center", el)
        t = el["tags"]
        if t.get("place") or t.get("access") == "private" or t.get("mooring") == "private":
            continue
        if t.get("anchorage") == "no" or t.get("anchoring") == "no":
            continue
        seamark = t.get("seamark:type")
        kind = (
            "anchor"
            if seamark in ("anchorage", "anchor_berth", "mooring") or t.get("anchorage") == "yes"
            else "landing"
        )
        name = preferred_osm_name(t) if seamark else ""
        yield (
            pos["lon"],
            pos["lat"],
            name,
            dict(evidence, id=f"{el['type']}/{el['id']}", kind=kind),
        )


def recreation(files, tile_id):
    """Yield coastal recreation and tourism demand proxies from an OSM recreation JSON."""
    key = f"recreation_{tile_id}.json"
    if key not in files:
        return
    path, evidence = files[key]
    for el in json.loads(path.read_bytes())["elements"]:
        pos = el.get("center", el)
        yield (
            pos["lon"],
            pos["lat"],
            "",
            dict(evidence, id=f"{el['type']}/{el['id']}", kind="recreation"),
        )


def wikidata(files, tile_id):
    """Yield optional Wikidata coastal naming features when supplied for a tile."""
    key = f"wikidata_{tile_id}.json"
    if key not in files:
        return
    path, evidence = files[key]
    for row in json.loads(path.read_bytes())["results"]["bindings"]:
        qid = row["item"]["value"].rsplit("/", 1)[-1]
        name = row["label"]["value"].strip()
        match = re.fullmatch(r"Point\(([-+0-9.eE]+) ([-+0-9.eE]+)\)", row["pos"]["value"])
        if not name or name == qid or not match:
            continue
        kind = row["kind"]["value"]
        ev = dict(
            evidence,
            id=qid,
            feature_code="WATER" if kind in {"beach", "bay", "cove", "harbor", "harbour"} else "LANDMARK",
        )
        yield *map(float, match.groups()), name, ev
