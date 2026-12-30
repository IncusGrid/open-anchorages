#!/usr/bin/env python3
"""Fetch and normalize official government Open-Data boatyard / haul-out registries into
clean, clustered GeoJSON FeatureCollections with full license provenance.

Supported verified key-free official Open-Data sources:
  - `es_balearics_portsib`: Govern de les Illes Balears (IDEIB / PortsIB) Zona Varada
    official coastal haul-out & boatyard zones (CC-BY-4.0)

Outputs a deterministic GeoJSON FeatureCollection compatible with:
  - `discover_boatyards.py` (`registry_doc`)
  - `global_facilities.py` (`--boatyard-registries`)
  - `package_berths_v5.py` (`--extra-boatyards`, self-retiring)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import urllib.request
from typing import Any

import shapely.geometry

from open_anchorages.facility_common import (
    clean_facility_name,
    cluster_candidates,
    hav_m,
    is_usable_facility_name,
    stable_id,
    to_feature_collection,
)

USER_AGENT = "OpenAnchorages/1.2 (open-data-research)"

REGISTRIES: dict[str, dict[str, str]] = {
    "es_balearics_portsib": {
        "name": "Balearic Islands PortsIB Official Haul-Out Zones (Zona Varada)",
        "country": "ES-IB",
        "kind": "arcgis_geojson",
        "license": "CC-BY-4.0",
        "attribution": "Govern de les Illes Balears (IDEIB / Ports de les Illes Balears)",
        "url": (
            "https://ideib.caib.es/geoserveis/rest/services/public/"
            "GOIB_PortsIB/MapServer/5/query"
            "?where=1%3D1&outFields=*&outSR=4326&f=geojson"
        ),
    },
}


def _fetch_bytes(url: str, timeout: int = 35) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_es_balearics_portsib(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse Balearic Islands IDEIB PortsIB Layer 5 (`Zona Varada` haul-out zones)."""
    meta_reg = REGISTRIES["es_balearics_portsib"]
    out: list[dict[str, Any]] = []
    for idx, feat in enumerate(doc.get("features") or []):
        props = feat.get("properties") or {}
        geom = feat.get("geometry")
        if not geom:
            continue
        shp = shapely.geometry.shape(geom)
        if shp.is_empty:
            continue
        pt = shp.representative_point()
        lon, lat = float(pt.x), float(pt.y)
        if not (38.4 <= lat <= 40.3 and 1.0 <= lon <= 4.6):
            continue
        b = shp.bounds
        diag_m = hav_m(b[1], b[0], b[3], b[2])
        raw_nm = str(props.get("NOMPORT") or props.get("nomport") or "").strip()
        nm = clean_facility_name(raw_nm)
        oid = props.get("OBJECTID") or idx
        out.append(
            {
                "lat": lat,
                "lon": lon,
                "diag_m": max(30.0, min(500.0, diag_m)),
                "bounds": b,
                "name": nm,
                "registry": "es_balearics_portsib",
                "license": meta_reg["license"],
                "attribution": meta_reg["attribution"],
                "ref_id": f"es_balearics_portsib/{oid}",
                "region": meta_reg["country"],
            }
        )
    return out


def cluster_registry_boatyards(
    raw_items: list[dict[str, Any]], *, merge_m: float = 280.0, same_name_m: float = 450.0
) -> list[dict[str, Any]]:
    """Cluster adjacent official haul-out sub-polygons in the same harbour into one Boatyard record."""
    if not raw_items:
        return []
    clusters = cluster_candidates(raw_items, merge_m=merge_m, same_name_m=same_name_m)
    records: list[dict[str, Any]] = []
    for grp in clusters:
        clat = sum(x["lat"] for x in grp) / len(grp)
        clon = sum(x["lon"] for x in grp) / len(grp)
        rep = min(grp, key=lambda x: hav_m(x["lat"], x["lon"], clat, clon))
        usable = [x["name"] for x in grp if is_usable_facility_name(x.get("name", ""))]
        if usable:
            counts: dict[str, int] = {}
            for u in usable:
                counts[u] = counts.get(u, 0) + 1
            base_nm = sorted(counts, key=lambda k: (-counts[k], -len(k), k))[0]
            best_name = f"{base_nm} Boatyard" if "varadero" not in base_nm.lower() and "yard" not in base_nm.lower() else base_nm
            name_source = "official_registry"
        else:
            best_name = f"Official Boatyard ({rep['region']})"
            name_source = "fallback"
        reg_ids = sorted({x["registry"] for x in grp})
        licenses = sorted({x["license"] for x in grp})
        attrs = sorted({x["attribution"] for x in grp})
        records.append(
            {
                "lat": rep["lat"],
                "lon": rep["lon"],
                "name": best_name,
                "name_source": name_source,
                "score": 4.7,
                "signals": [f"official_registry_{r}" for r in reg_ids],
                "coast_dist_m": 0.0,
                "osm_refs": [x["ref_id"] for x in grp[:8]],
                "region": rep["region"],
                "license": "; ".join(licenses),
                "attribution": "; ".join(attrs),
            }
        )
    return records


def build_feature_collection(records: list[dict[str, Any]]) -> dict[str, Any]:
    fc = to_feature_collection(
        records,
        "boatyard",
        notice="Official government Open-Data boatyard / haul-out registries (CC-BY-4.0).",
        disambiguate_direct=True,
    )
    by_key = {
        stable_id("dry", round(float(r["lat"]), 6), round(float(r["lon"]), 6)): r
        for r in records
    }
    for feat in fc["features"]:
        rec = by_key.get(feat["id"])
        if rec:
            feat["properties"]["license"] = rec.get("license", "")
            feat["properties"]["attribution"] = rec.get("attribution", "")
    return fc


def fetch_registries(
    registry_ids: list[str] | None = None,
    *,
    cache_dir: pathlib.Path | None = None,
    force: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    selected = registry_ids or list(REGISTRIES.keys())
    all_records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for rid in selected:
        if rid not in REGISTRIES:
            raise ValueError(f"Unknown boatyard registry: {rid}")
        cfg = REGISTRIES[rid]
        cpath = (cache_dir / f"{rid}.geojson") if cache_dir is not None else None
        if cpath is not None and cpath.exists() and not force:
            raw_bytes = cpath.read_bytes()
        else:
            raw_bytes = _fetch_bytes(cfg["url"])
            if cpath is not None:
                cpath.write_bytes(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        if rid == "es_balearics_portsib":
            parsed = parse_es_balearics_portsib(json.loads(raw_bytes))
        else:
            raise ValueError(f"Unhandled registry: {rid}")
        clustered = cluster_registry_boatyards(parsed)
        stats[rid] = {
            "raw_items": len(parsed),
            "clustered_yards": len(clustered),
            "license": cfg["license"],
            "sha256": sha[:16],
        }
        all_records.extend(clustered)

    deduped: list[dict[str, Any]] = []
    for rec in sorted(all_records, key=lambda r: (-float(r["score"]), r["lat"], r["lon"])):
        if any(hav_m(rec["lat"], rec["lon"], k["lat"], k["lon"]) < 200.0 for k in deduped):
            continue
        deduped.append(rec)
    return build_feature_collection(deduped), stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch official government Open-Data boatyard registries.")
    ap.add_argument("--registries", default=",".join(REGISTRIES.keys()))
    ap.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/open-anchorages/boatyard_registries_cache"),
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("tools/open-anchorages/enrichment/official-boatyards-odbl.geojson"),
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    rids = [x.strip() for x in args.registries.split(",") if x.strip()]
    fc, stats = fetch_registries(rids, cache_dir=args.cache_dir, force=args.force)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fc, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {len(fc['features'])} official boatyards -> {args.out}")
    for rid, st in stats.items():
        print(f"  {rid:24s}: {st['raw_items']:4d} raw -> {st['clustered_yards']:4d} yards ({st['license']}, sha={st['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
