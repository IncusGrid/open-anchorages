#!/usr/bin/env python3
"""Fetch and normalize official government Open-Data mooring buoy registries into
clean, bay-clustered GeoJSON FeatureCollections with full license provenance.

Supported verified key-free official Open-Data sources:
  - `qld_qpws`: Queensland Parks & Wildlife Service Public Marine Moorings (CC-BY-4.0)
  - `nsw_maritime`: Transport for NSW Public Courtesy Moorings (CC-BY-4.0; strictly
    excludes Emergency/Police moorings)
  - `fr_zmel_morbihan`: DDTM 56 Morbihan ZMEL coastal mooring zones (Licence Ouverte 2.0)
  - `fr_zmel_charente`: DDTM 17 Charente-Maritime ZMEL mooring zones (Licence Ouverte 2.0)
  - `fr_zmel_stmalo`: Ville de Saint-Malo AOT Mouillages (Licence Ouverte 2.0)
  - `es_balearics_posidonia`: Govern de les Illes Balears (IDEIB) Regulated Posidonia Eco-Mooring Zones (CC-BY-4.0)
  - `nl_friesland_marrekrite`: Provincie Fryslân / Marrekrite Public Mooring Buoys (`SOORT='boei'`, Public Domain Mark 1.0)

Outputs a deterministic GeoJSON FeatureCollection compatible with:
  - `discover_moorings.py` (`registry_doc`)
  - `global_facilities.py` (`--mooring-registries`)
  - `package_berths_v5.py` (`--extra-moorings`, self-retiring)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import sys
import tempfile
import urllib.request
import zipfile
from typing import Any

import pyogrio
import shapely
from pyproj import Transformer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from facility_common import (
    clean_facility_name,
    cluster_candidates,
    hav_m,
    is_usable_facility_name,
    stable_id,
    to_feature_collection,
)

USER_AGENT = "OpenAnchorages/1.2 (open-data-research)"

REGISTRIES: dict[str, dict[str, str]] = {
    "qld_qpws": {
        "name": "Queensland QPWS Public Marine Moorings",
        "country": "AU-QLD",
        "kind": "arcgis_geojson",
        "license": "CC-BY-4.0",
        "attribution": "State of Queensland (Department of Environment, Science and Innovation)",
        "url": (
            "https://spatial-gis.information.qld.gov.au/arcgis/rest/services/"
            "Environment/ParksMarineMoorings/MapServer/20/query"
            "?where=1%3D1&outFields=*&f=geojson"
        ),
    },
    "nsw_maritime": {
        "name": "Transport for NSW Public Courtesy Moorings",
        "country": "AU-NSW",
        "kind": "geojson",
        "license": "CC-BY-4.0",
        "attribution": "Transport for NSW (Maritime)",
        "url": (
            "https://opendata.transport.nsw.gov.au/data/dataset/"
            "fc2f6722-7e33-4db0-acdd-b2e30419f442/resource/"
            "d1fe65d8-1ff5-440e-aeae-9f4caec8d1c0/download/maritimepublicmooring.geojson"
        ),
    },
    "fr_zmel_morbihan": {
        "name": "DDTM 56 Morbihan ZMEL",
        "country": "FR-56",
        "kind": "zip_vector",
        "license": "Licence Ouverte 2.0",
        "attribution": "DDTM du Morbihan / data.gouv.fr",
        "url": (
            "https://atom.geo-ide.developpement-durable.gouv.fr/atomArchive/"
            "GetResource?id=501680f5-9211-409c-bfaf-85e5e1ea58d6&dataType=dataset"
        ),
    },
    "fr_zmel_charente": {
        "name": "DDTM 17 Charente-Maritime ZMEL",
        "country": "FR-17",
        "kind": "zip_vector",
        "license": "Licence Ouverte 2.0",
        "attribution": "DDTM de Charente-Maritime / data.gouv.fr",
        "url": (
            "https://atom.geo-ide.developpement-durable.gouv.fr/atomArchive/"
            "GetResource?id=fe5fddb9-5276-4b95-9831-2c5efcf53cf5&dataType=dataset"
        ),
    },
    "fr_zmel_stmalo": {
        "name": "Saint-Malo AOT Mouillages",
        "country": "FR-35",
        "kind": "zip_vector",
        "license": "Licence Ouverte 2.0",
        "attribution": "Ville de Saint-Malo / data.gouv.fr",
        "url": (
            "https://static.data.gouv.fr/resources/zones-de-mouillages/"
            "969083e7-48f6-447d-b3f7-a1b71126035c/20140709-110448/"
            "35288-stmalo-aot-mouillages.zip"
        ),
    },
    "es_balearics_posidonia": {
        "name": "Balearic Islands Regulated Posidonia Eco-Mooring Zones",
        "country": "ES-IB",
        "kind": "arcgis_geojson",
        "license": "CC-BY-4.0",
        "attribution": "Govern de les Illes Balears (IDEIB / Servei de Protecció d'Espècies)",
        "url": (
            "https://ideib.caib.es/geoserveis/rest/services/public/"
            "GOIB_Posidonia_IB/MapServer/1/query"
            "?where=1%3D1&outFields=*&outSR=4326&f=geojson"
        ),
    },
    "nl_friesland_marrekrite": {
        "name": "Provincie Fryslân Marrekrite Public Mooring Buoys",
        "country": "NL-FR",
        "kind": "arcgis_geojson",
        "license": "Public Domain Mark 1.0",
        "attribution": "Provincie Fryslân / Recreatieschap Marrekrite",
        "url": (
            "https://geoportaal.fryslan.nl/arcgis/rest/services/"
            "ProvinciaalGeoRegister/PGR2/MapServer/43/query"
            "?where=1%3D1&outFields=*&outSR=4326&f=geojson"
        ),
    },
}

_TRAILING_BUOY_NUM_RE = re.compile(
    r"(\s*\([^)]*(east|west|north|south|inner|outer|public|mooring|\d+)[^)]*\)|\s*[-_#]?\s*\d{1,3}[a-z]?|\s+mooring\s*\d*)$",
    re.I,
)
_MOORING_SUFFIX_RE = re.compile(r"\b(moorings?|mouillage|zmel|bojen|boyas|buoys?)\b", re.I)


def _fetch_bytes(url: str, timeout: int = 35) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _clean_site_name(raw: str) -> str:
    nm = clean_facility_name(raw or "")
    if not nm:
        return ""
    nm = re.sub(r"^\s*(courtesy\s+mooring\s*,?\s*|public\s+mooring\s*,?\s*)", "", nm, flags=re.I)
    nm = re.sub(r"\s*\|.*$", "", nm)
    nm = _TRAILING_BUOY_NUM_RE.sub("", nm).strip(" ,-_")
    nm = re.sub(r"\s+", " ", nm).strip()
    return nm


def parse_qld_qpws(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse Queensland QPWS Layer 20 GeoJSON into normalized raw mooring buoy records."""
    out: list[dict[str, Any]] = []
    for idx, feat in enumerate(doc.get("features") or []):
        props = feat.get("properties") or {}
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if len(coords) >= 2:
            lon, lat = float(coords[0]), float(coords[1])
        elif props.get("longitude_dd") is not None and props.get("latitude_dd") is not None:
            lon, lat = float(props["longitude_dd"]), float(props["latitude_dd"])
        else:
            continue
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            continue
        site = _clean_site_name(str(props.get("site") or props.get("site_and_mooring_reference_numb") or ""))
        loc = _clean_site_name(str(props.get("locality") or ""))
        name = site or loc
        oid = props.get("objectid") or props.get("globalid") or idx
        out.append(
            {
                "lat": lat,
                "lon": lon,
                "diag_m": 20.0,
                "bounds": (lon, lat, lon, lat),
                "name": name,
                "buoys": 1,
                "registry": "qld_qpws",
                "license": REGISTRIES["qld_qpws"]["license"],
                "attribution": REGISTRIES["qld_qpws"]["attribution"],
                "ref_id": f"qld_qpws/{oid}",
                "region": "AU-QLD",
            }
        )
    return out


def parse_nsw_maritime(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse Transport for NSW Public Moorings GeoJSON, keeping strictly Courtesy Moorings."""
    out: list[dict[str, Any]] = []
    for idx, feat in enumerate(doc.get("features") or []):
        props = feat.get("properties") or {}
        purpose = str(props.get("purpose") or "").strip().lower()
        cond = str(props.get("conditions_of_use") or "").strip().lower()
        desc = str(props.get("description") or "").strip()
        # Strictly exclude Police / Emergency / Prohibited moorings
        if "courtesy" not in purpose or "emergency" in purpose or "unauthorised use prohibited" in cond:
            continue
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        lon, lat = float(coords[0]), float(coords[1])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            continue
        name = _clean_site_name(desc)
        aid = props.get("maritime_asset_id") or idx
        out.append(
            {
                "lat": lat,
                "lon": lon,
                "diag_m": 20.0,
                "bounds": (lon, lat, lon, lat),
                "name": name,
                "buoys": 1,
                "registry": "nsw_maritime",
                "license": REGISTRIES["nsw_maritime"]["license"],
                "attribution": REGISTRIES["nsw_maritime"]["attribution"],
                "ref_id": f"nsw_maritime/{aid}",
                "region": "AU-NSW",
            }
        )
    return out


def parse_fr_zmel_zip(zip_bytes: bytes, registry_id: str) -> list[dict[str, Any]]:
    """Parse a French DDTM / municipal ZMEL ZIP archive (SHP or MapInfo TAB) in Lambert-93 -> WGS84."""
    meta_reg = REGISTRIES[registry_id]
    out: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        zp = pathlib.Path(tmp) / f"{registry_id}.zip"
        zp.write_bytes(zip_bytes)
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(pathlib.Path(tmp) / "ext")
        root = pathlib.Path(tmp) / "ext"
        vecs = list(root.rglob("*.shp")) + list(root.rglob("*.tab")) + list(root.rglob("*.TAB"))
        for vpath in vecs:
            info = pyogrio.read_info(vpath)
            crs_src = info.get("crs") or "EPSG:2154"
            to_wgs = Transformer.from_crs(crs_src, "EPSG:4326", always_xy=True).transform
            try:
                meta, _, geoms_wkb, cols = pyogrio.raw.read(vpath, encoding="utf-8")
            except UnicodeDecodeError:
                meta, _, geoms_wkb, cols = pyogrio.raw.read(vpath, encoding="latin1")
            fields = [str(f).lower() for f in meta["fields"]]
            geoms = shapely.from_wkb(geoms_wkb)
            for idx, g in enumerate(geoms):
                if g is None or g.is_empty:
                    continue
                row = {fields[ci]: (None if cols[ci][idx] is None else str(cols[ci][idx]).strip()) for ci in range(len(fields))}
                # Parse capacity (skip tiny individual private moorings < 5 boats where capacity is given)
                cap = 0
                for ck in ("capacite_bateaux_zmel", "capacite_bateaux", "capacite", "mouillages"):
                    val = row.get(ck)
                    if val and val not in ("None", "nan", ""):
                        try:
                            cap = max(cap, int(float(val)))
                        except ValueError:
                            pass
                if any(k in fields for k in ("capacite_bateaux_zmel", "capacite", "mouillages")) and 0 < cap < 5:
                    continue
                # Skip expired/inactive statuses if clearly marked
                statut = (row.get("statut") or "").lower()
                if any(bad in statut for bad in ("abrog", "supprim", "annul", "refus")):
                    continue

                g_wgs = shapely.transform(g, to_wgs, interleaved=False)
                pt = g_wgs.representative_point()
                lon, lat = float(pt.x), float(pt.y)
                if not (41.0 <= lat <= 51.5 and -6.0 <= lon <= 10.0):
                    continue
                b = g_wgs.bounds
                diag_m = hav_m(b[1], b[0], b[3], b[2])

                raw_nm = ""
                for nk in ("lieu_dit", "nom", "adresse", "nom_zmel", "commune"):
                    cand = (row.get(nk) or "").strip()
                    if cand and cand not in ("None", "nan") and not re.fullmatch(r"[A-Z0-9_-]+_\d+", cand):
                        raw_nm = cand
                        break
                comm = (row.get("commune") or "").strip()
                if not raw_nm and comm and comm not in ("None", "nan"):
                    raw_nm = comm
                nm = _clean_site_name(raw_nm)
                rid = row.get("code_zmel") or row.get("id") or row.get("gid") or idx
                out.append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "diag_m": max(30.0, min(600.0, diag_m)),
                        "bounds": b,
                        "name": nm,
                        "buoys": max(1, cap),
                        "registry": registry_id,
                        "license": meta_reg["license"],
                        "attribution": meta_reg["attribution"],
                        "ref_id": f"{registry_id}/{rid}",
                        "region": meta_reg["country"],
                    }
                )
    return out


def parse_es_balearics_posidonia(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse Balearic Islands IDEIB regulated Posidonia eco-mooring zones (polygons -> rep point)."""
    import shapely.geometry

    meta_reg = REGISTRIES["es_balearics_posidonia"]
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
        raw_nm = str(props.get("NOM") or props.get("nom") or "").strip()
        if raw_nm.isupper():
            raw_nm = " ".join(w.capitalize() if w.lower() not in ("de", "del", "dels", "la", "es", "sa", "ses", "a", "i") else w.lower() for w in raw_nm.split())
            if raw_nm:
                raw_nm = raw_nm[0].upper() + raw_nm[1:]
        nm = _clean_site_name(raw_nm)
        oid = props.get("OBJECTID_12") or props.get("OBJECTID") or idx
        out.append(
            {
                "lat": lat,
                "lon": lon,
                "diag_m": max(40.0, min(600.0, diag_m)),
                "bounds": b,
                "name": nm,
                "buoys": 10,
                "registry": "es_balearics_posidonia",
                "license": meta_reg["license"],
                "attribution": meta_reg["attribution"],
                "ref_id": f"es_balearics_posidonia/{oid}",
                "region": meta_reg["country"],
            }
        )
    return out


def parse_nl_friesland_marrekrite(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Parse Provincie Fryslân Marrekrite public moorings, keeping strictly mooring buoys (`SOORT == 'boei'`)."""
    meta_reg = REGISTRIES["nl_friesland_marrekrite"]
    out: list[dict[str, Any]] = []
    for idx, feat in enumerate(doc.get("features") or []):
        props = feat.get("properties") or {}
        soort = str(props.get("SOORT") or "").strip().lower()
        if soort != "boei":
            continue
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") or []
        if len(coords) >= 2 and geom.get("type") == "Point":
            lon, lat = float(coords[0]), float(coords[1])
        elif props.get("OBDEGREES") is not None and props.get("NLDEGREES") is not None:
            lon, lat = float(props["OBDEGREES"]), float(props["NLDEGREES"])
        else:
            continue
        if not (52.6 <= lat <= 53.6 and 5.0 <= lon <= 6.5):
            continue
        raw_nm = str(props.get("LOCATIE_NL") or props.get("LOCATIE_FR") or "").strip()
        nm = _clean_site_name(raw_nm)
        lid = props.get("LIGPLAATSID") or props.get("MARLISNR") or props.get("OBJECTID") or idx
        out.append(
            {
                "lat": lat,
                "lon": lon,
                "diag_m": 20.0,
                "bounds": (lon, lat, lon, lat),
                "name": nm,
                "buoys": 1,
                "registry": "nl_friesland_marrekrite",
                "license": meta_reg["license"],
                "attribution": meta_reg["attribution"],
                "ref_id": f"nl_friesland_marrekrite/{lid}",
                "region": meta_reg["country"],
            }
        )
    return out


def cluster_registry_moorings(raw_items: list[dict[str, Any]], *, merge_m: float = 340.0, same_name_m: float = 550.0) -> list[dict[str, Any]]:
    """Cluster individual official buoys/sub-zones in the same bay into canonical Mooring Field records."""
    if not raw_items:
        return []
    clusters = cluster_candidates(raw_items, merge_m=merge_m, same_name_m=same_name_m)
    records: list[dict[str, Any]] = []
    for grp in clusters:
        clat = sum(x["lat"] for x in grp) / len(grp)
        clon = sum(x["lon"] for x in grp) / len(grp)
        rep = min(grp, key=lambda x: hav_m(x["lat"], x["lon"], clat, clon))
        buoy_count = sum(int(x.get("buoys", 1)) for x in grp)
        usable = [x["name"] for x in grp if is_usable_facility_name(x.get("name", ""))]
        if usable:
            # Prefer shortest clean site name that appears most often in cluster
            counts: dict[str, int] = {}
            for u in usable:
                counts[u] = counts.get(u, 0) + 1
            base_nm = sorted(counts, key=lambda k: (-counts[k], len(k), k))[0]
            best_name = base_nm if _MOORING_SUFFIX_RE.search(base_nm) else f"{base_nm} Moorings"
            name_source = "official_registry"
        else:
            best_name = f"Official Mooring Field ({rep['region']})"
            name_source = "fallback"
        reg_ids = sorted({x["registry"] for x in grp})
        licenses = sorted({x["license"] for x in grp})
        attrs = sorted({x["attribution"] for x in grp})
        score = round(4.6 + min(1.4, 0.25 * math.log1p(buoy_count)), 2)
        records.append(
            {
                "lat": rep["lat"],
                "lon": rep["lon"],
                "name": best_name,
                "name_source": name_source,
                "score": score,
                "signals": [f"official_registry_{r}" for r in reg_ids],
                "coast_dist_m": 0.0,
                "buoy_count": buoy_count,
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
        "mooring",
        notice="Official government Open-Data mooring buoy registries (CC-BY-4.0 / Licence Ouverte 2.0).",
        disambiguate_direct=True,
    )
    by_key = {
        stable_id("moo", round(float(r["lat"]), 6), round(float(r["lon"]), 6)): r
        for r in records
    }
    for feat in fc["features"]:
        rec = by_key.get(feat["id"])
        if rec:
            feat["properties"]["buoy_count"] = rec.get("buoy_count", 1)
            feat["properties"]["license"] = rec.get("license", "")
            feat["properties"]["attribution"] = rec.get("attribution", "")
    return fc


# Default visitor-accessible public mooring registries (high precision, zero resident-only bloat).
# French DDTM ZMEL registries remain available via `--registries` when explicitly requested,
# since municipal ZMEL layers primarily catalog seasonal resident mooring zones.
DEFAULT_REGISTRIES: tuple[str, ...] = (
    "qld_qpws",
    "nsw_maritime",
    "es_balearics_posidonia",
    "nl_friesland_marrekrite",
)


def fetch_registries(
    registry_ids: list[str] | None = None,
    *,
    cache_dir: pathlib.Path | None = None,
    force: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fetch, cache, parse, and cluster all requested official mooring registries."""
    selected = registry_ids or list(DEFAULT_REGISTRIES)
    all_records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    for rid in selected:
        if rid not in REGISTRIES:
            raise ValueError(f"Unknown mooring registry: {rid}")
        cfg = REGISTRIES[rid]
        ext = ".zip" if cfg["kind"] == "zip_vector" else ".geojson"
        cpath = (cache_dir / f"{rid}{ext}") if cache_dir is not None else None
        if cpath is not None and cpath.exists() and not force:
            raw_bytes = cpath.read_bytes()
        else:
            raw_bytes = _fetch_bytes(cfg["url"])
            if cpath is not None:
                cpath.write_bytes(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()

        if rid == "qld_qpws":
            parsed = parse_qld_qpws(json.loads(raw_bytes))
        elif rid == "nsw_maritime":
            parsed = parse_nsw_maritime(json.loads(raw_bytes))
        elif rid == "es_balearics_posidonia":
            parsed = parse_es_balearics_posidonia(json.loads(raw_bytes))
        elif rid == "nl_friesland_marrekrite":
            parsed = parse_nl_friesland_marrekrite(json.loads(raw_bytes))
        elif cfg["kind"] == "zip_vector":
            parsed = parse_fr_zmel_zip(raw_bytes, rid)
        else:
            raise ValueError(f"Unhandled registry kind for {rid}")

        clustered = cluster_registry_moorings(parsed)
        stats[rid] = {
            "raw_items": len(parsed),
            "clustered_fields": len(clustered),
            "license": cfg["license"],
            "sha256": sha[:16],
        }
        all_records.extend(clustered)

    # Deduplicate any overlapping records across adjacent regional registries using exact haversine
    deduped: list[dict[str, Any]] = []
    for rec in sorted(all_records, key=lambda r: (-float(r["score"]), r["lat"], r["lon"])):
        if any(hav_m(rec["lat"], rec["lon"], k["lat"], k["lon"]) < 250.0 for k in deduped):
            continue
        deduped.append(rec)
    fc = build_feature_collection(deduped)
    return fc, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch official government Open-Data mooring buoy registries.")
    ap.add_argument(
        "--registries",
        default=",".join(DEFAULT_REGISTRIES),
        help=f"Comma-separated registries (default: {','.join(DEFAULT_REGISTRIES)}; all: {','.join(REGISTRIES.keys())})",
    )
    ap.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=pathlib.Path("data/open-anchorages/mooring_registries_cache"),
    )
    ap.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("tools/open-anchorages/enrichment/official-moorings-odbl.geojson"),
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    rids = [x.strip() for x in args.registries.split(",") if x.strip()]
    fc, stats = fetch_registries(rids, cache_dir=args.cache_dir, force=args.force)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fc, indent=1, ensure_ascii=False) + "\n")
    print(f"Wrote {len(fc['features'])} official mooring fields -> {args.out}")
    for rid, st in stats.items():
        print(f"  {rid:20s}: {st['raw_items']:4d} raw -> {st['clustered_fields']:4d} fields ({st['license']}, sha={st['sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
