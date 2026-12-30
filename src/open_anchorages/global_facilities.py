#!/usr/bin/env python3
"""Zero-Overpass global Planet-PBF extractor & parallel runner for Marinas/Harbours and Dry Docks/Boatyards.

Streams a regional or planetary `.osm.pbf` once via `osmium tags-filter` + `osmium export`
with bounded RAM (<600 MB), slices all facility, place, and waterway elements into canonical
2-degree coastal tiles (matching the exact Overpass `out bb tags;` schema consumed by
`discover_marinas.py` and `discover_boatyards.py`), extracts per-tile sea-coastline rings
directly from `land_polygons.shp`, optionally fuses official US NOAA S-57 ENC layers from
`All_ENCs.zip`, runs discovery in parallel across all CPU cores, performs cross-tile boundary
deduplication, and validates strict Quality Gates.
"""

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyogrio
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import shape

from open_anchorages import discover_boatyards as by
from open_anchorages import discover_marinas as mar
from open_anchorages import discover_moorings as dm
from open_anchorages.facility_common import hav_m, norm_tokens, quality_gates, to_feature_collection

FACILITY_OSMIUM_FILTERS = [
    # Marinas, harbours, piers, breakwaters, seamarks, clubs
    "nwr/leisure=marina,slipway",
    "nwr/harbour",
    "nwr/landuse=harbour,port,industrial,military",
    "nwr/seamark:type=harbour,small_craft_facility,berth,mooring,light_minor",
    "nwr/amenity=harbourmaster,harbor_master,boat_storage,boat_rental,ferry_terminal",
    "nwr/club=sailing,yacht,boating,marine",
    "nwr/waterway=dock,fuel,boatyard",
    "w/man_made=pier,breakwater",
    "nwr/building=boathouse",
    # Dry docks, boatyards, shipyards, cranes, boatbuilders, marine repair
    "nwr/industrial=shipyard,boatyard,ship_building,boat_building,marine",
    "nwr/dock=drydock,floating,graving,tidal,wet_dock",
    "nwr/man_made=crane",
    "nwr/craft=boatbuilder,shipwright,sailmaker,rigger,marine_mechanic",
    "nwr/shop=boat,marine,chandlery",
    "nwr/service:boat:repair",
    "nwr/service:yacht:repair",
    "nwr/boat:repair",
    "nwr/repair=boat,yacht,ship,marine,hull",
    # Places & waterways for SpatialNamer and CoastProximity (including wide river/estuary/lagoon banks)
    "nwr/place=town,village,hamlet,suburb,quarter,neighbourhood,locality,island,islet,city",
    "nwr/natural=bay,cove,cape,peninsula,strait",
    "w/waterway=river,canal,fairway",
    "wr/water=river,tidal,estuary,lagoon,harbour,basin,dock,lake,canal",
]

_PLACE_VALUES = frozenset({
    "town", "village", "hamlet", "suburb", "quarter", "neighbourhood",
    "locality", "island", "islet", "city",
})
_NAT_PLACE_VALUES = frozenset({"bay", "cove", "cape", "peninsula", "strait"})
_WATERWAY_COAST_VALUES = frozenset({"river", "canal", "fairway", "dock"})


def _classify_feature(tags, geom_type):
    """Classify a PBF GeoJSON feature into any of ('fac', 'places', 'water')."""
    out = []
    if not tags:
        return out
    is_way = geom_type in ("LineString", "Polygon", "MultiLineString", "MultiPolygon")
    is_poly = geom_type in ("Polygon", "MultiPolygon")
    hw = tags.get("highway")

    # Skip roads/railways unless explicitly tagged as slipway or pedestrian pier (many piers carry highway=footway)
    if hw and tags.get("leisure") != "slipway" and tags.get("man_made") != "pier":
        return out

    # 1. Facility elements (marinas, harbours, breakwaters, piers, boatyards, cranes, exclusions)
    if (
        tags.get("leisure") in ("marina", "slipway")
        or tags.get("harbour")
        or tags.get("landuse") in ("harbour", "port", "industrial", "military")
        or tags.get("seamark:type") in ("harbour", "small_craft_facility", "berth", "mooring", "light_minor")
        or tags.get("amenity") in ("harbourmaster", "harbor_master", "boat_storage", "boat_rental", "ferry_terminal")
        or tags.get("club") in ("sailing", "yacht", "boating", "marine")
        or tags.get("waterway") in ("dock", "fuel", "boatyard")
        or (is_way and tags.get("man_made") in ("pier", "breakwater"))
        or tags.get("building") == "boathouse"
        or tags.get("industrial") in ("shipyard", "boatyard", "ship_building", "boat_building", "marine")
        or tags.get("dock") in ("drydock", "floating", "graving", "tidal", "wet_dock")
        or tags.get("man_made") == "crane"
        or tags.get("craft") in ("boatbuilder", "shipwright", "sailmaker", "rigger", "marine_mechanic")
        or tags.get("shop") in ("boat", "marine", "chandlery")
        or "service:boat:repair" in tags
        or "service:yacht:repair" in tags
        or "boat:repair" in tags
        or any(tok in str(tags.get("repair", "")).lower() for tok in ("boat", "yacht", "ship", "marine", "hull"))
    ):
        # Skip huge anonymous industrial polygons with no name/maritime tag to keep spool compact
        if tags.get("landuse") == "industrial" and not (
            tags.get("name") or tags.get("industrial") or tags.get("harbour")
            or tags.get("waterway") or tags.get("man_made")
        ):
            pass
        else:
            out.append("fac")

    # 2. Named geographic places for SpatialNamer
    has_name = bool(tags.get("name") or tags.get("name:en") or tags.get("int_name"))
    if has_name and (
        tags.get("place") in _PLACE_VALUES
        or tags.get("natural") in _NAT_PLACE_VALUES
        or tags.get("harbour")
        or tags.get("landuse") in ("harbour", "port")
        or (is_way and tags.get("waterway") in ("river", "canal"))
    ):
        out.append("places")

    # 3. Navigable waterways (river, canal, fairway, dock) + wide river/estuary/lagoon/lake banks for CoastProximity
    if is_way and tags.get("waterway") in _WATERWAY_COAST_VALUES and not is_poly:
        out.append("water")
    elif is_poly and tags.get("natural") == "water" and tags.get("water") in (
        "river", "tidal", "estuary", "lagoon", "harbour", "basin", "dock", "lake", "canal"
    ):
        out.append("water")

    return out


def _to_facility_element(fid, osm_type, tags, geom):
    """Build exact Overpass `out bb tags;` compatible element dict from a Shapely geometry."""
    gtype = geom.geom_type
    el_type = {"n": "node", "w": "way", "r": "relation"}.get(str(osm_type)[:1].lower(), "way")
    if gtype == "Point":
        return {
            "type": "node",
            "id": fid,
            "lat": round(float(geom.y), 6),
            "lon": round(float(geom.x), 6),
            "tags": tags,
        }
    minx, miny, maxx, maxy = geom.bounds
    t_out = tags
    if gtype in ("Polygon", "MultiPolygon") and tags.get("man_made") in ("pier", "breakwater") and "area" not in tags:
        t_out = dict(tags, area="yes")
    el = {
        "type": el_type if el_type in ("way", "relation") else "way",
        "id": fid,
        "bounds": {
            "minlat": round(float(miny), 6),
            "minlon": round(float(minx), 6),
            "maxlat": round(float(maxy), 6),
            "maxlon": round(float(maxx), 6),
        },
        "tags": t_out,
    }
    # Preserve actual polygon perimeter for coastal harbour/marina water basins so L-shaped lagoons
    # never turn their bounding box into fake coastline over land.
    if gtype in ("Polygon", "MultiPolygon") and tags.get("natural") == "water" and (
        tags.get("harbour") or tags.get("leisure") == "marina" or tags.get("water") in ("harbour", "basin", "dock", "lagoon")
    ):
        poly = geom if gtype == "Polygon" else max(geom.geoms, key=lambda g: g.area)
        rc = list(poly.exterior.coords)
        if len(rc) > 80:
            step = max(1, len(rc) // 80)
            rc = rc[::step] + ([rc[-1]] if rc[-1] != rc[::step][-1] else [])
        el["pts"] = [[round(float(y), 5), round(float(x), 5)] for x, y in rc]
    return el


def _to_water_line(tags, geom):
    ww = tags.get("waterway") or tags.get("water") or "river"
    # Reject tiny non-navigable inland ponds (< ~0.20 km², ~2e-5 sq deg) while keeping real cruising lakes
    if ww == "lake" and geom.geom_type in ("Polygon", "MultiPolygon") and geom.area < 2e-5:
        return None
    tier = "sea" if ww in ("fairway", "dock", "tidal", "estuary", "harbour", "basin", "lagoon") else "inland"
    coords = []
    if geom.geom_type == "LineString":
        coords = list(geom.coords)
    elif geom.geom_type == "MultiLineString" and geom.geoms:
        coords = list(geom.geoms[0].coords)
    elif geom.geom_type == "Polygon":
        coords = list(geom.exterior.coords)
    elif geom.geom_type == "MultiPolygon" and geom.geoms:
        coords = list(max(geom.geoms, key=lambda g: g.area).exterior.coords)
    if len(coords) < 2:
        return None
    pts = [[round(float(y), 5), round(float(x), 5)] for x, y in coords]
    if len(pts) > 80:
        step = max(1, len(pts) // 80)
        pts = pts[::step] + ([pts[-1]] if pts[-1] != pts[::step][-1] else [])
    rec = {"tier": tier, "kind": ww, "pts": pts}
    if ww == "canal" and tags.get("boat") != "no" and (
        tags.get("cemt") or tags.get("seamark:type") or tags.get("ship") == "yes" or tags.get("motorboat") == "yes"
    ):
        rec["navigable"] = True
    return rec


def filter_pbf_facilities(pbf_path, out_geojsonseq, save_filtered_pbf=None):
    """Run `osmium tags-filter` + `osmium export` once over planet/regional PBF."""
    if not shutil.which("osmium"):
        raise RuntimeError("`osmium` CLI not found.")
    filtered_pbf = Path(save_filtered_pbf) if save_filtered_pbf else out_geojsonseq.with_suffix(".fac.osm.pbf")
    if not (save_filtered_pbf and filtered_pbf.exists()):
        cmd1 = ["osmium", "tags-filter", "-O", str(pbf_path), *FACILITY_OSMIUM_FILTERS, "-o", str(filtered_pbf)]
        subprocess.run(cmd1, check=True)
    cmd2 = [
        "osmium", "export", "-O", "-f", "geojsonseq",
        "-a", "id,type",
        str(filtered_pbf), "-o", str(out_geojsonseq),
    ]
    subprocess.run(cmd2, check=True)
    if not save_filtered_pbf:
        filtered_pbf.unlink(missing_ok=True)
    return out_geojsonseq


def slice_facilities_geojsonseq(geojsonseq_path, tiles, out_dir, flush_every=50000):
    """Stream facility GeoJSONSeq once into per-tile JSONs (`fac`, `places`, `water`)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spool_dir = out_dir / "_spool"
    if spool_dir.exists():
        shutil.rmtree(spool_dir)
    spool_dir.mkdir(parents=True, exist_ok=True)

    # Padded 2-degree coastal tiles (+0.12 deg halo for cross-border piers/places)
    tile_polys = []
    tile_ids = []
    for t in tiles:
        w, s, e, n = t["core"]
        pad = 0.12
        tile_polys.append(shapely.box(max(-180.0, w - pad), max(-85.0, s - pad), min(180.0, e + pad), min(85.0, n + pad)))
        tile_ids.append(t["id"])
    tile_tree = shapely.STRtree(tile_polys)

    buckets = defaultdict(list)
    buffered = 0
    seen = 0

    def _flush():
        nonlocal buffered
        for (tid, layer), lines in buckets.items():
            sp = spool_dir / f"{tid}__{layer}.jsonl"
            with sp.open("a", encoding="utf-8") as sf:
                sf.writelines(lines)
        buckets.clear()
        buffered = 0

    with Path(geojsonseq_path).open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.lstrip("\x1e").strip()
            if not line:
                continue
            feat = json.loads(line)
            props = feat.get("properties") or {}
            geom_json = feat.get("geometry")
            if not geom_json:
                continue
            tags = {k: v for k, v in props.items() if not k.startswith("@") and v is not None}
            layers = _classify_feature(tags, geom_json["type"])
            if not layers:
                continue
            geom = shape(geom_json)
            if geom.is_empty:
                continue
            hits = tile_tree.query(geom, predicate="intersects")
            if not len(hits):
                continue
            fid = props.get("@id", line_no)
            otype = props.get("@type", "way")
            seen += 1

            for layer in layers:
                if layer == "water":
                    wl = _to_water_line(tags, geom)
                    if wl is None:
                        continue
                    enc = json.dumps(wl, separators=(",", ":"), ensure_ascii=False) + "\n"
                elif layer == "places":
                    pt = geom.representative_point()
                    el = {
                        "type": "node",
                        "id": fid,
                        "lat": round(float(pt.y), 6),
                        "lon": round(float(pt.x), 6),
                        "tags": tags,
                    }
                    enc = json.dumps(el, separators=(",", ":"), ensure_ascii=False) + "\n"
                else:
                    el = _to_facility_element(fid, otype, tags, geom)
                    enc = json.dumps(el, separators=(",", ":"), ensure_ascii=False) + "\n"
                for ti in hits:
                    buckets[(tile_ids[int(ti)], layer)].append(enc)
                    buffered += 1
            if buffered >= flush_every:
                _flush()
    if buffered:
        _flush()

    written = 0
    for t in tiles:
        tid = t["id"]
        tdir = out_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        for layer in ("fac", "places", "water"):
            sp = spool_dir / f"{tid}__{layer}.jsonl"
            items = []
            if sp.exists():
                with sp.open("r", encoding="utf-8") as sf:
                    items = [json.loads(ln) for ln in sf if ln.strip()]
                sp.unlink(missing_ok=True)
            key = "lines" if layer == "water" else "elements"
            (tdir / f"{layer}_{tid}.json").write_text(
                json.dumps({key: items}, separators=(",", ":"), ensure_ascii=False)
            )
            written += 1
    shutil.rmtree(spool_dir, ignore_errors=True)
    return seen, written


def extract_noaa_encs_to_tiles(enc_zip_path, tiles, out_dir):
    """Extract official US NOAA S-57 ENC marina/boatyard layers from `All_ENCs.zip` into matching tiles."""
    enc_zip_path = Path(enc_zip_path)
    if not enc_zip_path.exists():
        return 0
    out_dir = Path(out_dir)
    tile_polys = [shapely.box(*t["padded"]) for t in tiles]
    tile_ids = [t["id"] for t in tiles]
    tile_tree = shapely.STRtree(tile_polys)
    per_tile = defaultdict(list)
    layers_want = ("HRBFAC", "SMCFAC", "PONTON", "DRYDOC", "GRIDRN", "CRANES")
    total_feats = 0

    with zipfile.ZipFile(enc_zip_path) as zf:
        cells = [m for m in zf.namelist() if m.lower().endswith(".000") and "/US" in f"/{m}"]
        for member in cells:
            cell_name = Path(member).stem
            vsi = f"/vsizip/{enc_zip_path}/{member}"
            try:
                avail = {row[0] for row in pyogrio.list_layers(vsi)}
            except Exception:
                continue
            for lyr in layers_want:
                if lyr not in avail:
                    continue
                try:
                    _, _, geoms_wkb, fields = pyogrio.raw.read(vsi, layer=lyr)
                except Exception:
                    continue
                if len(geoms_wkb) == 0:
                    continue
                geoms = shapely.from_wkb(geoms_wkb)
                cols = list(pyogrio.read_info(vsi, layer=lyr)["fields"])
                for idx, g in enumerate(geoms):
                    if g is None or g.is_empty:
                        continue
                    pt = g.representative_point()
                    lon, lat = float(pt.x), float(pt.y)
                    props = {}
                    for ci, col in enumerate(cols):
                        if col in ("OBJNAM", "CATHAF", "CATSCF", "CATCRN"):
                            val = fields[ci][idx]
                            if val is not None and str(val) not in ("", "None", "nan"):
                                props[col] = str(val)
                    feat = {"cell": cell_name, "layer": lyr, "lat": round(lat, 6), "lon": round(lon, 6), "props": props}
                    for ti in tile_tree.query(pt, predicate="intersects"):
                        per_tile[tile_ids[int(ti)]].append(feat)
                    total_feats += 1

    for tid, feats in per_tile.items():
        tdir = out_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"enc_{tid}.json").write_text(json.dumps({"features": feats}, separators=(",", ":")))
    return total_feats


def extract_noaa_enc_moorings_to_tiles(enc_zip_path, tiles, out_dir):
    """Extract official US NOAA S-57 ENC mooring buoys (`MORFAC` `CATMOR=7`, non-private)
    and small-craft mooring areas (`ACHARE` `CATACH=8`) into per-tile `enc_moor_<tid>.json`."""
    enc_zip_path = Path(enc_zip_path)
    if not enc_zip_path.exists():
        return 0
    out_dir = Path(out_dir)
    tile_polys = [shapely.box(*t["padded"]) for t in tiles]
    tile_ids = [t["id"] for t in tiles]
    tile_tree = shapely.STRtree(tile_polys)
    per_tile = defaultdict(list)
    layers_want = ("MORFAC", "ACHARE")
    fields_want = ("OBJNAM", "INFORM", "CATMOR", "CATACH", "STATUS", "NOBJNM")
    total_feats = 0

    with zipfile.ZipFile(enc_zip_path) as zf:
        cells = [m for m in zf.namelist() if m.lower().endswith(".000") and "/US" in f"/{m}"]
        for member in cells:
            cell_name = Path(member).stem
            vsi = f"/vsizip/{enc_zip_path}/{member}"
            try:
                avail = {row[0] for row in pyogrio.list_layers(vsi)}
            except Exception:
                continue
            for lyr in layers_want:
                if lyr not in avail:
                    continue
                try:
                    _, _, geoms_wkb, fields = pyogrio.raw.read(vsi, layer=lyr)
                except Exception:
                    continue
                if len(geoms_wkb) == 0:
                    continue
                geoms = shapely.from_wkb(geoms_wkb)
                cols = list(pyogrio.read_info(vsi, layer=lyr)["fields"])
                for idx, g in enumerate(geoms):
                    if g is None or g.is_empty:
                        continue
                    props = {}
                    for ci, col in enumerate(cols):
                        if col in fields_want:
                            val = fields[ci][idx]
                            if val is not None and str(val) not in ("", "None", "nan"):
                                props[col] = str(val)
                    if lyr == "MORFAC":
                        cm = props.get("CATMOR", "")
                        if cm != "7" and "'7'" not in cm:
                            continue
                    elif lyr == "ACHARE":
                        ca = props.get("CATACH", "")
                        txt = f"{props.get('OBJNAM','')} {props.get('INFORM','')}".lower()
                        if ca != "8" and "'8'" not in ca and '"8"' not in ca and "mooring" not in txt:
                            continue
                    pt = g.representative_point()
                    lon, lat = float(pt.x), float(pt.y)
                    b = g.bounds
                    feat = {
                        "cell": cell_name, "layer": lyr,
                        "lat": round(lat, 6), "lon": round(lon, 6),
                        "bbox": [round(float(x), 6) for x in b],
                        "props": props,
                    }
                    for ti in tile_tree.query(pt, predicate="intersects"):
                        per_tile[tile_ids[int(ti)]].append(feat)
                    total_feats += 1

    for tid, feats in per_tile.items():
        tdir = out_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"enc_moor_{tid}.json").write_text(json.dumps({"features": feats}, separators=(",", ":")))
    return total_feats


def slice_mooring_extras_from_pbf(pbf_path, tiles, out_dir):
    """Slice mooring-specific OSM elements (`seamark:type=anchorage|restricted_area|mooring`,
    `mooring=buoy|buoys|visitor|guests`, `amenity|leisure=mooring`) from an OSM PBF (e.g.
    `maritime-planet.osm.pbf`) into per-tile `moor_<tid>.json`."""
    pbf_path = Path(pbf_path)
    out_dir = Path(out_dir)
    if not pbf_path.exists():
        return 0
    if not shutil.which("osmium"):
        raise RuntimeError("`osmium` CLI not found.")
    tmp_pbf = out_dir / "_moor_tmp.osm.pbf"
    tmp_gseq = out_dir / "_moor_tmp.geojsonseq"
    filters = [
        "nwr/seamark:type=anchorage,restricted_area,mooring",
        "nwr/mooring=buoy,buoys,visitor,guests",
        "nwr/amenity=mooring",
        "nwr/leisure=mooring",
    ]
    subprocess.run(["osmium", "tags-filter", "-O", str(pbf_path), *filters, "-o", str(tmp_pbf)], check=True)
    subprocess.run(["osmium", "export", "-O", "-f", "geojsonseq", "-a", "id,type", str(tmp_pbf), "-o", str(tmp_gseq)], check=True)
    tmp_pbf.unlink(missing_ok=True)

    tile_polys = [shapely.box(*t["padded"]) for t in tiles]
    tile_ids = [t["id"] for t in tiles]
    tile_tree = shapely.STRtree(tile_polys)
    per_tile = defaultdict(list)
    seen = 0
    with tmp_gseq.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            line = raw.lstrip("\x1e").strip()
            if not line:
                continue
            feat = json.loads(line)
            props = feat.get("properties") or {}
            geom_json = feat.get("geometry")
            if not geom_json:
                continue
            tags = {k: v for k, v in props.items() if not k.startswith("@") and v is not None}
            # Keep only mooring-relevant features (drop generic anchorages without mooring category/name)
            st = (tags.get("seamark:type") or "").lower()
            ac = (tags.get("seamark:anchorage:category") or "").lower()
            mo = (tags.get("mooring") or "").lower()
            nm = (tags.get("name") or tags.get("seamark:name") or "").lower()
            if st == "anchorage" and "mooring" not in ac and "buoy" not in ac and not dm.MOORING_FIELD_NAME_RE.search(nm):
                continue
            if st == "restricted_area" and not dm.MOORING_FIELD_NAME_RE.search(nm):
                continue
            if st == "mooring" and (tags.get("seamark:mooring:category") or "").lower() in dm.EXCL_MOORING_CATS:
                continue
            geom = shape(geom_json)
            if geom.is_empty:
                continue
            hits = tile_tree.query(geom, predicate="intersects")
            if not len(hits):
                continue
            el = _to_facility_element(props.get("@id", line_no), props.get("@type", "node"), tags, geom)
            for ti in hits:
                per_tile[tile_ids[int(ti)]].append(el)
            seen += 1
    tmp_gseq.unlink(missing_ok=True)
    for tid, els in per_tile.items():
        tdir = out_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"moor_{tid}.json").write_text(json.dumps({"elements": els}, separators=(",", ":"), ensure_ascii=False))
    return seen


def slice_overture_jsonl_to_tiles(overture_jsonl, tiles, out_dir):
    """Slice global maritime Overture Maps Places JSONL into per-tile `overture_<tid>.json`."""
    overture_jsonl = Path(overture_jsonl)
    if not overture_jsonl.exists():
        return 0
    out_dir = Path(out_dir)
    tile_polys = [shapely.box(*t["padded"]) for t in tiles]
    tile_ids = [t["id"] for t in tiles]
    tile_tree = shapely.STRtree(tile_polys)
    per_tile = defaultdict(list)
    seen = 0
    with overture_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            f = json.loads(line)
            pt = shapely.Point(float(f["lon"]), float(f["lat"]))
            hits = tile_tree.query(pt, predicate="intersects")
            for ti in hits:
                per_tile[tile_ids[int(ti)]].append(f)
            if len(hits):
                seen += 1
    for tid, feats in per_tile.items():
        tdir = out_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"overture_{tid}.json").write_text(json.dumps({"features": feats}, separators=(",", ":"), ensure_ascii=False))
    return seen


def slice_mooring_registries_to_tiles(registry_geojson, tiles, out_dir):
    """Slice official government Open-Data mooring registry GeoJSON into per-tile `reg_moor_<tid>.json`."""
    return _slice_registry_geojson_to_tiles(registry_geojson, tiles, out_dir, prefix="reg_moor")


def slice_boatyard_registries_to_tiles(registry_geojson, tiles, out_dir):
    """Slice official government Open-Data boatyard registry GeoJSON into per-tile `reg_by_<tid>.json`."""
    return _slice_registry_geojson_to_tiles(registry_geojson, tiles, out_dir, prefix="reg_by")


def _slice_registry_geojson_to_tiles(registry_geojson, tiles, out_dir, prefix="reg_moor"):
    registry_geojson = Path(registry_geojson)
    if not registry_geojson.exists():
        return 0
    doc = json.loads(registry_geojson.read_bytes())
    out_dir = Path(out_dir)
    tile_polys = [shapely.box(*t["padded"]) for t in tiles]
    tile_ids = [t["id"] for t in tiles]
    tile_tree = shapely.STRtree(tile_polys)
    per_tile = defaultdict(list)
    seen = 0
    for f in doc.get("features") or []:
        coords = (f.get("geometry") or {}).get("coordinates") or []
        if len(coords) < 2:
            continue
        pt = shapely.Point(float(coords[0]), float(coords[1]))
        hits = tile_tree.query(pt, predicate="intersects")
        for ti in hits:
            per_tile[tile_ids[int(ti)]].append(f)
        if len(hits):
            seen += 1
    for tid, feats in per_tile.items():
        tdir = out_dir / tid
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / f"{prefix}_{tid}.json").write_text(
            json.dumps({"type": "FeatureCollection", "features": feats}, separators=(",", ":"), ensure_ascii=False)
        )
    return seen


def _coast_from_land_shp(land_shp, bbox, water_lines):
    """Build exact `coast_doc` for a tile from OSM `land_polygons.shp` + sliced river/canal ways.

    Dissolves `land-polygons-split-4326` polygons via `shapely.unary_union` before extracting
    coastline rings so internal 1-deg tile-split cut seams across inland continents are NEVER
    mistaken for real coastline. Fails loudly if the shapefile cannot be read.
    """
    w, s, e, n = bbox
    pad = 0.08
    lines = list(water_lines)
    _, _, geoms_wkb, _ = pyogrio.raw.read(
        land_shp,
        bbox=(max(-180.0, w - pad), max(-85.0, s - pad), min(180.0, e + pad), min(85.0, n + pad)),
        columns=[],
    )
    raw_polys = []
    for g in shapely.from_wkb(geoms_wkb):
        if g is None or g.is_empty:
            continue
        if g.geom_type == "MultiPolygon":
            raw_polys.extend(g.geoms)
        elif g.geom_type == "Polygon":
            raw_polys.append(g)

    if raw_polys:
        merged = shapely.unary_union(raw_polys)
        polys = list(merged.geoms) if merged.geom_type == "MultiPolygon" else ([merged] if merged.geom_type == "Polygon" else [])
        # Keep only segments near the tile (+0.05 deg halo); outer perimeter of the dissolved
        # split-tile union lies >= 0.08 deg outside the tile core and is excluded cleanly.
        keep_w, keep_s, keep_e, keep_n = w - 0.05, s - 0.05, e + 0.05, n + 0.05
        for p in polys:
            for ring in [p.exterior, *list(p.interiors)]:
                coords = list(ring.coords)
                if len(coords) < 2:
                    continue
                seg = []
                for x, y in coords:
                    if keep_w <= x <= keep_e and keep_s <= y <= keep_n:
                        seg.append([round(float(y), 5), round(float(x), 5)])
                    else:
                        if len(seg) >= 2:
                            lines.append({"tier": "sea", "kind": "coastline", "pts": seg})
                        seg = []
                if len(seg) >= 2:
                    lines.append({"tier": "sea", "kind": "coastline", "pts": seg})
    return {"bbox": bbox, "lines": lines}


def _extract_harbour_basin_lines(fac_doc, base_coast_doc, max_sea_dist_m=1500.0):
    """Add exterior perimeters of coastal dredged harbour/marina water basins (`natural=water`
    with `harbour=yes`, `leisure=marina`, or `water=harbour|basin|dock`) within `max_sea_dist_m`
    of the outer coastline so yards inside dredged entrance channels (e.g. Sopromar Lagos,
    Port Napoleon) measure true waterfront proximity without admitting inland lakes."""
    if not fac_doc:
        return []
    base_coast = None
    out = []
    for el in fac_doc.get("elements", []):
        bb = el.get("bounds")
        if not bb:
            continue
        tg = el.get("tags") or {}
        is_basin = (
            tg.get("natural") == "water"
            and (
                tg.get("harbour")
                or tg.get("leisure") == "marina"
                or tg.get("water") in ("harbour", "basin", "dock", "lagoon")
            )
        )
        if not is_basin:
            continue
        if base_coast is None:
            from facility_common import CoastProximity
            base_coast = CoastProximity(base_coast_doc)
        w, s, e, n = float(bb["minlon"]), float(bb["minlat"]), float(bb["maxlon"]), float(bb["maxlat"])
        if base_coast.bbox_dist_m((w, s, e, n)) > max_sea_dist_m:
            continue
        pts = el.get("pts")
        if pts and len(pts) >= 3:
            out.append({"tier": "sea", "kind": "harbour_basin", "pts": pts})
        elif max(hav_m(s, w, s, e), hav_m(s, w, n, w)) <= 600.0:
            # Fallback to bbox only for compact basins (< 600 m) lacking stored polygon coordinates
            out.append({
                "tier": "sea",
                "kind": "harbour_basin",
                "pts": [[s, w], [s, e], [n, e], [n, w], [s, w]],
            })
    return out


def _process_tile_worker(args):
    tile, fac_tiles_dir, land_shp = args
    tid = tile["id"]
    w, s, e, n = tile["core"]
    tdir = Path(fac_tiles_dir) / tid
    fac_p = tdir / f"fac_{tid}.json"
    moor_p = tdir / f"moor_{tid}.json"
    ov_p = tdir / f"overture_{tid}.json"
    enc_moor_p = tdir / f"enc_moor_{tid}.json"
    reg_moor_p = tdir / f"reg_moor_{tid}.json"
    reg_by_p = tdir / f"reg_by_{tid}.json"
    if (
        not fac_p.exists()
        and not ov_p.exists()
        and not moor_p.exists()
        and not enc_moor_p.exists()
        and not reg_moor_p.exists()
        and not reg_by_p.exists()
    ):
        return tid, [], [], [], None
    try:
        fac_doc = json.loads(fac_p.read_bytes()) if fac_p.exists() else {"elements": []}
        places_p = tdir / f"places_{tid}.json"
        places_doc = json.loads(places_p.read_bytes()) if places_p.exists() else None
        water_p = tdir / f"water_{tid}.json"
        water_lines = json.loads(water_p.read_bytes()).get("lines", []) if water_p.exists() else []
        enc_p = tdir / f"enc_{tid}.json"
        enc_doc = json.loads(enc_p.read_bytes()) if enc_p.exists() else None
        enc_moor_doc = json.loads(enc_moor_p.read_bytes()) if enc_moor_p.exists() else None
        reg_moor_doc = json.loads(reg_moor_p.read_bytes()) if reg_moor_p.exists() else None
        reg_by_doc = json.loads(reg_by_p.read_bytes()) if reg_by_p.exists() else None
        overture_doc = json.loads(ov_p.read_bytes()) if ov_p.exists() else None
        coast_doc = _coast_from_land_shp(land_shp, [w, s, e, n], water_lines)
        basin_lines = _extract_harbour_basin_lines(fac_doc, coast_doc)
        # Official hydrographic ENC marina/pontoon features prove navigable waterfront on wide tidal
        # rivers/estuaries (e.g. Hudson River, Wando River) where land_polygons lacks the river.
        enc_water = []
        if enc_doc:
            for ef in enc_doc.get("features") or []:
                elat, elon = float(ef["lat"]), float(ef["lon"])
                enc_water.append({"tier": "sea", "kind": "enc_water", "pts": [[elat, elon], [elat + 1e-4, elon + 1e-4]]})
        if basin_lines or enc_water:
            coast_doc = {"bbox": coast_doc["bbox"], "lines": coast_doc["lines"] + basin_lines + enc_water}

        marinas = mar.discover_marinas_region(
            fac_doc, coast_doc, region=tid, enc_doc=enc_doc, places_doc=places_doc, overture_doc=overture_doc
        )
        boatyards = by.discover_boatyards_region(
            fac_doc,
            coast_doc,
            region=tid,
            enc_doc=enc_doc,
            places_doc=places_doc,
            overture_doc=overture_doc,
            registry_doc=reg_by_doc,
        )

        # Combine mooring elements from fac_<tid>.json and moor_<tid>.json (deduped by type/id)
        moor_els = []
        seen_m = set()
        for src_els in (
            fac_doc.get("elements", []),
            json.loads(moor_p.read_bytes()).get("elements", []) if moor_p.exists() else [],
        ):
            for el in src_els:
                tg = el.get("tags") or {}
                nm = str(tg.get("name") or tg.get("name:en") or tg.get("name:fr") or "")
                if (
                    tg.get("seamark:type") in ("mooring", "anchorage", "restricted_area")
                    or tg.get("mooring")
                    or tg.get("amenity") == "mooring"
                    or tg.get("leisure") == "mooring"
                    or (tg.get("leisure") == "marina" and nm and dm.MOORING_FIELD_NAME_RE.search(nm))
                ):
                    k = (el.get("type"), el.get("id"))
                    if k not in seen_m:
                        seen_m.add(k)
                        moor_els.append(el)
        moorings = dm.discover_moorings_region(
            {"elements": moor_els},
            coast_doc,
            fac_doc=fac_doc,
            places_doc=places_doc,
            enc_moor_doc=enc_moor_doc,
            overture_doc=overture_doc,
            registry_doc=reg_moor_doc,
            region=tid,
        )

        # Keep only pins inside canonical core [w, e) x [s, n)
        mar_core = [r for r in marinas if w <= r["lon"] < e and s <= r["lat"] < n]
        by_core = [r for r in boatyards if w <= r["lon"] < e and s <= r["lat"] < n]
        moor_core = [r for r in moorings if w <= r["lon"] < e and s <= r["lat"] < n]
        return tid, mar_core, by_core, moor_core, None
    except Exception as exc:
        return tid, [], [], [], str(exc)


def deduplicate_global_records(records, merge_m=165.0, same_name_m=420.0):
    """Cross-tile global deduplication using 3D ECEF KD-tree (exact across antimeridian & poles)."""
    if not records:
        return []
    recs = sorted(records, key=lambda r: (r.get("name_source") != "direct", -float(r["score"])))
    R = 6371008.8
    lats = np.radians([r["lat"] for r in recs])
    lons = np.radians([r["lon"] for r in recs])
    xyz = np.column_stack([np.cos(lats) * np.cos(lons), np.cos(lats) * np.sin(lons), np.sin(lats)]) * R
    tree = cKDTree(xyz)
    toks = [norm_tokens(r.get("name", "")) for r in recs]

    dropped = set()
    kept = []
    for i, r in enumerate(recs):
        if i in dropped:
            continue
        nbrs = tree.query_ball_point(xyz[i], same_name_m)
        for j in nbrs:
            if j <= i or j in dropped:
                continue
            d = hav_m(r["lat"], r["lon"], recs[j]["lat"], recs[j]["lon"])
            same_nm = bool(toks[i] and toks[j] and (toks[i] == toks[j] or r["name"].lower() == recs[j]["name"].lower()))
            if d <= merge_m or (same_nm and d <= same_name_m):
                r["signals"] = sorted(set(r["signals"]) | set(recs[j]["signals"]))
                dropped.add(j)
        kept.append(r)
    return kept


def main():
    ap = argparse.ArgumentParser(description="Global zero-Overpass Marinas/Harbours & Boatyards discovery.")
    ap.add_argument("--pbf", type=Path, default=None, help="Input planet/regional .osm.pbf")
    ap.add_argument("--save-filtered-pbf", type=Path, default=None, help="Optional compact filtered PBF path")
    ap.add_argument("--geojsonseq", type=Path, default=None, help="Pre-exported GeoJSONSeq path")
    ap.add_argument("--tiles", type=Path, required=True, help="global_tiles.json")
    ap.add_argument("--land-shp", type=Path, required=True, help="land_polygons.shp")
    ap.add_argument("--noaa-encs-zip", type=Path, default=None, help="Optional NOAA All_ENCs.zip")
    ap.add_argument("--mooring-pbf", type=Path, default=None, help="Optional maritime-planet.osm.pbf for extra mooring areas")
    ap.add_argument("--overture-jsonl", type=Path, default=None, help="Optional global maritime Overture Places JSONL")
    ap.add_argument("--mooring-registries", type=Path, default=None, help="Optional official Open-Data mooring registries GeoJSON")
    ap.add_argument("--boatyard-registries", type=Path, default=None, help="Optional official Open-Data boatyard registries GeoJSON")
    ap.add_argument("--tiles-dir", type=Path, required=True, help="Directory for sliced per-tile facility JSONs")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for global GeoJSONs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tile-ids", default="", help="Optional comma-separated tile subset for pilot/testing")
    ap.add_argument("--skip-slice", action="store_true", help="Reuse already-sliced --tiles-dir")
    args = ap.parse_args()

    t0 = time.time()
    if not args.land_shp.exists():
        raise SystemExit(f"ERROR: --land-shp not found: {args.land_shp}")
    tiles = json.loads(args.tiles.read_text())["coastal_tiles"]
    if args.tile_ids:
        want = {x.strip() for x in args.tile_ids.split(",") if x.strip()}
        tiles = [t for t in tiles if t["id"] in want]
        print(f"Filtered to {len(tiles)} requested tiles", flush=True)

    # 1. Filter & slice PBF once
    done_marker = args.tiles_dir / ".done"
    if not args.skip_slice and not done_marker.exists():
        gseq = args.geojsonseq
        if args.pbf:
            args.tiles_dir.mkdir(parents=True, exist_ok=True)
            gseq = args.tiles_dir / "facilities_filtered.geojsonseq"
            print(f"Filtering PBF {args.pbf} with osmium ...", flush=True)
            filter_pbf_facilities(args.pbf, gseq, save_filtered_pbf=args.save_filtered_pbf)
        if not gseq or not gseq.exists():
            raise SystemExit("Provide --pbf or --geojsonseq (or --skip-slice with existing --tiles-dir)")
        print(f"Slicing {gseq} into {len(tiles)} coastal tiles ...", flush=True)
        n_seen, n_written = slice_facilities_geojsonseq(gseq, tiles, args.tiles_dir)
        print(f"Sliced {n_seen:,} OSM facility/place/water features into {n_written:,} files ({time.time()-t0:.1f}s)", flush=True)
        if args.pbf:
            gseq.unlink(missing_ok=True)
        if args.noaa_encs_zip and args.noaa_encs_zip.exists():
            print(f"Extracting US NOAA S-57 ENC facility layers from {args.noaa_encs_zip} ...", flush=True)
            n_enc = extract_noaa_encs_to_tiles(args.noaa_encs_zip, tiles, args.tiles_dir)
            print(f"Extracted {n_enc:,} NOAA ENC facility features", flush=True)
        if not args.tile_ids:
            done_marker.touch()

    # Optional incremental layers (can run even with --skip-slice on existing tiles_fac!)
    if args.mooring_pbf and args.mooring_pbf.exists() and (args.tile_ids or not (args.tiles_dir / ".moor_done").exists()):
        print(f"Slicing extra mooring areas from {args.mooring_pbf} ...", flush=True)
        n_m = slice_mooring_extras_from_pbf(args.mooring_pbf, tiles, args.tiles_dir)
        print(f"Sliced {n_m:,} extra mooring elements ({time.time()-t0:.1f}s)", flush=True)
        if not args.tile_ids:
            (args.tiles_dir / ".moor_done").touch()

    if args.noaa_encs_zip and args.noaa_encs_zip.exists() and (args.tile_ids or not (args.tiles_dir / ".enc_moor_done").exists()):
        print(f"Extracting US NOAA S-57 ENC mooring layers from {args.noaa_encs_zip} ...", flush=True)
        n_em = extract_noaa_enc_moorings_to_tiles(args.noaa_encs_zip, tiles, args.tiles_dir)
        print(f"Extracted {n_em:,} NOAA ENC mooring features ({time.time()-t0:.1f}s)", flush=True)
        if not args.tile_ids:
            (args.tiles_dir / ".enc_moor_done").touch()

    if args.overture_jsonl and args.overture_jsonl.exists() and (args.tile_ids or not (args.tiles_dir / ".overture_done").exists()):
        print(f"Slicing global Overture maritime places from {args.overture_jsonl} ...", flush=True)
        n_ov = slice_overture_jsonl_to_tiles(args.overture_jsonl, tiles, args.tiles_dir)
        print(f"Sliced {n_ov:,} Overture maritime places ({time.time()-t0:.1f}s)", flush=True)
        if not args.tile_ids:
            (args.tiles_dir / ".overture_done").touch()

    if args.mooring_registries and args.mooring_registries.exists() and (args.tile_ids or not (args.tiles_dir / ".reg_moor_done").exists()):
        print(f"Slicing official Open-Data mooring registries from {args.mooring_registries} ...", flush=True)
        n_rm = slice_mooring_registries_to_tiles(args.mooring_registries, tiles, args.tiles_dir)
        print(f"Sliced {n_rm:,} official mooring registry fields ({time.time()-t0:.1f}s)", flush=True)
        if not args.tile_ids:
            (args.tiles_dir / ".reg_moor_done").touch()

    if args.boatyard_registries and args.boatyard_registries.exists() and (args.tile_ids or not (args.tiles_dir / ".reg_by_done").exists()):
        print(f"Slicing official Open-Data boatyard registries from {args.boatyard_registries} ...", flush=True)
        n_rb = slice_boatyard_registries_to_tiles(args.boatyard_registries, tiles, args.tiles_dir)
        print(f"Sliced {n_rb:,} official boatyard registry zones ({time.time()-t0:.1f}s)", flush=True)
        if not args.tile_ids:
            (args.tiles_dir / ".reg_by_done").touch()

    # 2. Parallel discovery across all coastal tiles
    print(f"Running global Marinas/Harbours + Boatyards + Moorings discovery across {len(tiles)} tiles (workers={args.workers}) ...", flush=True)
    all_marinas = []
    all_boatyards = []
    all_moorings = []
    failed = []
    tasks = [(t, str(args.tiles_dir), str(args.land_shp)) for t in tiles]
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_tile_worker, tk) for tk in tasks]
        for fut in as_completed(futs):
            tid, m_list, b_list, mo_list, err = fut.result()
            completed += 1
            if err:
                failed.append((tid, err))
            else:
                all_marinas.extend(m_list)
                all_boatyards.extend(b_list)
                all_moorings.extend(mo_list)
            if completed % 400 == 0 or completed == len(tiles):
                print(
                    f"  progress {completed}/{len(tiles)} tiles | raw marinas={len(all_marinas):,} boatyards={len(all_boatyards):,} moorings={len(all_moorings):,} failed={len(failed)} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

    if failed:
        print(f"ERROR: {len(failed)} tiles failed: {failed[:10]}", file=sys.stderr)
        raise SystemExit(1)

    # 3. Cross-tile global deduplication + GeoJSON emission + Quality Gates
    mar_dedup = deduplicate_global_records(all_marinas, merge_m=165.0, same_name_m=420.0)
    by_dedup = deduplicate_global_records(all_boatyards, merge_m=150.0, same_name_m=240.0)
    moor_dedup = deduplicate_global_records(all_moorings, merge_m=220.0, same_name_m=320.0)

    args.out.mkdir(parents=True, exist_ok=True)
    mar_fc = to_feature_collection(mar_dedup, "marina", notice="Global open-data Marinas & Town Harbours discovery (ODbL).")
    by_fc = to_feature_collection(by_dedup, "boatyard", notice="Global open-data Dry Docks & Boatyards discovery (ODbL + CDLA-Permissive-2.0).", disambiguate_direct=True)
    moor_fc = to_feature_collection(moor_dedup, "mooring", notice="Global open-data Mooring Buoy Fields discovery (ODbL + CDLA-Permissive-2.0).", disambiguate_direct=True)
    for feat, rec in zip(
        moor_fc["features"],
        sorted(moor_dedup, key=lambda x: (-x["score"], x["lat"], x["lon"])),
    ):
        feat["properties"]["buoy_count"] = rec.get("buoy_count", 0)

    mar_path = args.out / "global-marinas-odbl.geojson"
    by_path = args.out / "global-boatyards-odbl.geojson"
    moor_path = args.out / "global-moorings-odbl.geojson"
    mar_path.write_text(json.dumps(mar_fc, ensure_ascii=False, separators=(",", ":")))
    by_path.write_text(json.dumps(by_fc, ensure_ascii=False, separators=(",", ":")))
    moor_path.write_text(json.dumps(moor_fc, ensure_ascii=False, separators=(",", ":")))

    for label, fc in [("GLOBAL MARINAS/HARBOURS", mar_fc), ("GLOBAL BOATYARDS", by_fc), ("GLOBAL MOORINGS", moor_fc)]:
        qg = quality_gates(fc["features"])
        print(
            f"[{label}] count={qg['total']:,} | unnamed={qg['unnamed']} ({qg['unnamed_pct']:.2f}%) | "
            f"non_latin={qg['non_latin']} ({qg['non_latin_pct']:.2f}%) | generic={qg['generic']} ({qg['generic_pct']:.2f}%) | "
            f"near_dups={qg['near_dups']} ({qg['near_dup_pct']:.2f}%) | gates={'PASS' if qg['passed'] else 'WARN:' + ','.join(qg['fails'])}",
            flush=True,
        )
    print(
        f"Done in {time.time()-t0:.1f}s -> {mar_path} ({len(mar_fc['features']):,}), {by_path} ({len(by_fc['features']):,}), {moor_path} ({len(moor_fc['features']):,})",
        flush=True,
    )


if __name__ == "__main__":
    main()
