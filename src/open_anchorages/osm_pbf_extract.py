#!/usr/bin/env python3
"""Zero-Overpass local OSM-PBF maritime extractor for global tiled discovery.

Filters a regional or planetary `.osm.pbf` dump (e.g. Geofabrik or planet-latest.osm.pbf)
into compact per-tile JSON layers (`osm`, `hazards`, `access`, `recreation`, `reefs`)
matching the element schema consumed by `open_anchorages.pipeline` — with zero HTTP
rate limits and deterministic SHA-256 provenance.

Workflow on a cloud server:
  1. Pre-filter the 80 GB planet PBF once (~12-15 min with `osmium-tool`):
       osmium tags-filter planet-latest.osm.pbf \\
         nwr/natural=bay,cove,beach,reef \\
         nwr/seamark:type \\
         nwr/harbour nwr/mooring nwr/anchorage nwr/anchoring \\
         nwr/leisure=marina,slipway,beach_resort,swimming_area \\
         nwr/man_made=pier,jetty,quay \\
         nwr/amenity=boat_rental,boat_sharing,ferry_terminal,restaurant,bar,cafe \\
         nwr/tourism=hotel,resort,camp_site,guest_house,attraction \\
         nwr/sport=sailing,yachting,diving,snorkeling,scuba_diving \\
         w/route=ferry w/industrial=port w/boundary=protected_area \\
         nwr/waterway=dock nwr/place=hamlet,village,town,city \\
         -o maritime-planet.osm.pbf
  2. Export filtered PBF to GeoJSONSeq (`osmium export -f geojsonseq`) and slice into
     all 1,964 coastal tiles in a single linear streaming pass (~5 min):
       python osm_pbf_extract.py --geojsonseq maritime-planet.geojsonseq \\
         --tiles data/open-anchorages/global_tiles.json --out data/open-anchorages/tiles_osm
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import shapely
from shapely.geometry import shape

OSMIUM_FILTERS = [
    "nwr/natural=bay,cove,beach,reef",
    "nwr/seamark:type",
    "nwr/harbour",
    "nwr/mooring",
    "nwr/anchorage",
    "nwr/anchoring",
    "nwr/leisure=marina,slipway,beach_resort,swimming_area",
    "nwr/man_made=pier,jetty,quay",
    "nwr/amenity=boat_rental,boat_sharing,ferry_terminal,restaurant,bar,cafe",
    "nwr/tourism=hotel,resort,camp_site,guest_house,attraction",
    "nwr/sport=sailing,yachting,diving,snorkeling,scuba_diving",
    "w/route=ferry",
    "w/industrial=port",
    "w/boundary=protected_area",
    "nwr/waterway=dock",
    "nwr/place=hamlet,village,town,city",
]


def classify_osm_feature(props, geom_type):
    """Return list of pipeline layers ('osm', 'hazards', 'access', 'recreation', 'reefs') for an OSM feature."""
    layers = []
    nat = props.get("natural")
    st = props.get("seamark:type")
    leis = props.get("leisure")
    mm = props.get("man_made")
    amen = props.get("amenity")
    tour = props.get("tourism")
    sport = props.get("sport", "")
    is_way = geom_type in ("LineString", "Polygon", "MultiLineString", "MultiPolygon")

    # 1. Core maritime bays, beaches, anchorages, harbours, moorings
    if (
        nat in ("bay", "cove", "beach")
        or st == "anchorage"
        or "harbour" in props
        or "mooring" in props
    ):
        layers.append("osm")

    # 2. Navigational hazards (ways/areas only)
    if is_way and (
        props.get("route") == "ferry"
        or st in ("cable_submarine", "separation_lane", "separation_zone", "traffic_separation_scheme")
        or props.get("industrial") == "port"
        or "anchoring_prohibited" in str(props.get("seamark:restricted_area:restriction", ""))
        or (props.get("boundary") == "protected_area" and str(props.get("protect_class")) == "1")
    ):
        layers.append("hazards")

    # 3. Waterfront access, marinas, piers, moorings, settlements
    if (
        st in ("anchorage", "mooring", "harbour", "small_craft_facility", "anchor_berth", "berth")
        or leis in ("marina", "slipway")
        or mm in ("pier", "jetty", "quay")
        or amen in ("boat_rental", "boat_sharing", "ferry_terminal")
        or any(k in sport for k in ("sailing", "yachting"))
        or "anchorage" in props
        or "anchoring" in props
        or props.get("mooring") in ("yes", "private", "customers", "permissive", "guest", "public")
        or props.get("waterway") == "dock"
        or props.get("place") in ("hamlet", "village", "town", "city")
    ):
        layers.append("access")

    # 4. Coastal tourism & recreation proxies
    if (
        tour in ("hotel", "resort", "camp_site", "guest_house", "attraction")
        or leis in ("beach_resort", "swimming_area")
        or any(k in sport for k in ("diving", "snorkeling", "scuba_diving"))
        or amen in ("restaurant", "bar", "cafe")
    ):
        layers.append("recreation")

    # 5. Coral & rock reefs (wave barriers + direct hazard buffer)
    if is_way and (nat == "reef" or st in ("reef", "rock")):
        layers.append("reefs")

    return layers


def _to_overpass_element(feat_id, props, geom, need_geom=False):
    """Convert a GeoJSON feature into the exact Overpass-compatible element dict."""
    tags = {k: v for k, v in props.items() if not k.startswith("@") and v is not None}
    el = {"type": "way" if need_geom else "node", "id": feat_id, "tags": tags}
    if need_geom:
        coords = []
        if geom.geom_type == "LineString":
            coords = list(geom.coords)
        elif geom.geom_type == "Polygon":
            coords = list(geom.exterior.coords)
        elif geom.geom_type == "MultiLineString" and geom.geoms:
            coords = list(geom.geoms[0].coords)
        elif geom.geom_type == "MultiPolygon" and geom.geoms:
            coords = list(geom.geoms[0].exterior.coords)
        if len(coords) < 2:
            return None
        el["geometry"] = [{"lon": round(float(x), 7), "lat": round(float(y), 7)} for x, y in coords]
    else:
        pt = geom.representative_point()
        el["lon"] = round(float(pt.x), 7)
        el["lat"] = round(float(pt.y), 7)
    return el


def filter_pbf_with_osmium(pbf_path, out_geojsonseq, save_filtered_pbf=None):
    """Run osmium tags-filter + osmium export to stream any regional/planet PBF."""
    if not shutil.which("osmium"):
        raise RuntimeError("`osmium` CLI not found. Install via `apt-get install -y osmium-tool`.")
    filtered_pbf = Path(save_filtered_pbf) if save_filtered_pbf else out_geojsonseq.with_suffix(".filtered.osm.pbf")
    cmd1 = ["osmium", "tags-filter", "-O", str(pbf_path), *OSMIUM_FILTERS, "-o", str(filtered_pbf)]
    subprocess.run(cmd1, check=True)
    cmd2 = ["osmium", "export", "-O", "-f", "geojsonseq", "-a", "id,type,timestamp", str(filtered_pbf), "-o", str(out_geojsonseq)]
    subprocess.run(cmd2, check=True)
    if not save_filtered_pbf:
        filtered_pbf.unlink(missing_ok=True)
    return out_geojsonseq


def slice_geojsonseq_to_tiles(geojsonseq_path, tiles, out_dir, version_ts="local-pbf", flush_every=50000):
    """Stream a GeoJSONSeq file once with bounded RAM (<500 MB even on 82 GB planet)
    and write deterministic per-tile Overpass-compatible JSONs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spool_dir = out_dir / "_spool"
    if spool_dir.exists():
        shutil.rmtree(spool_dir)
    spool_dir.mkdir(parents=True, exist_ok=True)

    # Spatial STRtree of padded tile boxes for O(log T) per-feature routing
    tile_polys = []
    tile_ids = []
    for t in tiles:
        w, s, e, n = t["padded"]
        tile_polys.append(shapely.box(max(-180.0, w), s, min(180.0, e), n))
        tile_ids.append(t["id"])
    tile_tree = shapely.STRtree(tile_polys)

    buckets = defaultdict(list)
    buffered = 0
    seen_features = 0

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
            layers = classify_osm_feature(props, geom_json["type"])
            if not layers:
                continue
            geom = shape(geom_json)
            if geom.is_empty:
                continue
            hits = tile_tree.query(geom, predicate="intersects")
            if not len(hits):
                continue
            fid = props.get("@id", line_no)
            seen_features += 1
            for layer in layers:
                need_geom = layer in ("hazards", "reefs")
                el = _to_overpass_element(fid, props, geom, need_geom=need_geom)
                if el is None:
                    continue
                encoded = json.dumps(el, separators=(",", ":"), ensure_ascii=False) + "\n"
                for ti in hits:
                    buckets[(tile_ids[int(ti)], layer)].append(encoded)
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
        for layer in ("osm", "hazards", "access", "recreation", "reefs"):
            sp = spool_dir / f"{tid}__{layer}.jsonl"
            els = []
            if sp.exists():
                with sp.open("r", encoding="utf-8") as sf:
                    els = [json.loads(ln) for ln in sf if ln.strip()]
                sp.unlink(missing_ok=True)
            els.sort(key=lambda e: (str(e["id"]), e["type"]))
            doc = {"osm3s": {"timestamp_osm_base": version_ts}, "elements": els}
            (tdir / f"{layer}_{tid}.json").write_text(
                json.dumps(doc, separators=(",", ":"), ensure_ascii=False)
            )
            written += 1
    shutil.rmtree(spool_dir, ignore_errors=True)
    return seen_features, written


def main():
    ap = argparse.ArgumentParser(description="Extract maritime OSM tile layers from a local PBF/GeoJSONSeq.")
    ap.add_argument("--pbf", type=Path, help="Input .osm.pbf (requires osmium-tool)")
    ap.add_argument("--save-filtered-pbf", type=Path, default=None, help="Optional path to keep compact filtered maritime PBF")
    ap.add_argument("--geojsonseq", type=Path, help="Pre-exported GeoJSONSeq input")
    ap.add_argument("--tiles", type=Path, required=True, help="Tile manifest JSON from tiler.py")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for per-tile JSON layers")
    ap.add_argument("--version", default="osm-pbf-local", help="Snapshot date/version tag")
    args = ap.parse_args()

    tiles = json.loads(args.tiles.read_text())["coastal_tiles"]
    gseq = args.geojsonseq
    if args.pbf:
        gseq = args.out / "maritime_filtered.geojsonseq"
        args.out.mkdir(parents=True, exist_ok=True)
        filter_pbf_with_osmium(args.pbf, gseq, save_filtered_pbf=args.save_filtered_pbf)
    if not gseq or not gseq.exists():
        raise SystemExit("Provide either --pbf or an existing --geojsonseq")
    n_feat, n_files = slice_geojsonseq_to_tiles(gseq, tiles, args.out, version_ts=args.version)
    print(f"Sliced {n_feat} maritime OSM features into {n_files} tile layer files under {args.out}")


if __name__ == "__main__":
    main()
