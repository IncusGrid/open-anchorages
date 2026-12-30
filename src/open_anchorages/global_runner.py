#!/usr/bin/env python3
"""Global tiled maritime anchorage discovery CLI (Pass 1 parallel tiles + Pass 2 seam reconciliation)."""

import argparse
import json
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyogrio
import shapely

from open_anchorages import inputs, pilots, pipeline, prevailing, regional_ais, tiler, traffic
from open_anchorages.geo_utils import encode

_WORKER_STATE = {}


def _reg_file(target, key, path, source, version=None):
    p = Path(path)
    if p.exists():
        target[key] = (p, {"source": source, "version": version or p.name, "sha256": inputs.digest(p)})


def _discover_global_common(cfg):
    common = {}
    raw_dir = Path(cfg["raw_dir"]) if cfg.get("raw_dir") else None

    def pick(explicit, *candidates):
        if explicit and Path(explicit).exists():
            return Path(explicit)
        if raw_dir:
            for c in candidates:
                p = raw_dir / c
                if p.exists():
                    return p
        return None

    for comp in ("uwnd", "vwnd"):
        fname = f"{comp}.10m.mon.ltm.1991-2020.nc"
        p = pick(None, fname)
        if p is None:
            raise FileNotFoundError(f"Missing global wind climatology file: {fname} in --raw-dir")
        _reg_file(common, fname, p, "NOAA PSL", "1991-2020")

    gb = pick(cfg.get("global_bathy"), "gebco_2024_global.vrt", "gebco_2024_global.tif", "gebco.vrt")
    if gb is not None:
        _reg_file(common, "gebco_global.tif", gb, "GEBCO", gb.name)
    eb = pick(cfg.get("emodnet_bathy"), "emodnet_bathy_2024_eu.vrt", "emodnet_bathy_eu.vrt", "emodnet_bathy_global.tif", "emodnet_global.tif")
    if eb is not None:
        _reg_file(common, "emodnet_global.tif", eb, "EMODnet Bathymetry", eb.name)
    reg_bathys = list(cfg.get("regional_bathy") or [])
    if raw_dir:
        for cand in ("noaa_cudem_us.vrt", "noaa_cudem_us.tif"):
            p_rc = raw_dir / cand
            if p_rc.exists() and str(p_rc) not in [str(x) for x in reg_bathys]:
                reg_bathys.append(str(p_rc))
    for idx_rb, rb in enumerate(reg_bathys):
        p_rb = Path(rb)
        if p_rb.exists():
            src_lbl = "NOAA CUDEM" if "cudem" in p_rb.name.lower() else "Regional Bathymetry"
            _reg_file(common, f"regional_bathy_{idx_rb:02d}.tif", p_rb, src_lbl, p_rb.name)
    if "gebco_global.tif" not in common and "emodnet_global.tif" not in common and not any(k.startswith("regional_bathy_") for k in common):
        raise FileNotFoundError("Missing global bathymetry (--global-bathy or gebco_2024_global.vrt in --raw-dir)")

    wpi = pick(None, "WPI.zip")
    if wpi:
        _reg_file(common, "WPI.zip", wpi, "NGA WPI")
    kart = pick(None, "Ankerplasser.zip")
    if kart:
        _reg_file(common, "Ankerplasser.zip", kart, "Kartverket")
    encs = pick(None, "All_ENCs.zip")
    cat = pick(None, "ENCProdCat.xml")
    if encs and cat:
        _reg_file(common, "All_ENCs.zip", encs, "NOAA ENC")
        _reg_file(common, "ENCProdCat.xml", cat, "NOAA ENC")
    if raw_dir:
        for cp in sorted(raw_dir.glob("CPB*.xml")):
            _reg_file(common, cp.name, cp, "NOAA Coast Pilot")

    if cfg.get("emodnet_dir") and Path(cfg["emodnet_dir"]).exists():
        for pat in ("emodnet_*_global.vrt", "emodnet_*_global.tif"):
            for p_em in sorted(Path(cfg["emodnet_dir"]).glob(pat)):
                _reg_file(common, p_em.name, p_em, "EMODnet Human Activities")

    return common


def _load_geonames_for_tiles(gn_zip_path, tiles):
    if not gn_zip_path or not Path(gn_zip_path).exists():
        return {}
    p = Path(gn_zip_path)
    ev = {"source": "GeoNames", "version": p.name, "sha256": inputs.digest(p)}
    polys = [
        shapely.box(max(-180.0, t["padded"][0]), t["padded"][1], min(180.0, t["padded"][2]), t["padded"][3])
        for t in tiles
    ]
    tids = [t["id"] for t in tiles]
    tree = shapely.STRtree(polys)
    valid_codes = inputs.CODES | inputs.LABEL_ONLY | {"INLT"}
    out = {tid: [] for tid in tids}

    with zipfile.ZipFile(p) as zf:
        txt_name = next((n for n in zf.namelist() if n.endswith(".txt")), None)
        if not txt_name:
            return out
        with zf.open(txt_name) as fh:
            for row in fh:
                fields = row.split(b"\t", 8)
                if len(fields) < 8:
                    continue
                code = fields[7].decode("utf-8", errors="ignore")
                if code not in valid_codes:
                    continue
                try:
                    lat, lon = float(fields[4]), float(fields[5])
                except ValueError:
                    continue
                hits = tree.query(shapely.Point(lon, lat), predicate="intersects")
                if not len(hits):
                    continue
                raw_name = fields[1].decode("utf-8", errors="ignore")
                ascii_name = fields[2].decode("utf-8", errors="ignore")
                name = inputs.preferred_geonames_name(raw_name, ascii_name)
                rec = (lon, lat, name, dict(ev, id=fields[0].decode("utf-8", errors="ignore"), feature_code=code))
                for hi in hits:
                    out[tids[int(hi)]].append(rec)
    return out


def _init_worker(cfg):
    common = _discover_global_common(cfg)
    ctx = {
        "common": common,
        "osm_files": {},
        "agencies": {},
        "grids": {},
        "climate": prevailing.fields(common),
        "gn_names": {},
        "glo30_dir": cfg.get("glo30_dir"),
        "glo30_fetch": bool(cfg.get("glo30_fetch", False)),
    }
    if cfg.get("wb_leisure_tif") and Path(cfg["wb_leisure_tif"]).exists():
        ctx["wb_leisure_path"] = Path(cfg["wb_leisure_tif"])
        ctx["wb_leisure_sha"] = inputs.digest(ctx["wb_leisure_path"])
    if cfg.get("land_zip") and Path(cfg["land_zip"]).exists():
        lp = Path(cfg["land_zip"])
        ctx["osm_files"]["land-polygons-split-4326.zip"] = (
            lp,
            {"source": "OpenStreetMap", "version": cfg.get("osm_version", "osm-pbf"), "sha256": inputs.digest(lp)},
        )
    _WORKER_STATE["ctx"] = ctx
    _WORKER_STATE["cfg"] = cfg


def _run_one_tile(tile, gn_records, ag_records, ais_records=None):
    cfg = _WORKER_STATE["cfg"]
    ctx = _WORKER_STATE["ctx"]
    tid = tile["id"]
    out_tile = Path(cfg["out_dir"]) / "tiles" / f"{tid}.geojson"
    if out_tile.exists() and not cfg.get("overwrite", False):
        return tid, "cached", 0

    t0 = time.monotonic()
    w, s, e, n = tile["padded"]
    box = [max(-180.0, w), max(-89.5, s), min(180.0, e), min(89.5, n)]

    osm_dir = Path(cfg["osm_dir"]) / tid if cfg.get("osm_dir") else None
    added_osm_keys = []
    if osm_dir and osm_dir.exists():
        for layer in ("osm", "hazards", "access", "recreation", "reefs", "estuaries"):
            lp = osm_dir / f"{layer}_{tid}.json"
            if lp.exists():
                k = f"{layer}_{tid}.json"
                ctx["osm_files"][k] = (
                    lp,
                    {"source": "OpenStreetMap", "version": cfg.get("osm_version", "osm-pbf"), "sha256": inputs.digest(lp)},
                )
                added_osm_keys.append(k)

    if cfg.get("s2_dir"):
        s2_dir = Path(cfg["s2_dir"])
        s2_json = s2_dir / f"{tid}_s2det.json"
        opt_tif = s2_dir / f"{tid}_optland.tif"
        ctx.setdefault("s2_det_files", {})
        ctx.setdefault("optland_tifs", {})
        if s2_json.exists():
            ctx["s2_det_files"][tid] = s2_json
        if opt_tif.exists():
            ctx["optland_tifs"][tid] = opt_tif

    if gn_records is not None:
        ctx["gn_names"][tid] = gn_records
    if ag_records is not None:
        ctx["agencies"][tid] = ag_records
    if ais_records is not None:
        ctx.setdefault("annotated_ais", {})[tid] = ais_records

    if ctx.get("wb_leisure_path"):
        wb_grid = traffic.read_window(
            ctx["wb_leisure_path"],
            {"source": "World Bank AIS", "version": ctx["wb_leisure_path"].name, "sha256": ctx["wb_leisure_sha"]},
            box,
        )
        ctx["grids"][tid] = {"leisure": wb_grid}

    try:
        doc = pipeline.discover_tile(
            ctx,
            tid,
            box,
            Path(cfg["osm_land_shp"]) if not cfg.get("no_odbl", False) else None,
            no_odbl=bool(cfg.get("no_odbl", False)),
        )
    finally:
        for k in added_osm_keys:
            ctx["osm_files"].pop(k, None)
        ctx.get("s2_det_files", {}).pop(tid, None)
        ctx.get("optland_tifs", {}).pop(tid, None)
        ctx["gn_names"].pop(tid, None)
        ctx["agencies"].pop(tid, None)
        ctx["grids"].pop(tid, None)

    out_tile.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_tile.with_suffix(".tmp")
    tmp.write_text(encode(doc))
    tmp.rename(out_tile)
    return tid, f"{time.monotonic() - t0:.1f}s", len(doc["features"])


def run_pass2_reconcile(tiles, tiles_dir, land_shp_path, out_geojson, id_salt=None, id_map_out=None):
    runs = []
    raw_total = 0
    for t in tiles:
        p = Path(tiles_dir) / f"{t['id']}.geojson"
        if not p.exists():
            continue
        feats = json.loads(p.read_text())["features"]
        raw_total += len(feats)
        runs.append({"tile": t, "features": feats})

    _, _, geoms_wkb, _ = pyogrio.raw.read(land_shp_path, columns=[])
    land_geoms = shapely.from_wkb(geoms_wkb)
    merged = tiler.reconcile_tiled_features(runs, land_geoms)
    doc = {
        "type": "FeatureCollection",
        "features": merged,
        "license": "ODbL-1.0",
        "notice": "Research and informational dataset only. DO NOT USE FOR NAVIGATION.",
    }
    out_geojson = Path(out_geojson)
    out_geojson.parent.mkdir(parents=True, exist_ok=True)
    out_geojson.write_text(encode(doc))

    salted_path = None
    if id_salt:
        salted_doc, mapping = tiler.apply_salted_ids(doc, salt=id_salt)
        salted_path = out_geojson.with_name(out_geojson.stem + "-salted.geojson")
        salted_path.write_text(encode(salted_doc))
        if id_map_out:
            Path(id_map_out).parent.mkdir(parents=True, exist_ok=True)
            Path(id_map_out).write_text(json.dumps(mapping, indent=2) + "\n")
    return raw_total, len(merged), salted_path


def main():
    ap = argparse.ArgumentParser(description="Global tiled maritime anchorage discovery runner.")
    ap.add_argument("--tiles", type=Path, required=True, help="Coastal tiles JSON from tiler.py")
    ap.add_argument("--out", type=Path, required=True, help="Output directory")
    ap.add_argument("--raw-dir", type=Path, default=None, help="Directory with global static open datasets")
    ap.add_argument("--osm-dir", type=Path, default=None, help="Per-tile OSM JSON dir from osm_pbf_extract.py")
    ap.add_argument("--osm-version", default="osm-planet-pbf", help="OSM snapshot version label")
    ap.add_argument("--s2-dir", type=Path, default=None, help="Per-tile Sentinel-2 detections + optland dir")
    ap.add_argument("--global-bathy", type=Path, default=None, help="Global GEBCO bathymetry VRT/GeoTIFF")
    ap.add_argument("--emodnet-bathy", type=Path, default=None, help="Pan-European EMODnet DTM GeoTIFF/VRT")
    ap.add_argument("--regional-bathy", type=Path, action="append", default=[], help="Optional high-resolution regional bathymetry VRT/GeoTIFF (e.g. NOAA CUDEM, repeatable)")
    ap.add_argument("--ais-stops", type=Path, default=None, help="Optional regional AIS stops file or directory (NOAA/DMA/AMSA JSONL/CSV/ZIP)")
    ap.add_argument("--emodnet-dir", type=Path, default=None, help="Pan-European EMODnet Human Activities dir")
    ap.add_argument("--wb-leisure-tif", type=Path, default=None, help="Global World Bank Leisure AIS GeoTIFF")
    ap.add_argument("--geonames-zip", type=Path, default=None, help="Global GeoNames allCountries.zip")
    ap.add_argument("--glo30-dir", type=Path, default=None, help="Local cache dir for Copernicus GLO-30 tiles")
    ap.add_argument("--glo30-fetch", action="store_true", help="Auto-fetch missing public Copernicus GLO-30 tiles")
    ap.add_argument("--land-shp", type=Path, required=True, help="Extracted OSM land_polygons.shp")
    ap.add_argument("--land-zip", type=Path, default=None, help="Optional land-polygons-split-4326.zip for SHA-256 provenance")
    ap.add_argument("--no-odbl", action="store_true", help="Run without ODbL sources")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    ap.add_argument("--shard", default="0/1", help="Shard index/total (e.g. 0/4)")
    ap.add_argument("--tile-ids", default="", help="Optional comma-separated tile IDs")
    ap.add_argument("--limit", type=int, default=0, help="Optional max tiles")
    ap.add_argument("--overwrite", action="store_true", help="Recompute already-cached tiles")
    ap.add_argument("--reconcile", action="store_true", help="Run Pass-2 global seam reconciliation")
    ap.add_argument("--reconcile-only", action="store_true", help="Skip Pass 1 and only run Pass 2")
    ap.add_argument("--id-salt-env", default=None, help="Optional env var holding HMAC salt for custom IDs")
    ap.add_argument("--id-map-out", type=Path, default=None, help="Optional output JSON for ID concordance")
    args = ap.parse_args()

    all_tiles = json.loads(args.tiles.read_text())["coastal_tiles"]
    if args.tile_ids.strip():
        want = {x.strip() for x in args.tile_ids.split(",") if x.strip()}
        my_tiles = [t for t in all_tiles if t["id"] in want]
    else:
        shard_i, shard_n = map(int, args.shard.split("/"))
        my_tiles = [t for idx, t in enumerate(all_tiles) if idx % shard_n == shard_i]
        if args.limit > 0:
            my_tiles = my_tiles[: args.limit]

    cfg = {
        "out_dir": str(args.out),
        "raw_dir": str(args.raw_dir) if args.raw_dir else None,
        "osm_dir": str(args.osm_dir) if args.osm_dir else None,
        "osm_version": args.osm_version,
        "s2_dir": str(args.s2_dir) if args.s2_dir else None,
        "global_bathy": str(args.global_bathy) if args.global_bathy else None,
        "emodnet_bathy": str(args.emodnet_bathy) if args.emodnet_bathy else None,
        "regional_bathy": [str(p) for p in (args.regional_bathy or [])],
        "emodnet_dir": str(args.emodnet_dir) if args.emodnet_dir else None,
        "wb_leisure_tif": str(args.wb_leisure_tif) if args.wb_leisure_tif else None,
        "glo30_dir": str(args.glo30_dir) if args.glo30_dir else None,
        "glo30_fetch": bool(args.glo30_fetch),
        "osm_land_shp": str(args.land_shp),
        "land_zip": str(args.land_zip) if args.land_zip else None,
        "no_odbl": args.no_odbl,
        "overwrite": args.overwrite,
    }

    if not args.reconcile_only:
        common = _discover_global_common(cfg)
        ag_by_tile = pilots.load_for_tiles(common, my_tiles)
        gn_by_tile = _load_geonames_for_tiles(args.geonames_zip, my_tiles) if args.geonames_zip else {}
        ais_by_tile = regional_ais.load_ais_stops_for_tiles(args.ais_stops, my_tiles) if args.ais_stops else {}
        print(f"Pass 1: {len(my_tiles)} tiles, {args.workers} workers", flush=True)
        done = failed = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
            futs = {
                pool.submit(_run_one_tile, t, gn_by_tile.get(t["id"]), ag_by_tile.get(t["id"]), ais_by_tile.get(t["id"])): t["id"]
                for t in my_tiles
            }
            for fut in as_completed(futs):
                done += 1
                tid = futs[fut]
                try:
                    _, info, n_pts = fut.result()
                    print(f"[{done:4d}/{len(my_tiles)}] {tid}: {n_pts:4d} pts ({info})", flush=True)
                except Exception as err:
                    failed += 1
                    print(f"[{done:4d}/{len(my_tiles)}] {tid}: FAILED ({err})", flush=True)
        if failed:
            raise SystemExit(f"ERROR: {failed}/{len(my_tiles)} tiles failed in Pass 1; aborting Pass 2 reconciliation")

    if args.reconcile or args.reconcile_only:
        salt = os.environ.get(args.id_salt_env) if args.id_salt_env else None
        if args.id_salt_env and not salt:
            raise SystemExit(f"Environment variable {args.id_salt_env} is unset or empty")
        mode_tag = "no-odbl" if args.no_odbl else "odbl"
        out_gj = args.out / f"global-anchorages-{mode_tag}.geojson"
        reconcile_tiles = my_tiles if args.tile_ids.strip() else all_tiles
        raw_n, merged_n, salted_p = run_pass2_reconcile(
            reconcile_tiles, args.out / "tiles", args.land_shp, out_gj, id_salt=salt, id_map_out=args.id_map_out
        )
        print(f"Pass 2 complete: {raw_n} tile points -> {merged_n} reconciled global anchorages ({out_gj})", flush=True)
        if salted_p:
            print(f"Salted GeoJSON written to {salted_p}", flush=True)


if __name__ == "__main__":
    main()
