#!/usr/bin/env python3
"""Fetch strictly open-data Overture Maps Places (`CDLA-Permissive-2.0`, GeoParquet on S3)
for coastal maritime facilities (boatyards, dry docks, marine repair, marinas, harbours,
and mooring fields) via DuckDB S3 Parquet pushdown with zero credentials.
"""

import argparse
import json
import pathlib
import time

DEFAULT_RELEASE = "2026-12-16.0"

NAME_REGEX = (
    r"(boat\s*yard|ship\s*yard|dry\s*dock|haul[\s-]*out|travel[\s-]*lift|boat\s*works|"
    r"shipwright|yacht\s*(service|repair|yard|refit|works)|marine\s*(repair|service|works|yard)|"
    r"boat\s*(repair|service|builders?|building|storage|care|refit)|hardstand|"
    r"werft|bootswerft|schiffswerft|chantier\s+naval|car[eé]nage|cantiere|cantieri|"
    r"astillero|varadero|καρν[αά]γιο|ναυπηγε[ιί]ο|brodogradili[sš]te|scheepswerf|"
    r"jachtwerf|b[aå]tvarv|estaleiro|marina|yacht\s*club|jachthaven|yachthaven|"
    r"sportboothafen|port\s+de\s+plaisance|porto\s+turistico|puerto\s+deportivo|"
    r"mooring\s*(field|buoy|area)|bojenfeld|campo\s+de\s+boyas|champ\s+de\s+bou[eé]es)"
)

MARITIME_CATS = (
    "boat_repair", "boat_storage", "shipyard", "boatyard", "boat_builder",
    "marine_service", "marine_repair", "marina", "yacht_club", "sailing_club",
    "harbor", "harbour", "boat_club", "mooring", "boat_launch", "boat_ramp",
)

EXCL_BASIC_CATS = (
    "restaurant", "bar", "cafe", "coffee_shop", "fast_food_restaurant",
    "lodging", "hotel", "motel", "bed_and_breakfast", "resort",
    "real_estate", "real_estate_agent", "apartment_building", "residential_building",
    "grocery_store", "supermarket", "clothing_store", "beauty_salon",
    "school", "church", "hospital", "pharmacy", "bank", "atm",
)


def fetch_global_overture_jsonl(con, base_url, out_path, bbox=None):
    """Stream global (or bbox-filtered) maritime Overture Maps Places (`CDLA-Permissive-2.0`)
    directly from public S3 Parquet into a compact JSONL file."""
    cats_sql = ", ".join(f"'{c}'" for c in MARITIME_CATS)
    excl_sql = ", ".join(f"'{c}'" for c in EXCL_BASIC_CATS)
    re_sql = NAME_REGEX.replace("'", "''")
    bbox_sql = ""
    if bbox is not None:
        w, s, e, n = bbox
        bbox_sql = f"AND bbox.xmin >= {w} AND bbox.xmax <= {e} AND bbox.ymin >= {s} AND bbox.ymax <= {n}"
    sql = f"""
    SELECT
      id,
      names.primary AS name,
      names.common['en'] AS name_en,
      basic_category,
      taxonomy.primary AS cat,
      confidence,
      ST_Y(geometry) AS lat,
      ST_X(geometry) AS lon,
      sources[1].dataset AS src,
      websites[1] AS website
    FROM read_parquet('{base_url}', hive_partitioning=1)
    WHERE (operating_status IS NULL OR operating_status = 'open')
      {bbox_sql}
      AND (basic_category IS NULL OR basic_category NOT IN ({excl_sql}))
      AND (
        taxonomy.primary IN ({cats_sql})
        OR basic_category IN ({cats_sql})
        OR regexp_matches(lower(coalesce(names.primary, '')), '{re_sql}')
      )
    """
    cur = con.execute(sql)
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    n = 0
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            while True:
                batch = cur.fetchmany(10000)
                if not batch:
                    break
                for r in batch:
                    if r[6] is None or r[7] is None:
                        continue
                    obj = {
                        "id": r[0],
                        "name": (r[1] or "").strip(),
                        "name_en": (r[2] or "").strip(),
                        "basic_category": r[3] or "",
                        "category": r[4] or "",
                        "confidence": round(float(r[5] or 0.0), 3),
                        "lat": round(float(r[6]), 6),
                        "lon": round(float(r[7]), 6),
                        "source": r[8] or "",
                        "website": r[9] or "",
                    }
                    fh.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
                    n += 1
        tmp_path.replace(out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return n


def main():
    import duckdb

    ap = argparse.ArgumentParser(description="Fetch global maritime Overture Maps Places to JSONL.")
    ap.add_argument("--release", default=DEFAULT_RELEASE, help="Overture Maps release tag")
    ap.add_argument("--bbox", default=None, help="Optional w,s,e,n bounding box")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_p = pathlib.Path(args.out)
    if out_p.exists() and not args.force:
        print(f"Cached: {out_p}", flush=True)
        return

    base_url = f"s3://overturemaps-us-west-2/release/{args.release}/theme=places/type=place/*"
    bbox = [float(x) for x in args.bbox.split(",")] if args.bbox else None
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial;")
    con.execute("SET s3_region='us-west-2'; SET s3_access_key_id=''; SET s3_secret_access_key='';")
    t0 = time.time()
    print(f"Scanning Overture Maps Places ({args.release}) -> {out_p} ...", flush=True)
    n = fetch_global_overture_jsonl(con, base_url, out_p, bbox=bbox)
    print(f"Wrote {n:,} maritime Overture places to {out_p} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
