#!/usr/bin/env python3
"""Stage-2 Post-Discovery Plausibility Verification & Coordinate-Anchored Blacklist Filter.

Provides a clean, independent second stage ("Verify & Curate") between Stage-1 discovery
(`unified.py`, `discover_marinas.py`, `discover_boatyards.py`, `discover_moorings.py`) and
downstream publishing (`package_berths_v5.py`):

  Stage 2A — Automated Cross-Type & Physical Plausibility Gate:
    - Coordinate & geometry validity checks (WGS-84 bounds, non-null-island).
    - Marina safety net: rejects non-ENC inland features (`coast_dist_m > 550 m`) and bare
      isolated single-node OSM features lacking physical infrastructure and maritime naming.
    - Anchorage safety net: rejects standalone `D`-only / `E`-only / Kartverket-only `A+D`
      artifacts and uncorroborated extreme offshore points.
    - Boatyard & Mooring safety nets: rejects inland non-hardstand boatyards and isolated
      non-registry offshore single buoys (> 400 m) or buoys sitting inside pier-equipped marinas.
    - Generates a structured `review_queue` of borderline low-evidence candidates suitable for
      targeted orthophoto/satellite inspection or human review in `world_viewer.py`.

  Stage 2B — Durable Coordinate-Anchored Manual Blacklist (`berth-exclusions.json`):
    - Permanently suppresses verified false positives across full world rebuilds without
      relying solely on mutable berth IDs.
    - Matches by exact `pub_id` / `salted_id`, exact `osm_ref`, OR spatial proximity
      (`lat`, `lon`, `radius_m`, optional `kind` and `name_hint`).
    - Optional `allow_if_corroborated: true` flag lets a blacklisted coordinate auto-expire
      if a future run discovers strong independent physical evidence (ENC + piers / Overture).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
from collections import Counter, defaultdict
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from facility_common import hav_m, norm_tokens

MARINA_REAL_INFRA_SIGS = frozenset(
    {
        "pier_basin_dense",
        "pier_cluster",
        "nearby_piers",
        "harbourmaster",
        "marina_metadata",
        "seamark_scf_berth",
        "marine_fuel",
        "amenity_boat_storage",
        "amenity_boat_rental",
        "enc_hrbfac_marina",
        "enc_smcfac_marina",
        "enc_ponton_basin",
        "breakwater_harbour_basin",
        "harbour_entrance_light",
        "seamark_mooring_harbour",
        "osm_wet_dock_marina",
        "overture_marina",
        "polygon_basin",
        "club_sailing",
        "club_yacht",
        "club_boating",
        "club_marine",
        "club_yes",
        "named_marina_pier",
    }
)
STRONG_CORROBORATION_SIGS = frozenset(
    {
        "pier_basin_dense",
        "enc_hrbfac_marina",
        "enc_smcfac_marina",
        "enc_ponton_basin",
        "overture_marina",
        "open_ortho_hardstand",
        "noaa_enc",
        "noaa_ais_anchor",
    }
)
MARITIME_NODE_NAME_RE = re.compile(
    r"\b(marina|yacht|port|porto|puerto|hafen|harbou?r|haven|hamn|havn|satama|luka|liman|limin|"
    r"club|klub|clube|n[aá]utic|segel|segl|sailing|boating|boat|b[aå]t|boot|wharf|quay|pier|dock|"
    r"jetty|muelle|cais|darsena|calata|pontoon|ponton|slip|mooring|berth|basin|anchorage|creek|bay|cove)\b",
    re.I,
)


def _feat_coords(feat: dict[str, Any]) -> tuple[float, float] | None:
    props = feat.get("properties") or {}
    geom = feat.get("geometry") or {}
    coords = geom.get("coordinates") or []
    try:
        if len(coords) >= 2:
            lon, lat = float(coords[0]), float(coords[1])
        elif "lon" in props and "lat" in props:
            lon, lat = float(props["lon"]), float(props["lat"])
        else:
            return None
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    if abs(lat) < 1e-4 and abs(lon) < 1e-4:
        return None
    return lat, lon


def _anchorage_provenance_meta(props: dict[str, Any]) -> tuple[set[str], set[str]]:
    fams: set[str] = set()
    sigs: set[str] = set()
    for pr in props.get("provenance") or ():
        if isinstance(pr, dict):
            for f in pr.get("families") or ():
                fams.add(str(f))
            for s in pr.get("signals") or ():
                sigs.add(str(s))
    for f in props.get("families") or ():
        fams.add(str(f))
    for s in props.get("signals") or ():
        sigs.add(str(s))
    return fams, sigs


def check_feature_plausibility(
    feat: dict[str, Any],
    kind: str,
    *,
    marina_basin_pts: list[tuple[float, float]] | None = None,
) -> tuple[bool, str | None, str | None]:
    """Evaluate a single discovered GeoJSON feature in Stage 2A.

    Returns `(keep, reject_reason, review_flag)`:
      - `keep=False, reject_reason=...`: hard physical/structural implausibility -> drop.
      - `keep=True, review_flag=...`: plausible enough to keep, queued for optional visual audit.
    """
    pos = _feat_coords(feat)
    if pos is None:
        return False, "invalid_coordinates", None
    lat, lon = pos
    props = feat.get("properties") or {}
    sigs = {str(s) for s in (props.get("signals") or ())}
    refs = [str(r) for r in (props.get("osm_refs") or ())]
    name = str(props.get("name") or "").strip()
    nsrc = str(props.get("name_source") or "")
    cd = props.get("coast_dist_m")
    cd_f = float(cd) if cd is not None else 0.0

    if kind == "marina":
        has_enc = any(s.startswith("enc_") for s in sigs)
        has_infra = bool(sigs & MARINA_REAL_INFRA_SIGS)
        if cd is not None and cd_f > 550.0 and not has_enc:
            return False, "marina_inland_gt_550m", None
        unique_refs = set(refs)
        is_lone_node = len(unique_refs) == 1 and next(iter(unique_refs)).startswith("node/")
        if is_lone_node and not has_infra:
            if nsrc != "direct" or not MARITIME_NODE_NAME_RE.search(name):
                return False, "marina_lone_node_no_infra", None
            return True, None, "marina_lone_node_maritime_name"
        if cd is not None and cd_f > 220.0 and not (sigs & {"pier_basin_dense", "pier_cluster", "nearby_piers", "overture_marina"}) and not has_enc:
            return True, None, "marina_far_from_water_no_piers"
        return True, None, None

    if kind == "anchorage":
        # Curated cross-release carryovers retain explicit release provenance and bypass Stage-2A
        # rule-pruning checks (Stage-2B manual blacklist still runs before this in filter_geojson_stage2).
        if props.get("patch_kind") == "cross_release_carryover" and props.get("source_release"):
            return True, None, None
        fams, all_sigs = _anchorage_provenance_meta(props)
        if fams:
            if fams == {"D"}:
                return False, "anchorage_d_only_uncorroborated", None
            if fams == {"E"}:
                return False, "anchorage_e_only_uncorroborated", None
            if (
                fams == {"A", "D"}
                and "kartverket" in all_sigs
                and not (all_sigs & {"noaa_enc", "osm_anchor", "gn_anchor"})
            ):
                return False, "anchorage_kartverket_ad_only", None
            if fams == {"C"}:
                return True, None, "anchorage_satellite_only"
        sd = props.get("shore_dist_m")
        sh = props.get("shelter_score")
        if sd is not None and sh is not None and float(sd) > 650.0 and float(sh) < 0.50:
            if not (all_sigs & {"noaa_enc", "osm_anchor", "gn_anchor", "noaa_ais_anchor"}):
                return False, "anchorage_offshore_unsheltered", None
        return True, None, None

    if kind == "boatyard":
        has_enc = any(s.startswith("enc_") for s in sigs)
        has_ortho = any("ortho" in s for s in sigs)
        if cd is not None and cd_f > 500.0 and not has_enc and not has_ortho:
            return False, "boatyard_inland_gt_500m", None
        if cd is not None and cd_f > 250.0 and not has_ortho and not (sigs & {"drydock", "slipway", "boat_crane", "travel_lift"}):
            return True, None, "boatyard_inland_low_infra"
        return True, None, None

    if kind == "mooring":
        is_reg = any(s.startswith("official_registry_") or s == "official_mooring_registry" for s in sigs)
        has_area = bool(
            sigs & {"osm_small_craft_mooring_area", "osm_mooring_restricted_area", "enc_achare_mooring", "overture_mooring_field"}
        ) or is_reg
        buoys = int(props.get("buoy_count") or 0)
        if not has_area and buoys <= 1 and cd is not None and cd_f > 400.0:
            return False, "mooring_isolated_offshore_buoy", None
        if not is_reg and marina_basin_pts:
            for mla, mlo in marina_basin_pts:
                if abs(mla - lat) <= 0.001 and abs(mlo - lon) <= 0.0015 and hav_m(lat, lon, mla, mlo) <= 55.0:
                    return False, "mooring_inside_marina_basin", None
        return True, None, None

    return True, None, None


def match_exclusion_rule(
    *,
    kind: str,
    lat: float,
    lon: float,
    name: str = "",
    pub_id: str = "",
    salted_id: str = "",
    osm_refs: list[str] | None = None,
    signals: set[str] | None = None,
    rules: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str | None]:
    """Match a single berth against coordinate-anchored Stage-2B manual blacklist rules.

    Returns `(matched_rule, match_mode)` or `(None, None)`.
    """
    refs_set = {str(r) for r in (osm_refs or ())}
    sigs_set = set(signals or ())
    name_toks = norm_tokens(name) if name else set()

    for rule in rules:
        r_kind = str(rule.get("kind") or "any").strip().lower()
        if r_kind not in ("any", "*", kind):
            continue

        # Optional self-expiry if a future run finds strong independent physical corroboration
        if rule.get("allow_if_corroborated") and len(sigs_set & STRONG_CORROBORATION_SIGS) >= 2:
            continue

        # 1. Exact ID match
        if pub_id and rule.get("pub_id") and str(rule["pub_id"]) == pub_id:
            return rule, "exact_pub_id"
        if salted_id and rule.get("salted_id") and str(rule["salted_id"]) == salted_id:
            return rule, "exact_salted_id"

        # 2. Exact OSM reference match
        rule_refs = rule.get("osm_refs") or ([rule["osm_ref"]] if rule.get("osm_ref") else [])
        if refs_set and rule_refs and (refs_set & {str(x) for x in rule_refs}):
            return rule, "exact_osm_ref"

        # 3. Coordinate-anchored spatial radius match (survives full world regeneration!)
        if rule.get("lat") is not None and rule.get("lon") is not None:
            rlat, rlon = float(rule["lat"]), float(rule["lon"])
            radius_m = float(rule.get("radius_m") or 200.0)
            # Fast bounding-box pre-check
            if abs(lat - rlat) > (radius_m / 110540.0) + 0.002:
                continue
            d = hav_m(lat, lon, rlat, rlon)
            if d <= radius_m:
                # Optional name-hint guard when `require_name_match: true` is set
                hint = str(rule.get("name_hint") or "").strip()
                if rule.get("require_name_match") and hint:
                    htoks = norm_tokens(hint)
                    if htoks and not (htoks & name_toks) and hint.lower() not in name.lower():
                        continue
                return rule, f"spatial_{round(d)}m"

    return None, None


def filter_geojson_stage2(
    doc: dict[str, Any],
    kind: str,
    *,
    exclusions_doc: dict[str, Any] | None = None,
    marina_basin_pts: list[tuple[float, float]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Run Stage-2A plausibility + Stage-2B coordinate-anchored blacklist on a GeoJSON collection.

    Returns `(cleaned_doc, report_stats, review_queue)`.
    """
    rules = list((exclusions_doc or {}).get("exclusions") or ())
    feats = list(doc.get("features") or ())
    kept: list[dict[str, Any]] = []
    rejected_audit: list[dict[str, Any]] = []
    review_queue: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    for feat in feats:
        props = feat.get("properties") or {}
        pub_id = str(feat.get("id") or props.get("id") or "")
        name = str(props.get("name") or "")
        refs = [str(r) for r in (props.get("osm_refs") or ())]
        sigs = {str(s) for s in (props.get("signals") or ())}
        pos = _feat_coords(feat)

        # Stage 2B: Manual blacklist checked first so curated duds are always attributed cleanly
        if pos is not None and rules:
            matched_rule, how = match_exclusion_rule(
                kind=kind,
                lat=pos[0],
                lon=pos[1],
                name=name,
                pub_id=pub_id,
                osm_refs=refs,
                signals=sigs,
                rules=rules,
            )
            if matched_rule is not None:
                reason_counts["blacklist"] += 1
                rejected_audit.append(
                    {
                        "stage": "2B_blacklist",
                        "rule_id": matched_rule.get("id", ""),
                        "match_mode": how,
                        "reason": matched_rule.get("reason", ""),
                        "pub_id": pub_id,
                        "kind": kind,
                        "name": name,
                        "lat": round(pos[0], 6),
                        "lon": round(pos[1], 6),
                    }
                )
                continue

        # Stage 2A: Independent automated plausibility gate
        ok, rej_reason, rev_flag = check_feature_plausibility(
            feat, kind, marina_basin_pts=marina_basin_pts
        )
        if not ok:
            reason_counts[str(rej_reason)] += 1
            rejected_audit.append(
                {
                    "stage": "2A_plausibility",
                    "reason": rej_reason,
                    "pub_id": pub_id,
                    "kind": kind,
                    "name": name,
                    "lat": round(pos[0], 6) if pos else None,
                    "lon": round(pos[1], 6) if pos else None,
                    "coast_dist_m": props.get("coast_dist_m"),
                    "signals": sorted(sigs),
                    "osm_refs": refs,
                }
            )
            continue

        kept.append(feat)
        if rev_flag and pos is not None:
            review_queue.append(
                {
                    "flag": rev_flag,
                    "pub_id": pub_id,
                    "kind": kind,
                    "name": name,
                    "lat": round(pos[0], 6),
                    "lon": round(pos[1], 6),
                    "coast_dist_m": props.get("coast_dist_m"),
                    "signals": sorted(sigs),
                    "osm_refs": refs,
                }
            )

    cleaned = dict(doc)
    cleaned["features"] = kept
    report = {
        "kind": kind,
        "input_count": len(feats),
        "kept_count": len(kept),
        "rejected_count": len(feats) - len(kept),
        "review_flagged_count": len(review_queue),
        "rejected_by_reason": dict(sorted(reason_counts.items())),
        "rejected_sample": rejected_audit[:50],
    }
    return cleaned, report, review_queue


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Stage-2 Plausibility Verification & Coordinate-Anchored Blacklist Filter."
    )
    ap.add_argument("--in", dest="in_path", type=pathlib.Path, required=True, help="Input Stage-1 GeoJSON")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output verified Stage-2 GeoJSON")
    ap.add_argument("--kind", choices=("anchorage", "marina", "mooring", "boatyard"), required=True)
    ap.add_argument("--exclusions", type=pathlib.Path, default=None, help="Optional berth-exclusions.json")
    ap.add_argument("--marinas-ref", type=pathlib.Path, default=None, help="Optional marinas GeoJSON for cross-type mooring sanity")
    ap.add_argument("--report", type=pathlib.Path, default=None, help="Optional JSON report path")
    ap.add_argument("--review-queue", type=pathlib.Path, default=None, help="Optional review queue JSON path")
    args = ap.parse_args()

    doc = json.loads(args.in_path.read_bytes())
    excl_doc = json.loads(args.exclusions.read_bytes()) if (args.exclusions and args.exclusions.is_file()) else None
    marina_pts = None
    if args.kind == "mooring" and args.marinas_ref and args.marinas_ref.is_file():
        mdoc = json.loads(args.marinas_ref.read_bytes())
        marina_pts = []
        for f in mdoc.get("features") or ():
            sigs = set((f.get("properties") or {}).get("signals") or ())
            if sigs & {"pier_basin_dense", "pier_cluster", "nearby_piers", "enc_ponton_basin"}:
                p = _feat_coords(f)
                if p:
                    marina_pts.append(p)

    cleaned, report, review_q = filter_geojson_stage2(
        doc, args.kind, exclusions_doc=excl_doc, marina_basin_pts=marina_pts
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cleaned, separators=(",", ":"), ensure_ascii=False) + "\n")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.review_queue:
        args.review_queue.parent.mkdir(parents=True, exist_ok=True)
        args.review_queue.write_text(json.dumps({"kind": args.kind, "count": len(review_q), "items": review_q}, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "rejected_sample"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
