"""Self-retiring cross-release GeoJSON patch merger (preserves original `source_release` provenance)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _hav_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _feat_lat_lon(feat: dict[str, Any]) -> tuple[float, float]:
    coords = (feat.get("geometry") or {}).get("coordinates") or []
    if len(coords) >= 2:
        return float(coords[1]), float(coords[0])
    pr = feat.get("properties") or {}
    return float(pr["lat"]), float(pr["lon"])


def merge_patches(
    base_fc: dict[str, Any],
    add_feats: list[dict[str, Any]],
    *,
    min_dist_m: float = 400.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Merge cross-release carryover features into `base_fc`, skipping any within `min_dist_m`."""
    base_feats = list(base_fc.get("features") or [])
    cell = 0.02
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    seen_ids: set[str] = set()

    def _index_pt(lat: float, lon: float) -> None:
        grid.setdefault((int(math.floor(lat / cell)), int(math.floor(lon / cell))), []).append((lat, lon))

    for f in base_feats:
        fid = f.get("id") or (f.get("properties") or {}).get("id")
        if fid:
            seen_ids.add(str(fid))
        _index_pt(*_feat_lat_lon(f))

    kept: list[dict[str, Any]] = []
    retired = 0
    by_release: dict[str, int] = {}
    for f in add_feats:
        fid = str(f.get("id") or (f.get("properties") or {}).get("id") or "")
        if fid and fid in seen_ids:
            retired += 1
            continue
        lat, lon = _feat_lat_lon(f)
        gy, gx = int(math.floor(lat / cell)), int(math.floor(lon / cell))
        near = False
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                for bla, blo in grid.get((gy + dy, gx + dx), ()):
                    if _hav_m(lat, lon, bla, blo) < min_dist_m:
                        near = True
                        break
                if near:
                    break
            if near:
                break
        if near:
            retired += 1
            continue
        if fid:
            seen_ids.add(fid)
        _index_pt(lat, lon)
        kept.append(f)
        sr = str((f.get("properties") or {}).get("source_release") or "").strip()
        if sr:
            by_release[sr] = by_release.get(sr, 0) + 1

    merged = {"type": "FeatureCollection", "features": base_feats + kept}
    if "notice" in base_fc:
        merged["notice"] = base_fc["notice"]
    stats = {
        "base": len(base_feats),
        "additions_total": len(add_feats),
        "added": len(kept),
        "retired_already_discovered": retired,
        "by_release": dict(sorted(by_release.items())),
        "merged_total": len(base_feats) + len(kept),
    }
    return merged, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Self-retiring merge of cross-release GeoJSON patches.")
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--additions", type=Path, action="append", required=True, help="Patch GeoJSON file or directory (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-dist-m", type=float, default=400.0)
    args = ap.parse_args(argv)

    base_fc = json.loads(args.base.read_bytes())
    add_paths: list[Path] = []
    for p in args.additions:
        if p.is_dir():
            add_paths.extend(sorted(p.glob("*.geojson")))
        elif p.is_file():
            add_paths.append(p)
        else:
            raise FileNotFoundError(f"Patch path not found: {p}")
    add_feats: list[dict[str, Any]] = []
    for p in add_paths:
        add_feats.extend(json.loads(p.read_bytes()).get("features") or [])
    merged, stats = merge_patches(base_fc, add_feats, min_dist_m=args.min_dist_m)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(merged, separators=(",", ":"), ensure_ascii=False))
    print(
        f"Merged {stats['base']} base + {stats['added']}/{stats['additions_total']} patches "
        f"(retired={stats['retired_already_discovered']} | by_release={stats['by_release']}) -> {stats['merged_total']} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
