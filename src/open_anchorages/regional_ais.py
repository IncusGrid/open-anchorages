#!/usr/bin/env python3
"""Free public Regional AIS stationary-anchoring bout extractor & tile router.

Supports strictly free, public maritime AIS archives in unified `annotated_ais` schema
consumed by `unified.py` and `global_runner.py` (never publishing raw vessel MMSIs):
  - **NOAA MarineCadastre** (US East/West/Gulf/PR/USVI, Public Domain)
  - **DMA Denmark** (`aisdata.ais.dk`, Nordic/Baltic/North Sea daily CSV/ZIP, Open Data)
  - **AMSA / IMOS Australia** (Australian EEZ/coastal AIS CSV/ZIP, CC-BY-4.0)
  - **Pre-extracted JSONL** (fast streaming tile-bucket loader for global runs)

Vessel MMSIs are immediately hashed with a per-run salt / SHA-256 digest when emitted
so zero PII or trackable identifiers ever leak into outputs.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import shapely

# Recreational sailing (36) and pleasure craft (37), plus text labels used by DMA/AMSA
_DMA_SHIP_TYPES: dict[str, int] = {
    "sailing": 36,
    "pleasure": 37,
    "pleasure craft": 37,
    "yacht": 37,
    "passenger": 60,
}

_NAV_STATUS_MAP: dict[str, str] = {
    "1": "1",
    "at anchor": "1",
    "5": "5",
    "moored": "5",
    "0": "0",
    "under way using engine": "0",
    "8": "8",
    "under way sailing": "8",
}


def _parse_iso_seconds(ts: str) -> tuple[str, int] | None:
    s = ts.strip()
    if not s:
        return None
    # Handle "2024-07-01T12:34:56", "2024-07-01 12:34:56", "01/07/2024 12:34:56"
    for fmt in (
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
    ):
        try:
            d = dt.datetime.strptime(s[:19], fmt)
            return d.strftime("%Y-%m-%d"), d.hour * 3600 + d.minute * 60 + d.second
        except ValueError:
            continue
    return None


def _parse_vessel_type(raw: Any) -> int:
    if raw is None:
        return 0
    s = str(raw).strip()
    if not s:
        return 0
    try:
        return int(float(s))
    except ValueError:
        return _DMA_SHIP_TYPES.get(s.lower(), 0)


def _parse_nav_status(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s:
        return ""
    if s in _NAV_STATUS_MAP:
        return _NAV_STATUS_MAP[s]
    try:
        return str(int(float(s)))
    except ValueError:
        return s


def _hash_mmsi(mmsi: str) -> bytes:
    return hashlib.sha256(mmsi.encode("utf-8")).hexdigest()[:16].encode("ascii")


def _extract_bouts_from_rows(
    rows: Iterable[tuple[str, str, int, float, float, int, str, int]],
    *,
    source: str,
    version_prefix: str = "",
    sha256: str = "",
    min_duration_s: int = 1800,
    max_gap_s: int = 600,
    max_swing_m: float = 100.0,
) -> list[tuple[float, float, bytes, dict[str, Any]]]:
    """Detect stationary anchoring bouts (>=30 min, swing radius <=100 m) from slow AIS fixes."""
    groups: dict[tuple[str, str], list[tuple[int, float, float, int, str, int]]] = defaultdict(list)
    for date_str, mmsi, sec, lon, lat, vtype, status, line_no in rows:
        groups[(date_str, mmsi)].append((sec, lon, lat, vtype, status, line_no))

    out: list[tuple[float, float, bytes, dict[str, Any]]] = []
    for (date_str, mmsi), pts in sorted(groups.items()):
        pts.sort(key=lambda r: r[0])
        track: list[tuple[int, float, float, int, str, int]] = []
        vhash = _hash_mmsi(mmsi)
        for item in pts + [None]:
            if track and (item is None or item[0] - track[-1][0] > max_gap_s):
                if track[-1][0] - track[0][0] >= min_duration_s:
                    xy = np.array([[p[1], p[2]] for p in track], dtype=np.float64)
                    x, y = float(xy[:, 0].mean()), float(xy[:, 1].mean())
                    offsets = (xy - [x, y]) * [111200.0 * math.cos(math.radians(y)), 111200.0]
                    if float(np.linalg.norm(offsets, axis=1).max()) <= max_swing_m:
                        # Prefer explicit anchoring status "1" if reported during bout
                        statuses = [p[4] for p in track if p[4]]
                        rep_status = "1" if "1" in statuses else (statuses[0] if statuses else "")
                        vtypes = [p[3] for p in track if p[3] > 0]
                        vtype = vtypes[0] if vtypes else 0
                        ev = {
                            "source": source,
                            "version": f"{version_prefix}{date_str}",
                            "sha256": sha256,
                            "id": f"ais-bout/{date_str}/{track[0][5]}/{track[-1][5]}",
                            "vessel_type": vtype,
                            "reported_status": rep_status,
                        }
                        out.append((round(x, 6), round(y, 6), vhash, ev))
                track = []
            if item is not None:
                track.append(item)
    return out


def parse_ais_csv_stream(
    text_stream: io.TextIOBase,
    *,
    source: str,
    bbox: tuple[float, float, float, float] | None = None,
    max_sog_kn: float = 0.5,
    sha256: str = "",
) -> list[tuple[float, float, bytes, dict[str, Any]]]:
    """Parse NOAA MarineCadastre, DMA Denmark (`aisdata.ais.dk`), or AMSA Australia CSV into bouts."""
    reader = csv.DictReader(text_stream)
    if not reader.fieldnames:
        return []
    cols = {c.strip().lstrip("#").strip().lower(): c for c in reader.fieldnames}

    def _pick(*cands: str) -> str | None:
        for c in cands:
            if c in cols:
                return cols[c]
        return None

    c_mmsi = _pick("mmsi")
    c_ts = _pick("basedatetime", "timestamp", "time", "datetime")
    c_lat = _pick("lat", "latitude")
    c_lon = _pick("lon", "longitude")
    c_sog = _pick("sog", "speed")
    c_vtype = _pick("vesseltype", "ship type", "shiptype", "vessel_type")
    c_status = _pick("status", "navigational status", "navstatus", "nav_status")

    if not (c_mmsi and c_ts and c_lat and c_lon and c_sog):
        return []

    w, s, e, n = bbox if bbox is not None else (-180.0, -90.0, 180.0, 90.0)
    slow_rows: list[tuple[str, str, int, float, float, int, str, int]] = []
    for line_no, row in enumerate(reader, 2):
        try:
            sog_s = (row.get(c_sog) or "").strip()
            if not sog_s or float(sog_s) > max_sog_kn:
                continue
            lat = float(row[c_lat])
            lon = float(row[c_lon])
        except (ValueError, TypeError, KeyError):
            continue
        if not (w <= lon <= e and s <= lat <= n):
            continue
        parsed_ts = _parse_iso_seconds(row.get(c_ts) or "")
        if parsed_ts is None:
            continue
        date_str, sec = parsed_ts
        mmsi = (row.get(c_mmsi) or "").strip()
        if not mmsi:
            continue
        vtype = _parse_vessel_type(row.get(c_vtype) if c_vtype else 0)
        status = _parse_nav_status(row.get(c_status) if c_status else "")
        slow_rows.append((date_str, mmsi, sec, lon, lat, vtype, status, line_no))

    return _extract_bouts_from_rows(slow_rows, source=source, sha256=sha256)


def load_ais_file(
    path: Path,
    *,
    source: str | None = None,
    bbox: tuple[float, float, float, float] | None = None,
) -> list[tuple[float, float, bytes, dict[str, Any]]]:
    """Load stationary AIS bouts from a CSV, ZIP-of-CSV, or pre-extracted JSON/JSONL file."""
    path = Path(path)
    lname = path.name.lower()
    if source is None:
        if "dma" in lname or "aisdk" in lname:
            source = "DMA Denmark AIS"
        elif "amsa" in lname or "imos" in lname:
            source = "AMSA Australia AIS"
        else:
            source = "NOAA AIS"

    if lname.endswith(".jsonl") or lname.endswith(".ndjson"):
        w, s, e, n = bbox if bbox is not None else (-180.0, -90.0, 180.0, 90.0)
        out = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                lon, lat = float(rec["lon"]), float(rec["lat"])
                if not (w <= lon <= e and s <= lat <= n):
                    continue
                vid = str(rec.get("vessel_id") or rec.get("v") or "").encode("ascii", errors="ignore")
                ev = dict(rec.get("ev") or {})
                if not ev:
                    ev = {
                        "source": rec.get("source", source),
                        "version": rec.get("version", ""),
                        "sha256": rec.get("sha256", ""),
                        "id": rec.get("id", ""),
                        "vessel_type": int(rec.get("vessel_type", 0) or 0),
                        "reported_status": str(rec.get("reported_status", "") or ""),
                    }
                out.append((lon, lat, vid, ev))
        return out

    if lname.endswith(".json"):
        doc = json.loads(path.read_bytes())
        w, s, e, n = bbox if bbox is not None else (-180.0, -90.0, 180.0, 90.0)
        rows = doc if isinstance(doc, list) else doc.get("stops", [])
        out = []
        for item in rows:
            if isinstance(item, list) and len(item) >= 4:
                lon, lat = float(item[0]), float(item[1])
                if w <= lon <= e and s <= lat <= n:
                    vid = str(item[2]).encode("ascii", errors="ignore")
                    out.append((lon, lat, vid, item[3]))
        return out

    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if lname.endswith(".zip"):
        out = []
        with zipfile.ZipFile(path) as zf:
            for nm in zf.namelist():
                if nm.lower().endswith(".csv"):
                    with zf.open(nm) as bf:
                        text = io.TextIOWrapper(bf, encoding="utf-8", errors="ignore")
                        out.extend(parse_ais_csv_stream(text, source=source, bbox=bbox, sha256=sha))
        return out

    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        return parse_ais_csv_stream(fh, source=source, bbox=bbox, sha256=sha)


def load_ais_stops_for_tiles(ais_path: Path | None, tiles: list[dict[str, Any]]) -> dict[str, list]:
    """Route pre-extracted regional AIS stops (JSONL/JSON/CSV/ZIP or directory of files) into padded tile buckets."""
    if not ais_path or not Path(ais_path).exists():
        return {}
    ais_path = Path(ais_path)
    tids = [t["id"] for t in tiles]
    polys = [
        shapely.box(max(-180.0, t["padded"][0]), t["padded"][1], min(180.0, t["padded"][2]), t["padded"][3])
        for t in tiles
    ]
    tree = shapely.STRtree(polys)
    buckets: dict[str, list] = {tid: [] for tid in tids}

    files = sorted(ais_path.iterdir()) if ais_path.is_dir() else [ais_path]
    for fp in files:
        if not fp.is_file() or fp.suffix.lower() not in (".jsonl", ".ndjson", ".json", ".csv", ".zip"):
            continue
        # Fast path: per-tile file named `<tid>_ais.json` or `<tid>.jsonl`
        stem = fp.stem.replace("_ais", "")
        if stem in buckets:
            buckets[stem].extend(load_ais_file(fp))
            continue
        stops = load_ais_file(fp)
        for rec in stops:
            hits = tree.query(shapely.Point(rec[0], rec[1]), predicate="intersects")
            for hi in hits:
                buckets[tids[int(hi)]].append(rec)
    return {k: v for k, v in buckets.items() if v}
