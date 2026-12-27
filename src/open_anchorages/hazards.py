"""Navigational hazard exclusion masks (ENC zones, ferry/cable corridors, ports, reefs)."""

import json
import re

import numpy as np
import shapely

_TOUR_RE = re.compile(r"\b(tour|excursion|sightseeing|boat\s+tour|cruise)\b", re.I)


def excluded_hazards(coast, files, tile_id, chart_zones):
    """Exclude areal hazards, commercial port/container basins, busy multi-ferry hubs,
    drying tidal flats/mangroves/mud, linear ferry/cable corridors, and mapped reefs.

    Non-vehicle sightseeing/excursion boat tours and single foot-only passenger shuttles
    are exempt unless >= 3 distinct ferry routes converge into a major hub fairway.
    """
    tidal_wetlands = {"tidalflat", "mangrove", "saltmarsh", "mud", "reedbed"}
    heavy_cargos = {
        "container", "containers", "liquid_bulk", "oil", "lng", "lpg",
        "chemical", "chemicals", "coal", "ore", "bulk", "vehicles", "ro-ro",
    }
    key = f"hazards_{tile_id}.json"
    points = shapely.points(coast.ll)
    land = [geom for layer, geom in chart_zones if layer == "LNDARE"]
    coast.chart_land = np.zeros(len(points), bool)
    if land:
        coast.chart_land[shapely.STRtree(land).query(points, predicate="intersects")[0]] = True

    zones = [
        shapely.transform(geom, coast.forward, interleaved=False).buffer(150)
        for layer, geom in chart_zones
        if layer != "LNDARE"
    ]
    ferry_lines = []
    seen_ferries = set()
    evidence = None
    ways = []
    if key in files:
        path, evidence = files[key]
        ways = json.loads(path.read_bytes())["elements"]
    for way in ways:
        xy = [coast.forward(pt["lon"], pt["lat"]) for pt in way["geometry"]]
        if len(xy) < 2:
            continue
        line = shapely.LineString(xy)
        wtags = way.get("tags", {})
        if wtags.get("route") == "ferry":
            is_vehicle = (
                wtags.get("motor_vehicle") == "yes"
                or wtags.get("hgv") == "yes"
                or wtags.get("car") == "yes"
            )
            txt = " ".join(str(wtags.get(k, "")) for k in ("name", "name:en", "description"))
            if not is_vehicle and (wtags.get("access") == "customers" or _TOUR_RE.search(txt)):
                continue
            fkey = (str(way.get("id", "")), txt.strip().lower())
            if fkey not in seen_ferries:
                seen_ferries.add(fkey)
                ferry_lines.append((line, is_vehicle))
            is_foot_only = (
                wtags.get("foot") == "yes"
                or wtags.get("bicycle") == "yes"
                or wtags.get("motor_vehicle") == "no"
                or wtags.get("motorcar") == "no"
            ) and not is_vehicle
            if not is_foot_only:
                zones.append(line.buffer(80))
            continue

        if wtags.get("seamark:type") == "cable_submarine":
            zones.append(line.buffer(80))
            continue

        is_vehicle_term = (
            wtags.get("amenity") == "ferry_terminal"
            and (
                wtags.get("motor_vehicle") == "yes"
                or wtags.get("hgv") == "yes"
                or wtags.get("car") == "yes"
                or wtags.get("ferry") == "trunk"
            )
        )
        if wtags.get("amenity") == "ferry_terminal" and not is_vehicle_term:
            continue

        is_heavy_port = (
            wtags.get("man_made") == "container_terminal"
            or str(wtags.get("cargo", "")).lower() in heavy_cargos
            or wtags.get("harbour") in ("commercial", "industrial", "military", "ferry")
            or is_vehicle_term
        )
        is_light_port = (
            wtags.get("industrial") == "port"
            or wtags.get("landuse") in ("port", "harbour")
        )
        is_tidal_flat = (
            wtags.get("natural") in ("mud", "shoal")
            or (wtags.get("natural") == "wetland" and wtags.get("wetland") in tidal_wetlands)
        )
        buf_m = 240 if is_heavy_port else (70 if is_light_port else (5 if is_tidal_flat else 150))
        if line.is_ring and len(xy) >= 4:
            zones.append(shapely.Polygon(line).buffer(buf_m))
        else:
            zones.append(line.buffer(buf_m))
    for rg in getattr(coast, "reef_geoms", ()):
        zones.append(rg.buffer(65))

    pts_m = shapely.points(coast.xy_m)
    mask = np.zeros(len(points), bool)
    if zones:
        mask[shapely.STRtree(zones).query(pts_m, predicate="intersects")[0]] = True

    if len(ferry_lines) >= 2 and len(pts_m):
        f_bufs = [fl.buffer(250.0) for fl, _ in ferry_lines]
        hits = shapely.STRtree(f_bufs).query(pts_m, predicate="intersects")
        if hits.shape[1]:
            mask |= np.bincount(hits[0], minlength=len(points)) >= 3
        veh_bufs = [fl.buffer(250.0) for fl, is_v in ferry_lines if is_v]
        if len(veh_bufs) >= 2:
            vhits = shapely.STRtree(veh_bufs).query(pts_m, predicate="intersects")
            if vhits.shape[1]:
                mask |= np.bincount(vhits[0], minlength=len(points)) >= 2

    return mask, evidence
