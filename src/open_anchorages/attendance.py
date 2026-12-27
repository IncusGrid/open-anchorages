"""Local coastal cruising activity and charter-base proximity index."""

import json

import numpy as np
from scipy.spatial import cKDTree


class Attendance:
    """Spatial index of nearby marine services, moorings, bays, and charter bases."""

    def __init__(self, coast, files, tile_id):
        self.items = []
        self.xy = []

        def add(kind, x, y, ev):
            self.xy.append(coast.forward(x, y))
            self.items.append((kind, ev))

        for layer in ("access", "osm", "recreation"):
            key = f"{layer}_{tile_id}.json"
            if key not in files:
                continue
            path, evidence = files[key]
            for obj in json.loads(path.read_bytes())["elements"]:
                tags = obj["tags"]
                pos = obj.get("center", obj)
                kind = None
                if tags.get("amenity") in ("boat_rental", "boat_sharing"):
                    kind = "rental"
                elif tags.get("seamark:type") in ("anchorage", "anchor_berth"):
                    kind = "anchor"
                elif tags.get("seamark:type") == "mooring" or tags.get("mooring", "no") not in ("no", "private"):
                    kind = "mooring"
                elif tags.get("natural") in ("bay", "beach", "cove"):
                    kind = tags["natural"]
                elif tags.get("leisure") in ("marina", "slipway") or tags.get("seamark:type") in (
                    "harbour",
                    "small_craft_facility",
                ):
                    kind = "service"
                elif tags.get("man_made") in ("pier", "jetty", "quay"):
                    kind = "pier"
                elif layer == "recreation":
                    kind = "recreation"
                if kind:
                    add(kind, pos["lon"], pos["lat"], dict(evidence, id=f"{obj['type']}/{obj['id']}", kind=kind))
        self.tree = cKDTree(np.asarray(self.xy).reshape(-1, 2))
        self.rentals = [i for i, (kind, _) in enumerate(self.items) if kind == "rental"]
        self.centers = cKDTree(self.tree.data[self.rentals])

    def inspect(self, point, circuit=18520):
        """Return nearby coastal support counts within 650 m and charter hubs within `circuit` m."""
        support = {}
        for i in sorted(self.tree.query_ball_point(point, 650)):
            kind, ev = self.items[i]
            support.setdefault(kind, {}).setdefault((ev["source"], ev["version"], ev["id"]), ev)
        for j in sorted(self.centers.query_ball_point(point, circuit)):
            kind, ev = self.items[self.rentals[j]]
            support.setdefault(kind, {})[(ev["source"], ev["version"], ev["id"])] = ev
        return support
