"""Official hydrographic point readers (Kartverket, NGA World Port Index, NOAA Coast Pilot)."""

import csv
import io
import re
import zipfile
from xml.etree import ElementTree as ET

import shapely
from pyproj import Transformer

ANCHOR = re.compile(r"\banchor(?:s|ages?|ing|ed)?\b", re.IGNORECASE)
NEGATIVE = re.compile(
    r"\b(prohibited|avoid|unsafe|forbidden|restricted|do not|not recommended|no (?:safe |good |suitable )?anchor\w*|poor holding|not (?:a |an )?(?:good |safe )?anchor\w*)\b",
    re.IGNORECASE,
)


def kartverket(files):
    if "Ankerplasser.zip" not in files:
        return
    path, ev = files["Ankerplasser.zip"]
    project = Transformer.from_crs(25833, 4326, always_xy=True).transform
    with zipfile.ZipFile(path) as archive:
        (member,) = [name for name in archive.namelist() if name.endswith(".gml")]
        root = ET.fromstring(archive.read(member))
    for obj in root.iterfind(".//{*}Ankringspunkt"):
        point = obj.find(".//{*}Point")
        if point.attrib["srsName"] != "urn:ogc:def:crs:EPSG::25833":
            raise ValueError("Unexpected Kartverket CRS")
        status = obj.findtext("{*}sjøstatus")
        if status not in {"offentligFelles", "ikkeIBruk"}:
            continue
        x, y = project(*map(float, point.findtext("{*}pos").split()))
        yield (
            x,
            y,
            "",
            dict(
                ev,
                id=obj.findtext(".//{*}lokalId"),
                kind="retired" if status == "ikkeIBruk" else "anchor",
                status=status,
            ),
        )


def ports(files):
    if "WPI.zip" not in files:
        return
    path, ev = files["WPI.zip"]
    with zipfile.ZipFile(path) as archive:
        (member,) = [name for name in archive.namelist() if name.endswith(".csv")]
        with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                tank = row["Harbor Use"] in {"Cargo", "Military", "Ferry"}
                suitable = (
                    (row["Facilities - Anchorage"] == "Yes" or row["Good Holding Ground"] == "Yes")
                    and not tank
                    and row["Good Holding Ground"] != "No"
                )
                yield (
                    float(row["Longitude"]),
                    float(row["Latitude"]),
                    row["Main Port Name"].strip(),
                    dict(
                        ev,
                        id=row["World Port Index Number"].strip(),
                        kind="port_anchor" if suitable else "port",
                        feature_code=None if suitable else "LANDMARK",
                    ),
                )


def coast_pilots(files):
    for key, (path, ev) in sorted(files.items()):
        if ev["source"] != "NOAA Coast Pilot" or not key.startswith("CPB"):
            continue
        raw = path.read_bytes()
        if b" SYSTEM " in raw or b" PUBLIC " in raw[:512]:
            raise ValueError("External XML definitions are not supported")
        root = ET.fromstring(raw)
        for pos, paragraph in enumerate(root.iter("paragraph"), 1):
            t = " ".join("".join(paragraph.itertext()).split())
            if not ANCHOR.search(t) or NEGATIVE.search(t):
                continue
            for j, obj in enumerate(paragraph.iter("CP_GEO_LOC"), 1):
                attr = obj.attrib
                if attr.get("feature_class") not in {
                    "Bay", "Harbor", "Cove", "Anchorage",
                    "Populated Place", "Island", "Cape", "Beach",
                }:
                    continue
                try:
                    x, y = float(attr["long_dec"]), float(attr["lat_dec"])
                except (KeyError, ValueError):
                    continue
                water = attr["feature_class"] in {"Bay", "Harbor", "Cove", "Anchorage"}
                yield (
                    x,
                    y,
                    attr.get("feature_name", "").strip() if water else "",
                    dict(
                        ev,
                        id=f"{key}/paragraph/{pos}/CP_GEO_LOC/{j}",
                        kind="pilot_water" if water else "pilot_landmark",
                        feature_class=attr["feature_class"],
                    ),
                )


def load_for_tiles(files, tiles):
    """Route official hydrographic points (Kartverket, NGA WPI, NOAA Coast Pilot) into coastal tiles."""
    polys = [
        shapely.box(max(-180.0, t["padded"][0]), t["padded"][1], min(180.0, t["padded"][2]), t["padded"][3])
        for t in tiles
    ]
    tids = [t["id"] for t in tiles]
    tree = shapely.STRtree(polys)
    records = {tid: [] for tid in tids}
    for generator in (kartverket, ports, coast_pilots):
        for rec in generator(files):
            hits = tree.query(shapely.Point(rec[0], rec[1]), predicate="intersects")
            for hi in hits:
                records[tids[int(hi)]].append(rec)
    return records
