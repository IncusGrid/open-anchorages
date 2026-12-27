"""Public NOAA Electronic Navigational Chart (S-57 ENC) anchorage and hazard reader."""

import xml.etree.ElementTree as ET

import pyogrio
import shapely


def charts(files, box):
    """Extract charted anchorages (`ACHARE`, `ACHBRT`) and navigational hazard zones within `box`."""
    if "All_ENCs.zip" not in files or "ENCProdCat.xml" not in files:
        return [], []
    archive, ev = files["All_ENCs.zip"]
    catalog, cat = files["ENCProdCat.xml"]
    area = shapely.box(*box)
    seeds = []
    zones = []
    for cell in ET.parse(catalog).iter("cell"):
        if cell.findtext("status") != "Active" or int(cell.findtext("cscale")) > 150000:
            continue
        coords = [(float(v.findtext("long")), float(v.findtext("lat"))) for v in cell.iter("vertex")]
        if not coords or not shapely.intersects(area, shapely.envelope(shapely.MultiPoint(coords))):
            continue
        name = cell.findtext("name")
        path = f"/vsizip/{archive}/ENC_ROOT/{name}/{name}.000"
        for layer, _ in pyogrio.list_layers(path):
            if layer not in (
                "ACHARE", "ACHBRT", "CBLSUB", "TSSLPT", "TSSZNE",
                "FAIRWY", "FERYRT", "RESARE", "LNDARE",
            ):
                continue
            meta, _, wkb, values = pyogrio.raw.read(path, layer=layer, bbox=tuple(box))
            fields = dict(zip(meta["fields"], values))
            for idx, geom in enumerate(shapely.from_wkb(wkb)):
                if geom is None or geom.is_empty:
                    continue
                if layer in ("ACHARE", "ACHBRT"):
                    point = geom.representative_point()
                    if area.covers(point):
                        label = fields["OBJNAM"][idx] or ""
                        seeds.append(
                            (
                                point.x,
                                point.y,
                                label,
                                dict(ev, id=f"{name}/{layer}/{fields['LNAM'][idx]}", catalog=cat["sha256"]),
                            )
                        )
                elif layer != "RESARE" or "1" in str(fields["RESTRN"][idx]).split(","):
                    zones.append((layer, geom))
    return seeds, zones
