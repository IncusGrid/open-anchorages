"""Metric coastal lattice and directional exposure."""

import numpy as np
import pyogrio
import rasterio
import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage

STEP = 75
PAD = 4500
BEARINGS = np.arange(0, 360, 10)
RAYS = np.stack([-np.cos(np.radians(BEARINGS)), np.sin(np.radians(BEARINGS))], axis=1)
RAYS = np.rint(RAYS[:, None, :] * np.arange(1, 41)[None, :, None]).astype(int)


def fetch(mask, cells):
    out = []
    for start in range(0, len(cells), 1024):
        r, c = cells[start : start + 1024].T
        hits = mask[r[:, None, None] + RAYS[:, :, 0], c[:, None, None] + RAYS[:, :, 1]]
        out.append(np.where(hits.any(2), hits.argmax(2) + 1, 41))
    return np.vstack(out) if out else np.empty((0, len(BEARINGS)), int)


class Coast:
    def __init__(self, box, files, region, osm_path=None, nearshore=False, osm_only_land=False, use_dtm2024=False):
        self.box = list(box)
        w, s, e, n = box
        crs = f"+proj=aeqd +lat_0={(s + n) / 2} +lon_0={(w + e) / 2} +datum=WGS84 +units=m"
        self.forward = Transformer.from_crs(4326, crs, always_xy=True).transform
        inverse = Transformer.from_crs(crs, 4326, always_xy=True).transform
        x, y = self.forward([w, e, w, e], [s, s, n, n])
        extent = np.ceil((np.max(np.abs([x, y]), axis=1) + PAD) / STEP).astype(int)
        self.origin = extent[::-1]
        transform = from_origin(-extent[0] * STEP, extent[1] * STEP, STEP, STEP)
        self.osm_only_land = bool(osm_path and osm_only_land)
        self.extra = []
        bounds = (w - 1, s - 0.25, e + 1, n + 0.25)
        if self.osm_only_land:
            self.evidence = (
                files["gshhg-shp-2.3.7.zip"][1]
                if "gshhg-shp-2.3.7.zip" in files
                else files["land-polygons-split-4326.zip"][1]
            )
            raw = pyogrio.raw.read(osm_path, bbox=bounds, columns=[])[2]
            extra = shapely.clip_by_rect(shapely.from_wkb(raw), *bounds)
            self.land = extra[~shapely.is_empty(extra)]
            self.extra = [
                dict(files["land-polygons-split-4326.zip"][1], id="land_polygons")
            ]
        else:
            path, self.evidence = files["gshhg-shp-2.3.7.zip"]
            raw = pyogrio.raw.read(
                f"/vsizip/{path}/GSHHS_shp/f/GSHHS_f_L1.shp", bbox=bounds, columns=[]
            )[2]
            land = shapely.clip_by_rect(shapely.from_wkb(raw), *bounds)
            self.land = land[~shapely.is_empty(land)]
            if osm_path:
                raw = pyogrio.raw.read(osm_path, bbox=bounds, columns=[])[2]
                extra = shapely.clip_by_rect(shapely.from_wkb(raw), *bounds)
                self.land = np.concatenate([self.land, extra[~shapely.is_empty(extra)]])
                self.extra = [
                    dict(files["land-polygons-split-4326.zip"][1], id="land_polygons")
                ]
        projected = shapely.transform(self.land, self.forward, interleaved=False)
        self.mask = rasterize(
            projected,
            out_shape=tuple(2 * self.origin),
            transform=transform,
            all_touched=True,
            dtype="uint8",
        )
        # Non-inflated center-pixel mask at 75 m and 2x finer 37.5 m for ocean connectivity
        # so 50-90 m wide navigable granite fjord entrances and harbor breakwaters never seal.
        self.nav_mask = rasterize(
            projected,
            out_shape=tuple(2 * self.origin),
            transform=transform,
            all_touched=False,
            dtype="uint8",
        )
        transform_2x = from_origin(-extent[0] * STEP, extent[1] * STEP, STEP / 2.0, STEP / 2.0)
        self.nav_mask_2x = rasterize(
            projected,
            out_shape=tuple(4 * self.origin),
            transform=transform_2x,
            all_touched=False,
            dtype="uint8",
        )
        # Sea-connected navigable estuaries / tidal rivers: carve only OSM estuary polygons
        # geometrically connected to open ocean with >= ~75 m navigable channel width.
        self.estuary_geoms_wgs84 = []
        est_key = f"estuaries_{region}.json"
        if osm_path and est_key in files:
            import json
            epath, eev = files[est_key]
            edoc = json.loads(epath.read_bytes())
            est_proj = []
            est_wgs = []
            for el in edoc.get("elements", []):
                pts = el.get("geometry")
                if not pts or len(pts) < 4:
                    continue
                if pts[0] != pts[-1]:
                    pts = list(pts) + [pts[0]]
                g_wgs = shapely.Polygon([(p["lon"], p["lat"]) for p in pts])
                if g_wgs.is_empty or not g_wgs.is_valid:
                    g_wgs = shapely.make_valid(g_wgs)
                if g_wgs.is_empty:
                    continue
                est_proj.append(shapely.transform(g_wgs, self.forward, interleaved=False))
                est_wgs.append(g_wgs)
            if est_proj:
                est_2x = rasterize(
                    est_proj,
                    out_shape=self.nav_mask_2x.shape,
                    transform=transform_2x,
                    all_touched=False,
                    dtype="uint8",
                )
                ocean_2x = self.nav_mask_2x == 0
                est_raw_2x = est_2x > 0
                ocean_reach_2x = ndimage.binary_dilation(ocean_2x, iterations=1)
                lbl_2x, n_lbl = ndimage.label(ocean_reach_2x | est_raw_2x)
                if n_lbl:
                    ocean_lbls = np.unique(lbl_2x[ocean_2x])
                    ocean_lbls = ocean_lbls[ocean_lbls > 0]
                    conn_est_2x = est_raw_2x & np.isin(lbl_2x, ocean_lbls)
                    carved_2x = ndimage.binary_opening(conn_est_2x, structure=np.ones((2, 2)))
                    if carved_2x.any():
                        self.nav_mask_2x[carved_2x] = 0
                        h75, w75 = self.mask.shape
                        carved_75 = carved_2x[: 2 * h75, : 2 * w75].reshape(h75, 2, w75, 2).sum(axis=(1, 3)) >= 2
                        self.mask[carved_75] = 0
                        self.nav_mask[carved_75] = 0
                        self._carved_75 = carved_75
                        self.estuary_geoms_wgs84 = est_wgs
                        self.extra.append(dict(eev, id=est_key))

        dist = (
            ndimage.distance_transform_edt(self.mask == 0)
            if self.mask.any()
            else np.zeros_like(self.mask)
        )
        cells = np.argwhere((dist >= (1 if nearshore else 2)) & (dist <= (8 if nearshore else 6)))
        xy = self.xy(cells)
        lon, lat = np.round(inverse(*xy.T), 7)
        keep = (w <= lon) & (lon <= e) & (s <= lat) & (lat <= n)
        self.cells = cells[keep]
        self.xy_m = xy[keep]
        self.ll = np.column_stack([lon[keep], lat[keep]])
        carved_75 = getattr(self, "_carved_75", None)
        self.in_estuary = (
            carved_75[self.cells[:, 0], self.cells[:, 1]].astype(bool)
            if (carved_75 is not None and len(self.cells))
            else np.zeros(len(self.cells), dtype=bool)
        )
        # Optional OSM reefs (full mode only) act as wave barriers in fetch raycasting
        # and are excluded as anchoring hazards (vital for coral lagoons like Society Islands).
        self.reef_geoms = []
        fetch_mask = self.mask
        reef_key = f"reefs_{region}.json"
        if osm_path and reef_key in files:
            import json
            rpath, rev = files[reef_key]
            r_doc = json.loads(rpath.read_bytes())
            for el in r_doc.get("elements", []):
                geoms_raw = []
                if "geometry" in el:
                    geoms_raw.append(el["geometry"])
                for mem in el.get("members", []):
                    if "geometry" in mem:
                        geoms_raw.append(mem["geometry"])
                for pts in geoms_raw:
                    if len(pts) < 2:
                        continue
                    rxy = [self.forward(p["lon"], p["lat"]) for p in pts]
                    g = shapely.Polygon(rxy) if (len(rxy) >= 4 and rxy[0] == rxy[-1]) else shapely.LineString(rxy)
                    if not g.is_empty:
                        self.reef_geoms.append(g)
            if self.reef_geoms:
                reef_mask = rasterize(
                    self.reef_geoms,
                    out_shape=self.mask.shape,
                    transform=transform,
                    all_touched=True,
                    dtype="uint8",
                )
                fetch_mask = np.maximum(self.mask, reef_mask)
                self.extra.append(dict(rev, id=reef_key))
        self.ranges = fetch(fetch_mask, self.cells)
        self.depth = self.slope = self.bathy = None
        key = f"mean_2024_{region}.tif" if (use_dtm2024 and f"mean_2024_{region}.tif" in files) else f"mean_2022_{region}.tif"
        global_keys = [k for k in ("emodnet_global.tif", "gebco_global.tif") if k in files]

        def _sample_raster(rpath, windowed):
            from rasterio.errors import WindowError
            from rasterio.windows import Window, from_bounds as win_from_bounds
            with rasterio.open(rpath) as ds:
                if windowed:
                    try:
                        win = win_from_bounds(w - 0.05, s - 0.05, e + 0.05, n + 0.05, ds.transform).round_offsets().round_lengths()
                        win = win.intersection(Window(0, 0, ds.width, ds.height))
                    except WindowError:
                        return None, None
                    if win.width < 2 or win.height < 2:
                        return None, None
                    a = -ds.read(1, window=win, masked=True).astype(np.float32).filled(np.nan)
                    tf_b = ds.window_transform(win)
                else:
                    a = -ds.read(1, masked=True).astype(np.float32).filled(np.nan)
                    tf_b = ds.transform
                a[np.abs(a) > 12000] = np.nan
                if not np.isfinite(a).any():
                    return None, None
                dy, dx = np.gradient(
                    a,
                    ds.res[1] * 111200,
                    ds.res[0] * 111200 * np.cos(np.radians((s + n) / 2)),
                )
                row, col = rasterio.transform.rowcol(tf_b, *self.ll.T)
                rr = np.clip(np.asarray(row, dtype=np.int64) + 1, 0, a.shape[0] + 1)
                cc = np.clip(np.asarray(col, dtype=np.int64) + 1, 0, a.shape[1] + 1)
                pad_a = np.pad(a, 1, constant_values=np.nan)
                pad_s = np.pad(np.hypot(dx, dy), 1, constant_values=np.nan)
                return pad_a[rr, cc], pad_s[rr, cc]

        if key in files:
            path, self.bathy = files[key]
            self.depth, self.slope = _sample_raster(path, windowed=False)
        elif f"gebco_{region}.txt" not in files and global_keys:
            depth_acc = np.full(len(self.ll), np.nan, dtype=np.float32)
            slope_acc = np.full(len(self.ll), np.nan, dtype=np.float32)
            primary_ev = None
            for gk in global_keys:
                gpath, gev = files[gk]
                d_s, s_s = _sample_raster(gpath, windowed=True)
                if d_s is None:
                    continue
                miss = ~np.isfinite(depth_acc)
                fill = miss & np.isfinite(d_s)
                if fill.any():
                    depth_acc[fill] = d_s[fill]
                    slope_acc[fill] = s_s[fill]
                    if primary_ev is None and (gk != "emodnet_global.tif" or fill.mean() >= 0.4):
                        primary_ev = gev
            if primary_ev is not None or np.isfinite(depth_acc).any():
                self.depth = depth_acc
                self.slope = slope_acc
                self.bathy = primary_ev or files[global_keys[-1]][1]

        elif f"gebco_{region}.txt" in files:
            path, self.bathy = files[f"gebco_{region}.txt"]
            lines = path.read_text().splitlines()
            grid = -np.array(
                [
                    np.fromstring(line.split(",", 1)[1], sep=",")
                    for line in lines
                    if line.startswith("[")
                ]
            )
            lat, lon = [
                np.fromstring(lines[i + 1], sep=",")
                for i, line in enumerate(lines)
                if line.startswith(("elevation.lat", "elevation.lon"))
            ]
            if grid.shape != (len(lat), len(lon)):
                raise ValueError("GEBCO grid size mismatch")
            grid[np.abs(grid) > 12000] = np.nan
            dy, dx = np.gradient(
                grid, 111200 / 240, 111200 * np.cos(np.radians((s + n) / 2)) / 240
            )
            col, row = np.rint((self.ll - [lon[0], lat[0]]) * 240).astype(int).T
            rr = np.clip(row + 1, 0, grid.shape[0] + 1)
            cc = np.clip(col + 1, 0, grid.shape[1] + 1)
            self.depth = np.pad(grid, 1, constant_values=np.nan)[rr, cc]
            self.slope = np.pad(np.hypot(dx, dy), 1, constant_values=np.nan)[rr, cc]
        else:
            raise ValueError("Missing bathymetry")

    def xy(self, cells):
        return (cells[:, ::-1] + 0.5 - self.origin[::-1]) * [STEP, -STEP]

    def visible(self, i, j):
        a, b = self.cells[[i, j]]
        count = int(np.max(np.abs(b - a))) * 2 + 1
        return not self.mask[
            tuple(np.rint(np.linspace(a, b, count)).astype(int).T)
        ].any()

    def visible_nav(self, i, j):
        a, b = self.cells[[i, j]]
        count = int(np.max(np.abs(b - a))) * 2 + 1
        nmask = getattr(self, "nav_mask", self.mask)
        return not nmask[
            tuple(np.rint(np.linspace(a, b, count)).astype(int).T)
        ].any()
