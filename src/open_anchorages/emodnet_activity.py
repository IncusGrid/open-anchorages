"""EMODnet Human Activities multi-year sailing/pleasure dwell & route rasters (CC-BY-4.0)."""

import numpy as np
import rasterio
from pyproj import Transformer
from scipy import ndimage

SUMMER_KEYS = (
    "sailing_2022_07",
    "sailing_2022_08",
    "sailing_2023_07",
    "sailing_2023_08",
    "sailing_2024_07",
    "sailing_2024_08",
    "pleasure_2022_07",
    "pleasure_2022_08",
    "pleasure_2023_07",
    "pleasure_2023_08",
    "pleasure_2024_07",
    "pleasure_2024_08",
)

WINTER_KEYS = (
    "sailing_2022_01",
    "sailing_2023_01",
    "sailing_2024_01",
    "pleasure_2022_01",
    "pleasure_2023_01",
    "pleasure_2024_01",
)

TAGS = (
    "sailing_2024",
    "pleasure_2024",
    "routedens_2024",
) + SUMMER_KEYS + WINTER_KEYS


class EmodnetActivity:
    """Sample multi-year sailing/pleasure vessel dwell hours, seasonal excess, and route density."""

    def __init__(self, files, region, box=None):
        self.layers = {}
        self.evidence = []
        self.to3857 = Transformer.from_crs(4326, 3857, always_xy=True).transform
        for tag in TAGS:
            key = f"emodnet_{tag}_{region}.tif"
            use_global = False
            if key not in files:
                for gkey in (f"emodnet_{tag}_global.vrt", f"emodnet_{tag}_global.tif"):
                    if gkey in files and box is not None:
                        key = gkey
                        use_global = True
                        break
                if not use_global:
                    continue
            path, ev = files[key]
            with rasterio.open(path) as ds:
                if use_global:
                    from rasterio.errors import WindowError
                    from rasterio.warp import transform_bounds
                    from rasterio.windows import Window, from_bounds as win_from_bounds
                    w, s, e, n = box
                    b_ds = transform_bounds("EPSG:4326", ds.crs, w - 0.1, s - 0.1, e + 0.1, n + 0.1)
                    try:
                        win = win_from_bounds(*b_ds, ds.transform).round_offsets().round_lengths()
                        win = win.intersection(Window(0, 0, ds.width, ds.height))
                    except WindowError:
                        continue
                    if win.width < 2 or win.height < 2:
                        continue
                    arr = ds.read(1, window=win, masked=True).filled(0.0).astype(np.float32)
                    tf = ds.window_transform(win)
                    if not (arr > 0).any():
                        continue
                else:
                    arr = ds.read(1, masked=True).filled(0.0).astype(np.float32)
                    tf = ds.transform
                arr = np.where(np.isfinite(arr) & (arr > 0), arr, 0.0)
                self.layers[tag] = (arr, tf, ev)
            self.evidence.append(dict(ev, id=key))

        # Precompute per-year climate-neutral local 3x3 spatial excess on the native 1 km grid.
        # Uses both |summer - winter| seasonal contrast and peak-season max(summer, winter)
        # local excess so warm-winter and cold-winter cruising grounds are handled identically
        # without any hemisphere or latitude bias.
        self.excess_grids = []
        self.peak_grids = []
        self.peak_near_grids = []
        self.has_winter = any(k in self.layers for k in WINTER_KEYS)
        for yr in ("2022", "2023", "2024"):
            s7, p7 = self.layers.get(f"sailing_{yr}_07"), self.layers.get(f"pleasure_{yr}_07")
            s8, p8 = self.layers.get(f"sailing_{yr}_08"), self.layers.get(f"pleasure_{yr}_08")
            s1, p1 = self.layers.get(f"sailing_{yr}_01"), self.layers.get(f"pleasure_{yr}_01")
            if not (s7 or p7 or s8 or p8 or s1 or p1):
                continue
            ref = next(x for x in (s7, p7, s8, p8, s1, p1) if x is not None)
            shape, tf = ref[0].shape, ref[1]

            def _get(item):
                return item[0] if (item is not None and item[0].shape == shape) else np.zeros(shape, np.float32)

            m7 = _get(s7) + _get(p7)
            m8 = _get(s8) + _get(p8)
            summer = 0.5 * (m7 + m8) if ((s7 or p7) and (s8 or p8)) else np.maximum(m7, m8)
            winter = _get(s1) + _get(p1)
            peak = np.maximum(summer, winter)
            seas_diff = np.abs(summer - winter)
            exc_seas = np.maximum(0.0, seas_diff - ndimage.median_filter(seas_diff, size=3))
            exc_peak = np.maximum(0.0, peak - ndimage.median_filter(peak, size=3))
            excess = np.maximum(exc_seas, exc_peak)
            self.peak_grids.append((peak, tf))
            self.peak_near_grids.append((ndimage.maximum_filter(peak, size=3), tf))
            self.excess_grids.append((excess, tf))

    @property
    def available(self):
        return bool(self.layers)

    def sample(self, ll):
        """Return dict of arrays aligned with ll (lon, lat) in WGS84."""
        n = len(ll)
        if not self.layers or n == 0:
            return {}
        x, y = self.to3857(ll[:, 0], ll[:, 1])
        out = {}
        for tag, (arr, transform, _) in self.layers.items():
            rows, cols = rasterio.transform.rowcol(transform, x, y)
            rows = np.asarray(rows)
            cols = np.asarray(cols)
            ok = (rows >= 0) & (rows < arr.shape[0]) & (cols >= 0) & (cols < arr.shape[1])
            vals = np.zeros(n, dtype=np.float32)
            vals[ok] = arr[rows[ok], cols[ok]]
            out[tag] = vals

        sail_months = [out[k] for k in SUMMER_KEYS if k.startswith("sailing_") and k in out]
        pleas_months = [out[k] for k in SUMMER_KEYS if k.startswith("pleasure_") and k in out]
        sail_w_months = [out[k] for k in WINTER_KEYS if k.startswith("sailing_") and k in out]
        pleas_w_months = [out[k] for k in WINTER_KEYS if k.startswith("pleasure_") and k in out]
        summer_sail = np.mean(sail_months, axis=0) if sail_months else np.zeros(n, np.float32)
        summer_pleas = np.mean(pleas_months, axis=0) if pleas_months else np.zeros(n, np.float32)
        winter_sail = np.mean(sail_w_months, axis=0) if sail_w_months else np.zeros(n, np.float32)
        winter_pleas = np.mean(pleas_w_months, axis=0) if pleas_w_months else np.zeros(n, np.float32)
        comb_months = []
        for yr in ("2022", "2023", "2024"):
            for mo in ("01", "07", "08"):
                ks, kp = f"sailing_{yr}_{mo}", f"pleasure_{yr}_{mo}"
                if ks in out or kp in out:
                    comb_months.append(out.get(ks, 0) + out.get(kp, 0))
        if comb_months:
            stack = np.stack(comb_months, axis=0)
            active_months = (stack >= 3.0).sum(axis=0).astype(np.float32)
            summer_med = np.median(stack, axis=0).astype(np.float32)
        else:
            active_months = np.zeros(n, np.float32)
            summer_med = np.zeros(n, np.float32)

        # Sample precomputed multi-year climate-neutral local spatial excess & 3x3 approach peak
        exc_samples = []
        peak_samples = []
        near_samples = []
        for (earr, etf), (parr, _), (narr, _) in zip(
            self.excess_grids, self.peak_grids, self.peak_near_grids
        ):
            rows, cols = rasterio.transform.rowcol(etf, x, y)
            rows, cols = np.asarray(rows), np.asarray(cols)
            ok = (rows >= 0) & (rows < earr.shape[0]) & (cols >= 0) & (cols < earr.shape[1])
            ev_s = np.zeros(n, dtype=np.float32)
            pv_s = np.zeros(n, dtype=np.float32)
            nv_s = np.zeros(n, dtype=np.float32)
            ev_s[ok] = earr[rows[ok], cols[ok]]
            pv_s[ok] = parr[rows[ok], cols[ok]]
            nv_s[ok] = narr[rows[ok], cols[ok]]
            exc_samples.append(ev_s)
            peak_samples.append(pv_s)
            near_samples.append(nv_s)
        if exc_samples:
            estk = np.stack(exc_samples, axis=0)
            pstk = np.stack(peak_samples, axis=0)
            nstk = np.stack(near_samples, axis=0)
            out["excess_med"] = np.median(estk, axis=0).astype(np.float32)
            out["excess_max"] = np.max(estk, axis=0).astype(np.float32)
            out["excess_years_2h"] = (estk >= 2.0).sum(axis=0).astype(np.float32)
            out["excess_years_6h"] = (estk >= 6.0).sum(axis=0).astype(np.float32)
            out["peak_season"] = np.mean(pstk, axis=0).astype(np.float32)
            out["peak_near"] = np.mean(nstk, axis=0).astype(np.float32)
        else:
            out["excess_med"] = np.zeros(n, np.float32)
            out["excess_max"] = np.zeros(n, np.float32)
            out["excess_years_2h"] = np.zeros(n, np.float32)
            out["excess_years_6h"] = np.zeros(n, np.float32)
            out["peak_season"] = np.maximum(summer_sail + summer_pleas, winter_sail + winter_pleas)
            out["peak_near"] = out["peak_season"]

        annual_sail = out.get("sailing_2024", np.zeros(n, np.float32))
        annual_pleas = out.get("pleasure_2024", np.zeros(n, np.float32))
        route = out.get("routedens_2024", np.zeros(n, np.float32))

        out["leisure_summer"] = np.maximum(summer_sail + summer_pleas, winter_sail + winter_pleas)
        out["leisure_summer_med"] = summer_med
        out["active_months"] = active_months
        out["leisure_annual"] = annual_sail + annual_pleas
        out["sailing_summer"] = np.maximum(summer_sail, winter_sail)
        out["route"] = route
        out["dwell_ratio"] = out["leisure_summer"] / (1.0 + 0.02 * route)
        return out
