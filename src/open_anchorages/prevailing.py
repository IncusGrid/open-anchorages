"""Finite-distance wind exposure from public monthly surface wind climatology."""

import warnings

import numpy as np
import rasterio
from scipy.interpolate import RegularGridInterpolator

from open_anchorages.coast import BEARINGS


def fields(files):
    components = []
    evidence = []
    for component in ("uwnd", "vwnd"):
        key = f"{component}.10m.mon.ltm.1991-2020.nc"
        path, ev = files[key]
        evidence.append(dict(ev, id=component))

        def get(var, path=path):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
                with rasterio.open(f'HDF5:"{path}"://{var}') as ds:
                    return ds.read().astype(float)

        lat, lon = get("lat").ravel()[::-1], get("lon").ravel()
        data = get(component)
        if data.shape != (12, len(lat), len(lon)) or np.abs(data).max() > 100:
            raise ValueError("Invalid monthly wind grid")
        wrapped = np.concatenate([data, data[:, :, :1]], axis=2)
        components.append(
            RegularGridInterpolator(
                (lat, np.r_[lon, 360.0]), wrapped[:, ::-1].transpose(1, 2, 0)
            )
        )
    return components, evidence


def exposure(coast, climate):
    fields, _ = climate
    lon, lat = coast.ll.T
    where = np.column_stack([lat, lon % 360])
    u, v = (field(where) for field in fields)
    # Wind vectors point downwind. Rays originate at the target, so compare
    # their opposite to the flow. Retain an isotropic component for changes.
    angles = np.deg2rad(BEARINGS)
    from_dir = np.array([-np.sin(angles), -np.cos(angles)])
    result = []
    for start in range(0, len(lat), 2048):
        window = slice(start, start + 2048)
        wind = np.stack([u[window], v[window]], axis=2)
        proj = np.maximum(wind @ from_dir, 0.0)
        weights = (proj**4).sum(axis=1)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-10)
        weights = 0.75 * weights + 0.25 / len(angles)
        # Square-root fetch approximates the growth of wind seas during
        # fetch-limited conditions. Saturate at the ray limit.
        fetch = np.minimum(coast.ranges[window], 40) / 40
        result.append(1 - np.sum(weights * np.sqrt(fetch), axis=1))
    return np.concatenate(result) if result else np.empty(0)
