"""Windowed reader for global World Bank Satellite AIS ship-density GeoTIFFs (CC-BY-4.0)."""

import numpy as np
import rasterio
from rasterio.windows import Window

MARGIN = 12


class Grid:
    """In-memory coastal window of a World Bank AIS density raster."""

    def __init__(self, values, affine, offset, ev):
        self.values = values
        self.transform = rasterio.Affine(*affine)
        self.row, self.col = map(int, offset)
        self.ev = ev

    def position(self, rows, cols):
        return self.transform * (self.col + cols + 0.5, self.row + rows + 0.5)

    def evidence(self, r, c, kind):
        return dict(self.ev, id=f"{kind}/{int(r) + self.row}/{int(c) + self.col}", kind=kind)


def read_window(tif_path, ev, box, margin=MARGIN):
    """Read a clipped `Grid` directly from a global World Bank AIS GeoTIFF for any tile `box`."""
    with rasterio.open(tif_path) as ds:
        w = ds.window(*box)
        row = max(0, int(np.floor(w.row_off)) - margin)
        col = max(0, int(np.floor(w.col_off)) - margin)
        h = min(ds.height - row, int(np.ceil(w.height)) + 2 * margin + 1)
        k = min(ds.width - col, int(np.ceil(w.width)) + 2 * margin + 1)
        if h <= 0 or k <= 0:
            return Grid(np.zeros((0, 0), dtype="<i4"), tuple(ds.transform)[:6], (row, col), ev)
        sub = ds.read(1, window=Window(col, row, k, h), masked=True)
        arr = sub.filled(-1).astype("<i4")
        return Grid(arr, tuple(ds.transform)[:6], (row, col), ev)
