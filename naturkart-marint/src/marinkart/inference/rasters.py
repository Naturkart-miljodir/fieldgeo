"""Prediction windows and raster reads.

Windows are ``size`` x ``size`` pixels on the pixel grid of a reference raster (the first input), every ``stride``
pixels, and kept where they overlap the area. Without a lattice origin they start at the west edge of the area and
one pixel above its north edge (pixel-centre rounding, as geoml's grid sampler); with the area's west/north corner on
the delivered window lattice the windows are the delivered ones. With a lattice origin (the sat model: one national
run) they are the windows of that lattice that overlap the area, so any area repeats the delivered map.

A read returns the window as float32 with a validity mask; nodata (and NaN) is set to 0. Values are raw: the
band's scale and offset are not applied, as in geoml (the S2 mosaic and the bathymetry are scaled integers and the
models were trained on the integers). Rasters in another CRS or at another resolution than the read are warped
with nearest neighbour onto a grid anchored at the raster's own upper-left corner, and the window is snapped to the
nearest whole pixel of that grid, as geoml reads them.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import pyogrio
import rasterio
import shapely
import torch
from affine import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, transform_bounds, transform_geom
from rasterio.windows import Window, from_bounds


def read_aoi(path: str, crs) -> shapely.Geometry:
    """Union of all polygons in the first layer of a vector file, in ``crs``."""
    meta, _, geoms, _ = pyogrio.raw.read(path, read_geometry=True, columns=[])
    geom = shapely.union_all(shapely.from_wkb(geoms))
    if meta["crs"] and rasterio.crs.CRS.from_user_input(meta["crs"]) != rasterio.crs.CRS.from_user_input(crs):
        geom = shapely.geometry.shape(transform_geom(meta["crs"], crs, shapely.geometry.mapping(geom)))
    return geom


def make_windows(
    area: shapely.Geometry, ref_transform: Affine, size: int, stride: int, origin: tuple | None = None
) -> list[tuple]:
    """Window bounds (left, bottom, right, top) on the reference pixel grid over ``area``; with ``origin`` (the
    upper-left corner of one window of a fixed lattice, in the reference CRS) on that lattice."""
    inv = ~ref_transform
    min_x, min_y, max_x, max_y = area.bounds
    if origin is None:
        # pixel-centre rounding of the delivered window lattice: +0.5 before inverting, then int()
        c0, r1 = inv * (min_x + 0.5, min_y + 0.5)
        c1, r0 = inv * (max_x + 0.5, max_y + 0.5)
        col0, row0 = int(min(c0, c1)), int(min(r0, r1))
        cols = np.arange(col0, int(max(c0, c1)), stride)
        rows = np.arange(row0, int(max(r0, r1)), stride)
    else:
        oc, orow = inv * origin
        if max(abs(oc - round(oc)), abs(orow - round(orow))) > 1e-6:
            raise ValueError(f"window lattice origin {origin} is not on the pixel grid of the first input")
        (c0, r0), (c1, r1) = inv * (min_x, max_y), inv * (max_x, min_y)
        # every lattice window with pixels inside [c0, c1) x [r0, r1)
        cols = round(oc) + stride * np.arange(math.floor((c0 - oc - size) / stride) + 1, math.ceil((c1 - oc) / stride))
        rows = round(orow) + stride * np.arange(
            math.floor((r0 - orow - size) / stride) + 1, math.ceil((r1 - orow) / stride)
        )
    windows = []
    for row in rows:
        for col in cols:
            left, top = ref_transform * (col, row)
            right, bottom = ref_transform * (col + size, row + size)
            box = shapely.box(left, bottom, right, top)
            # geoml keeps windows that touch the area; on the lattice only those with pixels in it are needed
            if shapely.intersects(area, box) if origin is None else shapely.intersection(area, box).area > 0:
                windows.append((left, bottom, right, top))
    return windows


def output_grid(windows: list[tuple], area_bounds: tuple, res: float) -> tuple[Affine, int, int]:
    """Output transform, width, height: the area's extent snapped outwards onto the grid through the first
    window's upper-left corner."""
    ref_x, ref_y = windows[0][0], windows[0][3]
    minx, miny, maxx, maxy = area_bounds
    minx = ref_x + np.floor((minx - ref_x) / res + 1e-6) * res
    maxy = ref_y + np.ceil((maxy - ref_y) / res - 1e-6) * res
    width = int(np.ceil((maxx - minx) / res - 1e-6))
    height = int(np.ceil((maxy - miny) / res - 1e-6))
    return Affine(res, 0, float(minx), 0, -res, float(maxy)), width, height


@dataclass
class RasterInput:
    """One input raster, read per window at the window's pixel size."""

    path: str
    crs: object  # CRS of the windows
    _src: rasterio.DatasetReader = field(init=False, repr=False)
    _views: dict = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self):
        self._src = rasterio.open(self.path)
        if self._src.nodata is None:
            raise ValueError(f"{self.path}: no nodata value set")

    @property
    def transform(self) -> Affine:
        return self._src.transform

    def bounds(self, crs) -> tuple:
        return transform_bounds(self._src.crs, crs, *self._src.bounds)

    def _view(self, res: tuple[float, float]):
        """The raster itself when it is already on the read grid, else a nearest-neighbour WarpedVRT."""
        src = self._src
        if src.crs == self.crs and all(abs(a - b) < 1e-6 * b for a, b in zip(src.res, res, strict=True)):
            return src
        if res not in self._views:
            transform, width, height = calculate_default_transform(
                src.crs, self.crs, src.width, src.height, *src.bounds, resolution=res
            )
            self._views[res] = WarpedVRT(src, crs=self.crs, transform=transform, width=width, height=height)
        return self._views[res]

    def read(self, bounds: tuple, size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Window -> (data (bands, h, w) float32 with nodata set to 0, mask (1, h, w) bool)."""
        n = size
        view = self._view(((bounds[2] - bounds[0]) / n, (bounds[3] - bounds[1]) / n))
        w = from_bounds(*bounds, transform=view.transform)
        # snap to whole pixels (nearest, as geoml), then read the part inside the raster into a nodata-filled array
        col, row = math.floor(w.col_off + 0.5), math.floor(w.row_off + 0.5)
        out = np.full((view.count, n, n), view.nodata, dtype=view.dtypes[0])
        c0, r0 = max(col, 0), max(row, 0)
        c1, r1 = min(col + n, view.width), min(row + n, view.height)
        if c1 > c0 and r1 > r0:
            out[:, r0 - row : r1 - row, c0 - col : c1 - col] = view.read(window=Window(c0, r0, c1 - c0, r1 - r0))
        x = torch.from_numpy(out.astype(np.float32, copy=False))
        nodata = view.nodata
        if isinstance(nodata, float) and math.isnan(nodata):
            valid = torch.isfinite(x)
        else:  # a sentinel nodata does not rule out NaN (AE-2025 holds both)
            valid = (x != nodata) & torch.isfinite(x)
        mask = valid.any(dim=0, keepdim=True)
        return torch.where(mask & torch.isfinite(x), x, torch.zeros_like(x)), mask

    def close(self):
        for v in self._views.values():
            v.close()
        self._src.close()
