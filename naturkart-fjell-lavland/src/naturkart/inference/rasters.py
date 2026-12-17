"""Prediction windows and raster reads.

Windows are ``size`` x ``size`` pixels on the pixel grid of a reference raster (the main RGB ortho), every
``stride`` pixels, starting at the west edge of the area and one pixel above its north edge (pixel-centre
rounding), and kept where they touch the area. With the area's west/north corner on the
delivered window lattice the windows are the delivered ones.

A read returns the window as float32 with a validity mask; nodata is set to 0 and the other values are scaled with
the band's scale and offset (the uint8 embedding rasters). Rasters in another CRS or at
another resolution than the read are warped with nearest neighbour onto a grid anchored at the raster's own
upper-left corner, and ``upsample`` scales a coarse read back to the
window size bilinearly (used for AlphaEarth).
"""

import math
from dataclasses import dataclass, field

import numpy as np
import pyogrio
import rasterio
import shapely
import torch
import torch.nn.functional as F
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
    area: shapely.Geometry, ref_transform: Affine, size: int, stride: int, grid: Affine | None = None
) -> list[tuple]:
    """Window bounds (left, bottom, right, top) on the reference pixel grid over ``area``.

    With ``grid`` (the coarser pixel grid of the embedding rasters) the first window's upper-left corner moves west
    and north onto it, so that every window starts on that grid."""
    inv = ~ref_transform
    min_x, min_y, max_x, max_y = area.bounds
    # pixel-centre rounding of the delivered window lattice: +0.5 before inverting, then int()
    c0, r1 = inv * (min_x + 0.5, min_y + 0.5)
    c1, r0 = inv * (max_x + 0.5, max_y + 0.5)
    col0, row0 = int(min(c0, c1)), int(min(r0, r1))
    if grid is not None:
        left, top = ref_transform * (col0, row0)
        col0 -= round((left - grid.c) % grid.a / ref_transform.a)
        row0 -= round((grid.f - top) % -grid.e / -ref_transform.e)
    cols = np.arange(col0, int(max(c0, c1)), stride)
    rows = np.arange(row0, int(max(r0, r1)), stride)
    windows = []
    for row in rows:
        for col in cols:
            left, top = ref_transform * (col, row)
            right, bottom = ref_transform * (col + size, row + size)
            if shapely.intersects(area, shapely.box(left, bottom, right, top)):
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


def _snap(offset: float, up: bool) -> int:
    """Nearest whole pixel. A window exactly halfway between two read pixels (the delivered window lattice on
    AlphaEarth's 10 m grid read at 8 m) is snapped as in the delivered maps: half a pixel east (``up`` for
    columns) and north (rows)."""
    if abs(offset - math.floor(offset) - 0.5) < 1e-3:
        return math.floor(offset) + (1 if up else 0)
    return math.floor(offset + 0.5)


@dataclass
class RasterInput:
    """One input raster, read per window at ``size / read_scale`` pixels (back to ``size`` if ``upsample``)."""

    path: str
    crs: object  # CRS of the windows
    read_scale: int = 1
    upsample: bool = False
    _src: rasterio.DatasetReader = field(init=False, repr=False)
    _views: dict = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self):
        self._src = rasterio.open(self.path)
        if self._src.nodata is None:
            raise ValueError(f"{self.path}: no nodata value set")
        scales, offsets = self._src.scales, self._src.offsets
        self._scale = None
        if any(s != 1 for s in scales) or any(offsets):
            self._scale = [torch.tensor(v, dtype=torch.float32).view(-1, 1, 1) for v in (scales, offsets)]

    @property
    def transform(self) -> Affine:
        return self._src.transform

    @property
    def fixed_grid(self) -> bool:
        """Read on its own pixel grid only: a coarser raster that is not upsampled (the embedding rasters)."""
        return self.read_scale > 1 and not self.upsample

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
        n = size // self.read_scale
        view = self._view(((bounds[2] - bounds[0]) / n, (bounds[3] - bounds[1]) / n))
        w = from_bounds(*bounds, transform=view.transform)
        # snap to whole pixels (nearest), then read the part inside the raster into a nodata-filled array
        col, row = _snap(w.col_off, up=True), _snap(w.row_off, up=False)
        if self.fixed_grid and max(abs(w.col_off - col), abs(w.row_off - row)) > 1e-3:
            raise ValueError(f"{self.path}: window {bounds} is not on the raster's pixel grid")
        out = np.full((view.count, n, n), view.nodata, dtype=view.dtypes[0])
        c0, r0 = max(col, 0), max(row, 0)
        c1, r1 = min(col + n, view.width), min(row + n, view.height)
        if c1 > c0 and r1 > r0:
            out[:, r0 - row : r1 - row, c0 - col : c1 - col] = view.read(window=Window(c0, r0, c1 - c0, r1 - r0))
        x = torch.from_numpy(out.astype(np.float32, copy=False))
        if self.upsample and self.read_scale != 1:
            x = F.interpolate(x[None], size=(size, size), mode="bilinear", align_corners=False)[0]
        nodata = view.nodata
        valid = torch.isfinite(x) if isinstance(nodata, float) and math.isnan(nodata) else x != nodata
        mask = valid.any(dim=0, keepdim=True)
        if self._scale is not None:
            x = x * self._scale[0] + self._scale[1]
        return torch.where(mask, x, torch.zeros_like(x)), mask

    def close(self):
        for v in self._views.values():
            v.close()
        self._src.close()
