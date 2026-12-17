"""The grid of one rule-label run and the reads onto it, shared by `rule_labels.py` and the domains."""

from math import ceil, floor

import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds
from scipy.ndimage import median_filter

CRS = "EPSG:25833"
Bounds = tuple[float, float, float, float]


class Window:
    """``bounds`` snapped outward to ``res``, read with ``buffer_m`` around it; only the inner part is labelled.

    Raster inputs are warped onto this grid with the resampling the domain gives per input, vector inputs are read by
    bounding box (whole features).
    """

    def __init__(
        self, bounds: Bounds, res: float, buffer_m: float, inputs: dict[str, str], resampling: dict[str, Resampling]
    ) -> None:
        west, south = floor(bounds[0] / res) * res, floor(bounds[1] / res) * res
        east, north = ceil(bounds[2] / res) * res, ceil(bounds[3] / res) * res
        pad = ceil(buffer_m / res)
        height, width = round((north - south) / res), round((east - west) / res)
        self.res = res
        self.inputs = inputs
        self.resampling = resampling
        self.shape = (height + 2 * pad, width + 2 * pad)
        self.transform = Affine(res, 0.0, west - pad * res, 0.0, -res, north + pad * res)
        self.bounds = (west - pad * res, south - pad * res, east + pad * res, north + pad * res)
        self.inner = np.s_[pad : pad + height, pad : pad + width]
        self.inner_transform = Affine(res, 0.0, west, 0.0, -res, north)

    def has(self, name: str) -> bool:
        return name in self.inputs

    def raster(self, name: str, band: int = 1, fill: float = np.nan) -> np.ndarray:
        """One band of a raster input on the grid, float32; nodata and cells outside the raster are ``fill``."""
        with (
            rasterio.open(self.inputs[name]) as src,
            WarpedVRT(
                src,
                crs=CRS,
                transform=self.transform,
                width=self.shape[1],
                height=self.shape[0],
                resampling=self.resampling[name],
            ) as vrt,
        ):
            return vrt.read(band, out_dtype="float32", masked=True).filled(fill)

    def source(
        self, name: str, bounds: Bounds, res: float, band: int = 1, resampling: Resampling = Resampling.nearest
    ) -> tuple[np.ndarray, Affine]:
        """One band of a raster input over any ``bounds`` (also beyond the window) at ``res``, read from its own grid.

        Float32 with nodata and cells outside the raster NaN, and the transform of the array.
        """
        west, south, east, north = bounds
        shape = (round((north - south) / res), round((east - west) / res))
        with rasterio.open(self.inputs[name]) as src:
            if src.crs.to_epsg() != 25833:
                raise ValueError(f"{name}: CRS {src.crs} is not {CRS}")
            data = src.read(
                band,
                window=from_bounds(*bounds, transform=src.transform),
                out_shape=shape,
                resampling=resampling,
                boundless=True,
                masked=True,
                out_dtype="float32",
            )
        return np.ma.filled(data, np.nan), Affine(res, 0.0, west, 0.0, -res, north)

    def vector(
        self,
        name: str,
        layer: str | None = None,
        column: str | None = None,
        codes: tuple = (),
        quote: bool = False,
        pad: float = 0.0,
    ) -> gpd.GeoDataFrame:
        """Features of a vector input meeting the window plus ``pad`` m; with ``column``, only those with one of
        ``codes`` there (``quote`` for a text column)."""
        where = None
        if column:
            values = ", ".join(f"'{c}'" if quote else str(c) for c in codes)
            where = f"{column} IN ({values})"
        west, south, east, north = self.bounds
        gdf = gpd.read_file(
            self.inputs[name],
            layer=layer,
            columns=[column] if column else [],
            bbox=(west - pad, south - pad, east + pad, north + pad),
            where=where,
            engine="pyogrio",
        )
        return gdf.to_crs(CRS) if len(gdf) and gdf.crs != CRS else gdf

    def burn(self, geoms) -> np.ndarray:
        """Cells of the grid whose centre lies in ``geoms`` (on a line for lines)."""
        shapes = [(g, 1) for g in geoms if g is not None and not g.is_empty]
        if not shapes:
            return np.zeros(self.shape, bool)
        return rasterize(shapes, out_shape=self.shape, transform=self.transform, dtype="uint8").astype(bool)


def coarse_median(data: np.ndarray, size: int) -> np.ndarray:
    """A ``size`` x ``size`` median filter, approximated on block means of a tenth of ``size``."""
    d = max(1, size // 10)
    if d == 1:
        return median_filter(data, size=size, mode="nearest")
    h, w = data.shape
    data = np.pad(data, ((0, -h % d), (0, -w % d)), mode="edge")
    coarse = data.reshape(data.shape[0] // d, d, data.shape[1] // d, d).mean(axis=(1, 3))
    coarse = median_filter(coarse, size=max(1, size // d), mode="nearest")
    return coarse.repeat(d, axis=0).repeat(d, axis=1)[:h, :w]
