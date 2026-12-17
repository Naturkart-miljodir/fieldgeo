"""Class raster to polygons.

One polygon per connected region of one class. 4-connectivity, not 8:
8-connectivity lets two regions of the same class touch at a corner only, which
yields self-touching polygons that are not a valid GEOS coverage and break
``coverage_simplify`` in the smoothing stage.

The array is vectorised in a single pass, so within it every polygon is a true
connected component and the result is a coverage (modulo the missing vertices
that :func:`naturkart.postprocess.coverage.densify` inserts). Callers that need to
cover more than fits in memory pass one buffered tile at a time.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
from affine import Affine
from rasterio.features import shapes
from shapely.geometry import shape

from naturkart.postprocess.raster import NODATA

CLASS_COL = "class_id"


def vectorize(
    cls: np.ndarray,
    transform: Affine,
    crs,
    nodata: int = NODATA,
) -> gpd.GeoDataFrame:
    """Polygonize a single-band class raster.

    Per-polygon statistics are computed on the final polygons at the end of the
    pipeline (:mod:`naturkart.postprocess.zonal`), not here.
    """
    geoms: list = []
    values: list[int] = []
    valid = cls != nodata
    for geom_dict, value in shapes(cls, mask=valid, transform=transform, connectivity=4):
        geoms.append(shape(geom_dict))
        values.append(int(value))
    return gpd.GeoDataFrame({CLASS_COL: values}, geometry=geoms, crs=crs)
