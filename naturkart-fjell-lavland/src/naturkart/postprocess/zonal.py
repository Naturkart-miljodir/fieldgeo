"""Per-polygon statistics of the final polygons, from rasters on the tile grid.

Each tile computes them once, after every geometry step, from the same index raster
the lineage columns use: per piece (a polygon the MMU grew, a remnant the burn left,
a burn polygon, each piece of a region or delivery cut), unrounded (:func:`class_stats`,
:func:`raster_mean`). A piece that holds no pixel centre takes the pixel under its
representative point. The merge then gives every piece the statistics of its whole
polygon, all pieces with the same parent id across the tile seams and the cuts:
area-weighted means of its pieces (:func:`whole_polygon_stats`).

- ``p_<class>``: mean probability of every class.
- ``confidence_1``: the mean probability of the polygon's own class;
  ``class_<k>``/``confidence_<k>`` (k >= 2): the other classes with the highest mean
  probability and that mean, largest first; where the mean rounds to 0 the class is
  null and the confidence 0.
- ``<name>``: the mean of an extra single-band raster on the same grid (e.g. the
  ensemble's normalized mutual information).

The probabilities are those of the stack after the rules and any
--calibration-weights, so with weights they are the calibrated ones. Under a burn
polygon the burned class gets probability 100 at every pixel and each pixel is
renormalised, (p + 100 x [burned class]) / 2 for a stack summing to 100: the burned
class then has at least 50 and the model's view is halved. A burned class the model
does not have gets 50 and no ``p_<class>`` column.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.windows import Window


def pixels(final: np.ndarray, valid: np.ndarray, geoms: np.ndarray, transform) -> tuple[np.ndarray, np.ndarray]:
    """Row and flat pixel index of every valid pixel centre each polygon holds."""
    n = len(geoms)
    flat = np.flatnonzero((final >= 0) & valid)
    rows = final.ravel()[flat].astype(np.int64)
    empty = np.flatnonzero(np.bincount(rows, minlength=n) == 0)
    if len(empty):
        xy = shapely.get_coordinates(shapely.point_on_surface(geoms[empty]))
        col, row = ~transform * (xy[:, 0], xy[:, 1])
        col, row = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
        h, w = final.shape
        ok = (row >= 0) & (row < h) & (col >= 0) & (col < w)
        f = row[ok] * w + col[ok]
        ok_valid = valid.ravel()[f]
        flat = np.r_[flat, f[ok_valid]]
        rows = np.r_[rows, empty[ok][ok_valid]]
    return rows, flat


def class_stats(
    rows: np.ndarray,
    flat: np.ndarray,
    probs: np.ndarray,
    row_cls: np.ndarray,
    n: int,
    class_names: list[str] | None = None,
    burned: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Mean probability of every class per row, ``p_<class>`` (NaN without pixels).

    ``burned`` marks the burn rows, whose class gets probability 100 before the
    renormalisation the module docstring describes.
    """
    k_classes = probs.shape[0]
    band = probs.reshape(k_classes, -1)
    count = np.bincount(rows, minlength=n)
    means = (
        np.vstack([np.bincount(rows, weights=band[k, flat], minlength=n) for k in range(k_classes)]).T
        / np.maximum(count, 1)[:, None]
    )
    if burned is not None:
        burn = np.flatnonzero(np.asarray(burned, bool) & (row_cls >= 0))
        means[burn] /= 2
        own = burn[row_cls[burn] < k_classes]
        means[own, row_cls[own]] += 50
    means[count == 0] = np.nan
    names = [class_names[k] if class_names and k < len(class_names) else str(k) for k in range(k_classes)]
    return {f"p_{name}": means[:, k] for k, name in enumerate(names)}


def whole_polygon_stats(
    df: pd.DataFrame,
    parent: np.ndarray,
    weight: np.ndarray,
    own: np.ndarray,
    burned: np.ndarray,
    top: int = 0,
    means: list[str] | tuple[str, ...] = (),
    pairs: list[tuple[str, str]] | tuple[tuple[str, str], ...] = (),
) -> dict[str, object]:
    """``p_<class>``, the ``top`` classes and the ``means`` columns of the whole polygon.

    Every row with the same ``parent`` (the pieces of one polygon, whatever cut
    them) gets the same values: the means of its pieces' values weighted by
    ``weight`` (their area), rounded. ``confidence_1`` is the probability of the
    polygon's own class (``own``); a burned class without a ``p_`` column has 50.
    ``pairs`` are the (outside, inside) codes of a split class: each piece names
    the split class by the side most of it lies on, so a polygon on both sides
    takes the side holding most of its probability.
    """
    pid, _ = pd.factorize(parent)
    _, first = np.unique(pid, return_index=True)
    m = len(first)
    pcols = [c for c in df.columns if str(c).startswith("p_")]
    names = np.asarray([c[2:] for c in pcols], dtype=object)
    has = df[pcols].notna().any(axis=1).to_numpy()
    total = np.bincount(pid[has], weights=weight[has], minlength=m)
    # weights as shares of the polygon, so that one piece keeps its values exactly
    share = np.where(has, weight / np.where(total > 0, total, 1)[pid], 0.0)
    mean = np.zeros((m, len(pcols)))
    for k, c in enumerate(pcols):
        v = df[c].to_numpy(dtype=np.float64, na_value=np.nan)
        ok = ~np.isnan(v)
        mean[:, k] = np.bincount(pid[ok], weights=share[ok] * v[ok], minlength=m)
    for out_code, in_code in pairs:
        if f"p_{out_code}" in pcols and f"p_{in_code}" in pcols:
            a, b = pcols.index(f"p_{out_code}"), pcols.index(f"p_{in_code}")
            inside = mean[:, b] > mean[:, a]
            both = mean[:, a] + mean[:, b]
            mean[:, a] = np.where(inside, 0, both)
            mean[:, b] = np.where(inside, both, 0)
    ok = total > 0

    out: dict[str, object] = {}
    for k, c in enumerate(pcols):
        out[c] = pd.array(np.where(ok, np.rint(mean[:, k]), np.nan)[pid], dtype="Int64")

    if top:
        k_own = pd.Index(names).get_indexer(np.asarray(own, dtype=object)[first])
        r = np.arange(m)
        own_v = np.full(m, np.nan)
        own_v[k_own >= 0] = mean[r[k_own >= 0], k_own[k_own >= 0]]
        own_v[(k_own < 0) & np.asarray(burned, bool)[first]] = 50.0
        out["confidence_1"] = pd.array(np.where(ok, np.rint(own_v), np.nan)[pid], dtype="Int64")
        key = mean.copy()
        key[r[k_own >= 0], k_own[k_own >= 0]] = -np.inf  # the own class is first
        order = np.argsort(-key, axis=1, kind="stable")
        for j in range(1, min(top, len(pcols) + 1)):
            k = order[:, j - 1]
            value = np.rint(mean[r, k])
            out[f"class_{j + 1}"] = np.where(ok & (value > 0), names[k], None)[pid]
            out[f"confidence_{j + 1}"] = pd.array(np.where(ok, value, np.nan)[pid], dtype="Int64")

    for c in means:
        v = df[c].to_numpy(dtype=np.float64, na_value=np.nan)
        ok_v = ~np.isnan(v)
        t = np.bincount(pid[ok_v], weights=weight[ok_v], minlength=m)
        w = weight[ok_v] / np.where(t > 0, t, 1)[pid[ok_v]]
        mean_v = np.bincount(pid[ok_v], weights=w * v[ok_v], minlength=m)
        out[c] = pd.array(np.round(np.where(t > 0, mean_v, np.nan), 2)[pid], dtype="Float64")
    return out


def grid_offset(src: rasterio.DatasetReader, transform, crs) -> tuple[int, int]:
    """Column and row of ``transform``'s origin in ``src``, which must share its grid.

    Origins carry float noise of a few 1e-4 px, so alignment is checked to 1e-3 px.
    """
    col = (transform.c - src.transform.c) / src.transform.a
    row = (transform.f - src.transform.f) / src.transform.e
    if (
        src.crs != crs
        or not np.isclose(src.transform.a, transform.a)
        or not np.isclose(src.transform.e, transform.e)
        or abs(col - round(col)) > 1e-3
        or abs(row - round(row)) > 1e-3
    ):
        raise ValueError(f"{src.name} is not on the grid of the probability raster")
    return round(col), round(row)


def read_aligned(path: str, transform, shape: tuple[int, int], crs) -> np.ndarray:
    """One band of ``path`` over the window ``transform``/``shape`` describe.

    Returned as float32 with nodata, and anything outside the raster, as NaN.
    """
    with rasterio.open(path) as src:
        col, row = grid_offset(src, transform, crs)
        band = src.read(
            1,
            window=Window(col, row, shape[1], shape[0]),
            boundless=True,
            masked=True,
        )
    return band.astype(np.float32).filled(np.nan)


def raster_mean(rows: np.ndarray, flat: np.ndarray, band: np.ndarray, n: int) -> np.ndarray:
    """Mean of ``band`` over each row's pixels, NaN (nodata) left out."""
    value = band.ravel()[flat].astype(np.float64)
    ok = ~np.isnan(value)
    total = np.bincount(rows[ok], weights=value[ok], minlength=n)
    count = np.bincount(rows[ok], minlength=n)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)
