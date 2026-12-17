"""What the burn and the minimum mappable unit did to each delivered polygon.

The prediction coverage is rasterised right before the first step that removes
area or changes a class (the burn), and the final polygons are compared with it,
pixel centre by pixel centre, on the tile's own grid. That one crosstab gives
every column below.

Columns, each named after the stage it describes:

- ``mmu_merged``, ``mmu_m2``, ``mmu_share``, ``mmu_classes``, ``mmu_count``
  (prediction rows): whether the MMU merged anything into this polygon, the area
  that was predicted as another class and merged in, that area as a whole
  percentage of the polygon (at least 1 when anything was merged), those classes
  (largest first, joined with ``|``), and the number of predicted polygons they
  came from. False, 0, 0, null and 0 when nothing was merged.
- ``burn_codes`` (prediction rows): the codes of the burn polygons on this
  polygon's border, in the same delivery cell, that took area from its original
  prediction, largest first (the burn class names without a code column). Null
  when not reduced. The original prediction is the same-class predicted polygon
  with the most pixels in this one, so a piece made only of merged area has none.
  A burn polygon of the row's own class counts too: the border moved, not the
  class.
- ``burn_reduced``, ``burn_kept_share`` (prediction rows): whether the burn took
  area from the original polygon, and the share of that original polygon,
  within the same delivery cell, that no burn polygon covers, rounded down to
  0.001, so 1.0 means untouched.
  Every piece of the polygon in the cell carries the same value: a 10 ha polygon
  that a 0.2 ha road cuts in two gives 0.98 on both parts. Area that the MMU
  moved elsewhere still counts as kept, and a row with no original polygon (see
  ``burn_codes``) gets null for both. A piece can be reduced without a code of
  its own: its original polygon lost area to a burn polygon elsewhere in the
  cell that this piece does not touch.
- ``burn_replaced_m2``, ``burn_replaced_classes`` (burn rows): the model's
  prediction of other classes under this burn polygon. This is the only record
  of predicted polygons that the burn removed entirely.

"Predicted" means the smoothed polygons before the burn; the raster stages
(smoothing, burn-hole exclusion, burn-only and no-touch refusals,
despeckle) and the smoothing of the polygons themselves are not traced. The
refusals act only outside the burn, so under a burn polygon the predicted
classes are the model's (after any --calibration-weights). Areas are pixel counts scaled to the
polygon's own area and rounded to whole m2, so they hold to about a pixel and can
exceed the polygon's area by under 0.5 m2. A contribution under ``min_px`` pixels
is snapping noise and is ignored, and a polygon that holds no pixel centre gets 0
and null.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from rasterio.features import rasterize

from naturkart.postprocess.burn import SOURCE_BURN, SOURCE_COL
from naturkart.postprocess.vectorize import CLASS_COL

BURN_CODE_COL = "burn_code"
LINEAGE_COLS = (
    "mmu_merged",
    "mmu_m2",
    "mmu_share",
    "mmu_classes",
    "mmu_count",
    "burn_reduced",
    "burn_codes",
    "burn_kept_share",
    "burn_replaced_m2",
    "burn_replaced_classes",
)


def index_raster(geoms: np.ndarray, shape: tuple[int, int], transform) -> np.ndarray:
    """Row index of the polygon holding each pixel centre, -1 elsewhere."""
    out = np.full(shape, -1, np.int32)
    keep = np.flatnonzero(~shapely.is_empty(geoms))
    if len(keep):
        rasterize(zip(geoms[keep], keep.tolist(), strict=True), out=out, transform=transform)
    return out


def snapshot(
    gdf: gpd.GeoDataFrame, precision: float, shape: tuple[int, int], transform
) -> tuple[np.ndarray, np.ndarray]:
    """Index raster and classes of the predicted coverage, before burn and MMU.

    Snapped to the output precision, so a border that no later step moves
    rasterises exactly as it will in the final polygons.
    """
    geoms = gdf.geometry.values
    if precision > 0:
        geoms = shapely.set_precision(geoms, precision)
    return index_raster(np.asarray(geoms), shape, transform), gdf[CLASS_COL].to_numpy()


def _per_row(
    df: pd.DataFrame, label: str, n: int, row_px: np.ndarray, area: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Scaled area and the labels (largest first, ``|``-joined) per row of ``df``."""
    m2 = np.zeros(n, np.int64)
    names = np.full(n, None, dtype=object)
    if df.empty:
        return m2, names
    df = df.sort_values(["row", "px"], ascending=[True, False])
    grouped = df.groupby("row", sort=True)
    px = grouped["px"].sum()
    rows = px.index.to_numpy()
    m2[rows] = np.rint(area[rows] * px.to_numpy() / row_px[rows])
    names[rows] = grouped[label].agg("|".join).to_numpy()
    return m2, names


def add_lineage(
    gdf: gpd.GeoDataFrame,
    final: np.ndarray,
    snap: np.ndarray,
    snap_class: np.ndarray,
    burn: bool,
    mmu: bool,
    class_names: list[str] | None = None,
    unit_col: str | None = None,
    min_px: int = 2,
) -> gpd.GeoDataFrame:
    """Add the lineage columns to the final polygons of one tile.

    ``final`` is the :func:`index_raster` of ``gdf`` on the grid of ``snap``.
    """
    gdf = gdf.reset_index(drop=True)
    n, n_snap = len(gdf), max(len(snap_class), 1)
    inside = (final >= 0) & (snap >= 0)
    keys, px = np.unique(final[inside].astype(np.int64) * n_snap + snap[inside], return_counts=True)
    del inside
    pairs = pd.DataFrame({"row": keys // n_snap, "snap": keys % n_snap, "px": px})
    pairs["cls"] = snap_class[pairs.snap.to_numpy()]

    row_cls = gdf[CLASS_COL].to_numpy(dtype=np.int64, na_value=-1)
    is_burn = (gdf[SOURCE_COL] == SOURCE_BURN).to_numpy()
    pair_row = pairs.row.to_numpy()
    pair_burn = is_burn[pair_row]
    row_px = np.bincount(pair_row, weights=pairs.px.to_numpy(), minlength=n)
    area = gdf.geometry.area.to_numpy()

    def label(c: int) -> str:
        return class_names[c] if class_names and c < len(class_names) else str(c)

    by_cls = pairs.groupby(["row", "cls"], as_index=False)["px"].sum()
    other = by_cls[(by_cls.cls.to_numpy() != row_cls[by_cls.row.to_numpy()]) & (by_cls.px.to_numpy() >= min_px)].assign(
        name=lambda d: d.cls.map(label)
    )
    other_burn = is_burn[other.row.to_numpy()]

    if mmu:
        m2, names = _per_row(other[~other_burn], "name", n, row_px, area)
        merged = pairs.merge(other[~other_burn][["row", "cls"]], on=["row", "cls"])
        count = np.bincount(merged.row.to_numpy(), minlength=n)
        gdf["mmu_merged"] = pd.array(np.where(is_burn, None, m2 > 0), dtype="boolean")
        gdf["mmu_m2"] = pd.array(np.where(is_burn, None, m2), dtype="Int64")
        share = np.zeros(n, np.int64)
        part = (m2 > 0) & (area > 0)
        share[part] = np.clip(np.rint(100 * m2[part] / area[part]), 1, 100)
        gdf["mmu_share"] = pd.array(np.where(is_burn, None, share), dtype="Int64")
        gdf["mmu_classes"] = np.where(is_burn, None, names)
        gdf["mmu_count"] = pd.array(np.where(is_burn, None, count), dtype="Int64")
    if not burn:
        return gdf

    m2, names = _per_row(other[other_burn], "name", n, row_px, area)
    gdf["burn_replaced_m2"] = pd.array(np.where(is_burn, m2, None), dtype="Int64")
    gdf["burn_replaced_classes"] = np.where(is_burn, names, None)

    # the burn rows on a prediction row's border, in its delivery cell, that took
    # area from the row's original polygon
    unit = gdf[unit_col].astype(str).to_numpy() if unit_col and unit_col in gdf.columns else np.zeros(n, dtype=object)
    if BURN_CODE_COL in gdf.columns:
        code = gdf[BURN_CODE_COL].to_numpy(dtype=object)
    else:
        code = np.asarray([label(c) for c in row_cls], dtype=object)
    geoms = np.asarray(gdf.geometry.values)
    pred_idx, burn_idx = np.flatnonzero(~is_burn), np.flatnonzero(is_burn)
    pi, bi = shapely.STRtree(geoms[burn_idx]).query(geoms[pred_idx], predicate="intersects")
    border = pd.DataFrame({"row": pred_idx[pi], "brow": burn_idx[bi]})
    border = border[unit[border.row.to_numpy()] == unit[border.brow.to_numpy()]]
    own = pairs[~pair_burn & (pairs.cls.to_numpy() == row_cls[pair_row])]
    own = own.sort_values("px").drop_duplicates("row", keep="last")
    took = pairs[pair_burn][["row", "snap", "px"]].rename(columns={"row": "brow"})
    hits = border.merge(own[["row", "snap"]], on="row").merge(took, on=["brow", "snap"])
    hits["code"] = code[hits.brow.to_numpy()]
    hits = hits[hits.code.notna()]
    hits = hits.groupby(["row", "code"], as_index=False)["px"].sum()
    hits = hits[hits.px.to_numpy() >= min_px]
    _, codes = _per_row(hits, "code", n, row_px, area)
    gdf["burn_codes"] = np.where(is_burn, None, codes)

    # the share of the original polygon, within the cell, that the burn left
    cell = pairs.assign(unit=unit[pair_row])
    total = cell.groupby(["snap", "unit"])["px"].sum()
    # the floor per code, as for burn_codes: slivers of several codes don't add up
    by_code = (
        cell[pair_burn]
        .assign(code=code[pair_row[pair_burn]])
        .groupby(["snap", "unit", "code"], dropna=False)["px"]
        .sum()
    )
    gone = by_code[by_code >= min_px].groupby(level=["snap", "unit"]).sum()
    gone = gone.reindex(total.index, fill_value=0)
    # rounded down, so 1.0 means untouched even for a reduced polygon of hundreds of ha
    kept = np.floor((1 - gone / total) * 1000 + 1e-9) / 1000
    key = pd.MultiIndex.from_arrays([own.snap.to_numpy(), unit[own.row.to_numpy()]])
    share = np.full(n, np.nan)
    share[own.row.to_numpy()] = kept.reindex(key).to_numpy()
    gdf["burn_reduced"] = pd.array(np.where(np.isnan(share), None, share < 1), dtype="boolean")
    gdf["burn_kept_share"] = pd.array(share, dtype="Float64")
    return gdf
