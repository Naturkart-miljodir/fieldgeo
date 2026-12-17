"""Stamp an authoritative polygon layer into a prediction coverage.

ArcGIS "Update" semantics, done explicitly: the burn polygons are clipped to the
prediction footprint and kept exactly as delivered; each prediction polygon loses
whatever area the burn layer covers (difference against the union of the burn
polygons it touches). The seam comes from ``difference()``, so the two sets can
neither overlap nor leave a gap.

Heavy geometry stays local: a crossing burn polygon is intersected with the
footprint clipped to its own bounding box, and a prediction polygon is
differenced against only the burn polygons that intersect it.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from affine import Affine
from rasterio.features import rasterize, shapes
from scipy.ndimage import binary_dilation, distance_transform_edt
from shapely.geometry import shape

SOURCE_COL = "source"
SOURCE_PREDICTION = "prediction"
SOURCE_BURN = "burn"
# a no-touch polygon that may touch its burn polygon: it lies on average far from it
# (pipeline.TileConfig.burn_no_touch_far); dropped before the tile is written
EXEMPT_COL = "burn_touch_exempt"


def polygon_parts(geoms: np.ndarray, attrs: pd.DataFrame, crs) -> gpd.GeoDataFrame:
    """Explode to single polygons, dropping empties, lines, points and zero areas."""
    parts, index = shapely.get_parts(geoms, return_index=True)
    keep = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) > 0)
    out = attrs.iloc[index[keep]].reset_index(drop=True)
    return gpd.GeoDataFrame(out, geometry=parts[keep], crs=crs)


def footprint_from_mask(valid: np.ndarray, transform: Affine) -> shapely.Geometry:
    """Union of all valid pixels, as polygons on the pixel edges."""
    polys = [shape(g) for g, _ in shapes(valid.astype(np.uint8), mask=valid, transform=transform, connectivity=4)]
    if not polys:
        return shapely.Polygon()
    return shapely.union_all(np.asarray(polys, dtype=object))


def clip_to_footprint(layer: gpd.GeoDataFrame, footprint) -> tuple[gpd.GeoDataFrame, dict]:
    """Keep the parts of ``layer`` inside ``footprint``, geometry otherwise untouched."""
    if layer.empty:
        return layer, {"inside": 0, "crossing": 0, "outside": 0}
    shapely.prepare(footprint)
    geoms = layer.geometry.values
    inside = shapely.covers(footprint, geoms)
    touching = shapely.intersects(footprint, geoms) & ~inside
    cross_idx = np.flatnonzero(touching)

    def clip_one(i: int):
        g = geoms[i]
        local = shapely.clip_by_rect(footprint, *shapely.bounds(g))
        return shapely.intersection(g, local)

    new_geoms = geoms.copy()
    if len(cross_idx):
        new_geoms[cross_idx] = np.asarray([clip_one(i) for i in cross_idx], dtype=object)
    keep = inside | touching
    attrs = layer.drop(columns="geometry")[keep]
    out = polygon_parts(np.asarray(new_geoms[keep]), attrs, layer.crs)
    stats = {
        "inside": int(inside.sum()),
        "crossing": int(touching.sum()),
        "outside": int((~keep).sum()),
    }
    return out, stats


def hole_masks(
    layer: gpd.GeoDataFrame,
    class_col: str,
    classes: tuple[int, ...],
    max_area: float,
    shape: tuple[int, int],
    transform: Affine,
) -> list[tuple[int, np.ndarray]]:
    """Pixels inside the holes of the burn polygons of each class in ``classes``.

    A hole in an authoritative polygon says its area is not that class: an island
    in a burned lake is land. Holes over ``max_area`` m2 (0 = no limit) are left
    out, since a large island has water of its own that the layer may not map.
    """
    out: list[tuple[int, np.ndarray]] = []
    if layer.empty:
        return out
    for c in classes:
        sel = (layer[class_col] == c).fillna(False).to_numpy(bool)
        parts = shapely.get_parts(layer.geometry.values[sel])
        parts = parts[shapely.get_type_id(parts) == 3]
        n = shapely.get_num_interior_rings(parts)
        rings = [shapely.get_interior_ring(p, i) for p, k in zip(parts, n, strict=True) for i in range(k)]
        if not rings:
            continue
        holes = shapely.polygons(np.asarray(rings, dtype=object))
        if max_area > 0:
            holes = holes[shapely.area(holes) <= max_area]
        if len(holes) == 0:
            continue
        mask = rasterize(
            ((h, 1) for h in holes),
            out_shape=shape,
            transform=transform,
            dtype=np.uint8,
        ).astype(bool)
        if mask.any():
            out.append((int(c), mask))
    return out


def touched_masks(
    layer: gpd.GeoDataFrame,
    class_col: str,
    near_classes: tuple[int, ...],
    shape: tuple[int, int],
    transform: Affine,
    margin_px: int = 1,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Pixels the burn polygons touch, and per class in ``near_classes`` the pixels
    its polygons touch grown by ``margin_px`` pixels each way.

    The first is the area the burn replaces in full or in part. A predicted region
    with a pixel in the second touches a polygon of that class once polygonised,
    or comes close enough that the smoothing of the polygons can close the gap.
    One rasterisation per class serves both.
    """
    # clipped to the window plus a margin first: a big polygon costs GDAL's
    # all_touched rasterisation seconds, most of it for vertices off the window
    x0, y1 = transform * (-2, -2)
    x1, y0 = transform * (shape[1] + 2, shape[0] + 2)
    geoms = shapely.clip_by_rect(np.asarray(layer.geometry.values), x0, y0, x1, y1)
    cls = layer[class_col].to_numpy(dtype=np.int64, na_value=-1)
    ok = ~(shapely.is_missing(geoms) | shapely.is_empty(geoms))
    touched = np.zeros(shape, bool)
    near = {c: np.zeros(shape, bool) for c in near_classes}
    for c in np.unique(cls[ok]):
        m = rasterize(
            ((g, 1) for g in geoms[ok & (cls == c)]),
            out_shape=shape,
            transform=transform,
            all_touched=True,
            dtype=np.uint8,
        ).astype(bool)
        touched |= m
        if c in near:
            near[c] = binary_dilation(m, structure=np.ones((3, 3), bool), iterations=max(margin_px, 1))
    return touched, near


def burn_distance(
    layer: gpd.GeoDataFrame,
    class_col: str,
    cls: int,
    shape: tuple[int, int],
    transform: Affine,
) -> np.ndarray:
    """Distance (m) from each pixel centre to the nearest pixel the burn polygons of
    class ``cls`` touch: 0 on those, inf everywhere if the window has none.

    Touched as in :func:`touched_masks`, the pixels a predicted region outside the
    burn never holds.
    """
    x0, y1 = transform * (-2, -2)
    x1, y0 = transform * (shape[1] + 2, shape[0] + 2)
    own = (layer[class_col] == cls).to_numpy(dtype=bool, na_value=False)
    geoms = shapely.clip_by_rect(np.asarray(layer.geometry.values[own]), x0, y0, x1, y1)
    geoms = geoms[~(shapely.is_missing(geoms) | shapely.is_empty(geoms))]
    inside = np.zeros(shape, bool)
    if len(geoms):
        inside = rasterize(
            ((g, 1) for g in geoms),
            out_shape=shape,
            transform=transform,
            all_touched=True,
            dtype=np.uint8,
        ).astype(bool)
    if not inside.any():
        return np.full(shape, np.inf, np.float32)
    return (distance_transform_edt(~inside) * abs(transform.a)).astype(np.float32)


def rule_breakers(
    gdf: gpd.GeoDataFrame,
    layer: gpd.GeoDataFrame,
    class_col: str,
    burn_only: tuple[int, ...],
    no_touch: tuple[int, ...],
    distance: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rows that break a burn rule, and per row which no-touch classes' burn polygons
    it comes within ``distance`` of (``(rows, len(no_touch))``). A row flagged in
    ``EXEMPT_COL`` breaks no no-touch rule."""
    pred = (gdf[SOURCE_COL] == SOURCE_PREDICTION).to_numpy()
    cls = gdf[class_col].to_numpy(dtype=np.int64, na_value=-1)
    geoms = np.asarray(gdf.geometry.values)
    layer_cls = layer[class_col].to_numpy(dtype=np.int64, na_value=-1)
    contact = np.zeros((len(gdf), len(no_touch)), bool)
    rows = np.flatnonzero(pred)
    tree = shapely.STRtree(geoms[rows]) if len(rows) else None
    for k, c in enumerate(no_touch):
        own = np.asarray(layer.geometry.values[layer_cls == c])
        if tree is not None and len(own):
            # the burn polygons query a tree of the prediction rows: a dwithin
            # query prepares its query geometry, and the burn polygons are few
            # and large
            _, hit = tree.query(own, predicate="dwithin", distance=distance)
            contact[rows[np.unique(hit)], k] = True
    own_touch = np.zeros(len(gdf), bool)
    for k, c in enumerate(no_touch):
        own_touch |= (cls == c) & contact[:, k]
    if EXEMPT_COL in gdf.columns:
        own_touch &= ~gdf[EXEMPT_COL].to_numpy(dtype=bool)
    return pred & (np.isin(cls, burn_only) | own_touch), contact


def settle_breakers(
    gdf: gpd.GeoDataFrame,
    layer: gpd.GeoDataFrame,
    class_col: str,
    burn_only: tuple[int, ...],
    no_touch: tuple[int, ...],
    distance: float,
    probs: np.ndarray,
    transform: Affine,
    nodata: int,
    reach: tuple[float, ...] = (10.0, 50.0, 200.0),
) -> tuple[gpd.GeoDataFrame, dict]:
    """Prediction polygons that still break a burn rule after the MMU take the most
    probable class they may have, and join a neighbour of that class.

    What is left are slivers along burn outlines that the MMU had nowhere to put:
    enclosed by burn polygons, or next only to a class whose burn polygon they
    touch. The class is the one with the highest mean probability over the pixels
    a sliver touches, among the classes that are neither burn-only nor a no-touch
    class whose burn polygon it touches. Where those pixels give
    no such class any probability (deep in an area the model calls burn-only), the
    search widens to ``reach`` around the sliver; beyond that it keeps its class.
    """
    breaks, contact = rule_breakers(gdf, layer, class_col, burn_only, no_touch, distance)
    stats = {"settled": 0, "settled_joined": 0}
    if not breaks.any():
        return gdf, stats
    gdf = gdf.reset_index(drop=True)
    geoms = np.asarray(gdf.geometry.values).copy()
    cls = gdf[class_col].to_numpy(dtype=np.int64, na_value=-1)
    n_classes, height, width = probs.shape
    inv = ~transform

    def mean_over(geom) -> np.ndarray | None:
        """Mean probability per class over the valid pixels ``geom`` touches."""
        x0, y0, x1, y1 = shapely.bounds(geom)
        c0, r0 = (int(np.floor(v)) for v in inv * (x0, y1))
        c1, r1 = (int(np.ceil(v)) for v in inv * (x1, y0))
        r0, c0 = max(r0, 0), max(c0, 0)
        r1, c1 = min(r1, height), min(c1, width)
        if r1 <= r0 or c1 <= c0:
            return None
        mask = rasterize(
            [(geom, 1)],
            out_shape=(r1 - r0, c1 - c0),
            transform=transform * Affine.translation(c0, r0),
            all_touched=True,
            dtype=np.uint8,
        ).astype(bool)
        px = probs[:, r0:r1, c0:c1][:, mask]
        px = px[:, px[0] != nodata].astype(np.float64)
        return px.mean(axis=1) if px.size else None

    settled = np.zeros(len(gdf), bool)
    for i in np.flatnonzero(breaks):
        allowed = np.ones(n_classes, bool)
        allowed[[c for c in burn_only if c < n_classes]] = False
        for k, c in enumerate(no_touch):
            if contact[i, k] and c < n_classes:
                allowed[c] = False
        for r in (0.0, *reach):
            mean = mean_over(geoms[i] if r == 0 else shapely.buffer(geoms[i], r))
            if mean is not None and (allowed & (mean > 0)).any():
                cls[i] = int(np.flatnonzero(allowed)[mean[allowed].argmax()])
                settled[i] = True
                stats["settled"] += 1
                break
    gdf[class_col] = pd.array(cls, dtype=gdf[class_col].dtype)

    # each settled sliver joins its prediction neighbour of the same class with the
    # longest shared border; it may hold that class, so the join adds no contact
    # (a sliver that kept its class, or a neighbour that still breaks a rule, would)
    pred = (gdf[SOURCE_COL] == SOURCE_PREDICTION).to_numpy()
    tree = shapely.STRtree(geoms)
    gone = np.zeros(len(gdf), bool)
    for i in np.flatnonzero(settled):
        nb = tree.query(geoms[i], predicate="intersects")
        nb = nb[(nb != i) & pred[nb] & (cls[nb] == cls[i]) & ~gone[nb]]
        nb = nb[~breaks[nb] | settled[nb]]
        if not len(nb):
            continue
        shared = shapely.length(shapely.intersection(shapely.boundary(geoms[i]), shapely.boundary(geoms[nb])))
        if shared.max() <= 0:
            continue
        j = int(nb[np.argmax(shared)])
        geoms[j] = shapely.union(geoms[j], geoms[i])
        gone[i] = True
        stats["settled_joined"] += 1
    gdf = gdf.set_geometry(gpd.array.from_shapely(geoms, crs=gdf.crs))
    return gdf[~gone].reset_index(drop=True), stats


def rule_leftovers(
    gdf: gpd.GeoDataFrame,
    layer: gpd.GeoDataFrame,
    class_col: str,
    burn_only: tuple[int, ...],
    no_touch: tuple[int, ...],
    distance: float,
) -> dict:
    """Prediction polygons that the burn-only and no-touch rules should have removed.

    Counted against the burn layer as read, so a contact across the tile's core
    edge counts too. Normally zero (see :func:`settle_breakers`).
    """
    breaks, _ = rule_breakers(gdf, layer, class_col, burn_only, no_touch, distance)
    cls = gdf[class_col].to_numpy(dtype=np.int64, na_value=-1)
    area = shapely.area(np.asarray(gdf.geometry.values))
    only = breaks & np.isin(cls, burn_only)
    touch = breaks & ~only
    return {
        "burn_only_left": int(only.sum()),
        "burn_only_left_m2": round(float(area[only].sum()), 2),
        "burn_touch_left": int(touch.sum()),
        "burn_touch_left_m2": round(float(area[touch].sum()), 2),
    }


def cut_predictions(pred: gpd.GeoDataFrame, burn_layer: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, dict]:
    """Subtract the burn layer from every prediction polygon it touches."""
    if pred.empty or burn_layer.empty:
        return pred, {"touching": 0, "parts_in": len(pred), "parts_out": len(pred)}
    pgeoms = pred.geometry.values
    ggeoms = burn_layer.geometry.values
    tree = shapely.STRtree(ggeoms)
    pi, gi = tree.query(pgeoms, predicate="intersects")
    if len(pi) == 0:
        return pred, {"touching": 0, "parts_in": len(pred), "parts_out": len(pred)}

    order = np.argsort(pi, kind="stable")
    pi, gi = pi[order], gi[order]
    starts = np.r_[0, np.flatnonzero(np.diff(pi)) + 1]
    ends = np.r_[starts[1:], len(pi)]
    touched = pi[starts]

    new_geoms = pgeoms.copy()
    for k in range(len(touched)):
        u = shapely.union_all(ggeoms[gi[starts[k] : ends[k]]])
        new_geoms[touched[k]] = shapely.difference(pgeoms[touched[k]], u)

    out = polygon_parts(np.asarray(new_geoms), pred.drop(columns="geometry"), pred.crs)
    return out, {
        "touching": len(touched),
        "parts_in": len(pred),
        "parts_out": len(out),
    }


def yield_burn(
    pred: gpd.GeoDataFrame,
    burn_layer: gpd.GeoDataFrame,
    yields: tuple[tuple[int, str], ...],
    class_col: str,
    code_col: str,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Cut the prediction polygons of a class out of the burn polygons of a code.

    ``yields`` holds (class, burn code) pairs: inside burn polygons whose
    ``code_col`` is the code, the model's polygons of the class win over the burn
    (e.g. strandeng the model sees in grunnkart's sea, which grunnkart draws to the
    shoreline). Classes are read from ``pred[class_col]``. Returns the reduced
    burn layer and the area handed over (m2).
    """
    if burn_layer.empty or pred.empty or code_col not in burn_layer.columns:
        return burn_layer, {"yield_m2": 0.0}
    geoms = burn_layer.geometry.values.copy()
    codes = burn_layer[code_col].astype("string").fillna("").to_numpy()
    handed = 0.0
    for cls, code in yields:
        own = pred.geometry.values[(pred[class_col] == cls).to_numpy()]
        rows = np.flatnonzero(codes == code)
        if len(own) == 0 or len(rows) == 0:
            continue
        area = shapely.union_all(own)
        hit = rows[shapely.intersects(geoms[rows], area)]
        if len(hit) == 0:
            continue
        before = shapely.area(geoms[hit]).sum()
        geoms[hit] = shapely.difference(geoms[hit], area)
        handed += before - shapely.area(geoms[hit]).sum()
    out = polygon_parts(geoms, burn_layer.drop(columns="geometry"), burn_layer.crs)
    return out, {"yield_m2": round(float(handed), 3)}


def burn(
    pred: gpd.GeoDataFrame,
    burn_layer: gpd.GeoDataFrame,
    footprint,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Clip the burn layer to the footprint and stamp it into the predictions.

    Returns the union of both sets with a ``source`` column, and stats including
    the area discrepancy against the footprint — which is zero only if the result
    has neither gaps nor overlaps.
    """
    gk, s1 = clip_to_footprint(burn_layer, footprint)
    cut, s2 = cut_predictions(pred, gk)

    cut = cut.copy()
    cut[SOURCE_COL] = SOURCE_PREDICTION
    if not gk.empty:
        gk = gk.copy()
        gk[SOURCE_COL] = SOURCE_BURN
        out = gpd.GeoDataFrame(pd.concat([cut, gk], ignore_index=True), crs=pred.crs)
    else:
        out = cut

    fp_area = float(shapely.area(footprint))
    total = float(out.geometry.area.sum())
    stats = {"burn_" + k: v for k, v in s1.items()} | {"pred_" + k: v for k, v in s2.items()}
    stats |= {
        "footprint_m2": round(fp_area, 3),
        "output_m2": round(total, 3),
        "gap_or_overlap_m2": round(total - fp_area, 3),
    }
    return out, stats
