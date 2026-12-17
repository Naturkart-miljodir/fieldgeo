"""Minimum mappable unit on a burned coverage.

Every prediction polygon smaller than the threshold merges into the neighbouring
polygon with which it shares the longest border, counting only neighbours that
did not come from the burn layer. Burn polygons are never merged into and never
changed. A small piece with no prediction neighbour (a sliver enclosed by burn
polygons, say) is left alone and flagged ``mmu_unresolved``.

Shared border length is measured on short chunks of the prediction boundaries in
an STRtree, not on whole polygons, which can have millions of vertices. Merges are
resolved as a graph: chains are followed to their end and a cycle is broken at its
largest member. Passes repeat until no mergeable small piece remains, because a
merged group can still be under the threshold.

The burn rules of the raster stages (``burn_only``, ``no_touch``; see
marinkart.postprocess.pipeline) hold here too. A prediction polygon that breaks one
(a burn-only class, or a no-touch class touching a burn polygon of its class) has
to merge whatever its size, and is never merged into; the raster stages leave
only slivers of these, cut off by the burn outline. No merge may bring a piece
that touches a burn polygon of a no-touch class into a group of that class: the
piece takes its next-best neighbour, or stays alone. A polygon flagged in
``burn.EXEMPT_COL`` (it lies on average far from its burn polygon) breaks no rule
by touching it.
"""

from __future__ import annotations

from collections.abc import Callable

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger

from marinkart.postprocess.burn import (
    SOURCE_BURN,
    SOURCE_COL,
    SOURCE_PREDICTION,
    rule_breakers,
)
from marinkart.postprocess.vectorize import CLASS_COL

EPS = 1e-6
UNRESOLVED_COL = "mmu_unresolved"


def _ring_coords(geoms: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All ring coordinates, the polygon each ring belongs to, and ring starts."""
    rings, ring_owner = shapely.get_rings(geoms, return_index=True)
    coords, ring_of_coord = shapely.get_coordinates(rings, return_index=True)
    starts = np.r_[0, np.flatnonzero(np.diff(ring_of_coord)) + 1]
    return coords, ring_owner, starts


def boundary_chunks(geoms: np.ndarray, owners: np.ndarray, chunk: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Boundary rings cut into LineStrings of at most ``chunk`` segments, with owners."""
    coords, ring_owner, starts = _ring_coords(geoms)
    ends = np.r_[starts[1:], len(coords)]
    lines, line_owner = [], []
    for r, (s, e) in enumerate(zip(starts, ends, strict=True)):
        owner = owners[ring_owner[r]]
        for a in range(s, e - 1, chunk):
            b = min(a + chunk, e - 1)
            lines.append(coords[a : b + 1])
            line_owner.append(owner)
    return (
        np.asarray([shapely.linestrings(c) for c in lines], dtype=object),
        np.asarray(line_owner),
    )


def best_neighbours(
    geoms: np.ndarray,
    small: np.ndarray,
    pred_mask: np.ndarray,
    forbid: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """For each index in ``small``, the prediction neighbour sharing the most border.

    ``forbid(pieces, neighbours)`` marks the pairs that may not merge; a piece
    whose every neighbour is forbidden gets -1, as one without neighbours.
    """
    pred_idx = np.flatnonzero(pred_mask)
    if len(pred_idx) == 0 or len(small) == 0:
        return np.full(len(small), -1, dtype=np.int64)
    chunks, chunk_owner = boundary_chunks(geoms[pred_idx], pred_idx)
    tree = shapely.STRtree(chunks)

    coords, ring_owner, starts = _ring_coords(geoms[small])
    ring_of_coord = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(coords)]))
    same_ring = ring_of_coord[:-1] == ring_of_coord[1:]
    a, b = coords[:-1][same_ring], coords[1:][same_ring]
    seg_small = small[ring_owner[ring_of_coord[:-1][same_ring]]]
    mids = shapely.points((a + b) / 2)
    lengths = np.hypot(*(b - a).T)
    mi, ci = tree.query(mids, predicate="dwithin", distance=EPS)
    if len(mi) == 0:
        return np.full(len(small), -1, dtype=np.int64)
    owner = chunk_owner[ci]
    keep = owner != seg_small[mi]
    df = pd.DataFrame(
        {
            "s": seg_small[mi][keep],
            "n": owner[keep],
            "seg": mi[keep],
            "len": lengths[mi][keep],
        }
    )
    # a midpoint can touch two chunks of the same owner where chunks meet
    df = df.drop_duplicates(["seg", "n"])
    if forbid is not None and len(df):
        df = df[~forbid(df.s.to_numpy(), df.n.to_numpy())]
    shared = df.groupby(["s", "n"], as_index=False)["len"].sum().sort_values("len")
    best = shared.drop_duplicates("s", keep="last").set_index("s")["n"]
    return best.reindex(small).fillna(-1).astype(np.int64).to_numpy()


def resolve_roots(parent: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Follow merge pointers to their end; a cycle is rooted at its largest member."""
    n = len(parent)
    root = np.arange(n)
    state = np.zeros(n, np.int8)  # 0 new, 1 on current path, 2 resolved
    for start in np.flatnonzero(parent != np.arange(n)):
        if state[start] == 2:
            continue
        path: list[int] = []
        x = int(start)
        while True:
            if state[x] == 2:
                r = int(root[x])
                break
            if state[x] == 1:
                cycle = path[path.index(x) :]
                r = max(cycle, key=lambda k: area[k])
                parent[r] = r
                break
            if parent[x] == x:
                r = x
                break
            state[x] = 1
            path.append(x)
            x = int(parent[x])
        for k in (*path, r):
            root[k] = r
            state[k] = 2
    return root


def _forbid_contact(contact: np.ndarray, col: np.ndarray) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Pairs whose target class is no-touch and whose piece touches its burn."""

    def forbid(pieces: np.ndarray, targets: np.ndarray) -> np.ndarray:
        k = col[targets]
        return (k >= 0) & contact[pieces, np.maximum(k, 0)]

    return forbid


def _thresholds(gdf: gpd.GeoDataFrame, min_area: float, class_min_area: dict[int, float]) -> np.ndarray:
    """The MMU of every row: its class's own, else ``min_area``."""
    threshold = np.full(len(gdf), float(min_area))
    if class_min_area:
        cls = gdf[CLASS_COL].to_numpy(dtype=np.int64, na_value=-1)
        for c, v in class_min_area.items():
            threshold[cls == c] = v
    return threshold


def apply_mmu(
    gdf: gpd.GeoDataFrame,
    min_area: float,
    max_passes: int = 5,
    burn_only: tuple[int, ...] = (),
    no_touch: tuple[int, ...] = (),
    touch_distance: float = EPS,
    touch_layer: gpd.GeoDataFrame | None = None,
    class_min_area: dict[int, float] | None = None,
) -> tuple[gpd.GeoDataFrame, list[dict]]:
    """Merge sub-threshold prediction polygons into their longest-border neighbour.

    ``class_min_area`` gives some classes their own threshold (a smaller one for
    eelgrass, whose real patches are often small); every other class uses
    ``min_area``. The threshold is that of the small polygon's own class.

    ``burn_only`` and ``no_touch`` are the classes of the burn rules (see the
    module docstring); with either set, rule breakers merge even when
    ``min_area`` is 0. A piece within ``touch_distance`` of a burn polygon counts
    as touching it: the burn layer's polygons leave centimetre gaps between them.
    ``touch_layer`` (the burn layer as read, with ``class_id``) is what contact is
    judged against, so polygons outside the coverage's footprint count as well;
    without it, the coverage's own burn rows.
    """
    gdf = gdf.reset_index(drop=True).copy()
    rules = bool(burn_only or no_touch)
    class_min_area = class_min_area or {}
    if gdf.empty or (min_area <= 0 and not rules and not any(v > 0 for v in class_min_area.values())):
        gdf[UNRESOLVED_COL] = np.zeros(len(gdf), bool)
        return gdf, []
    if rules and touch_layer is None:
        touch_layer = gdf[gdf[SOURCE_COL] == SOURCE_BURN]

    unresolved = np.zeros(len(gdf), bool)
    log: list[dict] = []
    for p in range(1, max_passes + 1):
        geoms = gdf.geometry.values
        area = shapely.area(geoms)
        pred = (gdf[SOURCE_COL] == SOURCE_PREDICTION).to_numpy()
        forbid = None
        breaks = np.zeros(len(gdf), bool)
        if rules:
            breaks, contact = rule_breakers(gdf, touch_layer, CLASS_COL, burn_only, no_touch, touch_distance)
            if no_touch:
                # each row's own class as a column of ``contact``; -1 if not no-touch
                cls = gdf[CLASS_COL].to_numpy(dtype=np.int64, na_value=-1)
                col = np.full(len(gdf), -1)
                for k, c in enumerate(no_touch):
                    col[cls == c] = k
                forbid = _forbid_contact(contact, col)

        threshold = _thresholds(gdf, min_area, class_min_area)
        small = np.flatnonzero(pred & ((area < threshold) | breaks) & ~unresolved)
        if len(small) == 0:
            break
        best = best_neighbours(np.asarray(geoms), small, pred & ~breaks, forbid)
        no_nb = best < 0
        if not rules:
            unresolved[small[no_nb]] = True
        # under the burn rules a piece whose neighbours are all ruled out now tries
        # again next pass: a rule-breaking neighbour may have merged by then
        parent = np.arange(len(gdf))
        parent[small[~no_nb]] = best[~no_nb]
        root = resolve_roots(parent, area)
        # a chain can still end in a group of a class one of its pieces may not
        # touch: such a piece stays out of the merge this pass
        detached = 0
        while forbid is not None:
            members = np.flatnonzero(root != np.arange(len(gdf)))
            bad = members[forbid(members, root[members])]
            if len(bad) == 0:
                break
            parent[bad] = bad
            root = resolve_roots(parent, area)
            detached += len(bad)
        merged = np.flatnonzero(root != np.arange(len(gdf)))
        if len(merged) == 0:
            if rules:
                unresolved[small] = True  # nothing merged, so nothing will change
            continue
        groups = pd.Series(merged).groupby(root[merged]).apply(list)

        new_geoms = geoms.copy()
        for r, members in groups.items():
            new_geoms[r] = shapely.union_all(geoms[[r, *members]])

        keep = np.ones(len(gdf), bool)
        keep[merged] = False
        gdf = gdf.set_geometry(gpd.array.from_shapely(new_geoms, crs=gdf.crs))[keep].reset_index(drop=True)
        unresolved = unresolved[keep]
        entry = {
            "pass": p,
            "small": len(small),
            "merged": len(merged),
            "no_neighbour": int(no_nb.sum()),
            "groups": len(groups),
            "rule_breakers": int(breaks[small].sum()),
            "detached": detached,
        }
        log.append(entry)
        logger.debug(f"mmu pass {p}: {entry}")

    if rules and log and len(log) == max_passes:
        # the passes ran out while still merging: what is still small or breaking
        # a rule is left as it is
        area = shapely.area(gdf.geometry.values)
        pred = (gdf[SOURCE_COL] == SOURCE_PREDICTION).to_numpy()
        unresolved |= pred & (area < _thresholds(gdf, min_area, class_min_area))
    gdf[UNRESOLVED_COL] = unresolved
    return gdf, log
