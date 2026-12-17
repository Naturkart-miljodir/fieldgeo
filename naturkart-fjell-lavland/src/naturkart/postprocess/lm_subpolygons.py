"""LM sub-polygons: LM levels that vary within a hovedtype polygon.

Every LM variable gets its own layer of sub-polygons ("pieces") that
partition the delivered hovedtype polygons (rules and choices:
:mod:`naturkart.postprocess.lm`). Two passes over the tiles:

0. zones: the bioklim zone pixels of every polygon part are counted on the
   LM raster grid; the parts of one polygon (same ``group_column`` id, e.g.
   nk_fid: the delivery cuts polygons on tile and grid lines) are joined over
   the whole area and get the majority zone and the area-pooled hovedtype
   probabilities of the whole polygon (:func:`polygon_table`);

then per tile:

1. the raw model probabilities are smoothed (Gaussian, ``sigma_m``) using only
   pixels of the same hovedtype, so nothing bleeds across hovedtype borders;
2. every pixel gets a level under the rules of its polygon (hovedtype, zone),
   in the same order as per polygon: SV first; UF only where SV is 0; VM, KI
   and UF jointly under the pair rules;
3. after each step, patches below the minimum area (``mmu_m2``) are merged
   into the neighbouring patches of the same polygon (SV before UF is chosen,
   UF before VM/KI), so later choices respect earlier ones; parts of one
   polygon cut apart by the delivery grid are treated as one polygon;
4. the patches are polygonized and fitted exactly into their part's outline;
   the borders between the pieces of a part are simplified and smoothed as in
   the hovedtype pipeline (part outlines stay as they are); fitting pixel
   edges to the outline leaves slivers below a pixel, which join a neighbour;
5. every piece gets the columns of the per-polygon output, computed from its
   own pixels
   (``_metode`` reason ``minsteareal`` where smoothing or the minimum area gave
   another level than the patch's own mean probabilities).

The merged-level (conservative) version dissolves the detailed pieces by
merged level, so the two versions never disagree.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from rasterio.features import rasterize, shapes
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from naturkart.postprocess.coverage import coverage_vw, smooth_coverage
from naturkart.postprocess.io import write_parquet
from naturkart.postprocess.lm import (
    JOINT,
    PROB_WITH_HOVEDTYPE,
    PROB_WITHOUT_HOVEDTYPE,
    VARIABLES,
    ZONE_TRINN,
    CombinedProb,
    LMRasters,
    LMRules,
    MergedLMRules,
    _best,
    _nullable_int,
    allowed_arrays,
    column,
    decide,
    grid_raster,
    lm_level_probs,
    majority_zone,
    method_codes,
    pool_rows,
    read_lm,
    zone_histograms,
)
from naturkart.postprocess.pipeline import DEGENERATE_M2
from naturkart.postprocess.qml import build_lm_qml

LAYERS = {v: f"lm_{v[3:].lower()}" for v in VARIABLES}
# fid of the hovedtype polygon (row of the hovedtype delivery) a piece lies in
PARENT_FID = "hovedtype_polygon_fid"
ZONE_COLUMN = "nkf_rm-so"
CONFLICT_COLUMN = "nkf_hovedtype_sone_konflikt"
GROUP_COLUMN = "rejoined_polygon"  # polygon table only
# polygon table only: the one tile that makes the pieces of a part. A part
# whose interior point lies on a tile edge is selected by every tile sharing
# that edge; the first of them (by tile id) owns it.
OWNER_COLUMN = "owner_tile"
ZONE_COUNTS = [f"zone_px_{z}" for z in range(1, 8)]
SIEVE_STEPS_PX = (10, 100)  # smaller patches first, then the MMU
NECK_M = 3.0  # see polygonize
GRID_M = 0.001  # pixel polygons snapped to this grid
SLIVER_M2 = 1.0  # pieces below one pixel in a split part: see _absorb_slivers


@dataclass
class SubpolygonConfig:
    polygons: str  # the hovedtype delivery
    layer: str
    hovedtype_column: str
    rasters: LMRasters  # variable -> (LM probability raster, its bands)
    bioklim: str  # zone raster, values 1-7 = RM-SO a-g
    polygon_table: str | None = None  # pass 0 result (polygon_table), by fid
    sigma_m: float = 10.0
    mmu_m2: float = 500.0
    margin_m: float = 100.0
    # polygon id of the delivery (e.g. nk_fid): parts with the same id are one
    # polygon; None: every part is a polygon of its own
    group_column: str | None = None
    keep_columns: tuple[str, ...] = (ZONE_COLUMN, CONFLICT_COLUMN)
    combined: CombinedProb | None = None
    merged: MergedLMRules | None = None
    # border smoothing as in the hovedtype pipeline (naturkart postprocess)
    tolerance: float = 1.0
    smooth_iterations: int = 8
    final_tolerance: float = 0.5

    def source_columns(self) -> list[str]:
        """Columns read from the hovedtype delivery (the rest is not needed)."""
        cols = [self.hovedtype_column]
        if self.group_column:
            cols.append(self.group_column)
        if self.combined is not None:
            cols += [f"p_{c}" for c in self.combined.classes]
            cols.append(self.combined.source_column)
        cols += [c for c in self.keep_columns if c not in (ZONE_COLUMN, CONFLICT_COLUMN)]
        return list(dict.fromkeys(cols))


def layer_styles(version: LMRules | MergedLMRules) -> dict[str, str]:
    """QGIS style per layer (see :func:`build_lm_qml`) for the levels of
    ``version`` (detailed or merged)."""
    return {LAYERS[v]: build_lm_qml(v, column(v), version.levels[v]) for v in VARIABLES}


# ------------------------------------------------------------------ raster ops
def components(e: np.ndarray) -> np.ndarray:
    """4-connected regions of equal value (``e >= 0``); -1 pixels are singletons."""
    h, w = e.shape
    idx = np.arange(h * w).reshape(h, w)
    right = (e[:, :-1] == e[:, 1:]) & (e[:, :-1] >= 0)
    down = (e[:-1, :] == e[1:, :]) & (e[:-1, :] >= 0)
    i = np.concatenate([idx[:, :-1][right], idx[:-1, :][down]])
    j = np.concatenate([idx[:, 1:][right], idx[1:, :][down]])
    g = coo_matrix((np.ones(len(i), bool), (i, j)), shape=(h * w, h * w))
    return connected_components(g, directed=False)[1].reshape(h, w)


def _neighbours(a: np.ndarray, pad) -> tuple[np.ndarray, ...]:
    p = np.pad(a, 1, constant_values=pad)
    return p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]


def fill(cls: np.ndarray, region: np.ndarray, n_classes: int) -> np.ndarray:
    """In place: -1 pixels inside a region (> 0) take the most common class
    among their 4-neighbours of the same region, growing inwards. Pixels of a
    region without any class stay -1."""
    todo = (region > 0) & (cls < 0)
    if not todo.any():
        return cls
    rows, cols = np.flatnonzero(todo.any(axis=1)), np.flatnonzero(todo.any(axis=0))
    sl = (
        slice(max(rows[0] - 1, 0), rows[-1] + 2),
        slice(max(cols[0] - 1, 0), cols[-1] + 2),
    )
    c, reg, t = cls[sl], region[sl], todo[sl]  # views: writes go to cls
    while t.any():
        counts = np.zeros((n_classes, *c.shape), np.int8)
        for nb_c, nb_r in zip(_neighbours(c, -1), _neighbours(reg, 0), strict=True):
            ok = t & (nb_r == reg) & (nb_c >= 0)
            for k in range(n_classes):
                counts[k] += ok & (nb_c == k)
        got = counts.max(axis=0) > 0
        if not got.any():
            break
        c[got] = counts.argmax(axis=0)[got]
        t &= ~got
    return cls


def sieve(cls: np.ndarray, region: np.ndarray, mmu_px: int, n_classes: int) -> np.ndarray:
    """Merge patches (4-connected, equal class) below ``mmu_px`` into the
    neighbouring patches of the same region (> 0); first fills -1 pixels.
    The largest patch of a region always stays; a small patch without a
    neighbour in its region (a separate blob) takes the largest patch's class."""
    cls = fill(cls.copy(), region, n_classes)
    for t in (*[s for s in SIEVE_STEPS_PX if s < mmu_px], mmu_px):
        inside = (region > 0) & (cls >= 0)
        e = np.where(inside, region.astype(np.int64) * n_classes + cls, -1)
        comp = components(e)
        size = np.bincount(comp.ravel())[comp]
        biggest = np.zeros(region.max() + 1, np.int64)
        np.maximum.at(biggest, region[inside], size[inside])
        small = inside & (size < t) & (size < biggest[region])
        if not small.any():
            continue
        main = np.full(region.max() + 1, -1, np.int64)
        top = inside & (size == biggest[region])
        main[region[top]] = cls[top]
        cls[small] = -1
        cls = fill(cls, region, n_classes)
        stuck = small & (cls < 0)
        cls[stuck] = main[region[stuck]]
    return cls


def smooth_within(p: np.ndarray, kode_px: np.ndarray, sigma_px: float) -> np.ndarray:
    """(B, H, W) probabilities (NaN = no data) -> Gaussian-smoothed using only
    pixels of the same ``kode_px`` (> 0, normalised convolution). Gaps inside
    a hovedtype are filled from nearby pixels; NaN where none are near."""
    out = np.full(p.shape, np.nan, np.float32)
    valid = ~np.isnan(p[0])
    pad = int(np.ceil(3 * sigma_px)) + 1
    for c in np.unique(kode_px[kode_px > 0]):
        inside = kode_px == c
        rows = np.flatnonzero(inside.any(axis=1))
        cols = np.flatnonzero(inside.any(axis=0))
        sl = (
            slice(max(rows[0] - pad, 0), rows[-1] + pad + 1),
            slice(max(cols[0] - pad, 0), cols[-1] + pad + 1),
        )
        ins, m = inside[sl], inside[sl] & valid[sl]
        if sigma_px <= 0:
            out[(slice(None), *sl)][:, m] = p[(slice(None), *sl)][:, m]
            continue
        w = gaussian_filter(m.astype(np.float32), sigma_px, truncate=3.0)
        ok = ins & (w > 1e-3)
        for b in range(len(p)):
            num = gaussian_filter(np.where(m, p[b][sl], 0).astype(np.float32), sigma_px, truncate=3.0)
            out[b][sl][ok] = num[ok] / w[ok]
    return out


def _masked(p: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """(n, k) -> renormalised over the allowed levels (NaN rows uniform)."""
    q = (np.nan_to_num(p, nan=1.0) + 1e-6) * allowed
    return q / q.sum(axis=1, keepdims=True)


def pixel_levels(
    probs: dict[str, np.ndarray],
    region_px: np.ndarray,
    combo_px: np.ndarray,
    combos: list,
    rules: LMRules,
    mmu_px: int,
) -> tuple[dict[str, np.ndarray], int]:
    """Level per pixel and variable, sieved (see module doc).

    ``probs[v]``: (k, H, W) smoothed probabilities, NaN = no data;
    ``region_px``: rejoined polygon (> 0); ``combo_px``: index into ``combos``
    (``rules.allowed`` of the pixel's hovedtype and zone), -1 outside.
    Returns int16 rasters (level index, ``len(levels)`` = no value, -1 = no
    data / outside) and the number of pixels breaking a pair rule."""
    shape = region_px.shape
    n_classes = max(len(lv) for lv in rules.levels.values()) + 1
    none = {v: len(rules.levels[v]) for v in VARIABLES}
    lv = {v: np.full(shape, -1, np.int16) for v in VARIABLES}
    flat = {v: p.reshape(len(p), -1) for v, p in probs.items()}
    nodata = np.isnan(flat["LM-SV"][0])
    cpx = combo_px.ravel()
    pix_of = {c: np.flatnonzero(cpx == c) for c in np.unique(cpx[cpx >= 0])}

    def put(v, pix, values):
        lv[v].ravel()[pix] = values

    def chosen(v, a, pix, values):
        values = np.asarray(values).copy()
        values[nodata[pix] & (a[v].sum() > 1)] = -1  # open choice without data
        return values

    def joint(a, pix, uf_app):
        app = {v: a[v] is not None for v in JOINT}
        q = {
            v: _masked(flat[v][:, pix].T, a[v]) if app[v] else np.tile(np.eye(len(rules.levels[v]))[0], (len(pix), 1))
            for v in JOINT
        }
        j = q["LM-VM"][:, :, None, None] * q["LM-KI"][:, None, :, None] * q["LM-UF"][:, None, None, :]
        for va, la, vb, lb in rules.pairs:
            if not (app[va] and app[vb]):
                continue
            both = uf_app if "LM-UF" in (va, vb) else np.ones(len(pix), bool)
            sl: list = [slice(None)] * 4
            sl[1 + JOINT.index(va)] = rules.levels[va].index(la)
            sl[1 + JOINT.index(vb)] = rules.levels[vb].index(lb)
            j[tuple(sl)] *= (~both)[:, None]
        return app, j

    # SV
    for c, pix in pix_of.items():
        a = combos[c]
        if a is None or a["LM-SV"] is None:
            put("LM-SV", pix, none["LM-SV"])
        else:
            q = _masked(flat["LM-SV"][:, pix].T, a["LM-SV"])
            put("LM-SV", pix, chosen("LM-SV", a, pix, q.argmax(axis=1)))
    lv["LM-SV"] = sieve(lv["LM-SV"], region_px, mmu_px, n_classes)

    # UF where SV is 0 (or SV does not apply), from the joint choice
    sv = lv["LM-SV"].ravel()
    sv0 = rules.levels["LM-SV"].index("0")
    uf_app_px = np.zeros(sv.shape, bool)
    for c, pix in pix_of.items():
        a = combos[c]
        if a is None or a["LM-UF"] is None:
            put("LM-UF", pix, none["LM-UF"])
            continue
        uf_app = (sv[pix] == sv0) | (a["LM-SV"] is None)
        uf_app_px[pix] = uf_app
        _, j = joint(a, pix, uf_app)
        val = np.unravel_index(j.reshape(len(pix), -1).argmax(axis=1), j.shape[1:])[2]
        val = chosen("LM-UF", a, pix, val)
        val[~uf_app] = none["LM-UF"]
        put("LM-UF", pix, val)
    uf_region = np.where(region_px > 0, region_px * 2 + uf_app_px.reshape(shape), 0)
    lv["LM-UF"] = sieve(lv["LM-UF"], uf_region, mmu_px, n_classes)

    # VM and KI given the sieved UF
    uf = lv["LM-UF"].ravel()
    for c, pix in pix_of.items():
        a = combos[c]
        if a is None:
            for v in ("LM-VM", "LM-KI"):
                put(v, pix, none[v])
            continue
        has_uf = (uf[pix] >= 0) & (uf[pix] < none["LM-UF"])
        app, j = joint(a, pix, has_uf)
        jj = np.where(
            has_uf[:, None, None],
            j[np.arange(len(pix)), :, :, np.clip(uf[pix], 0, j.shape[3] - 1)],
            j.max(axis=3),
        )
        vm, ki = np.unravel_index(jj.reshape(len(pix), -1).argmax(axis=1), jj.shape[1:])
        for v, val in (("LM-VM", vm), ("LM-KI", ki)):
            put(v, pix, chosen(v, a, pix, val) if app[v] else none[v])
    for v in ("LM-VM", "LM-KI"):
        lv[v] = sieve(lv[v], region_px, mmu_px, n_classes)

    bad = np.zeros(shape, bool)
    for va, la, vb, lb in rules.pairs:
        bad |= (lv[va] == rules.levels[va].index(la)) & (lv[vb] == rules.levels[vb].index(lb))
    return lv, int(bad.sum())


# ---------------------------------------------------------------- vector ops
def _polygonal(g):
    parts = shapely.get_parts(g)
    parts = parts[shapely.get_type_id(parts) == 3]
    return shapely.multipolygons(parts) if len(parts) else None


def _dissolve(part, level, geoms) -> pd.DataFrame:
    """One single polygon per connected area of equal (part, level)."""
    d = pd.DataFrame({"part": part, "level": level, "geometry": list(geoms)})
    d = d[d.geometry.notna()]
    d = d.groupby(["part", "level"])["geometry"].apply(lambda x: shapely.union_all(list(x))).reset_index()
    d["geometry"] = [shapely.get_parts(_polygonal(g)) for g in d.geometry]
    return d.explode("geometry").dropna(subset=["geometry"]).reset_index(drop=True)


def _fit(geoms, part, part_geoms):
    """Clip pieces to their part and give the edge slivers outside every
    piece to the piece of the same part with the longest shared border."""
    geoms = shapely.intersection(geoms, part_geoms[part])
    out = list(geoms)
    for p in np.unique(part):
        idx = np.flatnonzero(part == p)
        rest = shapely.get_parts(shapely.difference(part_geoms[p], shapely.union_all(geoms[idx])))
        rest = rest[(shapely.get_type_id(rest) == 3) & (shapely.area(rest) > 0)]
        add: dict[int, list] = {}
        for f in rest:
            shared = shapely.length(shapely.intersection(shapely.boundary(f), shapely.boundary(geoms[idx])))
            k = idx[shared.argmax()] if shared.max() > 0 else idx[shapely.distance(f, geoms[idx]).argmin()]
            add.setdefault(k, []).append(f)
        for k, fs in add.items():
            out[k] = shapely.union_all([out[k], *fs])
    return np.array(out, dtype=object)


def _absorb_slivers(d: pd.DataFrame, min_m2: float = SLIVER_M2) -> pd.DataFrame:
    """Pieces below ``min_m2`` in a part with larger pieces are leftovers of
    fitting pixel edges to the part outline (nearly flat triangles): each
    joins the larger piece of its part it shares the longest border with,
    measured within 1 um since the shared edges need not have matching
    vertices, and is snapped onto it so the union is one polygon. A sliver
    that still comes out separate (a spike of the part outline, attached by
    less than float precision) is dropped if below DEGENERATE_M2, as in the
    hovedtype pipeline. Pieces that are their part's only piece are left
    alone."""
    geo = d.geometry.to_numpy(object).copy()
    part = d.part.to_numpy(int)
    area = shapely.area(geo)
    gone = np.zeros(len(d), bool)
    for i in np.flatnonzero(area < min_m2):
        o = np.flatnonzero((part == part[i]) & (area >= min_m2))
        if not len(o):
            continue
        near = shapely.buffer(shapely.boundary(geo[o]), 1e-6)
        k = o[shapely.length(shapely.intersection(shapely.boundary(geo[i]), near)).argmax()]
        joined = _polygonal(shapely.union(geo[k], shapely.snap(geo[i], geo[k], 1e-6)))
        if joined is not None and shapely.get_num_geometries(joined) == 1:
            geo[k] = shapely.get_geometry(joined, 0)
            gone[i] = True
        elif area[i] < DEGENERATE_M2:
            gone[i] = True
    d = d.copy()
    d["geometry"] = geo
    return d[~gone].reset_index(drop=True)


def polygonize(
    level_px: np.ndarray,
    part_px: np.ndarray,
    part_geoms: np.ndarray,
    transform,
    mmu_m2: float,
    n_classes: int,
    smooth: dict | None = None,
) -> pd.DataFrame:
    """Pieces (part index, level, geometry) of the parts in ``part_px``
    (index + 1, 0 = skip), fitted exactly into the part outlines. Pixel
    patches that touch the rest of their part only through a neck narrower
    than a pixel (<= NECK_M of border) and are below the MMU take the level of
    that neighbour. ``smooth``: keyword arguments of :func:`smooth_pieces`."""
    ok = (part_px > 0) & (level_px >= 0)
    if not ok.any():
        return pd.DataFrame({"part": [], "level": [], "geometry": []})
    e = np.where(ok, part_px.astype(np.int64) * n_classes + level_px, -1).astype(np.int32)
    geoms, vals = [], []
    for g, val in shapes(e, mask=ok, transform=transform, connectivity=4):
        geoms.append(shapely.geometry.shape(g))
        vals.append(int(val))
    vals = np.array(vals)
    part = vals // n_classes - 1
    # pixel edges carry float noise of the raster transform (e.g. x.99999):
    # snap to 1 mm so they meet grid-aligned part borders exactly
    geoms = shapely.transform(
        np.array(geoms, dtype=object), lambda c: np.round(c / GRID_M) * GRID_M
    )  # (not set_precision: its precision model would also snap the parts)
    d = _dissolve(part, vals % n_classes, _fit(geoms, part, part_geoms))
    geo = d.geometry.to_numpy(object)
    changed = False
    for i in np.flatnonzero(shapely.area(geo) < mmu_m2):
        o = np.flatnonzero((d.part.to_numpy() == d.part.iat[i]) & (d.level.to_numpy() != d.level.iat[i]))
        if not len(o):
            continue
        shared = shapely.length(shapely.intersection(shapely.boundary(geo[i]), shapely.boundary(geo[o])))
        if 0 < shared.sum() <= NECK_M:
            d.loc[i, "level"] = d.level.iat[o[shared.argmax()]]
            changed = True
    if changed:
        d = _dissolve(d.part.to_numpy(), d.level.to_numpy(), d.geometry.to_numpy(object))
    if smooth is not None:
        d = smooth_pieces(d, part_geoms, **smooth)
    return clean_outlines(_absorb_slivers(d), part_geoms)


def _ring_without(coords: np.ndarray, drop: np.ndarray) -> np.ndarray:
    xy = coords[:-1][~drop[:-1]]
    return np.vstack([xy, xy[:1]]) if len(xy) >= 3 else coords


def clean_outlines(d: pd.DataFrame, part_geoms: np.ndarray) -> pd.DataFrame:
    """Give the pieces their part's outline vertex for vertex: a part with one
    piece gets the part geometry itself; in a split part, vertices on the
    outline that are neither outline vertices of the part nor junctions with
    another piece (added by rasterizing, clipping and densifying, all lying on
    the part's own segments) are dropped."""
    part = d.part.to_numpy(int)
    geo = d.geometry.to_numpy(object).copy()
    single = d.groupby("part")["part"].transform("size").to_numpy() == 1
    geo[single] = part_geoms[part[single]]
    for p in np.unique(part[~single]):
        idx = np.flatnonzero(part == p)
        outline = shapely.boundary(part_geoms[p])
        shapely.prepare(outline)
        own = {tuple(c) for c in shapely.get_coordinates(part_geoms[p])}
        seen: dict[tuple, int] = {}
        for i in idx:
            for c in {tuple(c) for c in shapely.get_coordinates(geo[i])}:
                seen[c] = seen.get(c, 0) + 1
        keep = own | {c for c, k in seen.items() if k > 1}
        for i in idx:
            rings = []
            for ring in [
                shapely.get_exterior_ring(geo[i]),
                *shapely.get_interior_ring(geo[i], range(shapely.get_num_interior_rings(geo[i]))),
            ]:
                c = shapely.get_coordinates(ring)
                on = shapely.dwithin(outline, shapely.points(c), 1e-6)
                drop = on & np.array([tuple(x) not in keep for x in c])
                rings.append(_ring_without(c, drop) if drop.any() else c)
            new = shapely.Polygon(rings[0], rings[1:])
            if shapely.is_valid(new) and abs(shapely.area(new) - shapely.area(geo[i])) < 1e-6:
                geo[i] = new
    d = d.copy()
    d["geometry"] = geo
    return d


def smooth_pieces(
    d: pd.DataFrame,
    part_geoms: np.ndarray,
    segment_length: float,
    tolerance: float,
    iterations: int,
    final_tolerance: float,
) -> pd.DataFrame:
    """The borders between the pieces of a part smoothed as in the hovedtype
    pipeline (densify -> coverage_simplify -> Taubin -> coverage_simplify),
    one part at a time: the part outline is the coverage's outer boundary and
    stays as it is. Pieces are then fitted into the part again (a smoothed
    border may cross the outline next to a junction)."""
    split = d.groupby("part")["part"].transform("size").to_numpy() > 1
    if not split.any():
        return d
    out = [d[~split]]
    for _, g in d[split].groupby("part"):
        cov = gpd.GeoDataFrame(g[["part", "level"]], geometry=g.geometry.to_numpy(object))
        cov, _ = smooth_coverage(cov, segment_length, tolerance, iterations)
        if final_tolerance > 0 and not cov.empty:
            cov = coverage_vw(cov, final_tolerance)
        out.append(
            pd.DataFrame(
                {
                    "part": cov.part.to_numpy(),
                    "level": cov.level.to_numpy(),
                    "geometry": cov.geometry.to_numpy(object),
                }
            )
        )
    d = pd.concat(out, ignore_index=True)
    part = d.part.to_numpy(int)
    return _dissolve(part, d.level.to_numpy(), _fit(d.geometry.to_numpy(object), part, part_geoms))


# ----------------------------------------------------------------- attributes
def _means(raw: dict[str, np.ndarray], label_px: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Mean raw probability per label (``label_px`` 0..n-1, -1 = none); NaN
    without valid pixels."""
    flat = label_px.ravel()
    out = {}
    for v, p in raw.items():
        b = p.reshape(len(p), -1)
        ok = (flat >= 0) & ~np.isnan(b[0])
        cnt = np.bincount(flat[ok], minlength=n).astype(float)
        sums = np.stack([np.bincount(flat[ok], weights=x[ok], minlength=n) for x in b], axis=1)
        out[v] = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], np.nan)
    return out


def _level_dists(rules, combined, p_ht, kodes, zones, probs) -> dict[str, np.ndarray]:
    """(n, k + 1) probability per level (last = no value), as delivered."""
    if combined is not None:
        return combined.level_probs(rules, p_ht, kodes, zones, probs)
    out = {v: np.zeros((len(kodes), len(rules.levels[v]) + 1)) for v in VARIABLES}
    for i, (k, z) in enumerate(zip(kodes, zones, strict=True)):
        d = lm_level_probs(rules, k, z, {v: probs[v][i] for v in VARIABLES})
        for v in VARIABLES:
            out[v][i] = d[v]
    return out


def _level_map(rules: LMRules, version, v: str) -> np.ndarray:
    """Fine level index -> level index in ``version`` (identity, or merged)."""
    groups = getattr(version, "groups", {}).get(v) or [[i] for i in range(len(rules.levels[v]))]
    to = np.zeros(len(rules.levels[v]), int)
    for c, g in enumerate(groups):
        to[g] = c
    return to


def piece_columns(
    v: str,
    level: np.ndarray,
    probs: dict[str, np.ndarray],
    kodes: list,
    zones: list,
    p_ht: np.ndarray | None,
    rules: LMRules,
    version: LMRules | MergedLMRules,
    combined: CombinedProb | None,
) -> pd.DataFrame:
    """Delivered columns of variable ``v`` for pieces with ``level`` (index in
    ``version``'s levels; ``len(levels)`` = no value) and mean fine-level
    probabilities ``probs`` (all variables, NaN rows = no pixels)."""
    n = len(level)
    k = len(version.levels[v])
    to = _level_map(rules, version, v)
    allowed, applicable, allowed_ht = allowed_arrays(rules, kodes, zones)
    delivered = level < k
    has = ~np.isnan(probs[v]).any(axis=1)
    # the per-polygon choice for the piece's own mean probabilities
    poly = decide(probs, allowed, applicable, allowed_ht, rules)[column(v)]
    best_zone = _best(probs[v], allowed[v])
    best_combo = np.where(poly.isna(), best_zone, poly.fillna(0).to_numpy(int))
    model = np.nan_to_num(probs[v]).argmax(axis=1)
    n_ver = np.array(
        [
            0 if a is None or a[v] is None else a[v].sum()
            for a in (version.allowed(kd, z) for kd, z in zip(kodes, zones, strict=True))
        ]
    )
    n_ver_ht = np.array(
        [0 if a is None or a[v] is None else a[v].sum() for a in (version.allowed(kd, None) for kd in kodes)]
    )
    out = {
        column(v): _nullable_int(np.where(delivered, level, 0), delivered),
        column(v, "_metode"): method_codes(
            level,
            delivered,
            applicable[v],
            (v == "LM-UF") & applicable[v] & ~delivered & has,
            n_ver_ht == 1,
            n_ver == 1,
            to[model],
            to[_best(probs[v], allowed_ht[v])],
            to[best_zone],
            best_combo=to[best_combo],
        ),
        column(v, "_modell"): _nullable_int(to[model], applicable[v] & has),
    }
    prob = np.full(n, np.nan)
    rows = np.flatnonzero(delivered & has)
    if len(rows):
        dist = _level_dists(
            rules,
            combined,
            None if p_ht is None else p_ht[rows],
            [kodes[i] for i in rows],
            [zones[i] for i in rows],
            {w: probs[w][rows] for w in VARIABLES},
        )[v][:, :-1]
        member = to[None, :] == level[rows, None]
        prob[rows] = np.round((dist * member).sum(axis=1), 3)
    out[column(v, "_sannsynlighet")] = prob
    if combined is not None:
        out["nkf_lm_sannsynlighet_metode"] = np.where(
            np.isnan(prob),
            None,
            np.where(np.isnan(p_ht).any(axis=1), PROB_WITHOUT_HOVEDTYPE, PROB_WITH_HOVEDTYPE),
        )
    p = np.stack([np.nan_to_num(probs[v])[:, to == c].sum(axis=1) for c in range(k)], axis=1)
    for c, name in enumerate(version.levels[v]):
        out[f"p_{v.lower()}_{name}"] = _nullable_int(np.rint(p[:, c] * 100), has)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------- tile
def _read_parts(cfg: SubpolygonConfig, bbox) -> gpd.GeoDataFrame:
    return pyogrio.read_dataframe(
        cfg.polygons,
        layer=cfg.layer,
        bbox=tuple(bbox),
        columns=cfg.source_columns(),
        fid_as_index=True,
    )


def _selected(parts: gpd.GeoDataFrame, core_geom) -> np.ndarray:
    """Parts whose interior point lies in the tile."""
    if not len(parts):
        return np.zeros(0, bool)
    shapely.prepare(core_geom)
    return shapely.intersects(core_geom, shapely.point_on_surface(parts.geometry.values))


def run_zone_tile(tile_id: str, core_geom, cfg: SubpolygonConfig, rules: LMRules, out_dir: Path) -> dict:
    """Pass 0: bioklim zone pixel counts of the parts whose interior point lies
    in the tile (on the LM raster grid)."""
    parts = _read_parts(cfg, shapely.bounds(core_geom))
    parts = parts[_selected(parts, core_geom)]
    if parts.empty:
        return {"tile_id": tile_id, "parts": 0}
    geoms = parts.geometry.values
    bounds = shapely.bounds(shapely.union_all([*geoms, core_geom]))
    hist = zone_histograms(geoms, grid_raster(cfg.rasters), cfg.bioklim, bounds)
    out = parts.copy()
    out[ZONE_COUNTS] = hist
    out.index.name = "fid"
    write_parquet(out.reset_index(), Path(out_dir) / f"tile_{tile_id}.parquet")
    return {"tile_id": tile_id, "parts": len(parts)}


def polygon_table(parts: gpd.GeoDataFrame, cfg: SubpolygonConfig, rules: LMRules) -> pd.DataFrame:
    """Per part (index fid): the polygon it belongs to (``rejoined_polygon``),
    the polygon's majority zone and zone conflict, and (with ``cfg.combined``)
    its area-pooled hovedtype probabilities ``p_ht_<i>``."""
    if cfg.group_column:
        groups, _ = pd.factorize(parts[cfg.group_column])
        no_id = groups < 0  # a part without an id is its own polygon
        groups[no_id] = groups.max() + 1 + np.arange(no_id.sum())
    else:
        groups = np.arange(len(parts))
    _, inv = np.unique(groups, return_inverse=True)
    m = inv.max() + 1
    hist = np.stack(
        [np.bincount(inv, weights=parts[c].to_numpy(float), minlength=m) for c in ZONE_COUNTS],
        axis=1,
    )
    zone = np.array([ZONE_TRINN.get(int(z)) for z in majority_zone(hist)], dtype=object)[inv]
    kodes = parts[cfg.hovedtype_column].to_numpy()
    table = pd.DataFrame(
        {
            GROUP_COLUMN: inv,
            ZONE_COLUMN: zone,
            CONFLICT_COLUMN: pd.array(
                [rules.zone_conflict(k, z) for k, z in zip(kodes, zone, strict=True)],
                dtype="boolean",
            ),
        },
        index=parts.index,
    )
    if cfg.combined is not None:
        area = shapely.area(parts.geometry.values)
        p_ht = pool_rows(cfg.combined.hovedtype_probs(parts), inv, m, area)[inv]
        for i in range(p_ht.shape[1]):
            table[f"p_ht_{i}"] = p_ht[:, i]
    if OWNER_COLUMN in parts.columns:
        table[OWNER_COLUMN] = parts[OWNER_COLUMN].astype(str).to_numpy()
    return table.sort_index()


def _polygon_rows(cfg: SubpolygonConfig, fids: np.ndarray) -> pd.DataFrame:
    """Rows of the polygon table for these fids (parts outside the processed
    area, read as context only, are missing)."""
    t = pd.read_parquet(cfg.polygon_table, filters=[("fid", "in", fids.tolist())])
    return t.set_index("fid").reindex(fids)


def run_lm_subpolygon_tile(tile_id: str, core_geom, cfg: SubpolygonConfig, rules: LMRules, out_dir: Path) -> dict:
    """LM pieces for the parts whose interior point lies in one tile; the
    parts around it (``margin_m``) are context for smoothing and the MMU."""
    t0 = time.time()
    m = cfg.margin_m
    parts = _read_parts(cfg, shapely.bounds(shapely.buffer(core_geom, m, join_style="mitre")))
    sel = _selected(parts, core_geom)
    if not sel.any():
        return {"tile_id": tile_id, "parts": 0}
    b = shapely.bounds(shapely.union_all([*parts.geometry.values[sel], core_geom]))
    bounds = (b[0] - m, b[1] - m, b[2] + m, b[3] + m)
    rb = shapely.bounds(shapely.buffer(core_geom, m, join_style="mitre"))
    if bounds[0] < rb[0] or bounds[1] < rb[1] or bounds[2] > rb[2] or bounds[3] > rb[3]:
        parts = _read_parts(cfg, bounds)
        sel = _selected(parts, core_geom)
    n = len(parts)
    geoms = parts.geometry.values
    kodes = parts[cfg.hovedtype_column].tolist()
    # zone, rejoined polygon and hovedtype probabilities of the whole polygon
    # (pass 0); context parts outside the processed area: own polygon, no zone
    table = _polygon_rows(cfg, parts.index.to_numpy())
    known = table[GROUP_COLUMN].notna().to_numpy()
    if not known[sel].all():
        raise ValueError(f"tile {tile_id}: parts missing from {cfg.polygon_table}")
    if OWNER_COLUMN in table.columns:
        # a part on a tile edge is selected by each tile there: only its owner
        sel = sel & (table[OWNER_COLUMN].to_numpy() == str(tile_id))
        if not sel.any():
            return {"tile_id": tile_id, "parts": 0}
    parts[ZONE_COLUMN] = table[ZONE_COLUMN].to_numpy()
    parts[CONFLICT_COLUMN] = table[CONFLICT_COLUMN].astype("boolean").to_numpy()
    zones = [z if isinstance(z, str) else None for z in parts[ZONE_COLUMN]]

    with rasterio.open(grid_raster(cfg.rasters)) as src:
        win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        transform = rasterio.windows.transform(win, src.transform)
        res = abs(src.transform.a)
    shape = (int(win.height), int(win.width))
    raw = read_lm(cfg.rasters, win)

    part_px = rasterize(
        zip(geoms, range(1, n + 1), strict=True),
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="int32",
    )
    group = np.where(known, table[GROUP_COLUMN].fillna(-1).to_numpy(np.int64), -1 - np.arange(n))
    _, group = np.unique(group, return_inverse=True)
    lut = np.concatenate([[0], group + 1])
    region_px = lut[part_px]
    kode_idx, _ = pd.factorize(pd.Series(kodes, dtype=object))
    kode_px = np.concatenate([[0], kode_idx + 1])[part_px]
    combo_idx, combo_keys = pd.factorize(pd.Series([f"{k}|{z}" for k, z in zip(kodes, zones, strict=True)]))
    combos = [None] * len(combo_keys)
    for i, c in enumerate(combo_idx):
        combos[c] = rules.allowed(kodes[i], zones[i])
    combo_px = np.concatenate([[-1], combo_idx])[part_px]

    sm = {v: smooth_within(p, kode_px, cfg.sigma_m / res) for v, p in raw.items()}
    mmu_px = max(round(cfg.mmu_m2 / res**2), 1)
    levels, n_bad = pixel_levels(sm, region_px, combo_px, combos, rules, mmu_px)

    p_ht = None
    if cfg.combined is not None:
        p_ht = table[[f"p_ht_{i}" for i in range(len(cfg.combined.classes))]]
        p_ht = p_ht.to_numpy(float)
    # parts without pixel centres: the pixel at an interior point (as per polygon)
    part_means = _means(raw, part_px - 1, n)
    pts = shapely.point_on_surface(geoms)
    rr, cc = rasterio.transform.rowcol(transform, shapely.get_x(pts), shapely.get_y(pts))
    rr = np.clip(np.asarray(rr, int), 0, shape[0] - 1)
    cc = np.clip(np.asarray(cc, int), 0, shape[1] - 1)
    for v in VARIABLES:
        empty = np.isnan(part_means[v]).any(axis=1)
        part_means[v][empty] = raw[v][:, rr[empty], cc[empty]].T

    selected_px = np.where(sel[np.maximum(part_px - 1, 0)] & (part_px > 0), part_px, 0)
    stats = {"tile_id": tile_id, "parts": int(sel.sum()), "pair_conflict_px": n_bad}
    n_classes = max(len(lv) for lv in rules.levels.values()) + 1
    smooth = None
    if cfg.tolerance > 0:
        smooth = {
            "segment_length": res,
            "tolerance": cfg.tolerance,
            "iterations": cfg.smooth_iterations,
            "final_tolerance": cfg.final_tolerance,
        }
    poly_choice = decide(part_means, *allowed_arrays(rules, kodes, zones), rules)
    detailed = {}
    for v in VARIABLES:
        pieces = polygonize(levels[v], selected_px, geoms, transform, cfg.mmu_m2, n_classes, smooth)
        # selected parts without any piece: one piece, the per-polygon choice
        missing = np.setdiff1d(np.flatnonzero(sel), pieces.part.to_numpy(int))
        if len(missing):
            fine = poly_choice[column(v)].to_numpy(dtype=float, na_value=np.nan)
            fine = fine[missing]
            lvl = np.where(np.isnan(fine), len(rules.levels[v]), np.nan_to_num(fine).astype(int))
            extra = {"part": missing, "level": lvl, "geometry": list(geoms[missing])}
            pieces = pd.concat([pieces, pd.DataFrame(extra)], ignore_index=True)
        detailed[v] = pieces

    versions = {"detailed": rules}
    if cfg.merged is not None:
        versions["merged"] = cfg.merged
    for name, version in versions.items():
        for v in VARIABLES:
            pieces = detailed[v]
            if name != "detailed":
                # merged levels: the detailed pieces dissolved, so the borders
                # are exactly those of the detailed version
                to = np.append(_level_map(rules, version, v), len(version.levels[v]))
                pieces = clean_outlines(
                    _dissolve(
                        pieces.part.to_numpy(int),
                        to[pieces.level.to_numpy(int)],
                        pieces.geometry.to_numpy(object),
                    ),
                    geoms,
                )
            part = pieces.part.to_numpy(int)
            pgeom = pieces.geometry.to_numpy(object)
            pid = rasterize(
                zip(pgeom, range(1, len(pieces) + 1), strict=True),
                out_shape=shape,
                transform=transform,
                fill=0,
                dtype="int32",
            )
            probs = _means(raw, pid - 1, len(pieces))
            for w in VARIABLES:
                empty = np.isnan(probs[w]).any(axis=1)
                probs[w][empty] = part_means[w][part[empty]]
            cols = piece_columns(
                v,
                pieces.level.to_numpy(int),
                probs,
                [kodes[i] for i in part],
                [zones[i] for i in part],
                None if p_ht is None else p_ht[part],
                rules,
                version,
                cfg.combined,
            )
            keep = list(dict.fromkeys([cfg.hovedtype_column, *cfg.keep_columns]))
            out = pd.concat(
                [
                    pd.DataFrame({PARENT_FID: parts.index.to_numpy()[part]}),
                    parts[keep].iloc[part].reset_index(drop=True),
                    cols,
                ],
                axis=1,
            )
            out["area_m2"] = shapely.area(pgeom)
            gdf = gpd.GeoDataFrame(out, geometry=pgeom, crs=parts.crs)
            write_parquet(gdf, Path(out_dir) / name / LAYERS[v] / f"tile_{tile_id}.parquet")
            if name == "detailed":
                val = gdf[column(v)]
                stats[f"{LAYERS[v]}_pieces"] = int(val.notna().sum())
                stats[f"{LAYERS[v]}_parts_split"] = int(gdf[val.notna()].groupby(PARENT_FID).size().gt(1).sum())
    stats["seconds"] = round(time.time() - t0, 1)
    return stats
