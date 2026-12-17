"""Run the whole post-processing chain on one buffered tile.

Nothing between stages touches disk. The tile is read with a buffer so that every
stage sees real context instead of an array edge; the buffer is discarded at the
end, which is what keeps the result inside the core identical to what a run over
the whole AOI would have produced.

Buffer requirement per stage, at 1 m pixels:

    smooth               4 * sigma
    class rules          the donor radius, + the larger of 4 * sigma (they act on
                         the smoothed stack) and 4 * SIGMA + 1 px for a slope rule
                         (see marinkart.postprocess.rules)
    calibration          none, per-pixel
    burn-hole exclusion  none, per-pixel (the holes come from the burn layer)
    burn-only refusal    none, per-pixel
    exclusion fill       the fill radius (capped, see raster.fill_excluded)
    burn no-touch        the whole predicted region: one that reaches past the
                         buffer may touch its burn polygon out of sight; the
                         burn_touch_open_px tile stat counts such regions' core pixels
    despeckle            a few pixels
    vectorize            none
    coverage smoothing   a few vertices along an arc
    burn                 none, local difference
    mmu                  a sub-threshold polygon plus its merge chain

so the default 256 m covers all of them for sigma <= 10, a 200 m fill radius and
an MMU under a few thousand square metres, except for the no-touch rule. A region
of a no-touch class that leaves the window refuses its class only in the tiles
that see its contact; where the others keep it, its edge follows the tile border.
The rule itself still holds: the kept part does not touch the burn polygon.

The burn rules: a burn-only class (``burn_only``) is refused everywhere outside
the burn polygons, so in the output it comes from the burn layer alone; under
the burn the model's view stays, for the lineage. A no-touch class
(``burn_no_touch``) is refused in each predicted region outside the burn that
touches a burn polygon of its class, or comes closer to one than a pixel plus
what the polygon smoothing can move a border (tolerance + final_tolerance).
Refused pixels take the next class, as in the burn-hole exclusion, and the MMU
keeps the rules (see marinkart.postprocess.mmu). With ``burn_no_touch_far`` a region
whose pixels lie on average further than the class's distance from its burn
polygons stays (e.g. a stream that flows into a mapped lake), and its polygon is
flagged so that the MMU and the settling after it keep it too; the mean is taken
over the part of the region inside the window.

A split class (``split_classes``) is cut after the MMU along the outline of its
polygon layer: the part inside becomes a class of its own (a new class id, after
the class system's), the part outside keeps the id; both take their delivered code
and label from ``split_names``. Everything that compares with the model (the rule
leftovers, the polygon statistics and the lineage) is computed on the combined
class; the columns that name it (mmu_classes, burn_replaced_classes) then name the
code of the row's side, and its p_<class> column becomes one column per side code
(0 on the other side).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from loguru import logger
from rasterio.windows import Window, from_bounds

from marinkart.postprocess.burn import (
    EXEMPT_COL,
    SOURCE_BURN,
    SOURCE_COL,
    SOURCE_PREDICTION,
    burn,
    burn_distance,
    footprint_from_mask,
    hole_masks,
    polygon_parts,
    rule_leftovers,
    settle_breakers,
    touched_masks,
    yield_burn,
)
from marinkart.postprocess.coverage import coverage_vw, resolve_overlaps, smooth_coverage
from marinkart.postprocess.io import write_vector
from marinkart.postprocess.lineage import BURN_CODE_COL, add_lineage, index_raster, snapshot
from marinkart.postprocess.mmu import UNRESOLVED_COL, apply_mmu
from marinkart.postprocess.parents import BURN_ID_COL, PARENT_COL
from marinkart.postprocess.raster import (
    NODATA,
    argmax,
    ban,
    calibrate_probabilities,
    despeckle,
    exclude_classes,
    far_regions,
    fill_excluded,
    regions_meeting,
    smooth_probabilities,
    valid_mask,
)
from marinkart.postprocess.rules import (
    Rule,
    apply_ramps,
    apply_rules,
    cover_percent,
    local_std,
    slope_degrees,
)
from marinkart.postprocess.vectorize import CLASS_COL, vectorize
from marinkart.postprocess.zonal import class_stats, pixels, raster_mean, read_aligned

DEGENERATE_M2 = 1e-3
TOUCH_ROUNDS = 8  # no-touch refusals: new classes can make new contacts
# polygons this close (in pixels) to a burn polygon touch it, in the MMU and in the
# final count; the raster stage keeps a no-touch region a pixel away
TOUCH_PX = 0.5


@dataclass
class TileConfig:
    """Everything a tile worker needs. Picklable, so it crosses a process boundary."""

    raster: str
    buffer_m: float = 256.0
    rules: tuple[Rule, ...] = ()
    rule_donor_radius_m: float = 200.0
    # (rule whose value is HIGH, LOW, end weight): the classes' weight goes from 1 at
    # LOW to the end weight at HIGH
    rule_ramps: tuple[tuple[Rule, float, float], ...] = ()
    calibration_weights: tuple[float, ...] = ()
    sigma: float = 5.0
    fill_radius_m: float = 200.0
    despeckle_pixels: int = 10
    tolerance: float = 1.0
    smooth_iterations: int = 8
    final_tolerance: float = 0.5
    burn_layer: str | None = None
    burn_where: str | None = None
    burn_class_map: dict[int, int] = field(default_factory=dict)
    burn_code_column: str | None = None
    burn_id_column: str | None = None
    burn_hole_exclude: tuple[int, ...] = ()
    burn_hole_max_area: float = 10000.0
    burn_only: tuple[int, ...] = ()
    burn_no_touch: tuple[int, ...] = ()
    burn_no_touch_far: dict[int, float] = field(default_factory=dict)
    # (class, burn code): inside burn polygons of the code the model's class wins
    burn_yield: tuple[tuple[int, str], ...] = ()
    min_area: float = 0.0
    # class -> its own MMU in m2 (the others use min_area)
    class_min_area: dict[int, float] = field(default_factory=dict)
    precision: float = 0.01
    polygon_stats: bool = False
    top_classes: int = 0
    polygon_means: dict[str, str] = field(default_factory=dict)
    lineage: bool = False
    class_names: list[str] | None = None
    class_descriptions: list[str] | None = None
    delivery_tiles: str | None = None
    delivery_id_column: str | None = None
    region_layer: str | None = None
    region_id_column: str | None = None
    # (class id, polygon layer, id of the part inside); delivered code and label per id
    split_classes: tuple[tuple[int, str, int], ...] = ()
    split_names: dict[int, tuple[str, str]] = field(default_factory=dict)
    nodata: int = NODATA
    intermediates_dir: str | None = None


def _read_window(
    src: rasterio.DatasetReader, bounds: tuple[float, float, float, float]
) -> tuple[np.ndarray, Window, rasterio.Affine] | None:
    """Read all bands over ``bounds``, clamped to the raster."""
    win = from_bounds(*bounds, transform=src.transform)
    c0 = max(0, int(np.floor(win.col_off)))
    r0 = max(0, int(np.floor(win.row_off)))
    c1 = min(src.width, int(np.ceil(win.col_off + win.width)))
    r1 = min(src.height, int(np.ceil(win.row_off + win.height)))
    if c1 <= c0 or r1 <= r0:
        return None
    window = Window(c0, r0, c1 - c0, r1 - r0)
    data = src.read(window=window)
    return data, window, rasterio.windows.transform(window, src.transform)


@lru_cache(maxsize=16)
def _file_crs(path: str):
    crs = pyogrio.read_info(path)["crs"]
    return rasterio.crs.CRS.from_user_input(crs) if crs else None


def _read_vector(path: str, bounds, crs, **kwargs) -> gpd.GeoDataFrame:
    """The features of a vector file that meet ``bounds`` (in ``crs``), in ``crs``.

    The bbox filter works in the file's own CRS, so for a file in another CRS the
    box is transformed first; it is densified, so the transformed box covers the
    whole original one.
    """
    own = _file_crs(path)
    if own is not None and crs is not None and own != rasterio.crs.CRS.from_user_input(crs):
        x0, y0, x1, y1 = bounds
        box = shapely.segmentize(shapely.box(x0, y0, x1, y1), max(x1 - x0, y1 - y0) / 16)
        bounds = tuple(gpd.GeoSeries([box], crs=crs).to_crs(own).total_bounds)
    gdf = gpd.read_file(path, bbox=bounds, **kwargs)
    if gdf.crs is not None and crs is not None and gdf.crs != crs:
        gdf = gdf.to_crs(crs)
    return gdf


def _read_burn_layer(cfg: TileConfig, bounds, crs) -> gpd.GeoDataFrame:
    # only the class (and the code and id columns, if asked for) comes across; the burn
    # layer's own attributes would otherwise fill the output with columns that
    # are null on every prediction row
    code, fid = cfg.burn_code_column, cfg.burn_id_column
    layer = _read_vector(
        cfg.burn_layer,
        bounds,
        crs,
        where=cfg.burn_where,
        columns=[CLASS_COL] + ([code] if code else []) + ([fid] if fid else []),
    )
    if fid:
        # the feature id keeps burn pieces of different features under different
        # parent ids (marinkart.postprocess.parents)
        layer = layer.rename(columns={fid: BURN_ID_COL})
        layer[BURN_ID_COL] = layer[BURN_ID_COL].astype(str)
    if CLASS_COL in layer.columns:
        layer[CLASS_COL] = layer[CLASS_COL].astype("Int64")
        if cfg.burn_class_map:
            layer[CLASS_COL] = layer[CLASS_COL].replace(cfg.burn_class_map)
    if code:
        # text, so a code such as 0910 keeps its leading zero; an integer field
        # comes back as float wherever the read holds a null
        layer[BURN_CODE_COL] = [
            None if pd.isna(v) else str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
            for v in layer[code]
        ]
        if code not in (BURN_CODE_COL, CLASS_COL):
            layer = layer.drop(columns=code)
    return layer


def _clip(gdf: gpd.GeoDataFrame, clip_geom) -> gpd.GeoDataFrame:
    """Intersect with ``clip_geom``, keeping only real polygon parts."""
    if gdf.empty:
        return gdf
    shapely.prepare(clip_geom)
    geoms = gdf.geometry.values
    inside = shapely.covers(clip_geom, geoms)
    touching = shapely.intersects(clip_geom, geoms) & ~inside
    new = geoms.copy()
    idx = np.flatnonzero(touching)
    if len(idx):
        new[idx] = shapely.intersection(geoms[idx], clip_geom)
    keep = inside | touching
    return polygon_parts(np.asarray(new[keep]), gdf.drop(columns="geometry")[keep], gdf.crs)


def _dump(gdf: gpd.GeoDataFrame, cfg: TileConfig, tile_id: str, name: str) -> None:
    if cfg.intermediates_dir:
        write_vector(gdf, Path(cfg.intermediates_dir) / f"tile{tile_id}_{name}.gpkg", name)


def _dump_raster(arr: np.ndarray, transform, crs, cfg: TileConfig, tile_id: str, name: str) -> None:
    if not cfg.intermediates_dir:
        return
    path = Path(cfg.intermediates_dir) / f"tile{tile_id}_{name}.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        nodata=cfg.nodata,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="zstd",
    ) as dst:
        dst.write(arr, 1)


def _split_classes(gdf: gpd.GeoDataFrame, cfg: TileConfig, bounds, crs) -> tuple[gpd.GeoDataFrame, list, dict]:
    """Cut the polygons of each split class along its layer's outline; the parts
    inside get the class's inside id. Returns the polygons, the outlines met and
    per split class its layer's area in the window (None where it has none).
    """
    lines, areas = [], {}
    for cls, path, inside_id in cfg.split_classes:
        areas[cls] = None
        if gdf.empty:
            continue
        layer = _read_vector(path, bounds, crs, columns=[])
        if layer.empty:
            continue
        area = shapely.union_all(shapely.make_valid(layer.geometry.values))
        shapely.prepare(area)
        areas[cls] = area
        mask = (gdf[CLASS_COL] == cls).to_numpy()
        if not mask.any():
            continue
        geoms = gdf.geometry.values[mask]
        hit = shapely.intersects(area, geoms)
        if not hit.any():
            continue
        lines.append(shapely.boundary(area))
        sub = gdf[mask][hit]
        g = sub.geometry.values
        inside = shapely.intersection(g, area)
        outside = shapely.difference(g, area)
        attrs = sub.drop(columns="geometry")
        a_in = attrs.copy()
        a_in[CLASS_COL] = inside_id
        parts = polygon_parts(
            np.concatenate([np.asarray(outside), np.asarray(inside)]),
            pd.concat([attrs, a_in], ignore_index=True),
            crs,
        )
        rest = gdf[~np.isin(np.arange(len(gdf)), np.flatnonzero(mask)[hit])]
        gdf = pd.concat([rest, parts], ignore_index=True)
        gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=crs)
    return gdf, lines, areas


def _relabel_split_codes(
    gdf: gpd.GeoDataFrame, cfg: TileConfig, split_ids: np.ndarray, areas: dict
) -> gpd.GeoDataFrame:
    """Name a split class by its side's code where a row names the model's class:
    the MMU and burn lineage, and the p_<class> column, which becomes one column per
    side code (0 on the other side). A row of the split class has its side from the
    cut, any other row the side of most of its area.
    """
    names = cfg.class_names or []
    for cls, _, inside_id in cfg.split_classes:
        model = names[cls] if cls < len(names) else str(cls)
        out_code, in_code = cfg.split_names[cls][0], cfg.split_names[inside_id][0]
        inside = split_ids == inside_id
        other = ~np.isin(split_ids, [cls, inside_id])
        area = areas.get(cls)
        if area is not None and other.any():
            g = gdf.geometry.values[other]
            share = shapely.within(g, area).astype(float)
            part = (share == 0) & shapely.intersects(g, area)
            share[part] = shapely.area(shapely.intersection(g[part], area)) / np.maximum(shapely.area(g[part]), 1e-12)
            inside[other] = share > 0.5
        code = np.where(inside, in_code, out_code)
        for c in ("mmu_classes", "burn_replaced_classes"):
            if c in gdf.columns:
                gdf[c] = [
                    "|".join(k if t == model else t for t in v.split("|")) if isinstance(v, str) else v
                    for v, k in zip(gdf[c].to_numpy(dtype=object), code, strict=True)
                ]
        p = f"p_{model}"
        if p in gdf.columns:
            at = gdf.columns.get_loc(p)
            v = gdf.pop(p)
            gdf.insert(at, f"p_{out_code}", v.mask(inside & v.notna().to_numpy(), 0))
            gdf.insert(at + 1, f"p_{in_code}", v.mask(~inside & v.notna().to_numpy(), 0))
    return gdf


def _split_on_delivery_tiles(gdf: gpd.GeoDataFrame, tiles: gpd.GeoDataFrame, id_column: str) -> gpd.GeoDataFrame:
    """Cut polygons on a finer delivery grid and stamp each piece with its tile id.

    Processing runs on a coarse grid for efficiency; delivery is often expected on
    a finer one (e.g. SSB 1 km). Attributes are carried over unchanged.

    ``grense_tile`` marks a piece that meets its delivery tile's boundary, i.e.
    one that was cut or that abuts the edge.
    """
    tree = shapely.STRtree(gdf.geometry.values)
    attrs = gdf.drop(columns="geometry")
    pieces, rows, ids, on_edge = [], [], [], []
    for tile_geom, tile_id in zip(tiles.geometry.values, tiles[id_column].astype(str).values, strict=True):
        hits = tree.query(tile_geom, predicate="intersects")
        if len(hits) == 0:
            continue
        geoms = gdf.geometry.values[hits]
        inside = shapely.covers(tile_geom, geoms)
        cut = np.where(inside, geoms, shapely.intersection(geoms, tile_geom))
        boundary = shapely.boundary(tile_geom)
        pieces.append(cut)
        rows.append(hits)
        ids.append(np.full(len(hits), tile_id, dtype=object))
        on_edge.append(shapely.intersects(cut, boundary))

    if not pieces:
        gdf["rute_fkid"] = None
        gdf["grense_tile"] = False
        return gdf

    geoms = np.concatenate(pieces)
    idx = np.concatenate(rows)
    out_attrs = attrs.iloc[idx].reset_index(drop=True)
    out_attrs["rute_fkid"] = np.concatenate(ids)
    out_attrs["grense_tile"] = np.concatenate(on_edge)
    return polygon_parts(geoms, out_attrs, gdf.crs)


def _read_regions(cfg: TileConfig, bounds, crs) -> gpd.GeoDataFrame:
    """The regions meeting ``bounds``, dissolved by id (a layer cut on a grid cuts
    nothing between its pieces); with none there, the box grows until it meets
    one, for the nearest-region fallback of :func:`_split_on_regions`."""
    x0, y0, x1, y1 = bounds
    for grow in (0.0, 1e4, 1e5, 1e6):
        box = (x0 - grow, y0 - grow, x1 + grow, y1 + grow)
        regions = _read_vector(cfg.region_layer, box, crs, columns=[cfg.region_id_column])
        if not regions.empty:
            regions[cfg.region_id_column] = regions[cfg.region_id_column].astype(str)
            return regions.dissolve(by=cfg.region_id_column, as_index=False)
    raise ValueError(f"{cfg.region_layer}: no region within 1000 km of {bounds}")


def _split_on_regions(gdf: gpd.GeoDataFrame, regions: gpd.GeoDataFrame, id_column: str) -> gpd.GeoDataFrame:
    """Cut polygons on the regions of a polygon layer (e.g. the fylker) and stamp
    each piece with its region's id in ``id_column``. Parts in no region take the
    id of the nearest region, so no area is lost."""
    geoms = gdf.geometry.values
    shapes = regions.geometry.values
    ids = regions[id_column].to_numpy(dtype=object)
    pieces, rows, out_ids = [], [], []
    for shape, rid in zip(shapes, ids, strict=True):
        shapely.prepare(shape)
        hit = np.flatnonzero(shapely.intersects(shape, geoms))
        inside = shapely.covers(shape, geoms[hit])
        pieces.append(np.where(inside, geoms[hit], shapely.intersection(geoms[hit], shape)))
        rows.append(hit)
        out_ids.append(np.full(len(hit), rid, dtype=object))
    union = shapely.union_all(shapes)
    shapely.prepare(union)
    out = np.flatnonzero(~shapely.covers(union, geoms))
    rest = shapely.difference(geoms[out], union)
    ok = ~shapely.is_empty(rest)
    out, rest = out[ok], rest[ok]
    if len(out):
        i, j = shapely.STRtree(shapes).query_nearest(rest, all_matches=False)
        for q in np.unique(j):
            r, g = out[i[j == q]], rest[i[j == q]]
            # the polygon's piece in its nearest region, if any, takes the rest in
            has = np.isin(r, rows[q])
            at = np.searchsorted(rows[q], r[has])
            pieces[q][at] = shapely.union(pieces[q][at], g[has])
            pieces.append(g[~has])
            rows.append(r[~has])
            out_ids.append(np.full(int((~has).sum()), ids[q], dtype=object))
    attrs = gdf.drop(columns="geometry").iloc[np.concatenate(rows)]
    attrs = attrs.reset_index(drop=True)
    attrs[id_column] = np.concatenate(out_ids)
    return polygon_parts(np.concatenate(pieces), attrs, gdf.crs)


def _class_rows(gdf: gpd.GeoDataFrame, tile_id: str) -> list[dict]:
    """One row per class present in the tile: polygon count and area."""
    if gdf.empty:
        return []
    grouped = gdf.groupby(CLASS_COL)["area_m2"].agg(["size", "sum"])
    return [
        {
            "tile_id": tile_id,
            CLASS_COL: int(cid),
            "polygons": int(row["size"]),
            "area_ha": round(float(row["sum"]) / 1e4, 4),
        }
        for cid, row in grouped.iterrows()
    ]


def _box_mask(geom, transform, shape: tuple[int, int]) -> np.ndarray:
    """Pixels of a window inside the bounding box of ``geom``."""
    x0, y0, x1, y1 = shapely.bounds(geom)
    c0, r0 = ~transform * (x0, y1)
    c1, r1 = ~transform * (x1, y0)
    out = np.zeros(shape, bool)
    out[max(0, round(r0)) : max(0, round(r1)), max(0, round(c0)) : max(0, round(c1))] = True
    return out


def _rule_bands(
    rules: tuple[Rule, ...],
    raw: np.ndarray,
    layer: gpd.GeoDataFrame | None,
    transform,
    crs,
    pixel: float,
    nodata: int,
    burn_dist: dict[int, np.ndarray],
) -> list[np.ndarray]:
    """Each rule's raster over the window (see marinkart.postprocess.rules).

    A near: rule's threshold shift is folded into its raster, so that comparing
    the raster with the rule's value compares it with the threshold for its
    distance to the burn polygons. ``burn_dist`` caches those distances per class.
    """
    cache: dict[tuple, np.ndarray] = {}
    bands = []
    for r in rules:
        key = (
            r.raster,
            r.slope_sigma,
            r.prob_class,
            r.prob_sigma,
            r.cover_sigma,
            r.cover_height,
            r.slope_std_sigma,
        )
        if key not in cache:
            if r.prob_class is not None:
                band = smooth_probabilities(raw[[r.prob_class]], r.prob_sigma, nodata, dtype=np.float32)[0]
            else:
                band = read_aligned(r.raster, transform, raw.shape[1:], crs)
                if r.slope_sigma is not None:
                    band = slope_degrees(band, pixel, r.slope_sigma)
                    if r.slope_std_sigma is not None:
                        band = local_std(band, r.slope_std_sigma)
                elif r.cover_sigma is not None:
                    band = cover_percent(band, r.cover_height, r.cover_sigma)
            cache[key] = band
        band = cache[key]
        if r.near_class is not None:
            if r.near_class not in burn_dist:
                burn_dist[r.near_class] = burn_distance(layer, CLASS_COL, r.near_class, raw.shape[1:], transform)
            d = burn_dist[r.near_class]
            # 0 up to near_d0 from the burn polygons, 1 from near_d1 and on them
            far = np.clip((d - r.near_d0) / max(r.near_d1 - r.near_d0, 1e-9), 0, 1)
            far[d == 0] = 1
            band = band + (r.value - r.near_value) * (1 - far)
        bands.append(band)
    return bands


def _exempt_rows(gdf: gpd.GeoDataFrame, exempt: np.ndarray, classes, transform) -> np.ndarray:
    """Prediction rows of ``classes`` whose pixel centres lie mostly in ``exempt``."""
    out = np.zeros(len(gdf), bool)
    rows = np.flatnonzero(
        (gdf[SOURCE_COL] == SOURCE_PREDICTION).to_numpy() & gdf[CLASS_COL].isin(list(classes)).to_numpy()
    )
    if len(rows):
        idx = index_raster(np.asarray(gdf.geometry.values)[rows], exempt.shape, transform)
        ok = idx >= 0
        total = np.bincount(idx[ok], minlength=len(rows))
        inside = np.bincount(idx[ok], weights=exempt[ok], minlength=len(rows))
        out[rows] = inside > total / 2
    return out


def _classify(
    smoothed: np.ndarray,
    valid: np.ndarray,
    cfg: TileConfig,
    fill_px: float,
    to_fill: dict[str, list[tuple[int, np.ndarray]]],
    banned: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, tuple[int, int]]]:
    """Argmax, then a class for the pixels in ``to_fill``.

    Those are the pixels an exclusion left with no probability at all, per stage;
    a fill never brings back a burn-only class, nor a class refused at the pixel
    (``banned``, see raster.ban).
    """
    cls = argmax(smoothed, cfg.nodata)
    # every stuck pixel holds its refused class, not the argmax of nothing,
    # and none is a source until its own stage has filled it
    blocked = np.zeros(cls.shape, bool)
    for s in to_fill.values():
        for c, m in s:
            cls[m & valid] = c
            blocked |= m & valid
    fills = {name: fill_excluded(cls, s, valid, cfg.burn_only, fill_px, banned, blocked) for name, s in to_fill.items()}
    return cls, fills


def run_tile(tile_id: str, core_geom, cfg: TileConfig, clip_geom=None) -> tuple[gpd.GeoDataFrame, dict]:
    """Post-process one tile. ``clip_geom`` defaults to the tile core."""
    t0 = time.time()
    clip_geom = core_geom if clip_geom is None else clip_geom
    buffered = shapely.buffer(core_geom, cfg.buffer_m, join_style="mitre")
    stats: dict = {"tile_id": tile_id}

    with rasterio.open(cfg.raster) as src:
        crs, pixel = src.crs, abs(src.transform.a)
        read = _read_window(src, tuple(shapely.bounds(buffered)))
        if read is None:
            return gpd.GeoDataFrame(geometry=[], crs=crs), stats | {"skipped": "outside"}
        raw, _, transform = read
    extra = {name: read_aligned(path, transform, raw.shape[1:], crs) for name, path in cfg.polygon_means.items()}

    valid = valid_mask(raw, cfg.nodata)
    if not valid.any():
        return gpd.GeoDataFrame(geometry=[], crs=crs), stats | {"skipped": "all nodata"}
    stats["valid_px"] = int(valid.sum())

    layer = _read_burn_layer(cfg, tuple(shapely.bounds(buffered)), crs) if cfg.burn_layer else None

    # 1 smooth
    smoothed = smooth_probabilities(raw, cfg.sigma, cfg.nodata)

    # 1a class rules on the smoothed probabilities: a class is impossible where
    # another raster crosses a threshold; its share goes to the other classes. After
    # the smoothing, so that it cannot carry a class back over the rule's edge.
    burn_dist: dict[int, np.ndarray] = {}  # near: rules and the no-touch exception
    if cfg.rules:
        bands = _rule_bands(cfg.rules, raw, layer, transform, crs, pixel, cfg.nodata, burn_dist)
        args = (cfg.rules, bands, pixel, cfg.rule_donor_radius_m)
        stats |= apply_rules(smoothed, valid, *args, count=_box_mask(core_geom, transform, valid.shape))
        del bands, args
    # ramps: a class fades out over a raster range (e.g. strandsumpskogsmark with
    # the height above the nearest water), after the rules
    if cfg.rule_ramps:
        bands = _rule_bands(
            tuple(r for r, _, _ in cfg.rule_ramps),
            raw,
            layer,
            transform,
            crs,
            pixel,
            cfg.nodata,
            burn_dist,
        )
        stats |= apply_ramps(
            smoothed,
            valid,
            cfg.rule_ramps,
            bands,
            count=_box_mask(core_geom, transform, valid.shape),
        )
        del bands

    # 1b per-class calibration: each class's probability times its weight, the
    # pixel's total kept. After the rules, which compare the model's own
    # probabilities, and before everything else that reads the stack.
    if cfg.calibration_weights:
        calibrate_probabilities(smoothed, cfg.calibration_weights, cfg.nodata)

    # 1c a burned class is refused inside the holes of its own burn polygons, and a
    # burn-only class outside the burn polygons. "Outside" leaves out the pixels a
    # burn polygon touches, so the smoothing cannot move the class border under it.
    holes = []
    if layer is not None and cfg.burn_hole_exclude:
        holes = hole_masks(
            layer,
            CLASS_COL,
            cfg.burn_hole_exclude,
            cfg.burn_hole_max_area,
            valid.shape,
            transform,
        )
    outside, only, near, pre, banned = None, [], {}, [], None
    if layer is not None and (cfg.burn_only or cfg.burn_no_touch):
        # a kept region must stay clear of its burn by more than the polygon
        # smoothing can move a border (coverage simplify and the final simplify)
        margin = 1 + int(np.ceil((cfg.tolerance + cfg.final_tolerance) / pixel))
        touched, near = touched_masks(layer, CLASS_COL, cfg.burn_no_touch, valid.shape, transform, margin)
        outside = valid & ~touched
        del touched
        only = [(c, outside) for c in cfg.burn_only]
        core_box = _box_mask(core_geom, transform, valid.shape)  # pixel counts
        top = smoothed.argmax(axis=0)
        if only:
            stats["burn_only_px"] = int((outside & np.isin(top, cfg.burn_only) & core_box).sum())
        # a pixel that a hole or burn-only refusal hands to another class may not
        # take a no-touch class next to that class's burn: it would touch at once,
        # and the no-touch rule would then refuse the whole region it joins
        changing = np.zeros(valid.shape, bool)
        for c, m in holes + only:
            changing |= m & (top == c)
        pre = [(c, m & outside & changing) for c, m in near.items()]
        del top, changing
    stuck = exclude_classes(smoothed, holes, cfg.nodata)
    refused = exclude_classes(smoothed, only + pre, cfg.nodata)
    stats["burn_hole_px"] = int(sum((m & valid).sum() for _, m in holes))

    # 2 argmax; what still needs a class after an exclusion left it no probability
    # at all takes the class of a pixel nearby, never one refused at the pixel
    to_fill = {}
    if holes:
        to_fill["burn_hole"] = stuck
    if outside is not None:
        to_fill["refused"] = refused
    if to_fill:
        banned = np.zeros(valid.shape, np.uint64)
        ban(banned, holes + only + pre)
    fill_px = cfg.fill_radius_m / pixel
    cls, fills = _classify(smoothed, valid, cfg, fill_px, to_fill, banned)

    # 2a a no-touch class is refused in each predicted region outside the burn that
    # touches a burn polygon of its class or comes within the margin. A refused pixel
    # may not take another no-touch class next to that class's burn either.
    exempt = None
    if near:
        touch_px = touch_regions = rounds = 0
        while True:
            new, open_px, n_far = [], 0, 0
            exempt = np.zeros(valid.shape, bool)
            for c, m in near.items():
                hit, n, edge = regions_meeting((cls == c) & outside, m)
                open_px += int((edge & core_box).sum())
                if c in cfg.burn_no_touch_far and hit.any():
                    if c not in burn_dist:
                        burn_dist[c] = burn_distance(layer, CLASS_COL, c, valid.shape, transform)
                    far, k = far_regions(hit, burn_dist[c], cfg.burn_no_touch_far[c])
                    hit &= ~far
                    exempt |= far
                    n, n_far = n - k, n_far + k
                # a pixel holding a class refused there had no other class within
                # the fill radius; refusing it again would change nothing
                hit &= ((banned >> np.uint64(c)) & np.uint64(1)) == 0
                if hit.any():
                    new.append((c, hit, n))
            if not new:
                break
            if rounds == TOUCH_ROUNDS:
                logger.warning(f"tile {tile_id}: no-touch regions left after {rounds} rounds")
                break
            rounds += 1
            touch_px += sum(int((hit & core_box).sum()) for _, hit, _ in new)
            touch_regions += sum(n for _, _, n in new)
            new = [(c, hit) for c, hit, _ in new] + [
                (c2, hit & m2) for c, hit, _ in new for c2, m2 in near.items() if c2 != c
            ]
            refused += exclude_classes(smoothed, new, cfg.nodata)
            ban(banned, new)
            previous = cls
            cls, fills = _classify(smoothed, valid, cfg, fill_px, to_fill, banned)
            if np.array_equal(cls, previous):
                break  # every refused pixel kept its class: no other within reach
            del previous
        stats |= {
            "burn_touch_px": touch_px,
            "burn_touch_regions": touch_regions,
            "burn_touch_rounds": rounds,
            "burn_touch_open_px": open_px,
        }
        if cfg.burn_no_touch_far:
            stats["burn_touch_far_regions"] = n_far
            stats["burn_touch_far_px"] = int((exempt & core_box).sum())
    del burn_dist
    for name, (n_filled, n_kept) in fills.items():
        stats |= {f"{name}_filled_px": n_filled, f"{name}_kept_px": n_kept}
    del raw
    _dump_raster(cls, transform, crs, cfg, tile_id, "step2_class")

    # 2b despeckle. A speck may not merge into a class refused where it lies: the
    # class of the burn polygon around a hole, a burn-only class outside the burn,
    # a no-touch class next to a burn polygon of its class.
    protect = holes + only + [(c, m & outside) for c, m in near.items()]
    before = cls.copy() if protect else None
    cls, n_sieved = despeckle(cls, cfg.despeckle_pixels, cfg.nodata)
    for c, m in protect:
        back = m & (cls == c) & (before != c)
        cls[back] = before[back]
    del before, protect, near, outside, banned
    stats["despeckled_px"] = n_sieved
    _dump_raster(cls, transform, crs, cfg, tile_id, "step2b_despeckle")

    # 3 vectorize. Per-polygon statistics are computed at the end, on the final
    # polygons, from the smoothed stack the classes were derived from.
    gdf = vectorize(cls, transform, crs, nodata=cfg.nodata)
    zonal = cfg.polygon_stats or cfg.top_classes > 0 or bool(extra)
    probs, probs_valid = (smoothed, valid) if zonal else (None, None)
    rules = layer is not None and bool(cfg.burn_only or cfg.burn_no_touch)
    rule_probs = smoothed if rules else None  # for settle_breakers after the MMU
    del smoothed
    stats["polygons_vectorized"] = len(gdf)
    _dump(gdf, cfg, tile_id, "step3_polygons")
    footprint = footprint_from_mask(valid, transform)
    grid = valid.shape
    del cls, valid

    # 4 coverage-preserving smoothing, then a final coverage simplify to drop the
    # vertices the smoothing leaves nearly in line (it must stay coverage-preserving,
    # and it must happen before the burn so authoritative geometry is never moved)
    gdf, sstats = smooth_coverage(gdf, pixel, cfg.tolerance, cfg.smooth_iterations)
    if cfg.final_tolerance > 0 and not gdf.empty:
        gdf = coverage_vw(gdf, cfg.final_tolerance)
    stats |= {f"smooth_{k}": v for k, v in sstats.items()}
    stats["vertices_smoothed"] = int(shapely.get_num_coordinates(gdf.geometry.values).sum())
    _dump(gdf, cfg, tile_id, "step4_smoothed")

    # the predicted coverage, kept as a raster for the lineage columns: the last
    # state before anything removes area or changes a class
    snap = snapshot(gdf, cfg.precision, grid, transform) if cfg.lineage else None

    # 5 burn; a yielding code first hands the model's polygons of its class over
    # (every other burn rule above saw the whole burn layer)
    if layer is not None:
        stamp = layer
        if cfg.burn_yield and not gdf.empty:
            stamp, ystats = yield_burn(gdf, layer, cfg.burn_yield, CLASS_COL, BURN_CODE_COL)
            stats |= {f"burn_{k}": v for k, v in ystats.items()}
        gdf, bstats = burn(gdf, stamp, footprint)
        stats |= {f"burn_{k}": v for k, v in bstats.items()}
        if cfg.burn_code_column:
            # null on prediction rows, and present in a tile without burn polygons
            codes = gdf.get(BURN_CODE_COL, pd.Series(None, index=gdf.index))
            gdf[BURN_CODE_COL] = [None if pd.isna(v) else v for v in codes]
        _dump(gdf, cfg, tile_id, "step5_burned")
    else:
        gdf[SOURCE_COL] = SOURCE_PREDICTION

    # 6 minimum mappable unit; the burn rules hold there too, except for the
    # polygons of the no-touch regions kept for lying far from their burn (2a)
    if exempt is not None and exempt.any() and not gdf.empty:
        gdf[EXEMPT_COL] = _exempt_rows(gdf, exempt, cfg.burn_no_touch_far, transform)
    del exempt
    gdf, mmu_log = apply_mmu(
        gdf,
        cfg.min_area,
        burn_only=cfg.burn_only if layer is not None else (),
        no_touch=cfg.burn_no_touch if layer is not None else (),
        touch_distance=TOUCH_PX * pixel,
        touch_layer=layer,
        class_min_area=cfg.class_min_area,
    )
    stats["mmu_passes"] = len(mmu_log)
    if cfg.burn_only or cfg.burn_no_touch:
        stats["mmu_rule_breakers"] = sum(e["rule_breakers"] for e in mmu_log)
        stats["mmu_detached"] = sum(e["detached"] for e in mmu_log)
    stats["mmu_unresolved"] = int(gdf[UNRESOLVED_COL].sum()) if len(gdf) else 0
    gdf = gdf.drop(columns=UNRESOLVED_COL)  # the count is kept in the tile stats
    if rules and not gdf.empty:
        # 6b what still breaks a burn rule takes the best class it may have
        gdf, sstats = settle_breakers(
            gdf,
            layer,
            CLASS_COL,
            cfg.burn_only,
            cfg.burn_no_touch,
            TOUCH_PX * pixel,
            rule_probs,
            transform,
            cfg.nodata,
        )
        stats |= {f"burn_{k}": v for k, v in sstats.items()}
    del rule_probs
    _dump(gdf, cfg, tile_id, "step6_mmu")

    # coordinate precision, then clip away the buffer. Snapping removes the
    # near-zero-area slivers that overlay and union leave behind; the overlaps and
    # gaps it opens between neighbours are closed by resolve_overlaps below.
    if cfg.precision > 0 and not gdf.empty:
        gdf = gdf.set_geometry(
            gpd.array.from_shapely(shapely.set_precision(gdf.geometry.values, cfg.precision), crs=crs)
        )
        gdf = gdf[~gdf.geometry.is_empty].reset_index(drop=True)

    gdf = _clip(gdf, clip_geom)

    # split classes: cut along the split layers' outlines, the part inside gets
    # its own class id
    cut_lines, split_areas = [], {}
    if cfg.split_classes and not gdf.empty:
        n0 = len(gdf)
        gdf, split_lines, split_areas = _split_classes(gdf, cfg, tuple(shapely.bounds(clip_geom)), crs)
        cut_lines += split_lines
        stats["split_pieces_added"] = len(gdf) - n0

    # class code and label, from the ordered class-mapping and the split classes
    if cfg.class_names is not None and not gdf.empty:
        idx = gdf[CLASS_COL].to_numpy()
        n = max([len(cfg.class_names), *(k + 1 for k in cfg.split_names)])
        names = np.array([*cfg.class_names, *[None] * (n - len(cfg.class_names))], dtype=object)
        desc = None
        if cfg.class_descriptions is not None:
            d = cfg.class_descriptions
            desc = np.array([*d, *[None] * (n - len(d))], dtype=object)
        for k, (code, label) in cfg.split_names.items():
            names[k] = code
            if desc is not None:
                desc[k] = label
        gdf["class_name"] = np.where(idx < n, names[np.clip(idx, 0, n - 1)], None)
        if desc is not None:
            gdf["class_description"] = np.where(idx < n, desc[np.clip(idx, 0, n - 1)], None)

    # every piece of the cut keeps the polygon it came from
    if not gdf.empty:
        gdf[PARENT_COL] = np.arange(len(gdf))

    # cut on the regions (e.g. the fylke borders) and on the finer delivery grid,
    # and stamp their ids
    if cfg.region_layer and not gdf.empty:
        regions = _read_regions(cfg, tuple(shapely.bounds(clip_geom)), crs)
        gdf = _split_on_regions(gdf, regions, cfg.region_id_column)
        cut_lines.append(shapely.boundary(regions.geometry.values))
    if cfg.delivery_tiles and cfg.delivery_id_column and not gdf.empty:
        fine = _read_vector(cfg.delivery_tiles, tuple(shapely.bounds(clip_geom)), crs)
        gdf = _split_on_delivery_tiles(gdf, fine, cfg.delivery_id_column)
        cut_lines.append(shapely.boundary(fine.geometry.values))
    cut_lines = np.concatenate([np.atleast_1d(np.asarray(c, dtype=object)) for c in cut_lines]) if cut_lines else None

    # Clipping, like overlay and union before it, leaves parts whose area is
    # floating-point noise (~1e-10 m2, effectively lines).
    if not gdf.empty:
        degenerate = gdf.geometry.area < DEGENERATE_M2
        stats["degenerate_dropped"] = int(degenerate.sum())
        gdf = gdf[~degenerate].reset_index(drop=True)

    # One exact coverage (see resolve_overlaps): burn polygons win overlaps; a gap
    # goes to a predicted neighbour wherever there is one.
    if not gdf.empty:
        priority = (gdf[SOURCE_COL] == SOURCE_BURN).to_numpy().astype(np.int8)
        gdf, rstats = resolve_overlaps(
            gdf,
            priority,
            cfg.precision or None,
            sliver_m2=DEGENERATE_M2,
            extent=clip_geom,
            cut_lines=cut_lines,
        )
        stats |= {f"coverage_{k}": v for k, v in rstats.items()}
        stats["coverage_valid"] = bool(shapely.coverage_is_valid(gdf.geometry.values))
    # the rule leftovers, the polygon statistics and the lineage compare with the
    # model, which knows a split class only as the combined one
    split_ids = None
    if cfg.split_classes and not gdf.empty:
        split_ids = gdf[CLASS_COL].copy()
        gdf[CLASS_COL] = gdf[CLASS_COL].replace({inside: cls for cls, _, inside in cfg.split_classes})
    if rules and not gdf.empty:
        stats |= rule_leftovers(
            gdf,
            layer,
            CLASS_COL,
            cfg.burn_only,
            cfg.burn_no_touch,
            TOUCH_PX * pixel,
        )
    if EXEMPT_COL in gdf.columns:
        stats["burn_touch_exempt"] = int(gdf[EXEMPT_COL].sum())
        gdf = gdf.drop(columns=EXEMPT_COL)
    # Everything statistical comes from rasters compared with the final polygons,
    # so nothing has to ride along through burn, MMU and the cuts.
    if (zonal or snap is not None) and not gdf.empty:
        gdf = gdf.reset_index(drop=True)
        geoms = np.asarray(gdf.geometry.values)
        final = index_raster(geoms, grid, transform)
        if zonal:
            rows, flat = pixels(final, probs_valid, geoms, transform)
            columns = {}
            if cfg.polygon_stats or cfg.top_classes:
                columns = class_stats(
                    rows,
                    flat,
                    probs,
                    gdf[CLASS_COL].to_numpy(dtype=np.int64, na_value=-1),
                    len(gdf),
                    cfg.class_names,
                    burned=(gdf[SOURCE_COL] == SOURCE_BURN).to_numpy(),
                )
            for name, band in extra.items():
                columns[name] = raster_mean(rows, flat, band, len(gdf))
            at = gdf.columns.get_loc(CLASS_COL) + 1
            for i, (name, values) in enumerate(columns.items()):
                gdf.insert(at + i, name, values)
            del rows, flat
        if snap is not None:
            gdf = add_lineage(
                gdf,
                final,
                *snap,
                burn=layer is not None,
                mmu=cfg.min_area > 0 or any(v > 0 for v in cfg.class_min_area.values()),
                class_names=cfg.class_names,
                unit_col="rute_fkid" if cfg.delivery_tiles else None,
            )
        del final
    if split_ids is not None:
        gdf = _relabel_split_codes(gdf, cfg, split_ids.to_numpy(), split_areas)
        gdf[CLASS_COL] = split_ids.to_numpy()
    del snap, probs, probs_valid, extra
    gdf["tile_id"] = tile_id
    gdf["area_m2"] = gdf.geometry.area

    stats |= {
        "polygons_out": len(gdf),
        "vertices_out": int(shapely.get_num_coordinates(gdf.geometry.values).sum()),
        "area_ha_out": round(float(gdf.area_m2.sum()) / 1e4, 4),
        "invalid": int((~gdf.geometry.is_valid).sum()),
        "seconds": round(time.time() - t0, 1),
    }
    stats["classes"] = _class_rows(gdf, tile_id)
    logger.info(f"tile {tile_id}: {len(gdf):,} polygons, {stats['area_ha_out']:.1f} ha, {stats['seconds']}s")
    return gdf, stats
