#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["geopandas", "numpy", "pyogrio", "rasterio", "scipy", "shapely>=2.0"]
# ///
"""Lavland / overgangssone / fjell zones fitted to the land mask, as three AOI GeoPackages.

The zones are clipped where they reach into the sea of the land mask, and extended where the land
mask has land without a zone (coastal fringe, islands missing from the raster).

Inputs
  --zones      50 m uint8 zone raster: 1 lavland, 2 overgangssone, 3 fjell, 255 nodata
  --land-mask  land polygons (dissolved, exploded), EPSG:25833

Process
  1. rasterize the land mask on the zone raster's own 50 m grid, all_touched
  2. the land cells within --coast-erode-cells of the sea (default 2, i.e. 100 m) lose their class:
     they are mixed land/sea pixels and come out lavland. The sea is the water body touching the
     raster edge, so lakes, rivers and the land border keep their zones. 0 turns it off
  3. land cells without a zone take the class of the nearest zone cell within --max-dist-m
     (default 500 m); farther away they become lavland (1)
  4. cells outside the land mask become nodata; written as <zones>_<land-tag>.tif next to the zone
     raster. With --no-clip the zones are kept as they are beyond the coast
  5. per tile of --tile-km (default 20 km), in parallel: the raster is polygonized 4-connected and
     each class is intersected with the land polygons (with --no-clip: no intersection)
  6. per class, the pieces touching a tile edge are dissolved across tiles; everything is exploded
     to single polygons with class, zone, area_m2
  7. one GeoPackage per zone, layer = zone, built in the work dir and copied (a GeoPackage cannot
     be written on a network share):
     aoi-<zone>_fjell-lavland-<zones-tag>_<land-tag>_25833_<date>.gpkg
  Checks printed: zone area vs land area, land left uncovered, class overlaps, validity.

Run
  uv run --script zones_to_landmask_aoi.py
  uv run --script zones_to_landmask_aoi.py --bbox 460000 7440000 500000 7480000   # test area, no copy
"""

from __future__ import annotations

import argparse
import datetime as dt
import multiprocessing as mp
import shutil
import subprocess
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
from rasterio import features
from rasterio.enums import Resampling
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
from scipy import ndimage
from shapely.geometry import box

DEFAULT_WORK = Path("/tmp/zones_landmask_aoi")
ZONES = {1: "lavland", 2: "overgangssone", 3: "fjell"}
NODATA = 255
CRS = "EPSG:25833"
STRIP = 2048  # raster rows per strip of the nearest-neighbour fill


def objs(seq) -> np.ndarray:
    a = np.empty(len(seq), dtype=object)
    a[:] = list(seq)
    return a


def polygons(g) -> np.ndarray:
    """Polygon parts of geometries (multi-parts and collections flattened), zero-area parts dropped."""
    p = shapely.get_parts(shapely.get_parts(np.atleast_1d(np.asarray(g, dtype=object))))
    return p[(shapely.get_type_id(p) == 3) & (shapely.area(p) > 0)]


def valid_polygons(g) -> np.ndarray:
    p = polygons(g)
    bad = ~shapely.is_valid(p)
    if bad.any():
        p = np.concatenate([p[~bad], polygons(shapely.make_valid(p[bad]))])
    return p


def intersection(a, b):
    try:
        return shapely.intersection(a, b)
    except shapely.errors.GEOSException:  # robustness fallback: snap to a 1 mm grid
        return shapely.intersection(a, b, grid_size=1e-3)


# ---------------------------------------------------------------- raster: rasterize, fill, restrict


def rasterize_mask(
    src: Path, layer: str, zones: Path, out: Path, all_touched: bool = True
) -> None:
    with rasterio.open(zones) as ds:
        x0, y0, x1, y1 = ds.bounds
        rx, ry = ds.res
    tmp = out.with_suffix(".part.tif")
    subprocess.run(
        [
            "gdal_rasterize",
            *(["-at"] if all_touched else []),
            "-burn",
            "1",
            "-init",
            "0",
            "-ot",
            "Byte",
            "-te",
            *(f"{v:.6f}" for v in (x0, y0, x1, y1)),
            "-tr",
            str(rx),
            str(ry),
            "-co",
            "COMPRESS=ZSTD",
            "-co",
            "TILED=YES",
            "-co",
            "NUM_THREADS=ALL_CPUS",
            "-l",
            layer,
            str(src),
            str(tmp),
        ],
        check=True,
    )
    tmp.rename(out)


def rasterize_strips(
    src: Path, layer: str, zones: Path, out: Path, rows: int = 4096
) -> None:
    """Rasterize a mask made of very large polygons, strip by strip (centre-in-polygon).

    The polygons are clipped to each strip first, so only the local vertices are rasterized.
    """
    geoms = gpd.read_file(
        src, layer=layer, columns=[], engine="pyogrio"
    ).geometry.to_numpy()
    tree = shapely.STRtree(geoms)
    with rasterio.open(zones) as ds:
        prof, H, W, T = ds.profile, ds.height, ds.width, ds.transform
    prof.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=None,
        compress="zstd",
        predictor=2,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        BIGTIFF="IF_SAFER",
    )
    prof.pop("photometric", None)
    tmp = out.with_suffix(".part.tif")
    with rasterio.open(tmp, "w", **prof) as o:
        for r0 in range(0, H, rows):
            h = min(rows, H - r0)
            w = Window(0, r0, W, h)
            t = window_transform(w, T)
            x0, y1 = t * (0, 0)
            x1, y0 = t * (W, h)
            arr = np.zeros((h, W), np.uint8)
            hit = tree.query(box(x0, y0, x1, y1))
            if len(hit):
                # polygons(), not valid_polygons(): rasterizing burns the rings as they are, and
                # make_valid on the clipped sea polygon is too expensive
                parts = polygons(shapely.clip_by_rect(geoms[hit], x0, y0, x1, y1))
                if len(parts):
                    features.rasterize(
                        ((g, 1) for g in parts), out=arr, transform=t, all_touched=False
                    )
            o.write(arr, 1, window=w)
            print(f"  rasterize rows {r0 + h}/{H}", flush=True)
    tmp.rename(out)


def extend_zones(
    zones: Path,
    land_tif: Path,
    out: Path,
    max_dist_m: float,
    water_tif: Path | None = None,
    coast_cells: int = 0,
    clip_to_land: bool = True,
) -> None:
    with rasterio.open(zones) as ds:
        z = ds.read(1)
        prof, cmap, res = ds.profile, ds.colormap(1), ds.res[0]
    with rasterio.open(land_tif) as ls:
        assert ls.transform == prof["transform"] and ls.shape == z.shape, (
            "land raster not on the zone grid"
        )
        land = ls.read(1).astype(bool)
    counts = np.bincount(z.ravel(), minlength=256)
    assert counts[[c for c in range(256) if c not in (*ZONES, NODATA)]].sum() == 0, (
        "unexpected zone values"
    )
    print(
        "zone raster cells: " + ", ".join(f"{ZONES[c]} {counts[c]:,}" for c in ZONES),
        flush=True,
    )

    # The coastal band (mixed land/sea pixels) loses its class, so the fill below takes it from the
    # land behind it. The sea is the water body that reaches the raster edge, and the largest one.
    band, coast_before = None, None
    if coast_cells > 0 and water_tif is not None:
        with rasterio.open(water_tif) as ws:
            assert ws.transform == prof["transform"] and ws.shape == z.shape, (
                "water raster not on the zone grid"
            )
            water = ws.read(1).astype(bool)
        lab, nlab = ndimage.label(water)
        del water
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        keep = np.zeros(
            nlab + 1, bool
        )  # a lookup, not np.isin, which would build a temporary as big as lab
        keep[[int(v) for v in edge if v]] = True
        keep[int(sizes.argmax())] = True
        sea = keep[lab]
        del lab
        band = land & ndimage.binary_dilation(
            sea, structure=np.ones((3, 3), bool), iterations=coast_cells
        )
        del sea
        coast_before = z[band]
        z[band] = NODATA
        print(
            f"coast band of {coast_cells} cells: {band.sum():,} land cells reset, of which "
            f"{int(np.isin(coast_before, list(ZONES)).sum()):,} had a zone",
            flush=True,
        )

    valid = z != NODATA
    need_all = land & ~valid
    print(
        f"land cells: {land.sum():,}; with a zone {(land & valid).sum():,}, without {need_all.sum():,}; "
        f"zone cells outside the land (clipped) {(~land & valid).sum():,}",
        flush=True,
    )

    # clip_to_land=False keeps the zones as they are beyond the coast, for the pipeline that smooths
    # the zone boundaries first and only then cuts them with the land mask
    ext = np.where(land, z, NODATA).astype(np.uint8) if clip_to_land else z.copy()
    del valid
    max_cells = max_dist_m / res
    halo = (
        int(np.ceil(max_cells)) + 1
    )  # rows beyond the strip that can hold a source within max_cells
    near_counts, fallback = np.zeros(256, np.int64), 0
    n = z.shape[0]
    for r0 in range(0, n, STRIP):
        r1 = min(n, r0 + STRIP)
        need = need_all[r0:r1]
        if not need.any():
            continue
        a, b = max(0, r0 - halo), min(n, r1 + halo)
        sub = z[a:b]
        inv = sub == NODATA
        if inv.all():
            ext[r0:r1][need] = 1
            fallback += int(need.sum())
            continue
        dist, (iy, ix) = ndimage.distance_transform_edt(inv, return_indices=True)
        k = slice(r0 - a, r1 - a)
        near = dist[k] <= max_cells
        v = np.where(near, sub[iy[k], ix[k]], 1).astype(np.uint8)
        ext[r0:r1][need] = v[need]
        near_counts += np.bincount(v[need & near], minlength=256)
        fallback += int((need & ~near).sum())
        print(f"  fill rows {r1}/{n}", flush=True)
    print(
        f"filled from the nearest zone cell within {max_dist_m:g} m: "
        + ", ".join(f"{ZONES[c]} {near_counts[c]:,}" for c in ZONES)
        + f"; no zone cell within {max_dist_m:g} m -> lavland: {fallback:,}",
        flush=True,
    )
    counts = np.bincount(ext.ravel(), minlength=256)
    print(
        "extended raster cells: "
        + ", ".join(f"{ZONES[c]} {counts[c]:,}" for c in ZONES),
        flush=True,
    )
    if band is not None:
        after = ext[band]
        km2 = res * res / 1e6
        had = (
            coast_before != NODATA
        )  # the rest had no zone and would have been filled anyway
        ch = (coast_before != after) & had
        print(
            f"coast band: {int(ch.sum()):,} of the {int(had.sum()):,} cells that had a zone changed class "
            f"({ch.sum() * km2:,.1f} km²); {int((~had).sum()):,} had none and were filled",
            flush=True,
        )
        for o in ZONES:
            for g in ZONES:
                n = int(((coast_before == o) & (after == g)).sum()) if o != g else 0
                if n:
                    print(
                        f"    {ZONES[o]} -> {ZONES[g]}: {n:,} cells, {n * km2:,.1f} km²",
                        flush=True,
                    )

    prof.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=NODATA,
        compress="zstd",
        predictor=2,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        BIGTIFF="IF_SAFER",
        num_threads="all_cpus",
    )
    tmp = out.with_suffix(".part.tif")
    with rasterio.open(tmp, "w", **prof) as o:
        o.write(ext, 1)
        o.write_colormap(1, cmap)
        o.set_band_description(1, "class")
        o.update_tags(
            zones=zones.name, land_mask_raster=land_tif.name, max_dist_m=max_dist_m
        )
        o.build_overviews([2, 4, 8, 16, 32, 64], Resampling.nearest)
    tmp.rename(out)


# ---------------------------------------------------------------- vector: per tile, then dissolve

_DS = None


def _init(path: str) -> None:
    global _DS
    _DS = rasterio.open(path)


def process_row_unclipped(r0, h, tile, bbox):
    """Raw zone polygons of one tile row, no land clip: the coverage to smooth before the coast exists."""
    ds = _DS
    inner = {c: [] for c in ZONES}
    edge = {c: [] for c in ZONES}
    st = dict(
        land_m2=0.0, gap_m2=0.0, uncovered=0, overlap_m2=0.0, tiles=0, land_parts=0
    )
    for c0 in range(0, ds.width, tile):
        w = Window(c0, r0, min(tile, ds.width - c0), h)
        t = ds.window_transform(w)
        tx0, ty1 = t * (0, 0)
        tx1, ty0 = t * (w.width, w.height)
        if bbox is not None and not box(tx0, ty0, tx1, ty1).intersects(bbox):
            continue
        arr = ds.read(1, window=w)
        m = arr != NODATA
        if not m.any():
            continue
        st["tiles"] += 1
        for s, v in features.shapes(arr, mask=m, transform=t, connectivity=4):
            g = shapely.geometry.shape(s)
            b = g.bounds
            interior = (b[0] > tx0) and (b[1] > ty0) and (b[2] < tx1) and (b[3] < ty1)
            (inner if interior else edge)[int(v)].append(g)
            st["land_m2"] += g.area
    return r0, inner, edge, st


def process_row(job):
    """All tiles of one tile row: class pieces within the land, split into tile-interior and tile-edge.

    With parts=None the land clip is skipped and the raw zone polygons are returned, for the pipeline
    that smooths the zone boundaries before the coast is introduced.
    """
    r0, h, parts, tile, bbox = job
    if parts is None:
        return process_row_unclipped(r0, h, tile, bbox)
    ds = _DS
    tree = shapely.STRtree(parts)
    inner = {c: [] for c in ZONES}
    edge = {c: [] for c in ZONES}
    st = dict(
        land_m2=0.0, gap_m2=0.0, uncovered=0, overlap_m2=0.0, tiles=0, land_parts=0
    )
    for c0 in range(0, ds.width, tile):
        w = Window(c0, r0, min(tile, ds.width - c0), h)
        t = ds.window_transform(w)
        tx0, ty1 = t * (0, 0)
        tx1, ty0 = t * (w.width, w.height)
        tb = box(tx0, ty0, tx1, ty1)
        if bbox is not None and not tb.intersects(bbox):
            continue
        hit = tree.query(tb)
        if len(hit) == 0:
            continue
        L = valid_polygons(shapely.clip_by_rect(parts[hit], tx0, ty0, tx1, ty1))
        if len(L) == 0:
            continue
        st["tiles"] += 1
        st["land_parts"] += len(L)
        la = shapely.area(L)
        covered = np.zeros(len(L))
        arr = ds.read(1, window=w)
        by_class = {c: [] for c in ZONES}
        for s, v in features.shapes(
            arr, mask=arr != NODATA, transform=t, connectivity=4
        ):
            by_class[int(v)].append(shapely.geometry.shape(s))
        cg = {}
        for c, ps in by_class.items():
            if not ps:
                continue
            g = shapely.multipolygons(objs(ps))
            if not shapely.is_valid(g):
                g = shapely.multipolygons(valid_polygons(shapely.make_valid(g)))
            shapely.prepare(g)
            cov = shapely.covers(g, L)
            part = shapely.intersects(g, L) & ~cov
            inter = intersection(L[part], g)
            covered[cov] += la[cov]
            covered[part] += shapely.area(inter)
            pcs = np.concatenate([L[cov], valid_polygons(inter)])
            b = shapely.bounds(pcs).reshape(-1, 4)
            interior = (
                (b[:, 0] > tx0) & (b[:, 1] > ty0) & (b[:, 2] < tx1) & (b[:, 3] < ty1)
            )
            inner[c].extend(pcs[interior])
            edge[c].extend(pcs[~interior])
            cg[c] = g
        ks = list(cg)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                st["overlap_m2"] += shapely.area(intersection(cg[ks[i]], cg[ks[j]]))
        st["land_m2"] += la.sum()
        st["gap_m2"] += np.clip(la - covered, 0, None).sum()
        st["uncovered"] += int((covered <= 0).sum())
    return r0, inner, edge, st


def dissolve(job):
    c, inner, edge = job
    u = polygons(shapely.union_all(objs(edge))) if edge else np.empty(0, dtype=object)
    return c, np.concatenate([objs(inner), u])


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--zones", type=Path, required=True)
    ap.add_argument("--land-mask", type=Path, required=True)
    ap.add_argument("--land-layer", default="land_mask")
    ap.add_argument(
        "--water-mask",
        type=Path,
        default=None,
        help="water mask; default: the land mask's name with land-mask -> water-mask",
    )
    ap.add_argument("--water-layer", default="water_mask")
    ap.add_argument(
        "--coast-erode-cells",
        type=int,
        default=2,
        help="land cells this close to the sea take the class of the land behind them; 0 = off",
    )
    ap.add_argument(
        "--no-clip",
        action="store_true",
        help="stop after vectorizing: write the zone coverage without cutting it with the land "
        "mask, so the zone boundaries can be smoothed before the coast is introduced",
    )
    ap.add_argument(
        "--land-tag",
        default="land-mask-v2",
        help="short name of the land mask, in the output names",
    )
    ap.add_argument(
        "--zones-tag",
        default="v14-smooth",
        help="short name of the zone raster, in the output names",
    )
    ap.add_argument("--max-dist-m", type=float, default=500.0)
    ap.add_argument("--tile-km", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
        help="only tiles touching this box; outputs stay in the work dir (test run)",
    )
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--redo", action="store_true", help="rebuild the cached rasters in the work dir"
    )
    a = ap.parse_args()
    t0 = time.time()
    a.work_dir.mkdir(parents=True, exist_ok=True)
    date = dt.date.today().strftime("%Y%m%d")

    # 1-3. rasters (cached in the work dir)
    land_tif = a.work_dir / f"{a.land_tag}_50m_all-touched.tif"
    if a.redo or not land_tif.exists():
        rasterize_mask(a.land_mask, a.land_layer, a.zones, land_tif)
    # the coast fix gets its own tag, so a run with it never overwrites a run without it
    tag, water_tif = a.land_tag, None
    if a.coast_erode_cells > 0:
        with rasterio.open(a.zones) as ds:
            cell = ds.res[0]
        tag = f"{a.land_tag}-coastfix{int(a.coast_erode_cells * cell)}m"
        if a.water_mask is None:
            a.water_mask = a.land_mask.parent / a.land_mask.name.replace(
                "land-mask", "water-mask"
            )
        assert a.water_mask.exists(), f"water mask not found: {a.water_mask}"
        # centre-in-water cells (no -at): with the land mask rasterized all_touched, this keeps the
        # band at the width asked for instead of one cell more
        water_tif = a.work_dir / f"{a.water_mask.stem}_50m.tif"
        if a.redo or not water_tif.exists():
            rasterize_strips(a.water_mask, a.water_layer, a.zones, water_tif)
    if a.no_clip:
        tag = f"{tag}-unclipped"
    ext_name = f"{a.zones.stem}_{tag}.tif"
    ext_tif = a.work_dir / ext_name
    if a.redo or not ext_tif.exists():
        extend_zones(
            a.zones,
            land_tif,
            ext_tif,
            a.max_dist_m,
            water_tif,
            a.coast_erode_cells,
            clip_to_land=not a.no_clip,
        )
    if a.bbox is None and not a.no_clip:
        shutil.copyfile(ext_tif, a.zones.parent / ext_name)
        if a.zones.with_suffix(".qml").exists():
            shutil.copyfile(
                a.zones.with_suffix(".qml"),
                a.zones.parent / Path(ext_name).with_suffix(".qml"),
            )
        print(f"wrote {a.zones.parent / ext_name}", flush=True)
    print(f"[{time.time() - t0:,.0f} s] rasters ready", flush=True)

    # 4. land polygons, cut into tile rows; tiles processed in parallel
    bbox = box(*a.bbox) if a.bbox else None
    if (
        a.no_clip
    ):  # the land mask is not needed at all: the coast enters later, at the clip step
        land, ltree, land_total = np.empty(0, dtype=object), None, 0.0
    else:
        land = gpd.read_file(
            a.land_mask, layer=a.land_layer, columns=[], engine="pyogrio"
        ).geometry.to_numpy()
        land_total = (
            shapely.area(land).sum()
            if bbox is None
            else shapely.area(valid_polygons(shapely.clip_by_rect(land, *a.bbox))).sum()
        )
        ltree = shapely.STRtree(land)
    with rasterio.open(ext_tif) as ds:
        W, H, T, res = ds.width, ds.height, ds.transform, ds.res[0]
    tile = int(round(a.tile_km * 1000 / res))
    print(
        f"[{time.time() - t0:,.0f} s] {len(land):,} land polygons, {land_total / 1e6:,.2f} km²; "
        f"tiles of {tile} cells",
        flush=True,
    )

    def jobs():
        for r0 in range(0, H, tile):
            h = min(tile, H - r0)
            x0, y1 = T * (0, r0)
            x1, y0 = T * (W, r0 + h)
            rb = box(x0, y0, x1, y1)
            if bbox is not None and not rb.intersects(bbox):
                continue
            if (
                a.no_clip
            ):  # no land parts to hand over: the tiles carry the zones as they are
                yield r0, h, None, tile, bbox
                continue
            hit = ltree.query(rb)
            if len(hit) == 0:
                continue
            parts = valid_polygons(shapely.clip_by_rect(land[hit], x0, y0, x1, y1))
            if len(parts):
                yield r0, h, parts, tile, bbox

    inner = {c: [] for c in ZONES}
    edge = {c: [] for c in ZONES}
    st = dict(
        land_m2=0.0, gap_m2=0.0, uncovered=0, overlap_m2=0.0, tiles=0, land_parts=0
    )
    # spawn, not fork: the parent has GDAL threads by now, and a forked child can inherit one of
    # their locks held and hang on its first GDAL call
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init, initargs=(str(ext_tif),)) as pool:
        for i, (r0, inn, edg, s) in enumerate(
            pool.imap_unordered(process_row, jobs()), 1
        ):
            for c in ZONES:
                inner[c].extend(inn[c])
                edge[c].extend(edg[c])
            for k in st:
                st[k] += s[k]
            print(
                f"  [{time.time() - t0:,.0f} s] tile row at raster row {r0} done ({i} rows, {st['tiles']:,} tiles)",
                flush=True,
            )
    print(
        f"[{time.time() - t0:,.0f} s] tiles: {st['tiles']:,}, land parts {st['land_parts']:,}; "
        f"land area in tiles {st['land_m2'] / 1e6:,.2f} km²; uncovered land {st['gap_m2']:,.1f} m² "
        f"({st['uncovered']:,} land parts without any zone); class overlap {st['overlap_m2']:,.3f} m²",
        flush=True,
    )

    # 5-6. dissolve across tiles, explode, write one GeoPackage per zone
    written, total = [], 0.0
    # One class at a time, in this process, to limit memory. is_valid runs only on a --bbox test: on
    # the national layers it needs too much memory.
    for c in ZONES:
        c, polys = dissolve((c, inner[c], edge[c]))
        inner[c] = edge[c] = None
        zone = ZONES[c]
        area = shapely.area(polys)
        order = np.argsort(-area)
        polys, area = polys[order], area[order]
        nbad = (
            f"{int((~shapely.is_valid(polys)).sum())}"
            if bbox is not None
            else "not checked"
        )
        gdf = gpd.GeoDataFrame(
            {
                "class": np.full(len(polys), c, np.int16),
                "zone": zone,
                "area_m2": np.round(area, 2),
            },
            geometry=polys,
            crs=CRS,
        )
        name = (
            f"aoi-{zone}_fjell-lavland-{a.zones_tag}_{tag}_25833_{date}"
            + ("_test" if bbox else "")
            + ".gpkg"
        )
        local = a.work_dir / name
        local.unlink(missing_ok=True)
        gdf.to_file(local, layer=zone, driver="GPKG", engine="pyogrio")
        if bbox is None and a.out_dir.resolve() != a.work_dir.resolve():
            shutil.copyfile(local, a.out_dir / name)
        written.append(a.out_dir / name if bbox is None else local)
        total += area.sum()
        print(
            f"[{time.time() - t0:,.0f} s] {zone}: {len(polys):,} polygons, {area.sum() / 1e6:,.2f} km², "
            f"invalid {nbad}; wrote {written[-1]}",
            flush=True,
        )
    # with --bbox the tiles reach beyond the box, so compare with the land in the processed tiles
    ref = st["land_m2"]
    d = total - ref
    print(
        f"zones total {total / 1e6:,.4f} km² vs land in the tiles {ref / 1e6:,.4f} km² "
        f"(land mask {land_total / 1e6:,.4f} km²{' in the box' if bbox else ''}): "
        f"difference {d:,.1f} m² ({100 * d / ref:+.5f} %)",
        flush=True,
    )
    print(f"[{time.time() - t0:,.0f} s] done", flush=True)


if __name__ == "__main__":
    main()
