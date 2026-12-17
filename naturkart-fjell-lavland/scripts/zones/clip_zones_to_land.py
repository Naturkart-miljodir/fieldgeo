#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["geopandas", "numpy", "pyogrio", "shapely>=2.1"]
# ///
"""Cut the (already smoothed) zone layers with the FKB land mask.

Step three of: vectorize the zones unclipped -> smooth the zone boundaries -> CLIP HERE -> MMU.
The coastline enters only here, and comes from the land mask alone.

Tiled, because the mainland is one polygon with millions of vertices: the land and the zones are
each cut to a tile row, then to each tile, and only pieces touching a tile edge are dissolved back
across tiles afterwards.
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
from shapely.geometry import box

WORK = Path("/tmp/zones_landmask_aoi")
ZONES = {1: "lavland", 2: "overgangssone", 3: "fjell"}
CRS = "EPSG:25833"
ORIGIN = (
    -100050.0,
    7950150.0,
)  # the zone raster's grid, so tiles line up with cell edges


def objs(seq) -> np.ndarray:
    a = np.empty(len(seq), dtype=object)
    a[:] = list(seq)
    return a


def polygons(g) -> np.ndarray:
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
    except shapely.errors.GEOSException:
        return shapely.intersection(a, b, grid_size=1e-3)


def process_row(job):
    """One tile row: the zones of that row cut to the land, split into tile-interior and tile-edge."""
    y0r, y1r, land_parts, zone_parts, zone_cls, tile_m, x0r, x1r = job
    ltree = shapely.STRtree(land_parts)
    inner = {c: [] for c in ZONES}
    edge = {c: [] for c in ZONES}
    st = dict(land_m2=0.0, zone_m2=0.0, tiles=0)
    x = x0r
    while x < x1r:
        tx0, tx1 = x, min(x + tile_m, x1r)
        x = tx1
        tb = box(tx0, y0r, tx1, y1r)
        hit = ltree.query(tb)
        if len(hit) == 0:
            continue
        L = valid_polygons(shapely.clip_by_rect(land_parts[hit], tx0, y0r, tx1, y1r))
        if len(L) == 0:
            continue
        st["tiles"] += 1
        st["land_m2"] += shapely.area(L).sum()
        for c in ZONES:
            sel = zone_cls == c
            if not sel.any():
                continue
            g = valid_polygons(
                shapely.clip_by_rect(zone_parts[sel], tx0, y0r, tx1, y1r)
            )
            if len(g) == 0:
                continue
            gc = shapely.union_all(g)
            shapely.prepare(gc)
            cov = shapely.covers(gc, L)
            part = shapely.intersects(gc, L) & ~cov
            pcs = np.concatenate([L[cov], valid_polygons(intersection(L[part], gc))])
            if not len(pcs):
                continue
            st["zone_m2"] += shapely.area(pcs).sum()
            b = shapely.bounds(pcs).reshape(-1, 4)
            interior = (
                (b[:, 0] > tx0) & (b[:, 1] > y0r) & (b[:, 2] < tx1) & (b[:, 3] < y1r)
            )
            inner[c].extend(pcs[interior])
            edge[c].extend(pcs[~interior])
    return inner, edge, st


def dissolve(job):
    c, inner, edge = job
    u = polygons(shapely.union_all(objs(edge))) if edge else np.empty(0, dtype=object)
    return c, np.concatenate([objs(inner), u])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stem",
        required=True,
        help="the part of the file name after aoi-<zone>_ and before .gpkg",
    )
    ap.add_argument("--land-mask", type=Path, required=True)
    ap.add_argument("--land-layer", default="land_mask")
    ap.add_argument("--tile-km", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--in-dir", type=Path, default=WORK)
    ap.add_argument("--out-dir", type=Path, default=WORK)
    ap.add_argument("--out-stem", required=True)
    a = ap.parse_args()
    t0 = time.time()

    zp, zc = [], []
    for c, zone in ZONES.items():
        g = gpd.read_file(
            a.in_dir / f"aoi-{zone}_{a.stem}.gpkg",
            layer=zone,
            columns=[],
            engine="pyogrio",
        ).geometry.to_numpy()
        zp.append(g)
        zc.append(np.full(len(g), c, np.int16))
        print(
            f"{zone}: {len(g):,} polygons, {shapely.area(g).sum() / 1e6:,.2f} km²",
            flush=True,
        )
    zp, zc = np.concatenate(zp), np.concatenate(zc)
    land = gpd.read_file(
        a.land_mask, layer=a.land_layer, columns=[], engine="pyogrio"
    ).geometry.to_numpy()
    land_total = shapely.area(land).sum()
    print(
        f"land mask: {len(land):,} polygons, {land_total / 1e6:,.2f} km² [{time.time() - t0:,.0f} s]",
        flush=True,
    )

    ztree, ltree = shapely.STRtree(zp), shapely.STRtree(land)
    x0, y0, x1, y1 = shapely.total_bounds(land)
    tile_m = a.tile_km * 1000
    # rows and tiles aligned to the raster grid, so the cuts fall on cell edges
    # floor, not ceil: the first row edge must lie at or above the northern tip of the land, or the
    # top strip is never visited
    y_start = ORIGIN[1] - np.floor((ORIGIN[1] - y1) / tile_m) * tile_m
    x_start = ORIGIN[0] + np.floor((x0 - ORIGIN[0]) / tile_m) * tile_m

    def jobs():
        y = y_start
        while y > y0:
            yr0, yr1 = max(y - tile_m, y0 - 1), y
            rb = box(x_start, yr0, x1 + 1, yr1)
            lh, zh = ltree.query(rb), ztree.query(rb)
            if len(lh) and len(zh):
                lp = valid_polygons(
                    shapely.clip_by_rect(land[lh], x_start, yr0, x1 + 1, yr1)
                )
                zpar = shapely.clip_by_rect(zp[zh], x_start, yr0, x1 + 1, yr1)
                keep = ~shapely.is_empty(zpar)
                if len(lp) and keep.any():
                    yield (
                        yr0,
                        yr1,
                        lp,
                        zpar[keep],
                        zc[zh][keep],
                        tile_m,
                        x_start,
                        x1 + 1,
                    )
            y -= tile_m

    inner = {c: [] for c in ZONES}
    edge = {c: [] for c in ZONES}
    st = dict(land_m2=0.0, zone_m2=0.0, tiles=0)
    ctx = mp.get_context("spawn")  # fork after GDAL work deadlocks the workers
    with ctx.Pool(a.workers) as pool:
        for n, (inn, edg, s) in enumerate(pool.imap_unordered(process_row, jobs()), 1):
            for c in ZONES:
                inner[c].extend(inn[c])
                edge[c].extend(edg[c])
            for k in st:
                st[k] += s[k]
            print(
                f"  row {n} done, {st['tiles']:,} tiles [{time.time() - t0:,.0f} s]",
                flush=True,
            )
    print(
        f"clipped: land in tiles {st['land_m2'] / 1e6:,.4f} km², zones kept {st['zone_m2'] / 1e6:,.4f} km² "
        f"[{time.time() - t0:,.0f} s]",
        flush=True,
    )

    total = 0.0
    with ctx.Pool(len(ZONES)) as pool:
        for c, polys in pool.imap_unordered(
            dissolve, [(c, inner[c], edge[c]) for c in ZONES]
        ):
            inner[c] = edge[c] = None
            zone = ZONES[c]
            ar = shapely.area(polys)
            order = np.argsort(-ar)
            gdf = gpd.GeoDataFrame(
                {"class": c, "zone": zone, "area_m2": np.round(ar[order], 2)},
                geometry=polys[order],
                crs=CRS,
            )
            name = f"aoi-{zone}_{a.out_stem}.gpkg"
            (a.out_dir / name).unlink(missing_ok=True)
            gdf.to_file(a.out_dir / name, layer=zone, driver="GPKG", engine="pyogrio")
            total += ar.sum()
            print(
                f"    {zone}: {len(gdf):,} polygons, {ar.sum() / 1e6:,.2f} km² -> {name} "
                f"[{time.time() - t0:,.0f} s]",
                flush=True,
            )
    # the reference is what the tiles actually clipped, not the national land mask: on a test extract
    # the zones cover one box while the land mask covers the country
    d = total - st["zone_m2"]
    print(
        f"zones total {total / 1e6:,.4f} km² vs clipped in the tiles {st['zone_m2'] / 1e6:,.4f} km²: "
        f"dissolve changed {d:,.1f} m² ({100 * d / st['zone_m2']:+.5f} %); "
        f"land mask {land_total / 1e6:,.2f} km², land inside the processed tiles "
        f"{st['land_m2'] / 1e6:,.2f} km²",
        flush=True,
    )
    print(f"done [{time.time() - t0:,.0f} s]", flush=True)


if __name__ == "__main__":
    main()
