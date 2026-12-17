"""Notches of the zone clip filled from the neighbouring piece, read-only on the GeoPackage.

The zone clip leaves notches between the 50 m staircase of the map and the smooth zone edge. The adjacent map polygon
is extended into each notch of at most one 50 m cell (NOTCH_MAX m2); larger holes stay empty.

Notches = (coarse other zone - smooth other zone) on the land mask, dissolved. Each notch is cut on the 1 km delivery
grid, the SSB 5 km tiles and the fylke layer, as the pieces are; every sub-part goes to the piece with the same
rute_fkid, tile_id and fylkesnummer that shares the longest edge with it (at least MIN_EDGE m). A sub-part that
overlaps a piece or has no such neighbour is left, as are the sub-parts of a piece that would not stay one valid
polygon. Output: one row per changed piece, with the columns of zone_clip.py parts, so zone_clip.py apply / check
apply and check it.

    python scripts/delivery/fill_notches.py --gpkg MAP_zoneclip.gpkg --smooth OTHER_SMOOTH.gpkg \
        --coarse OTHER_COARSE.gpkg --land-mask LAND.gpkg --grid NO_1km.gpkg --tiles SSB_5km.gpkg \
        --fylker FYLKER_5km.gpkg --out FILL.parquet [--workers 16] [--bbox X0 Y0 X1 Y1]
    python scripts/delivery/zone_clip.py apply --src MAP_zoneclip.gpkg --clip FILL.parquet --out MAP_zonemask.gpkg
    python scripts/delivery/zone_clip.py check --src MAP_zoneclip.gpkg --patched MAP_zonemask.gpkg \
        --clip FILL.parquet --zone OTHER_SMOOTH.gpkg

OTHER_SMOOTH / OTHER_COARSE = zones/<other zone>_{smooth,coarse}.gpkg (the fjell map takes the lavland zone, the
lavland map the fjell zone).
"""

import os
import sqlite3
import sys
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from loguru import logger

MAXV = 2000
NOTCH_MAX = 2500.0  # m2, one 50 m cell
MIN_PART = 0.01  # m2, sub-parts below are numerical slivers
MIN_EDGE = 1.0  # m of shared edge
TOL = 0.01  # m
OUT_COLS = ["fid", "part", "wkb", "part_area_m2", "part_on_land_m2", "dropped_m2", "nk_fid", "old_area_m2"]

SETS = {}
GPKG = None
SUBS = None


def log(msg):
    logger.info(msg)


def wkb(b):
    env = (b[3] >> 1) & 7
    return bytes(b[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env] :])


def polygonal(g):
    if g is None or g.is_empty:
        return None
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    parts = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else None


def split(g, bounds, out):
    if shapely.get_num_coordinates(g) <= MAXV or max(bounds[2] - bounds[0], bounds[3] - bounds[1]) <= 50:
        out.append(g)
        return
    x0, y0, x1, y1 = bounds
    xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
    for b in ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)):
        c = shapely.clip_by_rect(g, *b)
        if not c.is_valid:
            c = shapely.make_valid(c)
        c = polygonal(c)
        if c is not None:
            split(c, b, out)


def pieces(path):
    out = []
    for x in pyogrio.read_dataframe(path, columns=[]).geometry.values:
        split(x, x.bounds, out)
    p = np.array(out, dtype=object)
    return p, shapely.STRtree(p)


def gap_parts(i):
    """Coarse-other piece i minus the smooth other zone, on land."""
    A, (B, BT), (L, LT) = SETS["gap"]
    g = A[i]
    bi = BT.query(g, predicate="intersects")
    d = shapely.difference(g, shapely.union_all(B[bi])) if len(bi) else g
    if not d.is_empty:
        li = LT.query(d, predicate="intersects")
        d = shapely.intersection(d, shapely.union_all(L[li])) if len(li) else shapely.Polygon()
    d = polygonal(shapely.make_valid(d)) if not d.is_valid else polygonal(d)
    return [] if d is None else [p for p in shapely.get_parts(d) if p.geom_type == "Polygon" and p.area > 0]


def gap_work(ab):
    return [p for i in range(*ab) for p in gap_parts(i)]


def cut_on(geoms, keys, layer, key_col):
    """Cut geometries on a layer's polygons; returns parts, their old keys and the layer key."""
    tree = shapely.STRtree(layer.geometry.values)
    gi, li = tree.query(geoms, predicate="intersects")
    inter = shapely.intersection(geoms[gi], layer.geometry.values[li])
    out_g, out_k, out_v = [], [], []
    for g, k, v in zip(inter, [keys[i] for i in gi], layer[key_col].values[li]):
        g = polygonal(g if g.is_valid else shapely.make_valid(g))
        if g is None:
            continue
        for p in shapely.get_parts(g):
            if p.geom_type == "Polygon" and p.area >= MIN_PART:
                out_g.append(p)
                out_k.append(k + (v,))
                out_v.append(v)
    return np.array(out_g, dtype=object), out_k


def assign(ab):
    """Neighbour fid (or a reason) for the sub-parts a..b."""
    a, b = ab
    con = sqlite3.connect(f"file:{GPKG}?mode=ro&immutable=1", uri=True)
    g = SUBS["geom"][a:b]
    keys = SUBS["keys"][a:b]
    cand = []
    for x in g:
        x0, y0, x1, y1 = x.bounds
        cand.append(
            [
                r[0]
                for r in con.execute(
                    "SELECT id FROM rtree_polygons_geom WHERE maxx >= ? AND minx <= ? AND maxy >= ? AND miny <= ?",
                    (x0 - TOL, x1 + TOL, y0 - TOL, y1 + TOL),
                )
            ]
        )
    fids = sorted({f for c in cand for f in c})
    rows = {}
    for s in range(0, len(fids), 5000):
        ids = ",".join(map(str, fids[s : s + 5000]))
        for fid, cell, tile, fy, blob in con.execute(
            f"SELECT fid, rute_fkid, tile_id, fylkesnummer, geom FROM polygons WHERE fid IN ({ids})"
        ):
            rows[fid] = ((cell, tile, fy), shapely.from_wkb(wkb(blob)))
    out = []
    for x, k, c in zip(g, keys, cand):
        xb = shapely.buffer(x, TOL)
        best, best_len, overlap = None, 0.0, False
        for f in c:
            key, pg = rows[f]
            if shapely.area(shapely.intersection(x, pg)) > MIN_PART:
                overlap = True
                break
            if key != k[1:]:
                continue
            ln = shapely.length(shapely.intersection(shapely.boundary(pg), xb))
            if ln > best_len:
                best, best_len = f, ln
        if overlap:
            out.append((-2, 0.0))
        elif best is None or best_len < MIN_EDGE:
            out.append((-1, best_len))
        else:
            out.append((best, best_len))
    return a, out


def merge(job):
    """New geometry of each piece: piece + its sub-parts; None where it would not stay one valid polygon."""
    fid, old, parts = job
    u = shapely.union_all([old, *parts])
    if not u.is_valid or u.geom_type != "Polygon":
        return fid, None
    return fid, u


def main(a):
    global GPKG, SUBS
    GPKG = a.gpkg

    S, C, L = pieces(a.smooth), pieces(a.coarse), pieces(a.land)
    if a.bbox:
        c = shapely.intersection(C[0], shapely.box(*a.bbox))
        c = np.array([x for x in c if not x.is_empty], dtype=object)
        C = (c, shapely.STRtree(c))
    SETS["gap"] = (C[0], S, L)
    jobs = [(s, min(s + 200, len(C[0]))) for s in range(0, len(C[0]), 200)]
    parts = []
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as ex:
        for ps in ex.map(gap_work, jobs):
            parts += ps
    gap = shapely.get_parts(shapely.union_all(np.array(parts, dtype=object)))
    ar = shapely.area(gap)
    notches = gap[ar <= NOTCH_MAX]
    log(
        f"gap: {len(gap)} parts, {ar.sum() / 1e6:.3f} km2; notches (<= {NOTCH_MAX:g} m2): {len(notches)}, "
        f"{shapely.area(notches).sum() / 1e6:.3f} km2; left as holes: {(ar > NOTCH_MAX).sum()} parts, "
        f"{ar[ar > NOTCH_MAX].sum() / 1e6:.3f} km2"
    )
    if not len(notches):
        pd.DataFrame(
            {
                c: pd.Series(dtype=t)
                for c, t in zip(
                    OUT_COLS, ("int64", "int64", "object", "float64", "float64", "float64", "object", "float64")
                )
            }
        ).to_parquet(a.out, index=False)
        log(f"wrote {a.out}: no notches, no piece changes")
        return

    b = tuple(shapely.total_bounds(notches))
    grid = pyogrio.read_dataframe(
        a.grid,
        columns=["CellCode"],
        bbox=tuple(gpd.GeoSeries([shapely.segmentize(shapely.box(*b), 10000)], crs=25833).to_crs(3035).total_bounds),
    ).to_crs(25833)
    tiles = pyogrio.read_dataframe(a.tiles, columns=["ssbid5000m"], bbox=b)
    fylker = pyogrio.read_dataframe(a.fylker, columns=["fylkesnummer"], bbox=b)
    g1, k1 = cut_on(notches, [(i,) for i in range(len(notches))], grid, "CellCode")
    g2, k2 = cut_on(g1, k1, tiles, "ssbid5000m")
    g3, k3 = cut_on(g2, k2, fylker, "fylkesnummer")
    log(
        f"sub-parts on grid / tiles / fylker: {len(g3)} ({shapely.area(g3).sum() / 1e6:.3f} km2; notch area outside "
        f"the fylke layer or in slivers: {(shapely.area(notches).sum() - shapely.area(g3).sum()) / 1e4:.2f} ha)"
    )
    order = np.lexsort((shapely.get_y(shapely.centroid(g3)), shapely.get_x(shapely.centroid(g3))))
    SUBS = {"geom": g3[order], "keys": [k3[i] for i in order]}

    res = [None] * len(g3)
    jobs = [(s, min(s + 2000, len(g3))) for s in range(0, len(g3), 2000)]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as ex:
        for i, (s, o) in enumerate(ex.map(assign, jobs)):
            res[s : s + len(o)] = o
            if i % 50 == 0:
                log(f"  assign {i + 1}/{len(jobs)}")
    nb = np.array([r[0] for r in res])
    sa = shapely.area(SUBS["geom"])
    log(
        f"assigned {(nb > 0).sum()} sub-parts ({sa[nb > 0].sum() / 1e6:.3f} km2); no neighbour in the same cell/tile/"
        f"fylke: {(nb == -1).sum()} ({sa[nb == -1].sum() / 1e4:.2f} ha); overlapping a piece: {(nb == -2).sum()} "
        f"({sa[nb == -2].sum() / 1e4:.2f} ha)"
    )

    by = pd.Series(SUBS["geom"][nb > 0]).groupby(nb[nb > 0]).apply(list)
    con = sqlite3.connect(f"file:{GPKG}?mode=ro&immutable=1", uri=True)
    old = {}
    fl = list(by.index)
    for s in range(0, len(fl), 50000):
        ids = ",".join(map(str, fl[s : s + 50000]))
        for fid, nk, blob in con.execute(f"SELECT fid, nk_fid, geom FROM polygons WHERE fid IN ({ids})"):
            old[fid] = (nk, shapely.from_wkb(wkb(blob)))
    fd = os.open(GPKG, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    jobs = [(int(f), old[f][1], ps) for f, ps in by.items()]
    out, bad = [], 0
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as ex:
        for fid, u in ex.map(merge, jobs, chunksize=500):
            if u is None:
                bad += 1
                continue
            o = old[fid][1]
            out.append((fid, 0, shapely.to_wkb(u, byte_order=1), u.area, u.area, 0.0, old[fid][0], o.area))
    d = pd.DataFrame(out, columns=OUT_COLS)
    d.to_parquet(a.out, index=False)
    log(
        f"wrote {a.out}: {len(d)} pieces grow by {(d.part_area_m2 - d.old_area_m2).sum() / 1e6:.3f} km2; {bad} pieces "
        f"left as they were (union not one valid polygon)"
    )


@click.command()
@click.option(
    "--gpkg",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="The zone-clipped delivery GeoPackage (zone_clip.py apply).",
)
@click.option(
    "--smooth",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="The other domain's smooth zone (...-vw50m-chaikin2-mmu5ha).",
)
@click.option(
    "--coarse",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="The other domain's coarse zone (...-unclipped, 50 m cells).",
)
@click.option(
    "--land-mask",
    "land",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Land mask (FKB fullres v3 in the deliveries).",
)
@click.option(
    "--grid",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="EEA 1 km grid (EPSG:3035, CellCode), the run's --delivery-tiles.",
)
@click.option(
    "--tiles",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="SSB 5 km tiles (ssbid5000m), the run's --tiles.",
)
@click.option(
    "--fylker",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Fylker cut on the 5 km grid (fylkesnummer), the run's --region-layer.",
)
@click.option("--out", required=True, type=click.Path(dir_okay=False), help="Output parquet of changed pieces.")
@click.option("--workers", default=16, show_default=True)
@click.option("--bbox", type=float, nargs=4, default=None, help="Test: only the notches in this box (X0 Y0 X1 Y1).")
def cli(**kw):
    """Fill the zone clip's notches from the neighbouring piece."""
    logger.remove()
    logger.add(sys.stderr, format="{time:YYYY-MM-DD HH:mm:ss} {message}")
    main(Namespace(**kw))


if __name__ == "__main__":
    cli()
