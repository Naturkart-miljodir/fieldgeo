"""Remove the sea water rows from a delivery GeoPackage.

The delivery AOIs are 50 m cells, so along the coast they reach into the sea, where grunnkart's hav (1200) burns as
NA-F vann. Three steps, read-only on the source:

    python scripts/delivery/remove_sea.py rows --gpkg MAP.gpkg --land-mask LAND.gpkg --out SEA_ROWS.parquet
    python scripts/delivery/remove_sea.py patch --src MAP.gpkg --sea SEA_ROWS.parquet --out MAP_nosea.gpkg
    python scripts/delivery/remove_sea.py check --src MAP.gpkg --patched MAP_nosea.gpkg --sea SEA_ROWS.parquet

rows: the share of every NA-F row outside the land mask. The land mask is cut by a quadtree into disjoint pieces of
at most MAXV vertices, so a row's area on land is the sum of its intersections with the pieces it meets.

patch: a copy without the NA-F rows with more than --max-share of their area outside the land mask; everything else
stays byte-identical (the rows are deleted by fid in SQLite). Write to a local disk (SQLite does not work on a
network share).

check: every source row must be in the patch byte for byte, except the removed rows, which must be absent; the patch
has no other rows. GDAL must open the patch with the expected feature count; the removed area per grunnkart code is
printed.
"""

import os
import shutil
import sqlite3
import sys
import time
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import click
import numpy as np
import pandas as pd
import pyogrio
import shapely
from loguru import logger

MAXV = 2000  # vertices per land piece
MINSIDE = 50.0  # m, quadtree cells are not split below this side
CHUNK = 20000  # rows per task

PIECES = None
TREE = None
ROWS = None


def log(msg):
    logger.info(msg)


def wkb(b):
    """GeoPackage geometry blob -> WKB (skip the header and its envelope)."""
    env = (b[3] >> 1) & 7
    return bytes(b[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[env] :])


def polygonal(g):
    """Polygonal part of a geometry (or None)."""
    if g is None or g.is_empty:
        return None
    if g.geom_type in ("Polygon", "MultiPolygon"):
        return g
    parts = [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(parts) if parts else None


def split(g, bounds, out):
    """Quadtree split of a land polygon into pieces of at most MAXV vertices."""
    if shapely.get_num_coordinates(g) <= MAXV or max(bounds[2] - bounds[0], bounds[3] - bounds[1]) <= MINSIDE:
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


def work(ab):
    a, b = ab
    geoms = ROWS[a:b]
    gi, pi = TREE.query(geoms, predicate="intersects")
    inter = shapely.intersection(geoms[gi], PIECES[pi])
    bad = ~shapely.is_valid(inter)
    if bad.any():
        inter[bad] = shapely.make_valid(inter[bad])
    on = np.bincount(gi, weights=shapely.area(inter), minlength=b - a)
    return a, on


def rows_main(args):
    global PIECES, TREE, ROWS
    con = sqlite3.connect(f"file:{args.gpkg}?mode=ro&immutable=1", uri=True)
    fd = os.open(args.gpkg, os.O_RDONLY)
    cols = [
        "fid",
        "nk_fid",
        "nk_fragment_fid",
        "metode_klassifisering",
        "grunnkart_kode",
        "fylkesnummer",
        "rute_fkid",
        "area_m2",
    ]
    q = "SELECT " + ", ".join(f'"{c}"' for c in cols) + ", geom FROM polygons WHERE nin_kode_fkid = 'NA-F'"
    d = pd.DataFrame(con.execute(q).fetchall(), columns=[*cols, "geom"])
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    ROWS = shapely.from_wkb([wkb(b) for b in d.pop("geom")])
    log(f"{len(d)} NA-F rows, {d.area_m2.sum() / 1e6:.3f} km2")

    land = pyogrio.read_dataframe(args.land, columns=[])
    lg = land.geometry.values
    log(
        f"land mask: {len(lg)} polygons, {shapely.get_num_coordinates(lg).sum()} vertices, "
        f"{shapely.area(lg).sum() / 1e6:.3f} km2"
    )
    pieces = []
    for g in lg:
        split(g, g.bounds, pieces)
    PIECES = np.array(pieces, dtype=object)
    a_land, a_pieces = shapely.area(lg).sum(), shapely.area(PIECES).sum()
    log(
        f"land pieces: {len(PIECES)}, max {shapely.get_num_coordinates(PIECES).max()} vertices, "
        f"area {a_pieces / 1e6:.3f} km2 (land - pieces = {a_land - a_pieces:.1f} m2)"
    )
    TREE = shapely.STRtree(PIECES)

    on = np.zeros(len(d))
    jobs = [(a, min(a + CHUNK, len(d))) for a in range(0, len(d), CHUNK)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as ex:
        for i, (a, r) in enumerate(ex.map(work, jobs)):
            on[a : a + len(r)] = r
            if i % 20 == 0:
                log(f"  {i + 1}/{len(jobs)} chunks")
    d["geom_area_m2"] = shapely.area(ROWS)
    d["on_land_m2"] = on
    d["outside_m2"] = d.geom_area_m2 - d.on_land_m2
    d["outside_share"] = d.outside_m2 / d.geom_area_m2
    d.to_parquet(args.out, index=False)
    log(
        f"wrote {args.out}: outside the land mask {d.outside_m2.sum() / 1e6:.3f} km2; rows > 50 % outside "
        f"{(d.outside_share > 0.5).sum()} ({d.loc[d.outside_share > 0.5, 'area_m2'].sum() / 1e6:.3f} km2)"
    )


def dontneed(path):
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def patch_main(args):
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    s = pd.read_parquet(args.sea)
    drop = s[s.outside_share > args.max_share]
    fids = sorted(int(f) for f in drop.fid)
    log(f"{len(fids)} of {len(s)} NA-F rows to remove ({drop.area_m2.sum() / 1e6:.3f} km2)")

    part = args.out.with_name(args.out.stem + ".partial.gpkg")
    if part.exists():
        part.unlink()
    t = time.time()
    shutil.copyfile(args.src, part)
    dontneed(args.src)
    dontneed(part)
    log(f"copied {args.src} -> {part} ({part.stat().st_size / 2**30:.1f} GiB, {time.time() - t:.0f} s)")

    con = sqlite3.connect(part, isolation_level=None)
    con.execute("PRAGMA secure_delete = ON")
    n0 = con.execute("SELECT count(*) FROM polygons").fetchone()[0]
    fc0 = con.execute("SELECT feature_count FROM gpkg_ogr_contents WHERE table_name = 'polygons'").fetchone()[0]
    assert n0 == fc0, (n0, fc0)
    con.execute("CREATE TEMP TABLE del (fid INTEGER PRIMARY KEY)")
    con.executemany("INSERT INTO temp.del VALUES (?)", [(f,) for f in fids])
    m = con.execute(
        "SELECT count(*) FROM polygons WHERE fid IN (SELECT fid FROM temp.del) AND nin_kode_fkid = 'NA-F'"
    ).fetchone()[0]
    assert m == len(fids), f"{m} of {len(fids)} fids are NA-F rows in {part}"
    con.execute("BEGIN")
    cur = con.execute("DELETE FROM polygons WHERE fid IN (SELECT fid FROM temp.del)")
    assert cur.rowcount == len(fids), (cur.rowcount, len(fids))
    ext = con.execute("SELECT min(minx), min(miny), max(maxx), max(maxy) FROM rtree_polygons_geom").fetchone()
    con.execute(
        "UPDATE gpkg_contents SET min_x = ?, min_y = ?, max_x = ?, max_y = ?, "
        "last_change = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE table_name = 'polygons'",
        ext,
    )
    con.execute("COMMIT")
    log(f"deleted {len(fids)} rows; extent {ext}")

    n1 = con.execute("SELECT count(*) FROM polygons").fetchone()[0]
    fc1 = con.execute("SELECT feature_count FROM gpkg_ogr_contents WHERE table_name = 'polygons'").fetchone()[0]
    nr = con.execute("SELECT count(*) FROM rtree_polygons_geom").fetchone()[0]
    left = con.execute("SELECT count(*) FROM polygons WHERE fid IN (SELECT fid FROM temp.del)").fetchone()[0]
    assert n1 == n0 - len(fids) == fc1 == nr and left == 0, (n0, n1, fc1, nr, left)
    qc = con.execute("PRAGMA quick_check").fetchall()
    assert qc == [("ok",)], qc
    con.close()
    dontneed(part)
    os.replace(part, args.out)
    log(f"{args.out}: {n0} -> {n1} rows (feature count and R-tree agree, quick_check ok)")


def table_rows(path):
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(polygons)")]
    return cols, con.execute("SELECT * FROM polygons ORDER BY fid")


def check_main(a):
    s = pd.read_parquet(a.sea)
    drop = s[s.outside_share > a.max_share]
    removed = {int(f) for f in drop.fid}

    c1, r1 = table_rows(a.src)
    c2, r2 = table_rows(a.patched)
    assert c1 == c2, "schemas differ"
    n_src = n_same = n_removed = 0
    nxt = next(r2, None)
    for row in r1:
        n_src += 1
        if row[0] in removed:
            assert nxt is None or nxt[0] != row[0], f"removed fid {row[0]} still in the patch"
            n_removed += 1
            continue
        assert nxt is not None and nxt == row, f"fid {row[0]} differs or is missing"
        n_same += 1
        nxt = next(r2, None)
        if n_src % 5_000_000 == 0:
            log(f"  {n_src} source rows")
    assert nxt is None, f"extra row in the patch: fid {nxt[0]}"
    assert n_removed == len(removed), (n_removed, len(removed))
    for p in (a.src, a.patched):
        fd = os.open(p, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    info = pyogrio.read_info(a.patched, layer="polygons", force_feature_count=True)
    assert info["features"] == n_same, (info["features"], n_same)
    log(
        f"PASS: {n_src} source rows = {n_same} identical rows + {n_removed} removed sea rows; GDAL opens the patch "
        f"with {info['features']} features, CRS {info['crs']}"
    )
    g = drop.assign(kode=drop.grunnkart_kode.fillna("predikert"))
    print(
        g.groupby("kode")
        .agg(
            rows=("fid", "size"),
            km2=("area_m2", lambda x: x.sum() / 1e6),
            outside_km2=("outside_m2", lambda x: x.sum() / 1e6),
        )
        .round(4)
        .to_string()
    )
    kept = s[(s.outside_share <= a.max_share) & (s.outside_m2 > 0.5)]
    print(
        f"removed rows' area inside the land mask: {(drop.area_m2 - drop.outside_m2).sum() / 1e4:.2f} ha; "
        f"kept NA-F rows' area outside it: {kept.outside_m2.sum() / 1e4:.2f} ha in {len(kept)} rows"
    )


@click.group()
def cli():
    """Remove the sea water rows from a delivery GeoPackage."""
    logger.remove()
    logger.add(sys.stderr, format="{time:YYYY-MM-DD HH:mm:ss} {message}")


@cli.command()
@click.option("--gpkg", required=True, type=click.Path(exists=True, dir_okay=False), help="Delivery GeoPackage.")
@click.option(
    "--land-mask",
    "land",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Land mask (deliveries: FKB fullres v3, land-mask-norway_FKB-osm-border-dissolved-fullres_v3).",
)
@click.option("--out", required=True, type=click.Path(dir_okay=False), help="Output parquet, one row per NA-F row.")
@click.option("--workers", default=16, show_default=True)
def rows(**kw):
    """Share of every NA-F row outside the land mask."""
    rows_main(Namespace(**kw))


@cli.command()
@click.option("--src", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--sea", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Output of `rows`."
)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
@click.option("--max-share", default=0.5, show_default=True, help="Remove NA-F rows with more of their area outside.")
def patch(**kw):
    """Copy of SRC without the sea rows."""
    patch_main(Namespace(**kw))


@cli.command()
@click.option("--src", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--patched", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--sea", required=True, type=click.Path(exists=True, dir_okay=False), help="Output of `rows`.")
@click.option("--max-share", default=0.5, show_default=True)
def check(**kw):
    """Check the patch against its source row by row."""
    check_main(Namespace(**kw))


if __name__ == "__main__":
    cli()
