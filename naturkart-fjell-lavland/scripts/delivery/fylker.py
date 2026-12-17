"""Fylker: the region layer of the postprocess, the per-fylke delivery files and their row-by-row check.

    python scripts/delivery/fylker.py make --kommuner KOMMUNER.gpkg --out fylker.gpkg
    python scripts/delivery/fylker.py split --gpkg MAP.gpkg --out DIR [--column fylkesnummer] [--workers 6]
    python scripts/delivery/fylker.py verify --gpkg MAP.gpkg --fylker DIR --key nk_fragment_fid --column fylkesnummer

make: Kartverket's administrative enheter (layer kommune; sea included) dissolved by the first two digits of
kommunenummer, then cut on the 5 km grid of EPSG:25833, so a tile reads only the pieces around it. Column fylkesnummer
(text, e.g. '03'). This is the postprocess --region-layer: every polygon is cut on the fylke borders and each piece
gets its fylkesnummer.

split: one GeoPackage per fylke: the rows whose COLUMN (fylkesnummer) holds its number, read through SQLite and copied
with ogr2ogr (schema unchanged, fids renumbered in fid order). Writes DIR/<stem>_<nr>_<name>.gpkg, a copy of the
input's .qml next to each, and DIR/fylker.csv. Exits non-zero if a row has no known fylke or a count does not add up.
Write to a local disk.

verify: compares a hash of every row (all columns except fid) of the master with the fylke files listed in
DIR/fylker.csv, keyed by the digits of the --key id after its prefix (nk_fragment_fid <prefix>-<pid>-<part>). Also
checks each fylke file's schema, CRS and spatial index, and with --column that every row holds that fylke's number.
"""

import csv
import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import shapely
from loguru import logger

CELL, BLOCK = 5000, 50000
NAMES = {
    "03": "oslo",
    "11": "rogaland",
    "15": "more_og_romsdal",
    "18": "nordland",
    "31": "ostfold",
    "32": "akershus",
    "33": "buskerud",
    "34": "innlandet",
    "39": "vestfold",
    "40": "telemark",
    "42": "agder",
    "46": "vestland",
    "50": "trondelag",
    "55": "troms",
    "56": "finnmark",
}
ENVELOPE = (0, 32, 48, 48, 64)


def log(msg):
    logger.info(msg)


# --- make -------------------------------------------------------------------------------------------------------


def polygonal(g):
    """The polygon parts of g as one (Multi)Polygon, or None."""
    parts = shapely.get_parts(shapely.make_valid(g))
    parts = parts[shapely.get_type_id(parts) == 3]
    parts = parts[shapely.area(parts) > 0]
    return shapely.multipolygons(parts) if len(parts) else None


def make_main(a):
    k = gpd.read_file(a.kommuner, layer="kommune", columns=["kommunenummer"])
    if k.crs.to_epsg() != 25833:
        raise SystemExit("kommuner not in EPSG:25833")
    k["fylkesnummer"] = k.kommunenummer.str[:2]
    fy = k.dissolve("fylkesnummer").reset_index()
    log(f"{len(k)} kommuner -> {len(fy)} fylker: {sorted(fy.fylkesnummer)}")
    nrs, geoms = [], []
    for nr, geom in zip(fy.fylkesnummer, fy.geometry.values, strict=True):
        parts = shapely.get_parts(geom)
        tree = shapely.STRtree(parts)
        x0, y0, x1, y1 = (np.floor(v / BLOCK) * BLOCK for v in shapely.bounds(geom))
        got = 0.0
        # two levels, so the big parts (the mainland coast) are clipped to a 50 km block once, not once per cell
        for bx in np.arange(x0, x1 + BLOCK, BLOCK):
            for by in np.arange(y0, y1 + BLOCK, BLOCK):
                hit = tree.query(shapely.box(bx, by, bx + BLOCK, by + BLOCK), predicate="intersects")
                if not len(hit):
                    continue
                block = shapely.clip_by_rect(parts[hit], bx, by, bx + BLOCK, by + BLOCK)
                block = block[~shapely.is_empty(block)]
                btree = shapely.STRtree(block)
                for cx in range(int(bx), int(bx + BLOCK), CELL):
                    for cy in range(int(by), int(by + BLOCK), CELL):
                        h = btree.query(shapely.box(cx, cy, cx + CELL, cy + CELL), predicate="intersects")
                        if not len(h):
                            continue
                        g = polygonal(shapely.union_all(shapely.clip_by_rect(block[h], cx, cy, cx + CELL, cy + CELL)))
                        if g is not None:
                            nrs.append(nr)
                            geoms.append(g)
                            got += g.area
        if abs(got - geom.area) > 1.0:
            raise SystemExit(f"fylke {nr}: pieces hold {got:,.1f} m2 of {geom.area:,.1f}")
        log(f"fylke {nr}: {geom.area / 1e6:,.1f} km2, {sum(n == nr for n in nrs):,} pieces")
    out = gpd.GeoDataFrame({"fylkesnummer": nrs}, geometry=geoms, crs=fy.crs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_file(a.out, layer="fylker", driver="GPKG")
    log(f"wrote {a.out}: {len(out):,} pieces")


# --- split ------------------------------------------------------------------------------------------------------


def ro(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def pass1(job):
    """(fid, fylke, area) of the rows with fid in [a, b)."""
    gpkg, layer, column, a, b = job
    with ro(gpkg) as con:
        return con.execute(
            f'SELECT fid, "{column}", area_m2 FROM "{layer}" WHERE fid >= ? AND fid < ?', (a, b)
        ).fetchall()


def pass2(job):
    """ogr2ogr one fylke's features into <out>.partial.gpkg, check the count, rename; return (nr, count)."""
    nr, gpkg, aux, out, layer, geom_col, expect = job
    partial = out.with_name(out.stem + ".partial.gpkg")
    if partial.exists():
        partial.unlink()
    env = {k: v for k, v in os.environ.items() if k not in ("PROJ_LIB", "GDAL_DATA")}
    env.update(GDAL_NUM_THREADS="1", GDAL_CACHEMAX="256")
    cmd = [
        "ogr2ogr",
        "-f",
        "GPKG",
        str(partial),
        str(gpkg),
        layer,
        "-oo",
        f"PRELUDE_STATEMENTS=ATTACH DATABASE '{aux}' AS aux",
        "-where",
        f"fid IN (SELECT fid FROM aux.fy WHERE nr = '{nr}')",
        "-nln",
        layer,
        "-lco",
        f"GEOMETRY_NAME={geom_col}",
        "-lco",
        "FID=fid",
        "-lco",
        "SPATIAL_INDEX=YES",
    ]
    subprocess.run(cmd, check=True, env=env)
    with ro(partial) as con:
        got = con.execute(f'SELECT COUNT(*) FROM "{layer}"').fetchone()[0]
    if got != expect:
        raise RuntimeError(f"fylke {nr}: file holds {got}, expected {expect}")
    partial.replace(out)
    return nr, got


def split_main(a):
    t0 = time.time()
    with ro(a.gpkg) as con:
        rows = con.execute("SELECT table_name, column_name FROM gpkg_geometry_columns").fetchall()
        if len(rows) != 1:
            sys.exit(f"{a.gpkg}: expected one layer, found {rows}")
        layer, geom_col = rows[0]
        cols = [c[1] for c in con.execute(f'PRAGMA table_info("{layer}")')]
        if a.column not in cols:
            sys.exit(f"{a.gpkg}: no column {a.column}")
        lo, hi, total = con.execute(f'SELECT MIN(fid), MAX(fid), COUNT(*) FROM "{layer}"').fetchone()
    log(f"{a.gpkg.name}: layer {layer}, {total:,} features, fid {lo}..{hi}")
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(str(a.gpkg), layer, a.column, s, min(s + a.chunk, hi + 1)) for s in range(lo, hi + 1, a.chunk)]
    aux = a.out / "_fylke_of_fid.sqlite"
    if aux.exists():
        aux.unlink()
    counts, area_of, n = {}, {}, 0
    with sqlite3.connect(aux) as con, ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        con.execute("CREATE TABLE fy (fid INTEGER PRIMARY KEY, nr TEXT NOT NULL)")
        for i, part in enumerate(ex.map(pass1, jobs)):
            for _, nr, area in part:
                counts[nr] = counts.get(nr, 0) + 1
                area_of[nr] = area_of.get(nr, 0.0) + area
            con.executemany("INSERT INTO fy VALUES (?, ?)", ((f, nr) for f, nr, _ in part))
            n += len(part)
            if i % 5 == 0 or i == len(jobs) - 1:
                log(f"pass 1: {i + 1}/{len(jobs)} chunks, {n:,} features")
        con.execute("CREATE INDEX fy_nr ON fy (nr)")
    if n != total:
        sys.exit(f"pass 1 read {n:,} of {total:,} features")
    if unknown := sorted(map(str, set(counts) - set(NAMES))):
        sys.exit(
            f"{a.column} values that are no fylke: {unknown} ({sum(counts[k] for k in counts if str(k) in unknown):,} rows)"
        )
    log(f"pass 1 done: {total:,} features in {len(counts)} fylker, {time.time() - t0:.0f}s")
    qml = a.gpkg.with_suffix(".qml")
    out_of = {f: a.out / f"{a.gpkg.stem}_{f}_{NAMES[f]}.gpkg" for f in counts}
    jobs2 = [(f, a.gpkg, aux, out_of[f], layer, geom_col, counts[f]) for f in sorted(counts, key=lambda f: -counts[f])]
    rows = []
    with ProcessPoolExecutor(min(a.workers, len(jobs2)), mp_context=get_context("spawn")) as ex:
        for f, got in ex.map(pass2, jobs2):
            if qml.exists():
                shutil.copyfile(qml, out_of[f].with_suffix(".qml"))
            rows.append((f, NAMES[f], out_of[f].name, got, round(area_of[f] / 1e6, 3)))
            log(f"fylke {f} {NAMES[f]}: {got:,} features, {area_of[f] / 1e6:,.1f} km2 -> {out_of[f].name}")
    rows.sort()
    if sum(r[3] for r in rows) != total:
        sys.exit("the fylke files do not add up to the input")
    with open(a.out / "fylker.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fylkenummer", "fylke", "file", "features", "area_km2"])
        w.writerows(rows)
    aux.unlink()
    log(f"done: {len(rows)} fylke files, {total:,} features, {time.time() - t0:.0f}s")


# --- verify -----------------------------------------------------------------------------------------------------


def layer_of(path):
    with ro(path) as con:
        rows = con.execute(
            "SELECT table_name, column_name, geometry_type_name, srs_id FROM gpkg_geometry_columns"
        ).fetchall()
        if len(rows) != 1:
            raise RuntimeError(f"{path}: expected one geometry table, found {rows}")
        table, geom, gtype, srs = rows[0]
        srs_def = con.execute("SELECT definition FROM gpkg_spatial_ref_sys WHERE srs_id = ?", (srs,)).fetchone()[0]
        cols = con.execute(f'PRAGMA table_info("{table}")').fetchall()
        n = con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
        rtree = f"rtree_{table}_{geom}"
        has_rtree = con.execute("SELECT COUNT(*) FROM sqlite_master WHERE name = ?", (rtree,)).fetchone()[0] == 1
        n_rtree = con.execute(f'SELECT COUNT(*) FROM "{rtree}"').fetchone()[0] if has_rtree else None
        lo, hi = con.execute(f'SELECT MIN(fid), MAX(fid) FROM "{table}"').fetchone()
    return {
        "table": table,
        "geom": geom,
        "gtype": gtype,
        "srs": srs,
        "srs_def": srs_def,
        "cols": [c[1:] for c in cols],
        "n": n,
        "n_rtree": n_rtree,
        "lo": lo,
        "hi": hi,
    }


def hashes(job):
    """(keys, hashes) of the rows with fid in [a, b)."""
    path, table, cols, geom, a, b, key = job
    sel = ", ".join(f'"{c}"' for c in cols)
    gi = cols.index(geom)
    ki = cols.index(key)
    keys, hs = [], []
    with ro(path) as con:
        for row in con.execute(f'SELECT {sel} FROM "{table}" WHERE fid >= ? AND fid < ?', (a, b)):
            h = hashlib.blake2b(digest_size=8)
            for i, v in enumerate(row):
                if i == gi:
                    v = v[8 + ENVELOPE[(v[3] >> 1) & 7] :]
                h.update(v if isinstance(v, bytes) else repr(v).encode())
                h.update(b"\x1f")
            keys.append(int(row[ki].split("-", 1)[1].replace("-", "")))
            hs.append(int.from_bytes(h.digest(), "little", signed=True))
    return np.array(keys, np.int64), np.array(hs, np.int64)


def verify_main(a):
    t0 = time.time()
    with open(a.fylker / "fylker.csv") as fh:
        listed = list(csv.DictReader(fh))
    files = [a.fylker / r["file"] for r in listed]
    m = layer_of(a.gpkg)
    cols = [c[0] for c in m["cols"] if c[0] != "fid"]
    problems = []
    infos = {}
    for f, r in zip(files, listed, strict=True):
        i = infos[f] = layer_of(f)
        for k in ("table", "geom", "gtype", "srs_def"):
            if i[k] != m[k]:
                problems.append(f"{f.name}: {k} {i[k]!r} != master {m[k]!r}")
        if i["cols"] != m["cols"]:
            problems.append(f"{f.name}: columns differ from the master: {i['cols']} vs {m['cols']}")
        if i["n_rtree"] != i["n"]:
            problems.append(f"{f.name}: spatial index holds {i['n_rtree']} of {i['n']} rows")
        if int(r["features"]) != i["n"]:
            problems.append(f"{f.name}: fylker.csv says {r['features']}, file holds {i['n']}")
        if a.column:
            with ro(f) as con:
                bad = con.execute(
                    f'SELECT COUNT(*) FROM "{i["table"]}" WHERE "{a.column}" IS NOT ?', (r["fylkenummer"],)
                ).fetchone()[0]
            if bad:
                problems.append(f"{f.name}: {bad:,} rows with another {a.column} than {r['fylkenummer']}")
    log(
        f"master {m['n']:,} rows; {len(files)} fylke files, {sum(i['n'] for i in infos.values()):,} rows; "
        f"schema problems: {len(problems)}"
    )
    jobs = [
        (str(a.gpkg), m["table"], cols, m["geom"], s, min(s + a.chunk, m["hi"] + 1), a.key)
        for s in range(m["lo"], m["hi"] + 1, a.chunk)
    ]
    fjobs = [
        (str(f), i["table"], cols, i["geom"], s, min(s + a.chunk, i["hi"] + 1), a.key)
        for f, i in infos.items()
        for s in range(i["lo"], i["hi"] + 1, a.chunk)
    ]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        mres = list(ex.map(hashes, jobs))
        log(f"master hashed ({time.time() - t0:.0f}s)")
        fres = list(ex.map(hashes, fjobs))
        log(f"fylke files hashed ({time.time() - t0:.0f}s)")
    mk = np.concatenate([k for k, _ in mres])
    mh = np.concatenate([h for _, h in mres])
    fk = np.concatenate([k for k, _ in fres])
    fh = np.concatenate([h for _, h in fres])
    if len(np.unique(mk)) != len(mk):
        problems.append(f"duplicate {a.key} in the master")
    order = np.argsort(mk)
    mk, mh = mk[order], mh[order]
    uk, seen = np.unique(fk, return_counts=True)
    inmaster = np.isin(uk, mk)
    missing = mk[~np.isin(mk, fk)]
    twice = uk[seen > 1]
    extra = uk[~inmaster]
    once = np.isin(fk, uk[seen == 1]) & np.isin(fk, mk)
    want = mh[np.searchsorted(mk, fk[once])]
    differ = fk[once][fh[once] != want]
    for name, ids in (
        ("missing from the fylke files", missing),
        ("in more than one fylke row", twice),
        ("not in the master", extra),
        ("with different content", differ),
    ):
        if len(ids):
            problems.append(f"{len(ids):,} {a.key} keys {name}, e.g. {ids[:10].tolist()}")
    same = int((fh[once] == want).sum())
    log(f"rows compared: master {len(mk):,}, fylke files {len(fk):,}, identical {same:,}")
    for p in problems:
        log(f"PROBLEM {p}")
    if problems:
        sys.exit(1)
    log(
        f"PASS: every master row is in exactly one fylke file with identical content and schema "
        f"({time.time() - t0:.0f}s)"
    )


# --- command line -----------------------------------------------------------------------------------------------


@click.group()
def cli():
    """Fylke region layer, per-fylke delivery files and their check."""
    logger.remove()
    logger.add(sys.stderr, format="{time:YYYY-MM-DD HH:mm:ss} {message}")


@cli.command()
@click.option(
    "--kommuner",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Kartverket's administrative enheter, layer kommune (kommunenummer), EPSG:25833.",
)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def make(**kw):
    """Fylker cut on the 5 km grid, for the postprocess --region-layer."""
    make_main(Namespace(**kw))


@cli.command()
@click.option("--gpkg", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", required=True, type=click.Path(file_okay=False, path_type=Path))
@click.option("--column", default="fylkesnummer", show_default=True)
@click.option("--workers", default=6, show_default=True)
@click.option("--chunk", default=500_000, show_default=True)
def split(**kw):
    """One GeoPackage per fylke."""
    split_main(Namespace(**kw))


@cli.command()
@click.option("--gpkg", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--fylker", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--workers", default=4, show_default=True)
@click.option("--chunk", default=500_000, show_default=True)
@click.option("--key", default="opphav_id", show_default=True, help="Row id, e.g. nk_fragment_fid.")
@click.option("--column", default=None, help="The column a fylke file is a filter on, e.g. fylkesnummer.")
def verify(**kw):
    """Check the fylke files against the master row by row."""
    verify_main(Namespace(**kw))


if __name__ == "__main__":
    cli()
