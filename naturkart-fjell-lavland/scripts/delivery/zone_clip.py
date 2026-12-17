"""Clip a delivery GeoPackage at the smooth zone boundary, read-only on the source.

The maps are cut to the coarse zone AOIs (50 m cells), which leaves a staircase along the zone boundary. Removed here
is only what lies in the smooth zone the map does not cover (lavland map: the fjell zone; fjell map: the lavland
zone). That zone ends at the coast, so nothing over the sea is cut.

    python scripts/delivery/zone_clip.py parts --gpkg MAP.gpkg --zone OTHER_SMOOTH.gpkg --land-mask LAND.gpkg \
        --out CLIP.parquet
    python scripts/delivery/zone_clip.py apply --src MAP.gpkg --clip CLIP.parquet --out MAP_zoneclip.gpkg
    python scripts/delivery/zone_clip.py check --src MAP.gpkg --patched MAP_zoneclip.gpkg --clip CLIP.parquet \
        --zone OTHER_SMOOTH.gpkg

OTHER_SMOOTH = zones/<other zone>_smooth.gpkg (the fjell map takes the lavland zone, the lavland map the fjell zone).

parts: for every row whose R-tree box meets the zone, the new geometry is row - zone; polygonal parts under MINPART
m2 are dropped (numerical slivers). Output: one row per resulting part (fid, part, wkb, area, area on land), plus the
rows removed entirely (part -1).

apply (also applies fill_notches.py's output): a copy of the source, changed in SQLite: rows entirely in the other
zone are deleted; a clipped row gets its new geometry and area_m2; a row the clip splits keeps its largest part, and
every further part becomes a new row with a new fid and the next free piece number of its nk_fid as nk_fragment_fid.
All other columns stay as they are. Write to a local disk (SQLite does not work on a network share).

check: compares both polygons tables row by row: unchanged rows must be identical, removed rows absent, clipped and
new rows equal to their source row except fid, geom, area_m2 and nk_fragment_fid. Also: no changed geometry overlaps
the zone, every changed geometry is valid, GDAL opens the file with the expected count, and the area balance closes.
"""

import os
import shutil
import sqlite3
import struct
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

MAXV = 2000
MINSIDE = 50.0
MINPART = 1.0  # m2
CHUNK = 5000
SRID = 25833
ENV = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}

ZP = ZT = LP = LT = ROWS = None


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
    """Quadtree pieces of at most MAXV vertices."""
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


def pieces_of(path):
    g = pyogrio.read_dataframe(path, columns=[]).geometry.values
    out = []
    for x in g:
        split(x, x.bounds, out)
    p = np.array(out, dtype=object)
    log(
        f"{os.path.basename(path)}: {len(g)} polygons, {shapely.area(g).sum() / 1e6:.3f} km2 -> {len(p)} pieces "
        f"(area difference {shapely.area(g).sum() - shapely.area(p).sum():.1f} m2)"
    )
    return p


def work(ab):
    """For rows a..b: (fid index, part no, part geometry) of the rows the zone changes."""
    a, b = ab
    geoms = ROWS[a:b]
    gi, zi = ZT.query(geoms, predicate="intersects")
    out = []
    for i in np.unique(gi):
        g = geoms[i]
        z = shapely.union_all(ZP[zi[gi == i]])
        if shapely.area(shapely.intersection(g, z)) == 0:
            continue  # touches the zone only along its edge
        d = shapely.difference(g, z)
        if not d.is_valid:
            d = shapely.make_valid(d)
        d = polygonal(d)
        parts = [] if d is None else [p for p in shapely.get_parts(d) if p.geom_type == "Polygon"]
        parts = sorted(parts, key=lambda p: -p.area)
        keep = [p for p in parts if p.area >= MINPART]
        dropped = sum(p.area for p in parts if p.area < MINPART)
        if not keep:
            out.append((a + i, -1, None, 0.0, 0.0, dropped))
        for k, p in enumerate(keep):
            li = LT.query(p, predicate="intersects")
            on = float(shapely.area(shapely.intersection(p, LP[li])).sum()) if len(li) else 0.0
            out.append((a + i, k, shapely.to_wkb(p, byte_order=1), p.area, on, dropped if k == 0 else 0.0))
    return out


def parts_main(a):
    global ZP, ZT, LP, LT, ROWS
    ZP = pieces_of(a.zone)
    ZT = shapely.STRtree(ZP)
    LP = pieces_of(a.land)
    LT = shapely.STRtree(LP)

    con = sqlite3.connect(f"file:{a.gpkg}?mode=ro&immutable=1", uri=True)
    r = np.array(con.execute("SELECT id, minx, miny, maxx, maxy FROM rtree_polygons_geom").fetchall())
    log(f"R-tree: {len(r)} rows")
    cand = []
    for s in range(0, len(r), 1_000_000):
        q = r[s : s + 1_000_000]
        bi = np.unique(ZT.query(shapely.box(q[:, 1], q[:, 2], q[:, 3], q[:, 4]), predicate="intersects")[0])
        cand.append(q[bi, 0].astype(np.int64))
    cand = np.concatenate(cand)
    log(f"{len(cand)} rows whose box meets the zone")
    fd = os.open(a.gpkg, os.O_RDONLY)
    rows = []
    for s in range(0, len(cand), 100_000):
        ids = ",".join(map(str, cand[s : s + 100_000]))
        rows += con.execute(
            f"SELECT fid, nk_fid, nk_fragment_fid, nin_kode_fkid, metode_klassifisering, area_m2, geom "
            f"FROM polygons WHERE fid IN ({ids})"
        ).fetchall()
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    d = pd.DataFrame(
        rows, columns=["fid", "nk_fid", "nk_fragment_fid", "nin_kode_fkid", "metode_klassifisering", "area_m2", "geom"]
    )
    ROWS = shapely.from_wkb([wkb(b) for b in d.pop("geom")])
    log(f"read {len(d)} candidate rows; invalid geometries: {(~shapely.is_valid(ROWS)).sum()}")

    jobs = [(s, min(s + CHUNK, len(d))) for s in range(0, len(d), CHUNK)]
    res = []
    with ProcessPoolExecutor(a.workers, mp_context=get_context("fork")) as ex:
        for i, o in enumerate(ex.map(work, jobs)):
            res += o
            if i % 50 == 0:
                log(f"  {i + 1}/{len(jobs)} chunks")
    o = pd.DataFrame(res, columns=["i", "part", "wkb", "part_area_m2", "part_on_land_m2", "dropped_m2"])
    o = o.join(d, on="i").drop(columns="i")
    old = pd.Series(shapely.area(ROWS), index=d.fid)
    o["old_area_m2"] = o.fid.map(old)
    o.to_parquet(a.out, index=False)
    per = o.groupby("fid").agg(parts=("part", "max"), new=("part_area_m2", "sum"), old=("old_area_m2", "first"))
    log(
        f"wrote {a.out}: {len(per)} rows changed: {(per.parts < 0).sum()} removed, {(per.parts == 0).sum()} clipped, "
        f"{(per.parts > 0).sum()} split into {int((per.parts[per.parts > 0] + 1).sum())} parts; area "
        f"{per.old.sum() / 1e6:.3f} -> {per.new.sum() / 1e6:.3f} km2 (removed {(per.old - per.new).sum() / 1e6:.3f}); "
        f"slivers under {MINPART} m2 dropped: {o.dropped_m2.sum():.1f} m2"
    )


def dontneed(path):
    fd = os.open(path, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


def blob(wkb):
    """Little-endian GeoPackage blob with an XY envelope, as GDAL writes them in these files (flags 3)."""
    g = shapely.from_wkb(wkb)
    x0, y0, x1, y1 = g.bounds
    return b"GP" + bytes([0, 3]) + struct.pack("<i", SRID) + struct.pack("<4d", x0, x1, y0, y1) + wkb


def envelope(b):
    """(minx, maxx, miny, maxy) of a GeoPackage blob, or None for an empty geometry."""
    if b is None or b[3] & 0x10:
        return None
    if (b[3] >> 1) & 7:
        return struct.unpack("<4d" if b[3] & 1 else ">4d", b[8:40])
    x0, y0, x1, y1 = shapely.from_wkb(bytes(b[8:])).bounds
    return x0, x1, y0, y1


def register(con):
    con.create_function("ST_IsEmpty", 1, lambda b: 1 if envelope(b) is None else 0, deterministic=True)
    for k, name in enumerate(("ST_MinX", "ST_MaxX", "ST_MinY", "ST_MaxY")):
        con.create_function(name, 1, lambda b, k=k: (envelope(b) or (None,) * 4)[k], deterministic=True)


def apply_main(a):
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    c = pd.read_parquet(a.clip)
    removed = sorted(int(f) for f in c.loc[c.part < 0, "fid"])
    first = c[c.part == 0]
    extra = c[c.part > 0].sort_values(["fid", "part"])
    log(f"{len(removed)} rows removed, {len(first)} rows clipped, {len(extra)} extra parts as new rows")

    part = a.out.with_name(a.out.stem + ".partial.gpkg")
    if part.exists():
        part.unlink()
    t = time.time()
    shutil.copyfile(a.src, part)
    dontneed(a.src)
    dontneed(part)
    log(f"copied {a.src} -> {part} ({time.time() - t:.0f} s)")

    con = sqlite3.connect(part, isolation_level=None)
    register(con)
    con.execute("PRAGMA secure_delete = ON")
    cols = [r[1] for r in con.execute("PRAGMA table_info(polygons)")]
    n0 = con.execute("SELECT count(*) FROM polygons").fetchone()[0]
    fmax = con.execute("SELECT max(fid) FROM polygons").fetchone()[0]
    con.execute("CREATE TEMP TABLE nk (nk_fid TEXT PRIMARY KEY)")
    con.executemany("INSERT OR IGNORE INTO temp.nk VALUES (?)", [(x,) for x in extra.nk_fid.unique()])
    last = dict(
        con.execute(
            "SELECT nk_fid, max(CAST(substr(nk_fragment_fid, -5) AS INTEGER)) FROM polygons "
            "WHERE nk_fid IN (SELECT nk_fid FROM temp.nk) GROUP BY nk_fid"
        ).fetchall()
    )
    assert len(last) == extra.nk_fid.nunique()

    con.execute("BEGIN")
    con.execute("CREATE TEMP TABLE del (fid INTEGER PRIMARY KEY)")
    con.executemany("INSERT INTO temp.del VALUES (?)", [(f,) for f in removed])
    cur = con.execute("DELETE FROM polygons WHERE fid IN (SELECT fid FROM temp.del)")
    assert cur.rowcount == len(removed), (cur.rowcount, len(removed))
    for r in first.itertuples():
        cur = con.execute(
            "UPDATE polygons SET geom = ?, area_m2 = ? WHERE fid = ?", (blob(r.wkb), float(r.part_area_m2), int(r.fid))
        )
        assert cur.rowcount == 1, r.fid
    other = [x for x in cols if x not in ("fid", "geom", "area_m2", "nk_fragment_fid")]
    ins = (
        'INSERT INTO polygons ("fid", "geom", "area_m2", "nk_fragment_fid", '
        + ", ".join(f'"{x}"' for x in other)
        + ") SELECT ?, ?, ?, ?, "
        + ", ".join(f'"{x}"' for x in other)
        + " FROM polygons WHERE fid = ?"
    )
    new = []
    for k, r in enumerate(extra.itertuples(), start=1):
        last[r.nk_fid] += 1
        frag = f"{r.nk_fid}-{last[r.nk_fid]:05d}"
        con.execute(ins, (fmax + k, blob(r.wkb), float(r.part_area_m2), frag, int(r.fid)))
        new.append((fmax + k, int(r.fid), frag))
    ext = con.execute("SELECT min(minx), min(miny), max(maxx), max(maxy) FROM rtree_polygons_geom").fetchone()
    con.execute(
        "UPDATE gpkg_contents SET min_x = ?, min_y = ?, max_x = ?, max_y = ?, "
        "last_change = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE table_name = 'polygons'",
        ext,
    )
    con.execute("COMMIT")
    pd.DataFrame(new, columns=["fid", "parent_fid", "nk_fragment_fid"]).to_csv(
        a.out.with_name(a.out.stem + "_new_rows.csv"), index=False
    )

    n1 = con.execute("SELECT count(*) FROM polygons").fetchone()[0]
    fc = con.execute("SELECT feature_count FROM gpkg_ogr_contents WHERE table_name = 'polygons'").fetchone()[0]
    nr = con.execute("SELECT count(*) FROM rtree_polygons_geom").fetchone()[0]
    assert n1 == n0 - len(removed) + len(extra) == fc == nr, (n0, n1, fc, nr)
    dup = con.execute("SELECT count(*) - count(DISTINCT nk_fragment_fid) FROM polygons").fetchone()[0]
    assert dup == 0, f"{dup} duplicate nk_fragment_fid"
    # the R-tree boxes of the changed rows hold their new geometry (32-bit floats, rounded outwards)
    changed = [int(f) for f in first.fid] + [f for f, _, _ in new]
    for s in range(0, len(changed), 50_000):
        ids = ",".join(map(str, changed[s : s + 50_000]))
        for fid, b, x0, x1, y0, y1 in con.execute(
            f"SELECT p.fid, p.geom, r.minx, r.maxx, r.miny, r.maxy FROM polygons p "
            f"JOIN rtree_polygons_geom r ON r.id = p.fid WHERE p.fid IN ({ids})"
        ):
            e = envelope(b)
            assert (
                x0 <= e[0] + 1e-3
                and x1 >= e[1] - 1e-3
                and y0 <= e[2] + 1e-3
                and y1 >= e[3] - 1e-3
                and max(abs(x0 - e[0]), abs(x1 - e[1]), abs(y0 - e[2]), abs(y1 - e[3])) < 1
            ), (fid, e, x0, x1, y0, y1)
    qc = con.execute("PRAGMA quick_check").fetchall()
    assert qc == [("ok",)], qc
    con.close()
    dontneed(part)
    os.replace(part, a.out)
    log(
        f"{a.out}: {n0} -> {n1} rows ({len(removed)} removed, {len(first)} clipped, {len(new)} added); feature "
        f"count, R-tree and nk_fragment_fid uniqueness agree, quick_check ok"
    )


def table_rows(path):
    con = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    cols = [r[1] for r in con.execute("PRAGMA table_info(polygons)")]
    return con, cols, con.execute("SELECT * FROM polygons ORDER BY fid")


def check_main(a):
    c = pd.read_parquet(a.clip)
    removed = {int(f) for f in c.loc[c.part < 0, "fid"]}
    first = {int(r.fid): r for r in c[c.part == 0].itertuples()}
    extra = c[c.part > 0].sort_values(["fid", "part"]).reset_index(drop=True)

    _, c1, r1 = table_rows(a.src)
    _, c2, r2 = table_rows(a.patched)
    assert c1 == c2, "schemas differ"
    ig, ia, inf = c1.index("geom"), c1.index("area_m2"), c1.index("nk_fragment_fid")
    n = {"src": 0, "same": 0, "removed": 0, "clipped": 0}
    area_src = area_new = 0.0
    parent = {}
    nxt = next(r2, None)
    for row in r1:
        n["src"] += 1
        area_src += row[ia]
        f = row[0]
        if f in removed:
            assert nxt is None or nxt[0] != f, f"removed fid {f} still there"
            n["removed"] += 1
            continue
        assert nxt is not None and nxt[0] == f, f"fid {f} missing"
        if f in first:
            r = first[f]
            exp = list(row)
            exp[ig], exp[ia] = blob(r.wkb), float(r.part_area_m2)
            assert list(nxt) == exp, f"clipped fid {f} differs"
            n["clipped"] += 1
            parent[f] = nxt
        else:
            assert nxt == row, f"fid {f} differs"
            n["same"] += 1
        area_new += nxt[ia]
        nxt = next(r2, None)
    new_rows = []
    while nxt is not None:
        new_rows.append(nxt)
        area_new += nxt[ia]
        nxt = next(r2, None)
    assert len(new_rows) == len(extra), (len(new_rows), len(extra))
    for k, (row, e) in enumerate(zip(new_rows, extra.itertuples())):
        p = list(parent[int(e.fid)])
        assert row[ig] == blob(e.wkb) and row[ia] == float(e.part_area_m2), f"new row {row[0]} geometry"
        assert row[inf].startswith(e.nk_fid + "-"), f"new row {row[0]} nk_fragment_fid {row[inf]}"
        q = list(row)
        for i in (0, ig, ia, inf):
            q[i] = p[i] = None
        assert q == p, f"new row {row[0]} attributes differ from parent {e.fid}"
    cut = c.groupby("fid").old_area_m2.first().sum() - c.part_area_m2.sum()
    assert abs(area_src - cut - area_new) < 1, (area_src, cut, area_new)
    log(
        f"rows: {n['src']} source = {n['same']} identical + {n['clipped']} clipped + {n['removed']} removed; "
        f"{len(new_rows)} new rows; area {area_src / 1e6:.3f} -> {area_new / 1e6:.3f} km2 (cut {cut / 1e6:.3f})"
    )

    g = shapely.from_wkb(c.loc[c.part >= 0, "wkb"].values)
    assert shapely.is_valid(g).all() and (shapely.get_type_id(g) == 3).all(), "invalid or non-polygon part"
    z = []
    for x in pyogrio.read_dataframe(a.zone, columns=[]).geometry.values:
        split(x, x.bounds, z)
    z = np.array(z, dtype=object)
    zt = shapely.STRtree(z)
    gi, zi = zt.query(g, predicate="intersects")
    ov = np.bincount(gi, weights=shapely.area(shapely.intersection(g[gi], z[zi])), minlength=len(g))
    log(
        f"overlap of the {len(g)} changed geometries with the zone: total {ov.sum():.4f} m2, "
        f"max {ov.max(initial=0.0):.4f} m2"
    )
    assert ov.max(initial=0.0) < 0.01, "a changed geometry still overlaps the zone"
    fd = os.open(a.patched, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)
    info = pyogrio.read_info(a.patched, layer="polygons", force_feature_count=True)
    expect = n["same"] + n["clipped"] + len(new_rows)
    assert info["features"] == expect, (info["features"], expect)
    log(f"PASS: GDAL opens the patch with {info['features']} features, CRS {info['crs']}")


@click.group()
def cli():
    """Clip a delivery GeoPackage at the smooth zone boundary."""
    logger.remove()
    logger.add(sys.stderr, format="{time:YYYY-MM-DD HH:mm:ss} {message}")


@cli.command()
@click.option("--gpkg", required=True, type=click.Path(exists=True, dir_okay=False), help="Delivery GeoPackage.")
@click.option(
    "--zone",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="The other domain's smooth zone (...-vw50m-chaikin2-mmu5ha).",
)
@click.option(
    "--land-mask",
    "land",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Land mask, FKB fullres v3 in the deliveries (for the parts' area on land).",
)
@click.option("--out", required=True, type=click.Path(dir_okay=False), help="Output parquet of changed parts.")
@click.option("--workers", default=16, show_default=True)
def parts(**kw):
    """Parts of the rows the zone changes."""
    parts_main(Namespace(**kw))


@cli.command()
@click.option("--src", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--clip",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Output of `parts` or of fill_notches.py.",
)
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def apply(**kw):
    """Copy of SRC with the parts applied."""
    apply_main(Namespace(**kw))


@cli.command()
@click.option("--src", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--patched", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option("--clip", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--zone",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="The zone no changed geometry may overlap (the smooth other zone, also after fill_notches.py).",
)
def check(**kw):
    """Check the patch against its source row by row."""
    check_main(Namespace(**kw))


if __name__ == "__main__":
    cli()
