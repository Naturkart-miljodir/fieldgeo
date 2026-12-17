#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["geopandas", "numpy", "pyogrio", "rasterio", "shapely>=2.1"]
# ///
"""Round the boundaries BETWEEN the zones with Chaikin or Taubin. The coastline is not touched.

A vertex may move only if both its coordinates are on the 50 m raster grid (zone/zone boundaries;
coastline vertices come from the land mask and are not on the grid) and it lies on an edge shared by
two polygons of different zones, which pins the triple points where the three zones meet.

The layers are read as one coverage and both methods are symmetric under reversal, so a shared edge
moves identically on both sides. Neither method changes the total area of the coverage; area only
shifts between zones.
"""

import argparse
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely

WORK = Path("/tmp/zones_landmask_aoi")
ZONES = {1: "lavland", 2: "overgangssone", 3: "fjell"}
CRS = "EPSG:25833"
ORIGIN = (-100050.0, 7950150.0)  # the zone raster's grid
CELL = 50.0


def on_grid(xy: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    fx = ((xy[:, 0] - ORIGIN[0]) / CELL) % 1.0
    fy = ((xy[:, 1] - ORIGIN[1]) / CELL) % 1.0
    return ((fx < tol) | (fx > 1 - tol)) & ((fy < tol) | (fy > 1 - tol))


def densify_ring(xy: np.ndarray, cell: float = CELL) -> np.ndarray:
    """Put a vertex on every grid point along each axis-aligned segment of a ring.

    Gives both sides of a shared edge identical vertices, which they need to be smoothed alike; the
    VW pass afterwards drops the redundant ones again.
    """
    d = xy[1:] - xy[:-1]
    steps = np.rint(np.maximum(np.abs(d[:, 0]), np.abs(d[:, 1])) / cell).astype(
        np.int64
    )
    axis = (np.abs(d[:, 0]) < 1e-9) | (np.abs(d[:, 1]) < 1e-9)
    todo = axis & (steps > 1)
    if not todo.any():
        return xy
    out = [xy[:1]]
    for i in range(len(d)):
        if todo[i]:
            t = (np.arange(1, steps[i] + 1) / steps[i])[:, None]
            out.append(xy[i] + d[i] * t)
        else:
            out.append(xy[i + 1 : i + 2])
    return np.vstack(out)


def chaikin_open(p: np.ndarray, iters: int) -> np.ndarray:
    """Corner cutting on an open polyline; the two end points stay put."""
    for _ in range(iters):
        if len(p) < 3:
            break
        a, b = p[:-1], p[1:]
        inner = np.empty((2 * len(a), 2))
        inner[0::2] = 0.75 * a + 0.25 * b
        inner[1::2] = 0.25 * a + 0.75 * b
        p = np.vstack([p[:1], inner, p[-1:]])
    return p


def chaikin_closed(p: np.ndarray, iters: int) -> np.ndarray:
    for _ in range(iters):
        a, b = p, np.roll(p, -1, axis=0)
        out = np.empty((2 * len(a), 2))
        out[0::2] = 0.75 * a + 0.25 * b
        out[1::2] = 0.25 * a + 0.75 * b
        p = out
    return p


def taubin_open(p: np.ndarray, iters: int, lam: float, mu: float) -> np.ndarray:
    if len(p) < 3:
        return p
    for _ in range(iters):
        for w in (lam, mu):
            q = p.copy()
            q[1:-1] = p[1:-1] + w * ((p[:-2] + p[2:]) / 2.0 - p[1:-1])
            p = q
    return p


def taubin_closed(p: np.ndarray, iters: int, lam: float, mu: float) -> np.ndarray:
    for _ in range(iters):
        for w in (lam, mu):
            p = p + w * ((np.roll(p, 1, axis=0) + np.roll(p, -1, axis=0)) / 2.0 - p)
    return p


def smooth_ring(xy: np.ndarray, mov: np.ndarray, how) -> np.ndarray:
    """Smooth the runs of movable vertices of a closed ring, pinning everything else."""
    pts, m = xy[:-1], mov[:-1]  # drop the repeated closing vertex
    n = len(pts)
    if n < 3 or not m.any():
        return xy
    if m.all():
        out = how(pts, closed=True)
        return np.vstack([out, out[:1]])
    # rotate so the ring starts on a pinned vertex, then every run is contiguous
    k = int(np.argmax(~m))
    pts, m = np.roll(pts, -k, axis=0), np.roll(m, -k)
    d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    pieces, pos = [], 0
    for s, e in zip(starts, ends):
        pieces.append(pts[pos:s])
        seg = np.vstack([pts[s - 1], pts[s:e], pts[e % n]])
        pieces.append(how(seg, closed=False)[1:-1])
        pos = e
    pieces.append(pts[pos:])
    out = np.vstack([p for p in pieces if len(p)])
    return np.vstack([out, out[:1]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stem",
        required=True,
        help="the part of the file name after aoi-<zone>_ and before .gpkg",
    )
    ap.add_argument("--method", choices=["chaikin", "taubin"], default="chaikin")
    ap.add_argument(
        "--iterations",
        type=int,
        default=2,
        help="chaikin 2, taubin 8 (the delivered defaults)",
    )
    ap.add_argument(
        "--pre-simplify",
        type=float,
        default=0.0,
        help="coverage_simplify by this tolerance first (0 = off). Corner cutting on the raw "
        "50 m staircase only rounds each step; simplifying first gives a real curve",
    )
    ap.add_argument("--lam", type=float, default=0.5, help="taubin lambda")
    ap.add_argument("--mu", type=float, default=-0.53, help="taubin mu")
    ap.add_argument("--in-dir", type=Path, default=WORK)
    ap.add_argument("--out-dir", type=Path, default=WORK)
    ap.add_argument("--out-stem", default=None)
    ap.add_argument(
        "--check-coverage",
        action="store_true",
        help="verify input and output are clean coverages",
    )
    ap.add_argument(
        "--debug", action="store_true", help="report the polygons whose area moved most"
    )
    ap.add_argument(
        "--no-densify",
        dest="densify",
        action="store_false",
        help="skip putting a vertex on every grid point first; only safe if the two sides of "
        "every shared edge already carry identical vertices",
    )
    ap.add_argument(
        "--nodata-raster",
        type=Path,
        default=None,
        help="the raster the zones were vectorized from; pins every vertex whose corner touches "
        "a nodata cell, i.e. the coverage's outer ring. Cheap replacement for --pin-outer",
    )
    ap.add_argument(
        "--pin-outer",
        action="store_true",
        help="also pin every vertex on the coverage's outer ring. Needed when the input is a "
        "clipped test extract, whose straight cut edges run along the raster grid and would "
        "otherwise be smoothed like zone boundaries. Nationally the outer ring is the "
        "coastline, whose vertices are never on the grid, so it costs a union for nothing",
    )
    a = ap.parse_args()
    t0 = time.time()

    def how(p, closed):
        if a.method == "chaikin":
            return (
                chaikin_closed(p, a.iterations)
                if closed
                else chaikin_open(p, a.iterations)
            )
        return (taubin_closed if closed else taubin_open)(p, a.iterations, a.lam, a.mu)

    polys, cls = [], []
    for c, zone in ZONES.items():
        g = gpd.read_file(
            a.in_dir / f"aoi-{zone}_{a.stem}.gpkg",
            layer=zone,
            columns=[],
            engine="pyogrio",
        ).geometry.to_numpy()
        polys.append(g)
        cls.append(np.full(len(g), c, np.int16))
        print(
            f"{zone}: {len(g):,} polygons, {shapely.area(g).sum() / 1e6:,.2f} km²",
            flush=True,
        )
    polys, cls = np.concatenate(polys), np.concatenate(cls)
    v0 = int(shapely.get_num_coordinates(polys).sum())
    a0 = shapely.area(polys).sum()
    print(
        f"coverage: {len(polys):,} polygons, {v0:,} vertices, {a0 / 1e6:,.4f} km² [{time.time() - t0:,.0f} s]",
        flush=True,
    )
    if a.densify:
        dens = np.empty(len(polys), dtype=object)
        for i, g in enumerate(polys):
            rings = [shapely.get_exterior_ring(g)] + [
                shapely.get_interior_ring(g, j)
                for j in range(shapely.get_num_interior_rings(g))
            ]
            new = [
                shapely.linearrings(densify_ring(shapely.get_coordinates(r)))
                for r in rings
            ]
            dens[i] = shapely.polygons(new[0], holes=new[1:] or None)
        polys = dens
        print(
            f"densified to the {CELL:g} m grid: {int(shapely.get_num_coordinates(polys).sum()):,} vertices, "
            f"{shapely.area(polys).sum() / 1e6:,.4f} km² [{time.time() - t0:,.0f} s]",
            flush=True,
        )

    if a.check_coverage:
        print(
            f"input coverage_is_valid: {shapely.coverage_is_valid(polys)} [{time.time() - t0:,.0f} s]",
            flush=True,
        )

    if a.pre_simplify > 0:
        polys = shapely.coverage_simplify(
            polys, tolerance=a.pre_simplify, simplify_boundary=False
        )
        print(
            f"pre-simplified at {a.pre_simplify:g} m: "
            f"{int(shapely.get_num_coordinates(polys).sum()):,} vertices [{time.time() - t0:,.0f} s]",
            flush=True,
        )

    # A vertex may move only if it is on the raster grid (zone boundary, not coast) and on a shared
    # edge. The masks follow the vertex order of get_coordinates, as the ring loop below does.
    xy_all, pidx = shapely.get_coordinates(polys, return_index=True)
    key = np.round(xy_all * 1e4).astype(np.int64)  # 0.1 mm grid
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    grid = on_grid(xy_all)
    # A vertex occurring twice is on a shared edge only if its occurrences are in two polygons of
    # different classes; otherwise it is a corner touch, and moving it would open a gap.
    twice = np.nonzero(cnt[inv] == 2)[0]
    pair = twice[np.argsort(inv[twice], kind="stable")]
    first, second = pair[0::2], pair[1::2]
    real_edge = (pidx[first] != pidx[second]) & (cls[pidx[first]] != cls[pidx[second]])
    shared = np.zeros(len(xy_all), bool)
    shared[first[real_edge]] = True
    shared[second[real_edge]] = True
    movable_all = grid & shared
    del key, inv, cnt, twice, pair
    if a.nodata_raster is not None:
        # A vertex is on the coverage's outer ring exactly when one of the four raster cells meeting
        # at that corner is nodata. Vertices are still cell corners here: VW only deletes vertices.
        with rasterio.open(a.nodata_raster) as ds:
            arr, nod, T = ds.read(1), ds.nodata, ds.transform
        idx = np.nonzero(movable_all)[0]
        col = np.rint((xy_all[idx, 0] - T.c) / T.a).astype(np.int64)
        row = np.rint((xy_all[idx, 1] - T.f) / T.e).astype(np.int64)
        edge = np.zeros(len(idx), bool)
        for dr, dc in ((-1, -1), (-1, 0), (0, -1), (0, 0)):
            r, c = row + dr, col + dc
            ok = (r >= 0) & (r < arr.shape[0]) & (c >= 0) & (c < arr.shape[1])
            edge |= ~ok  # outside the raster counts as nodata
            edge[ok] |= arr[r[ok], c[ok]] == nod
        movable_all[idx[edge]] = False
        print(
            f"pinned {int(edge.sum()):,} vertices on the coverage's outer ring (nodata neighbours) "
            f"[{time.time() - t0:,.0f} s]",
            flush=True,
        )
    elif a.pin_outer:
        outer = shapely.boundary(shapely.union_all(polys))
        shapely.prepare(outer)
        idx = np.nonzero(movable_all)[0]
        on_outer = shapely.intersects(outer, shapely.points(xy_all[idx]))
        movable_all[idx[on_outer]] = False
        print(
            f"pinned {int(on_outer.sum()):,} vertices lying on the coverage's outer ring "
            f"[{time.time() - t0:,.0f} s]",
            flush=True,
        )
    print(
        f"vertices: {len(xy_all):,}, on the raster grid {int(grid.sum()):,}, "
        f"movable (grid + on a shared edge between two zones) {int(movable_all.sum()):,}; "
        f"corner touches pinned {int((grid & (~shared)).sum()):,} [{time.time() - t0:,.0f} s]",
        flush=True,
    )

    out = np.empty(len(polys), dtype=object)
    changed, pos = 0, 0
    for i, g in enumerate(polys):
        rings = [shapely.get_exterior_ring(g)] + [
            shapely.get_interior_ring(g, j)
            for j in range(shapely.get_num_interior_rings(g))
        ]
        new_rings, touched = [], False
        for r in rings:
            xy = shapely.get_coordinates(r)
            mov = movable_all[pos : pos + len(xy)]
            pos += len(xy)
            if mov.any():
                xy = smooth_ring(xy, mov, how)
                touched = True
            new_rings.append(shapely.linearrings(xy))
        out[i] = (
            shapely.polygons(new_rings[0], holes=new_rings[1:] or None)
            if touched
            else g
        )
        changed += touched
        if (i + 1) % 50000 == 0:
            print(
                f"  {i + 1:,}/{len(polys):,} polygons [{time.time() - t0:,.0f} s]",
                flush=True,
            )
    assert pos == len(xy_all), (
        f"ring masks misaligned: consumed {pos:,} of {len(xy_all):,} vertices"
    )
    v1 = int(shapely.get_num_coordinates(out).sum())
    a1 = shapely.area(out).sum()
    print(
        f"\n{a.method} x{a.iterations}: {changed:,} polygons changed, {v1:,} vertices "
        f"({v1 / v0:.2f}x), total area {a1 / 1e6:,.4f} km² (change {(a1 - a0):+,.1f} m²) "
        f"[{time.time() - t0:,.0f} s]",
        flush=True,
    )
    if a.debug:
        d = shapely.area(out) - shapely.area(polys)
        order = np.argsort(-np.abs(d))[:8]
        print("\nbiggest per-polygon area changes:", flush=True)
        for i in order:
            b = shapely.bounds(polys[i])
            nh = shapely.get_num_interior_rings(polys[i])
            print(
                f"    {ZONES[cls[i]]:>13} {d[i]:>12,.1f} m²  holes {nh:>3}  "
                f"area {shapely.area(polys[i]) / 1e4:>10,.1f} ha  at x={b[0]:.0f}-{b[2]:.0f} y={b[1]:.0f}-{b[3]:.0f}",
                flush=True,
            )
        print(
            f"    total loss on polygons with holes: "
            f"{d[shapely.get_num_interior_rings(polys) > 0].sum():,.1f} m²; without holes: "
            f"{d[shapely.get_num_interior_rings(polys) == 0].sum():,.1f} m²",
            flush=True,
        )

    if a.check_coverage:
        print(
            f"output coverage_is_valid: {shapely.coverage_is_valid(out)} [{time.time() - t0:,.0f} s]",
            flush=True,
        )
        # the coast is the outer ring of the coverage: its union must come back unchanged, and the
        # total area must be conserved, since every shared edge moves identically on both sides
        u0, u1 = (
            shapely.area(shapely.union_all(polys)),
            shapely.area(shapely.union_all(out)),
        )
        print(
            f"union (the coastline): {u0 / 1e6:,.4f} -> {u1 / 1e6:,.4f} km² "
            f"(change {u1 - u0:+,.1f} m²) [{time.time() - t0:,.0f} s]",
            flush=True,
        )

    stem = a.out_stem or f"{a.stem}_{a.method}{a.iterations}"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for c, zone in ZONES.items():
        g = out[cls == c]
        g = g[shapely.area(g) > 0]
        gdf = gpd.GeoDataFrame(
            {"class": c, "zone": zone, "area_m2": np.round(shapely.area(g), 2)},
            geometry=g,
            crs=CRS,
        ).sort_values("area_m2", ascending=False)
        name = f"aoi-{zone}_{stem}.gpkg"
        (a.out_dir / name).unlink(missing_ok=True)
        gdf.to_file(a.out_dir / name, layer=zone, driver="GPKG", engine="pyogrio")
        print(
            f"    {zone}: {len(gdf):,} polygons, {shapely.area(g).sum() / 1e6:,.2f} km² -> {name}",
            flush=True,
        )
    print(f"\ndone [{time.time() - t0:,.0f} s]", flush=True)


if __name__ == "__main__":
    main()
