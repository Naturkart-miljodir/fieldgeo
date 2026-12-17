#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["geopandas", "numpy", "pyogrio", "shapely>=2.1"]
# ///
"""Clean up and smooth the boundaries BETWEEN the zones, in vector space, leaving the coast untouched.

The three AOI layers together form a coverage: they tile the land with no gaps and no overlaps.

  1. minimum mapping unit (--mmu-ha, default 1 ha): a polygon smaller than that takes the class of
     the neighbouring polygon it shares the longest edge with, and is then dissolved into it.
     Smallest first. An islet with no land neighbour is never merged, however small.
  2. smoothing (--tolerance, default 100 m): shapely.coverage_simplify over the whole coverage, so a
     shared edge moves identically on both sides. simplify_boundary is off, so the outer ring (the
     coastline from the land mask) keeps every vertex.

Neither step changes the total area, only the split between the zones.

Run
  uv run --script smooth_zone_boundaries.py --check-coverage --validity          # test area
  uv run --script smooth_zone_boundaries.py --stem <national stem> --out-dir ... # national
"""

import argparse
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely

WORK = Path("/tmp/zones_landmask_aoi")
ZONES = {1: "lavland", 2: "overgangssone", 3: "fjell"}
CRS = "EPSG:25833"


def merge_slivers(polys: np.ndarray, cls: np.ndarray, mmu_m2: float) -> np.ndarray:
    """Class of every polygon after the small ones are given to the neighbour they share most with.

    Adjacency is read off shared vertices, not from intersecting boundaries, so the work per sliver
    is proportional to its own vertices. Shared vertices stand in for shared edge length.
    """
    area = shapely.area(polys)
    small = np.nonzero(area < mmu_m2)[0]
    if not len(small):
        print("    nothing below the minimum size", flush=True)
        return cls
    xy, pidx = shapely.get_coordinates(polys, return_index=True)
    key = np.round(xy * 1e4).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    inv_sorted = inv[order]
    ids = np.arange(inv.max() + 1)
    vstart, vend = (
        np.searchsorted(inv_sorted, ids),
        np.searchsorted(inv_sorted, ids, side="right"),
    )
    pstart = np.searchsorted(pidx, np.arange(len(polys)))  # pidx is ascending
    pend = np.searchsorted(pidx, np.arange(len(polys)), side="right")
    out = cls.copy()
    merged = 0
    for i in small[np.argsort(area[small])]:  # smallest first, so chains collapse
        counts: dict[int, int] = {}
        for v in inv[pstart[i] : pend[i]]:
            for j in pidx[order[vstart[v] : vend[v]]]:
                if j != i:
                    counts[int(j)] = counts.get(int(j), 0) + 1
        cand = [(n, j) for j, n in counts.items() if out[j] != out[i]]
        if not cand:
            continue  # an islet on its own: keep it, however small
        out[i] = out[max(cand)[1]]
        merged += 1
    print(
        f"    merged {merged:,} of {len(small):,} polygons below the minimum size "
        f"({len(small) - merged:,} kept: islets with no neighbour of another zone)",
        flush=True,
    )
    return out


def dissolve(polys: np.ndarray, cls: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Re-dissolve per class and explode, so reassigned slivers fuse with their new neighbour."""
    keep_p, keep_c = [], []
    for c in ZONES:
        g = polys[cls == c]
        if not len(g):
            continue
        parts = shapely.get_parts(shapely.union_all(g))
        parts = parts[shapely.area(parts) > 0]
        keep_p.append(parts)
        keep_c.append(np.full(len(parts), c, np.int16))
    return np.concatenate(keep_p), np.concatenate(keep_c)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--stem",
        required=True,
        help="the part of the file name after aoi-<zone>_ and before .gpkg",
    )
    ap.add_argument("--tolerance", type=float, default=100.0)
    ap.add_argument("--mmu-ha", type=float, default=1.0, help="0 = keep every polygon")
    ap.add_argument("--in-dir", type=Path, default=WORK)
    ap.add_argument("--out-dir", type=Path, default=WORK)
    ap.add_argument(
        "--out-stem", default=None, help="default: <stem> with the step tags appended"
    )
    ap.add_argument(
        "--check-coverage",
        action="store_true",
        help="verify the input is a clean coverage first",
    )
    ap.add_argument(
        "--validity",
        action="store_true",
        help="check is_valid on the output; safe on a test area, not on national layers",
    )
    a = ap.parse_args()
    t0 = time.time()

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
            f"{zone}: {len(g):,} polygons, {shapely.area(g).sum() / 1e6:,.2f} km², "
            f"{int(shapely.get_num_coordinates(g).sum()):,} vertices",
            flush=True,
        )
    polys = np.concatenate(polys)
    cls = np.concatenate(cls)
    v0 = int(shapely.get_num_coordinates(polys).sum())
    a0 = shapely.area(polys).sum()
    print(
        f"coverage: {len(polys):,} polygons, {v0:,} vertices, {a0 / 1e6:,.4f} km² "
        f"[{time.time() - t0:,.0f} s]",
        flush=True,
    )

    if a.check_coverage:
        print(
            f"coverage_is_valid: {shapely.coverage_is_valid(polys)} [{time.time() - t0:,.0f} s]",
            flush=True,
        )

    if a.mmu_ha > 0:
        print(f"minimum mapping unit {a.mmu_ha:g} ha:", flush=True)
        cls = merge_slivers(polys, cls, a.mmu_ha * 1e4)
        polys, cls = dissolve(polys, cls)
        print(
            f"    after dissolve: {len(polys):,} polygons, {shapely.area(polys).sum() / 1e6:,.4f} km² "
            f"[{time.time() - t0:,.0f} s]",
            flush=True,
        )

    if a.tolerance > 0:
        out = shapely.coverage_simplify(
            polys, tolerance=a.tolerance, simplify_boundary=False
        )
    else:
        out = polys  # --tolerance 0: minimum mapping unit only, boundaries left as they are
    v1 = int(shapely.get_num_coordinates(out).sum())
    a1 = shapely.area(out).sum()
    # is_valid is opt-in: on the national layers it needs too much memory
    bad = f"{int((~shapely.is_valid(out)).sum())}" if a.validity else "not checked"
    print(
        f"\nsmoothed at {a.tolerance:g} m: {v1:,} vertices ({100 * v1 / v0:.1f} % of the original), "
        f"total area {a1 / 1e6:,.4f} km² (change {(a1 - a0):+,.1f} m²), invalid {bad} "
        f"[{time.time() - t0:,.0f} s]",
        flush=True,
    )

    stem = a.out_stem or f"{a.stem}_smooth{int(a.tolerance)}m" + (
        f"-mmu{a.mmu_ha:g}ha" if a.mmu_ha > 0 else ""
    )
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
