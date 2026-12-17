# /// script
# requires-python = ">=3.12"
# dependencies = ["click", "geopandas", "loguru", "numba", "numpy", "pyogrio", "rasterio", "scikit-image"]
# ///
"""Depth to water (cm): least cumulative slope x distance from each cell to a flow channel or to water.

Flow channels are the cells with 1 ha or more of upstream area on the DTM (priority-flood + epsilon conditioning,
multiple-flow-direction accumulation with exponent 1.1); cells inside the optional water polygons are water.
The whole DTM is used and --bounds is the part that is written: give a DTM that reaches 2 km beyond it.
Output: uint8, 0-253 = depth in cm, 254 = 2.54 m or more, 255 = nodata.

    uv run scripts/rules/depth_to_water.py --dtm data/lavland/inputs/dtm.tif \
        --water data/lavland/postprocess/grunnkart_burn.gpkg --water-where "role = 'burn' AND class_id = 26" \
        --bounds 249744 6594744 252756 6597756 --output dtw.tif
"""

import heapq
import sys
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import rasterio
from loguru import logger
from numba import njit
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds
from skimage.graph import MCP_Geometric

CHANNEL_M2 = 10_000.0
EXPONENT = 1.1
CAP, NODATA = 254, 255
SQRT2 = 1.4142135623730951
# the 8 neighbours counter-clockwise from east: even = cardinal, odd = diagonal
DR = np.array([0, -1, -1, -1, 0, 1, 1, 1])
DC = np.array([1, 1, 0, -1, -1, -1, 0, 1])


@njit
def priority_flood_epsilon(z: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """DTM without sinks or flats (Barnes et al. 2014) and the flat indices of its valid cells, lowest first."""
    h, w = z.shape
    out = z.copy()
    closed = ~valid
    order = np.empty(valid.sum(), np.int64)
    n = 0
    heap = [(0.0, np.int64(0))]
    heap.pop()
    # the flood starts at the cells on the edge of the window or next to nodata
    for r in range(h):
        for c in range(w):
            if not valid[r, c]:
                continue
            seed = r == 0 or c == 0 or r == h - 1 or c == w - 1
            if not seed:
                for dr in range(-1, 2):
                    for dc in range(-1, 2):
                        if not valid[r + dr, c + dc]:
                            seed = True
            if seed:
                closed[r, c] = True
                heapq.heappush(heap, (out[r, c], np.int64(r * w + c)))
    while heap:
        zc, i = heapq.heappop(heap)
        order[n] = i
        n += 1
        r, c = i // w, i % w
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                rr, cc = r + dr, c + dc
                if rr < 0 or cc < 0 or rr >= h or cc >= w or closed[rr, cc]:
                    continue
                closed[rr, cc] = True
                # at least one float step above the cell it is flooded from, so every cell keeps a way down
                if out[rr, cc] <= zc:
                    out[rr, cc] = np.nextafter(zc, np.inf)
                heapq.heappush(heap, (out[rr, cc], np.int64(rr * w + cc)))
    return out, order[:n]


@njit
def mfd_accumulate(zf: np.ndarray, valid: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Upstream area in cells; a cell passes its area on to all lower neighbours (Freeman 1991)."""
    h, w = zf.shape
    acc = np.zeros(h * w)
    t = np.empty(8)
    for j in range(order.size - 1, -1, -1):
        i = order[j]
        acc[i] += 1.0
        r, c = i // w, i % w
        tmax = 0.0
        for k in range(8):
            rr, cc = r + DR[k], c + DC[k]
            t[k] = 0.0
            if 0 <= rr < h and 0 <= cc < w and valid[rr, cc] and zf[rr, cc] < zf[r, c]:
                t[k] = (zf[r, c] - zf[rr, cc]) / (SQRT2 if k % 2 else 1.0)
                tmax = max(tmax, t[k])
        if tmax == 0.0:
            continue
        total = 0.0
        for k in range(8):
            if t[k] > 0.0:
                # relative to the steepest neighbour, so the tiny slopes of filled flats do not underflow
                t[k] = (0.354 if k % 2 else 0.5) * (t[k] / tmax) ** EXPONENT
                total += t[k]
        for k in range(8):
            if t[k] > 0.0:
                acc[(r + DR[k]) * w + c + DC[k]] += acc[i] * t[k] / total
    return acc


def horn_slope(dem: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Slope as rise per cell; inf (impassable) on nodata and the cells next to it."""
    zp = np.pad(np.where(valid, dem, np.nan), 1, mode="edge")
    dzdx = ((zp[:-2, 2:] + 2 * zp[1:-1, 2:] + zp[2:, 2:]) - (zp[:-2, :-2] + 2 * zp[1:-1, :-2] + zp[2:, :-2])) / 8
    dzdy = ((zp[2:, :-2] + 2 * zp[2:, 1:-1] + zp[2:, 2:]) - (zp[:-2, :-2] + 2 * zp[:-2, 1:-1] + zp[:-2, 2:])) / 8
    slope = np.hypot(dzdx, dzdy)
    slope[~np.isfinite(slope)] = np.inf
    return slope


@click.command()
@click.option("--dtm", "dtm_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--water", "water_path", type=click.Path(exists=True, path_type=Path), help="Water polygons.")
@click.option("--water-where", help="SQL filter on the water layer.")
@click.option("--bounds", type=float, nargs=4, help="Part to write: west south east north (default: all).")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(
    dtm_path: Path,
    water_path: Path | None,
    water_where: str | None,
    bounds: tuple[float, float, float, float] | None,
    output: Path,
) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    with rasterio.open(dtm_path) as src:
        dem = src.read(1).astype(np.float64)
        valid = (dem != src.nodata) & np.isfinite(dem)
        transform, crs, dtm_bounds = src.transform, src.crs, src.bounds
        window = from_bounds(*(bounds or dtm_bounds), transform).round_offsets().round_lengths()
        window = window.intersection(Window(0, 0, src.width, src.height))
        out_transform = src.window_transform(window)
    logger.info(f"DTM {dem.shape[1]} x {dem.shape[0]} cells, {valid.mean():.1%} valid")

    zf, order = priority_flood_epsilon(np.where(valid, dem, 0.0), valid)
    acc = mfd_accumulate(zf, valid, order).reshape(dem.shape)
    sources = valid & (acc >= CHANNEL_M2 / abs(transform.a * transform.e))
    logger.info(f"{int(sources.sum())} channel cells")

    if water_path is not None:
        water = gpd.read_file(water_path, bbox=tuple(dtm_bounds), where=water_where)
        if water.crs != crs:
            raise click.ClickException(f"water layer CRS {water.crs} differs from the DTM CRS {crs}")
        if len(water):
            cells = rasterize(water.geometry, out_shape=dem.shape, transform=transform, dtype=np.uint8) == 1
            sources |= cells & valid
        logger.info(f"{len(water)} water polygons, {int(sources.sum())} channel and water cells")

    # a step costs its length times the mean slope of its two cells; sources cost 0
    cost, _ = MCP_Geometric(horn_slope(dem, valid), fully_connected=True).find_costs(np.argwhere(sources))
    dtw = np.full(dem.shape, NODATA, np.uint8)
    ok = valid & np.isfinite(cost)
    dtw[ok] = np.minimum(np.round(cost[ok] * 100), CAP).astype(np.uint8)

    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        dtype="uint8",
        nodata=NODATA,
        count=1,
        height=window.height,
        width=window.width,
        crs=crs,
        transform=out_transform,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="zstd",
        zstd_level=1,
        predictor=2,
    ) as dst:
        dst.write(dtw[window.toslices()], 1)
    logger.info(f"wrote {output}")


if __name__ == "__main__":
    main()
