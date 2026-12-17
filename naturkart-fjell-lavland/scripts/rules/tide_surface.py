"""Highest astronomical tide (HAT, m above NN2000) as a surface on a 10 m grid.

The table of tide levels has the columns lat, lon (WGS84) and hat_m. The levels go to 1 km nodes by inverse distance
weighting (power 2, the 4 nearest points) and from the nodes to the cells by bilinear interpolation. The grid is that
of the distance to salt water; the surface is NaN at 5 km or more from salt water. Output: float32, nodata NaN.

    uv run python scripts/rules/tide_surface.py --levels data/lavland/postprocess/hat_levels.csv \
        --dist-salt dist_sea.tif --output hat.tif
"""

import sys
from pathlib import Path

import click
import numpy as np
import pandas as pd
import rasterio
from loguru import logger
from rasterio.warp import transform as project
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

NODE = 1000.0
MAX_DIST_SALT = 5000


@click.command()
@click.option("--levels", "levels_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option(
    "--dist-salt", "dist_salt_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True
)
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(levels_path: Path, dist_salt_path: Path, output: Path) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    with rasterio.open(dist_salt_path) as src:
        dist_salt = src.read(1)
        crs, transform, bounds, (height, width) = src.crs, src.transform, src.bounds, src.shape
    levels = pd.read_csv(levels_path).dropna(subset=["hat_m"])
    px, py = project("EPSG:4326", crs, levels.lon.to_numpy(), levels.lat.to_numpy())
    logger.info(f"{len(levels)} tide levels, {levels.hat_m.min():.2f} to {levels.hat_m.max():.2f} m")

    # nodes at x, y = 500 + 1000 k, one ring beyond the raster
    gx = np.arange(np.floor(bounds.left / NODE) * NODE - NODE / 2, bounds.right + NODE, NODE)
    gy = np.arange(np.floor(bounds.bottom / NODE) * NODE - NODE / 2, bounds.top + NODE, NODE)
    xx, yy = np.meshgrid(gx, gy)
    # a list of ranks keeps the neighbour axis when the table has a single level
    ranks = list(range(1, min(4, len(levels)) + 1))
    dist, nearest = cKDTree(np.c_[px, py]).query(np.c_[xx.ravel(), yy.ravel()], k=ranks)
    weight = 1 / np.maximum(dist, 1) ** 2
    nodes = ((weight * levels.hat_m.to_numpy()[nearest]).sum(1) / weight.sum(1)).reshape(xx.shape)

    cx = bounds.left + (np.arange(width) + 0.5) * transform.a
    cy = bounds.top - (np.arange(height) + 0.5) * transform.a
    cy, cx = np.meshgrid(cy, cx, indexing="ij")
    hat = RegularGridInterpolator((gy, gx), nodes)(np.c_[cy.ravel(), cx.ravel()]).reshape(height, width)
    hat = hat.astype(np.float32)
    hat[dist_salt >= MAX_DIST_SALT] = np.nan

    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        dtype="float32",
        nodata=np.nan,
        count=1,
        height=height,
        width=width,
        crs=crs,
        transform=transform,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="zstd",
        zstd_level=1,
        predictor=3,
    ) as dst:
        dst.write(hat, 1)
    logger.info(f"wrote {output}")


if __name__ == "__main__":
    main()
