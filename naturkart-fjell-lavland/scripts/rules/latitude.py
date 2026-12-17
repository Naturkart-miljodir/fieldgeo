"""Latitude (degrees north, WGS84) of each cell centre on a 1 km grid in EPSG:25833.

Output: float32, nodata NaN.

    uv run python scripts/rules/latitude.py --bounds 249744 6594744 252756 6597756 --output latitude.tif
"""

import sys
from pathlib import Path

import click
import numpy as np
import rasterio
from loguru import logger
from rasterio.transform import from_origin
from rasterio.warp import transform as project

RES = 1000
CRS = "EPSG:25833"


@click.command()
@click.option("--bounds", type=float, nargs=4, required=True, help="West south east north, widened to whole km.")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(bounds: tuple[float, float, float, float], output: Path) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    west, south = (float(np.floor(v / RES) * RES) for v in bounds[:2])
    east, north = (float(np.ceil(v / RES) * RES) for v in bounds[2:])
    x, y = np.meshgrid(np.arange(west + RES / 2, east, RES), np.arange(north - RES / 2, south, -RES))
    _, lat = project(CRS, "EPSG:4326", x.ravel(), y.ravel())

    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        dtype="float32",
        nodata=np.nan,
        count=1,
        height=x.shape[0],
        width=x.shape[1],
        crs=CRS,
        transform=from_origin(west, north, RES, RES),
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="zstd",
        zstd_level=1,
        predictor=3,
    ) as dst:
        dst.write(np.asarray(lat, np.float32).reshape(x.shape), 1)
    logger.info(f"wrote {output}: {x.shape[1]} x {x.shape[0]} cells")


if __name__ == "__main__":
    main()
