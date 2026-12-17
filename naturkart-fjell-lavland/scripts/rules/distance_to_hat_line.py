"""Distance to the HAT line (m) on a 2 m grid: the line where the terrain meets the highest astronomical tide (HAT).

The shore is the salt water (distance to salt water 0) plus the ground at or below the tide surface that connects to
it (8 neighbours); low ground behind higher ground is not shore. The DTM is averaged to 2 m and the tide surface read
bilinearly. Value: distance to the nearest shore cell, 0 on the shore. The grid covers the tide surface raster; shore
outside it is not seen. Output: uint8, capped at 254, nodata 255.

    uv run python scripts/rules/distance_to_hat_line.py --dtm data/lavland/inputs/dtm.tif --hat hat.tif \
        --dist-salt dist_sea.tif --output dist_hat_line.tif
"""

import sys
from pathlib import Path

import click
import numpy as np
import rasterio
from loguru import logger
from rasterio.coords import BoundingBox
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt, label

RES = 2.0
CAP, NODATA = 254, 255


def read(path: Path, bounds: BoundingBox, shape: tuple[int, int], resampling: Resampling) -> np.ma.MaskedArray:
    """Band 1 of a raster on the output grid, resampled from the full resolution."""
    with rasterio.open(path, OVERVIEW_LEVEL="NONE") as src:
        window = from_bounds(*bounds, src.transform)
        return src.read(1, window=window, out_shape=shape, resampling=resampling, masked=True, boundless=True)


@click.command()
@click.option("--dtm", "dtm_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--hat", "hat_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option(
    "--dist-salt", "dist_salt_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True
)
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(dtm_path: Path, hat_path: Path, dist_salt_path: Path, output: Path) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    with rasterio.open(hat_path) as src:
        bounds, crs = src.bounds, src.crs
    shape = (round((bounds.top - bounds.bottom) / RES), round((bounds.right - bounds.left) / RES))
    dem = read(dtm_path, bounds, shape, Resampling.average).filled(np.inf)
    hat = read(hat_path, bounds, shape, Resampling.bilinear).filled(np.nan)
    salt = (read(dist_salt_path, bounds, shape, Resampling.nearest) == 0).filled(False)

    # a NaN tide level compares False
    low, _ = label((dem <= hat) | salt, structure=np.ones((3, 3), bool))
    shore = np.isin(low, np.unique(low[salt]))
    dist = distance_transform_edt(~shore, sampling=RES) if shore.any() else np.full(shape, CAP)
    logger.info(f"{shape[1]} x {shape[0]} cells: {salt.sum()} salt water, {shore.sum()} shore")

    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        dtype="uint8",
        nodata=NODATA,
        count=1,
        height=shape[0],
        width=shape[1],
        crs=crs,
        transform=from_origin(bounds.left, bounds.top, RES, RES),
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="zstd",
        zstd_level=1,
        predictor=2,
    ) as dst:
        dst.write(np.minimum(np.round(dist), CAP).astype(np.uint8), 1)
    logger.info(f"wrote {output}")


if __name__ == "__main__":
    main()
