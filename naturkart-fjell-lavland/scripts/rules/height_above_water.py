"""Height above the nearest water (m) on a 10 m grid, with the tide surface as the level of the sea.

The mean DTM height of a cell minus the level of the nearest water cell: 0 for the sea, its own mean DTM height for a
lake or river. Where the sea is at least as near as a lake or river, the highest astronomical tide (HAT) at the cell is
subtracted too. NaN beyond 5 km from water. Water polygons as in distance_to_water.py; the grid is that of the tide
surface, and water outside it is not seen. Output: float32, rounded to 0.01, nodata NaN.

    uv run python scripts/rules/height_above_water.py --water data/lavland/postprocess/grunnkart_burn.gpkg \
        --dtm data/lavland/inputs/dtm.tif --hat hat.tif --output height_above_water.tif
"""

import sys
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import rasterio
from affine import Affine
from loguru import logger
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from scipy.ndimage import distance_transform_edt

MAX_DIST = 5000
CODE_COLUMN = "okosystemtype_kode"
SEA_CODES = ["1200"]
FRESH_CODES = ["0810", "0820", "0910", "0920"]


def water_mask(water: gpd.GeoDataFrame, codes: list[str], shape: tuple[int, int], transform: Affine) -> np.ndarray:
    """Cells whose centre lies in a polygon with one of the codes."""
    geoms = water.geometry[water[CODE_COLUMN].isin(codes)]
    if geoms.empty:
        return np.zeros(shape, bool)
    return rasterize(geoms, out_shape=shape, transform=transform, dtype=np.uint8) == 1


def mean_height(dtm_path: Path, bounds: tuple[float, float, float, float], shape: tuple[int, int]) -> np.ndarray:
    """Mean of the valid DTM cells in each grid cell; NaN where there are none."""
    with rasterio.open(dtm_path) as src:
        window = from_bounds(*bounds, src.transform).round_offsets().round_lengths()
        dem = np.ma.masked_invalid(src.read(1, window=window, boundless=True, masked=True))
    factor = dem.shape[0] // shape[0]
    blocks = dem.astype(np.float64).reshape(shape[0], factor, shape[1], factor)
    return blocks.mean(axis=(1, 3)).filled(np.nan).astype(np.float32)


def rounded_distance(mask: np.ndarray, res: float) -> np.ndarray:
    """Distance (whole m) from each cell centre to the nearest True cell; inf without one."""
    if not mask.any():
        return np.full(mask.shape, np.inf)
    return np.rint(distance_transform_edt(~mask, sampling=res))


@click.command()
@click.option("--water", "water_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--dtm", "dtm_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--hat", "hat_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(water_path: Path, dtm_path: Path, hat_path: Path, output: Path) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    with rasterio.open(hat_path) as src:
        hat = src.read(1, masked=True).filled(np.nan)
        crs, transform, bounds, shape = src.crs, src.transform, tuple(src.bounds), src.shape
    water = gpd.read_file(water_path, bbox=bounds, columns=[CODE_COLUMN])
    if water.crs != crs:
        raise click.ClickException(f"water layer CRS {water.crs} differs from the tide surface CRS {crs}")
    sea = water_mask(water, SEA_CODES, shape, transform)
    fresh = water_mask(water, FRESH_CODES, shape, transform)
    height = mean_height(dtm_path, bounds, shape)

    out = np.full(shape, np.nan, np.float32)
    if (sea | fresh).any():
        dist, nearest = distance_transform_edt(~(sea | fresh), sampling=transform.a, return_indices=True)
        level = np.where(sea, np.float32(0), height)
        out = np.round(height - level[tuple(nearest)], 2)
        out[dist > MAX_DIST] = np.nan
        sea_nearest = rounded_distance(sea, transform.a) <= rounded_distance(fresh, transform.a)
        shift = sea_nearest & np.isfinite(hat) & np.isfinite(out)
        out[shift] = np.round(out[shift] - hat[shift], 2)
        logger.info(f"{np.isfinite(out).sum()} of {out.size} cells have a height, {shift.sum()} above the tide surface")

    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        dtype="float32",
        nodata=np.nan,
        count=1,
        height=shape[0],
        width=shape[1],
        crs=crs,
        transform=transform,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="zstd",
        zstd_level=1,
        predictor=3,
    ) as dst:
        dst.write(out, 1)
    logger.info(f"wrote {output}")


if __name__ == "__main__":
    main()
