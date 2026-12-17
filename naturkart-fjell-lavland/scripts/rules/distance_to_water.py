"""Distance to salt water and distance to any water (m) on a 10 m grid.

The water polygons carry the økosystemtype code of Nasjonalt grunnkart for arealanalyse in okosystemtype_kode: 1200 is
the sea, 0810 and 0820 are rivers, 0910 and 0920 lakes. Salt water is the sea plus the lake and river cells at 1 m or
lower in the DTM that connect to it, across gaps of up to 4 cells. Water outside --bounds is not seen: let the bounds
reach 5 km beyond the area that is used. Outputs: uint16, capped at 5000, nodata 65535.

    uv run python scripts/rules/distance_to_water.py --water data/lavland/postprocess/grunnkart_burn.gpkg \
        --dtm data/lavland/inputs/dtm.tif --bounds 249744 6594744 252756 6597756 \
        --output-salt dist_sea.tif --output-any dist_water.tif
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
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from scipy.ndimage import binary_dilation, distance_transform_edt, label

RES = 10
CAP, NODATA = 5000, 65535
CODE_COLUMN = "okosystemtype_kode"
SEA_CODES = ["1200"]
FRESH_CODES = ["0810", "0820", "0910", "0920"]
SALT_MAX_HEIGHT = 1.0
SALT_JOIN_CELLS = 2
EIGHT = np.ones((3, 3), bool)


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


def capped_distance(mask: np.ndarray) -> np.ndarray:
    """Distance (m) from each cell centre to the nearest True cell, capped."""
    if not mask.any():
        return np.full(mask.shape, CAP, np.uint16)
    return np.minimum(np.rint(distance_transform_edt(~mask, sampling=RES)), CAP).astype(np.uint16)


@click.command()
@click.option("--water", "water_path", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--dtm", "dtm_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--bounds", type=float, nargs=4, required=True, help="West south east north, widened to whole 10 m.")
@click.option("--output-salt", type=click.Path(dir_okay=False, path_type=Path), required=True)
@click.option("--output-any", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(
    water_path: Path,
    dtm_path: Path,
    bounds: tuple[float, float, float, float],
    output_salt: Path,
    output_any: Path,
) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    west, south = (float(np.floor(v / RES) * RES) for v in bounds[:2])
    east, north = (float(np.ceil(v / RES) * RES) for v in bounds[2:])
    shape = (round((north - south) / RES), round((east - west) / RES))
    transform = from_origin(west, north, RES, RES)
    with rasterio.open(dtm_path) as src:
        crs = src.crs

    water = gpd.read_file(water_path, bbox=(west, south, east, north), columns=[CODE_COLUMN])
    if water.crs != crs:
        raise click.ClickException(f"water layer CRS {water.crs} differs from the DTM CRS {crs}")
    sea = water_mask(water, SEA_CODES, shape, transform)
    fresh = water_mask(water, FRESH_CODES, shape, transform)

    # low lakes and rivers count as salt water when they connect to the sea
    low = fresh & (mean_height(dtm_path, (west, south, east, north), shape) <= SALT_MAX_HEIGHT)
    joined, _ = label(binary_dilation(sea | low, EIGHT, iterations=SALT_JOIN_CELLS), EIGHT)
    salt = (sea | low) & np.isin(joined, np.unique(joined[sea]))
    logger.info(f"{shape[1]} x {shape[0]} cells: {sea.sum()} sea, {fresh.sum()} lake and river, {salt.sum()} salt")

    for path, mask in ((output_salt, salt), (output_any, sea | fresh)):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            dtype="uint16",
            nodata=NODATA,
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
            predictor=2,
        ) as dst:
            dst.write(capped_distance(mask), 1)
        logger.info(f"wrote {path}")


if __name__ == "__main__":
    main()
