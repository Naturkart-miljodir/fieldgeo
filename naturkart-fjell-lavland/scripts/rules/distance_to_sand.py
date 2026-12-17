"""Distance (m) to sand in NGU's superficial deposits map ("Løsmasser"), for the NA-TE01 sanddynemark rule.

Sand stands for the deposit types of glacial rivers, shores, sea and fjord, rivers, floods and wind (SAND_CODES). The
LosmasseFlate polygons are rasterised on a 10 m grid by cell centre; the distance is capped at 5 km and is nodata
where the map names no deposit type, so the rule leaves those cells alone. Sand outside the polygons is not seen: a
distance is exact up to the margin by which the polygons reach beyond --bounds.
Output: uint16 metres, 65535 = nodata.

    uv run python scripts/rules/distance_to_sand.py --ngu data/lavland/postprocess/ngu_losmasser.gpkg \
        --bounds 249744 6594744 252756 6597756 --output dist_sand.tif
"""

import sys
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import rasterio
from loguru import logger
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy.ndimage import distance_transform_edt

CRS = "EPSG:25833"
CELL, CAP, NODATA = 10, 5000, 65535
# losmassetype: glacial river (20-22), lake shore (37), sea, fjord and sea shore (40-43), river (50), flood (53-57),
# wind (60)
SAND_CODES = (20, 21, 22, 37, 40, 41, 42, 43, 50, 53, 54, 55, 56, 57, 60)
UNKNOWN_CODES = (0, NODATA)  # "Ikke angitt" and cells without a polygon


@click.command()
@click.option("--ngu", "ngu_path", type=click.Path(exists=True, path_type=Path), required=True, help="NGU Løsmasser.")
@click.option("--bounds", type=float, nargs=4, required=True, help="West south east north, widened to whole 10 m.")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(ngu_path: Path, bounds: tuple[float, float, float, float], output: Path) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    west, south = (float(np.floor(v / CELL) * CELL) for v in bounds[:2])
    east, north = (float(np.ceil(v / CELL) * CELL) for v in bounds[2:])
    padded = (west - CAP, south - CAP, east + CAP, north + CAP)
    ngu = gpd.read_file(ngu_path, layer="LosmasseFlate", bbox=padded, columns=["losmassetype"])
    if ngu.crs != CRS:
        raise click.ClickException(f"{ngu_path} is in {ngu.crs}, expected {CRS}")
    logger.info(f"{len(ngu)} deposit polygons")

    shape = (round((north - south) / CELL) + 2 * (CAP // CELL), round((east - west) / CELL) + 2 * (CAP // CELL))
    codes = np.full(shape, NODATA, np.uint16)
    if len(ngu):
        shapes = zip(ngu.geometry, ngu.losmassetype.astype(int))
        transform = from_origin(padded[0], padded[3], CELL, CELL)
        codes = rasterize(shapes, out_shape=shape, transform=transform, fill=NODATA, dtype="uint16")

    sand = np.isin(codes, SAND_CODES)
    dist = np.full(shape, CAP, np.uint16)
    if sand.any():
        dist = np.minimum(np.rint(distance_transform_edt(~sand) * CELL), CAP).astype(np.uint16)
    dist[np.isin(codes, UNKNOWN_CODES)] = NODATA
    core = slice(CAP // CELL, -(CAP // CELL))
    dist = dist[core, core]
    logger.info(f"{(dist != NODATA).mean():.1%} valid, {(dist == 0).mean():.1%} sand")

    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        dtype="uint16",
        nodata=NODATA,
        count=1,
        height=dist.shape[0],
        width=dist.shape[1],
        crs=CRS,
        transform=from_origin(west, north, CELL, CELL),
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="zstd",
        zstd_level=1,
        predictor=2,
    ) as dst:
        dst.write(dist, 1)
    logger.info(f"wrote {output}")


if __name__ == "__main__":
    main()
