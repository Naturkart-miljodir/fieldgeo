"""Height above the treeline (m): the DTM minus the treeline surface, resampled bilinearly to the DTM grid.

Inputs: a DTM and the treeline surface (m above sea level, band 1). --bounds is the part of the DTM that is written.
Output: int16 metres, -32768 = nodata (no DTM or no treeline surface).

    uv run python scripts/rules/height_above_treeline.py --dtm data/fjell/inputs/dtm.tif \
        --treeline data/fjell/postprocess/treeline.tif --bounds 510494 7380994 513506 7384006 \
        --output height_above_treeline.tif
"""

import sys
from pathlib import Path

import click
import numpy as np
import rasterio
from loguru import logger
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds

NODATA = -32768


@click.command()
@click.option("--dtm", "dtm_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option(
    "--treeline", "treeline_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True
)
@click.option("--bounds", type=float, nargs=4, help="Part to write: west south east north (default: all).")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(dtm_path: Path, treeline_path: Path, bounds: tuple[float, float, float, float] | None, output: Path) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    with rasterio.open(dtm_path) as src:
        window = from_bounds(*(bounds or src.bounds), src.transform).round_offsets().round_lengths()
        z = src.read(1, window=window, boundless=True, fill_value=src.nodata)
        valid = (z != src.nodata) & np.isfinite(z)
        transform, crs = src.window_transform(window), src.crs

    treeline = np.full(z.shape, np.nan, np.float32)
    with rasterio.open(treeline_path) as src:
        reproject(
            rasterio.band(src, 1),
            treeline,
            dst_transform=transform,
            dst_crs=crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    hat = z - treeline
    ok = valid & np.isfinite(hat)
    out = np.where(ok, np.rint(np.clip(hat, -32767, 32767)), NODATA).astype(np.int16)
    logger.info(f"{ok.mean():.1%} of the cells valid")

    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        dtype="int16",
        nodata=NODATA,
        count=1,
        height=z.shape[0],
        width=z.shape[1],
        crs=crs,
        transform=transform,
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="zstd",
        zstd_level=1,
        predictor=2,
    ) as dst:
        dst.write(out, 1)
    logger.info(f"wrote {output}")


if __name__ == "__main__":
    main()
