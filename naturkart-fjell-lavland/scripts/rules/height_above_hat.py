"""Height above the highest astronomical tide (HAT, m) on the grid of the DTM, as a VRT.

The VRT subtracts the tide surface (nearest neighbour) from the DTM where the two overlap; no pixels are stored. NaN
where the tide surface is NaN; DTM nodata is not masked. The sources are named relative to the VRT.

    uv run python scripts/rules/height_above_hat.py --dtm data/lavland/inputs/dtm.tif --hat hat.tif \
        --output height_above_hat.vrt
"""

import os
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import click
import rasterio
from loguru import logger

VRT = """<VRTDataset rasterXSize="{width}" rasterYSize="{height}">
  <SRS>{srs}</SRS>
  <GeoTransform>{west}, {res}, 0, {north}, 0, -{res}</GeoTransform>
  <VRTRasterBand dataType="Float32" band="1" subClass="VRTDerivedRasterBand">
    <NoDataValue>nan</NoDataValue>
    <PixelFunctionType>diff</PixelFunctionType>
    <SourceTransferType>Float32</SourceTransferType>
{sources}  </VRTRasterBand>
</VRTDataset>
"""
SOURCE = """    <SimpleSource>
      <SourceFilename relativeToVRT="1">{path}</SourceFilename>
      <SourceBand>1</SourceBand>
      <SrcRect xOff="{xoff}" yOff="{yoff}" xSize="{xsize}" ySize="{ysize}"/>
      <DstRect xOff="0" yOff="0" xSize="{width}" ySize="{height}"/>
    </SimpleSource>
"""


@click.command()
@click.option("--dtm", "dtm_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--hat", "hat_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(dtm_path: Path, hat_path: Path, output: Path) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    with rasterio.open(dtm_path) as dtm, rasterio.open(hat_path) as hat:
        if dtm.crs != hat.crs:
            raise click.ClickException(f"DTM CRS {dtm.crs} differs from the tide surface CRS {hat.crs}")
        res, srs = dtm.res[0], escape(dtm.crs.to_wkt())
        west, south = max(dtm.bounds.left, hat.bounds.left), max(dtm.bounds.bottom, hat.bounds.bottom)
        east, north = min(dtm.bounds.right, hat.bounds.right), min(dtm.bounds.top, hat.bounds.top)
        rects = [
            {
                "xoff": (west - src.bounds.left) / src.res[0],
                "yoff": (src.bounds.top - north) / src.res[1],
                "xsize": (east - west) / src.res[0],
                "ysize": (north - south) / src.res[1],
            }
            for src in (dtm, hat)
        ]
    width, height = round((east - west) / res), round((north - south) / res)
    if width <= 0 or height <= 0:
        raise click.ClickException("the DTM and the tide surface do not overlap")

    # resolved, so that the names hold when the output folder is a symbolic link
    folder = output.parent.resolve()
    sources = "".join(
        SOURCE.format(path=escape(os.path.relpath(path.resolve(), folder)), width=width, height=height, **rect)
        for path, rect in zip((dtm_path, hat_path), rects, strict=True)
    )
    output.write_text(VRT.format(width=width, height=height, srs=srs, west=west, north=north, res=res, sources=sources))
    logger.info(f"wrote {output}: {width} x {height} cells of {res:g} m")


if __name__ == "__main__":
    main()
