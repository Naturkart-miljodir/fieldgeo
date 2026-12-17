"""height_above_treeline_section_b.vrt: the height above the treeline inside bioclimatic section b, nodata elsewhere.

Inputs: the height above the treeline (int16, nodata -32768) and the bioclimatic sections (2 = section b), on aligned
grids of the same pixel size. Output: a plain VRT on the grid of the height raster: the height first, then the
sections on top with every value but 2 written as -32768.

    uv run python scripts/rules/hat_section_b_vrt.py --hat height_above_treeline.tif \
        --sections data/fjell/postprocess/bioklim_seksjoner.vrt --output height_above_treeline_section_b.vrt
"""

import os
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import click
import rasterio
from loguru import logger

SECTION_B = 2
VRT = """<VRTDataset rasterXSize="{width}" rasterYSize="{height}">
  <SRS>{srs}</SRS>
  <GeoTransform>{geotransform}</GeoTransform>
  <VRTRasterBand dataType="Int16" band="1">
    <NoDataValue>-32768</NoDataValue>
    <ComplexSource>
      <SourceFilename relativeToVRT="1">{hat}</SourceFilename>
      <SourceBand>1</SourceBand>
      <SrcRect xOff="0" yOff="0" xSize="{width}" ySize="{height}" />
      <DstRect xOff="0" yOff="0" xSize="{width}" ySize="{height}" />
      <NODATA>-32768</NODATA>
    </ComplexSource>
    <ComplexSource>
      <SourceFilename relativeToVRT="1">{sections}</SourceFilename>
      <SourceBand>1</SourceBand>
      <SrcRect xOff="{xoff}" yOff="{yoff}" xSize="{width}" ySize="{height}" />
      <DstRect xOff="0" yOff="0" xSize="{width}" ySize="{height}" />
      <NODATA>{section}</NODATA>
      <ScaleOffset>-32768</ScaleOffset>
      <ScaleRatio>0</ScaleRatio>
    </ComplexSource>
  </VRTRasterBand>
</VRTDataset>
"""


@click.command()
@click.option("--hat", "hat_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option(
    "--sections", "sections_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True
)
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(hat_path: Path, sections_path: Path, output: Path) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    with rasterio.open(hat_path) as hat, rasterio.open(sections_path) as sec:
        xoff = (hat.transform.c - sec.transform.c) / sec.res[0]
        yoff = (sec.transform.f - hat.transform.f) / sec.res[1]
        aligned = hat.crs == sec.crs and hat.res == sec.res and xoff.is_integer() and yoff.is_integer()
        covered = xoff >= 0 and yoff >= 0 and xoff + hat.width <= sec.width and yoff + hat.height <= sec.height
        if not (aligned and covered and hat.nodata == -32768):
            raise click.ClickException("the sections must cover the height raster (nodata -32768) on the same grid")
        # resolved, so that the names hold when the output folder is a symbolic link
        folder = output.parent.resolve()
        vrt = VRT.format(
            width=hat.width,
            height=hat.height,
            srs=escape(hat.crs.to_wkt()),
            geotransform=", ".join(map(repr, hat.transform.to_gdal())),
            hat=escape(os.path.relpath(hat_path.resolve(), folder)),
            sections=escape(os.path.relpath(sections_path.resolve(), folder)),
            xoff=int(xoff),
            yoff=int(yoff),
            section=SECTION_B,
        )
    output.write_text(vrt)
    logger.info(f"wrote {output}")


if __name__ == "__main__":
    main()
