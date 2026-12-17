import click
import geopandas as gpd
import numpy as np
import rasterio
import richdem as rd
from loguru import logger
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
from shapely.geometry import box


def create_window_grid(raster_bounds, window_size, transform):
    """Create a GeoDataFrame with windows covering the raster."""
    x_min, y_min, x_max, y_max = raster_bounds

    # Convert window size to CRS units
    window_width_meters = window_size[0] * transform[0]
    window_height_meters = window_size[1] * abs(transform[4])

    # Calculate number of windows needed to fully cover the bounds
    x_steps = int(np.ceil((x_max - x_min) / window_width_meters))
    y_steps = int(np.ceil((y_max - y_min) / window_height_meters))

    windows = []
    for y in range(y_steps):
        for x in range(x_steps):
            x_start = x_min + x * window_width_meters
            y_start = y_min + y * window_height_meters
            window_box = box(
                x_start,
                y_start,
                x_start + window_width_meters,
                y_start + window_height_meters,
            )
            windows.append(window_box)

    # Create GeoDataFrame and clip to raster bounds
    gdf = gpd.GeoDataFrame(geometry=windows)
    raster_bounds_poly = box(x_min, y_min, x_max, y_max)
    return gdf.clip(raster_bounds_poly)


def calculate_twi(dem_array):
    """Calculate Topographic Wetness Index using RichDEM."""
    # Convert the DEM array to a RichDEM object
    dem_rd = rd.rdarray(dem_array, no_data=-9999)
    dem_rd = rd.FillDepressions(dem_rd)
    slope_rd = rd.TerrainAttribute(dem_rd, attrib="slope_degrees")
    flowacc_rd = rd.FlowAccumulation(dem_rd, method="Dinf")

    # Calculate TWI
    twi_array = np.log(flowacc_rd / (np.tan(np.radians(slope_rd)) + 1e-6))
    return twi_array


@click.command()
@click.argument("input_dtm", type=click.Path(exists=True))
@click.argument("output_twi", type=click.Path())
@click.option(
    "--window-size",
    type=(int, int),
    default=(10000, 10000),
    help="Window size in pixels (width, height)",
)
@click.option(
    "--overlap",
    type=int,
    default=100,
    help="Stride size in pixels",
)
@click.option(
    "--resolution",
    type=float,
    default=10.0,
    help="Output resolution in meters (default: 10m)",
)
def process_dtm(input_dtm, output_twi, window_size, overlap, resolution):
    """Process DTM to calculate TWI using overlapping windows."""
    with rasterio.open(input_dtm) as src:
        # Create warped VRT at specified resolution
        transform = src.transform * src.transform.scale(
            resolution / src.res[0], resolution / src.res[1]
        )

        width = int(abs((src.bounds.right - src.bounds.left) / resolution))
        height = int(abs((src.bounds.top - src.bounds.bottom) / resolution))

        with WarpedVRT(
            src,
            transform=transform,
            width=width,
            height=height,
            resampling=Resampling.bilinear,
        ) as vrt:

            # Create a new profile
            profile = src.profile.copy()
            profile.update(
                {
                    "dtype": "float32",
                    "nodata": -9999,
                    "width": width,
                    "height": height,
                    "transform": transform,
                    "crs": src.crs,
                    "BIGTIFF": "YES",
                    "blockxsize": 512,
                    "blockysize": 512,
                    "compress": "zstd",
                    "count": 1,
                    "driver": "GTiff",
                    "dtype": "float32",  # noqa: F601
                    "interleave": "band",
                    "tiled": True,
                }
            )

            bounds = vrt.bounds
            window_grid = create_window_grid(
                bounds, window_size, vrt.transform
            )

            with rasterio.open(output_twi, "w", **profile) as dst:
                for idx, window_geom in enumerate(window_grid.geometry):

                    # Get the buffered window bounds
                    window_buffered = window_geom.buffer(
                        overlap * resolution
                    ).bounds
                    window_buffered_rio = vrt.window(*window_buffered)

                    # Adjustments to keep window within VRT bounds
                    adjust_left = int(abs(min(0, window_buffered_rio.col_off)))
                    adjust_top = int(abs(min(0, window_buffered_rio.row_off)))
                    adjust_right = int(
                        max(
                            0,
                            window_buffered_rio.col_off
                            + window_buffered_rio.width
                            - vrt.width,
                        )
                    )
                    adjust_bottom = int(
                        max(
                            0,
                            window_buffered_rio.row_off
                            + window_buffered_rio.height
                            - vrt.height,
                        )
                    )

                    # Create valid window with adjustments
                    window_buffered_rio_clipped = Window(
                        col_off=max(0, window_buffered_rio.col_off),
                        row_off=max(0, window_buffered_rio.row_off),
                        width=window_buffered_rio.width
                        - adjust_left
                        - adjust_right,
                        height=window_buffered_rio.height
                        - adjust_top
                        - adjust_bottom,
                    )

                    # Read the window data
                    dtm = vrt.read(1, window=window_buffered_rio_clipped)

                    # Calculate TWI for window using in-memory processing
                    twi = calculate_twi(dtm)

                    # Remove overlap, accounting for edge adjustments
                    # At edges, we remove (overlap - adjustment) pixels
                    center_twi = twi[
                        (overlap - adjust_top) : twi.shape[0]
                        - (overlap - adjust_bottom),
                        (overlap - adjust_left) : twi.shape[1]
                        - (overlap - adjust_right),
                    ]

                    # Use original geometry window for writing
                    out_window = vrt.window(*window_geom.bounds)

                    # Write to file
                    dst.write(center_twi, 1, window=out_window)

                    # Log progress
                    logger.info(f"Processed window {idx+1}/{len(window_grid)}")


if __name__ == "__main__":
    process_dtm()
