import tempfile
from pathlib import Path
import os

import geopandas as gpd
import numpy as np
import rasterio as rio
from loguru import logger
from shapely import set_precision

# Set GDAL environment variable for multi-threading
os.environ["GDAL_NUM_THREADS"] = "ALL_CPUS"


def save_gpkg(gdf: gpd.GeoDataFrame, filename: Path | str) -> None:
    """Save geopackage to network drive."""
    filename = Path(filename)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / filename.name
        gdf.to_file(tmp_path, driver="GPKG")
        filename.write_bytes(tmp_path.read_bytes())
        logger.info("GeoPackage written to {file}", file=filename)


def export_vector(gdf, output_path, dissolve=True):
    # simplify
    gdf["geometry"] = gdf["geometry"].simplify(tolerance=1e-2, preserve_topology=True)
    gdf["geometry"] = gdf["geometry"].buffer(0)  # Fix invalid geometries
    gdf["geometry"] = gdf["geometry"].apply(lambda geom: set_precision(geom, 1e-2))

    if dissolve:
        gdf = gdf.dissolve(by="pred_argmax", aggfunc={"pred_prob": "mean"})

    # export vector
    if not Path(output_path).exists():
        save_gpkg(gdf, output_path)
    else:
        # Note: save_gpkg doesn't support append mode, so we keep the original for append
        gdf.to_file(output_path, driver="GPKG", mode="a")


def export_raster(gdf, output_path, aoi, nodata=255, pred_cols=None):
    # Calculate transform and dimensions for full AOI
    minx, miny, maxx, maxy = aoi.total_bounds.round()
    width = int(maxx - minx)
    height = int(maxy - miny)
    transform = rio.transform.from_bounds(minx, miny, maxx, maxy, width, height)

    # Get pred columns
    if pred_cols is None:
        pred_cols = [col for col in gdf.columns if col.startswith("pred_")]

    # Create profile dictionary
    profile = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(pred_cols),
        "dtype": rio.uint8,
        "crs": aoi.crs,
        "transform": transform,
        "nodata": nodata,
        "BIGTIFF": "YES",
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "lzw",  # TODO: error with zstd
        "interleave": "band",
        "tiled": True,
        "num_threads": "all_cpus",
    }

    # Create raster file if it doesn't exist
    if not Path(output_path).exists():
        with rio.open(output_path, "w", **profile) as dst:
            dst.descriptions = tuple(pred_cols)
            pass

    # Get window and clip it to dataset bounds
    bounds_window = gdf.total_bounds
    rio_window = rio.windows.from_bounds(*bounds_window, transform)
    rio_window = rio_window.round_lengths()
    dataset_window = rio.windows.Window(0, 0, width, height)
    try:
        rio_window = rio_window.intersection(dataset_window)
    except rio.errors.WindowError:
        # This occurs when there is no intersection between the windows
        logger.warning("No intersection between data and AOI, skipping...")
        return

    # Update window transform for the clipped window
    window_transform = rio.windows.transform(rio_window, transform)

    # Rasterize once: create an index raster mapping pixels to segment indices
    gdf_indexed = gdf.reset_index(drop=True)
    shapes_idx = ((geom, idx) for idx, geom in enumerate(gdf_indexed.geometry))
    raster_idx = rio.features.rasterize(
        shapes_idx,
        out_shape=(int(rio_window.height), int(rio_window.width)),
        transform=window_transform,
        fill=-1,  # Use -1 for background/nodata
        dtype=np.int32,
    )
    raster_idx = raster_idx + 1  # make 0 based with nodata

    # Create mapping from index to pred values for all columns
    pred_values = gdf_indexed[pred_cols].values

    # Normalize values by multiplying by 100, except for pred_argmax, and convert to int8
    pred_argmax_mask = np.array([col == "pred_argmax" for col in pred_cols])
    pred_values[:, ~pred_argmax_mask] = np.round(
        pred_values[:, ~pred_argmax_mask] * 100
    ).astype(np.int8)

    # Map to raster
    nodata_row = np.full((1, len(pred_cols)), nodata, dtype=np.int8)
    pred_values_with_bg = np.vstack([nodata_row, pred_values])
    raster_all = pred_values_with_bg[raster_idx]
    raster_all = np.transpose(raster_all, (2, 0, 1))

    # Write all bands at once with proper band names
    with rio.open(output_path, "r+") as dst:
        dst.write(raster_all, window=rio_window)
