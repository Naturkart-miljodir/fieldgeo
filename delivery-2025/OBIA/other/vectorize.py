from multiprocessing import Pool
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd
from affine import Affine
from loguru import logger
from rasterio.features import shapes
from scipy.ndimage import gaussian_filter, label
from shapely.geometry import box, shape
from shapely import set_precision
from tqdm import tqdm

from fjelz.config_parser import get_dataloader
from fjelz.mappings import FJELL_CLASSES


@click.command()
@click.option(
    "-c",
    "--dataloader-config-path",
    default="configs/vectorize_config.yaml",
    help="Path to the dataloader config file.",
)
@click.option(
    "-o",
    "--output-path",
    default="data/vectorized.gpkg",
    help="Path to save the vectorized predictions geopackage.",
)
def vectorize(dataloader_config_path, output_path):
    """Vectorize prediction rasters from dataloader items."""
    dataloader = get_dataloader(dataloader_config_path, mode="pred")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Process batches
    for batch in tqdm(dataloader, desc="Processing batches"):
        # Prepare batch items for parallel processing
        items = []
        windows = []
        for i, index in enumerate(batch["index"]):
            item = {k: v[i] for k, v in batch.items()}
            items.append(item)
            windows.append(dataloader.sampler.windows[index])

        # vectorize_item(items[0], windows[0])
        # Process batch items in parallel
        with Pool() as pool:
            batch_results = pool.starmap(vectorize_item, zip(items, windows))

        # Concatenate GeoDataFrames from batch
        valid_gdfs = [gdf for gdf in batch_results if not gdf.empty]
        if not valid_gdfs:
            logger.warning("No valid geometries in batch")
            continue

        batch_gdf = gpd.GeoDataFrame(pd.concat(valid_gdfs, ignore_index=True))

        # Append to geopackage (mode='a' creates file if it doesn't exist)
        batch_gdf.to_file(output_path, driver="GPKG", mode="a")

        logger.info(f"Batch appended to {output_path}")

    logger.success(f"Vectorization complete. Output saved to {output_path}")


def vectorize_item(item, window):
    """Vectorize prediction raster from a single item."""

    # smooth
    pred_raster = item["pred"].cpu().numpy()
    nodata_mask = pred_raster == 255

    # Apply Gaussian filter to channel 2 onwards (probability channels)
    probs_smoothed = gaussian_filter(pred_raster[2:], sigma=(0, 3, 3))

    # Recalculate argmax (channel 0) and probability of argmax (channel 1)
    argmax = np.argmax(probs_smoothed, axis=0) + 1
    prob_argmax = np.max(probs_smoothed, axis=0)

    # Update pred_raster with recalculated values, but only where class is not 98 or 99
    mask = ~np.isin(pred_raster[0], [98, 99])
    pred_raster[0] = np.where(mask, argmax, pred_raster[0])
    pred_raster[1] = np.where(mask, prob_argmax, pred_raster[1])
    pred_raster[nodata_mask] = 255

    # Vectorize
    logger.info(f"Processing item {item['index']}")
    gdf = vectorize_pred(pred_raster[0], probs_smoothed, window)

    # Chop of outer 32 meters
    gdf = clip_gdf_overlap(gdf, window, 32)

    return gdf


def clip_gdf_overlap(gdf, window, remove_overlap):
    """Clip GeoDataFrame to remove overlap from window edges.

    Args:
        gdf: GeoDataFrame to clip
        segments_shape: Tuple (H, W) of segment raster dimensions
        window_bounds: Tuple (minx, miny, maxx, maxy) of window bounds
        remove_overlap: Number of pixels to remove from each edge

    Returns:
        Clipped GeoDataFrame
    """
    if remove_overlap <= 0:
        return gdf

    # Convert remove_overlap from pixels to meters using window resolution
    minx, miny, maxx, maxy = np.round(window["poly"].bounds, 1)
    H, W = window["shape"]
    resolution = (maxx - minx) / W  # meters per pixel (assuming square pixels)
    remove_overlap_m = remove_overlap * resolution
    epsilon = 1e-5
    # Create buffered polygon and clip
    window_poly = box(minx, miny, maxx, maxy)
    clipped = gdf.clip(window_poly.buffer(-remove_overlap_m + epsilon))
    clipped = clipped[~(clipped.area.round() == 0)]
    clipped["geometry"] = clipped["geometry"].apply(
        lambda geom: set_precision(geom, grid_size=0.1)
    )
    return clipped


def vectorize_pred(pred, probs, window, nodata=255):
    """Convert classification raster to vector polygons with probability statistics.

    Args:
        pred: 2D array of class predictions
        probs: 3D array (n_classes, height, width) of class probabilities
        window: Window dictionary with polygon bounds and CRS
        nodata: Class value to exclude (default: 255)

    Returns:
        GeoDataFrame with segment polygons and probability statistics
    """

    # 1) Convert class_raster to segment_id raster (connected components)
    segments = np.zeros_like(pred, dtype=np.int32)
    segment_id = 1
    for class_id in np.unique(pred):
        if class_id == nodata:
            continue
        class_mask = pred == class_id
        labeled, n_features = label(class_mask)
        labeled[labeled > 0] += segment_id - 1
        segments[labeled > 0] = labeled[labeled > 0]
        segment_id += n_features

    # 2) Gather statistics for each segment
    stats = []
    for seg_id in np.unique(segments):
        if seg_id == 0:
            continue
        mask = segments == seg_id
        class_id = int(pred[mask][0])
        row = {"segment_id": int(seg_id), "class_id": class_id}
        for band_idx in range(probs.shape[0]):
            class_name = FJELL_CLASSES[band_idx]
            row[class_name] = np.uint8(round(probs[band_idx][mask].mean()))
        stats.append(row)
    stats_df = pd.DataFrame(stats)

    # 3) Vectorize segments
    minx, miny, maxx, maxy = np.round(window["poly"].bounds, 1)
    height, width = segments.shape
    transform = Affine.translation(minx, maxy) * Affine.scale(
        (maxx - minx) / width, (miny - maxy) / height
    )
    geoms = []
    values = []
    for geom, value in shapes(segments, transform=transform):
        if value != 0:
            geoms.append(shape(geom))
            values.append(int(value))

    # 4) Create GeoDataFrame and merge with statistics
    gdf = gpd.GeoDataFrame({"segment_id": values}, geometry=geoms, crs=window["crs"])
    if gdf.empty:
        return gdf
    gdf = gdf.merge(stats_df, on="segment_id", how="left")

    return gdf


if __name__ == "__main__":
    vectorize()
