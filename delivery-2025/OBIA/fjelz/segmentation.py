from collections import defaultdict

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
from affine import Affine
from loguru import logger
from rasterio.features import shapes
from scipy.ndimage import maximum_filter
from skimage.measure import label
from shapely.geometry import box, shape
from shapely.ops import unary_union
from shapely import set_precision
from skimage.segmentation import slic


def segment_rgb(
    item, n_segments=5000, compactness=5, sigma=1, use_mask=True, buffer_mask=0
):
    """Perform SLIC segmentation on RGB image with optional masking.

    Args:
        item: Dictionary containing the data
        n_segments: Number of segments to create
        compactness: Balance between color similarity and spatial proximity
        sigma: Width of Gaussian smoothing kernel
        use_mask: If True, use maskSLIC to only segment areas with valid data
        buffer_mask: Number of pixels to extend the mask by (default: 0)

    Returns:
        Segment IDs starting from 1 for valid segments, 0 for nodata areas.
    """
    # Move operations to CPU and convert to numpy early
    item = {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in item.items()}

    # Get RGB image and transpose to HWC format
    rgb = item["rgb"]
    image = np.transpose(rgb, (1, 2, 0))  # CHW -> HWC

    # Stack all masks to create combined mask
    masks = [item[k] for k in item if k.endswith("_mask")]
    mask = np.stack(masks).all(axis=0)
    if mask.ndim == 3:
        mask = mask[0]  # Remove channel dimension if present

    # Buffer the mask if requested
    if buffer_mask > 0:
        mask = maximum_filter(mask, size=buffer_mask * 2 + 1)

    # Check if there are any valid pixels to segment
    valid_pixel_count = np.sum(mask)

    if valid_pixel_count == 0:
        # No valid pixels - return all nodata
        logger.info("No valid pixels in window - skipping segmentation")
        return np.zeros(image.shape[:2], dtype=np.int32)

    # Adjust n_segments based on the ratio of valid pixels to maintain segment density
    valid_ratio = valid_pixel_count / mask.size
    adjusted_n_segments = max(1, int(n_segments * valid_ratio))

    segments = slic(
        image,
        n_segments=adjusted_n_segments,
        compactness=compactness,
        sigma=sigma,
        mask=mask,  # SLIC segments where mask=True (valid data)
        channel_axis=-1,
        convert2lab=True,
        enforce_connectivity=True,
        start_label=1,
    ).astype(np.int32)

    # Ensure ids from 0-n (0 being background)
    segments = np.where(mask, segments, 0)
    segments_dis = label(segments, background=0, connectivity=2).astype(np.int32)

    return segments_dis


def vectorize(segments, window, nodata=0):
    """Convert raster segments to vector polygons.

    Args:
        segments: 2D array of segment IDs
        window: Window dictionary with polygon bounds and CRS
        nodata: Value representing nodata pixels (default: 0)

    Returns:
        GeoDataFrame with segment polygons
    """
    # Create a dictionary to store polygons for each segment_id
    segment_polygons = defaultdict(list)

    # get transform
    minx, miny, maxx, maxy = np.round(window["poly"].bounds, 1)
    height, width = segments.shape
    transform = Affine.translation(minx, maxy) * Affine.scale(
        (maxx - minx) / width, (miny - maxy) / height
    )

    # Group polygons by segment_id
    for geometry, value in shapes(segments, transform=transform):
        segment_id = int(value)
        if segment_id != nodata:
            segment_polygons[segment_id].append(shape(geometry))

    # Check if we have any valid segments
    if not segment_polygons:
        logger.warning(f"No valid segments found for window {window['index']}")
        # Return empty GeoDataFrame with proper structure
        return gpd.GeoDataFrame(
            columns=["geometry", "segment_id"],
            geometry="geometry",
            crs=window["crs"],
        )

    # Create GeoDataFrame with MultiPolygons
    gdf = gpd.GeoDataFrame(
        [
            {"geometry": unary_union(polygons), "segment_id": segment_id}
            for segment_id, polygons in segment_polygons.items()
        ],
        crs=window["crs"],
    )

    return gdf


def get_dominant_class(segments_int, class_segments_ohe):
    """Determine the dominant class for each segment.

    Args:
        segments_int: 2D array of segment IDs
        class_segments_ohe: One-hot encoded class labels (CxHxW)

    Returns:
        DataFrame with segment_id and dominant_class columns
    """
    # Add nodata class as the first channel
    nodata_channel = np.all(class_segments_ohe == 0, axis=0).astype(np.float32)
    class_segments_ohe_with_nodata = np.concatenate(
        [nodata_channel[np.newaxis, :, :], class_segments_ohe], axis=0
    )

    num_classes, H, W = class_segments_ohe_with_nodata.shape
    N = H * W  # Total number of pixels

    # Reshape the one-hot tensor to shape (num_classes, N)
    one_hot_flat = class_segments_ohe_with_nodata.reshape(
        num_classes, N
    )  # Shape: (num_classes, N)

    # Flatten the segment labels to shape (N,)
    segment_flat = segments_int.flatten()  # Shape: (N,)

    # Map segment labels to continuous indices
    segment_ids, segment_indices = np.unique(segment_flat, return_inverse=True)
    num_segments = len(segment_ids)

    # Accumulate counts of one-hot values per segment and class
    counts_per_segment_class = np.zeros((num_segments, num_classes), dtype=np.int32)
    one_hot_flat_T = one_hot_flat.T  # Shape: (N, num_classes)
    np.add.at(
        counts_per_segment_class,
        (segment_indices[:, None], np.arange(num_classes)),
        one_hot_flat_T,
    )

    # Determine the dominant class for each segment
    dominant_class = np.argmax(counts_per_segment_class, axis=1)

    # Create a DataFrame mapping segment IDs to dominant classes
    dominant_class_df = pd.DataFrame(
        {"segment_id": segment_ids, "dominant_class": dominant_class}
    )

    return dominant_class_df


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


def rasterize_predictions(y_prob, segments, features_df):
    """Rasterize prediction probabilities back to the original image dimensions.

    Args:
        y_prob: Array of shape (n_segments, n_classes) containing prediction probabilities
        segments: 2D array of segment IDs
        features_df: DataFrame containing segment_id column to map predictions to segments

    Returns:
        Array of shape (n_classes, H, W) containing rasterized probabilities
    """
    num_classes = y_prob.shape[1]
    H, W = segments.shape
    nin_pred = np.zeros((num_classes, H, W), dtype=np.float32)

    # Fill in probabilities for each segment
    for idx, row in features_df.iterrows():
        segment_mask = segments == row["segment_id"]
        # Broadcast the probability vector to all pixels in the segment
        nin_pred[:, segment_mask] = y_prob[idx][:, np.newaxis]

    return nin_pred
