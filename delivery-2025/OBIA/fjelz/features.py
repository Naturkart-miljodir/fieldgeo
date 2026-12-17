import numpy as np
import pandas as pd
from scipy.ndimage import (
    mean,
    median,
    standard_deviation,
    uniform_filter,
    zoom,
)
from skimage.color import rgb2hsv
from skimage.filters import sobel
from skimage.measure import regionprops


def get_features(felz_segments, item, mode="fjell"):
    """Extract features from segments.

    Args:
        felz_segments: 2D array of segment IDs
        item: Dictionary containing raster data (rgb, dtm, etc.)
        mode: Feature extraction mode - "fjell" or "marine" (default: "fjell")

    Returns:
        DataFrame with extracted features
    """
    if mode == "fjell":
        return _get_features_fjell(felz_segments, item)
    elif mode == "marine":
        return _get_features_marine(felz_segments, item)
    else:
        raise ValueError(f"Unknown mode: {mode}. Expected 'fjell' or 'marine'")


def _get_features_marine(felz_segments, item):
    # Initialize feature dict
    segment_ids = np.unique(felz_segments)
    feature_dict = {
        "segment_id": segment_ids,
    }

    # Get segment geometry features (area, compactness)
    feature_dict = get_segment_geometry_features(
        felz_segments, segment_ids, feature_dict
    )

    # Get RGB features from item
    feature_dict = get_rgb_features(item, felz_segments, segment_ids, feature_dict)

    # Get DTM features
    dtm_land = item["dtm_land"].cpu().numpy()
    dtm_marine = item["dtm_marine"].cpu().numpy()
    # Use dtm_marine when dtm_land is below 0, otherwise use dtm_land
    dtm = np.where(dtm_land < 0.1, dtm_marine, dtm_land)
    feature_dict["dtm_mean"] = mean(dtm[0], labels=felz_segments, index=segment_ids)
    feature_dict["dtm_std"] = standard_deviation(
        dtm[0], labels=felz_segments, index=segment_ids
    )

    # Generate AlphaEarth (ae) features (optional)
    if "ae" in item.keys():
        # Contains Tensor of shape (64, window_width, window_height) (64 AE bands)
        alpha_earth_tensor = item["ae"].cpu().numpy()
        for band_idx in range(alpha_earth_tensor.shape[0]):
            feature_dict[f"ae_b{band_idx + 1}_mean"] = mean(
                alpha_earth_tensor[band_idx], labels=felz_segments, index=segment_ids
            )

    # Create a DataFrame with the results
    df = pd.DataFrame(feature_dict)

    return df


def _get_features_fjell(felz_segments, item):
    # Initialize feature dict
    segment_ids = np.unique(felz_segments)
    feature_dict = {
        "segment_id": segment_ids,
    }

    # Get segment geometry features (area, compactness)
    feature_dict = get_segment_geometry_features(
        felz_segments, segment_ids, feature_dict
    )

    # Get RGB features from item
    feature_dict = get_rgb_features(item, felz_segments, segment_ids, feature_dict)

    # Get DTM features
    dtm = item["dtm"].cpu().numpy()
    scale_factors = [1, 4, 16, 64]
    for scale in scale_factors:
        downsampled_features = get_dtm_features(dtm[0], scale)
        for feature_name, feature_array in downsampled_features.items():
            feature_dict[f"mean_{feature_name}"] = mean(
                feature_array, labels=felz_segments, index=segment_ids
            )

    # Get TWI features from item (optional)
    if "twi" in item.keys():
        twi = item["twi"].cpu().numpy()
        feature_dict["mean_twi"] = mean(twi, labels=felz_segments, index=segment_ids)

    # Get Copernicus features from item (optional)
    copernicus_keys = [
        key
        for key in item.keys()
        if key.startswith("copernicus") and not key.endswith("mask")
    ]
    for k in copernicus_keys:
        array = item[k].cpu().numpy()
        mask = item[f"{k}_mask"].cpu().numpy()[0]
        array[0][~mask] = 0
        feature_dict[f"median_{k}"] = median(
            array[0], labels=felz_segments, index=segment_ids
        )

    # Generate AlphaEarth (ae) features (optional)
    if "ae" in item.keys():
        # Contains Tensor of shape (64, window_width, window_height) (64 AE bands)
        alpha_earth_tensor = item["ae"].cpu().numpy()
        for band_idx in range(alpha_earth_tensor.shape[0]):
            feature_dict[f"ae_b{band_idx + 1}_mean"] = mean(
                alpha_earth_tensor[band_idx], labels=felz_segments, index=segment_ids
            )

    # Create a DataFrame with the results
    df = pd.DataFrame(feature_dict)

    return df


def get_segment_geometry_features(segments, segment_ids, feature_dict):
    """Compute geometric features for each segment.

    Args:
        segments: 2D array of segment IDs
        segment_ids: Unique segment IDs
        feature_dict: Dictionary to add features to

    Returns:
        Updated feature_dict with area and compactness features
    """
    # Use regionprops to efficiently compute geometric properties
    # Note: regionprops expects labels starting from 1, which our segments should already have
    props = regionprops(segments)

    # Create mapping from segment ID to properties
    area_dict = {}
    compactness_dict = {}

    for prop in props:
        segment_id = prop.label
        area = prop.area  # Number of pixels
        perimeter = prop.perimeter  # Perimeter length
        compactness = (4 * np.pi * area) / (perimeter**2 + 1e-3)
        area_dict[segment_id] = area
        compactness_dict[segment_id] = compactness

    # Map to segment_ids array (handle missing segments with 0)
    feature_dict["segment_area"] = np.array(
        [area_dict.get(sid, 0) for sid in segment_ids]
    )
    feature_dict["segment_compactness"] = np.array(
        [compactness_dict.get(sid, 0) for sid in segment_ids]
    )

    return feature_dict


def get_dtm_features(dtm, scale_factor=1):
    if scale_factor != 1:
        # Downsample the DTM
        dtm = zoom(dtm, 1 / scale_factor, order=1)

    # Calculate gradients
    dy, dx = np.gradient(dtm)
    dyy, dyx = np.gradient(dy)
    dxy, dxx = np.gradient(dx)

    # Slope magnitude (in radians)
    slope_magnitude = np.sqrt(dx**2 + dy**2)

    # Aspect decomposition (better for ML than circular aspect)
    aspect = np.arctan2(dy, dx)
    eastness = np.sin(aspect)  # -1 (west) to +1 (east)
    northness = np.cos(aspect)  # -1 (south) to +1 (north)

    # Profile curvature (curvature along slope direction)
    # Positive = convex slope, Negative = concave slope
    denominator = (dx**2 + dy**2) * np.sqrt(1 + dx**2 + dy**2) + 1e-10
    profile_curv = -(dxx * dx**2 + 2 * dxy * dx * dy + dyy * dy**2) / denominator

    # Plan curvature (curvature perpendicular to slope direction)
    # Positive = convex contour/ridge, Negative = concave contour/valley
    denominator = (dx**2 + dy**2) ** (3 / 2) + 1e-10
    plan_curv = -(dxx * dy**2 - 2 * dxy * dx * dy + dyy * dx**2) / denominator

    # Topographic Position Index (TPI)
    neighborhood_mean = uniform_filter(dtm, size=3, mode="reflect")
    tpi = dtm - neighborhood_mean

    # Terrain Ruggedness Index (TRI)
    neighborhood_diff = np.abs(dtm - neighborhood_mean)
    tri = uniform_filter(neighborhood_diff, size=3, mode="reflect")

    features = {
        f"slope_magnitude_{scale_factor}": slope_magnitude,
        f"eastness_{scale_factor}": eastness,
        f"northness_{scale_factor}": northness,
        f"profile_curvature_{scale_factor}": profile_curv,
        f"plan_curvature_{scale_factor}": plan_curv,
        f"tpi_{scale_factor}": tpi,
        f"tri_{scale_factor}": tri,
    }

    if scale_factor != 1:
        # Upsample the features back to the original resolution
        features = {
            key: zoom(value, scale_factor, order=1) for key, value in features.items()
        }

    return features


def get_rgb_features(item, felz_segments, segment_ids, feature_dict):
    # Get RGB features from item
    rgb = item["rgb"].cpu().numpy()
    R, G, B = rgb[0], rgb[1], rgb[2]

    for i, channel in enumerate(["R", "G", "B"]):
        feature_dict[f"mean_{channel}"] = mean(
            rgb[i], labels=felz_segments, index=segment_ids
        )
        feature_dict[f"std_{channel}"] = standard_deviation(
            rgb[i], labels=felz_segments, index=segment_ids
        )

    # Convert RGB to HSV
    rgb_image = np.stack([R, G, B], axis=-1) / 255.0  # Normalize to [0, 1]
    HSV = rgb2hsv(rgb_image)
    H, S, V = HSV[..., 0], HSV[..., 1], HSV[..., 2]

    # HSV mean and standard deviation
    for channel, name in zip([H, S, V], ["H", "S", "V"]):
        feature_dict[f"mean_{name}"] = mean(
            channel, labels=felz_segments, index=segment_ids
        )
        feature_dict[f"std_{name}"] = standard_deviation(
            channel, labels=felz_segments, index=segment_ids
        )

    # Compute ExG (Excess Green Index)
    ExG = 2 * G - R - B
    feature_dict["mean_ExG"] = mean(ExG, labels=felz_segments, index=segment_ids)
    feature_dict["std_ExG"] = standard_deviation(
        ExG, labels=felz_segments, index=segment_ids
    )

    # Compute VARI (Visible Atmospherically Resistant Index)
    VARI = (G - R) / (G + R - B + 1e-6)  # Add epsilon to avoid division by zero
    feature_dict["mean_VARI"] = mean(VARI, labels=felz_segments, index=segment_ids)
    feature_dict["std_VARI"] = standard_deviation(
        VARI, labels=felz_segments, index=segment_ids
    )

    # Edge Density per Segment
    # Compute edge magnitude using Sobel filter
    edge_magnitude = sobel(rgb_image.mean(axis=-1))

    # Define a function to compute edge density
    def edge_density(segment_mask):
        edge_pixels = edge_magnitude[segment_mask].sum()
        total_pixels = segment_mask.sum()
        return edge_pixels / (total_pixels + 1e-6)

    # Compute edge density for each segment
    edge_densities = []
    for segment_id in segment_ids:
        segment_mask = felz_segments == segment_id
        density = edge_density(segment_mask)
        edge_densities.append(density)

    feature_dict["edge_density"] = np.array(edge_densities)

    return feature_dict
