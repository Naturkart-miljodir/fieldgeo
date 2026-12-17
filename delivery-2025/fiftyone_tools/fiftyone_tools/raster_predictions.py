"""
Raster-based prediction vectorization module.

Processes large prediction rasters block-by-block to extract and vectorize
predictions for specific classes with full probability distributions.
"""

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import multiprocessing

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.windows import Window
from shapely.geometry import shape, box
from shapely.ops import unary_union
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from loguru import logger

from .mapping import load_class_mapping_from_csv
from .config import GeographicSamplingConfig


# Band layout for prediction raster
# Band 1: Argmax class (1-14)
# Band 2: Max probability (0-100)
# Bands 3-16: Individual class probabilities (0-100) for classes 1-14
BAND_ARGMAX = 1
BAND_MAX_PROB = 2
BAND_CLASS_PROBS_START = 3
BAND_CLASS_PROBS_END = 16
NUM_CLASSES = 14


def calculate_uncertainty_metrics(
    gdf: gpd.GeoDataFrame,
    na_columns: List[str],
    code_to_name: Optional[Dict[str, str]] = None
) -> gpd.GeoDataFrame:
    """
    Calculate uncertainty metrics from NA-* probability columns.

    Adds the following columns to the GeoDataFrame:
    - confidence_1: Confidence of the highest probability class (0-1)
    - confidence_2: Confidence of the second highest probability class (0-1)
    - confidence_3: Confidence of the third highest probability class (0-1)
    - class_1: Name of the highest probability class
    - class_2: Name of the second highest probability class
    - class_3: Name of the third highest probability class
    - uncertainty_entropy: Normalized entropy (0-100, higher = more uncertain)
    - top1_class: Class name with highest probability (nin_hovedtyper if mapping provided)
    - top2_class: Class name with 2nd highest probability (nin_hovedtyper if mapping provided)
    - top3_class: Class name with 3rd highest probability (nin_hovedtyper if mapping provided)
    - uncertainty_score: Combined weighted uncertainty score (0-100)
    - uncertainty_category: Categorical label (confident/moderate/uncertain)

    Args:
        gdf: GeoDataFrame with NA-* probability columns
        na_columns: List of NA-* column names
        code_to_name: Optional mapping from nin_kode (e.g., 'NA-TC08') to nin_hovedtyper (e.g., 'Snøleie')

    Returns:
        GeoDataFrame with uncertainty metrics added
    """
    # Extract probability values as numpy array
    na_values = gdf[na_columns].values

    # Sort probabilities descending for each row and get indices
    sorted_indices = np.argsort(na_values, axis=1)[:, ::-1]
    sorted_probs = np.sort(na_values, axis=1)[:, ::-1]

    # Get top 3 class codes
    top1_codes = np.array(na_columns)[sorted_indices[:, 0]]
    top2_codes = np.array(na_columns)[sorted_indices[:, 1]]
    top3_codes = np.array(na_columns)[sorted_indices[:, 2]]

    # 1. CONFIDENCE VALUES (0-1 range) for top 3 classes
    gdf["confidence_1"] = (sorted_probs[:, 0] / 100.0).astype(float)
    gdf["confidence_2"] = (sorted_probs[:, 1] / 100.0).astype(float)
    gdf["confidence_3"] = (sorted_probs[:, 2] / 100.0).astype(float)

    # 2. CLASS NAMES for top 3 predictions
    if code_to_name:
        gdf["class_1"] = pd.Series(top1_codes).map(code_to_name).values
        gdf["class_2"] = pd.Series(top2_codes).map(code_to_name).values
        gdf["class_3"] = pd.Series(top3_codes).map(code_to_name).values

        # Also set class_name to match class_1 (for backwards compatibility)
        gdf["class_name"] = gdf["class_1"]
    else:
        # Fallback to codes if no mapping
        gdf["class_1"] = top1_codes
        gdf["class_2"] = top2_codes
        gdf["class_3"] = top3_codes
        gdf["class_name"] = gdf["class_1"]

    # 3. ENTROPY (normalized 0-1, higher = more uncertain)
    probs_normalized = na_values / na_values.sum(axis=1, keepdims=True)
    probs_clipped = np.clip(probs_normalized, 1e-10, 1.0)
    entropy = -np.sum(probs_clipped * np.log2(probs_clipped), axis=1)
    max_entropy = np.log2(len(na_columns))
    gdf["uncertainty_entropy"] = (entropy / max_entropy).astype(float)

    # 4. UNCERTAINTY SCORE (0-1, higher = more uncertain)
    # Calculate margins for internal use (not stored)
    confidence_margin = gdf["confidence_1"] - gdf["confidence_2"]

    gdf["uncertainty_score"] = (
        (1.0 - gdf["confidence_1"]) * 0.3 +
        (1.0 - confidence_margin) * 0.4 +
        gdf["uncertainty_entropy"] * 0.3
    ).astype(float)

    # 5. UNCERTAINTY CATEGORY
    def categorize_uncertainty(row):
        margin = row["confidence_1"] - row["confidence_2"]
        if row["confidence_1"] >= 0.5 and margin >= 0.2:
            return "confident"
        elif row["confidence_1"] >= 0.3 and margin >= 0.1:
            return "moderate"
        else:
            return "uncertain"

    gdf["uncertainty_category"] = gdf.apply(categorize_uncertainty, axis=1)

    return gdf


def get_class_id_by_name(class_mapping: Dict[int, str], class_name: str) -> int:
    """Get class_id from class_name using mapping."""
    for class_id, name in class_mapping.items():
        if name == class_name:
            return class_id
    raise ValueError(f"Class name '{class_name}' not found in mapping")


def vectorize_window(
    argmax: np.ndarray,
    class_probs: np.ndarray,
    transform: rasterio.Affine,
    target_class_ids: List[int],
    class_mapping: Dict[int, str],
    code_to_name: Dict[str, str],
    min_area: Optional[float] = None,
    max_area: Optional[float] = None,
    nodata: int = 255,
    prob_aggregation: str = "median"
) -> Optional[gpd.GeoDataFrame]:
    """
    Vectorize a raster window for target classes.

    Args:
        argmax: 2D array of predicted class IDs (band 1)
        class_probs: 3D array (14, H, W) of class probabilities (bands 3-16)
        transform: Rasterio affine transform for this window
        target_class_ids: List of class IDs to vectorize
        class_mapping: Dict mapping class_id to class_name
        code_to_name: Dict mapping nin_kode to nin_hovedtyper
        min_area: Minimum polygon area in m2
        max_area: Maximum polygon area in m2
        nodata: NoData value for argmax band
        prob_aggregation: How to aggregate probabilities across polygon pixels:
                         "centroid" = sample single pixel at centroid (fast, less accurate)
                         "mean" = average across all pixels (slower, more accurate)
                         "median" = median across all pixels (slowest, most robust)

    Returns:
        GeoDataFrame with vectorized polygons and probability columns
    """
    # Create mask for target classes
    mask = np.isin(argmax, target_class_ids) & (argmax != nodata)

    if not mask.any():
        return None

    # Vectorize using rasterio.features.shapes
    # This creates polygons for all connected pixels of same value
    polygons_by_class = defaultdict(list)

    for geom, value in shapes(argmax, mask=mask, transform=transform):
        class_id = int(value)
        if class_id in target_class_ids:
            polygons_by_class[class_id].append(shape(geom))

    if not polygons_by_class:
        return None

    # Build features with full probability distributions
    features = []
    for class_id, polygons in polygons_by_class.items():
        for poly in polygons:
            # Extract probabilities based on aggregation method
            if prob_aggregation == "centroid":
                # Fast: sample single pixel at centroid
                centroid = poly.centroid
                col, row = ~transform * (centroid.x, centroid.y)
                row, col = int(row), int(col)

                # Bounds check
                if not (0 <= row < argmax.shape[0] and 0 <= col < argmax.shape[1]):
                    continue

                # Extract probabilities for all 14 classes at this location
                probs = class_probs[:, row, col]

            else:
                # Mean or median: aggregate across all pixels in polygon
                # Create a mask for pixels within this polygon
                from rasterio.features import rasterize

                # Get polygon bounds in pixel coordinates
                bounds = poly.bounds
                min_col, min_row = ~transform * (bounds[0], bounds[3])
                max_col, max_row = ~transform * (bounds[2], bounds[1])

                min_col, min_row = int(max(0, min_col)), int(max(0, min_row))
                max_col, max_row = int(min(argmax.shape[1], max_col)), int(min(argmax.shape[0], max_row))

                # Skip if polygon is outside window
                if min_col >= max_col or min_row >= max_row:
                    continue

                # Create window transform for this polygon extent
                window_transform = transform * rasterio.Affine.translation(min_col, min_row)

                # Rasterize polygon to create mask
                height = max_row - min_row
                width = max_col - min_col

                try:
                    poly_mask = rasterize(
                        [(poly, 1)],
                        out_shape=(height, width),
                        transform=window_transform,
                        fill=0,
                        dtype=np.uint8
                    ).astype(bool)

                    # Extract probability values for pixels within polygon
                    # class_probs shape: (14, H, W)
                    probs_window = class_probs[:, min_row:max_row, min_col:max_col]

                    # Aggregate probabilities
                    if prob_aggregation == "mean":
                        probs = np.array([probs_window[i][poly_mask].mean() for i in range(NUM_CLASSES)])
                    elif prob_aggregation == "median":
                        probs = np.array([np.median(probs_window[i][poly_mask]) for i in range(NUM_CLASSES)])
                    else:
                        raise ValueError(f"Unknown prob_aggregation: {prob_aggregation}")

                except Exception as e:
                    # Fallback to centroid if rasterization fails
                    centroid = poly.centroid
                    col, row = ~transform * (centroid.x, centroid.y)
                    row, col = int(row), int(col)
                    if not (0 <= row < argmax.shape[0] and 0 <= col < argmax.shape[1]):
                        continue
                    probs = class_probs[:, row, col]

            # Build feature dictionary
            feature = {
                'geometry': poly,
                'class_id': class_id,
                'class_name': class_mapping.get(class_id, f'class_{class_id}')
            }

            # Add probability columns (NA-F, NA-IA01, etc.)
            # Bands 3-16 correspond to classes 1-14
            for i in range(NUM_CLASSES):
                class_id_for_prob = i + 1
                nin_kode = get_nin_kode_for_class(class_id_for_prob)
                feature[nin_kode] = float(probs[i])

            features.append(feature)

    if not features:
        return None

    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(features, crs=transform.crs if hasattr(transform, 'crs') else None)

    # Calculate area and filter
    gdf['area_m2'] = gdf.geometry.area

    if min_area is not None:
        gdf = gdf[gdf.area_m2 >= min_area]
    if max_area is not None:
        gdf = gdf[gdf.area_m2 <= max_area]

    if len(gdf) == 0:
        return None

    # Calculate uncertainty metrics
    na_columns = [col for col in gdf.columns if col.startswith('NA-')]
    if na_columns:
        gdf = calculate_uncertainty_metrics(gdf, na_columns, code_to_name)

    return gdf


def get_nin_kode_for_class(class_id: int) -> str:
    """Map class_id to NiN code (NA-*)."""
    # Hardcoded mapping based on CSV
    mapping = {
        1: 'NA-F',
        2: 'NA-IA01',
        3: 'NA-TA01',
        4: 'NA-TA03',
        5: 'NA-TA04',
        6: 'NA-TC08',
        7: 'NA-TD01',
        8: 'NA-TD06',
        9: 'NA-TE02',
        10: 'NA-TE05',
        11: 'NA-TG01',
        12: 'NA-VA01',
        13: 'NA-VC03',
        14: 'NA-VC04'
    }
    return mapping.get(class_id, f'class_{class_id}')


def process_window_task(args: Tuple) -> Optional[gpd.GeoDataFrame]:
    """
    Worker function to process a single window.

    Args:
        args: Tuple of (raster_path, window, target_class_ids, params)

    Returns:
        GeoDataFrame with vectorized predictions or None
    """
    raster_path, window, target_class_ids, params = args

    try:
        with rasterio.open(raster_path) as src:
            # Read argmax band (band 1)
            argmax = src.read(BAND_ARGMAX, window=window)

            # Read all class probability bands (bands 3-16)
            class_probs = src.read(
                list(range(BAND_CLASS_PROBS_START, BAND_CLASS_PROBS_END + 1)),
                window=window
            )

            # Get window transform
            transform = src.window_transform(window)

            # Vectorize this window
            result = vectorize_window(
                argmax=argmax,
                class_probs=class_probs,
                transform=transform,
                target_class_ids=target_class_ids,
                class_mapping=params['class_mapping'],
                code_to_name=params['code_to_name'],
                min_area=params.get('min_area'),
                max_area=params.get('max_area'),
                nodata=255,
                prob_aggregation=params.get('prob_aggregation', 'median')
            )

            # Add CRS if not already set
            if result is not None and result.crs is None:
                result = result.set_crs(src.crs)

            return result

    except Exception as e:
        logger.error(f"Error processing window {window}: {e}")
        return None


def grid_cell_to_windows(
    grid_geom,
    transform: rasterio.Affine,
    raster_width: int,
    raster_height: int,
    window_size: int = 1024,
    overlap: int = 128
) -> List[Window]:
    """
    Generate raster windows that cover a grid cell geometry.

    Args:
        grid_geom: Shapely geometry of the grid cell
        transform: Raster affine transform
        raster_width: Raster width in pixels
        raster_height: Raster height in pixels
        window_size: Window size in pixels
        overlap: Overlap between windows in pixels

    Returns:
        List of Window objects covering the grid cell
    """
    from shapely.geometry import box

    # Get grid cell bounds
    minx, miny, maxx, maxy = grid_geom.bounds

    # Convert to pixel coordinates
    col_min, row_max = ~transform * (minx, miny)
    col_max, row_min = ~transform * (maxx, maxy)

    # Round to integers and clip to raster bounds
    col_min = int(max(0, col_min))
    col_max = int(min(raster_width, col_max))
    row_min = int(max(0, row_min))
    row_max = int(min(raster_height, row_max))

    # Generate windows within this grid cell
    windows = []
    step = window_size - overlap

    for row in range(row_min, row_max, step):
        for col in range(col_min, col_max, step):
            # Calculate window dimensions
            height = min(window_size, row_max - row)
            width = min(window_size, col_max - col)

            if height > 0 and width > 0:
                windows.append(Window(col, row, width, height))

    return windows


def filter_windows_with_data(
    raster_path: str,
    windows: List[Window],
    nodata: int = 255,
    sample_ratio: float = 0.1
) -> List[Window]:
    """
    Filter windows to only those containing valid data (not all nodata).

    Args:
        raster_path: Path to raster file
        windows: List of windows to filter
        nodata: Nodata value
        sample_ratio: Fraction of window to sample for quick check (0.1 = 10%)

    Returns:
        List of windows with valid data
    """
    valid_windows = []

    with rasterio.open(raster_path) as src:
        for window in windows:
            # Read a sample of the window (just Band 1 - argmax)
            # Use decimation to speed up check
            sample_data = src.read(
                BAND_ARGMAX,
                window=window,
                out_shape=(
                    max(1, int(window.height * sample_ratio)),
                    max(1, int(window.width * sample_ratio))
                )
            )

            # Check if window has any valid data
            if np.any(sample_data != nodata):
                valid_windows.append(window)

    return valid_windows


def generate_windows(
    src: rasterio.DatasetReader,
    window_size: int = 1024,
    overlap: int = 128
) -> List[Window]:
    """
    Generate overlapping windows for raster processing.

    Args:
        src: Open rasterio dataset
        window_size: Size of each window in pixels
        overlap: Overlap between windows in pixels

    Returns:
        List of Window objects
    """
    windows = []
    step = window_size - overlap

    for row in range(0, src.height, step):
        for col in range(0, src.width, step):
            # Calculate window dimensions
            height = min(window_size, src.height - row)
            width = min(window_size, src.width - col)

            window = Window(col, row, width, height)
            windows.append(window)

    return windows


def clip_to_grid_extent(
    gdf: gpd.GeoDataFrame,
    grid_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Clip predictions to grid extent to remove edge artifacts."""
    grid_extent = box(*grid_gdf.total_bounds)
    return gdf.clip(grid_extent)


def select_predictions_per_grid(
    gdf: gpd.GeoDataFrame,
    grid_gdf: gpd.GeoDataFrame,
    grid_id_col: str,
    n_per_grid: int,
    selection_strategy: str,
    seed: int = 42
) -> gpd.GeoDataFrame:
    """
    Select predictions per grid cell.

    Args:
        gdf: GeoDataFrame with predictions
        grid_gdf: Grid GeoDataFrame
        grid_id_col: Column name for grid ID
        n_per_grid: Number of predictions to select per grid (ignored if strategy='all')
        selection_strategy: 'top', 'bottom', 'random', or 'all'
        seed: Random seed for reproducible selection

    Returns:
        GeoDataFrame with selected predictions
    """
    logger.info("Performing spatial join (predictions → grid)...")
    gdf_with_grid = gpd.sjoin(
        gdf,
        grid_gdf[[grid_id_col, 'geometry']],
        how='left',
        predicate='intersects'
    )
    logger.success(" Spatial join complete")

    if selection_strategy == 'all':
        logger.info(f"Selecting ALL predictions (no limit per grid)...")
    else:
        logger.info(f"Selecting {n_per_grid} predictions per grid cell...")

    selected = []

    for grid_id, group in gdf_with_grid.groupby(grid_id_col):
        if pd.isna(grid_id):
            continue

        if selection_strategy == 'all':
            sel = group
        elif selection_strategy == 'top':
            sel = group.nlargest(min(n_per_grid, len(group)), 'confidence_1')
        elif selection_strategy == 'bottom':
            sel = group.nsmallest(min(n_per_grid, len(group)), 'confidence_1')
        elif selection_strategy == 'random':
            sel = group.sample(
                n=min(n_per_grid, len(group)),
                random_state=seed
            )
        else:
            raise ValueError(f"Unknown selection_strategy: {selection_strategy}")

        # Don't store grid_id permanently
        sel = sel.copy()
        selected.append(sel)

    if not selected:
        return gpd.GeoDataFrame()

    result = gpd.GeoDataFrame(
        pd.concat(selected, ignore_index=True),
        crs=gdf.crs
    )

    # Remove spatial join column
    if 'index_right' in result.columns:
        result = result.drop(columns=['index_right'])

    logger.info(f"  Selected {len(result)} predictions total")

    return result


# Removed stratify_grid_cells function - no longer needed


def process_predictions_from_raster(
    predictions_raster: str,
    grid_path: str,
    output_path: str,
    csv_mapping: str,
    target_classes: Union[str, List[str]],
    selection_strategy: str = 'top',
    max_per_window: int = 50,
    min_area: Optional[float] = None,
    max_area: Optional[float] = None,
    window_size: int = 1024,
    overlap: int = 128,
    n_workers: int = 8,
    seed: int = 42,
    grid_id_col: str = 'id',
    test_mode: bool = False,
    n_windows: Optional[int] = None,
    dissolve: bool = False,
    prob_aggregation: str = 'median',
    geographic_sampling: Optional[GeographicSamplingConfig] = None
) -> None:
    """
    Process prediction raster to extract and vectorize target classes.

    Args:
        predictions_raster: Path to prediction raster (TIF)
        grid_path: Path to grid GeoPackage
        output_path: Output GeoPackage path
        csv_mapping: Path to CSV class mapping file
        target_classes: Target class name (str) or list of class names (List[str])
        selection_strategy: 'top', 'bottom', 'random', or 'all'
        max_per_window: Maximum predictions per window
        min_area: Minimum polygon area in m2
        max_area: Maximum polygon area in m2
        window_size: Window size in pixels
        overlap: Window overlap in pixels
        n_workers: Number of parallel workers
        seed: Random seed
        grid_id_col: Column name for grid ID
        test_mode: If True, process only first 10 windows (deprecated, use n_windows instead)
        n_windows: If specified, process only first N windows (overrides test_mode)
        dissolve: If True, dissolve touching polygons of the same class (default: False)
        prob_aggregation: Method to aggregate probabilities across polygon pixels:
                         'centroid' = sample single pixel at centroid (fast, less accurate)
                         'mean' = average across all pixels (slower, more accurate)
                         'median' = median across all pixels (slowest, most robust) [DEFAULT]
        geographic_sampling: Geographic sampling configuration (optional)
    """
    logger.info("="*60)
    logger.info("RASTER-BASED PREDICTION PROCESSING")
    logger.info("="*60)

    # Load class mappings
    logger.info(f"Loading class mappings from {csv_mapping}...")
    class_mapping, code_to_name = load_class_mapping_from_csv(csv_mapping)
    logger.info(f"Loaded {len(class_mapping)} classes")

    # Normalize target_classes to list
    if isinstance(target_classes, str):
        target_classes = [target_classes]

    # Determine target class IDs
    target_class_ids = [
        get_class_id_by_name(class_mapping, cls) for cls in target_classes
    ]

    if len(target_classes) == 1:
        logger.info(f"Target class: {target_classes[0]} (class_id={target_class_ids[0]})")
    else:
        logger.info(f"Target classes: {target_classes}")
        logger.info(f"Class IDs: {target_class_ids}")

    # Load grid
    logger.info(f"Loading grid from {grid_path}...")
    grid_gdf = gpd.read_file(grid_path)
    logger.info(f"Found {len(grid_gdf)} grid cells")

    # Auto-detect or create grid ID column
    if grid_id_col not in grid_gdf.columns:
        # Try common alternatives
        for alt_col in ['fid', 'FID', 'ID', 'grid_id', 'cell_id']:
            if alt_col in grid_gdf.columns:
                grid_id_col = alt_col
                logger.info(f"  Using '{grid_id_col}' as grid ID column")
                break
        else:
            # No ID column found, create one
            grid_gdf['grid_id'] = range(len(grid_gdf))
            grid_id_col = 'grid_id'
            logger.info(f"  Created 'grid_id' column (no ID column found)")

    # Open raster and generate windows from grid cells
    logger.info(f"Opening raster: {predictions_raster}")
    with rasterio.open(predictions_raster) as src:
        logger.info(f"  Size: {src.width} x {src.height} pixels")
        logger.info(f"  CRS: {src.crs}")
        logger.info(f"  Bands: {src.count}")

        # Ensure CRS match
        if grid_gdf.crs != src.crs:
            logger.info(f"  Reprojecting grid from {grid_gdf.crs} to {src.crs}...")
            grid_gdf = grid_gdf.to_crs(src.crs)

        # Apply geographic sampling or standard grid processing
        geo_samp_enabled = geographic_sampling and geographic_sampling.enabled
        target_n_polygons = geographic_sampling.target_n_polygons if geo_samp_enabled else None
        geo_samp_seed = geographic_sampling.seed if (geo_samp_enabled and geographic_sampling.seed) else seed

        if geo_samp_enabled:
            logger.info(f"{'='*60}")
            logger.info(f"GEOGRAPHIC SAMPLING: Random Tiles")
            logger.info(f"{'='*60}")
            logger.info(f"Target polygons: {target_n_polygons}")
            logger.info(f"Max per window: {max_per_window}")
            logger.info(f"Seed: {geo_samp_seed}")

            # Random shuffle of grid cells
            logger.info("Shuffling grid cells randomly...")
            rng = np.random.RandomState(geo_samp_seed)
            shuffled_idx = rng.permutation(len(grid_gdf))
            grid_cells_to_process = grid_gdf.iloc[shuffled_idx].reset_index(drop=True)

        else:
            # Standard processing (no geographic sampling)
            grid_cells_to_process = grid_gdf.copy()

            # Handle grid limiting (n_windows is now n_grids)
            if n_windows is not None:
                logger.info(f"Limiting to first {n_windows} grid cells")
                grid_cells_to_process = grid_cells_to_process.iloc[:n_windows]
            elif test_mode:
                logger.info(f"TEST MODE: Processing only first 10 grid cells")
                grid_cells_to_process = grid_cells_to_process.iloc[:10]

        # Generate windows from grid cells
        # Disable overlap for geographic sampling or random selection to avoid inconsistencies
        disable_overlap = geo_samp_enabled or selection_strategy == 'random'
        effective_overlap = 0 if disable_overlap else overlap

        if disable_overlap:
            reason = "geographic sampling" if geo_samp_enabled else "random selection"
            logger.info(f"Generating windows from grid cells ({window_size}x{window_size}, no overlap for {reason})...")
        else:
            logger.info(f"Generating windows from grid cells ({window_size}x{window_size} with {overlap}px overlap)...")

        windows = []

        for idx, row in grid_cells_to_process.iterrows():
            cell_windows = grid_cell_to_windows(
                row.geometry,
                src.transform,
                src.width,
                src.height,
                window_size=window_size,
                overlap=effective_overlap
            )
            windows.extend(cell_windows)

        logger.info(f"  Generated {len(windows)} windows from {len(grid_cells_to_process)} grid cells")

        # For geographic sampling, shuffle windows across all grid cells
        # to ensure better spatial distribution of samples
        if geo_samp_enabled:
            logger.info("  Shuffling windows across all grid cells for better spatial distribution...")
            rng = np.random.RandomState(geo_samp_seed)
            shuffled_idx = rng.permutation(len(windows))
            windows = [windows[i] for i in shuffled_idx]

    # Prepare worker parameters
    params = {
        'class_mapping': class_mapping,
        'code_to_name': code_to_name,
        'min_area': min_area,
        'max_area': max_area,
        'prob_aggregation': prob_aggregation
    }

    # Process windows in parallel
    logger.info(f"Processing {len(windows)} windows with {n_workers} workers...")

    # Determine early stopping criteria
    max_windows_with_data = None
    total_polygon_count = 0

    if geo_samp_enabled and target_n_polygons:
        # Geographic sampling: stop when target polygon count reached
        logger.info(f"  Will stop after collecting {target_n_polygons} polygons")
    elif n_windows is not None or test_mode:
        # Legacy: limit to N windows with actual predictions (not empty)
        max_windows_with_data = 50 if test_mode else (n_windows if n_windows and n_windows <= 1000 else None)
        if max_windows_with_data:
            logger.info(f"  Will stop after finding {max_windows_with_data} windows with data")

    tasks = [
        (predictions_raster, window, target_class_ids, params)
        for window in windows
    ]

    all_results = []
    windows_with_data = 0

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(process_window_task, task) for task in tasks]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Vectorizing windows"):
            result = future.result()
            if result is not None and len(result) > 0:
                # Apply max_per_window limit
                if max_per_window and len(result) > max_per_window:
                    # Select top/bottom/random based on selection_strategy
                    if selection_strategy == 'top':
                        result = result.nlargest(max_per_window, 'confidence_1')
                    elif selection_strategy == 'bottom':
                        result = result.nsmallest(max_per_window, 'confidence_1')
                    elif selection_strategy == 'random':
                        result = result.sample(n=max_per_window, random_state=seed)
                    # 'all' strategy: don't limit

                all_results.append(result)
                windows_with_data += 1
                total_polygon_count += len(result)

                # Check stopping criteria
                should_stop = False

                if geo_samp_enabled and target_n_polygons and total_polygon_count >= target_n_polygons:
                    logger.info(f"  Stopping: collected {total_polygon_count} polygons (target: {target_n_polygons})")
                    should_stop = True
                elif max_windows_with_data and windows_with_data >= max_windows_with_data:
                    logger.info(f"  Stopping early: found {windows_with_data} windows with data")
                    should_stop = True

                if should_stop:
                    # Cancel remaining futures
                    for f in futures:
                        f.cancel()
                    break

    if not all_results:
        logger.warning(" No predictions found for target class(es)!")
        return

    logger.info(f"Processed {windows_with_data} windows with data")

    logger.info(f"Concatenating {len(all_results)} window results...")
    all_gdf = gpd.GeoDataFrame(
        pd.concat(all_results, ignore_index=True),
        crs=all_results[0].crs
    )
    logger.info(f"  Total predictions before overlap removal: {len(all_gdf):,}")

    # Dissolve touching polygons of the same class
    if dissolve:
        logger.info("Dissolving touching polygons of the same class...")
        initial_count = len(all_gdf)

        # Group by class and dissolve
        dissolved_dfs = []
        for class_id in all_gdf['class_id'].unique():
            class_gdf = all_gdf[all_gdf['class_id'] == class_id].copy()

            # Dissolve geometries
            dissolved_geom = class_gdf.unary_union

            # Convert back to GeoDataFrame
            if dissolved_geom.geom_type == 'Polygon':
                dissolved_geom = [dissolved_geom]
            elif dissolved_geom.geom_type == 'MultiPolygon':
                dissolved_geom = list(dissolved_geom.geoms)
            else:
                dissolved_geom = []

            # Create features for each dissolved polygon
            for geom in dissolved_geom:
                # Find all polygons that contributed to this dissolved geometry
                # Use spatial join or intersection to find contributing polygons
                contributing = class_gdf[class_gdf.geometry.intersects(geom)]

                if len(contributing) == 0:
                    continue

                # Aggregate probabilities using weighted mean (by area)
                contributing['area'] = contributing.geometry.area
                total_area = contributing['area'].sum()

                # Create new feature with dissolved geometry
                feature = {
                    'geometry': geom,
                    'class_id': class_id,
                    'class_name': contributing.iloc[0]['class_name']  # Class name is same for all
                }

                # Aggregate numeric columns (probabilities and uncertainty metrics)
                for col in class_gdf.columns:
                    if col not in ['geometry', 'class_id', 'class_name', 'area']:
                        if pd.api.types.is_numeric_dtype(class_gdf[col]):
                            # Weighted mean by area
                            feature[col] = (contributing[col] * contributing['area']).sum() / total_area
                        else:
                            # Non-numeric: take mode or first value
                            feature[col] = contributing[col].mode().iloc[0] if len(contributing[col].mode()) > 0 else contributing[col].iloc[0]

                dissolved_dfs.append(feature)

        # Create new GeoDataFrame
        all_gdf = gpd.GeoDataFrame(dissolved_dfs, crs=all_gdf.crs)
        logger.info(f"  Predictions after dissolve: {len(all_gdf):,} (reduced from {initial_count:,})")

    # Select predictions per grid (unless geographic sampling already handled it)
    if geo_samp_enabled:
        # Geographic sampling: already limited at window level
        # Just do spatial join to add grid_id
        logger.info("Performing spatial join (predictions → grid)...")
        selected_gdf = gpd.sjoin(
            all_gdf,
            grid_gdf[[grid_id_col, 'geometry']],
            how='left',
            predicate='intersects'
        )
        selected_gdf['grid_id'] = selected_gdf[grid_id_col]
        selected_gdf = selected_gdf.drop(columns=['index_right'], errors='ignore')

        # Trim to exact target if we collected more
        if target_n_polygons and len(selected_gdf) > target_n_polygons:
            selected_gdf = selected_gdf.iloc[:target_n_polygons]

        logger.info(f"  Selected {len(selected_gdf):,} predictions (geographic sampling)")
    else:
        # Standard: select per grid
        selected_gdf = select_predictions_per_grid(
            all_gdf,
            grid_gdf,
            grid_id_col=grid_id_col,
            n_per_grid=max_per_window,  # Use renamed parameter
            selection_strategy=selection_strategy,
            seed=seed
        )

    if len(selected_gdf) == 0:
        logger.warning(" No predictions selected!")
        return

    # Add unique prediction ID
    selected_gdf['geom_id'] = np.arange(selected_gdf.shape[0]) + 1  # Start from 1, not 0

    # Reorder columns in logical groupings
    preferred_order = [
        # Core identifiers
        'geom_id',
        'area_m2',
        'class_id',
        'class_name',

        # Top 3 predictions with confidence
        'class_1',
        'confidence_1',
        'class_2',
        'confidence_2',
        'class_3',
        'confidence_3',

        # Uncertainty metrics
        'uncertainty_entropy',
        'uncertainty_score',
        'uncertainty_category',

        # Geographic location
        'longitude',
        'latitude',
        'kommune',
        'fylke',
        'bioklimatisk_sone',
        'bioklimatisk_seksjon',

        # Environmental variables
        'elevation_mean',
        'elevation_std',
        'slope_mean',
        'slope_std',
        'twi_mean',
        'twi_std',

        # Data provenance
        'rgb_project',
        'rgb_year',
        'dtm_project',
        'dtm_year',

        # Geometry (must be last for GeoDataFrame)
        'geometry'
    ]

    # Get existing columns
    existing_cols = selected_gdf.columns.tolist()

    # Build final column order: preferred columns that exist + any remaining columns
    final_order = [col for col in preferred_order if col in existing_cols]
    remaining_cols = [col for col in existing_cols if col not in final_order and col != 'geometry']

    # Add any remaining columns (like NA-* probability columns)
    final_order.extend(remaining_cols)

    # Ensure geometry is last
    if 'geometry' in existing_cols:
        if 'geometry' in final_order:
            final_order.remove('geometry')
        final_order.append('geometry')

    # Reorder the dataframe
    selected_gdf = selected_gdf[final_order]

    # Save to GeoPackage
    logger.info(f"Saving {len(selected_gdf):,} predictions to {output_path}...")
    output_path_obj = Path(output_path)
    output_path_obj.parent.mkdir(parents=True, exist_ok=True)
    selected_gdf.to_file(output_path, driver='GPKG')

    # Print summary
    logger.info("="*60)
    logger.info("PROCESSING SUMMARY")
    logger.info("="*60)
    logger.info(f"Windows processed: {len(windows)}")
    logger.info(f"Windows with data: {len(all_results)}")
    logger.info(f"Total predictions extracted: {len(all_gdf):,}")
    logger.info(f"Predictions selected: {len(selected_gdf):,}")
    logger.success(f"Output saved to: {output_path}")
    logger.info("="*60)
