"""
Extraction functions for enriching GeoPackages with metadata from various sources.

This module provides functions to extract:
- Geographic coordinates (lat/lon in WGS84)
- Terrain statistics from DTM (elevation, slope)
- Hydrology statistics from TWI
- Administrative boundaries (kommune, fylke)
- Biogeographic zones
- Data provenance from mosaic footprints

Uses batch processing for efficient raster extraction.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import geometry_mask
from scipy import ndimage
from shapely.geometry import box
from loguru import logger
from pathlib import Path
from typing import Optional
from tqdm import tqdm
import warnings


# Target CRS for all operations
TARGET_CRS = "EPSG:25833"
WGS84_CRS = "EPSG:4326"

# Block processing parameters
BLOCK_SIZE = 5000  # meters - size of processing blocks
BLOCK_BUFFER = 50  # meters - buffer for edge effects in slope calculation


def calculate_slope_horn(dem: np.ndarray, resolution: float) -> np.ndarray:
    """
    Calculate slope using Horn's method (3x3 weighted gradient).

    Args:
        dem: 2D array of elevation values
        resolution: Cell size in meters

    Returns:
        Slope in degrees (0-90)
    """
    # Horn's method kernels
    kernel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ]) / (8 * resolution)

    kernel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ]) / (8 * resolution)

    # Handle nodata
    valid_mask = np.isfinite(dem)
    dem_filled = np.where(valid_mask, dem, 0)

    dzdx = ndimage.convolve(dem_filled, kernel_x, mode='reflect')
    dzdy = ndimage.convolve(dem_filled, kernel_y, mode='reflect')

    slope_rad = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
    slope_deg = np.degrees(slope_rad)

    # Mask invalid areas
    slope_deg = np.where(valid_mask, slope_deg, np.nan)

    return slope_deg


def calculate_hillshade(dem: np.ndarray, resolution: float, azimuth: float = 315, altitude: float = 45) -> np.ndarray:
    """
    Calculate hillshade from DEM using standard illumination model.

    Args:
        dem: 2D array of elevation values
        resolution: Cell size in meters
        azimuth: Light source azimuth in degrees (0-360, 0=N, 90=E, 180=S, 270=W)
        altitude: Light source altitude/elevation angle in degrees (0-90)

    Returns:
        Hillshade values 0-255
    """
    # Convert angles to radians
    zenith_rad = np.radians(90 - altitude)
    azimuth_rad = np.radians(360 - azimuth + 90)  # Convert to mathematical angle

    # Calculate gradients using Horn's method
    kernel_x = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ]) / (8 * resolution)

    kernel_y = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ]) / (8 * resolution)

    # Handle nodata
    valid_mask = np.isfinite(dem)
    dem_filled = np.where(valid_mask, dem, 0)

    dzdx = ndimage.convolve(dem_filled, kernel_x, mode='reflect')
    dzdy = ndimage.convolve(dem_filled, kernel_y, mode='reflect')

    # Calculate slope and aspect
    slope_rad = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
    aspect_rad = np.arctan2(-dzdx, dzdy)  # Note negative dzdx for correct orientation

    # Calculate hillshade using illumination model
    hillshade = (
        np.cos(zenith_rad) * np.cos(slope_rad) +
        np.sin(zenith_rad) * np.sin(slope_rad) * np.cos(azimuth_rad - aspect_rad)
    )

    # Scale to 0-255 range
    hillshade = np.clip(hillshade, 0, 1) * 255

    # Mask invalid areas
    hillshade = np.where(valid_mask, hillshade, np.nan)

    return hillshade.astype(np.uint8)


def calculate_multidirectional_hillshade(dem: np.ndarray, resolution: float, altitude: float = 45) -> np.ndarray:
    """
    Calculate multi-directional hillshade using 6 azimuths (ArcGIS standard).

    Uses 6 light source directions at 60-degree intervals (0°, 60°, 120°, 180°, 240°, 300°)
    and combines them for enhanced terrain visualization.

    Args:
        dem: 2D array of elevation values
        resolution: Cell size in meters
        altitude: Light source altitude/elevation angle in degrees (0-90)

    Returns:
        Combined hillshade values 0-255
    """
    # ArcGIS standard 6 azimuths at 60-degree intervals
    azimuths = [0, 60, 120, 180, 240, 300]

    # Calculate hillshade for each azimuth
    hillshades = []
    for azimuth in azimuths:
        hs = calculate_hillshade(dem, resolution, azimuth, altitude)
        # Convert back to 0-1 range for averaging
        hs_normalized = hs.astype(np.float32) / 255.0
        hillshades.append(hs_normalized)

    # Combine using mean (alternative: could use weighted average)
    combined = np.nanmean(np.stack(hillshades, axis=0), axis=0)

    # Scale back to 0-255
    combined = (combined * 255).astype(np.uint8)

    return combined


def create_spatial_blocks(gdf: gpd.GeoDataFrame, block_size: float = BLOCK_SIZE) -> gpd.GeoDataFrame:
    """
    Create spatial blocks covering the extent of the GeoDataFrame.

    Only creates blocks that actually intersect with polygons to avoid
    processing empty blocks over large geographic extents.

    Args:
        gdf: GeoDataFrame with polygons
        block_size: Size of blocks in meters

    Returns:
        GeoDataFrame with block geometries and indices
    """
    total_bounds = gdf.total_bounds  # (minx, miny, maxx, maxy)
    minx, miny, maxx, maxy = total_bounds

    # Build spatial index for efficient intersection testing
    sindex = gdf.sindex

    blocks = []
    block_id = 0

    y = miny
    while y < maxy:
        x = minx
        while x < maxx:
            block_geom = box(x, y, x + block_size, y + block_size)

            # Only add blocks that intersect with at least one polygon
            candidate_idx = list(sindex.intersection(block_geom.bounds))
            if candidate_idx:
                # Verify actual intersection (not just bounding box)
                if gdf.iloc[candidate_idx].intersects(block_geom).any():
                    blocks.append({'block_id': block_id, 'geometry': block_geom})
                    block_id += 1

            x += block_size
        y += block_size

    blocks_gdf = gpd.GeoDataFrame(blocks, crs=gdf.crs)
    return blocks_gdf


def extract_raster_stats_batch(
    gdf: gpd.GeoDataFrame,
    raster_path: str,
    compute_slope: bool = False,
    stat_prefix: str = "raster"
) -> gpd.GeoDataFrame:
    """
    Extract raster statistics using batch/block processing.

    Processes polygons in spatial blocks to minimize raster I/O.

    Args:
        gdf: GeoDataFrame with polygons (must have unique index)
        raster_path: Path to raster file
        compute_slope: Whether to compute slope from DTM
        stat_prefix: Prefix for output columns (e.g., "elevation", "twi")

    Returns:
        GeoDataFrame with added statistics columns:
        - {stat_prefix}_mean: Mean value across all pixels in polygon
        - {stat_prefix}_median: Median value across all pixels in polygon
        - {stat_prefix}_std: Standard deviation across all pixels
        - slope_mean, slope_median, slope_std: If compute_slope=True
    """
    logger.info(f"Extracting {stat_prefix} statistics using batch processing...")

    # Initialize result columns
    gdf = gdf.copy()
    gdf[f'{stat_prefix}_mean'] = np.nan
    gdf[f'{stat_prefix}_median'] = np.nan
    gdf[f'{stat_prefix}_std'] = np.nan
    if compute_slope:
        gdf['slope_mean'] = np.nan
        gdf['slope_median'] = np.nan
        gdf['slope_std'] = np.nan

    # Create spatial blocks
    blocks = create_spatial_blocks(gdf)
    logger.info(f"  Created {len(blocks)} spatial blocks")

    # Open raster once
    with rasterio.open(raster_path) as src:
        resolution = abs(src.res[0])
        nodata = src.nodata

        # Process each block
        for _, block_row in tqdm(blocks.iterrows(), total=len(blocks), desc=f"Processing {stat_prefix}"):
            block_geom = block_row.geometry
            block_bounds = block_geom.bounds

            # Find polygons intersecting this block
            polygon_indices = gdf.index[gdf.intersects(block_geom)].tolist()
            if not polygon_indices:
                continue

            # Read raster data for block with buffer
            buffered_bounds = (
                block_bounds[0] - BLOCK_BUFFER,
                block_bounds[1] - BLOCK_BUFFER,
                block_bounds[2] + BLOCK_BUFFER,
                block_bounds[3] + BLOCK_BUFFER
            )

            try:
                window = from_bounds(*buffered_bounds, src.transform)

                # Clamp window to valid range
                row_start = max(0, int(window.row_off))
                row_stop = min(src.height, int(window.row_off + window.height))
                col_start = max(0, int(window.col_off))
                col_stop = min(src.width, int(window.col_off + window.width))

                if row_stop <= row_start or col_stop <= col_start:
                    continue

                window = rasterio.windows.Window(
                    col_off=col_start,
                    row_off=row_start,
                    width=col_stop - col_start,
                    height=row_stop - row_start
                )

                data = src.read(1, window=window).astype(np.float32)
                window_transform = src.window_transform(window)

                # Handle nodata
                if nodata is not None:
                    data = np.where(data == nodata, np.nan, data)

            except Exception as e:
                warnings.warn(f"Failed to read block: {e}")
                continue

            # Compute slope if needed (once per block)
            slope_data = None
            if compute_slope:
                slope_data = calculate_slope_horn(data, resolution)

            # Process each polygon in this block
            for idx in polygon_indices:
                geom = gdf.loc[idx, 'geometry']

                try:
                    # Create mask for this polygon
                    mask = geometry_mask(
                        [geom],
                        out_shape=data.shape,
                        transform=window_transform,
                        invert=True
                    )

                    # Extract masked values
                    masked_data = np.where(mask, data, np.nan)
                    valid_values = masked_data[np.isfinite(masked_data)]

                    if len(valid_values) > 0:
                        gdf.loc[idx, f'{stat_prefix}_mean'] = float(np.mean(valid_values))
                        gdf.loc[idx, f'{stat_prefix}_median'] = float(np.median(valid_values))
                        gdf.loc[idx, f'{stat_prefix}_std'] = float(np.std(valid_values))

                    # Extract slope stats
                    if compute_slope and slope_data is not None:
                        masked_slope = np.where(mask, slope_data, np.nan)
                        valid_slope = masked_slope[np.isfinite(masked_slope)]

                        if len(valid_slope) > 0:
                            gdf.loc[idx, 'slope_mean'] = float(np.mean(valid_slope))
                            gdf.loc[idx, 'slope_median'] = float(np.median(valid_slope))
                            gdf.loc[idx, 'slope_std'] = float(np.std(valid_slope))

                except Exception as e:
                    # Polygon might not intersect valid raster area
                    pass

    return gdf


def load_and_reproject_vector(
    path: str,
    target_crs: str = TARGET_CRS
) -> Optional[gpd.GeoDataFrame]:
    """
    Load a vector file and reproject to target CRS if needed.

    Args:
        path: Path to vector file (GeoPackage or Shapefile)
        target_crs: Target CRS (default: EPSG:25833)

    Returns:
        GeoDataFrame in target CRS, or None if failed
    """
    try:
        gdf = gpd.read_file(path)
        if gdf.crs is None:
            warnings.warn(f"No CRS defined for {path}, assuming {target_crs}")
            gdf = gdf.set_crs(target_crs)
        elif str(gdf.crs) != target_crs:
            logger.info(f"  Reprojecting from {gdf.crs} to {target_crs}...")
            gdf = gdf.to_crs(target_crs)
        return gdf
    except Exception as e:
        warnings.warn(f"Failed to load {path}: {e}")
        return None


def extract_vector_attribute(
    gdf: gpd.GeoDataFrame,
    ref_path: str,
    ref_col: str,
    output_col: str,
    how: str = "largest"
) -> gpd.GeoDataFrame:
    """
    Extract an attribute from a reference vector layer using spatial join.

    Args:
        gdf: GeoDataFrame with polygons
        ref_path: Path to reference vector file
        ref_col: Column name in reference layer to extract
        output_col: Output column name in result
        how: How to handle multiple matches: "largest" (by overlap area) or "first"

    Returns:
        GeoDataFrame with added column
    """
    logger.info(f"Extracting {output_col} from {Path(ref_path).name}...")

    ref_gdf = load_and_reproject_vector(ref_path)
    if ref_gdf is None or ref_col not in ref_gdf.columns:
        warnings.warn(f"Column '{ref_col}' not found in {ref_path}")
        gdf = gdf.copy()
        gdf[output_col] = None
        return gdf

    # Spatial join
    gdf = gdf.copy()
    gdf['_orig_idx'] = gdf.index

    joined = gpd.sjoin(gdf, ref_gdf[[ref_col, 'geometry']], how='left', predicate='intersects')

    if how == "largest":
        # For multiple matches, keep the one with largest overlap
        # OPTIMIZATION: Build geometry lookup dictionary to avoid O(n²) complexity
        ref_geom_lookup = dict(zip(ref_gdf[ref_col], ref_gdf.geometry))

        result_values = []
        for orig_idx in gdf['_orig_idx']:
            matches = joined[joined['_orig_idx'] == orig_idx]
            if len(matches) == 0 or matches[ref_col].isna().all():
                result_values.append(None)
            elif len(matches) == 1:
                result_values.append(matches[ref_col].iloc[0])
            else:
                # Calculate overlap area for each match
                orig_geom = gdf.loc[orig_idx, 'geometry']
                best_value = None
                best_area = 0
                for _, match_row in matches.iterrows():
                    ref_col_value = match_row[ref_col]
                    if ref_col_value is None or pd.isna(ref_col_value):
                        continue
                    try:
                        # Use lookup dictionary instead of filtering entire GeoDataFrame
                        ref_geom = ref_geom_lookup.get(ref_col_value)
                        if ref_geom is None:
                            continue
                        overlap_area = orig_geom.intersection(ref_geom).area
                        if overlap_area > best_area:
                            best_area = overlap_area
                            best_value = ref_col_value
                    except Exception:
                        pass
                result_values.append(best_value if best_value else matches[ref_col].iloc[0])

        gdf[output_col] = result_values
    else:
        # Just take first match
        first_matches = joined.drop_duplicates(subset=['_orig_idx'])
        gdf = gdf.merge(
            first_matches[['_orig_idx', ref_col]],
            on='_orig_idx',
            how='left'
        )
        gdf = gdf.rename(columns={ref_col: output_col})

    gdf = gdf.drop(columns=['_orig_idx'])
    return gdf


def add_centroid_coordinates(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Add centroid coordinates in WGS84 (latitude, longitude).

    Args:
        gdf: GeoDataFrame with polygons

    Returns:
        GeoDataFrame with added columns: latitude, longitude
    """
    logger.info("Computing centroid coordinates...")

    gdf = gdf.copy()

    # Get centroids in native CRS
    centroids = gdf.geometry.centroid

    # Create a temporary GeoDataFrame for reprojection
    centroids_gdf = gpd.GeoDataFrame(geometry=centroids, crs=gdf.crs)
    centroids_wgs84 = centroids_gdf.to_crs(WGS84_CRS)

    gdf['longitude'] = centroids_wgs84.geometry.x
    gdf['latitude'] = centroids_wgs84.geometry.y

    return gdf


def add_polygon_area(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Add polygon area in square meters.

    Args:
        gdf: GeoDataFrame with polygons

    Returns:
        GeoDataFrame with added column: area_m2
    """
    logger.info("Computing polygon areas...")
    gdf = gdf.copy()
    gdf['area_m2'] = gdf.geometry.area
    return gdf


def extract_mosaic_info(
    gdf: gpd.GeoDataFrame,
    mosaic_path: str,
    project_col: str,
    year_col: str,
    output_prefix: str
) -> gpd.GeoDataFrame:
    """
    Extract project name and year from mosaic footprint.

    Args:
        gdf: GeoDataFrame with polygons
        mosaic_path: Path to mosaic footprint file
        project_col: Column name for project name
        year_col: Column name for year
        output_prefix: Prefix for output columns (e.g., "rgb" -> "rgb_project", "rgb_year")

    Returns:
        GeoDataFrame with added columns: {prefix}_project, {prefix}_year
    """
    logger.info(f"Extracting {output_prefix} mosaic info from {Path(mosaic_path).name}...")

    ref_gdf = load_and_reproject_vector(mosaic_path)
    if ref_gdf is None:
        gdf = gdf.copy()
        gdf[f'{output_prefix}_project'] = None
        gdf[f'{output_prefix}_year'] = None
        return gdf

    # Check columns exist
    if project_col not in ref_gdf.columns:
        warnings.warn(f"Column '{project_col}' not found in {mosaic_path}")
        project_col = None
    if year_col not in ref_gdf.columns:
        warnings.warn(f"Column '{year_col}' not found in {mosaic_path}")
        year_col = None

    gdf = gdf.copy()
    gdf['_orig_idx'] = gdf.index

    cols_to_join = ['geometry']
    if project_col:
        cols_to_join.append(project_col)
    if year_col:
        cols_to_join.append(year_col)

    joined = gpd.sjoin(gdf, ref_gdf[cols_to_join], how='left', predicate='intersects')

    # Take first match (or could implement largest overlap)
    first_matches = joined.drop_duplicates(subset=['_orig_idx'])

    if project_col:
        gdf[f'{output_prefix}_project'] = first_matches.set_index('_orig_idx')[project_col].reindex(gdf['_orig_idx']).values
    else:
        gdf[f'{output_prefix}_project'] = None

    if year_col:
        year_values = first_matches.set_index('_orig_idx')[year_col].reindex(gdf['_orig_idx'])
        # Ensure year values are integers (not floats with .0)
        gdf[f'{output_prefix}_year'] = year_values.fillna(0).astype(int).replace(0, None).values
    else:
        gdf[f'{output_prefix}_year'] = None

    gdf = gdf.drop(columns=['_orig_idx'])
    return gdf


def run_extraction(
    input_path: str,
    output_path: str,
    dtm_path: Optional[str] = None,
    twi_path: Optional[str] = None,
    kommuner_path: Optional[str] = None,
    fylker_path: Optional[str] = None,
    bioklimatiske_soner_path: Optional[str] = None,
    bioklimatiske_seksjoner_path: Optional[str] = None,
    bioklimatiske_soner_seksjoner_path: Optional[str] = None,
    rgb_mosaic_path: Optional[str] = None,
    dtm_mosaic_path: Optional[str] = None
) -> gpd.GeoDataFrame:
    """
    Run the full extraction pipeline on a GeoPackage.

    Args:
        input_path: Path to input GeoPackage with polygons
        output_path: Path to output GeoPackage
        dtm_path: Path to DTM raster (optional)
        twi_path: Path to TWI raster (optional)
        kommuner_path: Path to kommuner GeoPackage (optional)
        fylker_path: Path to fylker GeoPackage (optional)
        bioklimatiske_soner_path: Path to bioklimatiske soner shapefile (optional)
        bioklimatiske_seksjoner_path: Path to bioklimatiske seksjoner shapefile (optional)
        bioklimatiske_soner_seksjoner_path: Path to combined bioclimatic zones GeoPackage (optional)
        rgb_mosaic_path: Path to RGB mosaic footprint (optional)
        dtm_mosaic_path: Path to DTM mosaic footprint (optional)

    Returns:
        Enriched GeoDataFrame
    """
    logger.info(f"Loading input: {input_path}")
    gdf = gpd.read_file(input_path)
    logger.info(f"  Loaded {len(gdf)} polygons")

    # Ensure target CRS
    if gdf.crs is None:
        logger.info(f"  No CRS defined, assuming {TARGET_CRS}")
        gdf = gdf.set_crs(TARGET_CRS)
    elif str(gdf.crs) != TARGET_CRS:
        logger.info(f"  Reprojecting from {gdf.crs} to {TARGET_CRS}")
        gdf = gdf.to_crs(TARGET_CRS)

    # Reset index to ensure unique indices for batch processing
    gdf = gdf.reset_index(drop=True)

    # 0. Add geom_id as unique identifier for each geometry
    gdf["geom_id"] = range(1, len(gdf) + 1)
    logger.info(f"  Added geom_id (1 to {len(gdf)})")

    # 1. Add geographic info
    gdf = add_centroid_coordinates(gdf)
    gdf = add_polygon_area(gdf)

    # 2. Extract terrain stats from DTM (with batch processing)
    if dtm_path and Path(dtm_path).exists():
        gdf = extract_raster_stats_batch(
            gdf, dtm_path,
            compute_slope=True,
            stat_prefix="elevation"
        )
    else:
        logger.info("Skipping DTM extraction (not provided or not found)")

    # 3. Extract TWI stats (with batch processing)
    if twi_path and Path(twi_path).exists():
        gdf = extract_raster_stats_batch(
            gdf, twi_path,
            compute_slope=False,
            stat_prefix="twi"
        )
    else:
        logger.info("Skipping TWI extraction (not provided or not found)")

    # 4. Extract administrative boundaries
    if kommuner_path and Path(kommuner_path).exists():
        gdf = extract_vector_attribute(gdf, kommuner_path, 'navn', 'kommune')
    else:
        logger.info("Skipping kommune extraction (not provided or not found)")

    if fylker_path and Path(fylker_path).exists():
        gdf = extract_vector_attribute(gdf, fylker_path, 'navn', 'fylke')
    else:
        logger.info("Skipping fylke extraction (not provided or not found)")

    # 5. Extract biogeographic zones
    if bioklimatiske_soner_path and Path(bioklimatiske_soner_path).exists():
        gdf = extract_vector_attribute(gdf, bioklimatiske_soner_path, 'name', 'bioklimatisk_sone')
    else:
        logger.info("Skipping bioklimatiske soner extraction (not provided or not found)")

    if bioklimatiske_seksjoner_path and Path(bioklimatiske_seksjoner_path).exists():
        gdf = extract_vector_attribute(gdf, bioklimatiske_seksjoner_path, 'name', 'bioklimatisk_seksjon')
    else:
        logger.info("Skipping bioklimatiske seksjoner extraction (not provided or not found)")

    # Extract combined bioclimatic zones
    if bioklimatiske_soner_seksjoner_path and Path(bioklimatiske_soner_seksjoner_path).exists():
        gdf = extract_vector_attribute(gdf, bioklimatiske_soner_seksjoner_path, 'bioclim_zone', 'bioklimatisk_sone_seksjon')
    else:
        logger.info("Skipping combined bioklimatiske soner/seksjoner extraction (not provided or not found)")

    # 6. Extract mosaic provenance
    if rgb_mosaic_path and Path(rgb_mosaic_path).exists():
        gdf = extract_mosaic_info(gdf, rgb_mosaic_path, 'PROJECT', 'YEAR', 'rgb')
    else:
        logger.info("Skipping RGB mosaic extraction (not provided or not found)")

    if dtm_mosaic_path and Path(dtm_mosaic_path).exists():
        gdf = extract_mosaic_info(gdf, dtm_mosaic_path, 'PROSJNAVN', 'AARSTALL', 'dtm')
    else:
        logger.info("Skipping DTM mosaic extraction (not provided or not found)")

    # Save output
    logger.info(f"Saving output: {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver='GPKG')

    # Print summary
    logger.info("\nExtraction complete!")
    logger.info(f"  Total polygons: {len(gdf)}")

    added_cols = ['latitude', 'longitude', 'area_m2']
    if dtm_path:
        added_cols.extend(['elevation_mean', 'elevation_median', 'elevation_std', 'slope_mean', 'slope_median', 'slope_std'])
    if twi_path:
        added_cols.extend(['twi_mean', 'twi_median', 'twi_std'])
    if kommuner_path:
        added_cols.append('kommune')
    if fylker_path:
        added_cols.append('fylke')
    if bioklimatiske_soner_path:
        added_cols.append('bioklimatisk_sone')
    if bioklimatiske_seksjoner_path:
        added_cols.append('bioklimatisk_seksjon')
    if bioklimatiske_soner_seksjoner_path:
        added_cols.append('bioklimatisk_sone_seksjon')
    if rgb_mosaic_path:
        added_cols.extend(['rgb_project', 'rgb_year'])
    if dtm_mosaic_path:
        added_cols.extend(['dtm_project', 'dtm_year'])

    logger.info(f"  Columns added: {', '.join(added_cols)}")

    return gdf
