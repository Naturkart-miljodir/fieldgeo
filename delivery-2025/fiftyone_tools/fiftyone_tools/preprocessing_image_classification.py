"""
Preprocessing module for image classification tasks.

This module generates fixed-size image tiles from large raster mosaics,
extracts AlphaEarth embeddings, and metadata for unsupervised/self-supervised
learning workflows. Outputs in FiftyOneImageClassificationDataset format.
"""

from loguru import logger
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import json
import random
from concurrent.futures import ProcessPoolExecutor, as_completed

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.mask
import rasterio.windows
from shapely.geometry import Point, box, Polygon
from tqdm import tqdm

from fiftyone_tools.preprocessing import ensure_dir
from fiftyone_tools.extraction import (
    extract_raster_stats_batch,
    extract_vector_attribute,
    calculate_slope_horn,
    calculate_multidirectional_hillshade
)


def process_tile_task(args: Tuple) -> Optional[Dict[str, Any]]:
    """
    Worker function to process a single tile.

    Args:
        args: Tuple of (idx, tile_geom, geom_id, rgb_path, ae_path, output_dir, tile_size,
                       aggregation_methods, dtm_path, twi_path, vector_gdfs,
                       raster_stats, rgb_crs, ae_crs)

    Returns:
        Dictionary with tile_id, attributes, and geometry, or None if processing fails
    """
    (idx, tile_geom, geom_id, rgb_path, ae_path, output_dir, tile_size,
     aggregation_methods, dtm_path, twi_path, vector_gdfs,
     raster_stats, rgb_crs, ae_crs) = args

    tile_id = f"tile_{geom_id:06d}"  # Create tile_id string for file naming
    data_path = Path(output_dir) / "data"
    rgb_output = data_path / f"{tile_id}.png"

    # Define additional output paths for terrain tiles
    hillshade_path = Path(output_dir) / "hillshade"
    slope_path = Path(output_dir) / "slope"
    hillshade_output = hillshade_path / f"{tile_id}.png"
    slope_output = slope_path / f"{tile_id}.png"

    try:
        # Open rasters for this worker
        with rasterio.open(rgb_path) as rgb_src, rasterio.open(ae_path) as ae_src:
            # Extract RGB tile
            success = extract_tile_image(
                rgb_src,
                tile_geom,
                rgb_output,
                tile_size
            )

            if not success:
                return None

            # Extract terrain tiles if DTM is available
            if dtm_path and os.path.exists(dtm_path):
                with rasterio.open(dtm_path) as dtm_src:
                    # Extract hillshade tile
                    extract_hillshade_tile(
                        dtm_src,
                        tile_geom,
                        hillshade_output,
                        altitude=45
                    )

                    # Extract slope tile
                    extract_slope_tile(
                        dtm_src,
                        tile_geom,
                        slope_output
                    )

            # Compute embeddings
            embeddings = compute_tile_embeddings(
                ae_src,
                tile_geom,
                aggregation_methods,
                rgb_crs=rgb_crs
            )

            # Extract metadata
            center = Point(tile_geom.centroid.x, tile_geom.centroid.y)
            metadata = extract_tile_metadata(
                tile_geom,
                center,
                crs=rgb_crs,
                dtm_path=dtm_path,
                twi_path=twi_path,
                vector_gdfs=vector_gdfs,
                raster_stats=raster_stats
            )

            # Add geom_id and bounding box coordinates
            bounds = tile_geom.bounds  # (minx, miny, maxx, maxy)
            metadata.update({
                'geom_id': int(geom_id),  # Store as integer
                'bbox_minx': float(bounds[0]),
                'bbox_miny': float(bounds[1]),
                'bbox_maxx': float(bounds[2]),
                'bbox_maxy': float(bounds[3])
            })

            # Combine embeddings and metadata
            attributes = {**embeddings, **metadata}

            return {
                "tile_id": tile_id,
                "attributes": attributes,
                "tile_geom": tile_geom,  # Return geometry for GeoPackage
                "bounds": bounds
            }
    except Exception as e:
        logger.error(f"Error processing tile {tile_id}: {e}")
        return None


def generate_random_tiles(
    bounds: Tuple[float, float, float, float],
    tile_size_meters: float,
    n_tiles: int,
    seed: Optional[int] = None,
    aoi: Optional[gpd.GeoDataFrame] = None
) -> List[Polygon]:
    """
    Generate random tile locations within bounds.

    Args:
        bounds: (minx, miny, maxx, maxy) in CRS units
        tile_size_meters: Size of tiles in meters (assumes projected CRS)
        n_tiles: Number of tiles to generate
        seed: Random seed for reproducibility
        aoi: Optional AOI to filter tiles

    Returns:
        List of tile polygons
    """
    if seed is not None:
        random.seed(seed)

    minx, miny, maxx, maxy = bounds
    half_size = tile_size_meters / 2

    tiles = []
    attempts = 0
    max_attempts = n_tiles * 10  # Avoid infinite loop

    while len(tiles) < n_tiles and attempts < max_attempts:
        attempts += 1

        # Random center point
        cx = random.uniform(minx + half_size, maxx - half_size)
        cy = random.uniform(miny + half_size, maxy - half_size)

        # Create tile
        tile = box(
            cx - half_size,
            cy - half_size,
            cx + half_size,
            cy + half_size
        )

        # Check AOI intersection if provided
        if aoi is not None:
            if not aoi.geometry.intersects(tile).any():
                continue

        tiles.append(tile)

    if len(tiles) < n_tiles:
        logger.warning(f"Only generated {len(tiles)} tiles out of requested {n_tiles}")

    return tiles


def generate_grid_tiles(
    bounds: Tuple[float, float, float, float],
    tile_size_meters: float,
    aoi: Optional[gpd.GeoDataFrame] = None
) -> List[Polygon]:
    """
    Generate a regular grid of tiles within bounds.

    Args:
        bounds: (minx, miny, maxx, maxy) in CRS units
        tile_size_meters: Size of tiles in meters
        aoi: Optional AOI to filter tiles

    Returns:
        List of tile polygons
    """
    minx, miny, maxx, maxy = bounds

    tiles = []

    # Generate grid
    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            tile = box(x, y, x + tile_size_meters, y + tile_size_meters)

            # Check AOI intersection if provided
            if aoi is not None:
                if aoi.geometry.intersects(tile).any():
                    tiles.append(tile)
            else:
                tiles.append(tile)

            y += tile_size_meters
        x += tile_size_meters

    return tiles


def extract_tile_image(
    src: rasterio.DatasetReader,
    tile_geom: Polygon,
    output_path: Path,
    tile_size_pixels: int
) -> bool:
    """
    Extract a fixed-size RGB tile.

    Args:
        src: Open rasterio dataset
        tile_geom: Tile polygon in CRS coordinates
        output_path: Output PNG path
        tile_size_pixels: Target size in pixels

    Returns:
        True if successful
    """
    try:
        # Get window for tile
        window = rasterio.windows.from_bounds(
            *tile_geom.bounds,
            transform=src.transform
        )

        # Read data
        data = src.read(window=window)

        # Handle different band counts
        if data.shape[0] > 3:
            data = data[:3]  # Take first 3 bands
        elif data.shape[0] == 1:
            data = np.repeat(data, 3, axis=0)  # Convert grayscale to RGB

        # Resize if needed (simple nearest neighbor for now)
        if data.shape[1] != tile_size_pixels or data.shape[2] != tile_size_pixels:
            # For simplicity, we'll skip resizing and use the actual size
            # In production, you'd use cv2 or skimage to resize
            pass

        # Convert to uint8 with percentile stretch
        img_stretched = np.zeros((3, data.shape[1], data.shape[2]), dtype=np.uint8)
        for i in range(3):
            band = data[i]
            p2, p98 = np.percentile(band[band > 0], (2, 98)) if np.any(band > 0) else (0, 255)
            if p98 > p2:
                band_stretched = np.clip((band - p2) / (p98 - p2) * 255, 0, 255)
                img_stretched[i] = band_stretched.astype(np.uint8)

        # Save as PNG (non-georeferenced format - NotGeoreferencedWarning is expected and harmless)
        height, width = img_stretched.shape[1], img_stretched.shape[2]
        profile = {
            'driver': 'PNG',
            'height': height,
            'width': width,
            'count': 3,
            'dtype': 'uint8'
        }

        # Suppress the NotGeoreferencedWarning for PNG files
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Dataset has no geotransform')
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(img_stretched)

        return True

    except Exception as e:
        logger.error(f"Failed to extract tile: {e}")
        return False


def extract_hillshade_tile(
    dtm_src: rasterio.DatasetReader,
    tile_geom: Polygon,
    output_path: Path,
    altitude: float = 45
) -> bool:
    """
    Extract a multi-directional hillshade tile from DTM.

    Uses 6 azimuths at 60-degree intervals (ArcGIS standard) for enhanced terrain visualization.
    Outputs as single-channel grayscale PNG.

    Args:
        dtm_src: Open DTM rasterio dataset
        tile_geom: Tile polygon in CRS coordinates
        output_path: Output PNG path
        altitude: Light source altitude/elevation angle in degrees (0-90)

    Returns:
        True if successful
    """
    try:
        # Get window for tile
        window = rasterio.windows.from_bounds(
            *tile_geom.bounds,
            transform=dtm_src.transform
        )

        # Read DTM data
        dem_data = dtm_src.read(1, window=window)

        # Get pixel size from transform (assuming square pixels)
        resolution = abs(dtm_src.transform[0])

        # Calculate multi-directional hillshade
        hillshade = calculate_multidirectional_hillshade(dem_data, resolution, altitude)

        # Save as single-channel grayscale PNG
        height, width = hillshade.shape
        profile = {
            'driver': 'PNG',
            'height': height,
            'width': width,
            'count': 1,  # Single channel for grayscale
            'dtype': 'uint8'
        }

        # Suppress the NotGeoreferencedWarning for PNG files
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Dataset has no geotransform')
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(hillshade, 1)

        return True

    except Exception as e:
        logger.error(f"Failed to extract hillshade tile: {e}")
        return False


def extract_slope_tile(
    dtm_src: rasterio.DatasetReader,
    tile_geom: Polygon,
    output_path: Path
) -> bool:
    """
    Extract a slope tile from DTM.

    Calculates slope in degrees using Horn's method and saves as grayscale PNG.

    Args:
        dtm_src: Open DTM rasterio dataset
        tile_geom: Tile polygon in CRS coordinates
        output_path: Output PNG path

    Returns:
        True if successful
    """
    try:
        # Get window for tile
        window = rasterio.windows.from_bounds(
            *tile_geom.bounds,
            transform=dtm_src.transform
        )

        # Read DTM data
        dem_data = dtm_src.read(1, window=window)

        # Get pixel size from transform
        resolution = abs(dtm_src.transform[0])

        # Calculate slope
        slope = calculate_slope_horn(dem_data, resolution)

        # Replace NaN values with 0
        slope = np.where(np.isnan(slope), 0, slope)

        # Normalize slope to 0-255 range
        # Typical slopes are 0-90 degrees, but we'll clip at 45 degrees for better visualization
        # (most slopes in Norway are under 45 degrees)
        slope_normalized = np.clip(slope / 45.0 * 255, 0, 255).astype(np.uint8)

        # Save as single-channel grayscale PNG
        height, width = slope_normalized.shape
        profile = {
            'driver': 'PNG',
            'height': height,
            'width': width,
            'count': 1,  # Single channel for grayscale
            'dtype': 'uint8'
        }

        # Suppress the NotGeoreferencedWarning for PNG files
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='Dataset has no geotransform')
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(slope_normalized, 1)

        return True

    except Exception as e:
        logger.error(f"Failed to extract slope tile: {e}")
        return False


def compute_tile_embeddings(
    ae_src: rasterio.DatasetReader,
    tile_geom: Polygon,
    aggregation_methods: List[str],
    rgb_crs=None
) -> Dict[str, List[float]]:
    """
    Compute AlphaEarth embeddings for a tile.

    Args:
        ae_src: Open AlphaEarth rasterio dataset
        tile_geom: Tile polygon (in RGB CRS)
        aggregation_methods: List of aggregation methods
        rgb_crs: RGB CRS for reprojection if needed

    Returns:
        Dictionary of embeddings with keys like "ae_embeddings_sample_median"
    """
    embeddings = {}

    try:
        # Reproject tile geometry if CRS differ
        if rgb_crs and ae_src.crs != rgb_crs:
            from rasterio.warp import transform_geom
            from shapely.geometry import shape
            # Convert to geojson-like dict for transform_geom
            tile_dict = tile_geom.__geo_interface__
            tile_dict_ae = transform_geom(rgb_crs, ae_src.crs, tile_dict)
            # Convert back to shapely geometry
            tile_geom_ae = shape(tile_dict_ae)
        else:
            tile_geom_ae = tile_geom

        # Read AlphaEarth data for tile
        window = rasterio.windows.from_bounds(
            *tile_geom_ae.bounds,
            transform=ae_src.transform
        )
        data = ae_src.read(window=window)

        # Reshape to (bands, pixels)
        pixels = data.reshape(ae_src.count, -1)

        # Apply aggregation methods
        for method in aggregation_methods:
            key = f"ae_embeddings_sample_{method}"

            if method == "mean":
                embeddings[key] = pixels.mean(axis=1).tolist()
            elif method == "median":
                embeddings[key] = np.median(pixels, axis=1).tolist()
            elif method == "max":
                embeddings[key] = pixels.max(axis=1).tolist()
            elif method == "min":
                embeddings[key] = pixels.min(axis=1).tolist()
            elif method.startswith("percentile_"):
                p = float(method.split("_")[1])
                embeddings[key] = np.percentile(pixels, p, axis=1).tolist()
            else:
                logger.warning(f"Unknown aggregation method: {method}")
                embeddings[key] = pixels.mean(axis=1).tolist()

    except Exception as e:
        logger.error(f"Failed to compute embeddings: {e}")
        # Return zero embeddings
        for method in aggregation_methods:
            key = f"ae_embeddings_sample_{method}"
            embeddings[key] = [0.0] * ae_src.count

    return embeddings


def extract_tile_metadata(
    tile_geom: Polygon,
    center_point: Point,
    crs=None,
    dtm_path: Optional[str] = None,
    twi_path: Optional[str] = None,
    vector_gdfs: Optional[Dict[str, gpd.GeoDataFrame]] = None,
    raster_stats: List[str] = ["mean", "median", "min", "max"]
) -> Dict[str, Any]:
    """
    Extract metadata for a tile from various sources.

    Args:
        tile_geom: Tile polygon
        center_point: Center point of tile
        crs: Coordinate reference system
        dtm_path: Path to DTM raster
        twi_path: Path to TWI raster
        vector_gdfs: Dictionary of pre-loaded and reprojected GeoDataFrames
        raster_stats: Statistics to compute for rasters

    Returns:
        Dictionary of metadata attributes
    """
    metadata = {}

    # Add center coordinates
    metadata["center_x"] = center_point.x
    metadata["center_y"] = center_point.y

    # Extract DTM statistics if available
    if dtm_path and os.path.exists(dtm_path):
        try:
            with rasterio.open(dtm_path) as src:
                # Use window reading for efficiency
                window = rasterio.windows.from_bounds(
                    *tile_geom.bounds,
                    transform=src.transform
                )
                data = src.read(1, window=window)

                # Filter nodata
                valid_data = data[data != src.nodata] if src.nodata else data[data != 0]

                if valid_data.size > 0:
                    if "mean" in raster_stats:
                        metadata["elevation_mean"] = float(valid_data.mean())
                    if "median" in raster_stats:
                        metadata["elevation_median"] = float(np.median(valid_data))
                    if "min" in raster_stats:
                        metadata["elevation_min"] = float(valid_data.min())
                    if "max" in raster_stats:
                        metadata["elevation_max"] = float(valid_data.max())

                    # Calculate slope (calculate_slope_horn expects cell size, not transform)
                    cell_size = src.transform[0]  # Get pixel size from transform
                    slope = calculate_slope_horn(data, cell_size)
                    valid_slope = slope[slope >= 0]  # Slope should be non-negative

                    if valid_slope.size > 0:
                        if "median" in raster_stats:
                            metadata["slope_median"] = float(np.median(valid_slope))
                        if "mean" in raster_stats:
                            metadata["slope_mean"] = float(valid_slope.mean())
                        if "max" in raster_stats:
                            metadata["slope_max"] = float(valid_slope.max())

        except Exception as e:
            logger.warning(f"Failed to extract DTM stats: {e}")

    # Extract TWI statistics if available
    if twi_path and os.path.exists(twi_path):
        try:
            with rasterio.open(twi_path) as src:
                window = rasterio.windows.from_bounds(
                    *tile_geom.bounds,
                    transform=src.transform
                )
                data = src.read(1, window=window)

                valid_data = data[data != src.nodata] if src.nodata else data[data != 0]

                if valid_data.size > 0:
                    if "mean" in raster_stats:
                        metadata["twi_mean"] = float(valid_data.mean())
                    if "median" in raster_stats:
                        metadata["twi_median"] = float(np.median(valid_data))

        except Exception as e:
            logger.warning(f"Failed to extract TWI stats: {e}")

    # Extract vector attributes at center point
    if vector_gdfs:
        point_gdf = gpd.GeoDataFrame(
            [{"geometry": center_point}],
            crs=crs
        )

        for name, vector_gdf in vector_gdfs.items():
            try:

                    # Determine attribute column name
                    if name == "kommuner":
                        attr_col = "navn" if "navn" in vector_gdf.columns else "kommune"
                    elif name == "fylker":
                        attr_col = "navn" if "navn" in vector_gdf.columns else "fylke"
                    elif name == "bioklimatiske_soner":
                        attr_col = "SoneName" if "SoneName" in vector_gdf.columns else "name"
                    elif name == "bioklimatiske_seksjoner":
                        attr_col = "SeksjonNavn" if "SeksjonNavn" in vector_gdf.columns else "name"
                    elif name == "bioklimatiske_soner_seksjoner":
                        attr_col = "bioclim_zone"
                    elif name in ["rgb_mosaic", "dtm_mosaic"]:
                        attr_col = "project" if "project" in vector_gdf.columns else "name"
                    else:
                        # Try to find a suitable column
                        attr_col = None
                        for col in ["name", "navn", "label", "class"]:
                            if col in vector_gdf.columns:
                                attr_col = col
                                break

                    if attr_col and attr_col in vector_gdf.columns:
                        # Spatial join
                        joined = gpd.sjoin(
                            point_gdf,
                            vector_gdf[[attr_col, "geometry"]],
                            how="left",
                            predicate="within"
                        )

                        if not joined.empty and attr_col in joined.columns:
                            value = joined.iloc[0][attr_col]
                            if value is not None and not (isinstance(value, float) and np.isnan(value)):
                                # Simplify key name
                                if name == "kommuner":
                                    metadata["kommune"] = str(value)
                                elif name == "fylker":
                                    metadata["fylke"] = str(value)
                                elif name == "bioklimatiske_soner":
                                    metadata["bioklimatisk_sone"] = str(value)
                                elif name == "bioklimatiske_seksjoner":
                                    metadata["bioklimatisk_seksjon"] = str(value)
                                elif name == "bioklimatiske_soner_seksjoner":
                                    metadata["bioklimatisk_sone_seksjon"] = str(value)
                                elif name == "rgb_mosaic":
                                    metadata["rgb_project"] = str(value)
                                elif name == "dtm_mosaic":
                                    metadata["dtm_project"] = str(value)
                                else:
                                    metadata[name] = str(value)

            except Exception as e:
                logger.warning(f"Failed to extract {name}: {e}")

    return metadata


def process_tiles_for_classification(
    rgb_path: str,
    ae_path: str,
    output_dir: str,
    tile_size: int = 512,
    aoi_path: Optional[str] = None,
    max_samples: Optional[int] = None,
    sampling_strategy: str = "random",
    seed: int = 42,
    dtm_path: Optional[str] = None,
    twi_path: Optional[str] = None,
    kommuner_path: Optional[str] = None,
    fylker_path: Optional[str] = None,
    bioklimatiske_soner_path: Optional[str] = None,
    bioklimatiske_seksjoner_path: Optional[str] = None,
    bioklimatiske_soner_seksjoner_path: Optional[str] = None,
    rgb_mosaic_path: Optional[str] = None,
    dtm_mosaic_path: Optional[str] = None,
    raster_stats: List[str] = ["mean", "median", "min", "max"],
    aggregation_methods: List[str] = ["median", "mean"],
    n_workers: int = 8
):
    """
    Main processing function for image classification tile generation.

    Args:
        rgb_path: Path to RGB mosaic
        ae_path: Path to AlphaEarth mosaic
        output_dir: Output directory
        tile_size: Tile size in pixels
        aoi_path: Optional AOI shapefile/GeoPackage
        max_samples: Maximum number of tiles
        sampling_strategy: "random" or "grid"
        seed: Random seed
        dtm_path: Path to DTM
        twi_path: Path to TWI
        kommuner_path: Path to municipality boundaries
        fylker_path: Path to county boundaries
        bioklimatiske_soner_path: Path to bioclimatic zones
        bioklimatiske_seksjoner_path: Path to bioclimatic sections
        bioklimatiske_soner_seksjoner_path: Path to combined bioclimatic zones GeoPackage
        rgb_mosaic_path: Path to RGB mosaic metadata
        dtm_mosaic_path: Path to DTM mosaic metadata
        raster_stats: Statistics to compute
        aggregation_methods: Embedding aggregation methods
        n_workers: Number of parallel workers for tile processing
    """
    # Create output directories
    output_path = Path(output_dir)
    data_path = output_path / "data"
    ensure_dir(data_path)

    # Create terrain tile directories
    hillshade_path = output_path / "hillshade"
    slope_path = output_path / "slope"
    ensure_dir(hillshade_path)
    ensure_dir(slope_path)

    # Load AOI if provided
    aoi_gdf = None
    if aoi_path and os.path.exists(aoi_path):
        logger.info(f"Loading AOI from {aoi_path}")
        aoi_gdf = gpd.read_file(aoi_path)

    # Open rasters
    with rasterio.open(rgb_path) as rgb_src, rasterio.open(ae_path) as ae_src:

        # Check CRS compatibility
        if rgb_src.crs != ae_src.crs:
            logger.warning(f"CRS mismatch - RGB: {rgb_src.crs}, AlphaEarth: {ae_src.crs}")
            logger.warning("Will use RGB CRS as reference and reproject coordinates as needed")

        # Get bounds
        if aoi_gdf is not None:
            # Reproject AOI to raster CRS if needed
            if aoi_gdf.crs != rgb_src.crs:
                aoi_gdf = aoi_gdf.to_crs(rgb_src.crs)
            bounds = aoi_gdf.total_bounds
        else:
            bounds = rgb_src.bounds

        # Calculate tile size in CRS units (assuming meters)
        # Get pixel size from transform
        pixel_size = rgb_src.transform[0]  # Assuming square pixels
        tile_size_meters = tile_size * pixel_size

        logger.info(f"Tile size: {tile_size}px = {tile_size_meters:.1f}m")
        logger.info(f"Bounds: {bounds}")

        # Generate tile locations
        if sampling_strategy == "random":
            n_tiles = max_samples if max_samples else 100  # Default
            tiles = generate_random_tiles(
                bounds,
                tile_size_meters,
                n_tiles,
                seed=seed,
                aoi=aoi_gdf
            )
        else:  # grid
            tiles = generate_grid_tiles(
                bounds,
                tile_size_meters,
                aoi=aoi_gdf
            )

            # Random sampling if max_samples specified
            if max_samples and len(tiles) > max_samples:
                random.seed(seed)
                tiles = random.sample(tiles, max_samples)

        logger.info(f"Generated {len(tiles)} tiles")

        # Pre-assign geom_ids to all tiles for consistent parallel processing
        logger.info("Assigning geom_ids to tiles...")
        geom_ids = [idx for idx in range(len(tiles))]  # Use integers directly

        # Load and reproject vector sources once at the beginning
        vector_gdfs = {}
        vector_source_paths = {
            "kommuner": kommuner_path,
            "fylker": fylker_path,
            "bioklimatiske_soner": bioklimatiske_soner_path,
            "bioklimatiske_seksjoner": bioklimatiske_seksjoner_path,
            "bioklimatiske_soner_seksjoner": bioklimatiske_soner_seksjoner_path,
            "rgb_mosaic": rgb_mosaic_path,
            "dtm_mosaic": dtm_mosaic_path
        }

        logger.info("Loading and reprojecting vector sources...")
        for name, path in vector_source_paths.items():
            if path and os.path.exists(path):
                try:
                    gdf = gpd.read_file(path)
                    # Reproject to RGB CRS if different
                    if gdf.crs != rgb_src.crs:
                        logger.info(f"Reprojecting {name} from {gdf.crs} to {rgb_src.crs}")
                        gdf = gdf.to_crs(rgb_src.crs)
                    vector_gdfs[name] = gdf
                    logger.debug(f"Loaded {name} with {len(gdf)} features")
                except Exception as e:
                    logger.warning(f"Failed to load {name}: {e}")

        # Initialize labels structure
        labels_data = {
            "classes": [],  # Empty for unsupervised
            "labels": {}
        }

        # Prepare tasks for parallel processing
        tasks = []
        for idx, (tile_geom, geom_id) in enumerate(zip(tiles, geom_ids)):
            task = (
                idx, tile_geom, geom_id, rgb_path, ae_path, output_dir, tile_size,
                aggregation_methods, dtm_path, twi_path, vector_gdfs,
                raster_stats, rgb_src.crs, ae_src.crs
            )
            tasks.append(task)

        # Process tiles in parallel
        logger.info(f"Processing {len(tasks)} tiles with {n_workers} workers...")

        # List to collect tile metadata for GeoPackage
        tiles_metadata = []

        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(process_tile_task, task) for task in tasks]

            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing tiles"):
                result = future.result()
                if result is not None:
                    tile_id = result["tile_id"]
                    attributes = result["attributes"]
                    tile_geom = result["tile_geom"]
                    bounds = result["bounds"]

                    # Add to labels
                    labels_data["labels"][tile_id] = {
                        "label": None,  # No labels initially
                        "attributes": attributes
                    }

                    # Collect metadata for GeoPackage
                    tile_metadata = {
                        'geom_id': attributes.get('geom_id'),  # Get the integer geom_id from attributes
                        'geometry': tile_geom,
                        'center_x': attributes.get('center_x'),
                        'center_y': attributes.get('center_y'),
                        'bbox_minx': bounds[0],
                        'bbox_miny': bounds[1],
                        'bbox_maxx': bounds[2],
                        'bbox_maxy': bounds[3],
                        'file_name': f"{tile_id}.png",
                        'tile_size_pixels': tile_size,
                        'tile_size_meters': tile_size_meters
                    }

                    # Optionally add other metadata fields
                    for key in ['elevation_mean', 'elevation_median', 'slope_mean', 'slope_median',
                                'twi_mean', 'twi_median', 'kommune', 'fylke',
                                'bioklimatisk_sone', 'bioklimatisk_seksjon',
                                'rgb_project', 'dtm_project']:
                        if key in attributes:
                            tile_metadata[key] = attributes[key]

                    tiles_metadata.append(tile_metadata)

        # Save labels.json
        labels_path = output_path / "labels.json"
        logger.info(f"Saving labels to {labels_path}")

        with open(labels_path, "w") as f:
            json.dump(labels_data, f, indent=2)

        # Create tiles GeoPackage
        if tiles_metadata:
            tiles_gpkg_path = output_path / "tiles_index.gpkg"
            logger.info(f"Creating tiles GeoPackage: {tiles_gpkg_path}")

            tiles_gdf = gpd.GeoDataFrame(tiles_metadata, crs=rgb_src.crs)
            tiles_gdf.to_file(tiles_gpkg_path, driver="GPKG")
            logger.success(f"Saved {len(tiles_gdf)} tile geometries to GeoPackage")
        else:
            logger.warning("No tiles processed successfully, skipping GeoPackage creation")

        logger.success(f"Processing complete! Generated {len(labels_data['labels'])} tiles")
        logger.info(f"Output directory: {output_path}")