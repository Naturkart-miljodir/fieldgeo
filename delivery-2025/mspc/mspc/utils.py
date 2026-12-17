"""Utility functions for the MSPC package.

This module provides utility functions for geometry handling and logging
configuration as specified in sections 13.6.1 and 13.6.2.
"""

from pathlib import Path
import sys

import geopandas as gpd
from loguru import logger

from .exceptions import MspcError


def load_geopackage(file_path: str | Path) -> gpd.GeoDataFrame:
    """Load geometries from various spatial file formats.

    This function loads spatial data from GeoPackage (.gpkg), Shapefile (.shp),
    or GeoJSON (.geojson) files and ensures they are properly formatted for
    use with STAC API queries.

    Args:
        file_path: Path to geometry file (supports .gpkg, .shp, .geojson)

    Returns:
        GeoDataFrame with geometries in WGS84 (EPSG:4326) coordinate system

    Raises:
        FileNotFoundError: If the geometry file doesn't exist
        ValueError: If the file cannot be loaded or contains invalid geometries
        MspcError: If geometry processing fails

    Examples:
        >>> gdf = load_geopackage("study_area.gpkg")
        >>> gdf = load_geopackage("/path/to/boundary.shp")
        >>> gdf = load_geopackage("region.geojson")
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Geometry file not found: {file_path}")

    try:
        # Support multiple formats through geopandas
        if file_path.suffix.lower() == ".gpkg":
            gdf = gpd.read_file(file_path)
        elif file_path.suffix.lower() == ".shp":
            gdf = gpd.read_file(file_path)
        elif file_path.suffix.lower() == ".geojson":
            gdf = gpd.read_file(file_path)
        else:
            # Try generic geopandas read for other formats
            gdf = gpd.read_file(file_path)
            logger.info(f"Loaded geometry file with extension {file_path.suffix}")

        # Validate that we have data
        if gdf.empty:
            raise ValueError(f"Geometry file is empty: {file_path}")

        # Ensure valid geometries
        invalid_geoms = ~gdf.geometry.is_valid
        if invalid_geoms.any():
            logger.warning(
                f"Found {invalid_geoms.sum()} invalid geometries, attempting repair"
            )
            gdf.loc[invalid_geoms, "geometry"] = gdf.loc[
                invalid_geoms, "geometry"
            ].buffer(0)

            # Check if repair was successful
            still_invalid = ~gdf.geometry.is_valid
            if still_invalid.any():
                raise ValueError(
                    f"Unable to repair {still_invalid.sum()} invalid geometries"
                )

        # Ensure WGS84 CRS for STAC API compatibility
        if gdf.crs is None:
            logger.warning("No CRS detected, assuming WGS84 (EPSG:4326)")
            gdf.set_crs(epsg=4326, inplace=True)
        elif gdf.crs.to_epsg() != 4326:
            logger.info(f"Reprojecting from {gdf.crs} to WGS84 (EPSG:4326)")
            gdf = gdf.to_crs(epsg=4326)

        logger.info(f"Successfully loaded {len(gdf)} geometries from {file_path.name}")
        return gdf

    except Exception as e:
        if isinstance(e, (FileNotFoundError, ValueError)):
            raise
        raise MspcError(f"Failed to load geometry file {file_path}: {e}") from e


def setup_logging(logfile: str | None = None, loglevel: str = "INFO") -> None:
    """Configure loguru logging system.

    This function configures the loguru logging system with console and optional
    file output. This replaces any standard library logging configuration as
    required by the specification.

    Args:
        logfile: Optional path to log file. If None, only console logging is used
        loglevel: Logging level (DEBUG, INFO, WARNING, ERROR)

    Raises:
        ValueError: If loglevel is not a valid logging level

    Examples:
        >>> setup_logging()  # Console only with INFO level
        >>> setup_logging(logfile="mspc.log", loglevel="DEBUG")
        >>> setup_logging(loglevel="WARNING")
    """
    # Validate log level
    valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR"}
    loglevel_upper = loglevel.upper()
    if loglevel_upper not in valid_levels:
        raise ValueError(
            f"Invalid log level '{loglevel}'. Must be one of: {valid_levels}"
        )

    # Remove default handler
    logger.remove()

    # Console handler with colors and formatting
    logger.add(
        sys.stderr,
        level=loglevel_upper,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan> - <level>{message}</level>",
        colorize=True,
        enqueue=True,  # Make logging thread-safe
    )

    # File handler if specified
    if logfile:
        log_path = Path(logfile)

        # Ensure log directory exists
        log_path.parent.mkdir(parents=True, exist_ok=True)

        logger.add(
            str(log_path),
            level=loglevel_upper,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="30 days",
            compression="gz",
            enqueue=True,  # Make logging thread-safe
        )

        logger.info(f"Logging to file: {log_path}")

    logger.info(f"Logging configured with level: {loglevel_upper}")
