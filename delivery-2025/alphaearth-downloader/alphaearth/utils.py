"""Utility functions for AlphaEarth tool."""

import sys
import os
from pathlib import Path
from loguru import logger
import geopandas as gpd
from dotenv import load_dotenv, set_key


def setup_logging(logfile: str | None, loglevel: str) -> None:
    """Configure logging with loguru.

    Args:
        logfile: Path to log file (optional)
        loglevel: Log level (DEBUG, INFO, WARNING, ERROR)
    """
    # Remove default handler
    logger.remove()

    # Add console handler
    logger.add(
        sys.stderr,
        level=loglevel.upper(),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    )

    # Add file handler if specified
    if logfile:
        logger.add(
            logfile,
            level=loglevel.upper(),
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
        )


def load_geopackage(file_path: str | Path) -> gpd.GeoDataFrame:
    """Load geometries from a geopackage file.

    Args:
        file_path: Path to the geopackage file

    Returns:
        GeoDataFrame with loaded geometries

    Raises:
        FileNotFoundError: If the file doesn't exist
        ValueError: If the file cannot be read or has no valid geometries
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Geopackage file not found: {file_path}")

    try:
        gdf = gpd.read_file(file_path)
        logger.info(f"Loaded {len(gdf)} geometries from {file_path}")

        if gdf.empty:
            raise ValueError("Geopackage contains no geometries")

        # Ensure geometries are valid
        if not gdf.geometry.is_valid.all():
            logger.warning("Some geometries are invalid, attempting to fix")
            gdf.geometry = gdf.geometry.buffer(0)  # Fix invalid geometries

        # Reproject to WGS84 if necessary
        if gdf.crs and gdf.crs.to_epsg() != 4326:
            logger.info(f"Reprojecting from {gdf.crs} to WGS84")
            gdf = gdf.to_crs(epsg=4326)

        return gdf

    except Exception as e:
        raise ValueError(f"Failed to load geopackage {file_path}: {e}")


def validate_year_format(year_str: str) -> bool:
    """Validate year string format (YYYY).

    Args:
        year_str: Year string to validate

    Returns:
        True if valid format, False otherwise
    """
    try:
        year = int(year_str)
        return 2017 <= year <= 2025  # Valid AlphaEarth dataset range
    except ValueError:
        return False


def parse_year_range(start_year: str | None, end_year: str | None) -> tuple[int, int]:
    """Parse year range for AlphaEarth dataset.

    Args:
        start_year: Start year (optional)
        end_year: End year (optional)

    Returns:
        Tuple of (start_year, end_year) inclusive

    Raises:
        ValueError: If years are invalid or out of range
    """
    dataset_start = 2017
    dataset_end = 2025

    if start_year:
        if not validate_year_format(start_year):
            raise ValueError(
                f"Invalid start year: {start_year}. Must be {dataset_start}-{dataset_end}"
            )
        start = int(start_year)
    else:
        start = dataset_start

    if end_year:
        if not validate_year_format(end_year):
            raise ValueError(
                f"Invalid end year: {end_year}. Must be {dataset_start}-{dataset_end}"
            )
        end = int(end_year)
    else:
        end = dataset_end

    if start > end:
        raise ValueError(f"Start year ({start}) cannot be after end year ({end})")

    return start, end


def year_to_date_range(year: int) -> tuple[str, str]:
    """Convert year to full date range for Earth Engine filtering.

    Args:
        year: Year to convert

    Returns:
        Tuple of (start_date, end_date) in YYYY-MM-DD format
    """
    return f"{year}-01-01", f"{year}-12-31"


def get_bounds_from_geometry(gdf: gpd.GeoDataFrame) -> dict[str, float]:
    """Get bounding box from GeoDataFrame.

    Args:
        gdf: GeoDataFrame with geometries

    Returns:
        Dictionary with 'minx', 'miny', 'maxx', 'maxy' bounds
    """
    bounds = gdf.total_bounds
    return {"minx": bounds[0], "miny": bounds[1], "maxx": bounds[2], "maxy": bounds[3]}


def get_env_file_path() -> Path:
    """Get path to .env file in current directory.

    Returns:
        Path to .env file
    """
    return Path.cwd() / ".env"


def load_credentials() -> dict[str, str | None]:
    """Load credentials from .env file.

    Returns:
        Dictionary with credentials (project_id, service_account_key, etc.)
    """
    env_file = get_env_file_path()
    if env_file.exists():
        load_dotenv(env_file)

    return {
        "project_id": os.getenv("GEE_PROJECT_ID"),
        "service_account_email": os.getenv("GEE_SERVICE_ACCOUNT_EMAIL"),
        "private_key_file": os.getenv("GEE_PRIVATE_KEY_FILE"),
    }


def save_credentials(
    project_id: str | None = None,
    service_account_email: str | None = None,
    private_key_file: str | None = None,
) -> None:
    """Save credentials to .env file.

    Args:
        project_id: Google Cloud project ID
        service_account_email: Service account email
        private_key_file: Path to private key file
    """
    env_file = get_env_file_path()

    # Ensure .env file exists
    env_file.touch(exist_ok=True)

    if project_id:
        set_key(str(env_file), "GEE_PROJECT_ID", project_id)
        logger.info(f"Saved project ID to {env_file}")

    if service_account_email:
        set_key(str(env_file), "GEE_SERVICE_ACCOUNT_EMAIL", service_account_email)
        logger.info(f"Saved service account email to {env_file}")

    if private_key_file:
        set_key(str(env_file), "GEE_PRIVATE_KEY_FILE", private_key_file)
        logger.info(f"Saved private key file path to {env_file}")


def clear_credentials() -> None:
    """Clear all credentials from .env file."""
    env_file = get_env_file_path()
    if env_file.exists():
        env_file.unlink()
        logger.info(f"Cleared credentials from {env_file}")
