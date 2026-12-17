"""
File system utilities for handling cross-platform and network filesystem issues.

This module provides utilities to work around common issues when saving files
to different filesystems, particularly network shares (SMB/CIFS) that may not
support certain operations.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import geopandas as gpd


def save_geodataframe_robust(
    gdf: gpd.GeoDataFrame,
    output_path: str | Path,
    driver: str = "GPKG",
    **kwargs
) -> None:
    """
    Save a GeoDataFrame to file with workarounds for network filesystem issues.

    This function attempts to save directly to the target path, but if that's on
    a network filesystem (detected by path patterns), it uses a temporary local
    file and copies it to avoid "Failed to start transaction" errors.

    Args:
        gdf: GeoDataFrame to save
        output_path: Target path for the saved file
        driver: GeoPandas driver to use (default: "GPKG")
        **kwargs: Additional arguments passed to gdf.to_file()

    Raises:
        Exception: If saving fails even with workarounds
    """
    output_path = Path(output_path)

    # Check if this might be a network path (simple heuristic)
    if _is_network_path(output_path):
        # Use network filesystem workaround: save locally first, then copy
        with tempfile.NamedTemporaryFile(suffix=f".{driver.lower()}", delete=False) as tmp_file:
            tmp_path = Path(tmp_file.name)

        try:
            # Save to temporary local file
            gdf.to_file(tmp_path, driver=driver, **kwargs)

            # Ensure output directory exists
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Copy to final destination (copyfile only copies content, no metadata)
            shutil.copyfile(str(tmp_path), str(output_path))

        finally:
            # Clean up temporary file
            if tmp_path.exists():
                tmp_path.unlink()
    else:
        # Direct save for local filesystems
        output_path.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_file(output_path, driver=driver, **kwargs)


def _is_network_path(path: Path) -> bool:
    """
    Detect if a path is likely on a network filesystem.

    This uses simple heuristics and may not catch all cases, but covers
    common network mount patterns.

    Args:
        path: Path to check

    Returns:
        True if path appears to be on a network filesystem
    """
    path_str = str(path)

    # Common network filesystem patterns
    network_patterns = [
        '/mnt/',  # Common Linux mount point
        '//',     # UNC paths
        '/net/',  # Another common mount point
        '/media/', # Removable media mounts
    ]

    return any(path_str.startswith(pattern) for pattern in network_patterns)


def copy_file_robust(src_path: str | Path, dst_path: str | Path) -> None:
    """
    Copy a file with robust handling for network filesystems.

    Args:
        src_path: Source file path
        dst_path: Destination file path
    """
    src_path = Path(src_path)
    dst_path = Path(dst_path)

    # Ensure destination directory exists
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    # Use shutil.copyfile for better cross-filesystem compatibility
    shutil.copyfile(str(src_path), str(dst_path))