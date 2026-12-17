"""Microsoft Planetary Computer (MSPC) Python package.

This package provides a Python interface to Microsoft Planetary Computer
for searching, querying, and downloading geospatial data.
"""

__version__ = "0.1.0"

# Export main classes and functions for easy access
from .exceptions import (
    MspcError,
    MspcConnectionError,
    MspcQueryError,
    MspcDownloadError,
    MspcAuthenticationError,
)

from .utils import load_geopackage, setup_logging

__all__ = [
    "MspcError",
    "MspcConnectionError",
    "MspcQueryError",
    "MspcDownloadError",
    "MspcAuthenticationError",
    "load_geopackage",
    "setup_logging",
]
