"""Utility functions for the CDSE download package.

This module contains utility functions for common tasks such as:
- Geopackage bounds extraction and result saving
- Spatial and temporal filtering utilities
- High-level search interfaces
- Data conversion helpers
"""

from cdse_download.utils.geopackage import extract_bounds_from_geopackage
from cdse_download.utils.geopackage import save_search_results_to_geopackage
from cdse_download.utils.search import search_and_save_to_geopackage
from cdse_download.utils.search import search_by_area_and_time
from cdse_download.utils.search import search_multiple_collections

__all__ = [
    "extract_bounds_from_geopackage",
    "save_search_results_to_geopackage",
    "search_and_save_to_geopackage",
    "search_by_area_and_time",
    "search_multiple_collections",
]
