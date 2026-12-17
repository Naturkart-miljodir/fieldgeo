"""Convenience functions for creating OData queries.

This module re-exports convenience functions from all specialized modules
for easier access to product-specific query builders.
"""

# Re-export all convenience functions
from cdse_download.models.odata.convenience.clms import create_clms_filter
from cdse_download.models.odata.convenience.clms import create_clms_land_cover_query
from cdse_download.models.odata.convenience.clms import create_clms_snow_ice_query
from cdse_download.models.odata.convenience.clms import create_clms_vegetation_query
from cdse_download.models.odata.convenience.cop_dem import create_cop_dem_bbox_query
from cdse_download.models.odata.convenience.cop_dem import (
    create_cop_dem_coordinates_query,
)
from cdse_download.models.odata.convenience.cop_dem import create_cop_dem_european_query
from cdse_download.models.odata.convenience.cop_dem import create_cop_dem_filter
from cdse_download.models.odata.convenience.cop_dem import create_cop_dem_global_query
from cdse_download.models.odata.convenience.sentinel import create_basic_query
from cdse_download.models.odata.convenience.sentinel import create_paged_query
from cdse_download.models.odata.convenience.sentinel import create_sentinel_filter

__all__ = [
    # Sentinel convenience functions
    "create_sentinel_filter",
    "create_basic_query",
    "create_paged_query",
    # CLMS convenience functions
    "create_clms_filter",
    "create_clms_land_cover_query",
    "create_clms_vegetation_query",
    "create_clms_snow_ice_query",
    # COP-DEM convenience functions
    "create_cop_dem_filter",
    "create_cop_dem_european_query",
    "create_cop_dem_global_query",
    "create_cop_dem_coordinates_query",
    "create_cop_dem_bbox_query",
]
