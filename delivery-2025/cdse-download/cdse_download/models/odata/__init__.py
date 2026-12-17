"""OData-specific data models and query builders for CDSE API.

This module contains data models and query builders specifically designed for
working with the CDSE OData v1 API, including filter construction, query
parameters, and response parsing.

All classes and functions from the original odata.py module are re-exported
here to maintain backward compatibility.
"""

# Import core classes
from cdse_download.models.odata.filters import ODataFilter
from cdse_download.models.odata.queries import ODataQuery
from cdse_download.models.odata.queries import ODataResponse
from cdse_download.models.odata.queries import ProductsResponse

# Import convenience functions for Sentinel products
from cdse_download.models.odata.convenience.sentinel import create_basic_query
from cdse_download.models.odata.convenience.sentinel import create_paged_query
from cdse_download.models.odata.convenience.sentinel import create_sentinel_filter

# Import convenience functions for CLMS products
from cdse_download.models.odata.convenience.clms import create_clms_filter
from cdse_download.models.odata.convenience.clms import create_clms_land_cover_query
from cdse_download.models.odata.convenience.clms import create_clms_snow_ice_query
from cdse_download.models.odata.convenience.clms import create_clms_vegetation_query

# Import convenience functions for COP-DEM products
from cdse_download.models.odata.convenience.cop_dem import create_cop_dem_bbox_query
from cdse_download.models.odata.convenience.cop_dem import (
    create_cop_dem_coordinates_query,
)
from cdse_download.models.odata.convenience.cop_dem import create_cop_dem_european_query
from cdse_download.models.odata.convenience.cop_dem import create_cop_dem_filter
from cdse_download.models.odata.convenience.cop_dem import create_cop_dem_global_query

__all__ = [
    # Core classes
    "ODataFilter",
    "ODataQuery",
    "ODataResponse",
    "ProductsResponse",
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
