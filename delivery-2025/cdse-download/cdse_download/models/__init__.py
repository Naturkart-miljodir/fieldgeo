"""Models package for CDSE download functionality.

This package contains all the data models, types, and structures used throughout
the cdse-download library. It provides a centralized location for all data
definitions and type hints.
"""

from .odata import ODataFilter
from .odata import ODataQuery
from .odata import ODataResponse
from .odata import ProductsResponse
from .odata import create_basic_query
from .odata import create_paged_query
from .odata import create_sentinel_filter
from .odata import create_clms_filter
from .odata import create_clms_land_cover_query
from .odata import create_clms_snow_ice_query
from .odata import create_clms_vegetation_query
from .odata import create_cop_dem_filter
from .odata import create_cop_dem_european_query
from .odata import create_cop_dem_global_query
from .odata import create_cop_dem_coordinates_query
from .odata import create_cop_dem_bbox_query
from .types import BoundingBox
from .types import CDSEAsset
from .types import CDSECollection
from .types import CDSECredentials
from .types import CDSEProduct
from .types import CDSETokenInfo
from .types import DownloadError
from .types import DownloadInfo
from .types import DownloadStats
from .types import StorageConfig
from .types import TemporalExtent
from .clms import CLMSCollection
from .clms import CLMSCoverageType
from .clms import CLMSDataCategory
from .clms import CLMSFrequency
from .clms import CLMSMetadata
from .clms import CLMSProduct
from .clms import CLMSProductType
from .clms import CLMSResolution
from .clms import CLMSSearchParameters
from .clms import create_clms_land_cover_search
from .clms import create_clms_snow_ice_search
from .clms import create_clms_vegetation_search
from .cop_dem import COPDEMCollection
from .cop_dem import COPDEMCoverage
from .cop_dem import COPDEMFormat
from .cop_dem import COPDEMGridID
from .cop_dem import COPDEMInstrument
from .cop_dem import COPDEMMetadata
from .cop_dem import COPDEMPlatform
from .cop_dem import COPDEMProcessingLevel
from .cop_dem import COPDEMProduct
from .cop_dem import COPDEMProductType
from .cop_dem import COPDEMResolution
from .cop_dem import COPDEMSearchParameters
from .cop_dem import create_cop_dem_bbox_search
from .cop_dem import create_cop_dem_coordinates_search
from .cop_dem import create_cop_dem_european_search
from .cop_dem import create_cop_dem_global_search
from .global_mosaics import GlobalMosaicsBand
from .global_mosaics import GlobalMosaicsCollection
from .global_mosaics import GlobalMosaicsCoordinateSystem
from .global_mosaics import GlobalMosaicsDataFormat
from .global_mosaics import GlobalMosaicsMetadata
from .global_mosaics import GlobalMosaicsMission
from .global_mosaics import GlobalMosaicsMosaicType
from .global_mosaics import GlobalMosaicsProcessingLevel
from .global_mosaics import GlobalMosaicsProduct
from .global_mosaics import GlobalMosaicsProductType
from .global_mosaics import GlobalMosaicsResolution
from .global_mosaics import GlobalMosaicsSearchParameters
from .global_mosaics import GlobalMosaicsTemporalFrequency
from .global_mosaics import create_backscatter_mosaics_search
from .global_mosaics import create_cloudless_mosaics_search
from .global_mosaics import create_sentinel_1_monthly_search
from .global_mosaics import create_sentinel_2_quarterly_search

__all__ = [
    # Core types
    "BoundingBox",
    "CDSEAsset",
    "CDSECollection",
    "CDSECredentials",
    "CDSEProduct",
    "CDSETokenInfo",
    "DownloadError",
    "DownloadInfo",
    "DownloadStats",
    # OData models
    "ODataFilter",
    "ODataQuery",
    "ODataResponse",
    "ProductsResponse",
    "StorageConfig",
    "TemporalExtent",
    "create_basic_query",
    "create_paged_query",
    "create_sentinel_filter",
    # CLMS models
    "CLMSCollection",
    "CLMSCoverageType",
    "CLMSDataCategory",
    "CLMSFrequency",
    "CLMSMetadata",
    "CLMSProduct",
    "CLMSProductType",
    "CLMSResolution",
    "CLMSSearchParameters",
    # CLMS convenience functions
    "create_clms_filter",
    "create_clms_land_cover_query",
    "create_clms_land_cover_search",
    "create_clms_snow_ice_query",
    "create_clms_snow_ice_search",
    "create_clms_vegetation_query",
    "create_clms_vegetation_search",
    # COP-DEM OData functions
    "create_cop_dem_filter",
    "create_cop_dem_european_query",
    "create_cop_dem_global_query",
    "create_cop_dem_coordinates_query",
    "create_cop_dem_bbox_query",
    # COP-DEM models
    "COPDEMCollection",
    "COPDEMCoverage",
    "COPDEMFormat",
    "COPDEMGridID",
    "COPDEMInstrument",
    "COPDEMMetadata",
    "COPDEMPlatform",
    "COPDEMProcessingLevel",
    "COPDEMProduct",
    "COPDEMProductType",
    "COPDEMResolution",
    "COPDEMSearchParameters",
    # COP-DEM convenience functions
    "create_cop_dem_bbox_search",
    "create_cop_dem_coordinates_search",
    "create_cop_dem_european_search",
    "create_cop_dem_global_search",
    # GLOBAL-MOSAICS models
    "GlobalMosaicsBand",
    "GlobalMosaicsCollection",
    "GlobalMosaicsCoordinateSystem",
    "GlobalMosaicsDataFormat",
    "GlobalMosaicsMetadata",
    "GlobalMosaicsMission",
    "GlobalMosaicsMosaicType",
    "GlobalMosaicsProcessingLevel",
    "GlobalMosaicsProduct",
    "GlobalMosaicsProductType",
    "GlobalMosaicsResolution",
    "GlobalMosaicsSearchParameters",
    "GlobalMosaicsTemporalFrequency",
    # GLOBAL-MOSAICS convenience functions
    "create_backscatter_mosaics_search",
    "create_cloudless_mosaics_search",
    "create_sentinel_1_monthly_search",
    "create_sentinel_2_quarterly_search",
]
