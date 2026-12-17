"""Core functionality for CDSE download operations.

This package contains the core implementation modules for interacting with
CDSE APIs, including OData and STAC clients, and download management.
"""

from .base_http_client import BaseHTTPClient
from .odata import CDSEODataClient
from .odata_client import ODataHTTPClient
from .odata_parser import ODataResponseParser
from .odata_query_builder import ODataQueryBuilder
from .odata_utils import ODataCacheUtils
from .odata_utils import ODataDateUtils
from .stac import CDSESTACClient
from .stac_http_client import STACHTTPClient
from .stac_query_builder import STACQueryBuilder
from .stac_response_parser import STACResponseParser
from .stac_search_api import STACSearchAPI
from .stac_sync_wrappers import STACSyncWrappers
from .unified_client import CDSEClient

__all__ = [
    "BaseHTTPClient",
    "CDSEClient",
    "CDSEODataClient",
    "CDSESTACClient",
    "ODataCacheUtils",
    "ODataDateUtils",
    "ODataHTTPClient",
    "ODataQueryBuilder",
    "ODataResponseParser",
    "STACHTTPClient",
    "STACQueryBuilder",
    "STACResponseParser",
    "STACSearchAPI",
    "STACSyncWrappers",
]
