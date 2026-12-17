"""CDSE-Download: Comprehensive Python library for Copernicus Data Space Ecosystem."""

from .auth import CDSEAuth
from .core import CDSEClient
from .core.odata import CDSEODataClient
from .core.stac import CDSESTACClient
from .exceptions import CDSEAPIError
from .exceptions import CDSEAuthenticationError
from .exceptions import CDSEConfigurationError
from .exceptions import CDSEDownloadError
from .exceptions import CDSEError
from .exceptions import CDSEODataError
from .exceptions import CDSERateLimitError
from .exceptions import CDSEServiceUnavailableError
from .exceptions import CDSETokenExpiredError
from .exceptions import CDSEValidationError
from .models import BoundingBox
from .models import CDSEAsset
from .models import CDSECollection
from .models import CDSECredentials
from .models import CDSEProduct
from .models import CDSETokenInfo
from .models import TemporalExtent
from .models.odata import ODataFilter
from .models.odata import ODataQuery
from .models.odata import ODataResponse
from .models.odata import ProductsResponse
from .models.odata import create_basic_query
from .models.odata import create_paged_query
from .models.odata import create_sentinel_filter
from .utils import extract_bounds_from_geopackage
from .utils import save_search_results_to_geopackage
from .utils import search_and_save_to_geopackage
from .utils import search_by_area_and_time
from .utils import search_multiple_collections

__version__ = "0.1.0"

__all__ = [
    # Primary Client Interface
    "CDSEClient",
    # Auth
    "CDSEAuth",
    # Legacy Clients
    "CDSEODataClient",
    "CDSESTACClient",
    # Models
    "BoundingBox",
    "CDSEAsset",
    "CDSECollection",
    "CDSECredentials",
    "CDSEProduct",
    "CDSETokenInfo",
    "TemporalExtent",
    # Exceptions
    "CDSEAPIError",
    "CDSEAuthenticationError",
    "CDSEConfigurationError",
    "CDSEDownloadError",
    "CDSEError",
    "CDSEODataError",
    "CDSERateLimitError",
    "CDSEServiceUnavailableError",
    "CDSETokenExpiredError",
    "CDSEValidationError",
    # OData Models
    "ODataFilter",
    "ODataQuery",
    "ODataResponse",
    "ProductsResponse",
    "create_basic_query",
    "create_paged_query",
    "create_sentinel_filter",
    # Utilities
    "extract_bounds_from_geopackage",
    "save_search_results_to_geopackage",
    "search_and_save_to_geopackage",
    "search_by_area_and_time",
    "search_multiple_collections",
]


def hello() -> str:
    return "Hello from cdse-download!"
