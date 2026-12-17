"""Collection-specific handlers for CDSE data products.

This package provides simplified, collection-specific interfaces over OData/STAC clients
for accessing Sentinel and Landsat data products from the Copernicus Data Space Ecosystem.

The collection handlers provide:
- Simplified, collection-specific interfaces
- Predefined filters and queries for common use cases
- Product type validation and metadata extraction
- Collection-specific naming conventions and attributes
- Async/await patterns with sync compatibility wrappers
- Collection ID translation between user-friendly names and CDSE IDs
- Validation against available CDSE collections
"""

from .base import CollectionHandler
from .clms import CLMSHandler
from .cop_dem import COPDEMHandler
from .global_mosaics import GlobalMosaicsHandler
from .landsat import LandsatHandler
from .s2glc import S2GLCHandler
from .sentinel import Sentinel1Handler
from .sentinel import Sentinel2Handler
from .sentinel import Sentinel3Handler
from .sentinel import Sentinel5PHandler
from .sentinel import SentinelHandler
from .translator import CollectionTranslator
from .translator import get_collection_for_product_type
from .translator import get_translator
from .translator import is_valid_collection_id
from .translator import translate_collection
from .translator import translate_collection_with_product_type
from .translator import translate_multiple_collections
from .validator import CollectionValidator
from .validator import fetch_available_collections
from .validator import get_collection_metadata
from .validator import get_collections_by_mission
from .validator import get_validator
from .validator import validate_collection
from .validator import validate_multiple_collections

__all__ = [
    # Base classes
    "CollectionHandler",
    # Translation system
    "CollectionTranslator",
    # Validation system
    "CollectionValidator",
    # Collection handlers
    "CLMSHandler",
    "COPDEMHandler",
    "GlobalMosaicsHandler",
    "LandsatHandler",
    "S2GLCHandler",
    "Sentinel1Handler",
    "Sentinel2Handler",
    "Sentinel3Handler",
    "Sentinel5PHandler",
    "SentinelHandler",
    "fetch_available_collections",
    "get_collection_for_product_type",
    "get_collection_metadata",
    "get_collections_by_mission",
    "get_translator",
    "get_validator",
    "is_valid_collection_id",
    "translate_collection",
    "translate_collection_with_product_type",
    "translate_multiple_collections",
    "validate_collection",
    "validate_multiple_collections",
]
