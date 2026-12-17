"""OData response parsing utilities.

This module provides utilities for parsing OData API responses into
structured data models and handling various response formats.
"""

from datetime import datetime
from typing import Any

from cdse_download.exceptions import CDSEODataError
from cdse_download.models.odata import ProductsResponse
from cdse_download.models.types import CDSEProduct


def _extract_sensing_time_from_name(product_name: str) -> datetime | None:
    """Extract sensing time from product name using standardized satellite naming conventions.
    
    Args:
        product_name: Product name containing date/time information
        
    Returns:
        Parsed datetime or None if extraction fails
    """
    import re
    
    if not product_name:
        return None
    
    # Pattern for satellite product names with datetime: YYYYMMDDTHHMMSS
    # Examples: 
    # PN04_PNE_MS2__3_20240805T104414_...
    # PH1A_PHR_MS___3_20240625T104527_...
    datetime_pattern = r'(\d{8}T\d{6})'
    
    match = re.search(datetime_pattern, product_name)
    if match:
        date_str = match.group(1)
        try:
            # Parse YYYYMMDDTHHMMSS format
            return datetime.strptime(date_str, '%Y%m%dT%H%M%S')
        except ValueError:
            pass
    
    return None


def _extract_platform_from_name(product_name: str) -> str:
    """Extract platform from product name using naming conventions.
    
    Args:
        product_name: Product name or title
        
    Returns:
        Platform name string (e.g., 'Pleiades-Neo', 'SPOT-6', etc.)
    """
    if not product_name:
        return ""
    
    # Common platform patterns (based on the comprehensive analysis)
    platform_patterns = [
        # Pleiades patterns
        ("PN03_PNE", "Pleiades-Neo"),
        ("PN04_PNE", "Pleiades-Neo"),
        ("PH1A_PHR", "Pleiades-HR"),
        ("PH1B_PHR", "Pleiades-HR"),
        
        # SPOT patterns  
        ("SP06_NAO", "SPOT-6"),
        ("SP05_HRG", "SPOT-5"),
        ("SP04_HIR", "SPOT-4"),
        
        # Planet/DOVE patterns
        ("DM02_HRS", "DOVE/PlanetScope"),
        ("DM01_HRS", "DOVE/PlanetScope"),
        
        # WorldView patterns
        ("EW02_WV1", "WorldView-1"),
        ("EW03_WV3", "WorldView-3"),
        ("EW04_WV4", "WorldView-4"),
        
        # KOMPSAT patterns
        ("KS03_AIS", "KOMPSAT-3"),
        ("KS04_AIS", "KOMPSAT-4"),
        
        # Other patterns
        ("VS01_S14", "VisionSat"),
        ("TR00_VHI", "TripleSat"),
        ("RE00_MSI", "RapidEye"),
        ("QB02_BGI", "QuickBird"),
        ("IR07_LI3", "IRS/CartoSat"),
        ("AL01_AV2", "ALOS-PALSAR"),
        ("S20A_MSI", "Multi-Spectral-Instrument"),
        ("UK02_SL6", "UK-Satellite"),
        ("SW00_OPT", "Commercial-MS"),
        ("GY01_GIS", "Commercial-PM"),
    ]
    
    # Check each pattern
    for pattern, platform in platform_patterns:
        if product_name.startswith(pattern) or f"_{pattern}_" in product_name:
            return platform
    
    return ""


def _extract_product_type_from_name(product_name: str) -> str:
    """Extract product type from product name using naming conventions.
    
    Args:
        product_name: Product name or title
        
    Returns:
        Product type string (e.g., 'MS2', 'MS4', 'MSP', etc.)
    """
    if not product_name:
        return ""
    
    # Split by underscore to find type patterns
    parts = product_name.split("_")
    
    if len(parts) >= 3:
        # Check third part (position 2) - common for many satellites
        potential_type = parts[2].strip()
        
        # Known product type patterns
        known_types = [
            "MS2", "MS4", "MSP", "MS",     # Multispectral types
            "PM4", "PM",                    # Panchromatic types  
            "IMG", "IM",                    # Image types
            "OBS",                          # Observation types
            "FUS",                          # Fused types
            "22S",                          # Specific sensor types
            "I", "J", "X"                   # Single character types
        ]
        
        # Check if it's a known type
        for known_type in known_types:
            if potential_type.startswith(known_type):
                return known_type
                
    return ""


class ODataResponseParser:
    """Parser for OData API responses."""

    @staticmethod
    def parse_products_response(data: dict[str, Any]) -> ProductsResponse:
        """Parse OData products response.

        Args:
            data: Raw response data

        Returns:
            Parsed products response

        Raises:
            CDSEODataError: If response format is invalid
        """
        try:
            # Extract products
            products = []
            for item in data.get("value", []):
                product = ODataResponseParser.parse_product(item)
                products.append(product)

            # Extract metadata
            total_count = data.get("@odata.count")
            next_link = data.get("@odata.nextLink")

            return ProductsResponse(
                products=products,
                total_count=total_count,
                next_link=next_link,
                context=data.get("@odata.context"),
            )

        except Exception as e:
            raise CDSEODataError(f"Failed to parse products response: {e}") from e

    @staticmethod
    def parse_product(data: dict[str, Any]) -> CDSEProduct:
        """Parse individual product data.

        Args:
            data: Raw product data

        Returns:
            Parsed product object

        Raises:
            CDSEODataError: If product format is invalid
        """
        try:
            # Extract required fields
            product_id = data.get("Id", "")
            name = data.get("Name", "")
            collection_raw = data.get("Collection", "")

            # Handle collection field - can be string or nested object
            if isinstance(collection_raw, dict):
                collection = collection_raw.get("Name", "")
            else:
                collection = collection_raw

            # Extract optional fields with defaults
            content_type = data.get("ContentType", "")
            content_length = data.get("ContentLength", 0)
            origin_date = data.get("OriginDate")
            publication_date = data.get("PublicationDate")
            modification_date = data.get("ModificationDate")
            online = data.get("Online", True)
            eviction_date = data.get("EvictionDate")
            s3_path = data.get("S3Path", "")
            checksum_raw = data.get("Checksum", {})

            # Handle checksum - can be dict or array
            checksum = {}
            if isinstance(checksum_raw, list) and checksum_raw:
                checksum = checksum_raw[0]  # Take first checksum
            elif isinstance(checksum_raw, dict):
                checksum = checksum_raw

            # Parse dates - prioritize product name over OData response for accuracy
            from .odata_utils import ODataDateUtils

            # First try to extract sensing time from product name (most accurate)
            sensing_time = _extract_sensing_time_from_name(name)
            
            if sensing_time is None:
                # Fall back to OData response dates
                if origin_date:
                    sensing_time = ODataDateUtils.parse_date(origin_date)
                else:
                    # Try ContentDate format (test data)
                    content_date = data.get("ContentDate", {})
                    if isinstance(content_date, dict) and content_date.get("Start"):
                        sensing_time = ODataDateUtils.parse_date(content_date["Start"])
                
                if sensing_time is None:
                    # Last resort: use current time but log it
                    print(f"WARNING: Could not parse sensing time for {name}, using current time")
                    sensing_time = datetime.now()

            # Extract geometry (if available)
            geometry = data.get("Footprint", {})
            if isinstance(geometry, str):
                # Handle WKT geometry
                geometry = {"type": "Polygon", "coordinates": []}

            # Build properties
            properties = {
                "contentType": content_type,
                "contentLength": content_length,
                "originDate": origin_date,
                "publicationDate": publication_date,
                "modificationDate": modification_date,
                "online": online,
                "evictionDate": eviction_date,
                "s3Path": s3_path,
                "checksum": checksum,
            }

            # Extract processing info - handle both direct fields and Attributes array
            processing_level = data.get("ProcessingLevel", "")
            platform = data.get("Platform", "")
            instrument = data.get("Instrument", "")
            product_type = data.get("ProductType", "")

            # If fields are empty, try to extract from Attributes array (test format)
            attributes = data.get("Attributes", [])
            if isinstance(attributes, list):
                attr_dict = {
                    attr.get("Name"): attr.get("Value")
                    for attr in attributes
                    if isinstance(attr, dict)
                }
                if not platform:
                    platform = attr_dict.get("platformName", "")
                if not instrument:
                    instrument = attr_dict.get("instrumentName", "")
                if not product_type:
                    product_type = attr_dict.get("productType", "")

            # Build download URL using the zipper service
            download_url = f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({product_id})/$value"

            # Create product object
            product = CDSEProduct(
                id=product_id,
                collection=collection,
                title=name,
                description=f"{platform} {instrument} {product_type}",
                geometry=geometry,
                properties=properties,
                assets={},  # Assets are not directly available in OData v1
                download_url=download_url,
                file_size=content_length,
                checksum=checksum.get("Value") if isinstance(checksum, dict) else None,
                processing_level=processing_level,
                platform=platform,
                instrument=instrument,
                product_type=product_type,
                sensing_time=sensing_time,
            )
            
            # If platform is empty or unknown, try to detect it from product name
            if not platform or platform.lower() in ['', 'unknown', 'n/a']:
                detected_platform = _extract_platform_from_name(name)
                if detected_platform:
                    product.platform = detected_platform
            
            # If product type is empty or unknown, try to extract it from product name
            if not product_type or product_type.lower() in ['', 'unknown', 'n/a']:
                detected_product_type = _extract_product_type_from_name(name)
                if detected_product_type:
                    product.product_type = detected_product_type
            
            return product

        except Exception as e:
            raise CDSEODataError(f"Failed to parse product data: {e}") from e
