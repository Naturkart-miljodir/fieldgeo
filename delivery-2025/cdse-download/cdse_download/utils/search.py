"""High-level search interface for CDSE data products.

This module provides convenient functions for searching data products
with spatial and temporal filtering, including geopackage-based workflows.
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

# Module-level variable to store estimated count from last search
_last_estimated_count: int | None = None


def get_last_estimated_count() -> int | None:
    """Get the estimated count from the last search operation."""
    return _last_estimated_count


def _set_estimated_count(count: int | None) -> None:
    """Set the estimated count from search operation."""
    global _last_estimated_count
    _last_estimated_count = count

from cdse_download.auth import CDSEAuth
from cdse_download.collections.ccm import CCMHandler
from cdse_download.collections.clms import CLMSHandler
from cdse_download.collections.cop_dem import COPDEMHandler
from cdse_download.collections.landsat import LandsatHandler
from cdse_download.collections.s2glc import S2GLCHandler
from cdse_download.collections.sentinel import Sentinel1Handler
from cdse_download.collections.sentinel import Sentinel2Handler
from cdse_download.collections.sentinel import Sentinel3Handler
from cdse_download.collections.sentinel import Sentinel5PHandler
from cdse_download.core.odata import CDSEODataClient
from cdse_download.models.odata import ODataFilter
from cdse_download.models.odata import ODataQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent
from cdse_download.utils.geopackage import save_search_results_to_geopackage


def _extract_acquisition_date_from_product_name(product_name: str) -> datetime | None:
    """Extract acquisition date from CCM product names.
    
    CCM products typically have acquisition dates in their names in formats like:
    - PN04_PNE_MS2__3_20240905T103936_20240905T103949_...
    - WV03_20210615T123045_...
    - GE01_20220830T101234_...
    
    Args:
        product_name: Product name to parse
        
    Returns:
        Datetime of acquisition or None if not found
    """
    if not product_name:
        return None
    
    # Common patterns for acquisition dates in CCM product names
    patterns = [
        # Pattern: 20240905T103936 (YYYYMMDDTHHMMSS) - most common
        r'_(\d{8}T\d{6})_',
        # Pattern: 20240905T103936 at start (for Pleiades-Neo format)
        r'__(\d)_(\d{8}T\d{6})_',
        # Pattern: 20240905 (YYYYMMDD)
        r'_(\d{8})_',
        # Pattern at start: YYYYMMDD
        r'^[A-Z0-9]+_(\d{8})',
        # Pattern: YYYYMMDD without underscores (some formats)
        r'(\d{8})',
    ]
    
    for pattern in patterns:
        match = re.search(pattern, product_name)
        if match:
            # For patterns with multiple groups, use the last group (date)
            date_str = match.group(-1) if match.lastindex and match.lastindex > 1 else match.group(1)
            try:
                if 'T' in date_str:
                    # Parse YYYYMMDDTHHMMSS format
                    return datetime.strptime(date_str, '%Y%m%dT%H%M%S')
                else:
                    # Parse YYYYMMDD format
                    return datetime.strptime(date_str, '%Y%m%d')
            except ValueError:
                continue
    
    logger.debug(f"Could not extract acquisition date from CCM product name: {product_name}")
    return None


def _is_pleiades_product(product_name: str, s3path: str) -> bool:
    """Check if a product is a Pleiades/Pleiades-Neo VHR product.
    
    Args:
        product_name: Product name to check
        s3path: S3 path to check
        
    Returns:
        True if this is a Pleiades VHR product
    """
    if not product_name:
        return False
        
    # Pleiades and Pleiades-Neo product name patterns
    pleiades_patterns = [
        r'^PN04_',  # Pleiades-Neo 1A/1B
        r'^PNE_',   # Pleiades-Neo enhanced/processed products
        r'^PHR_',   # Pleiades 1A/1B traditional naming
        r'^PLA_',   # Pleiades alternative naming
        r'_PNE_MS', # Pleiades-Neo multispectral
        r'_PN04_',  # Pleiades-Neo in middle of name
    ]
    
    for pattern in pleiades_patterns:
        if re.search(pattern, product_name, re.IGNORECASE):
            return True
    
    # Check S3 path for Pleiades indicators
    if s3path:
        pleiades_path_patterns = [
            r'/CCM/VHR_IMAGE_.*PNE',
            r'/CCM/VHR_IMAGE_.*PN04',
            r'/CCM/VHR_IMAGE_.*PHR',
            r'PNE_MS',
            r'PLEIADES',
        ]
        
        for pattern in pleiades_path_patterns:
            if re.search(pattern, s3path, re.IGNORECASE):
                return True
    
    return False


def _is_vhr_product(product_name: str, s3path: str) -> bool:
    """Check if a product is a VHR (Very High Resolution) product.
    
    Args:
        product_name: Product name to check
        s3path: S3 path to check
        
    Returns:
        True if this is a VHR product
    """
    if not product_name and not s3path:
        return False
    
    # Check if it's a Pleiades product first
    if _is_pleiades_product(product_name, s3path):
        return True
        
    # Other VHR platform patterns
    vhr_patterns = [
        r'^WV0[1-4]_',     # WorldView 1-4
        r'^WV1[0-1]_',     # WorldView 10-11
        r'^GE01_',         # GeoEye-1
        r'^QB02_',         # QuickBird
        r'^IK01_',         # IKONOS
        r'^SPOT[6-7]_',    # SPOT 6/7
        r'^KS[0-9]A?_',    # KOMPSAT series
        r'^SV[0-9]_',      # SuperView
        r'^TS[0-9]_',      # TripleSat
        r'^SK[0-9]_',      # SkySat
    ]
    
    if product_name:
        for pattern in vhr_patterns:
            if re.search(pattern, product_name, re.IGNORECASE):
                return True
    
    # Check S3 path for VHR indicators
    if s3path:
        vhr_path_patterns = [
            r'/CCM/VHR_IMAGE_',
            r'WORLDVIEW',
            r'GEOEYE', 
            r'QUICKBIRD',
            r'IKONOS',
            r'KOMPSAT',
            r'SUPERVIEW',
            r'TRIPLESAT',
            r'SKYSAT',
        ]
        
        for pattern in vhr_path_patterns:
            if re.search(pattern, s3path, re.IGNORECASE):
                return True
    
    return False


def _matches_collection(product: CDSEProduct, collection_id: str, s3path: str, product_name: str) -> bool:
    """Check if a product matches the requested collection.

    Args:
        product: Product to check
        collection_id: Target collection ID
        s3path: Product S3 path
        product_name: Product name/title

    Returns:
        True if product matches collection, False otherwise
    """
    # Handle Sentinel collections
    if collection_id.startswith("sentinel-"):
        # Extract mission from collection ID
        if collection_id.startswith("sentinel-1"):
            # For Sentinel-1, check if product is actually from Sentinel-1
            platform = getattr(product, 'platform', '').upper()
            product_type = getattr(product, 'product_type', '').upper()

            # Look for Sentinel-1 indicators in platform, product type, or path
            sentinel1_indicators = [
                platform in ['SENTINEL-1A', 'SENTINEL-1B', 'SENTINEL-1'],
                'SENTINEL-1' in s3path.upper(),
                'S1A_' in product_name.upper(),
                'S1B_' in product_name.upper(),
                product_type in ['GRD', 'SLC', 'OCN', 'RAW'],
                'SAR' in product_type and platform.startswith('SENTINEL'),
            ]

            return any(sentinel1_indicators)

        elif collection_id.startswith("sentinel-2"):
            platform = getattr(product, 'platform', '').upper()

            sentinel2_indicators = [
                platform in ['SENTINEL-2A', 'SENTINEL-2B', 'SENTINEL-2'],
                'SENTINEL-2' in s3path.upper(),
                'S2A_' in product_name.upper(),
                'S2B_' in product_name.upper(),
                'L1C' in product_name.upper() or 'L2A' in product_name.upper(),
            ]

            return any(sentinel2_indicators)

        elif collection_id.startswith("sentinel-3"):
            platform = getattr(product, 'platform', '').upper()

            sentinel3_indicators = [
                platform in ['SENTINEL-3A', 'SENTINEL-3B', 'SENTINEL-3'],
                'SENTINEL-3' in s3path.upper(),
                'S3A_' in product_name.upper(),
                'S3B_' in product_name.upper(),
            ]

            return any(sentinel3_indicators)

        elif collection_id.startswith("sentinel-5p"):
            platform = getattr(product, 'platform', '').upper()

            sentinel5p_indicators = [
                platform in ['SENTINEL-5P', 'SENTINEL-5'],
                'SENTINEL-5P' in s3path.upper(),
                'S5P_' in product_name.upper(),
            ]

            return any(sentinel5p_indicators)

    # Handle Landsat collections
    elif collection_id.startswith("landsat"):
        platform = getattr(product, 'platform', '').upper()
        landsat_indicators = [
            'LANDSAT' in platform,
            'LANDSAT' in s3path.upper(),
            any(f'L{i}_' in product_name.upper() for i in range(5, 10)),
        ]

        return any(landsat_indicators)

    # Handle CCM collections - only match if it's actually a CCM product
    elif 'ccm' in collection_id.lower() or collection_id.startswith('VHR_IMAGE'):
        # Check for CCM path indicator OR SAR platform indicators for CCM-SAR
        has_ccm_path = '/CCM/' in s3path

        # For ccm-sar collection, check if product has SAR platform indicators
        if 'ccm-sar' in collection_id.lower():
            sar_patterns = ['RS1', 'RS2', 'RADARSAT', 'CSK', 'COSMO', 'TSX', 'TDX', 'TERRASAR',
                           'ICEYE', 'ENVISAT', 'ASAR', 'ERS', 'PAZ', 'KOMPSAT']
            has_sar_pattern = any(sar_pattern in product_name.upper() or sar_pattern in s3path.upper()
                                 for sar_pattern in sar_patterns)

            # Debug log
            logger.debug(f"CCM-SAR filtering - Product: {product_name}, S3: {s3path[:100]}...")
            logger.debug(f"CCM-SAR filtering - Has CCM path: {has_ccm_path}, Has SAR pattern: {has_sar_pattern}")

            return has_ccm_path or has_sar_pattern

        return has_ccm_path

    # For other collections, be more conservative and don't match CCM products by default
    else:
        # Explicitly exclude CCM products unless collection specifically requests them
        if '/CCM/' in s3path:
            return False

        # For unknown collections, use a generic match based on collection name presence
        return collection_id.upper() in product_name.upper() or collection_id.upper() in s3path.upper()


def _check_geometry_intersects_bbox(geometry: dict, search_bbox: BoundingBox) -> bool:
    """Check if geometry intersects with bounding box using Shapely.
    
    Args:
        geometry: GeoJSON-like geometry dict from product
        search_bbox: Bounding box to check against
        
    Returns:
        True if geometry intersects with bbox, False otherwise
        
    Raises:
        ValueError: If geometry is invalid or cannot be parsed
        GeometryError: If geometric operation fails
    """
    from shapely.geometry import shape, box
    from shapely.errors import GeometryError
    
    if not geometry:
        raise ValueError("No geometry provided for intersection check")
    
    try:
        # Create shapely box from bbox
        bbox_geom = box(search_bbox.west, search_bbox.south, 
                       search_bbox.east, search_bbox.north)
        
        # Create shapely geometry from GeoJSON-like dict
        product_geom = shape(geometry)
        
        # Validate geometries
        if not bbox_geom.is_valid:
            raise GeometryError(f"Invalid bounding box geometry: {bbox_geom.wkt}")
        if not product_geom.is_valid:
            raise GeometryError(f"Invalid product geometry: {product_geom.wkt}")
        
        # Check intersection
        return bbox_geom.intersects(product_geom)
        
    except (ValueError, TypeError, AttributeError) as e:
        raise ValueError(f"Failed to parse geometry: {e}") from e
    except GeometryError as e:
        raise GeometryError(f"Geometric operation failed: {e}") from e


def get_collection_handler(collection_id: str, auth: CDSEAuth | None = None) -> Any:
    """Get appropriate collection handler for a collection ID.

    Args:
        collection_id: Collection identifier
        auth: CDSEAuth instance for authentication

    Returns:
        Collection handler instance

    Raises:
        ValueError: If collection_id is not supported
    """
    # Map collection IDs to handler classes
    collection_handlers = {
        # Sentinel collections
        "SENTINEL-1": Sentinel1Handler,
        "sentinel-1-grd": Sentinel1Handler,
        "sentinel-1-slc": Sentinel1Handler,
        "sentinel-1-slc-wv": Sentinel1Handler,
        "sentinel-1-global-mosaics": Sentinel1Handler,
        "SENTINEL-2": Sentinel2Handler,
        "sentinel-2-l1c": Sentinel2Handler,
        "sentinel-2-l2a": Sentinel2Handler,
        "SENTINEL-3": Sentinel3Handler,
        "sentinel-3-olci-1-efr-nrt": Sentinel3Handler,
        "sentinel-3-olci-1-err-nrt": Sentinel3Handler,
        "sentinel-3-slstr": Sentinel3Handler,
        "SENTINEL-5P": Sentinel5PHandler,
        "sentinel-5p-l2-no2-offl": Sentinel5PHandler,
        # Landsat collections
        "LANDSAT-5": LandsatHandler,
        "LANDSAT-7": LandsatHandler,
        "LANDSAT-8": LandsatHandler,
        "LANDSAT-9": LandsatHandler,
        # CCM collections
        "ccm-optical": CCMHandler,
        "ccm-sar": CCMHandler,
        "ccm-dem": CCMHandler,
        "CCM": CCMHandler,
        # Legacy CCM collections
        "VHR_IMAGE_2024": CCMHandler,
        "VHR_IMAGE_2021": CCMHandler,
        "VHR_IMAGE_2018": CCMHandler,
        "VHR_IMAGE_2015": CCMHandler,
        "HR_IMAGE_2015": CCMHandler,
        "MR_IMAGE_2015": CCMHandler,
        "SAR_SEA_ICE": CCMHandler,
        "DEM_VHR_2018": CCMHandler,
        "VHR1-2_Urban_Atlas_2012": CCMHandler,
        "DAP_MG2b_01": CCMHandler,
        "DAP_MG2b_02": CCMHandler,
        "COP-DEM_EEA-10-DGED": COPDEMHandler,
        # CLMS collections
        "CLMS": CLMSHandler,
        "LAND-MONITORING": CLMSHandler,
        "COPERNICUS-LAND": CLMSHandler,
        # COP-DEM collections
        "COP-DEM": COPDEMHandler,
        "COPERNICUS-DEM": COPDEMHandler,
        "DEM": COPDEMHandler,
        "ELEVATION": COPDEMHandler,
        "DIGITAL-ELEVATION-MODEL": COPDEMHandler,
        "DTM": COPDEMHandler,
        "TERRAIN": COPDEMHandler,
        # S2GLC collections
        "S2GLC": S2GLCHandler,
        "SENTINEL-2-GLOBAL-LAND-COVER": S2GLCHandler,
        "SENTINEL-2-LAND-COVER": S2GLCHandler,
        "GLOBAL-LAND-COVER": S2GLCHandler,
        "LAND-COVER-10M": S2GLCHandler,
        "S2-LAND-COVER": S2GLCHandler,
    }

    # Handle variations in collection naming
    # Check original ID first (for lowercase ccm collections)
    if collection_id in collection_handlers:
        handler_class = collection_handlers[collection_id]
    else:
        normalized_id = collection_id.upper().replace("_", "-")
        
        if normalized_id not in collection_handlers:
            # Try to infer from prefix - default to Sentinel-2 and generic Landsat
            if normalized_id.startswith("SENTINEL"):
                handler_class = (
                    Sentinel2Handler  # Default to Sentinel-2 for unknown Sentinel missions
                )
            elif normalized_id.startswith("LANDSAT"):
                handler_class = LandsatHandler
            elif (
                normalized_id.startswith("CCM") 
                or collection_id.startswith("ccm")
                or "contributing" in collection_id.lower()
                or "vhr" in collection_id.lower()
                or "ccm" in collection_id.lower()
            ):
                handler_class = CCMHandler
            elif normalized_id.startswith("CLMS"):
                handler_class = CLMSHandler
            elif normalized_id.startswith(
                ("COP-DEM", "COPERNICUS-DEM", "DEM", "ELEVATION")
            ):
                handler_class = COPDEMHandler
            elif normalized_id.startswith(("S2GLC", "LAND-COVER", "GLOBAL-LAND")):
                handler_class = S2GLCHandler
            else:
                raise ValueError(f"Unsupported collection: {collection_id}")
        else:
            handler_class = collection_handlers[normalized_id]

    # Initialize handler with collection_id for CCM collections
    if handler_class == CCMHandler:
        # Apply collection mapping for legacy collections
        from cdse_download.collections.services_mappings import CCM_MAPPINGS
        mapped_collection = CCM_MAPPINGS.get(collection_id, collection_id)
        
        # If no mapping found, check if it's a case variation of a valid CCM collection
        if mapped_collection == collection_id:
            lower_id = collection_id.lower()
            if lower_id in ["ccm-optical", "ccm-sar", "ccm-dem"]:
                mapped_collection = lower_id
            elif any(lower_id.startswith(prefix) for prefix in ["ccm-", "vhr", "contributing"]) or "ccm" in lower_id:
                # Default unknown CCM variants to ccm-optical
                mapped_collection = "ccm-optical"
        
        return handler_class(collection_id=mapped_collection, auth=auth)
    
    return handler_class(auth=auth)


def search_by_area_and_time(
    collection_id: str,
    bbox: BoundingBox | None = None,
    geopackage_path: str | Path | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    temporal_extent: TemporalExtent | None = None,
    product_types: list[str] | None = None,
    processing_levels: list[str] | None = None,
    platforms: list[str] | None = None,
    instruments: list[str] | None = None,
    cloud_cover: tuple[float, float] | None = None,
    limit: int | None = None,
    auth: CDSEAuth | None = None,
    **kwargs: Any,
) -> list[CDSEProduct]:
    """Search for data products by area of interest and time range.

    Args:
        collection_id: Collection identifier (e.g., 'SENTINEL-2', 'LANDSAT-8')
        bbox: Spatial bounding box filter (ignored if geopackage_path provided)
        geopackage_path: Path to geopackage file for spatial bounds (takes precedence over bbox)
        start_date: Start date for temporal filter
        end_date: End date for temporal filter
        temporal_extent: Temporal extent filter (takes precedence over start/end dates)
        product_types: List of product types to include
        processing_levels: List of processing levels to include
        platforms: List of platforms to include
        instruments: List of instruments to include
        cloud_cover: Cloud cover percentage range (min, max)
        limit: Maximum number of products to return
        auth: CDSEAuth instance for authentication
        **kwargs: Additional collection-specific filters

    Returns:
        List of matching products

    Raises:
        ValueError: If invalid parameters are provided
        CDSEError: If search fails
    """
    # Get collection handler
    handler = get_collection_handler(collection_id, auth)

    # Determine spatial filter
    search_bbox = bbox
    if geopackage_path:
        search_bbox = BoundingBox.from_geopackage(str(geopackage_path))
        logger.info(f"Using spatial filter from geopackage: {search_bbox}")

    # Determine temporal filter
    search_temporal = temporal_extent
    if not search_temporal and (start_date or end_date):
        if not start_date or not end_date:
            raise ValueError("Both start_date and end_date must be provided")
        search_temporal = TemporalExtent(start=start_date, end=end_date)

    # Perform search
    return handler.search_products_sync(
        bbox=search_bbox,
        temporal_extent=search_temporal,
        product_types=product_types,
        processing_levels=processing_levels,
        platforms=platforms,
        instruments=instruments,
        cloud_cover=cloud_cover,
        limit=limit,
        **kwargs,
    )


def search_by_area_and_time_odata(
    collection_id: str,
    bbox: BoundingBox | None = None,
    geopackage_path: str | Path | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    temporal_extent: TemporalExtent | None = None,
    product_types: list[str] | None = None,
    processing_levels: list[str] | None = None,
    platforms: list[str] | None = None,
    instruments: list[str] | None = None,
    cloud_cover: tuple[float, float] | None = None,
    limit: int | None = None,
    auth: CDSEAuth | None = None,
    **kwargs: Any,
) -> list[CDSEProduct]:
    """Search for data products by area of interest and time range using OData API.
    
    This function provides direct access to the CDSE OData API for collections that
    may not be available via STAC API yet, particularly useful for VHR data and
    CCM (Contributing Missions) collections.
    
    Note: The CDSE OData API has limitations with complex filtering. This implementation
    focuses on spatial filtering which tends to be more reliable, with post-processing
    applied to filter by collection and other criteria.

    Args:
        collection_id: Collection identifier (e.g., 'ccm-optical', 'VHR_IMAGE_2024')
        bbox: Spatial bounding box filter (ignored if geopackage_path provided)
        geopackage_path: Path to geopackage file for spatial bounds (takes precedence over bbox)
        start_date: Start date for temporal filter
        end_date: End date for temporal filter
        temporal_extent: Temporal extent filter (takes precedence over start/end dates)
        product_types: List of product types to include
        processing_levels: List of processing levels to include
        platforms: List of platforms to include
        instruments: List of instruments to include
        cloud_cover: Cloud cover percentage range (min, max) - not applicable for all collections
        limit: Maximum number of products to return
        auth: CDSEAuth instance for authentication
        **kwargs: Additional collection-specific filters

    Returns:
        List of matching products

    Raises:
        ValueError: If invalid parameters are provided
        CDSEError: If search fails
    """
    # Clear any previous count estimate
    _set_estimated_count(None)
    
    # Initialize OData client
    odata_client = CDSEODataClient(auth=auth)
    
    # Determine spatial filter
    search_bbox = bbox
    if geopackage_path:
        search_bbox = BoundingBox.from_geopackage(str(geopackage_path))
        logger.info(f"Using spatial filter from geopackage: {search_bbox}")

    # Determine temporal filter
    search_temporal = temporal_extent
    if not search_temporal and (start_date or end_date):
        if not start_date or not end_date:
            raise ValueError("Both start_date and end_date must be provided")
        search_temporal = TemporalExtent(start=start_date, end=end_date)

    # For temporal filtering, be more permissive with CCM/VHR collections
    # CCM products have issues with temporal filtering in OData API
    is_ccm_collection = (
        collection_id.startswith(("ccm-", "VHR_IMAGE", "HR_IMAGE", "MR_IMAGE", "DEM_VHR")) or
        "ccm" in collection_id.lower() or
        collection_id in ["COP-DEM_EEA-10-DGED"]  # Handle legacy COP-DEM mapped to CCM
    )

    # Build OData filter - be more permissive for VHR/CCM products
    odata_filter = None
    
    # Apply spatial filter if provided - try a simpler approach for CCM/VHR
    if search_bbox:
        try:
            odata_filter = ODataFilter().bbox(search_bbox)
            logger.info(f"Applied spatial filter: {search_bbox}")
        except Exception as e:
            logger.error(f"Failed to create spatial filter: {e}")
            raise ValueError(f"Invalid spatial filter: {e}") from e
    
    if search_temporal:
        try:
            temporal_filter = ODataFilter().date_range("ContentDate/Start", search_temporal.start, search_temporal.end)
            if odata_filter:
                odata_filter = odata_filter.and_(temporal_filter)
            else:
                odata_filter = temporal_filter
            logger.info(f"Applied temporal filter: {search_temporal.start} to {search_temporal.end}")
        except Exception as e:
            logger.error(f"Failed to create temporal filter: {e}")
            raise ValueError(f"Invalid temporal filter: {e}") from e

    # Build query
    query = ODataQuery()
    if odata_filter:
        query.with_filter(odata_filter)
    
    # For CCM collections, disable name-based filtering for now as it causes timeouts
    # We'll rely on post-processing to find VHR products
    if is_ccm_collection and collection_id == "ccm-optical":
        logger.info("CCM optical collection: will use post-processing to identify VHR products")
    
    # Apply limit - for CCM collections we need to use pagination since temporal filtering doesn't work
    if is_ccm_collection:
        # For CCM collections, use max API limit and implement pagination
        search_limit = 1000  # Max allowed by API
        logger.info(f"Using maximum API search limit for CCM collection: {search_limit}")
    else:
        search_limit = min(limit * 10 if limit else 1000, 1000)  # Max reasonable limit
    
    query.with_top(search_limit)
    
    # Add ordering for consistent results
    query.with_orderby("OriginDate desc")
    
    logger.info(f"Searching collection: {collection_id} using OData API")
    if odata_filter:
        logger.debug(f"OData filter: {odata_filter.expression}")

    # Perform search with pagination for CCM collections
    try:
        all_products = []
        
        if is_ccm_collection:
            # CCM products require specific name-based queries with optional filters
            # Use platform-specific search patterns enhanced with spatial/temporal filters
            if search_bbox or search_temporal:
                logger.info("Using platform-specific OData queries with filters for CCM product discovery")
            else:
                logger.info("Using platform-specific OData queries for CCM product discovery")

            # Define CCM/VHR platform search patterns
            ccm_search_patterns = []
            if is_ccm_collection:
                # Check collection type for specific patterns
                is_dem_collection = collection_id.lower() == "ccm-dem" or "dem" in collection_id.lower()
                is_sar_collection = collection_id.lower() == "ccm-sar" or "sar" in collection_id.lower()

                if is_dem_collection:
                    # Define DEM-specific search patterns
                    all_patterns = [
                        "DEM",        # Digital Elevation Model
                        "DTM",        # Digital Terrain Model
                        "DSM",        # Digital Surface Model
                        "ELEVATION",  # Elevation data
                        "ASTER",      # ASTER GDEM
                        "SRTM",       # Shuttle Radar Topography Mission
                        "ALOS",       # ALOS PALSAR
                        "TANDEM",     # TanDEM-X
                    ]
                    logger.info("Using DEM-specific search patterns for CCM-DEM collection")
                elif is_sar_collection:
                    # Define SAR-specific search patterns for sea ice monitoring
                    all_patterns = [
                        # SAR Platforms
                        "RADARSAT",   # RADARSAT-1/2
                        "RS1", "RS2",  # RADARSAT-1/2 abbreviations
                        "CSK",        # COSMO-SkyMed
                        "COSMO",      # COSMO-SkyMed
                        "TSX",        # TerraSAR-X
                        "TDX",        # TanDEM-X
                        "TERRASAR",   # TerraSAR-X
                        "TANDEM",     # TanDEM-X
                        "ICEYE",      # ICEYE constellation
                        "PAZ",        # PAZ SAR satellite
                        "CAPELLA",    # Capella Space
                        "EROS",       # EROS SAR
                        "ERS",        # ERS-1/2
                        "ENVISAT",    # ENVISAT ASAR
                        "ASAR",       # ENVISAT ASAR
                        # Sea ice specific patterns
                        "SEA_ICE",    # Sea ice products
                        "ICE",        # Ice monitoring
                        "ARCTIC",     # Arctic monitoring
                        "ANTARCTIC",  # Antarctic monitoring
                        "BALTIC",     # Baltic Sea ice
                        "SEAICE",     # Alternative sea ice naming
                        # SAR data type patterns
                        "SAR",        # General SAR
                        "RADAR",      # Radar data
                        "C_BAND",     # C-band SAR
                        "X_BAND",     # X-band SAR
                        "L_BAND",     # L-band SAR
                    ]
                    logger.info("Using SAR-specific search patterns for CCM-SAR collection (sea ice monitoring)")
                else:
                    # Define all available platform patterns for CCM optical collection
                    all_patterns = [
                        "PN04",  # Pleiades-Neo 4
                        "PNE",   # Pleiades-Neo
                        "PHR",   # Pleiades HR
                        "PLA",   # Pleiades alternative
                        "WV01", "WV02", "WV03", "WV04",  # WorldView
                        "GE01",  # GeoEye-1
                        "QB02",  # QuickBird
                        "IK01",  # IKONOS
                        "SPOT6", "SPOT7",  # SPOT
                        "KS2", "KS3", "KS3A",  # KOMPSAT
                        "SV1", "TS1",  # SuperView, TripleSat (SkySat disabled due to timeouts)
                    ]
                
                # Filter patterns based on requested platforms
                if platforms:
                    if is_dem_collection:
                        # Map DEM platform names to their corresponding patterns
                        platform_pattern_map = {
                            "aster": ["ASTER"],
                            "srtm": ["SRTM"],
                            "alos": ["ALOS"],
                            "tandem": ["TANDEM"],
                            "dem": ["DEM"],
                            "dtm": ["DTM"],
                            "dsm": ["DSM"],
                            "elevation": ["ELEVATION"],
                        }
                    elif is_sar_collection:
                        # Map SAR platform names to their corresponding patterns
                        platform_pattern_map = {
                            "radarsat": ["RADARSAT", "RS1", "RS2"],
                            "radarsat-1": ["RS1", "RADARSAT"],
                            "radarsat-2": ["RS2", "RADARSAT"],
                            "cosmo": ["CSK", "COSMO"],
                            "cosmo-skymed": ["CSK", "COSMO"],
                            "terrasar": ["TSX", "TERRASAR"],
                            "terrasar-x": ["TSX", "TERRASAR"],
                            "tandem": ["TDX", "TANDEM"],
                            "tandem-x": ["TDX", "TANDEM"],
                            "iceye": ["ICEYE"],
                            "paz": ["PAZ"],
                            "capella": ["CAPELLA"],
                            "ers": ["ERS"],
                            "envisat": ["ENVISAT", "ASAR"],
                            "asar": ["ASAR", "ENVISAT"],
                            "sar": ["SAR", "RADAR"],
                            "radar": ["RADAR", "SAR"],
                            "sea-ice": ["SEA_ICE", "ICE", "SEAICE"],
                            "ice": ["ICE", "SEA_ICE", "SEAICE"],
                            "arctic": ["ARCTIC"],
                            "antarctic": ["ANTARCTIC"],
                            "baltic": ["BALTIC"],
                        }
                    else:
                        # Map platform names to their corresponding patterns for optical
                        platform_pattern_map = {
                            "pleiades-neo": ["PN04", "PNE"],
                            "pleiades": ["PHR", "PLA"],
                            "worldview": ["WV01", "WV02", "WV03", "WV04"],
                            "geoeye": ["GE01"],
                            "quickbird": ["QB02"],
                            "ikonos": ["IK01"],
                            "spot": ["SPOT6", "SPOT7"],
                            "kompsat": ["KS2", "KS3", "KS3A"],
                            "superview": ["SV1"],
                            "triplesat": ["TS1"],
                            # "skysat": ["SK"],  # Disabled due to timeouts
                        }
                    
                    # Build pattern list based on requested platforms
                    ccm_search_patterns = []
                    invalid_platforms = []
                    for platform in platforms:
                        platform_lower = platform.lower()
                        if platform_lower in platform_pattern_map:
                            ccm_search_patterns.extend(platform_pattern_map[platform_lower])
                        else:
                            # Check if the platform is actually a pattern itself
                            if platform.upper() in all_patterns:
                                ccm_search_patterns.append(platform.upper())
                            else:
                                invalid_platforms.append(platform)

                    # Terminate immediately if any invalid platforms are found
                    if invalid_platforms:
                        available_platforms = list(platform_pattern_map.keys())
                        available_patterns = sorted(all_patterns)
                        if is_dem_collection:
                            collection_type = "CCM DEM"
                        elif is_sar_collection:
                            collection_type = "CCM SAR"
                        else:
                            collection_type = "CCM optical"
                        raise ValueError(
                            f"Invalid platform(s) for {collection_type} collection: {invalid_platforms}. "
                            f"Available platforms: {available_platforms}. "
                            f"Available patterns: {available_patterns}"
                        )

                    if ccm_search_patterns:
                        # Remove duplicates while preserving order
                        ccm_search_patterns = list(dict.fromkeys(ccm_search_patterns))
                        if is_dem_collection:
                            collection_type = "CCM DEM"
                        elif is_sar_collection:
                            collection_type = "CCM SAR"
                        else:
                            collection_type = "CCM optical"
                        logger.info(f"Filtering {collection_type} search to platforms: {platforms} (patterns: {ccm_search_patterns})")
                else:
                    # No platform filter specified, search all known platforms
                    ccm_search_patterns = all_patterns
                    if is_dem_collection:
                        collection_type = "CCM DEM"
                    elif is_sar_collection:
                        collection_type = "CCM SAR"
                    else:
                        collection_type = "CCM optical"
                    logger.info(f"No platform filter specified, searching all known {collection_type} platforms")
            
            all_products = []
            seen_product_ids = set()  # Track IDs to prevent duplicates from overlapping patterns
            
            # Search for each platform pattern with pagination
            # We'll use the first successful search to get total count information
            total_count_from_search = None
            
            # Import tqdm for progress bar
            from tqdm import tqdm
            
            # Show progress bar when searching multiple platforms
            with tqdm(ccm_search_patterns, desc="Searching platforms", leave=False) as pbar:
                for pattern in pbar:
                    try:
                        logger.debug(f"Searching for CCM products with pattern: {pattern}")
                        
                        # Create query for this platform
                        pattern_query = ODataQuery()
                        
                        # Use name-based filter since that works for CCM products
                        name_filter = ODataFilter(expression=f"contains(Name,'{pattern}')")
                        
                        # Combine with spatial/temporal filters if they exist
                        combined_filter = name_filter
                        if odata_filter:
                            combined_filter = odata_filter.and_(name_filter)
                        
                        pattern_query.with_filter(combined_filter)
                        pattern_query.with_orderby("OriginDate desc")
                        
                        # Update progress bar with current pattern
                        pbar.set_description(f"Searching {pattern}")
                        
                        # For first pattern only, get count estimate to show total available
                        if total_count_from_search is None:
                            try:
                                count_query = ODataQuery()
                                count_query.with_filter(combined_filter)  # Use combined filter (name + spatial + temporal)
                                count_query.with_count(True)
                                count_query.with_top(0)  # Only get count, no products
                                
                                count_response = odata_client.search_products_sync(count_query)
                                if hasattr(count_response, 'total_count') and count_response.total_count:
                                    total_count_from_search = count_response.total_count
                                    _set_estimated_count(total_count_from_search)  # Store for later use
                                    logger.info(f"Estimated {total_count_from_search} products match pattern '{pattern}' (first pattern check)")
                            except Exception as e:
                                logger.debug(f"Could not get count estimate for {pattern}: {e}")
                        
                        # Execute search with pagination
                        # For DEM collections, limit pages to prevent timeouts due to large global datasets
                        if is_dem_collection:
                            max_pages_for_pattern = 5  # Limit DEM searches to 500 products per pattern
                            logger.debug(f"Using limited pagination for DEM pattern {pattern}: max 5 pages (500 products)")
                        else:
                            max_pages_for_pattern = None  # Get all pages for non-DEM patterns

                        pattern_products = odata_client.search_products_paged_sync(
                            pattern_query,
                            page_size=100,
                            max_pages=max_pages_for_pattern
                        )
                        
                        if pattern_products:
                            # Deduplicate products based on ID
                            new_products = []
                            for product in pattern_products:
                                if product.id not in seen_product_ids:
                                    seen_product_ids.add(product.id)
                                    new_products.append(product)
                            
                            logger.debug(f"Found {len(pattern_products)} products for pattern {pattern}, {len(new_products)} unique")
                            all_products.extend(new_products)
                            pbar.set_description(f"Found {len(new_products)} in {pattern} ({len(all_products)} total)")
                        else:
                            logger.debug(f"Pattern {pattern} returned no products")
                            pbar.set_description(f"No results for {pattern}")

                        # Early termination if we have enough products for the requested limit
                        if limit and len(all_products) >= limit:
                            logger.info(f"Early termination: found {len(all_products)} products, limit is {limit}")
                            break

                    except Exception as e:
                        logger.debug(f"Pattern search failed for {pattern}: {e}")
                        pbar.set_description(f"Error searching {pattern}")
                        continue
            
            # Apply user limit AFTER searching all platforms
            if limit and len(all_products) > limit:
                logger.info(f"Applying user limit: showing {limit} of {len(all_products)} total products found")
                all_products = all_products[:limit]
            
            if total_count_from_search:
                logger.info(f"CCM platform-specific search: retrieved {len(all_products)}, estimated total matching: {total_count_from_search} (from first pattern)")
            else:
                logger.info(f"CCM platform-specific search found {len(all_products)} products")
            
        else:
            # For non-CCM collections or CCM with spatial/temporal filters, use single filtered query
            if is_ccm_collection:
                logger.info("Using filtered OData search for CCM collection with spatial/temporal constraints")
            response = odata_client.search_products_sync(query)
            all_products = response.products
        
        logger.info(f"Retrieved {len(all_products)} products from OData API, now filtering")
        
        # Post-process filter results based on collection and other criteria
        filtered_products = []
        
        for product in all_products:
            # Get s3Path from properties for collection filtering
            s3path = getattr(product, 'properties', {}).get('s3Path', '')
            product_name = product.title or ''
            
            # Collection filtering - be more permissive for VHR discovery
            collection_match = False
            if collection_id == "ccm-optical":
                # Look for VHR optical products with broader patterns
                collection_match = (
                    '/CCM/VHR_IMAGE_' in s3path or
                    '/CCM/HR_IMAGE_' in s3path or
                    '/CCM/MR_IMAGE_' in s3path or
                    _is_vhr_product(product_name, s3path) or
                    _is_pleiades_product(product_name, s3path) or
                    # Broad VHR platform prefixes
                    (product_name and any(product_name.startswith(prefix) for prefix in [
                        'PN04_', 'PNE_', 'PHR_', 'PLA_',  # Pleiades variants
                        'WV01_', 'WV02_', 'WV03_', 'WV04_', 'WV10_', 'WV11_',  # WorldView
                        'GE01_', 'QB02_', 'IK01_',  # GeoEye, QuickBird, IKONOS
                        'SPOT6_', 'SPOT7_',  # SPOT
                        'KS2_', 'KS3_', 'KS3A_',  # KOMPSAT
                        'SV1_', 'TS1_',  # SuperView, TripleSat (SkySat disabled due to timeouts)
                    ]))
                )
            elif collection_id == "ccm-sar":
                # Look for SAR products with comprehensive SAR and sea ice patterns
                collection_match = (
                    '/CCM/' in s3path and (
                        # Check for SAR platform indicators in S3 path
                        any(sar_indicator in s3path.upper() for sar_indicator in [
                            'SAR', 'RADAR', 'TSX', 'CSK', 'ICEYE', 'RADARSAT', 'COSMO',
                            'TERRASAR', 'TANDEM', 'PAZ', 'CAPELLA', 'ERS', 'ENVISAT', 'ASAR'
                        ]) or
                        # Check for sea ice monitoring indicators
                        any(ice_indicator in s3path.upper() for ice_indicator in [
                            'SEA_ICE', 'SEAICE', 'ICE', 'ARCTIC', 'ANTARCTIC', 'BALTIC'
                        ])
                    ) or
                    # Check for SAR patterns in product name
                    (product_name and any(sar_pattern in product_name.upper() for sar_pattern in [
                        'RADARSAT', 'RS1_', 'RS2_', 'CSK_', 'COSMO_', 'TSX_', 'TDX_',
                        'TERRASAR', 'TANDEM', 'ICEYE_', 'PAZ_', 'CAPELLA_', 'ERS_',
                        'ENVISAT', 'ASAR_', 'SAR_', 'RADAR_', 'SEA_ICE', 'SEAICE',
                        '_ICE_', 'ARCTIC_', 'ANTARCTIC_', 'BALTIC_'
                    ]))
                )
            elif collection_id == "ccm-dem" or (collection_id.startswith("ccm") and "dem" in collection_id.lower()):
                collection_match = ('/CCM/' in s3path and any(dem_indicator in s3path.upper()
                                   for dem_indicator in ['DEM', 'DTM', 'DSM', 'ELEVATION', 'ASTER', 'SRTM', 'ALOS', 'TANDEM']) or
                                  (product_name and any(dem_pattern in product_name.upper()
                                   for dem_pattern in ['DEM', 'DTM', 'DSM', 'ELEVATION', 'ASTER', 'SRTM', 'ALOS', 'TANDEM'])))
            elif collection_id.startswith("VHR_IMAGE"):
                # More flexible VHR collection matching
                collection_match = (
                    f'/CCM/{collection_id}/' in s3path or
                    '/CCM/VHR_IMAGE_' in s3path or
                    _is_vhr_product(product_name, s3path)
                )
            else:
                # For non-CCM collections, use proper collection-specific filtering
                collection_match = _matches_collection(product, collection_id, s3path, product_name)
                
            if not collection_match:
                continue
                
            # Additional temporal filtering based on ContentDate or product name acquisition date
            if search_temporal:
                temporal_match = False
                
                # First try ContentDate (works for some products)
                content_date = getattr(product, 'properties', {}).get('contentDate', {})
                if content_date and isinstance(content_date, dict):
                    start_str = content_date.get('start')
                    if start_str:
                        try:
                            product_start = datetime.fromisoformat(start_str.replace('Z', '+00:00'))
                            # Check if product sensing time overlaps with search period
                            if (search_temporal.start <= product_start.replace(tzinfo=None) <= search_temporal.end):
                                temporal_match = True
                        except (ValueError, TypeError):
                            pass
                
                # For CCM products, also try parsing acquisition date from product name
                if not temporal_match and is_ccm_collection:
                    acquisition_date = _extract_acquisition_date_from_product_name(product_name)
                    if acquisition_date:
                        if search_temporal.start <= acquisition_date <= search_temporal.end:
                            temporal_match = True
                            logger.debug(f"CCM product {product_name} temporal match via product name: {acquisition_date}")
                        else:
                            logger.debug(f"CCM product {product_name} acquisition date {acquisition_date} outside search range {search_temporal.start} to {search_temporal.end}")
                    else:
                        # If we can't extract date, be more lenient for VHR products
                        if _is_vhr_product(product_name, s3path) or _is_pleiades_product(product_name, s3path):
                            logger.debug(f"VHR/Pleiades product {product_name} - allowing despite missing temporal info")
                            temporal_match = True
                
                # Skip if no temporal match found (but be more lenient for VHR)
                if search_temporal and not temporal_match:
                    # For VHR products, be more permissive with temporal matching
                    if not (_is_vhr_product(product_name, s3path) or _is_pleiades_product(product_name, s3path)):
                        continue
                    else:
                        logger.debug(f"Allowing VHR product {product_name} despite temporal match failure")
            
            # Apply spatial filtering if it was done client-side (fallback for pattern-based CCM search)
            if search_bbox and is_ccm_collection and not odata_filter:
                # Check if product has geometry that intersects with search bbox
                spatial_match = False
                
                # Try to get geometry from product
                geometry = getattr(product, 'geometry', None)
                if geometry and isinstance(geometry, dict):
                    try:
                        # Implement proper bounding box intersection check
                        spatial_match = _check_geometry_intersects_bbox(geometry, search_bbox)
                        if spatial_match:
                            logger.debug(f"Product {product_name} intersects with search bbox")
                        else:
                            logger.debug(f"Product {product_name} does not intersect with search bbox")
                    except (ValueError, Exception) as e:
                        logger.warning(f"Geometry check failed for {product_name}: {e}")
                        # Skip this product since geometry validation failed
                        continue
                else:
                    # No geometry available - skip this product for spatial queries
                    logger.debug(f"Product {product_name} has no geometry, skipping for spatial filtering")
                    continue
                
                if not spatial_match:
                    logger.debug(f"Product {product_name} filtered out by spatial criteria")
                    continue

            # Apply other filters (product_types, platforms, etc.)
            # Note: These fields may be empty for VHR products, so be lenient
            if product_types and product.product_type and product.product_type not in product_types:
                # For VHR products, be more permissive with product types
                if not (_is_vhr_product(product_name, s3path) or _is_pleiades_product(product_name, s3path)):
                    continue
                    
            if platforms and product.platform and product.platform not in platforms:
                # For VHR products, be more permissive with platform matching
                if not (_is_vhr_product(product_name, s3path) or _is_pleiades_product(product_name, s3path)):
                    continue
                
            # Add to filtered results
            filtered_products.append(product)
            
            # Apply limit
            if limit and len(filtered_products) >= limit:
                break
                
        logger.info(f"Found {len(filtered_products)} products matching collection: {collection_id}")
        
        # Provide guidance for CCM collections when no products are found
        if is_ccm_collection and len(filtered_products) == 0:
            logger.warning(f"No {collection_id} products found with current search criteria")
            logger.info("Try using broader spatial/temporal criteria or STAC API (--api stac)")
            logger.info("VHR/CCM products may have limited availability in your geographic area")
        
        return filtered_products
        
    except Exception as e:
        logger.error(f"OData search failed for collection {collection_id}: {e}")
        raise


def search_and_save_to_geopackage(
    collection_id: str,
    output_path: str | Path,
    bbox: BoundingBox | None = None,
    geopackage_path: str | Path | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    temporal_extent: TemporalExtent | None = None,
    product_types: list[str] | None = None,
    processing_levels: list[str] | None = None,
    platforms: list[str] | None = None,
    instruments: list[str] | None = None,
    cloud_cover: tuple[float, float] | None = None,
    limit: int | None = None,
    layer_name: str = "search_results",
    auth: CDSEAuth | None = None,
    **kwargs: Any,
) -> tuple[list[CDSEProduct], Path]:
    """Search for data products and save results to geopackage.

    Args:
        collection_id: Collection identifier (e.g., 'SENTINEL-2', 'LANDSAT-8')
        output_path: Path for output geopackage file
        bbox: Spatial bounding box filter (ignored if geopackage_path provided)
        geopackage_path: Path to geopackage file for spatial bounds (takes precedence over bbox)
        start_date: Start date for temporal filter
        end_date: End date for temporal filter
        temporal_extent: Temporal extent filter (takes precedence over start/end dates)
        product_types: List of product types to include
        processing_levels: List of processing levels to include
        platforms: List of platforms to include
        instruments: List of instruments to include
        cloud_cover: Cloud cover percentage range (min, max)
        limit: Maximum number of products to return
        layer_name: Name of the layer in the output geopackage
        auth: CDSEAuth instance for authentication
        **kwargs: Additional collection-specific filters

    Returns:
        Tuple of (list of products, path to saved geopackage)

    Raises:
        ValueError: If invalid parameters are provided
        CDSEError: If search fails
    """
    # Search for products
    products = search_by_area_and_time(
        collection_id=collection_id,
        bbox=bbox,
        geopackage_path=geopackage_path,
        start_date=start_date,
        end_date=end_date,
        temporal_extent=temporal_extent,
        product_types=product_types,
        processing_levels=processing_levels,
        platforms=platforms,
        instruments=instruments,
        cloud_cover=cloud_cover,
        limit=limit,
        auth=auth,
        **kwargs,
    )

    # Save results to geopackage
    saved_path = save_search_results_to_geopackage(
        products=products,
        output_path=output_path,
        layer_name=layer_name,
    )

    logger.info(f"Search completed: {len(products)} products saved to {saved_path}")
    return products, saved_path


def search_multiple_collections(
    collection_ids: list[str],
    bbox: BoundingBox | None = None,
    geopackage_path: str | Path | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    temporal_extent: TemporalExtent | None = None,
    limit_per_collection: int | None = None,
    auth: CDSEAuth | None = None,
    **kwargs: Any,
) -> dict[str, list[CDSEProduct]]:
    """Search multiple collections with the same spatial and temporal filters.

    Args:
        collection_ids: List of collection identifiers
        bbox: Spatial bounding box filter (ignored if geopackage_path provided)
        geopackage_path: Path to geopackage file for spatial bounds
        start_date: Start date for temporal filter
        end_date: End date for temporal filter
        temporal_extent: Temporal extent filter (takes precedence over start/end dates)
        limit_per_collection: Maximum number of products per collection
        auth: CDSEAuth instance for authentication
        **kwargs: Additional collection-specific filters

    Returns:
        Dictionary mapping collection IDs to lists of products

    Raises:
        ValueError: If invalid parameters are provided
        CDSEError: If search fails
    """
    results = {}

    for collection_id in collection_ids:
        try:
            products = search_by_area_and_time(
                collection_id=collection_id,
                bbox=bbox,
                geopackage_path=geopackage_path,
                start_date=start_date,
                end_date=end_date,
                temporal_extent=temporal_extent,
                limit=limit_per_collection,
                auth=auth,
                **kwargs,
            )
            results[collection_id] = products
            logger.info(f"Found {len(products)} products for {collection_id}")
        except Exception as e:
            logger.error(f"Search failed for collection {collection_id}: {e}")
            results[collection_id] = []

    return results


def save_multiple_collections_to_geopackage(
    collection_results: dict[str, list[CDSEProduct]],
    output_path: str | Path,
    separate_layers: bool = True,
) -> Path:
    """Save results from multiple collections to geopackage.

    Args:
        collection_results: Dictionary mapping collection IDs to product lists
        output_path: Path for output geopackage file
        separate_layers: If True, create separate layer per collection

    Returns:
        Path to saved geopackage file

    Raises:
        ValueError: If no products provided
        Exception: For file writing errors
    """
    output_path = Path(output_path)

    if separate_layers:
        # Save each collection to a separate layer
        for collection_id, products in collection_results.items():
            if products:
                layer_name = f"{collection_id.lower().replace('-', '_')}_results"
                save_search_results_to_geopackage(
                    products=products,
                    output_path=output_path,
                    layer_name=layer_name,
                )
                logger.info(
                    f"Saved {len(products)} {collection_id} products to layer {layer_name}"
                )
    else:
        # Combine all products into a single layer
        all_products = []
        for products in collection_results.values():
            all_products.extend(products)

        if not all_products:
            raise ValueError("No products to save")

        save_search_results_to_geopackage(
            products=all_products,
            output_path=output_path,
            layer_name="all_collections_results",
        )
        logger.info(f"Saved {len(all_products)} products from all collections")

    return output_path
