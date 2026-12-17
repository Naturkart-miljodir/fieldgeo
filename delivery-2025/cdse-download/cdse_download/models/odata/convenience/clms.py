"""CLMS-specific OData convenience functions.

This module provides convenience functions for creating OData queries specifically
for CLMS (Copernicus Land Monitoring Service) products.
"""

from cdse_download.models.odata.filters import ODataFilter
from cdse_download.models.odata.queries import ODataQuery
from cdse_download.models.odata.convenience.sentinel import create_basic_query
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


def create_clms_filter(
    data_category: str | None = None,
    product_type: str | None = None,
    coverage_type: str | None = None,
    spatial_resolution: str | None = None,
    frequency: str | None = None,
    version: str | None = None,
    temporal_extent: TemporalExtent | None = None,
    bbox: BoundingBox | None = None,
    has_doi: bool | None = None,
    has_wms: bool | None = None,
    online: bool = True,
) -> ODataFilter:
    """Create a filter for CLMS (Copernicus Land Monitoring Service) products.

    Args:
        data_category: CLMS data category (e.g., 'land_cover_land_use', 'bio_geophysical')
        product_type: CLMS product type (e.g., 'vegetation_indices', 'soil_moisture')
        coverage_type: Coverage type ('global', 'pan_european', 'local')
        spatial_resolution: Spatial resolution (e.g., '100m', '1km', '5km')
        frequency: Temporal frequency (e.g., 'daily', 'monthly', 'yearly')
        version: Product version (e.g., 'v1', 'v2', 'v3')
        temporal_extent: Temporal extent for filtering
        bbox: Bounding box for spatial filtering
        has_doi: Filter for products with DOI
        has_wms: Filter for products with WMS endpoint
        online: Whether to filter for online products

    Returns:
        OData filter for CLMS products
    """
    filter_obj = ODataFilter()

    if data_category:
        filter_obj = filter_obj.add_raw_expression(f"DataCategory eq '{data_category}'")

    if product_type:
        filter_obj = filter_obj.add_raw_expression(f"ProductType eq '{product_type}'")

    if coverage_type:
        filter_obj = filter_obj.add_raw_expression(f"CoverageType eq '{coverage_type}'")

    if spatial_resolution:
        filter_obj = filter_obj.add_raw_expression(
            f"SpatialResolution eq '{spatial_resolution}'"
        )

    if frequency:
        filter_obj = filter_obj.add_raw_expression(f"Frequency eq '{frequency}'")

    if version:
        filter_obj = filter_obj.add_raw_expression(f"Version eq '{version}'")

    if temporal_extent:
        filter_obj = filter_obj.temporal(temporal_extent)

    if bbox:
        filter_obj = filter_obj.bbox(bbox)

    if has_doi is not None:
        doi_condition = "DOI ne null" if has_doi else "DOI eq null"
        filter_obj = filter_obj.add_raw_expression(doi_condition)

    if has_wms is not None:
        wms_condition = "WMSEndpoint ne null" if has_wms else "WMSEndpoint eq null"
        filter_obj = filter_obj.add_raw_expression(wms_condition)

    if online:
        filter_obj = filter_obj.online(True)

    return filter_obj


def create_clms_land_cover_query(
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
    resolution: str | None = None,
    top: int | None = None,
    skip: int | None = None,
) -> ODataQuery:
    """Create OData query for CLMS land cover products.

    Args:
        bbox: Spatial bounding box
        temporal_extent: Temporal extent
        resolution: Spatial resolution filter
        top: Maximum number of results
        skip: Number of results to skip

    Returns:
        OData query for CLMS land cover products
    """
    filter_obj = create_clms_filter(
        data_category="land_cover_land_use",
        spatial_resolution=resolution,
        temporal_extent=temporal_extent,
        bbox=bbox,
    )

    return create_basic_query(
        filter_obj=filter_obj,
        top=top,
        skip=skip,
        order_by="OriginDate desc",
        include_count=True,
    )


def create_clms_vegetation_query(
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
    frequency: str | None = None,
    top: int | None = None,
    skip: int | None = None,
) -> ODataQuery:
    """Create OData query for CLMS vegetation products.

    Args:
        bbox: Spatial bounding box
        temporal_extent: Temporal extent
        frequency: Temporal frequency filter
        top: Maximum number of results
        skip: Number of results to skip

    Returns:
        OData query for CLMS vegetation products
    """
    filter_obj = create_clms_filter(
        data_category="bio_geophysical",
        frequency=frequency,
        temporal_extent=temporal_extent,
        bbox=bbox,
    ).add_raw_expression(
        "(ProductType eq 'vegetation_indices' or ProductType eq 'phenology' or ProductType eq 'leaf_area_index' or ProductType eq 'fraction_vegetation_cover')"
    )

    return create_basic_query(
        filter_obj=filter_obj,
        top=top,
        skip=skip,
        order_by="OriginDate desc",
        include_count=True,
    )


def create_clms_snow_ice_query(
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
    product_type: str | None = None,
    top: int | None = None,
    skip: int | None = None,
) -> ODataQuery:
    """Create OData query for CLMS High Resolution Snow & Ice products.

    Args:
        bbox: Spatial bounding box
        temporal_extent: Temporal extent
        product_type: Specific snow/ice product type
        top: Maximum number of results
        skip: Number of results to skip

    Returns:
        OData query for CLMS snow & ice products
    """
    filter_obj = create_clms_filter(
        data_category="high_resolution_snow_ice",
        product_type=product_type,
        temporal_extent=temporal_extent,
        bbox=bbox,
    )

    return create_basic_query(
        filter_obj=filter_obj,
        top=top,
        skip=skip,
        order_by="OriginDate desc",
        include_count=True,
    )
