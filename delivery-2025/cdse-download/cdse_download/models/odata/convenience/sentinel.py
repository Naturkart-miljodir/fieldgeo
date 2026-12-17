"""Sentinel-specific OData convenience functions.

This module provides convenience functions for creating OData queries specifically
for Sentinel products, including basic and paged query builders.
"""

from cdse_download.models.odata.filters import ODataFilter
from cdse_download.models.odata.queries import ODataQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


def create_sentinel_filter(
    platform: str | None = None,
    instrument: str | None = None,
    product_type: str | None = None,
    processing_level: str | None = None,
    temporal_extent: TemporalExtent | None = None,
    bbox: BoundingBox | None = None,
    online: bool = True,
) -> ODataFilter:
    """Create a filter for Sentinel products.

    Args:
        platform: Platform name (e.g., 'SENTINEL-1', 'SENTINEL-2')
        instrument: Instrument name (e.g., 'SAR', 'MSI')
        product_type: Product type (e.g., 'GRD', 'SLC', 'L1C', 'L2A')
        processing_level: Processing level (e.g., 'L1', 'L2')
        temporal_extent: Temporal extent for filtering
        bbox: Bounding box for spatial filtering
        online: Whether to filter for online products

    Returns:
        OData filter for Sentinel products
    """
    filter_obj = ODataFilter()

    if platform:
        filter_obj = filter_obj.platform(platform)

    if instrument:
        filter_obj = filter_obj.instrument(instrument)

    if product_type:
        filter_obj = filter_obj.product_type(product_type)

    if processing_level:
        filter_obj = filter_obj.processing_level(processing_level)

    if temporal_extent:
        filter_obj = filter_obj.temporal(temporal_extent)

    if bbox:
        filter_obj = filter_obj.bbox(bbox)

    if online:
        filter_obj = filter_obj.online(True)

    return filter_obj


def create_basic_query(
    filter_obj: ODataFilter | None = None,
    top: int | None = None,
    skip: int | None = None,
    order_by: str | None = None,
    include_count: bool = False,
) -> ODataQuery:
    """Create a basic OData query.

    Args:
        filter_obj: Filter object
        top: Maximum number of results
        skip: Number of results to skip
        order_by: Field to order by
        include_count: Whether to include count

    Returns:
        OData query object
    """
    query = ODataQuery()

    if filter_obj:
        query = query.with_filter(filter_obj)

    if top is not None:
        query = query.with_top(top)

    if skip is not None:
        query = query.with_skip(skip)

    if order_by:
        query = query.with_orderby(order_by)

    if include_count:
        query = query.with_count(True)

    return query


def create_paged_query(
    filter_obj: ODataFilter | None = None,
    page_size: int = 100,
    page_number: int = 1,
    order_by: str | None = None,
) -> ODataQuery:
    """Create a paged OData query.

    Args:
        filter_obj: Filter object
        page_size: Number of results per page
        page_number: Page number (1-based)
        order_by: Field to order by

    Returns:
        OData query object for specified page
    """
    skip = (page_number - 1) * page_size

    query = ODataQuery()

    if filter_obj:
        query = query.with_filter(filter_obj)

    query = query.with_top(page_size)
    query = query.with_skip(skip)

    if order_by:
        query = query.with_orderby(order_by)

    return query
