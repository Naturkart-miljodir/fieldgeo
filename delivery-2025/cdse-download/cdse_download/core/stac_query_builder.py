"""STAC query building utilities.

This module provides utilities for building STAC API query parameters
and converting between different query formats.
"""

import json
from typing import Any

from cdse_download.models.stac import STACSearchQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class STACQueryBuilder:
    """Builder for constructing STAC API queries."""

    def __init__(self):
        """Initialize query builder."""
        self.query = STACSearchQuery()

    def with_collections(self, collections: list[str]) -> "STACQueryBuilder":
        """Add collections filter to query.

        Args:
            collections: List of collection IDs to search

        Returns:
            Self for method chaining
        """
        self.query.collections = collections
        return self

    def with_ids(self, ids: list[str]) -> "STACQueryBuilder":
        """Add item IDs filter to query.

        Args:
            ids: List of item IDs to search

        Returns:
            Self for method chaining
        """
        self.query.ids = ids
        return self

    def with_bbox(self, bbox: BoundingBox | list[float]) -> "STACQueryBuilder":
        """Add bounding box filter to query.

        Args:
            bbox: Bounding box as BoundingBox object or list of coordinates

        Returns:
            Self for method chaining
        """
        if isinstance(bbox, BoundingBox):
            self.query.bbox = bbox.to_list()
        else:
            self.query.bbox = bbox
        return self

    def with_geometry(self, geometry: dict[str, Any]) -> "STACQueryBuilder":
        """Add geometry intersection filter to query.

        Args:
            geometry: GeoJSON geometry object

        Returns:
            Self for method chaining
        """
        self.query.intersects = geometry
        return self

    def with_datetime(self, datetime_filter: str) -> "STACQueryBuilder":
        """Add datetime filter to query.

        Args:
            datetime_filter: Datetime filter string (ISO 8601)

        Returns:
            Self for method chaining
        """
        self.query.datetime = datetime_filter
        return self

    def with_temporal_extent(
        self, temporal_extent: TemporalExtent
    ) -> "STACQueryBuilder":
        """Add temporal extent filter to query.

        Args:
            temporal_extent: Temporal extent object

        Returns:
            Self for method chaining
        """
        datetime_filter = (
            f"{temporal_extent.start.isoformat()}/{temporal_extent.end.isoformat()}"
        )
        self.query.datetime = datetime_filter
        return self

    def with_start_datetime(self, start_datetime: str) -> "STACQueryBuilder":
        """Add start datetime filter to query.

        Args:
            start_datetime: Start datetime string (ISO 8601)

        Returns:
            Self for method chaining
        """
        self.query.start_datetime = start_datetime
        return self

    def with_end_datetime(self, end_datetime: str) -> "STACQueryBuilder":
        """Add end datetime filter to query.

        Args:
            end_datetime: End datetime string (ISO 8601)

        Returns:
            Self for method chaining
        """
        self.query.end_datetime = end_datetime
        return self

    def with_query_filter(self, query_filter: dict[str, Any]) -> "STACQueryBuilder":
        """Add query filter to query.

        Args:
            query_filter: Query filter dictionary

        Returns:
            Self for method chaining
        """
        self.query.query = query_filter
        return self

    def with_cql_filter(self, cql_filter: dict[str, Any]) -> "STACQueryBuilder":
        """Add CQL filter to query.

        Args:
            cql_filter: CQL filter dictionary

        Returns:
            Self for method chaining
        """
        self.query.filter = cql_filter
        return self

    def with_sortby(self, sortby: list[dict[str, Any]]) -> "STACQueryBuilder":
        """Add sort criteria to query.

        Args:
            sortby: List of sort criteria dictionaries

        Returns:
            Self for method chaining
        """
        self.query.sortby = sortby
        return self

    def with_fields(self, fields: dict[str, Any]) -> "STACQueryBuilder":
        """Add fields filter to query.

        Args:
            fields: Fields filter dictionary

        Returns:
            Self for method chaining
        """
        self.query.fields = fields
        return self

    def with_limit(self, limit: int) -> "STACQueryBuilder":
        """Add limit to query.

        Args:
            limit: Maximum number of items to return

        Returns:
            Self for method chaining
        """
        self.query.limit = limit
        return self

    def with_offset(self, offset: int) -> "STACQueryBuilder":
        """Add offset to query.

        Args:
            offset: Number of items to skip

        Returns:
            Self for method chaining
        """
        self.query.offset = offset
        return self

    def build(self) -> STACSearchQuery:
        """Build the final query object.

        Returns:
            Constructed STAC search query
        """
        return self.query

    def build_dict(self) -> dict[str, Any]:
        """Build query as dictionary.

        Returns:
            Query as dictionary
        """
        return self.query.to_dict()

    def build_get_params(self) -> dict[str, str]:
        """Build query parameters for GET request.

        Returns:
            Query parameters as string dictionary
        """
        query_dict = self.query.to_dict()
        params = {}

        for key, value in query_dict.items():
            if value is not None:
                if isinstance(value, list):
                    params[key] = ",".join(map(str, value))
                elif isinstance(value, dict):
                    params[key] = json.dumps(value)
                else:
                    params[key] = str(value)

        return params


def build_bbox_query(
    bbox: BoundingBox,
    collections: list[str] | None = None,
    datetime_filter: str | None = None,
    limit: int | None = None,
    **kwargs: Any,
) -> STACSearchQuery:
    """Build a STAC search query with bounding box filter.

    Args:
        bbox: Bounding box to search within
        collections: List of collection IDs to search
        datetime_filter: Datetime filter (ISO 8601)
        limit: Maximum number of items to return
        **kwargs: Additional query parameters

    Returns:
        STAC search query object
    """
    builder = STACQueryBuilder()
    builder.with_bbox(bbox)

    if collections:
        builder.with_collections(collections)
    if datetime_filter:
        builder.with_datetime(datetime_filter)
    if limit:
        builder.with_limit(limit)

    # Add additional parameters
    for key, value in kwargs.items():
        if hasattr(builder.query, key):
            setattr(builder.query, key, value)

    return builder.build()


def build_temporal_query(
    temporal_extent: TemporalExtent,
    collections: list[str] | None = None,
    bbox: list[float] | None = None,
    limit: int | None = None,
    **kwargs: Any,
) -> STACSearchQuery:
    """Build a STAC search query with temporal extent filter.

    Args:
        temporal_extent: Temporal extent to search within
        collections: List of collection IDs to search
        bbox: Bounding box filter [west, south, east, north]
        limit: Maximum number of items to return
        **kwargs: Additional query parameters

    Returns:
        STAC search query object
    """
    builder = STACQueryBuilder()
    builder.with_temporal_extent(temporal_extent)

    if collections:
        builder.with_collections(collections)
    if bbox:
        builder.with_bbox(bbox)
    if limit:
        builder.with_limit(limit)

    # Add additional parameters
    for key, value in kwargs.items():
        if hasattr(builder.query, key):
            setattr(builder.query, key, value)

    return builder.build()


def build_geometry_query(
    geometry: dict[str, Any],
    collections: list[str] | None = None,
    datetime_filter: str | None = None,
    limit: int | None = None,
    **kwargs: Any,
) -> STACSearchQuery:
    """Build a STAC search query with geometry intersection filter.

    Args:
        geometry: GeoJSON geometry object
        collections: List of collection IDs to search
        datetime_filter: Datetime filter (ISO 8601)
        limit: Maximum number of items to return
        **kwargs: Additional query parameters

    Returns:
        STAC search query object
    """
    builder = STACQueryBuilder()
    builder.with_geometry(geometry)

    if collections:
        builder.with_collections(collections)
    if datetime_filter:
        builder.with_datetime(datetime_filter)
    if limit:
        builder.with_limit(limit)

    # Add additional parameters
    for key, value in kwargs.items():
        if hasattr(builder.query, key):
            setattr(builder.query, key, value)

    return builder.build()


def should_use_post_request(query: STACSearchQuery) -> bool:
    """Determine whether to use POST request for a query.

    Args:
        query: STAC search query

    Returns:
        True if POST should be used, False for GET
    """
    query_dict = query.to_dict()

    # Use POST for complex queries
    if len(str(query_dict)) > 2000:
        return True

    # Use POST if query contains complex filters
    if query.intersects or query.filter or query.query:
        return True

    # Use POST for large collection lists
    if query.collections and len(query.collections) > 10:
        return True

    # Use POST for large ID lists
    return bool(query.ids and len(query.ids) > 10)
