"""STAC search API functionality.

This module provides search-specific functionality for STAC API including
different search methods and pagination support.
"""

from collections.abc import Callable
import json
from typing import Any

from loguru import logger

from cdse_download.core.stac_http_client import STACHTTPClient
from cdse_download.core.stac_query_builder import build_bbox_query
from cdse_download.core.stac_query_builder import build_geometry_query
from cdse_download.core.stac_query_builder import build_temporal_query
from cdse_download.core.stac_query_builder import should_use_post_request
from cdse_download.core.stac_response_parser import parse_item_collection
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.stac import STACSearchQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class STACSearchAPI:
    """STAC search API implementation."""

    def __init__(self, http_client: STACHTTPClient, search_endpoint: str):
        """Initialize STAC search API.

        Args:
            http_client: HTTP client instance
            search_endpoint: STAC search endpoint URL
        """
        self.http_client = http_client
        self.search_endpoint = search_endpoint

    async def search_items(
        self,
        query: STACSearchQuery | None = None,
        use_post: bool = False,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for items using STAC API search.

        Args:
            query: STAC search query object
            use_post: Use POST method for complex queries
            **kwargs: Additional query parameters

        Returns:
            STAC item collection

        Raises:
            CDSESTACError: If search fails
        """
        if query is None:
            query = STACSearchQuery()

        # Update query with keyword arguments
        for key, value in kwargs.items():
            if hasattr(query, key):
                setattr(query, key, value)

        query_dict = query.to_dict()
        logger.debug(f"Searching items with query: {query_dict}")

        # Cache search results for 30 minutes - they can change with new data
        search_cache_ttl = 1800

        if use_post or should_use_post_request(query):
            data = await self.http_client.post_json(
                self.search_endpoint, query_dict, cache_ttl=search_cache_ttl
            )
        else:
            # Use GET with query parameters
            params = {}
            for key, value in query_dict.items():
                if value is not None:
                    if isinstance(value, list):
                        params[key] = ",".join(map(str, value))
                    elif isinstance(value, dict):
                        params[key] = json.dumps(value)
                    else:
                        params[key] = str(value)

            data = await self.http_client.get_json(
                self.search_endpoint, params=params, cache_ttl=search_cache_ttl
            )

        return parse_item_collection(data)

    async def search_items_by_bbox(
        self,
        bbox: BoundingBox,
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for items within a bounding box.

        Args:
            bbox: Bounding box to search within
            collections: List of collection IDs to search
            datetime_filter: Datetime filter (ISO 8601)
            limit: Maximum number of items to return
            **kwargs: Additional query parameters

        Returns:
            STAC item collection

        Raises:
            CDSESTACError: If search fails
        """
        query = build_bbox_query(
            bbox=bbox,
            collections=collections,
            datetime_filter=datetime_filter,
            limit=limit,
            **kwargs,
        )

        return await self.search_items(query)

    async def search_items_by_temporal_extent(
        self,
        temporal_extent: TemporalExtent,
        collections: list[str] | None = None,
        bbox: list[float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for items within a temporal extent.

        Args:
            temporal_extent: Temporal extent to search within
            collections: List of collection IDs to search
            bbox: Bounding box filter [west, south, east, north]
            limit: Maximum number of items to return
            **kwargs: Additional query parameters

        Returns:
            STAC item collection

        Raises:
            CDSESTACError: If search fails
        """
        query = build_temporal_query(
            temporal_extent=temporal_extent,
            collections=collections,
            bbox=bbox,
            limit=limit,
            **kwargs,
        )

        return await self.search_items(query)

    async def search_items_by_geometry(
        self,
        geometry: dict[str, Any],
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for items that intersect with a geometry.

        Args:
            geometry: GeoJSON geometry object
            collections: List of collection IDs to search
            datetime_filter: Datetime filter (ISO 8601)
            limit: Maximum number of items to return
            **kwargs: Additional query parameters

        Returns:
            STAC item collection

        Raises:
            CDSESTACError: If search fails
        """
        query = build_geometry_query(
            geometry=geometry,
            collections=collections,
            datetime_filter=datetime_filter,
            limit=limit,
            **kwargs,
        )

        return await self.search_items(query)

    async def search_items_paged(
        self,
        query: STACSearchQuery | None = None,
        page_size: int = 100,
        max_pages: int | None = None,
        **kwargs: Any,
    ) -> list[STACItem]:
        """Search for items with automatic pagination.

        Args:
            query: STAC search query object
            page_size: Number of items per page
            max_pages: Maximum number of pages to retrieve (None for all)
            **kwargs: Additional query parameters

        Returns:
            List of all items across pages

        Raises:
            CDSESTACError: If search fails
        """
        if query is None:
            query = STACSearchQuery()

        # Update query with keyword arguments
        for key, value in kwargs.items():
            if hasattr(query, key):
                setattr(query, key, value)

        # Set page size
        query.limit = page_size
        query.offset = 0

        all_items = []
        page_count = 0

        while True:
            # Check page limit
            if max_pages is not None and page_count >= max_pages:
                break

            logger.debug(f"Fetching page {page_count + 1}, offset={query.offset}")

            # Search items
            response = await self.search_items(query)

            # Add items to result
            all_items.extend(response.features)

            # Check if there are more pages
            if not response.get_next_link() or len(response.features) < page_size:
                break

            # Update offset for next page
            query.offset = (query.offset or 0) + page_size
            page_count += 1

        logger.info(f"Retrieved {len(all_items)} items across {page_count + 1} pages")
        return all_items

    async def search_items_with_callback(
        self,
        query: STACSearchQuery | None = None,
        page_size: int = 100,
        max_pages: int | None = None,
        callback: Callable | None = None,
        **kwargs: Any,
    ) -> list[STACItem]:
        """Search for items with pagination and callback for each page.

        Args:
            query: STAC search query object
            page_size: Number of items per page
            max_pages: Maximum number of pages to retrieve (None for all)
            callback: Callback function called for each page of results
            **kwargs: Additional query parameters

        Returns:
            List of all items across pages

        Raises:
            CDSESTACError: If search fails
        """
        if query is None:
            query = STACSearchQuery()

        # Update query with keyword arguments
        for key, value in kwargs.items():
            if hasattr(query, key):
                setattr(query, key, value)

        # Set page size
        query.limit = page_size
        query.offset = 0

        all_items = []
        page_count = 0

        while True:
            # Check page limit
            if max_pages is not None and page_count >= max_pages:
                break

            logger.debug(f"Fetching page {page_count + 1}, offset={query.offset}")

            # Search items
            response = await self.search_items(query)

            # Add items to result
            all_items.extend(response.features)

            # Call callback if provided
            if callback:
                callback(response.features, page_count, len(all_items))

            # Check if there are more pages
            if not response.get_next_link() or len(response.features) < page_size:
                break

            # Update offset for next page
            query.offset = (query.offset or 0) + page_size
            page_count += 1

        logger.info(f"Retrieved {len(all_items)} items across {page_count + 1} pages")
        return all_items

    async def count_items(
        self,
        query: STACSearchQuery | None = None,
        **kwargs: Any,
    ) -> int:
        """Count items matching a query without retrieving them.

        Args:
            query: STAC search query object
            **kwargs: Additional query parameters

        Returns:
            Number of matching items

        Raises:
            CDSESTACError: If search fails
        """
        if query is None:
            query = STACSearchQuery()

        # Update query with keyword arguments
        for key, value in kwargs.items():
            if hasattr(query, key):
                setattr(query, key, value)

        # Set limit to 1 to minimize data transfer
        query.limit = 1

        # Search items
        response = await self.search_items(query)

        # Get count from context if available
        if "matched" in response.context:
            return response.context["matched"]

        # Fallback: estimate by pagination
        if response.features:
            # If we have features, use pagination to estimate
            total_pages = await self._estimate_total_pages(query)
            return total_pages * (query.limit or 100)

        return 0

    async def _estimate_total_pages(self, query: STACSearchQuery) -> int:
        """Estimate total number of pages for a query.

        Args:
            query: STAC search query object

        Returns:
            Estimated number of pages
        """
        # This is a rough estimation - in practice you'd want to use
        # the STAC API's context information if available
        page_size = query.limit or 100
        sample_response = await self.search_items(query)

        if not sample_response.features:
            return 0

        # If we have context information, use it
        if "matched" in sample_response.context:
            matched = sample_response.context["matched"]
            return (matched + page_size - 1) // page_size

        # Otherwise estimate based on current page
        return 1  # Conservative estimate
