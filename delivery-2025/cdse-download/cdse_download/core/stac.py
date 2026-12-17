"""Refactored STAC API client for CDSE (Copernicus Data Space Ecosystem) API.

This module provides a comprehensive STAC API client for accessing the CDSE STAC API.
It supports catalog discovery, collection browsing, item search, and asset access
with spatial and temporal filtering capabilities.

The client has been modularized following the "one file - one purpose" principle:
- HTTP client functionality
- Query building utilities
- Response parsing
- Search API functionality
- Synchronous wrappers
"""

from typing import Any

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.config import CacheConfig
from cdse_download.core.stac_http_client import STACHTTPClient
from cdse_download.core.stac_response_parser import parse_collection
from cdse_download.core.stac_response_parser import parse_collections_response
from cdse_download.core.stac_response_parser import parse_conformance
from cdse_download.core.stac_response_parser import parse_item
from cdse_download.core.stac_response_parser import parse_item_collection
from cdse_download.core.stac_response_parser import parse_landing_page
from cdse_download.core.stac_search_api import STACSearchAPI
from cdse_download.core.stac_sync_wrappers import create_sync_wrappers
from cdse_download.models.stac import STACCollection
from cdse_download.models.stac import STACCollectionsResponse
from cdse_download.models.stac import STACConformance
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.stac import STACLandingPage
from cdse_download.models.stac import STACSearchQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class CDSESTACClient:
    """STAC API client for CDSE using STAC API v1.0+ endpoints."""

    # CDSE STAC API endpoints
    BASE_URL = "https://stac.dataspace.copernicus.eu/v1"
    LANDING_PAGE_ENDPOINT = BASE_URL
    COLLECTIONS_ENDPOINT = f"{BASE_URL}/collections"
    SEARCH_ENDPOINT = f"{BASE_URL}/search"
    CONFORMANCE_ENDPOINT = f"{BASE_URL}/conformance"

    def __init__(
        self,
        auth: CDSEAuth | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        cache_config: CacheConfig | None = None,
        enable_cache: bool = True,
    ):
        """Initialize CDSE STAC API client.

        Args:
            auth: CDSEAuth instance for authentication
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            backoff_factor: Backoff factor for retry delays
            cache_config: Cache configuration
            enable_cache: Whether to enable caching
        """
        # Initialize HTTP client
        self.http_client = STACHTTPClient(
            auth=auth,
            timeout=timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            cache_config=cache_config,
            enable_cache=enable_cache,
        )

        # Initialize search API
        self.search_api = STACSearchAPI(self.http_client, self.SEARCH_ENDPOINT)

        # Initialize synchronous wrappers
        self.sync_wrappers = create_sync_wrappers(self)

    async def get_landing_page(self) -> STACLandingPage:
        """Get STAC API landing page.

        Returns:
            STAC landing page object

        Raises:
            CDSESTACError: If request fails
        """
        logger.debug("Getting STAC landing page")
        # Cache landing page for 24 hours - it rarely changes
        data = await self.http_client.get_json(
            self.LANDING_PAGE_ENDPOINT, cache_ttl=86400
        )
        return parse_landing_page(data)

    async def get_conformance(self) -> STACConformance:
        """Get STAC API conformance declaration.

        Returns:
            STAC conformance object

        Raises:
            CDSESTACError: If request fails
        """
        logger.debug("Getting STAC conformance")
        # Cache conformance for 24 hours - it rarely changes
        data = await self.http_client.get_json(
            self.CONFORMANCE_ENDPOINT, cache_ttl=86400
        )
        return parse_conformance(data)

    async def get_collections(
        self,
        limit: int | None = None,
        offset: int | None = None,
    ) -> STACCollectionsResponse:
        """Get all available collections.

        Args:
            limit: Maximum number of collections to return
            offset: Number of collections to skip

        Returns:
            STAC collections response

        Raises:
            CDSESTACError: If request fails
        """
        params = {}
        if limit is not None:
            params["limit"] = limit
        if offset is not None:
            params["offset"] = offset

        logger.debug(f"Getting collections with params: {params}")
        # Cache collections for 24 hours - they change infrequently
        data = await self.http_client.get_json(
            self.COLLECTIONS_ENDPOINT, params=params, cache_ttl=86400
        )
        return parse_collections_response(data)

    async def get_collection(self, collection_id: str) -> STACCollection:
        """Get a specific collection by ID.

        Args:
            collection_id: Collection identifier

        Returns:
            STAC collection object

        Raises:
            CDSESTACError: If collection not found or request fails
        """
        url = f"{self.COLLECTIONS_ENDPOINT}/{collection_id}"
        logger.debug(f"Getting collection: {collection_id}")
        # Cache individual collections for 24 hours
        data = await self.http_client.get_json(url, cache_ttl=86400)
        return parse_collection(data)

    async def get_collection_items(
        self,
        collection_id: str,
        limit: int | None = None,
        offset: int | None = None,
        bbox: list[float] | None = None,
        datetime_filter: str | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Get items from a specific collection.

        Args:
            collection_id: Collection identifier
            limit: Maximum number of items to return
            offset: Number of items to skip
            bbox: Bounding box filter [west, south, east, north]
            datetime_filter: Datetime filter (ISO 8601)
            **kwargs: Additional query parameters

        Returns:
            STAC item collection

        Raises:
            CDSESTACError: If request fails
        """
        url = f"{self.COLLECTIONS_ENDPOINT}/{collection_id}/items"
        params = {}

        if limit is not None:
            params["limit"] = limit
        if offset is not None:
            params["offset"] = offset
        if bbox:
            params["bbox"] = ",".join(map(str, bbox))
        if datetime_filter:
            params["datetime"] = datetime_filter

        # Add additional parameters
        params.update(kwargs)

        logger.debug(
            f"Getting items from collection {collection_id} with params: {params}",
        )
        data = await self.http_client.get_json(url, params=params)
        return parse_item_collection(data)

    async def get_item(self, collection_id: str, item_id: str) -> STACItem:
        """Get a specific item from a collection.

        Args:
            collection_id: Collection identifier
            item_id: Item identifier

        Returns:
            STAC item object

        Raises:
            CDSESTACError: If item not found or request fails
        """
        url = f"{self.COLLECTIONS_ENDPOINT}/{collection_id}/items/{item_id}"
        logger.debug(f"Getting item {item_id} from collection {collection_id}")
        data = await self.http_client.get_json(url)
        return parse_item(data)

    # Delegate search methods to search API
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
        return await self.search_api.search_items(query, use_post, **kwargs)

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
        return await self.search_api.search_items_by_bbox(
            bbox, collections, datetime_filter, limit, **kwargs
        )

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
        return await self.search_api.search_items_by_temporal_extent(
            temporal_extent, collections, bbox, limit, **kwargs
        )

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
        return await self.search_api.search_items_by_geometry(
            geometry, collections, datetime_filter, limit, **kwargs
        )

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
        return await self.search_api.search_items_paged(
            query, page_size, max_pages, **kwargs
        )

    # Cache management methods (delegated to HTTP client)
    def clear_cache(self, category: str | None = None) -> int:
        """Clear cache entries.

        Args:
            category: Category to clear (None for all)

        Returns:
            Number of entries cleared
        """
        return self.http_client.clear_cache(category)

    def get_cache_stats(self) -> dict[str, Any]:
        """Get cache statistics.

        Returns:
            Cache statistics dictionary
        """
        return self.http_client.get_cache_stats()

    def invalidate_cache_for_url(self, url: str) -> bool:
        """Invalidate cache for specific URL pattern.

        Args:
            url: URL pattern to invalidate

        Returns:
            True if invalidated successfully
        """
        return self.http_client.invalidate_cache_for_url(url)

    def is_cache_enabled(self) -> bool:
        """Check if caching is enabled.

        Returns:
            True if caching is enabled
        """
        return self.http_client.is_cache_enabled()

    # Synchronous wrappers for backward compatibility
    def get_landing_page_sync(self) -> STACLandingPage:
        """Synchronous wrapper for get_landing_page method."""
        return self.sync_wrappers.get_landing_page_sync()

    def get_conformance_sync(self) -> STACConformance:
        """Synchronous wrapper for get_conformance method."""
        return self.sync_wrappers.get_conformance_sync()

    def get_collections_sync(
        self,
        limit: int | None = None,
        offset: int | None = None,
    ) -> STACCollectionsResponse:
        """Synchronous wrapper for get_collections method."""
        return self.sync_wrappers.get_collections_sync(limit, offset)

    def get_collection_sync(self, collection_id: str) -> STACCollection:
        """Synchronous wrapper for get_collection method."""
        return self.sync_wrappers.get_collection_sync(collection_id)

    def get_collection_items_sync(
        self,
        collection_id: str,
        limit: int | None = None,
        offset: int | None = None,
        bbox: list[float] | None = None,
        datetime_filter: str | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for get_collection_items method."""
        return self.sync_wrappers.get_collection_items_sync(
            collection_id, limit, offset, bbox, datetime_filter, **kwargs
        )

    def get_item_sync(self, collection_id: str, item_id: str) -> STACItem:
        """Synchronous wrapper for get_item method."""
        return self.sync_wrappers.get_item_sync(collection_id, item_id)

    def search_items_sync(
        self,
        query: STACSearchQuery | None = None,
        use_post: bool = False,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items method."""
        return self.sync_wrappers.search_items_sync(query, use_post, **kwargs)

    def search_items_by_bbox_sync(
        self,
        bbox: BoundingBox,
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items_by_bbox method."""
        return self.sync_wrappers.search_items_by_bbox_sync(
            bbox, collections, datetime_filter, limit, **kwargs
        )

    def search_items_by_temporal_extent_sync(
        self,
        temporal_extent: TemporalExtent,
        collections: list[str] | None = None,
        bbox: list[float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items_by_temporal_extent method."""
        return self.sync_wrappers.search_items_by_temporal_extent_sync(
            temporal_extent, collections, bbox, limit, **kwargs
        )

    def search_items_by_geometry_sync(
        self,
        geometry: dict[str, Any],
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items_by_geometry method."""
        return self.sync_wrappers.search_items_by_geometry_sync(
            geometry, collections, datetime_filter, limit, **kwargs
        )

    def search_items_paged_sync(
        self,
        query: STACSearchQuery | None = None,
        page_size: int = 100,
        max_pages: int | None = None,
        **kwargs: Any,
    ) -> list[STACItem]:
        """Synchronous wrapper for search_items_paged method."""
        return self.sync_wrappers.search_items_paged_sync(
            query, page_size, max_pages, **kwargs
        )
