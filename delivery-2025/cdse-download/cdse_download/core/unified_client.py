"""Unified CDSE client combining OData and STAC APIs.

This module provides a unified client interface that combines both OData and STAC
API functionality into a single, easy-to-use client class.
"""

from typing import Any

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.config import CacheConfig
from cdse_download.models.odata import ODataQuery
from cdse_download.models.odata import ProductsResponse
from cdse_download.models.stac import STACCollection
from cdse_download.models.stac import STACCollectionsResponse
from cdse_download.models.stac import STACConformance
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.stac import STACLandingPage
from cdse_download.models.stac import STACSearchQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent

from .odata import CDSEODataClient
from .stac import CDSESTACClient


class CDSEClient:
    """Unified CDSE client providing both OData and STAC API access.

    This client combines the functionality of both CDSEODataClient and CDSESTACClient
    into a single interface, allowing users to access all CDSE functionality through
    one client instance.
    """

    def __init__(
        self,
        auth: CDSEAuth | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        cache_config: CacheConfig | None = None,
        enable_cache: bool = True,
    ):
        """Initialize unified CDSE client.

        Args:
            auth: CDSEAuth instance for authentication
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            backoff_factor: Backoff factor for retry delays
            cache_config: Cache configuration
            enable_cache: Whether to enable caching
        """
        self.auth = auth or CDSEAuth()

        # Initialize both OData and STAC clients
        self._odata_client = CDSEODataClient(
            auth=self.auth,
            timeout=timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            cache_config=cache_config,
            enable_cache=enable_cache,
        )

        self._stac_client = CDSESTACClient(
            auth=self.auth,
            timeout=timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            cache_config=cache_config,
            enable_cache=enable_cache,
        )

    # OData API methods
    async def search_products(
        self,
        query: ODataQuery | None = None,
        **kwargs: Any,
    ) -> ProductsResponse:
        """Search for products using OData API.

        Args:
            query: OData query object
            **kwargs: Additional query parameters

        Returns:
            Products response

        Raises:
            CDSEODataError: If search fails
        """
        return await self._odata_client.search_products(query, **kwargs)

    async def get_product(self, product_id: str) -> CDSEProduct:
        """Get a specific product by ID using OData API.

        Args:
            product_id: Product identifier

        Returns:
            Product object

        Raises:
            CDSEODataError: If product not found or request fails
        """
        return await self._odata_client.get_product(product_id)

    async def count_products(
        self,
        query: ODataQuery | None = None,
        **kwargs: Any,
    ) -> int:
        """Count products matching query using OData API.

        Args:
            query: OData query object
            **kwargs: Additional query parameters

        Returns:
            Number of matching products

        Raises:
            CDSEODataError: If count fails
        """
        return await self._odata_client.count_products(query, **kwargs)

    # STAC API methods
    async def get_stac_landing_page(self) -> STACLandingPage:
        """Get STAC API landing page.

        Returns:
            STAC landing page object

        Raises:
            CDSESTACError: If request fails
        """
        return await self._stac_client.get_landing_page()

    async def get_stac_conformance(self) -> STACConformance:
        """Get STAC API conformance declaration.

        Returns:
            STAC conformance object

        Raises:
            CDSESTACError: If request fails
        """
        return await self._stac_client.get_conformance()

    async def get_stac_collections(
        self,
        limit: int | None = None,
        offset: int | None = None,
    ) -> STACCollectionsResponse:
        """Get all available STAC collections.

        Args:
            limit: Maximum number of collections to return
            offset: Number of collections to skip

        Returns:
            STAC collections response

        Raises:
            CDSESTACError: If request fails
        """
        return await self._stac_client.get_collections(limit, offset)

    async def get_stac_collection(self, collection_id: str) -> STACCollection:
        """Get a specific STAC collection by ID.

        Args:
            collection_id: Collection identifier

        Returns:
            STAC collection object

        Raises:
            CDSESTACError: If collection not found or request fails
        """
        return await self._stac_client.get_collection(collection_id)

    async def search_stac_items(
        self,
        query: STACSearchQuery | None = None,
        use_post: bool = False,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for STAC items.

        Args:
            query: STAC search query object
            use_post: Use POST method for complex queries
            **kwargs: Additional query parameters

        Returns:
            STAC item collection

        Raises:
            CDSESTACError: If search fails
        """
        return await self._stac_client.search_items(query, use_post, **kwargs)

    async def search_stac_items_by_bbox(
        self,
        bbox: BoundingBox,
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for STAC items within a bounding box.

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
        return await self._stac_client.search_items_by_bbox(
            bbox, collections, datetime_filter, limit, **kwargs
        )

    async def search_stac_items_by_temporal_extent(
        self,
        temporal_extent: TemporalExtent,
        collections: list[str] | None = None,
        bbox: list[float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for STAC items within a temporal extent.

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
        return await self._stac_client.search_items_by_temporal_extent(
            temporal_extent, collections, bbox, limit, **kwargs
        )

    async def search_stac_items_by_geometry(
        self,
        geometry: dict[str, Any],
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for STAC items that intersect with a geometry.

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
        return await self._stac_client.search_items_by_geometry(
            geometry, collections, datetime_filter, limit, **kwargs
        )

    async def search_stac_items_paged(
        self,
        query: STACSearchQuery | None = None,
        page_size: int = 100,
        max_pages: int | None = None,
        **kwargs: Any,
    ) -> list[STACItem]:
        """Search for STAC items with automatic pagination.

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
        return await self._stac_client.search_items_paged(
            query, page_size, max_pages, **kwargs
        )

    # Convenience methods that decide between OData and STAC automatically
    async def search(
        self,
        query: ODataQuery | STACSearchQuery | None = None,
        **kwargs: Any,
    ) -> ProductsResponse | STACItemCollection:
        """Smart search that uses appropriate API based on query type.

        Args:
            query: Either OData or STAC query object
            **kwargs: Additional query parameters

        Returns:
            Products response (OData) or STAC item collection

        Raises:
            CDSEError: If search fails
        """
        if isinstance(query, ODataQuery):
            logger.debug("Using OData API for search")
            return await self.search_products(query, **kwargs)
        if isinstance(query, STACSearchQuery):
            logger.debug("Using STAC API for search")
            return await self.search_stac_items(query, **kwargs)
        if query is None:
            # Default to STAC for modern API
            logger.debug("No query type specified, defaulting to STAC API")
            return await self.search_stac_items(None, **kwargs)
        raise ValueError(f"Unsupported query type: {type(query)}")

    # Cache management methods
    def clear_cache(self, category: str | None = None) -> int:
        """Clear cache entries for both OData and STAC clients.

        Args:
            category: Category to clear (None for all)

        Returns:
            Total number of entries cleared
        """
        odata_cleared = self._odata_client.clear_cache(category)
        stac_cleared = self._stac_client.clear_cache(category)
        return odata_cleared + stac_cleared

    def get_cache_stats(self) -> dict[str, Any]:
        """Get combined cache statistics.

        Returns:
            Cache statistics dictionary
        """
        return {
            "odata": self._odata_client.get_cache_stats(),
            "stac": self._stac_client.get_cache_stats(),
        }

    def is_cache_enabled(self) -> bool:
        """Check if caching is enabled for both clients.

        Returns:
            True if caching is enabled for both clients
        """
        return (
            self._odata_client.is_cache_enabled()
            and self._stac_client.is_cache_enabled()
        )

    # Access to underlying clients for advanced usage
    @property
    def odata(self) -> CDSEODataClient:
        """Access to underlying OData client."""
        return self._odata_client

    @property
    def stac(self) -> CDSESTACClient:
        """Access to underlying STAC client."""
        return self._stac_client

    # Synchronous wrappers for backward compatibility
    def search_products_sync(
        self,
        query: ODataQuery | None = None,
        **kwargs: Any,
    ) -> ProductsResponse:
        """Synchronous wrapper for search_products method."""
        return self._odata_client.search_products_sync(query, **kwargs)

    def get_product_sync(self, product_id: str) -> CDSEProduct:
        """Synchronous wrapper for get_product method."""
        return self._odata_client.get_product_sync(product_id)

    def count_products_sync(
        self,
        query: ODataQuery | None = None,
        **kwargs: Any,
    ) -> int:
        """Synchronous wrapper for count_products method."""
        return self._odata_client.count_products_sync(query, **kwargs)

    def get_stac_collections_sync(
        self,
        limit: int | None = None,
        offset: int | None = None,
    ) -> STACCollectionsResponse:
        """Synchronous wrapper for get_stac_collections method."""
        return self._stac_client.get_collections_sync(limit, offset)

    def search_stac_items_sync(
        self,
        query: STACSearchQuery | None = None,
        use_post: bool = False,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_stac_items method."""
        return self._stac_client.search_items_sync(query, use_post, **kwargs)
