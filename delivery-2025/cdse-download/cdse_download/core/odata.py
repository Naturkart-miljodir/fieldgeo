"""OData client for CDSE (Copernicus Data Space Ecosystem) API.

This module provides a comprehensive OData client for accessing the CDSE OData v1 API.
It supports product search, filtering, metadata retrieval, and pagination for large result sets.
"""

import asyncio
from typing import Any

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.cache import CacheManager
from cdse_download.config import CacheConfig
from cdse_download.models.odata import ODataQuery
from cdse_download.models.odata import ProductsResponse
from cdse_download.models.types import CDSEProduct

from .odata_client import ODataHTTPClient
from .odata_parser import ODataResponseParser
from .odata_query_builder import ODataQueryBuilder
from .odata_utils import ODataCacheUtils


class CDSEODataClient:
    """OData client for CDSE API using OData v1 endpoints."""

    # CDSE OData v1 endpoints
    BASE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1"
    PRODUCTS_ENDPOINT = f"{BASE_URL}/Products"

    def __init__(
        self,
        auth: CDSEAuth | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        cache_config: CacheConfig | None = None,
        enable_cache: bool = True,
    ):
        """Initialize CDSE OData client.

        Args:
            auth: CDSEAuth instance for authentication
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            backoff_factor: Backoff factor for retry delays
            cache_config: Cache configuration
            enable_cache: Whether to enable caching
        """
        self.auth = auth or CDSEAuth()
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor

        # Initialize cache manager
        if enable_cache:
            self.cache_manager = CacheManager(cache_config)
        else:
            self.cache_manager = None

        # Initialize HTTP client
        self.http_client = ODataHTTPClient(
            auth=self.auth,
            timeout=timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            cache_manager=self.cache_manager,
        )

    # Backward compatibility methods for testing
    def _build_query_string(self, query: ODataQuery) -> str:
        """Build OData query string from query object (backward compatibility)."""
        return ODataQueryBuilder.build_query_string(query)

    async def _make_request(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        retry_count: int = 0,
    ):
        """Make HTTP request (backward compatibility)."""
        return await self.http_client.make_request(
            method, url, params, headers, retry_count
        )

    async def _get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        cache_ttl: int | None = None,
    ) -> dict[str, Any]:
        """Get JSON response (backward compatibility)."""
        return await self.http_client.get_json(url, params, cache_ttl)

    def _parse_products_response(self, data: dict[str, Any]) -> ProductsResponse:
        """Parse products response (backward compatibility)."""
        return ODataResponseParser.parse_products_response(data)

    def _parse_product(self, data: dict[str, Any]) -> CDSEProduct:
        """Parse individual product (backward compatibility)."""
        return ODataResponseParser.parse_product(data)

    def _parse_date(self, date_str: str | None):
        """Parse date string (backward compatibility)."""
        from .odata_utils import ODataDateUtils

        return ODataDateUtils.parse_date(date_str)

    async def search_products(
        self,
        query: ODataQuery | None = None,
        **kwargs: Any,
    ) -> ProductsResponse:
        """Search for products using OData query.

        Args:
            query: OData query object
            **kwargs: Additional query parameters

        Returns:
            Products response with metadata

        Raises:
            CDSEODataError: If search fails
        """
        if query is None:
            query = ODataQuery()

        # Add keyword arguments to query
        for key, value in kwargs.items():
            if hasattr(query, key):
                setattr(query, key, value)

        # Build URL with query
        url = ODataQueryBuilder.build_url(self.PRODUCTS_ENDPOINT, query)

        logger.debug(f"Searching products with URL: {url}")

        # Make request with shorter TTL for search results (30 minutes)
        data = await self.http_client.get_json(url, cache_ttl=1800)

        # Parse response
        return ODataResponseParser.parse_products_response(data)

    async def get_product(self, product_id: str) -> CDSEProduct:
        """Get a specific product by ID.

        Args:
            product_id: Product identifier

        Returns:
            Product object

        Raises:
            CDSEODataError: If product not found or request fails
        """
        # Build product URL
        url = ODataQueryBuilder.build_product_url(self.PRODUCTS_ENDPOINT, product_id)

        logger.debug(f"Getting product: {product_id}")

        # Make request with longer TTL for individual products (2 hours)
        data = await self.http_client.get_json(url, cache_ttl=7200)

        # Parse product
        return ODataResponseParser.parse_product(data)

    async def get_products_count(self, query: ODataQuery | None = None) -> int:
        """Get the total count of products matching the query.

        Args:
            query: OData query object

        Returns:
            Total number of products

        Raises:
            CDSEODataError: If request fails
        """
        if query is None:
            query = ODataQuery()

        # Enable count
        query.count = True
        query.top = 0  # Don't return actual products, just count

        # Build URL with query
        url = ODataQueryBuilder.build_url(self.PRODUCTS_ENDPOINT, query)

        logger.debug(f"Getting products count with URL: {url}")

        # Make request with shorter TTL for count queries (15 minutes)
        data = await self.http_client.get_json(url, cache_ttl=900)

        # Extract count from response
        return data.get("@odata.count", 0)

    async def search_products_paged(
        self,
        query: ODataQuery | None = None,
        page_size: int = 100,
        max_pages: int | None = None,
    ) -> list[CDSEProduct]:
        """Search for products with automatic pagination.

        Args:
            query: OData query object
            page_size: Number of products per page
            max_pages: Maximum number of pages to retrieve (None for all)

        Returns:
            List of all products across pages

        Raises:
            CDSEODataError: If search fails
        """
        if query is None:
            query = ODataQuery()

        # Set page size
        query.top = page_size
        query.skip = 0

        all_products = []
        page_count = 0

        while True:
            # Check page limit
            if max_pages is not None and page_count >= max_pages:
                break

            logger.debug(f"Fetching page {page_count + 1}, skip={query.skip}")

            # Search products
            response = await self.search_products(query)

            # Add products to result
            all_products.extend(response.products)

            # Check if there are more pages
            if not response.next_link or len(response.products) < page_size:
                break

            # Update skip for next page
            query.skip = (query.skip or 0) + page_size
            page_count += 1

        logger.info(
            f"Retrieved {len(all_products)} products across {page_count + 1} pages",
        )
        return all_products

    # Cache management methods
    def clear_cache(self, category: str | None = None) -> int:
        """Clear cache entries.

        Args:
            category: Category to clear (None for all)

        Returns:
            Number of entries cleared
        """
        if self.cache_manager is None:
            return 0

        if category is None:
            return self.cache_manager.clear_all()
        return self.cache_manager.clear_category(category)

    def get_cache_stats(self) -> dict[str, Any]:
        """Get cache statistics.

        Returns:
            Cache statistics dictionary
        """
        if self.cache_manager is None:
            return {"enabled": False}

        return self.cache_manager.get_stats()

    def invalidate_cache_for_url(self, url: str) -> bool:
        """Invalidate cache for specific URL pattern.

        Args:
            url: URL pattern to invalidate

        Returns:
            True if invalidated successfully
        """
        if self.cache_manager is None:
            return False

        # Use utility function to determine if cache should be invalidated
        if ODataCacheUtils.should_invalidate_cache(url):
            category = ODataCacheUtils.get_cache_category(url)
            return self.cache_manager.clear_category(category) > 0

        return False

    def is_cache_enabled(self) -> bool:
        """Check if caching is enabled.

        Returns:
            True if caching is enabled
        """
        return self.cache_manager is not None

    # Synchronous wrappers for backward compatibility
    def search_products_sync(
        self,
        query: ODataQuery | None = None,
        **kwargs: Any,
    ) -> ProductsResponse:
        """Synchronous wrapper for search_products method."""
        # Use asyncio.run in a way that works from both sync and async contexts
        import asyncio
        try:
            # Try to get the current event loop
            loop = asyncio.get_running_loop()
            # We're in an async context, we need to run in a thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, self.search_products(query, **kwargs))
                return future.result()
        except RuntimeError:
            # No running event loop, we can use asyncio.run directly
            return asyncio.run(self.search_products(query, **kwargs))

    def get_product_sync(self, product_id: str) -> CDSEProduct:
        """Synchronous wrapper for get_product method."""
        import asyncio
        try:
            loop = asyncio.get_running_loop()
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, self.get_product(product_id))
                return future.result()
        except RuntimeError:
            return asyncio.run(self.get_product(product_id))

    def get_products_count_sync(self, query: ODataQuery | None = None) -> int:
        """Synchronous wrapper for get_products_count method."""
        import asyncio
        try:
            loop = asyncio.get_running_loop()
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, self.get_products_count(query))
                return future.result()
        except RuntimeError:
            return asyncio.run(self.get_products_count(query))

    def search_products_paged_sync(
        self,
        query: ODataQuery | None = None,
        page_size: int = 100,
        max_pages: int | None = None,
    ) -> list[CDSEProduct]:
        """Synchronous wrapper for search_products_paged method."""
        import asyncio
        try:
            loop = asyncio.get_running_loop()
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, self.search_products_paged(query, page_size, max_pages))
                return future.result()
        except RuntimeError:
            return asyncio.run(self.search_products_paged(query, page_size, max_pages))
