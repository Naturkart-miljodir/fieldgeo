"""OData client with integrated collection translation.

This module provides a wrapper around the OData client that automatically
translates user-friendly collection names to CDSE collection IDs and
handles OData legacy collection name formats.
"""

import asyncio
from typing import Any

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.collections.translator import get_translator
from cdse_download.collections.validator import get_validator
from cdse_download.config import CacheConfig
from cdse_download.core.odata import CDSEODataClient
from cdse_download.models.odata import ODataQuery
from cdse_download.models.odata import ProductsResponse
from cdse_download.models.types import CDSEProduct


class CDSEODataTranslatedClient:
    """OData client with collection translation support.

    This wrapper provides automatic translation of user-friendly collection names
    to CDSE collection IDs and handles OData legacy collection name formats.
    """

    def __init__(
        self,
        auth: CDSEAuth | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        cache_config: CacheConfig | None = None,
        enable_cache: bool = True,
        enable_translation: bool = True,
        enable_validation: bool = True,
    ):
        """Initialize CDSE OData client with translation support.

        Args:
            auth: CDSEAuth instance for authentication
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            backoff_factor: Backoff factor for retry delays
            cache_config: Cache configuration
            enable_cache: Whether to enable caching
            enable_translation: Whether to enable collection translation
            enable_validation: Whether to enable collection validation
        """
        # Initialize base OData client
        self.odata_client = CDSEODataClient(
            auth=auth,
            timeout=timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            cache_config=cache_config,
            enable_cache=enable_cache,
        )

        # Translation and validation settings
        self.enable_translation = enable_translation
        self.enable_validation = enable_validation

        # Get translator and validator instances
        self.translator = get_translator()
        self.validator = get_validator(auth)

        # Initialize available collections cache
        self._collections_fetched = False

    async def _ensure_collections_fetched(self) -> None:
        """Ensure available collections are fetched for validation."""
        if not self._collections_fetched and self.enable_validation:
            try:
                collections = await self.validator.fetch_available_collections()
                self.translator.set_available_collections(list(collections))
                self._collections_fetched = True
                logger.debug("Collections fetched and translation updated")
            except Exception as e:
                logger.warning(f"Failed to fetch collections for validation: {e}")

    def _translate_collection_name(self, collection_name: str) -> str:
        """Translate collection name, handling OData legacy formats.

        Args:
            collection_name: Collection name to translate

        Returns:
            Translated collection name
        """
        if not self.enable_translation:
            return collection_name

        try:
            # Handle OData legacy collection names (e.g., "SENTINEL-2")
            if collection_name.upper() in [
                "SENTINEL-1",
                "SENTINEL-2",
                "SENTINEL-3",
                "SENTINEL-5P",
            ]:
                # For OData queries, we might need to keep the original legacy name
                # or translate it depending on the query context
                translated_id = self.translator.translate(collection_name)
                logger.debug(
                    f"Translated legacy collection: '{collection_name}' -> '{translated_id}'"
                )
                return translated_id

            # Regular translation
            translated_id = self.translator.translate(collection_name)
            if translated_id != collection_name:
                logger.debug(
                    f"Translated collection: '{collection_name}' -> '{translated_id}'"
                )
            return translated_id

        except ValueError as e:
            logger.warning(f"Failed to translate collection '{collection_name}': {e}")
            return collection_name

    def _translate_odata_filter(self, filter_str: str) -> str:
        """Translate collection names in OData filter strings.

        Args:
            filter_str: OData filter string

        Returns:
            Filter string with translated collection names
        """
        if not self.enable_translation or not filter_str:
            return filter_str

        # Handle different OData filter patterns for collections
        translated_filter = filter_str

        # Pattern 1: Collection/Name eq 'SENTINEL-2'
        import re

        collection_pattern = r"Collection/Name\s+eq\s+'([^']+)'"
        matches = re.findall(collection_pattern, filter_str)
        for match in matches:
            try:
                translated_name = self._translate_collection_name(match)
                # For OData filters, we may need to use the original legacy name
                # or the translated STAC collection ID depending on the API
                # For now, let's keep the original for OData compatibility
                logger.debug(
                    f"Found collection in filter: '{match}' -> keeping as-is for OData compatibility"
                )
            except Exception as e:
                logger.warning(
                    f"Failed to translate collection in filter '{match}': {e}"
                )

        # Pattern 2: Collection eq 'collection-name'
        collection_pattern2 = r"Collection\s+eq\s+'([^']+)'"
        matches2 = re.findall(collection_pattern2, filter_str)
        for match in matches2:
            try:
                translated_name = self._translate_collection_name(match)
                # Replace in filter string if translation is different
                if translated_name != match:
                    translated_filter = translated_filter.replace(
                        f"Collection eq '{match}'", f"Collection eq '{translated_name}'"
                    )
                    logger.debug(
                        f"Translated collection in filter: '{match}' -> '{translated_name}'"
                    )
            except Exception as e:
                logger.warning(
                    f"Failed to translate collection in filter '{match}': {e}"
                )

        return translated_filter

    def _translate_odata_query(self, query: ODataQuery) -> ODataQuery:
        """Translate collection names in OData query.

        Args:
            query: OData query to translate

        Returns:
            OData query with translated collection names
        """
        if not self.enable_translation:
            return query

        # Create a copy of the query
        translated_query = ODataQuery()

        # Copy all attributes
        for attr in ["select", "filter", "orderby", "top", "skip", "count", "expand"]:
            if hasattr(query, attr):
                value = getattr(query, attr)
                if attr == "filter" and isinstance(value, str):
                    # Translate filter string
                    value = self._translate_odata_filter(value)
                setattr(translated_query, attr, value)

        return translated_query

    # Pass-through methods to underlying OData client
    def _build_query_string(self, query: ODataQuery) -> str:
        """Build OData query string from query object."""
        return self.odata_client._build_query_string(query)

    async def _make_request(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        retry_count: int = 0,
    ):
        """Make HTTP request."""
        return await self.odata_client._make_request(
            method, url, params, headers, retry_count
        )

    async def _get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        cache_ttl: int | None = None,
    ) -> dict[str, Any]:
        """Get JSON response."""
        return await self.odata_client._get_json(url, params, cache_ttl)

    def _parse_products_response(self, data: dict[str, Any]) -> ProductsResponse:
        """Parse products response."""
        return self.odata_client._parse_products_response(data)

    async def search_products(
        self,
        query: ODataQuery | None = None,
        use_cache: bool = True,
        cache_ttl: int = 3600,
    ) -> ProductsResponse:
        """Search for products using OData API.

        Args:
            query: OData query object (supports collection translation)
            use_cache: Whether to use cached results
            cache_ttl: Cache time-to-live in seconds

        Returns:
            Products response
        """
        await self._ensure_collections_fetched()

        if query is not None:
            query = self._translate_odata_query(query)

        return await self.odata_client.search_products(
            query=query, use_cache=use_cache, cache_ttl=cache_ttl
        )

    async def get_product(self, product_id: str) -> CDSEProduct:
        """Get a specific product by ID.

        Args:
            product_id: Product identifier

        Returns:
            CDSE product object
        """
        return await self.odata_client.get_product(product_id)

    async def get_product_download_url(self, product_id: str) -> str:
        """Get download URL for a product.

        Args:
            product_id: Product identifier

        Returns:
            Download URL
        """
        return await self.odata_client.get_product_download_url(product_id)

    async def get_product_metadata(self, product_id: str) -> dict[str, Any]:
        """Get metadata for a product.

        Args:
            product_id: Product identifier

        Returns:
            Product metadata
        """
        return await self.odata_client.get_product_metadata(product_id)

    async def count_products(self, query: ODataQuery | None = None) -> int:
        """Count products matching query.

        Args:
            query: OData query object (supports collection translation)

        Returns:
            Number of matching products
        """
        await self._ensure_collections_fetched()

        if query is not None:
            query = self._translate_odata_query(query)

        return await self.odata_client.count_products(query)

    async def search_products_paginated(
        self,
        query: ODataQuery | None = None,
        page_size: int = 100,
        max_pages: int | None = None,
        use_cache: bool = True,
        cache_ttl: int = 3600,
    ) -> list[CDSEProduct]:
        """Search for products with pagination.

        Args:
            query: OData query object (supports collection translation)
            page_size: Number of products per page
            max_pages: Maximum number of pages to retrieve
            use_cache: Whether to use cached results
            cache_ttl: Cache time-to-live in seconds

        Returns:
            List of products
        """
        await self._ensure_collections_fetched()

        if query is not None:
            query = self._translate_odata_query(query)

        return await self.odata_client.search_products_paginated(
            query=query,
            page_size=page_size,
            max_pages=max_pages,
            use_cache=use_cache,
            cache_ttl=cache_ttl,
        )

    # Collection translation utility methods
    def translate_collection_name(self, collection_name: str) -> str:
        """Translate a collection name to CDSE collection ID.

        Args:
            collection_name: User-friendly collection name

        Returns:
            CDSE collection ID
        """
        return self._translate_collection_name(collection_name)

    def translate_odata_filter(self, filter_str: str) -> str:
        """Translate collection names in OData filter strings.

        Args:
            filter_str: OData filter string

        Returns:
            Filter string with translated collection names
        """
        return self._translate_odata_filter(filter_str)

    def get_available_collections(self) -> set[str]:
        """Get available collections from validator cache.

        Returns:
            Set of available collection IDs
        """
        return self.validator.get_cached_collections()

    def get_supported_collection_names(self) -> list[str]:
        """Get all supported collection names.

        Returns:
            List of supported collection names
        """
        return self.translator.get_all_supported_names()

    # Synchronous wrappers
    def search_products_sync(
        self,
        query: ODataQuery | None = None,
        use_cache: bool = True,
        cache_ttl: int = 3600,
    ) -> ProductsResponse:
        """Synchronous wrapper for search_products."""
        return asyncio.run(self.search_products(query, use_cache, cache_ttl))

    def get_product_sync(self, product_id: str) -> CDSEProduct:
        """Synchronous wrapper for get_product."""
        return asyncio.run(self.get_product(product_id))

    def get_product_download_url_sync(self, product_id: str) -> str:
        """Synchronous wrapper for get_product_download_url."""
        return asyncio.run(self.get_product_download_url(product_id))

    def get_product_metadata_sync(self, product_id: str) -> dict[str, Any]:
        """Synchronous wrapper for get_product_metadata."""
        return asyncio.run(self.get_product_metadata(product_id))

    def count_products_sync(self, query: ODataQuery | None = None) -> int:
        """Synchronous wrapper for count_products."""
        return asyncio.run(self.count_products(query))

    def search_products_paginated_sync(
        self,
        query: ODataQuery | None = None,
        page_size: int = 100,
        max_pages: int | None = None,
        use_cache: bool = True,
        cache_ttl: int = 3600,
    ) -> list[CDSEProduct]:
        """Synchronous wrapper for search_products_paginated."""
        return asyncio.run(
            self.search_products_paginated(
                query, page_size, max_pages, use_cache, cache_ttl
            )
        )

    # Additional helper methods for OData-specific collection handling
    def get_legacy_collection_name(self, collection_id: str) -> str:
        """Get legacy OData collection name for a collection ID.

        Args:
            collection_id: CDSE collection ID

        Returns:
            Legacy OData collection name
        """
        # Map STAC collection IDs back to OData legacy names
        legacy_mapping = {
            "sentinel-1-grd": "SENTINEL-1",
            "sentinel-2-l1c": "SENTINEL-2",
            "sentinel-2-l2a": "SENTINEL-2",
            "sentinel-3-olci-1-efr-nrt": "SENTINEL-3",
            "sentinel-3-sl-1-rbt-nrt": "SENTINEL-3",
            "sentinel-5p-l2-no2-offl": "SENTINEL-5P",
            "landsat-8-l1": "LANDSAT-8",
            "landsat-9-l1": "LANDSAT-9",
        }

        return legacy_mapping.get(collection_id, collection_id)

    def build_collection_filter(self, collection_names: list[str]) -> str:
        """Build OData filter for collections.

        Args:
            collection_names: List of collection names

        Returns:
            OData filter string
        """
        if not collection_names:
            return ""

        # Translate collection names
        translated_names = [
            self._translate_collection_name(name) for name in collection_names
        ]

        # For OData, we might need to use legacy names in some cases
        legacy_names = [
            self.get_legacy_collection_name(name) for name in translated_names
        ]

        # Build filter conditions
        if len(legacy_names) == 1:
            return f"Collection/Name eq '{legacy_names[0]}'"
        conditions = [f"Collection/Name eq '{name}'" for name in legacy_names]
        return f"({' or '.join(conditions)})"

    def build_product_type_filter(self, product_types: list[str]) -> str:
        """Build OData filter for product types.

        Args:
            product_types: List of product types

        Returns:
            OData filter string
        """
        if not product_types:
            return ""

        if len(product_types) == 1:
            return f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and att/OData.CSC.StringAttribute/Value eq '{product_types[0]}')"
        conditions = [
            f"att/OData.CSC.StringAttribute/Value eq '{pt}'" for pt in product_types
        ]
        return f"Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType' and ({' or '.join(conditions)}))"
