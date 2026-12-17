"""STAC API client with integrated collection translation.

This module provides a wrapper around the STAC client that automatically
translates user-friendly collection names to CDSE collection IDs.
"""

from typing import Any

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.collections.translator import get_translator
from cdse_download.collections.validator import get_validator
from cdse_download.config import CacheConfig
from cdse_download.core.stac import CDSESTACClient
from cdse_download.models.stac import STACCollection
from cdse_download.models.stac import STACCollectionsResponse
from cdse_download.models.stac import STACConformance
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.stac import STACLandingPage
from cdse_download.models.stac import STACSearchQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class CDSESTACTranslatedClient:
    """STAC API client with collection translation support.

    This wrapper provides automatic translation of user-friendly collection names
    to CDSE collection IDs, while maintaining backward compatibility with existing code.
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
        """Initialize CDSE STAC client with translation support.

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
        # Initialize base STAC client
        self.stac_client = CDSESTACClient(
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

    def _translate_collection_id(self, collection_id: str) -> str:
        """Translate a single collection ID.

        Args:
            collection_id: Collection ID to translate

        Returns:
            Translated collection ID
        """
        if not self.enable_translation:
            return collection_id

        try:
            translated_id = self.translator.translate(collection_id)
            if translated_id != collection_id:
                logger.debug(
                    f"Translated collection: '{collection_id}' -> '{translated_id}'"
                )
            return translated_id
        except ValueError as e:
            logger.warning(f"Failed to translate collection '{collection_id}': {e}")
            return collection_id

    def _translate_collection_ids(self, collection_ids: list[str]) -> list[str]:
        """Translate a list of collection IDs.

        Args:
            collection_ids: List of collection IDs to translate

        Returns:
            List of translated collection IDs
        """
        if not self.enable_translation:
            return collection_ids

        translated_ids = []
        for collection_id in collection_ids:
            translated_ids.append(self._translate_collection_id(collection_id))
        return translated_ids

    def _translate_search_query(self, query: STACSearchQuery) -> STACSearchQuery:
        """Translate collection IDs in a search query.

        Args:
            query: Search query to translate

        Returns:
            Search query with translated collection IDs
        """
        if not self.enable_translation or not query.collections:
            return query

        # Create a copy of the query to avoid modifying the original
        return STACSearchQuery(
            collections=self._translate_collection_ids(query.collections),
            bbox=query.bbox,
            datetime=query.datetime,
            limit=query.limit,
            query=query.query,
            sortby=query.sortby,
            fields=query.fields,
            ids=query.ids,
            intersects=query.intersects,
            start_datetime=query.start_datetime,
            end_datetime=query.end_datetime,
            filter=query.filter,
            offset=query.offset,
        )

    # Pass-through methods to underlying STAC client
    async def get_landing_page(self) -> STACLandingPage:
        """Get STAC API landing page."""
        return await self.stac_client.get_landing_page()

    async def get_conformance(self) -> STACConformance:
        """Get STAC API conformance declaration."""
        return await self.stac_client.get_conformance()

    async def get_collections(
        self,
        limit: int | None = None,
        offset: int | None = None,
    ) -> STACCollectionsResponse:
        """Get all available collections."""
        return await self.stac_client.get_collections(limit=limit, offset=offset)

    async def get_collection(self, collection_id: str) -> STACCollection:
        """Get a specific collection by ID.

        Args:
            collection_id: Collection identifier (supports translation)

        Returns:
            STAC collection object
        """
        await self._ensure_collections_fetched()
        translated_id = self._translate_collection_id(collection_id)
        return await self.stac_client.get_collection(translated_id)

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
            collection_id: Collection identifier (supports translation)
            limit: Maximum number of items to return
            offset: Number of items to skip
            bbox: Bounding box filter [west, south, east, north]
            datetime_filter: Datetime filter (ISO 8601)
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        await self._ensure_collections_fetched()
        translated_id = self._translate_collection_id(collection_id)
        return await self.stac_client.get_collection_items(
            collection_id=translated_id,
            limit=limit,
            offset=offset,
            bbox=bbox,
            datetime_filter=datetime_filter,
            **kwargs,
        )

    async def get_item(self, collection_id: str, item_id: str) -> STACItem:
        """Get a specific item from a collection.

        Args:
            collection_id: Collection identifier (supports translation)
            item_id: Item identifier

        Returns:
            STAC item object
        """
        await self._ensure_collections_fetched()
        translated_id = self._translate_collection_id(collection_id)
        return await self.stac_client.get_item(translated_id, item_id)

    async def search_items(
        self,
        query: STACSearchQuery | None = None,
        use_post: bool = False,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for items using STAC API search.

        Args:
            query: STAC search query object (collections support translation)
            use_post: Use POST method for complex queries
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        await self._ensure_collections_fetched()

        if query is not None:
            query = self._translate_search_query(query)

        # Handle collections in kwargs
        if "collections" in kwargs and self.enable_translation:
            kwargs["collections"] = self._translate_collection_ids(
                kwargs["collections"]
            )

        return await self.stac_client.search_items(
            query=query, use_post=use_post, **kwargs
        )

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
            bbox: Bounding box for spatial filter
            collections: List of collection IDs (supports translation)
            datetime_filter: Datetime filter (ISO 8601)
            limit: Maximum number of items to return
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        await self._ensure_collections_fetched()

        if collections is not None:
            collections = self._translate_collection_ids(collections)

        return await self.stac_client.search_api.search_items_by_bbox(
            bbox=bbox,
            collections=collections,
            datetime_filter=datetime_filter,
            limit=limit,
            **kwargs,
        )

    async def search_items_by_geometry(
        self,
        geometry: dict[str, Any],
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for items within a geometry.

        Args:
            geometry: GeoJSON geometry for spatial filter
            collections: List of collection IDs (supports translation)
            datetime_filter: Datetime filter (ISO 8601)
            limit: Maximum number of items to return
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        await self._ensure_collections_fetched()

        if collections is not None:
            collections = self._translate_collection_ids(collections)

        return await self.stac_client.search_api.search_items_by_geometry(
            geometry=geometry,
            collections=collections,
            datetime_filter=datetime_filter,
            limit=limit,
            **kwargs,
        )

    async def search_items_by_temporal_extent(
        self,
        temporal_extent: TemporalExtent,
        collections: list[str] | None = None,
        bbox: BoundingBox | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Search for items within a temporal extent.

        Args:
            temporal_extent: Temporal extent for temporal filter
            collections: List of collection IDs (supports translation)
            bbox: Bounding box for spatial filter
            limit: Maximum number of items to return
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        await self._ensure_collections_fetched()

        if collections is not None:
            collections = self._translate_collection_ids(collections)

        return await self.stac_client.search_api.search_items_by_temporal_extent(
            temporal_extent=temporal_extent,
            collections=collections,
            bbox=bbox,
            limit=limit,
            **kwargs,
        )

    # Collection translation utility methods
    def translate_collection_name(self, collection_name: str) -> str:
        """Translate a collection name to CDSE collection ID.

        Args:
            collection_name: User-friendly collection name

        Returns:
            CDSE collection ID
        """
        return self._translate_collection_id(collection_name)

    def translate_multiple_collection_names(
        self, collection_names: list[str]
    ) -> list[str]:
        """Translate multiple collection names to CDSE collection IDs.

        Args:
            collection_names: List of user-friendly collection names

        Returns:
            List of CDSE collection IDs
        """
        return self._translate_collection_ids(collection_names)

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
    def get_landing_page_sync(self) -> STACLandingPage:
        """Synchronous wrapper for get_landing_page."""
        return self.stac_client.sync_wrappers.get_landing_page()

    def get_conformance_sync(self) -> STACConformance:
        """Synchronous wrapper for get_conformance."""
        return self.stac_client.sync_wrappers.get_conformance()

    def get_collections_sync(
        self,
        limit: int | None = None,
        offset: int | None = None,
    ) -> STACCollectionsResponse:
        """Synchronous wrapper for get_collections."""
        return self.stac_client.sync_wrappers.get_collections(
            limit=limit, offset=offset
        )

    def get_collection_sync(self, collection_id: str) -> STACCollection:
        """Synchronous wrapper for get_collection."""
        import asyncio

        return asyncio.run(self.get_collection(collection_id))

    def get_collection_items_sync(
        self,
        collection_id: str,
        limit: int | None = None,
        offset: int | None = None,
        bbox: list[float] | None = None,
        datetime_filter: str | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for get_collection_items."""
        import asyncio

        return asyncio.run(
            self.get_collection_items(
                collection_id=collection_id,
                limit=limit,
                offset=offset,
                bbox=bbox,
                datetime_filter=datetime_filter,
                **kwargs,
            )
        )

    def get_item_sync(self, collection_id: str, item_id: str) -> STACItem:
        """Synchronous wrapper for get_item."""
        import asyncio

        return asyncio.run(self.get_item(collection_id, item_id))

    def search_items_sync(
        self,
        query: STACSearchQuery | None = None,
        use_post: bool = False,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items."""
        import asyncio

        return asyncio.run(self.search_items(query=query, use_post=use_post, **kwargs))

    def search_items_by_bbox_sync(
        self,
        bbox: BoundingBox,
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items_by_bbox."""
        import asyncio

        return asyncio.run(
            self.search_items_by_bbox(
                bbox=bbox,
                collections=collections,
                datetime_filter=datetime_filter,
                limit=limit,
                **kwargs,
            )
        )

    def search_items_by_geometry_sync(
        self,
        geometry: dict[str, Any],
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items_by_geometry."""
        import asyncio

        return asyncio.run(
            self.search_items_by_geometry(
                geometry=geometry,
                collections=collections,
                datetime_filter=datetime_filter,
                limit=limit,
                **kwargs,
            )
        )

    def search_items_by_temporal_extent_sync(
        self,
        temporal_extent: TemporalExtent,
        collections: list[str] | None = None,
        bbox: BoundingBox | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items_by_temporal_extent."""
        import asyncio

        return asyncio.run(
            self.search_items_by_temporal_extent(
                temporal_extent=temporal_extent,
                collections=collections,
                bbox=bbox,
                limit=limit,
                **kwargs,
            )
        )
