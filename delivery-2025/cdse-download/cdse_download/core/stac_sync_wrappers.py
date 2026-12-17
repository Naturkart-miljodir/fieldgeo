"""Synchronous wrappers for STAC API functionality.

This module provides synchronous wrappers for async STAC API methods
to maintain backward compatibility.
"""

import asyncio
from typing import Any

from cdse_download.models.stac import STACCollection
from cdse_download.models.stac import STACCollectionsResponse
from cdse_download.models.stac import STACConformance
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.stac import STACLandingPage
from cdse_download.models.stac import STACSearchQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class STACSyncWrappers:
    """Synchronous wrappers for STAC API methods."""

    def __init__(self, stac_client):
        """Initialize sync wrappers.

        Args:
            stac_client: The async STAC client instance
        """
        self.stac_client = stac_client

    def get_landing_page_sync(self) -> STACLandingPage:
        """Synchronous wrapper for get_landing_page method.

        Returns:
            STAC landing page object
        """
        return asyncio.run(self.stac_client.get_landing_page())

    def get_conformance_sync(self) -> STACConformance:
        """Synchronous wrapper for get_conformance method.

        Returns:
            STAC conformance object
        """
        return asyncio.run(self.stac_client.get_conformance())

    def get_collections_sync(
        self,
        limit: int | None = None,
        offset: int | None = None,
    ) -> STACCollectionsResponse:
        """Synchronous wrapper for get_collections method.

        Args:
            limit: Maximum number of collections to return
            offset: Number of collections to skip

        Returns:
            STAC collections response
        """
        return asyncio.run(self.stac_client.get_collections(limit, offset))

    def get_collection_sync(self, collection_id: str) -> STACCollection:
        """Synchronous wrapper for get_collection method.

        Args:
            collection_id: Collection identifier

        Returns:
            STAC collection object
        """
        return asyncio.run(self.stac_client.get_collection(collection_id))

    def get_collection_items_sync(
        self,
        collection_id: str,
        limit: int | None = None,
        offset: int | None = None,
        bbox: list[float] | None = None,
        datetime_filter: str | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for get_collection_items method.

        Args:
            collection_id: Collection identifier
            limit: Maximum number of items to return
            offset: Number of items to skip
            bbox: Bounding box filter [west, south, east, north]
            datetime_filter: Datetime filter (ISO 8601)
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        return asyncio.run(
            self.stac_client.get_collection_items(
                collection_id,
                limit,
                offset,
                bbox,
                datetime_filter,
                **kwargs,
            ),
        )

    def get_item_sync(self, collection_id: str, item_id: str) -> STACItem:
        """Synchronous wrapper for get_item method.

        Args:
            collection_id: Collection identifier
            item_id: Item identifier

        Returns:
            STAC item object
        """
        return asyncio.run(self.stac_client.get_item(collection_id, item_id))

    def search_items_sync(
        self,
        query: STACSearchQuery | None = None,
        use_post: bool = False,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items method.

        Args:
            query: STAC search query object
            use_post: Use POST method for complex queries
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        return asyncio.run(self.stac_client.search_items(query, use_post, **kwargs))

    def search_items_by_bbox_sync(
        self,
        bbox: BoundingBox,
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items_by_bbox method.

        Args:
            bbox: Bounding box to search within
            collections: List of collection IDs to search
            datetime_filter: Datetime filter (ISO 8601)
            limit: Maximum number of items to return
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        return asyncio.run(
            self.stac_client.search_items_by_bbox(
                bbox,
                collections,
                datetime_filter,
                limit,
                **kwargs,
            ),
        )

    def search_items_by_temporal_extent_sync(
        self,
        temporal_extent: TemporalExtent,
        collections: list[str] | None = None,
        bbox: list[float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items_by_temporal_extent method.

        Args:
            temporal_extent: Temporal extent to search within
            collections: List of collection IDs to search
            bbox: Bounding box filter [west, south, east, north]
            limit: Maximum number of items to return
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        return asyncio.run(
            self.stac_client.search_items_by_temporal_extent(
                temporal_extent,
                collections,
                bbox,
                limit,
                **kwargs,
            ),
        )

    def search_items_by_geometry_sync(
        self,
        geometry: dict[str, Any],
        collections: list[str] | None = None,
        datetime_filter: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> STACItemCollection:
        """Synchronous wrapper for search_items_by_geometry method.

        Args:
            geometry: GeoJSON geometry object
            collections: List of collection IDs to search
            datetime_filter: Datetime filter (ISO 8601)
            limit: Maximum number of items to return
            **kwargs: Additional query parameters

        Returns:
            STAC item collection
        """
        return asyncio.run(
            self.stac_client.search_items_by_geometry(
                geometry,
                collections,
                datetime_filter,
                limit,
                **kwargs,
            ),
        )

    def search_items_paged_sync(
        self,
        query: STACSearchQuery | None = None,
        page_size: int = 100,
        max_pages: int | None = None,
        **kwargs: Any,
    ) -> list[STACItem]:
        """Synchronous wrapper for search_items_paged method.

        Args:
            query: STAC search query object
            page_size: Number of items per page
            max_pages: Maximum number of pages to retrieve (None for all)
            **kwargs: Additional query parameters

        Returns:
            List of all items across pages
        """
        return asyncio.run(
            self.stac_client.search_items_paged(query, page_size, max_pages, **kwargs),
        )


def create_sync_wrappers(stac_client) -> STACSyncWrappers:
    """Create synchronous wrappers for a STAC client.

    Args:
        stac_client: The async STAC client instance

    Returns:
        Synchronous wrappers instance
    """
    return STACSyncWrappers(stac_client)
