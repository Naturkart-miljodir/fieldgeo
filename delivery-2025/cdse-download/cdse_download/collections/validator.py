"""Collection validation system for CDSE collections.

This module provides functionality to validate collection IDs against the available
collections in CDSE. It can fetch the list of available collections from both
STAC and OData APIs and cache them for performance.
"""

import asyncio
from typing import Any

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.core.stac import CDSESTACClient
from cdse_download.exceptions import CDSEError


class CollectionValidator:
    """Validator for CDSE collection IDs."""

    def __init__(self, auth: CDSEAuth | None = None):
        """Initialize collection validator.

        Args:
            auth: CDSEAuth instance for authentication
        """
        self.auth = auth or CDSEAuth()
        self._stac_client: CDSESTACClient | None = None
        self._cached_collections: set[str] = set()
        self._cache_initialized = False

    async def _get_stac_client(self) -> CDSESTACClient:
        """Get or create STAC client."""
        if self._stac_client is None:
            self._stac_client = CDSESTACClient(auth=self.auth)
        return self._stac_client

    async def fetch_available_collections(
        self, force_refresh: bool = False
    ) -> set[str]:
        """Fetch available collections from CDSE STAC API.

        Args:
            force_refresh: Force refresh of cached collections

        Returns:
            Set of available collection IDs

        Raises:
            CDSEError: If fetching collections fails
        """
        if self._cache_initialized and not force_refresh:
            logger.debug(
                f"Using cached collections: {len(self._cached_collections)} collections"
            )
            return self._cached_collections.copy()

        logger.debug("Fetching available collections from CDSE STAC API")

        try:
            stac_client = await self._get_stac_client()

            # Get all collections from STAC API
            collections_response = await stac_client.get_collections()

            # Extract collection IDs
            collection_ids = set()
            for collection in collections_response.collections:
                collection_ids.add(collection.id)

            # Cache the results
            self._cached_collections = collection_ids
            self._cache_initialized = True

            logger.info(f"Fetched {len(collection_ids)} collections from CDSE STAC API")
            logger.debug(f"Available collections: {sorted(collection_ids)}")

            return collection_ids.copy()

        except Exception as e:
            logger.error(f"Failed to fetch collections from CDSE STAC API: {e}")
            raise CDSEError(f"Failed to fetch collections: {e}") from e

    def validate_collection(self, collection_id: str) -> bool:
        """Validate collection ID against cached collections.

        Args:
            collection_id: Collection ID to validate

        Returns:
            True if collection is valid, False otherwise

        Raises:
            CDSEError: If collections cache is not initialized (fail closed)
        """
        if not self._cache_initialized:
            logger.error(
                "Collections cache not initialized - cannot validate collection. "
                "Call fetch_available_collections() first or use validate_collection_async() with auto_fetch=True"
            )
            raise CDSEError(
                "Collections cache not initialized. Cannot validate collection ID. "
                "This is a security measure to prevent invalid collections from being accepted. "
                "Please call fetch_available_collections() first or use validate_collection_async() with auto_fetch=True."
            )

        is_valid = collection_id in self._cached_collections
        logger.debug(
            f"Collection '{collection_id}' validation: {'valid' if is_valid else 'invalid'}"
        )
        return is_valid

    async def validate_collection_async(
        self, collection_id: str, auto_fetch: bool = True
    ) -> bool:
        """Validate collection ID asynchronously.

        Args:
            collection_id: Collection ID to validate
            auto_fetch: Automatically fetch collections if cache not initialized

        Returns:
            True if collection is valid, False otherwise

        Raises:
            CDSEError: If collections cache is not initialized and auto_fetch is False,
                      or if fetching collections fails
        """
        if not self._cache_initialized:
            if auto_fetch:
                logger.debug("Collections cache not initialized, auto-fetching...")
                await self.fetch_available_collections()
            else:
                logger.error(
                    "Collections cache not initialized and auto_fetch=False - cannot validate collection"
                )
                raise CDSEError(
                    "Collections cache not initialized and auto_fetch is False. "
                    "Cannot validate collection ID. Either set auto_fetch=True or call "
                    "fetch_available_collections() first."
                )

        return self.validate_collection(collection_id)

    def validate_multiple_collections(
        self, collection_ids: list[str]
    ) -> dict[str, bool]:
        """Validate multiple collection IDs.

        Args:
            collection_ids: List of collection IDs to validate

        Returns:
            Dictionary mapping collection IDs to validation results

        Raises:
            CDSEError: If collections cache is not initialized (fail closed)
        """
        # Check cache once before validating all collections
        if not self._cache_initialized:
            logger.error(
                "Collections cache not initialized - cannot validate collections. "
                "Call fetch_available_collections() first or use validate_multiple_collections_async() with auto_fetch=True"
            )
            raise CDSEError(
                "Collections cache not initialized. Cannot validate collection IDs. "
                "This is a security measure to prevent invalid collections from being accepted. "
                "Please call fetch_available_collections() first or use validate_multiple_collections_async() with auto_fetch=True."
            )

        results = {}
        for collection_id in collection_ids:
            # We know cache is initialized, so this won't raise an exception
            results[collection_id] = collection_id in self._cached_collections
            logger.debug(
                f"Collection '{collection_id}' validation: {'valid' if results[collection_id] else 'invalid'}"
            )
        return results

    async def validate_multiple_collections_async(
        self, collection_ids: list[str], auto_fetch: bool = True
    ) -> dict[str, bool]:
        """Validate multiple collection IDs asynchronously.

        Args:
            collection_ids: List of collection IDs to validate
            auto_fetch: Automatically fetch collections if cache not initialized

        Returns:
            Dictionary mapping collection IDs to validation results

        Raises:
            CDSEError: If collections cache is not initialized and auto_fetch is False,
                      or if fetching collections fails
        """
        if not self._cache_initialized:
            if auto_fetch:
                logger.debug("Collections cache not initialized, auto-fetching...")
                await self.fetch_available_collections()
            else:
                logger.error(
                    "Collections cache not initialized and auto_fetch=False - cannot validate collections"
                )
                raise CDSEError(
                    "Collections cache not initialized and auto_fetch is False. "
                    "Cannot validate collection IDs. Either set auto_fetch=True or call "
                    "fetch_available_collections() first."
                )

        return self.validate_multiple_collections(collection_ids)

    def get_cached_collections(self) -> set[str]:
        """Get cached collection IDs.

        Returns:
            Set of cached collection IDs
        """
        return self._cached_collections.copy()

    def is_cache_initialized(self) -> bool:
        """Check if collections cache is initialized.

        Returns:
            True if cache is initialized, False otherwise
        """
        return self._cache_initialized

    def clear_cache(self) -> None:
        """Clear the collections cache."""
        self._cached_collections.clear()
        self._cache_initialized = False
        logger.debug("Collections cache cleared")

    async def get_collections_by_mission(self, mission: str) -> list[str]:
        """Get all collections for a specific mission.

        Args:
            mission: Mission name (e.g., 'sentinel-1', 'landsat-8')

        Returns:
            List of collection IDs for the mission
        """
        if not self._cache_initialized:
            await self.fetch_available_collections()

        mission_lower = mission.lower()
        matching_collections = []

        for collection_id in self._cached_collections:
            if collection_id.startswith(mission_lower):
                matching_collections.append(collection_id)

        logger.debug(
            f"Found {len(matching_collections)} collections for mission '{mission}'"
        )
        return sorted(matching_collections)

    async def get_collection_metadata(
        self, collection_id: str
    ) -> dict[str, Any] | None:
        """Get metadata for a specific collection.

        Args:
            collection_id: Collection ID

        Returns:
            Collection metadata or None if not found
        """
        try:
            stac_client = await self._get_stac_client()
            collection = await stac_client.get_collection(collection_id)

            return {
                "id": collection.id,
                "title": collection.title,
                "description": collection.description,
                "license": collection.license,
                "extent": collection.extent.to_dict()
                if hasattr(collection.extent, "to_dict")
                else collection.extent,
                "summaries": collection.summaries,
                "item_count": collection.item_count,
                "keywords": collection.keywords,
                "providers": [
                    provider.to_dict() if hasattr(provider, "to_dict") else provider
                    for provider in collection.providers
                ]
                if collection.providers
                else [],
            }
        except Exception as e:
            logger.error(
                f"Failed to get metadata for collection '{collection_id}': {e}"
            )
            return None

    def get_suggested_collections(self, partial_name: str) -> list[str]:
        """Get suggested collections based on partial name.

        Args:
            partial_name: Partial collection name

        Returns:
            List of suggested collection IDs

        Raises:
            CDSEError: If collections cache is not initialized (fail closed)
        """
        if not self._cache_initialized:
            logger.error(
                "Collections cache not initialized - cannot suggest collections. "
                "Call fetch_available_collections() first"
            )
            raise CDSEError(
                "Collections cache not initialized. Cannot suggest collections. "
                "This is a security measure to prevent invalid collections from being suggested. "
                "Please call fetch_available_collections() first."
            )

        partial_lower = partial_name.lower()
        suggestions = []

        for collection_id in self._cached_collections:
            if partial_lower in collection_id.lower():
                suggestions.append(collection_id)

        return sorted(suggestions)

    # Synchronous wrappers for backward compatibility
    def fetch_available_collections_sync(self, force_refresh: bool = False) -> set[str]:
        """Synchronous wrapper for fetch_available_collections."""
        return asyncio.run(
            self.fetch_available_collections(force_refresh=force_refresh)
        )

    def validate_collection_sync(
        self, collection_id: str, auto_fetch: bool = True
    ) -> bool:
        """Synchronous wrapper for validate_collection_async."""
        return asyncio.run(
            self.validate_collection_async(collection_id, auto_fetch=auto_fetch)
        )

    def validate_multiple_collections_sync(
        self, collection_ids: list[str], auto_fetch: bool = True
    ) -> dict[str, bool]:
        """Synchronous wrapper for validate_multiple_collections_async."""
        return asyncio.run(
            self.validate_multiple_collections_async(
                collection_ids, auto_fetch=auto_fetch
            )
        )

    def get_collections_by_mission_sync(self, mission: str) -> list[str]:
        """Synchronous wrapper for get_collections_by_mission."""
        return asyncio.run(self.get_collections_by_mission(mission))

    def get_collection_metadata_sync(self, collection_id: str) -> dict[str, Any] | None:
        """Synchronous wrapper for get_collection_metadata."""
        return asyncio.run(self.get_collection_metadata(collection_id))


# Global validator instance
_validator: CollectionValidator | None = None


def get_validator(auth: CDSEAuth | None = None) -> CollectionValidator:
    """Get the global validator instance.

    Args:
        auth: CDSEAuth instance for authentication

    Returns:
        CollectionValidator instance
    """
    global _validator
    if _validator is None:
        _validator = CollectionValidator(auth=auth)
    return _validator


async def fetch_available_collections(
    auth: CDSEAuth | None = None, force_refresh: bool = False
) -> set[str]:
    """Fetch available collections from CDSE.

    Args:
        auth: CDSEAuth instance for authentication
        force_refresh: Force refresh of cached collections

    Returns:
        Set of available collection IDs
    """
    validator = get_validator(auth)
    return await validator.fetch_available_collections(force_refresh=force_refresh)


def validate_collection(
    collection_id: str, auth: CDSEAuth | None = None, auto_fetch: bool = True
) -> bool:
    """Validate collection ID.

    Args:
        collection_id: Collection ID to validate
        auth: CDSEAuth instance for authentication
        auto_fetch: Automatically fetch collections if cache not initialized

    Returns:
        True if collection is valid, False otherwise
    """
    validator = get_validator(auth)
    return validator.validate_collection_sync(collection_id, auto_fetch=auto_fetch)


def validate_multiple_collections(
    collection_ids: list[str], auth: CDSEAuth | None = None, auto_fetch: bool = True
) -> dict[str, bool]:
    """Validate multiple collection IDs.

    Args:
        collection_ids: List of collection IDs to validate
        auth: CDSEAuth instance for authentication
        auto_fetch: Automatically fetch collections if cache not initialized

    Returns:
        Dictionary mapping collection IDs to validation results
    """
    validator = get_validator(auth)
    return validator.validate_multiple_collections_sync(
        collection_ids, auto_fetch=auto_fetch
    )


def get_collections_by_mission(mission: str, auth: CDSEAuth | None = None) -> list[str]:
    """Get all collections for a specific mission.

    Args:
        mission: Mission name (e.g., 'sentinel-1', 'landsat-8')
        auth: CDSEAuth instance for authentication

    Returns:
        List of collection IDs for the mission
    """
    validator = get_validator(auth)
    return validator.get_collections_by_mission_sync(mission)


def get_collection_metadata(
    collection_id: str, auth: CDSEAuth | None = None
) -> dict[str, Any] | None:
    """Get metadata for a specific collection.

    Args:
        collection_id: Collection ID
        auth: CDSEAuth instance for authentication

    Returns:
        Collection metadata or None if not found
    """
    validator = get_validator(auth)
    return validator.get_collection_metadata_sync(collection_id)
