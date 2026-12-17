"""Dataset discovery using STAC catalog.

This module provides the MspcDatasetSearch class for discovering available
collections and datasets in the Microsoft Planetary Computer STAC catalog
as specified in section 2.3.
"""

from typing import Any
from pystac_client import Client
from loguru import logger
import time

from .exceptions import MspcConnectionError, MspcQueryError
from .catalog import CatalogWalker
from .emoji_utils import get_link_emoji


class MspcDatasetSearch:
    """Dataset discovery using STAC catalog.

    This class provides comprehensive dataset discovery capabilities including:
    - Full-text search across collection metadata
    - License information extraction and standardization
    - Popular collections identification
    - Detailed collection metadata retrieval

    Examples:
        Basic search:
        >>> search = MspcDatasetSearch()
        >>> collections = search.search_collections(keyword="sentinel")
        >>> for col in collections:
        ...     print(f"{col['id']}: {col['title']}")

        Search with license information:
        >>> collections = search.search_collections(
        ...     keyword="landsat",
        ...     show_license=True
        ... )

        Get popular collections:
        >>> popular = search.list_popular_collections()

        Get detailed collection info:
        >>> info = search.get_collection_info("sentinel-2-l2a")
    """

    DEFAULT_ENDPOINT = "https://planetarycomputer.microsoft.com/api/stac/v1"

    # Popular collections commonly used in Earth observation workflows
    POPULAR_COLLECTIONS = [
        "sentinel-2-l2a",  # Sentinel-2 Level 2A
        "landsat-c2-l2",  # Landsat Collection 2 Level 2
        "sentinel-1-grd",  # Sentinel-1 Ground Range Detected
        "modis-09ga-061",  # MODIS Surface Reflectance Daily Global
        "modis-13q1-061",  # MODIS Vegetation Indices 16-Day Global
        "terraclimate",  # TerraClimate Monthly Climate Data
        "sentinel-2-l1c",  # Sentinel-2 Level 1C
        "landsat-c2-l1",  # Landsat Collection 2 Level 1
        "naip",  # National Agriculture Imagery Program
        "nasadem",  # NASA Digital Elevation Model
    ]

    # Collection type mapping for filtering
    COLLECTION_TYPES = {
        "optical": ["sentinel-2", "landsat", "modis", "naip", "planet"],
        "sar": ["sentinel-1", "alos"],
        "climate": ["terraclimate", "era5", "daymet"],
        "elevation": ["nasadem", "cop", "srtm", "dem"],
        "radar": ["sentinel-1", "alos"],
        "thermal": ["landsat", "modis", "aster"],
        "hyperspectral": ["emit", "aviris"],
    }

    def __init__(self, endpoint: str | None = None) -> None:
        """Initialize search client.

        Args:
            endpoint: STAC API endpoint URL. Defaults to Microsoft Planetary Computer.

        Examples:
            >>> # Default Microsoft Planetary Computer endpoint
            >>> search = MspcDatasetSearch()

            >>> # Custom STAC endpoint
            >>> search = MspcDatasetSearch("https://custom-stac.example.com/v1")
        """
        self.endpoint = endpoint or self.DEFAULT_ENDPOINT
        self._client: Client | None = None
        self._collections_cache: list[dict[str, Any]] | None = None
        self._catalog_walker: CatalogWalker | None = None

        logger.debug(f"Initialized MspcDatasetSearch with endpoint: {self.endpoint}")

    def _get_client(self) -> Client:
        """Get STAC client, connecting if necessary.

        Returns:
            Connected pystac_client.Client instance.

        Raises:
            MspcConnectionError: If connection cannot be established.
        """
        if self._client is None:
            try:
                logger.debug(f"Connecting to STAC API at {self.endpoint}")
                self._client = Client.open(self.endpoint)

                # Test connection
                start_time = time.time()
                collections_list = list(self._client.get_collections())
                connection_time = time.time() - start_time

                logger.info(
                    f"Connected to {self.endpoint} "
                    f"({len(collections_list)} collections, {connection_time:.2f}s)"
                )

            except Exception as e:
                error_msg = f"Failed to connect to {self.endpoint}: {e}"
                logger.error(error_msg)
                raise MspcConnectionError(error_msg) from e

        return self._client

    @property
    def catalog_walker(self) -> CatalogWalker:
        """Get catalog walker for nested discovery."""
        if self._catalog_walker is None:
            self._catalog_walker = CatalogWalker(self.endpoint)
        return self._catalog_walker

    def _get_all_collections(self) -> list[dict[str, Any]]:
        """Get all collections, using cache when possible.

        Returns:
            List of collection metadata dictionaries.
        """
        if self._collections_cache is not None:
            return self._collections_cache

        try:
            logger.debug("Fetching all collections from STAC API")
            start_time = time.time()
            client = self._get_client()
            collections = list(client.get_collections())
            fetch_time = time.time() - start_time

            # Convert to dictionary format and cache
            self._collections_cache = [col.to_dict() for col in collections]

            logger.info(f"Retrieved {len(collections)} collections ({fetch_time:.2f}s)")
            return self._collections_cache

        except Exception as e:
            error_msg = f"Failed to retrieve collections: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

    def search_collections(
        self,
        keyword: str | None = None,
        collection_type: str | None = None,
        max_results: int = 50,
        show_license: bool = True,
    ) -> list[dict[str, Any]]:
        """Search available collections with license information.

        Performs full-text search across collection metadata including title,
        description, and keywords. Optionally filters by collection type and
        includes license information for each result.

        Args:
            keyword: Search term to match against collection metadata.
            collection_type: Filter by collection type (optical, sar, climate, elevation, etc.).
            max_results: Maximum number of results to return.
            show_license: Include license information in results.

        Returns:
            List of collection dictionaries with metadata and optional license info.

        Examples:
            >>> search = MspcDatasetSearch()

            >>> # Basic keyword search
            >>> collections = search.search_collections(keyword="sentinel")

            >>> # Search with type filter
            >>> optical = search.search_collections(
            ...     keyword="landsat",
            ...     collection_type="optical",
            ...     max_results=10
            ... )

            >>> # Search with license information
            >>> collections = search.search_collections(
            ...     keyword="climate",
            ...     show_license=True
            ... )
        """
        logger.debug(
            f"Searching collections: keyword='{keyword}', type='{collection_type}', max={max_results}"
        )

        try:
            # Get all available collections
            all_collections = self._get_all_collections()
            results = []

            for collection in all_collections:
                # Apply keyword filter if specified
                if keyword and not self._matches_keyword(collection, keyword):
                    continue

                # Apply collection type filter if specified
                if collection_type and not self._matches_type(
                    collection, collection_type
                ):
                    continue

                # Prepare result dictionary
                result = {
                    "id": collection.get("id", ""),
                    "title": collection.get("title", collection.get("id", "")),
                    "description": collection.get("description", ""),
                    "keywords": collection.get("keywords", []),
                    "providers": [
                        p.get("name", "") for p in collection.get("providers", [])
                    ],
                    "temporal_extent": self._extract_temporal_extent(collection),
                    "spatial_extent": self._extract_spatial_extent(collection),
                }

                # Add license information if requested
                if show_license:
                    result["license_info"] = self.get_license_info(collection)

                results.append(result)

                # Check max results limit
                if len(results) >= max_results:
                    break

            logger.info(f"Found {len(results)} matching collections")
            return results

        except Exception as e:
            error_msg = f"Collection search failed: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

    def _matches_keyword(self, collection: dict[str, Any], keyword: str) -> bool:
        """Check if collection matches the search keyword.

        Performs case-insensitive search across collection title, description,
        ID, and keywords.

        Args:
            collection: Collection metadata dictionary.
            keyword: Search term to match.

        Returns:
            True if collection matches keyword, False otherwise.
        """
        keyword_lower = keyword.lower()

        # Search in collection ID
        if keyword_lower in collection.get("id", "").lower():
            return True

        # Search in title
        if keyword_lower in collection.get("title", "").lower():
            return True

        # Search in description
        if keyword_lower in collection.get("description", "").lower():
            return True

        # Search in keywords
        for kw in collection.get("keywords", []):
            if keyword_lower in str(kw).lower():
                return True

        # Search in provider names
        for provider in collection.get("providers", []):
            if keyword_lower in provider.get("name", "").lower():
                return True

        return False

    def _matches_type(self, collection: dict[str, Any], collection_type: str) -> bool:
        """Check if collection matches the specified type.

        Args:
            collection: Collection metadata dictionary.
            collection_type: Type to match against (optical, sar, climate, etc.).

        Returns:
            True if collection matches type, False otherwise.
        """
        if collection_type not in self.COLLECTION_TYPES:
            logger.warning(f"Unknown collection type: {collection_type}")
            return False

        collection_id = collection.get("id", "").lower()
        type_patterns = self.COLLECTION_TYPES[collection_type]

        # Check if collection ID contains any of the type patterns
        for pattern in type_patterns:
            if pattern.lower() in collection_id:
                return True

        # Also check keywords for type matches
        keywords = [str(kw).lower() for kw in collection.get("keywords", [])]
        for pattern in type_patterns:
            if any(pattern.lower() in kw for kw in keywords):
                return True

        return False

    def _extract_temporal_extent(
        self, collection: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Extract temporal extent from collection metadata.

        Args:
            collection: Collection metadata dictionary.

        Returns:
            Dictionary with start and end dates, or None if not available.
        """
        try:
            extent = collection.get("extent", {})
            temporal = extent.get("temporal", {})
            intervals = temporal.get("interval", [])

            if intervals and len(intervals) > 0 and len(intervals[0]) >= 2:
                interval = intervals[0]
                return {"start": interval[0], "end": interval[1]}
        except Exception as e:
            logger.debug(f"Failed to extract temporal extent: {e}")

        return None

    def _extract_spatial_extent(
        self, collection: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Extract spatial extent from collection metadata.

        Args:
            collection: Collection metadata dictionary.

        Returns:
            Dictionary with bounding box coordinates, or None if not available.
        """
        try:
            extent = collection.get("extent", {})
            spatial = extent.get("spatial", {})
            bbox = spatial.get("bbox", [])

            if bbox and len(bbox) > 0 and len(bbox[0]) >= 4:
                bbox_coords = bbox[0]
                return {
                    "west": bbox_coords[0],
                    "south": bbox_coords[1],
                    "east": bbox_coords[2],
                    "north": bbox_coords[3],
                }
        except Exception as e:
            logger.debug(f"Failed to extract spatial extent: {e}")

        return None

    def get_collection_info(
        self, collection_id: str, include_sample_items: bool = False
    ) -> dict[str, Any]:
        """Get detailed collection metadata including license details.

        Retrieves comprehensive metadata for a specific collection including
        detailed license information, asset descriptions, and sample item data.

        Args:
            collection_id: STAC collection identifier (e.g., "sentinel-2-l2a").

        Returns:
            Dictionary with detailed collection information including license.

        Raises:
            MspcQueryError: If collection is not found or retrieval fails.

        Examples:
            >>> search = MspcDatasetSearch()
            >>> info = search.get_collection_info("sentinel-2-l2a")
            >>> print(f"License: {info['license_info']['license']}")
            >>> print(f"Assets: {list(info['assets'].keys())}")
        """
        logger.debug(f"Getting detailed info for collection: {collection_id}")

        try:
            client = self._get_client()

            # Get collection metadata directly from API
            start_time = time.time()
            collection = client.get_collection(collection_id)
            fetch_time = time.time() - start_time

            collection_dict = collection.to_dict()

            # Build comprehensive result
            result = {
                "id": collection_dict.get("id", ""),
                "title": collection_dict.get("title", collection_dict.get("id", "")),
                "description": collection_dict.get("description", ""),
                "keywords": collection_dict.get("keywords", []),
                "providers": collection_dict.get("providers", []),
                "license": collection_dict.get("license", ""),
                "temporal_extent": self._extract_temporal_extent(collection_dict),
                "spatial_extent": self._extract_spatial_extent(collection_dict),
                "assets": collection_dict.get("assets", {}),
                "summaries": collection_dict.get("summaries", {}),
                "stac_version": collection_dict.get("stac_version", ""),
                "stac_extensions": collection_dict.get("stac_extensions", []),
                "links": collection_dict.get("links", []),
                "license_info": self.get_license_info(collection_dict),
                "fetch_time": fetch_time,
            }

            # Add sample item information if available (optional for performance)
            if include_sample_items:
                try:
                    sample_items = self._get_sample_items(collection_id, limit=3)
                    if sample_items:
                        result["sample_items"] = sample_items
                except Exception as e:
                    logger.debug(f"Failed to get sample items: {e}")
                    result["sample_items"] = []
            else:
                result["sample_items"] = []

            logger.info(
                f"Retrieved collection info for '{collection_id}' ({fetch_time:.2f}s)"
            )
            return result

        except Exception as e:
            if "not found" in str(e).lower():
                error_msg = f"Collection '{collection_id}' not found"
            else:
                error_msg = f"Failed to get collection info for '{collection_id}': {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

    def _get_sample_items(
        self, collection_id: str, limit: int = 3
    ) -> list[dict[str, Any]]:
        """Get sample items from a collection for metadata preview.

        Args:
            collection_id: Collection identifier.
            limit: Maximum number of sample items to retrieve.

        Returns:
            List of sample item metadata dictionaries.
        """
        try:
            client = self._get_client()
            # Add timeout and basic constraints for performance
            # For large collections, search recent items first
            search = client.search(
                collections=[collection_id],
                limit=limit,
                max_items=limit,  # Hard limit to prevent infinite iteration
                datetime="2020-01-01/..",  # Search only recent items for performance
            )
            items = search.item_collection()

            sample_items = []
            for item in items:
                item_dict = item.to_dict()
                sample_items.append(
                    {
                        "id": item_dict.get("id", ""),
                        "datetime": item_dict.get("properties", {}).get("datetime", ""),
                        "assets": list(item_dict.get("assets", {}).keys()),
                        "properties": item_dict.get("properties", {}),
                        "geometry": item_dict.get("geometry", {}),
                    }
                )

            return sample_items

        except Exception as e:
            logger.debug(f"Failed to get sample items for '{collection_id}': {e}")
            return []

    def list_popular_collections(self) -> list[dict[str, Any]]:
        """Get list of commonly used collections.

        Returns a curated list of popular collections commonly used in Earth
        observation and remote sensing workflows, with full metadata and
        license information.

        Returns:
            List of popular collection dictionaries with metadata.

        Examples:
            >>> search = MspcDatasetSearch()
            >>> popular = search.list_popular_collections()
            >>> for col in popular:
            ...     print(f"{col['id']}: {col['title']}")
            ...     print(f"  License: {col['license_info']['license']}")
        """
        logger.debug("Getting popular collections list")

        try:
            # Get all available collections
            all_collections = self._get_all_collections()

            # Create lookup dictionary for fast access
            collections_by_id = {col.get("id", ""): col for col in all_collections}

            popular_results: list[dict[str, Any]] = []

            for collection_id in self.POPULAR_COLLECTIONS:
                if collection_id in collections_by_id:
                    collection = collections_by_id[collection_id]

                    # Build result with metadata
                    result = {
                        "id": collection.get("id", ""),
                        "title": collection.get("title", collection.get("id", "")),
                        "description": collection.get("description", ""),
                        "keywords": collection.get("keywords", []),
                        "providers": [
                            p.get("name", "") for p in collection.get("providers", [])
                        ],
                        "temporal_extent": self._extract_temporal_extent(collection),
                        "spatial_extent": self._extract_spatial_extent(collection),
                        "license_info": self.get_license_info(collection),
                        "popularity_rank": len(popular_results)
                        + 1,  # Rank based on list order
                    }

                    popular_results.append(result)

                else:
                    logger.debug(
                        f"Popular collection '{collection_id}' not found in catalog"
                    )

            logger.info(f"Retrieved {len(popular_results)} popular collections")
            return popular_results

        except Exception as e:
            error_msg = f"Failed to retrieve popular collections: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

    def get_license_info(self, collection: dict[str, Any]) -> dict[str, Any]:
        """Extract license information from collection metadata.

        Extracts and standardizes license information from STAC collection
        metadata according to the specification in section 2.3.

        Args:
            collection: Collection metadata dictionary from STAC API.

        Returns:
            Standardized license information dictionary with keys:
            - access_type: "public"|"login_required"|"unknown"
            - license: "CC0"|"CC-BY-4.0"|"MIT"|"Commercial"|"Unknown"
            - license_url: URL to license text if available
            - attribution_required: Whether attribution is required
            - usage_restrictions: Description of any usage restrictions

        Examples:
            >>> search = MspcDatasetSearch()
            >>> collection = search._get_all_collections()[0]
            >>> license_info = search.get_license_info(collection)
            >>> print(f"License: {license_info['license']}")
            >>> print(f"Access: {license_info['access_type']}")
        """
        logger.debug(
            f"Extracting license info for collection: {collection.get('id', 'unknown')}"
        )

        # Default license information
        license_info = {
            "access_type": "unknown",
            "license": "Unknown",
            "license_url": "",
            "attribution_required": False,
            "usage_restrictions": "",
        }

        try:
            # Extract basic license string
            license_raw = collection.get("license", "").strip()
            collection_id = collection.get("id", "")

            # Determine access type based on collection patterns and metadata
            license_info["access_type"] = self._determine_access_type(collection)

            # Standardize license identifier
            license_info["license"] = self._standardize_license(
                license_raw, collection_id
            )

            # Extract license URL from links
            license_info["license_url"] = self._extract_license_url(collection)

            # Determine attribution requirements
            license_info["attribution_required"] = self._requires_attribution(
                str(license_info["license"]), collection
            )

            # Extract usage restrictions
            license_info["usage_restrictions"] = self._extract_usage_restrictions(
                collection
            )

            logger.debug(
                f"License info for '{collection_id}': "
                f"{license_info['access_type']}, {license_info['license']}"
            )

            return license_info

        except Exception as e:
            logger.warning(f"Failed to extract license info: {e}")
            return license_info  # Return defaults on error

    def _determine_access_type(self, collection: dict[str, Any]) -> str:
        """Determine access type for the collection.

        Args:
            collection: Collection metadata dictionary.

        Returns:
            Access type: "public", "login_required", or "unknown".
        """
        collection_id = collection.get("id", "").lower()

        # Known public collections (Microsoft Planetary Computer is generally public)
        public_patterns = [
            "sentinel-",
            "landsat-",
            "modis-",
            "naip",
            "nasadem",
            "terraclimate",
            "era5",
            "daymet",
            "cop-",
            "alos",
            "planet",
            "aster",
            "emit",
        ]

        # Check if collection matches known public patterns
        for pattern in public_patterns:
            if pattern in collection_id:
                return "public"

        # Check providers for clues
        providers = collection.get("providers", [])
        for provider in providers:
            provider_name = provider.get("name", "").lower()
            # Known public data providers
            if any(
                org in provider_name
                for org in ["esa", "nasa", "usgs", "noaa", "microsoft"]
            ):
                return "public"

        # Check links for authentication requirements
        links = collection.get("links", [])
        for link in links:
            if "authenticate" in link.get("href", "").lower():
                return "login_required"

        # Default to public for Microsoft Planetary Computer
        return "public" if "planetarycomputer" in self.endpoint else "unknown"

    def _standardize_license(self, license_raw: str, collection_id: str) -> str:
        """Standardize license identifier from raw license string.

        Args:
            license_raw: Raw license string from collection metadata.
            collection_id: Collection identifier for context.

        Returns:
            Standardized license identifier.
        """
        if not license_raw:
            license_raw = ""

        license_lower = license_raw.lower().strip()

        # Common license patterns
        if any(pattern in license_lower for pattern in ["cc0", "public domain"]):
            return "CC0"
        elif any(
            pattern in license_lower
            for pattern in [
                "cc-by-4.0",
                "cc by 4.0",
                "creative commons attribution 4.0",
            ]
        ):
            return "CC-BY-4.0"
        elif any(
            pattern in license_lower
            for pattern in ["cc-by", "cc by", "creative commons attribution"]
        ):
            return "CC-BY-4.0"  # Default to 4.0
        elif "mit" in license_lower:
            return "MIT"
        elif any(pattern in license_lower for pattern in ["commercial", "proprietary"]):
            return "Commercial"
        elif any(pattern in license_lower for pattern in ["apache", "bsd", "gpl"]):
            return license_raw.upper()  # Keep as-is for other open source licenses

        # Collection-specific license inference
        collection_lower = collection_id.lower()
        if any(
            pattern in collection_lower
            for pattern in ["sentinel-", "landsat-", "modis-"]
        ):
            return "CC0"  # Most Earth observation data is public domain
        elif "planet" in collection_lower:
            return "Commercial"

        return "Unknown" if not license_raw else license_raw

    def _extract_license_url(self, collection: dict[str, Any]) -> str:
        """Extract license URL from collection links.

        Args:
            collection: Collection metadata dictionary.

        Returns:
            License URL or empty string if not found.
        """
        links = collection.get("links", [])

        for link in links:
            rel = link.get("rel", "").lower()
            href = link.get("href", "")

            if rel in ["license", "licence"]:
                return href

            # Check for license URLs in href
            if any(
                pattern in href.lower()
                for pattern in [
                    "license",
                    "licence",
                    "creativecommons.org",
                    "opensource.org",
                ]
            ):
                return href

        return ""

    def _requires_attribution(
        self, license_type: str, collection: dict[str, Any]
    ) -> bool:
        """Determine if attribution is required based on license type.

        Args:
            license_type: Standardized license type.
            collection: Collection metadata dictionary.

        Returns:
            True if attribution is required, False otherwise.
        """
        # Licenses that typically require attribution
        attribution_licenses = ["CC-BY-4.0", "CC-BY", "MIT", "Commercial"]

        if license_type in attribution_licenses:
            return True

        # CC0 and public domain don't require attribution
        if license_type in ["CC0", "Public Domain"]:
            return False

        # Check for explicit attribution requirements in description or providers
        description = collection.get("description", "").lower()
        if "attribution" in description or "cite" in description:
            return True

        return False  # Default to no attribution required

    def _extract_usage_restrictions(self, collection: dict[str, Any]) -> str:
        """Extract usage restrictions from collection metadata.

        Args:
            collection: Collection metadata dictionary.

        Returns:
            Description of usage restrictions or empty string.
        """
        restrictions = []

        # Check description for restriction keywords
        description = collection.get("description", "").lower()
        restriction_keywords = [
            "commercial use",
            "non-commercial",
            "research only",
            "academic use",
            "restrictions",
            "limitations",
            "terms of use",
        ]

        for keyword in restriction_keywords:
            if keyword in description:
                # Extract the sentence containing the restriction
                sentences = description.split(".")
                for sentence in sentences:
                    if keyword in sentence:
                        restrictions.append(sentence.strip())
                        break

        # Check providers for usage terms
        providers = collection.get("providers", [])
        for provider in providers:
            provider_description = provider.get("description", "").lower()
            if any(
                term in provider_description
                for term in ["terms", "conditions", "restrictions"]
            ):
                restrictions.append(
                    f"See {provider.get('name', 'provider')} terms of service"
                )

        return "; ".join(restrictions) if restrictions else ""

    def discover_catalog_structure(self) -> dict[str, Any]:
        """Discover complete catalog structure including nested catalogs.

        Uses the CatalogWalker to discover collections in nested catalogs
        that may not be accessible via the /collections API endpoint.

        Returns:
            Dictionary with catalog structure and collection information

        Examples:
            >>> search = MspcDatasetSearch()
            >>> structure = search.discover_catalog_structure()
            >>> print(f"Found {structure['total_collections']} collections")
            >>> print(f"Discovery method: {structure['discovery_method']}")
        """
        logger.info("Discovering complete catalog structure")

        try:
            catalog_structure = self.catalog_walker.discover_catalog()

            # Convert to dictionary format for API compatibility
            collections_info = []
            for collection_info in catalog_structure.collections:
                # Try to get full collection metadata for link extraction
                full_metadata = {}
                try:
                    collection = self._get_client().get_collection(
                        collection_info.collection_id
                    )
                    full_metadata = collection.to_dict()
                except Exception:
                    logger.debug(
                        f"Failed to get full metadata for {collection_info.collection_id}"
                    )

                collections_info.append(
                    {
                        "id": collection_info.collection_id,
                        "title": collection_info.title,
                        "catalog_path": collection_info.catalog_path,
                        "catalog_url": collection_info.catalog_url,
                        "collection_url": collection_info.collection_url,
                        "depth": collection_info.depth,
                        "deprecated": collection_info.deprecated,
                        "deprecation_message": collection_info.deprecation_message,
                        # Preserve the download availability from the catalog walker
                        "download_availability": collection_info.download_availability,
                        "download_explanation": collection_info.download_explanation,
                        "catalog_path_urls": collection_info.catalog_path_urls,
                        "_full_metadata": full_metadata,
                    }
                )

            return {
                "root_url": catalog_structure.root_url,
                "discovery_method": catalog_structure.discovery_method,
                "total_collections": catalog_structure.total_collections,
                "deprecated_collections": catalog_structure.deprecated_collections,
                "max_depth": catalog_structure.max_depth,
                "collections": collections_info,
                "catalogs": catalog_structure.catalogs,
            }

        except Exception as e:
            error_msg = f"Catalog structure discovery failed: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

    def search_nested_collections(
        self,
        keyword: str | None = None,
        max_results: int | None = None,
        show_hierarchy: bool = True,
    ) -> list[dict[str, Any]]:
        """Search collections using nested catalog discovery.

        This method uses the CatalogWalker to find collections in nested
        catalogs that may not be discoverable via the standard /collections
        API endpoint.

        Args:
            keyword: Search term to match against collection ID/title
            max_results: Maximum number of results to return (None for unlimited)
            show_hierarchy: Include catalog path information in results

        Returns:
            List of collections with hierarchical information

        Examples:
            >>> search = MspcDatasetSearch("https://gee-stac.earthengine.google.com")
            >>> collections = search.search_nested_collections("spain")
            >>> for col in collections:
            ...     print(f"{col['id']} in {' → '.join(col['catalog_path'])}")
        """
        max_display = "unlimited" if max_results is None else str(max_results)
        logger.info(
            f"Searching nested collections: keyword='{keyword}', max={max_display}"
        )

        try:
            # Use catalog walker to find collections
            matching_collections = self.catalog_walker.find_collections(
                keyword, max_results
            )

            results = []
            for collection_info in matching_collections:
                # Try to get full collection metadata for link extraction
                full_metadata = {}
                try:
                    collection = self._get_client().get_collection(
                        collection_info.collection_id
                    )
                    full_metadata = collection.to_dict()
                except Exception:
                    logger.debug(
                        f"Failed to get full metadata for {collection_info.collection_id}"
                    )

                result: dict[str, Any] = {
                    "id": collection_info.collection_id,
                    "title": collection_info.title,
                    "description": f"Collection from catalog: {' → '.join(collection_info.catalog_path)}",
                    "keywords": [],  # Would need to fetch full collection metadata
                    "providers": [],  # Would need to fetch full collection metadata
                    "temporal_extent": None,  # Would need to fetch full collection metadata
                    "spatial_extent": None,  # Would need to fetch full collection metadata
                    "deprecated": collection_info.deprecated,
                    "deprecation_message": collection_info.deprecation_message,
                    # Preserve the download availability from the catalog walker
                    "download_availability": collection_info.download_availability,
                    "download_explanation": collection_info.download_explanation,
                    "_full_metadata": full_metadata,
                }

                # Add hierarchy information if requested
                if show_hierarchy:
                    result.update(
                        {
                            "catalog_path": collection_info.catalog_path,
                            "catalog_url": collection_info.catalog_url,
                            "collection_url": collection_info.collection_url,
                            "depth": collection_info.depth,
                            "catalog_path_urls": collection_info.catalog_path_urls,
                            "hierarchy_display": " → ".join(
                                collection_info.catalog_path
                            ),
                        }
                    )

                results.append(result)

            logger.info(f"Found {len(results)} collections in nested catalogs")
            return results

        except Exception as e:
            error_msg = f"Nested collection search failed: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

    def _extract_access_links(self, collection_dict: dict[str, Any]) -> list[str]:
        """Extract relevant access/download links from collection metadata with emoji categorization.

        Args:
            collection_dict: Collection metadata dictionary

        Returns:
            List of relevant access URLs with descriptions and emoji categories
        """
        relevant_links = []
        links = collection_dict.get("links", [])

        for link in links:
            href = link.get("href", "")
            title = link.get("title", "")
            rel = link.get("rel", "")

            # Skip self-referential and navigation links
            if rel in ["self", "parent", "root", "child", "collection", "item"]:
                continue

            # Look for meaningful access links
            if (
                rel
                in [
                    "download",
                    "data",
                    "source",
                    "alternate",
                    "related",
                    "describedby",
                    "cite-as",
                    "license",
                    "via",  # Added for USGS links to homepage/archive info
                    "derived_from",  # Added for USGS links to PDS archive pages
                ]
                or "download" in href.lower()
                or "earthengine" in href.lower()
                or "code.earthengine.google.com" in href.lower()
                or "dataset" in href.lower()
                or "doi.org" in href.lower()
                or href.endswith((".html", ".htm"))
                and (
                    "docs" in href.lower()
                    or "info" in href.lower()
                    or "land" in href.lower()
                )
            ):
                # Determine emoji category based on content
                emoji_category = get_link_emoji(href, f"{title} {rel}")
                emoji_prefix = f"{emoji_category} " if emoji_category else ""

                # Create descriptive link text
                if title:
                    link_text = f"{emoji_prefix}{title} ({href})"
                elif rel == "download":
                    link_text = f"{emoji_prefix}Download page ({href})"
                elif rel == "describedby":
                    link_text = f"{emoji_prefix}Dataset info ({href})"
                elif rel == "cite-as":
                    link_text = f"{emoji_prefix}Citation ({href})"
                elif rel == "license":
                    link_text = f"{emoji_prefix}License info ({href})"
                elif "earthengine" in href.lower():
                    link_text = f"{emoji_prefix}Google Earth Engine access ({href})"
                elif rel == "source":
                    link_text = f"{emoji_prefix}Data source ({href})"
                elif rel == "related":
                    link_text = f"{emoji_prefix}Related info ({href})"
                else:
                    link_text = f"{emoji_prefix}{href}"

                relevant_links.append(link_text)

        return relevant_links

    def print_catalog_structure(self, max_collections: int | None = None) -> None:
        """Print human-readable catalog structure to console.

        Args:
            max_collections: Maximum number of collections to display (None for unlimited)

        Examples:
            >>> search = MspcDatasetSearch("https://gee-stac.earthengine.google.com")
            >>> search.print_catalog_structure()
        """
        self.catalog_walker.print_catalog_structure(max_collections)

    def get_collection_catalog_info(self, collection_id: str) -> dict[str, Any] | None:
        """Get catalog information for a specific collection.

        Args:
            collection_id: ID of the collection to find

        Returns:
            Dictionary with catalog information, or None if not found

        Examples:
            >>> search = MspcDatasetSearch()
            >>> info = search.get_collection_catalog_info("sentinel-2-l2a")
            >>> if info:
            ...     print(f"Collection found in: {info['catalog_url']}")
        """
        try:
            structure = self.catalog_walker.discover_catalog()

            for collection_info in structure.collections:
                if collection_info.collection_id == collection_id:
                    return {
                        "collection_id": collection_info.collection_id,
                        "title": collection_info.title,
                        "catalog_path": collection_info.catalog_path,
                        "catalog_url": collection_info.catalog_url,
                        "collection_url": collection_info.collection_url,
                        "depth": collection_info.depth,
                        "hierarchy_display": " → ".join(collection_info.catalog_path),
                        "deprecated": collection_info.deprecated,
                        "deprecation_message": collection_info.deprecation_message,
                        "download_availability": collection_info.download_availability,
                        "download_explanation": collection_info.download_explanation,
                    }

            return None

        except Exception as e:
            logger.error(f"Failed to get catalog info for {collection_id}: {e}")
            return None
