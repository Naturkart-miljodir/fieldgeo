"""STAC catalog discovery and navigation.

This module provides recursive catalog discovery to handle nested STAC catalogs
that organize collections in hierarchical structures. Some STAC catalogs (like
Google Earth Engine) organize collections in nested subcatalogs rather than
exposing them through the /collections API endpoint.

Example nested structure:
- Root Catalog
  ├── Spain Catalog
  │   └── PNOA10 Collection
  └── Global Catalog
      └── Sentinel-2 Collection
"""

from dataclasses import dataclass, field
from urllib.parse import urljoin
import pystac
from pystac_client import Client
from loguru import logger
import diskcache as dc
from pathlib import Path
import warnings
from contextlib import contextmanager
from typing import Any
from collections.abc import Generator


# Initialize diskcache for catalog structure caching
catalog_cache = dc.Cache(
    directory=str(Path.home() / ".mspc" / "catalog_cache"), expire=86400
)  # 24 hours

# Cache for individual STAC operations
stac_cache = dc.Cache(
    directory=str(Path.home() / ".mspc" / "stac_cache"), expire=86400
)  # 24 hours


@contextmanager
def capture_deprecation_warnings() -> Generator[list[str], None, None]:
    """Context manager to capture deprecation warnings during catalog/collection operations."""
    deprecation_warnings = []

    def warning_handler(
        message: Any,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: Any = None,
        line: Any = None,
    ) -> None:
        if issubclass(category, DeprecationWarning):
            deprecation_warnings.append(str(message))

    # Set up warning capture
    old_showwarning = warnings.showwarning
    warnings.showwarning = warning_handler

    try:
        yield deprecation_warnings
    finally:
        # Restore original warning handler
        warnings.showwarning = old_showwarning


def extract_collection_id_from_deprecation(warning_message: str) -> str | None:
    """Extract collection ID from deprecation warning message.

    Args:
        warning_message: Deprecation warning message

    Returns:
        Collection ID if found, None otherwise
    """
    # Pattern: "The collection 'collection-id' is deprecated."
    import re

    match = re.search(r"The collection '([^']+)' is deprecated", warning_message)
    if match:
        return match.group(1)
    return None


def detect_deprecation_in_metadata(collection_dict: dict) -> tuple[bool, str]:
    """Detect deprecation from collection metadata (title, description, etc.).

    Args:
        collection_dict: Collection metadata dictionary

    Returns:
        Tuple of (is_deprecated, deprecation_message)
    """
    import re

    # Check title for deprecation markers
    title = collection_dict.get("title", "")
    if re.search(r"\[deprecated\]", title, re.IGNORECASE):
        return True, f"Collection marked as deprecated in title: {title}"

    # Check description for deprecation markers
    description = collection_dict.get("description", "")
    if re.search(r"deprecated|obsolete|superseded", description, re.IGNORECASE):
        return True, "Collection marked as deprecated in description"

    # Check for deprecated keyword
    keywords = collection_dict.get("keywords", [])
    if any("deprecat" in str(keyword).lower() for keyword in keywords):
        return True, "Collection marked as deprecated in keywords"

    return False, ""


def detect_download_availability(
    collection_dict: dict, endpoint: str = ""
) -> tuple[str, str]:
    """Detect if a collection is downloadable vs GEE-only.

    Args:
        collection_dict: Collection metadata dictionary
        endpoint: STAC endpoint URL to help determine provider context

    Returns:
        Tuple of (availability_type, explanation)
        - availability_type: "downloadable", "mpc", "gee_only", "hybrid", "unknown"
        - explanation: Human-readable explanation
    """

    # Check for Microsoft Planetary Computer endpoint
    is_mspc_endpoint = "planetarycomputer.microsoft.com" in endpoint.lower()

    # Check for USGS Astrogeology endpoint
    is_usgs_astrogeology = "stac.astrogeology.usgs.gov" in endpoint.lower()

    # For Microsoft Planetary Computer, major satellite collections are downloadable
    if is_mspc_endpoint:
        collection_id = collection_dict.get("id", "").lower()

        # Known downloadable collections in Microsoft Planetary Computer
        downloadable_patterns = [
            "sentinel-1",
            "sentinel-2",
            "sentinel-3",  # ESA Sentinel missions
            "landsat",
            "landsat-c2",  # USGS Landsat
            "modis",  # NASA MODIS
            "viirs",  # NASA VIIRS
            "naip",  # USDA NAIP
            "nasadem",  # NASA DEM
            "aster",  # NASA ASTER
            "cop-dem",  # Copernicus DEM
            "alos",  # JAXA ALOS
            "terraclimate",  # Climate data
            "era5",  # ECMWF reanalysis
            "daymet",  # ORNL Daymet (includes daymet-annual-pr, daymet-daily-hi, etc.)
            "3dep",  # USGS 3D Elevation Program
            "goes",  # NOAA GOES satellite imagery
            "hls",  # Harmonized Landsat Sentinel
        ]

        # Check for GEE links first to determine if it's hybrid
        links = collection_dict.get("links", [])
        has_gee_links = False

        for link in links:
            href = link.get("href", "")
            title = link.get("title", "")

            # Google Earth Engine indicators
            if (
                "earthengine" in href.lower()
                or "code.earthengine.google.com" in href.lower()
                or "earth engine" in title.lower()
            ):
                has_gee_links = True
                break

        # Check description for GEE indicators
        description = collection_dict.get("description", "")
        if (
            "earth engine" in description.lower()
            or "earthengine" in description.lower()
        ):
            has_gee_links = True

        if has_gee_links:
            return "hybrid", "Both Microsoft PC and Google Earth Engine access"
        else:
            return (
                "mpc",
                "Microsoft Planetary Computer access",
            )

    # For USGS Astrogeology, all collections are typically downloadable via S3
    if is_usgs_astrogeology:
        return "downloadable", "USGS Astrogeology direct download via AWS S3"

    # Check for direct download links in collection links
    links = collection_dict.get("links", [])

    # Look for downloadable asset indicators
    has_download_links = False
    has_gee_links = False
    has_cloud_storage = False

    for link in links:
        href = link.get("href", "")
        title = link.get("title", "")
        rel = link.get("rel", "")

        # Google Earth Engine indicators
        if (
            "earthengine" in href.lower()
            or "code.earthengine.google.com" in href.lower()
            or "earth engine" in title.lower()
        ):
            has_gee_links = True

        # Direct download indicators
        if (
            rel in ["download", "data"]
            or "download" in href.lower()
            or href.endswith((".tif", ".nc", ".hdf", ".h5", ".zip", ".tar.gz"))
        ):
            has_download_links = True

        # Cloud storage indicators (S3, GCS, Azure Blob, etc.)
        if any(
            pattern in href.lower()
            for pattern in [
                ".s3.",
                "s3.amazonaws.com",
                "s3-",
                "storage.googleapis.com",
                "blob.core.windows.net",
                "astrogeo-ard.s3",
                "planetarycomputer.microsoft.com/api/data",
            ]
        ):
            has_cloud_storage = True

    # Check description for download/GEE indicators
    description = collection_dict.get("description", "")
    if "earth engine" in description.lower() or "earthengine" in description.lower():
        has_gee_links = True

    # Check if it's a static catalog (more likely to be downloadable)
    is_static_catalog = any("catalog.json" in link.get("href", "") for link in links)

    # Enhanced detection: check for STAC API with items endpoint
    has_items_endpoint = any(link.get("rel") == "items" for link in links)

    # If we found cloud storage or items endpoint, likely downloadable
    if has_cloud_storage or (has_items_endpoint and not has_gee_links):
        has_download_links = True

    # For other endpoints (non-Microsoft PC, non-USGS)
    if has_download_links and has_gee_links:
        return "hybrid", "Both direct download and Google Earth Engine access"
    elif has_gee_links and not has_download_links:
        return "gee_only", "Google Earth Engine access only"
    elif has_download_links and not has_gee_links:
        if has_cloud_storage:
            return "downloadable", "Direct download via cloud storage"
        else:
            return "downloadable", "Direct download links available"
    elif is_static_catalog:
        return "unknown", "Static catalog - download availability unclear"
    elif has_items_endpoint:
        # If it has items endpoint but we couldn't determine download status,
        # it's likely downloadable but we need to check items
        return "downloadable", "STAC API with items - likely downloadable"
    else:
        return "unknown", "Download availability not determined"


@stac_cache.memoize()
def cached_get_collections(endpoint: str) -> list[dict]:
    """Cache collections retrieval from STAC API endpoint.

    Args:
        endpoint: STAC API endpoint URL

    Returns:
        List of collection dictionaries
    """
    logger.debug(f"Fetching collections from API: {endpoint}")
    client = Client.open(endpoint)
    collections = list(client.get_collections())
    return [collection.to_dict() for collection in collections]


@stac_cache.memoize()
def cached_load_catalog(catalog_url: str) -> dict:
    """Cache catalog loading from URL.

    Args:
        catalog_url: URL to the catalog

    Returns:
        Catalog dictionary
    """
    logger.debug(f"Loading catalog from: {catalog_url}")
    catalog = pystac.Catalog.from_file(catalog_url)
    return catalog.to_dict()


@stac_cache.memoize()
def cached_get_catalog_collections(catalog_url: str) -> list[dict]:
    """Cache collection retrieval from a specific catalog.

    Args:
        catalog_url: URL to the catalog

    Returns:
        List of collection dictionaries
    """
    logger.debug(f"Fetching collections from catalog: {catalog_url}")
    catalog = pystac.Catalog.from_file(catalog_url)
    collections = list(catalog.get_collections())
    return [collection.to_dict() for collection in collections]


@stac_cache.memoize()
def cached_get_catalog_children(catalog_url: str) -> list[dict]:
    """Cache child catalog retrieval from a catalog.

    Args:
        catalog_url: URL to the catalog

    Returns:
        List of child catalog information
    """
    logger.debug(f"Fetching child catalogs from: {catalog_url}")
    catalog = pystac.Catalog.from_file(catalog_url)
    children = []
    for child in catalog.get_children():
        child_info = {
            "id": child.id,
            "href": getattr(child, "href", None),
            "self_href": getattr(child, "self_href", None),
        }
        children.append(child_info)
    return children


@dataclass
class CollectionInfo:
    """Information about a discovered collection."""

    collection_id: str
    title: str
    catalog_path: list[str]  # Path through nested catalogs
    catalog_url: str  # URL of the catalog containing this collection
    collection_url: str  # Direct URL to the collection
    depth: int  # How deeply nested (0 = root level)
    deprecated: bool = False  # Whether the collection is deprecated
    deprecation_message: str = ""  # Optional deprecation message
    download_availability: str = (
        "unknown"  # "downloadable", "gee_only", "hybrid", "unknown"
    )
    download_explanation: str = ""  # Explanation of download availability
    catalog_path_urls: list[str] = field(
        default_factory=list
    )  # URLs corresponding to catalog_path


@dataclass
class CatalogStructure:
    """Complete structure of a STAC catalog."""

    root_url: str
    collections: list[CollectionInfo]
    catalogs: dict[str, str]  # catalog_id -> catalog_url mapping
    discovery_method: str  # "api" or "recursive"
    total_collections: int
    max_depth: int
    deprecated_collections: int = 0  # Count of deprecated collections
    catalog_hierarchy: dict[str, dict] = field(
        default_factory=dict
    )  # Full hierarchy with URLs


class CatalogWalker:
    """Walker for discovering collections in nested STAC catalogs.

    This class implements a dual-mode discovery system:
    1. First tries the fast /collections API endpoint
    2. Falls back to recursive catalog traversal for nested structures

    Examples:
        Basic usage:
        >>> walker = CatalogWalker("https://stac-catalog.example.com")
        >>> structure = walker.discover_catalog()
        >>> print(f"Found {len(structure.collections)} collections")

        With collection filtering:
        >>> collections = walker.find_collections("sentinel")
        >>> for col in collections:
        ...     print(f"{col.collection_id} in {'/'.join(col.catalog_path)}")
    """

    def __init__(self, endpoint: str, max_depth: int = 10):
        """Initialize catalog walker.

        Args:
            endpoint: STAC API or catalog root URL
            max_depth: Maximum recursion depth to prevent infinite loops
        """
        self.endpoint = endpoint.rstrip("/")
        self.max_depth = max_depth
        self._client: Client | None = None

        logger.debug(
            f"Initialized CatalogWalker for {self.endpoint} (max_depth={max_depth})"
        )

    @property
    def client(self) -> Client:
        """Get STAC client, connecting if necessary."""
        if self._client is None:
            self._client = Client.open(self.endpoint)
        return self._client

    @catalog_cache.memoize()
    def discover_catalog(self) -> CatalogStructure:
        """Discover all collections in the catalog using dual-mode approach.

        Returns:
            Complete catalog structure with all discovered collections
        """
        logger.info(f"Starting catalog discovery for {self.endpoint}")

        # Try API-based discovery first (fast)
        try:
            structure = self._discover_via_api()
            if structure.total_collections > 0:
                logger.info(
                    f"API discovery successful: {structure.total_collections} collections"
                )
                return structure
            else:
                logger.info(
                    "API discovery found 0 collections, trying recursive discovery"
                )
        except Exception as e:
            logger.debug(f"API discovery failed: {e}, trying recursive discovery")

        # Fall back to recursive discovery
        try:
            structure = self._discover_via_recursion()
            logger.info(
                f"Recursive discovery found {structure.total_collections} collections"
            )
            return structure
        except Exception as e:
            logger.error(f"Both discovery methods failed: {e}")
            # Return empty structure rather than failing
            return CatalogStructure(
                root_url=self.endpoint,
                collections=[],
                catalogs={},
                discovery_method="failed",
                total_collections=0,
                max_depth=0,
                deprecated_collections=0,
                catalog_hierarchy={},
            )

    def _discover_via_api(self) -> CatalogStructure:
        """Discover collections using the /collections API endpoint.

        Returns:
            Catalog structure from API endpoint
        """
        logger.debug("Attempting API-based collection discovery")

        # Use cached collections retrieval
        with capture_deprecation_warnings() as deprecation_warnings:
            collections_dicts = cached_get_collections(self.endpoint)

        # Process deprecation warnings to map to collections
        deprecated_collection_ids = set()
        deprecation_messages = {}

        for warning in deprecation_warnings:
            collection_id = extract_collection_id_from_deprecation(warning)
            if collection_id:
                deprecated_collection_ids.add(collection_id)
                deprecation_messages[collection_id] = warning
                logger.debug(f"Detected deprecated collection: {collection_id}")

        collections = []
        deprecated_count = 0

        for i, collection_dict in enumerate(collections_dicts):
            collection_id = collection_dict.get("id", f"collection_{i}")

            # Check if this collection is deprecated (warnings or metadata)
            is_deprecated = collection_id in deprecated_collection_ids
            deprecation_msg = deprecation_messages.get(collection_id, "")

            # Also check metadata for deprecation markers
            if not is_deprecated:
                is_deprecated, metadata_msg = detect_deprecation_in_metadata(
                    collection_dict
                )
                if is_deprecated and not deprecation_msg:
                    deprecation_msg = metadata_msg

            # Check download availability
            download_type, download_explanation = detect_download_availability(
                collection_dict, self.endpoint
            )

            if is_deprecated:
                deprecated_count += 1

            # For API-based discovery, collections are at root level
            collection_info = CollectionInfo(
                collection_id=collection_id,
                title=collection_dict.get(
                    "title", collection_dict.get("id", f"Collection {i}")
                ),
                catalog_path=["root"],  # API collections are at root
                catalog_url=self.endpoint,
                collection_url=urljoin(
                    self.endpoint, f"/collections/{collection_dict.get('id', '')}"
                ),
                depth=0,
                deprecated=is_deprecated,
                deprecation_message=deprecation_msg,
                download_availability=download_type,
                download_explanation=download_explanation,
                catalog_path_urls=[self.endpoint],  # Root API endpoint
            )
            collections.append(collection_info)

        return CatalogStructure(
            root_url=self.endpoint,
            collections=collections,
            catalogs={"root": self.endpoint},
            discovery_method="api",
            total_collections=len(collections),
            max_depth=0,
            deprecated_collections=deprecated_count,
            catalog_hierarchy={
                "root": {
                    "url": self.endpoint,
                    "path": ["root"],
                    "path_urls": [self.endpoint],
                    "depth": 0,
                }
            },
        )

    def _discover_via_recursion(self) -> CatalogStructure:
        """Discover collections by recursively walking catalog structure.

        Returns:
            Catalog structure from recursive traversal
        """
        logger.debug("Starting recursive catalog discovery")

        collections = []
        catalogs = {}
        catalog_hierarchy = {}
        max_depth = 0
        deprecated_collection_ids = set()
        deprecation_messages = {}

        def walk_catalog(
            catalog_url: str, path: list[str], path_urls: list[str], depth: int
        ) -> None:
            nonlocal max_depth

            if depth > self.max_depth:
                logger.warning(f"Max depth {self.max_depth} reached at {catalog_url}")
                return

            max_depth = max(max_depth, depth)

            try:
                logger.debug(f"Walking catalog at depth {depth}: {catalog_url}")

                # Load catalog using cached function
                with capture_deprecation_warnings() as deprecation_warnings:
                    catalog_dict = cached_load_catalog(catalog_url)

                # Process any deprecation warnings from catalog loading
                for warning in deprecation_warnings:
                    collection_id = extract_collection_id_from_deprecation(warning)
                    if collection_id:
                        deprecated_collection_ids.add(collection_id)
                        deprecation_messages[collection_id] = warning
                        logger.debug(f"Detected deprecated collection: {collection_id}")

                # Track this catalog
                catalog_id = catalog_dict.get("id") or f"catalog_depth_{depth}"
                catalogs[catalog_id] = catalog_url

                # Build catalog hierarchy for proper URL tracking
                current_path_urls = path_urls + [catalog_url]
                if catalog_id not in catalog_hierarchy:
                    catalog_hierarchy[catalog_id] = {
                        "url": catalog_url,
                        "path": path + [catalog_id],
                        "path_urls": current_path_urls,
                        "depth": depth,
                    }

                # Discover collections in this catalog using cached function
                with capture_deprecation_warnings() as collection_warnings:
                    collection_dicts = cached_get_catalog_collections(catalog_url)

                # Process deprecation warnings from collection retrieval
                for warning in collection_warnings:
                    collection_id = extract_collection_id_from_deprecation(warning)
                    if collection_id:
                        deprecated_collection_ids.add(collection_id)
                        deprecation_messages[collection_id] = warning
                        logger.debug(f"Detected deprecated collection: {collection_id}")

                for collection_dict in collection_dicts:
                    collection_id = collection_dict.get("id", "unknown")

                    # Check if this collection is deprecated (warnings or metadata)
                    is_deprecated = collection_id in deprecated_collection_ids
                    deprecation_msg = deprecation_messages.get(collection_id, "")

                    # Also check metadata for deprecation markers
                    if not is_deprecated:
                        is_deprecated, metadata_msg = detect_deprecation_in_metadata(
                            collection_dict
                        )
                        if is_deprecated and not deprecation_msg:
                            deprecation_msg = metadata_msg

                    # Check download availability (use main endpoint rather than catalog URL)
                    download_type, download_explanation = detect_download_availability(
                        collection_dict, self.endpoint
                    )

                    # Build collection URL from the collection dict
                    collection_url = None
                    if "links" in collection_dict:
                        for link in collection_dict["links"]:
                            if link.get("rel") == "self":
                                collection_url = link.get("href")
                                break
                    if not collection_url:
                        collection_url = urljoin(
                            catalog_url, f"collections/{collection_id}"
                        )

                    collection_info = CollectionInfo(
                        collection_id=collection_id,
                        title=collection_dict.get(
                            "title", collection_dict.get("id", "Unknown Collection")
                        ),
                        catalog_path=path + [catalog_id],
                        catalog_url=catalog_url,
                        collection_url=collection_url,
                        depth=depth,
                        deprecated=is_deprecated,
                        deprecation_message=deprecation_msg,
                        download_availability=download_type,
                        download_explanation=download_explanation,
                        catalog_path_urls=current_path_urls,
                    )
                    collections.append(collection_info)

                    logger.debug(
                        f"Found collection: {collection_info.collection_id} at {'/'.join(collection_info.catalog_path)}"
                        + (" [DEPRECATED]" if is_deprecated else "")
                    )

                # Recursively walk child catalogs using cached function
                child_catalogs = cached_get_catalog_children(catalog_url)
                for child_info in child_catalogs:
                    child_href = child_info.get("href") or child_info.get("self_href")
                    if child_href:
                        child_path = path + [catalog_id]
                        child_path_urls = current_path_urls
                        walk_catalog(child_href, child_path, child_path_urls, depth + 1)

            except Exception as e:
                logger.debug(f"Failed to walk catalog {catalog_url}: {e}")

        # Start recursive walk from root
        walk_catalog(self.endpoint, [], [self.endpoint], 0)

        # Count deprecated collections
        deprecated_count = sum(1 for c in collections if c.deprecated)

        return CatalogStructure(
            root_url=self.endpoint,
            collections=collections,
            catalogs=catalogs,
            discovery_method="recursive",
            total_collections=len(collections),
            max_depth=max_depth,
            deprecated_collections=deprecated_count,
            catalog_hierarchy=catalog_hierarchy,
        )

    def find_collections(
        self, keyword: str | None = None, max_results: int | None = None
    ) -> list[CollectionInfo]:
        """Find collections matching a keyword.

        Args:
            keyword: Search term to match against collection ID/title
            max_results: Maximum number of results to return (None for unlimited)

        Returns:
            List of matching collections with their catalog paths
        """
        structure = self.discover_catalog()

        if not keyword:
            return (
                structure.collections
                if max_results is None
                else structure.collections[:max_results]
            )

        keyword_lower = keyword.lower()
        matching = []

        for collection in structure.collections:
            if (
                keyword_lower in collection.collection_id.lower()
                or keyword_lower in collection.title.lower()
            ):
                matching.append(collection)

                if max_results is not None and len(matching) >= max_results:
                    break

        logger.info(f"Found {len(matching)} collections matching '{keyword}'")
        return matching

    def get_collection_catalog_url(self, collection_id: str) -> str | None:
        """Get the catalog URL that contains a specific collection.

        Args:
            collection_id: ID of the collection to find

        Returns:
            URL of the catalog containing the collection, or None if not found
        """
        structure = self.discover_catalog()

        for collection in structure.collections:
            if collection.collection_id == collection_id:
                return collection.catalog_url

        return None

    def print_catalog_structure(self, max_collections: int | None = None) -> None:
        """Print a human-readable catalog structure.

        Args:
            max_collections: Maximum number of collections to display (None for unlimited)
        """
        structure = self.discover_catalog()

        print(f"\n📊 Catalog Structure: {structure.root_url}")
        print(f"🔍 Discovery method: {structure.discovery_method}")
        print(f"📚 Total collections: {structure.total_collections}")
        if structure.deprecated_collections > 0:
            print(f"⚠️  Deprecated collections: {structure.deprecated_collections}")
        print(f"🌳 Maximum depth: {structure.max_depth}")
        print(f"🗂️  Catalogs discovered: {len(structure.catalogs)}")

        if structure.collections:
            collections_to_show = (
                structure.collections
                if max_collections is None
                else structure.collections[:max_collections]
            )

            if max_collections is None:
                print(f"\n📋 Collections ({len(structure.collections)}):")
            else:
                print(
                    f"\n📋 Collections (showing first {min(max_collections, len(structure.collections))}):"
                )

            # Group by catalog path for better display
            collections_by_path: dict[str, list[CollectionInfo]] = {}
            for collection in collections_to_show:
                path_str = " → ".join(collection.catalog_path)
                if path_str not in collections_by_path:
                    collections_by_path[path_str] = []
                collections_by_path[path_str].append(collection)

            for path, collections in collections_by_path.items():
                print(f"\n  📁 {path}")
                for collection in collections:
                    status_icon = "⚠️" if collection.deprecated else "📖"
                    deprecated_suffix = " [DEPRECATED]" if collection.deprecated else ""
                    print(
                        f"    {status_icon} {collection.collection_id}: {collection.title}{deprecated_suffix}"
                    )
        else:
            print("\n❌ No collections found")


def compare_catalog_discovery(endpoint: str) -> None:
    """Compare API vs recursive discovery for debugging.

    Args:
        endpoint: STAC catalog/API endpoint to analyze
    """
    print(f"\n🔬 Comparing discovery methods for: {endpoint}")

    walker = CatalogWalker(endpoint)

    # Try API discovery
    try:
        api_structure = walker._discover_via_api()
        print(f"📡 API Discovery: {api_structure.total_collections} collections")
    except Exception as e:
        print(f"📡 API Discovery: Failed ({e})")
        api_structure = None

    # Try recursive discovery
    try:
        recursive_structure = walker._discover_via_recursion()
        print(
            f"🌳 Recursive Discovery: {recursive_structure.total_collections} collections (depth {recursive_structure.max_depth})"
        )
    except Exception as e:
        print(f"🌳 Recursive Discovery: Failed ({e})")
        recursive_structure = None

    # Show difference
    if api_structure and recursive_structure:
        diff = recursive_structure.total_collections - api_structure.total_collections
        if diff > 0:
            print(
                f"⚠️  Recursive found {diff} additional collections in nested catalogs!"
            )
        elif diff < 0:
            print(f"⚠️  API found {abs(diff)} more collections than recursive!")
        else:
            print("✅ Both methods found the same number of collections")
