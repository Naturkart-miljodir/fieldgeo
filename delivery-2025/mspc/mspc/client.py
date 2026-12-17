"""Microsoft Planetary Computer client module.

This module provides the main MspcClient class for interacting with the
Microsoft Planetary Computer STAC API as specified in section 13.3.1.
Uses diskcache with 1 day expiration for network call caching.
"""

from pathlib import Path
from typing import Any, TYPE_CHECKING
import geopandas as gpd
from pystac_client import Client
from datetime import datetime
from loguru import logger
import diskcache as dc

from .exceptions import MspcConnectionError
from .providers import StacProvider, PlanetaryComputerProvider, GenericProvider
from .catalog import cached_get_collections

if TYPE_CHECKING:
    from .query import MspcQuery

# Initialize diskcache with 1 day expiration
cache = dc.Cache(
    directory=str(Path.home() / ".mspc" / "cache"), expire=86400
)  # 24 hours


class MspcClient:
    """Main client for Microsoft Planetary Computer interaction.

    This class provides the primary interface for connecting to the Microsoft
    Planetary Computer STAC API, searching collections, and creating queries.
    Implements full functionality as specified in section 13.3.1.

    Uses diskcache with 1 day expiration for network call caching.

    Examples:
        Basic usage:
        >>> client = MspcClient()
        >>> collections = client.get_collections()
        >>> query = client.search_collection("sentinel-2-l2a")

        With custom endpoint:
        >>> client = MspcClient(endpoint="https://custom-stac.example.com/v1")
    """

    DEFAULT_ENDPOINT = "https://planetarycomputer.microsoft.com/api/stac/v1"

    def __init__(self, endpoint: str | None = None) -> None:
        """Initialize MSPC client.

        Args:
            endpoint: STAC API endpoint URL. Defaults to Microsoft Planetary Computer.

        Examples:
            >>> # Default configuration
            >>> client = MspcClient()

            >>> # Custom endpoint
            >>> client = MspcClient(endpoint="https://custom-stac.example.com/v1")
        """
        self.endpoint = endpoint or self.DEFAULT_ENDPOINT
        self._client: Client | None = None

        # Auto-detect provider based on endpoint
        if "planetarycomputer.microsoft.com" in self.endpoint:
            self.provider: StacProvider = PlanetaryComputerProvider()
        else:
            # Default to generic provider for unknown endpoints (includes USGS)
            self.provider = GenericProvider(self.endpoint)

        logger.debug(
            f"Initialized MspcClient with endpoint: {self.endpoint}, provider: {self.provider.get_name()}"
        )

    def connect(self) -> None:
        """Establish connection to STAC API.

        Tests the connection by attempting to retrieve collections from the
        STAC API endpoint. Raises MspcConnectionError if connection fails.

        Raises:
            MspcConnectionError: If unable to connect to the STAC API endpoint.

        Examples:
            >>> client = MspcClient()
            >>> client.connect()  # Establishes connection
        """
        try:
            logger.debug(f"Connecting to STAC API at {self.endpoint}")
            self._client = Client.open(self.endpoint)

            # Test connection by fetching collections (cached)
            collections_list = cached_get_collections(self.endpoint)

            logger.info(
                f"Connected to {self.endpoint} "
                f"({len(collections_list)} collections available)"
            )

        except Exception as e:
            error_msg = f"Failed to connect to {self.endpoint}: {e}"
            logger.error(error_msg)
            raise MspcConnectionError(error_msg) from e

    @property
    def client(self) -> Client:
        """Get STAC client, connecting if necessary.

        Returns:
            Authenticated and connected pystac_client.Client instance.

        Raises:
            MspcConnectionError: If connection cannot be established.

        Examples:
            >>> client = MspcClient()
            >>> stac_client = client.client  # Auto-connects if needed
            >>> collections = stac_client.get_collections()
        """
        if self._client is None:
            self.connect()
        assert self._client is not None  # connect() should set this
        return self._client

    @cache.memoize()
    def _fetch_collections(self, endpoint: str) -> list[dict[str, Any]]:
        """Fetch collections from STAC API with diskcache caching.

        This method is cached with diskcache for 1 day expiration.

        Args:
            endpoint: STAC API endpoint URL

        Returns:
            List of collection metadata dictionaries
        """
        logger.debug(f"Fetching collections from {endpoint}")
        collection_dicts = cached_get_collections(endpoint)
        logger.info(f"Retrieved {len(collection_dicts)} collections from API")
        return collection_dicts

    def get_collections(self) -> list[dict[str, Any]]:
        """Get available collections with diskcache caching.

        Retrieves all available collections from the STAC API. Results are
        automatically cached with diskcache for 1 day expiration.

        Returns:
            List of collection metadata dictionaries.

        Examples:
            >>> client = MspcClient()
            >>> collections = client.get_collections()
            >>> print(f"Found {len(collections)} collections")

            >>> # Second call uses cache
            >>> collections_cached = client.get_collections()
        """
        return self._fetch_collections(self.endpoint)

    def search_collection(self, collection_id: str) -> "MspcQuery":
        """Create query for specific collection.

        Args:
            collection_id: STAC collection identifier (e.g., "sentinel-2-l2a")

        Returns:
            MspcQuery instance configured for the specified collection.

        Examples:
            >>> client = MspcClient()
            >>> query = client.search_collection("sentinel-2-l2a")
            >>> items = query.search()
        """
        from .query import MspcQuery

        return MspcQuery(self.client, collection_id, provider=self.provider)

    def filter_by_geometry(
        self, geometry: gpd.GeoDataFrame | dict | list
    ) -> "MspcQuery":
        """Create query filtered by geometry.

        Args:
            geometry: Spatial filter - GeoDataFrame, GeoJSON dict, or point coordinates [lon, lat]

        Returns:
            MspcQuery instance with spatial filter applied.

        Examples:
            >>> client = MspcClient()
            >>> # Point query
            >>> query = client.filter_by_geometry([10.75, 59.91])

            >>> # GeoJSON geometry
            >>> geom = {"type": "Point", "coordinates": [10.75, 59.91]}
            >>> query = client.filter_by_geometry(geom)
        """
        from .query import MspcQuery

        return MspcQuery(self.client, provider=self.provider).filter_by_geometry(
            geometry
        )

    def filter_by_time(
        self, start_date: str | datetime, end_date: str | datetime
    ) -> "MspcQuery":
        """Create query filtered by time range.

        Args:
            start_date: Start date as string (YYYY-MM-DD) or datetime object
            end_date: End date as string (YYYY-MM-DD) or datetime object

        Returns:
            MspcQuery instance with temporal filter applied.

        Examples:
            >>> client = MspcClient()
            >>> query = client.filter_by_time("2024-01-01", "2024-12-31")

            >>> from datetime import datetime
            >>> start = datetime(2024, 1, 1)
            >>> end = datetime(2024, 12, 31)
            >>> query = client.filter_by_time(start, end)
        """
        from .query import MspcQuery

        return MspcQuery(self.client, provider=self.provider).filter_by_time(
            start_date, end_date
        )
