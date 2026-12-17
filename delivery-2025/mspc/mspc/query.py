"""STAC-based query builder and data processor module.

This module provides the MspcQuery class for building and executing STAC queries
against the Microsoft Planetary Computer, as specified in section 13.3.2.
"""

import pystac
from pystac_client import Client
from typing import Any, TYPE_CHECKING
import geopandas as gpd
from datetime import datetime
from pathlib import Path
import xarray as xr
from loguru import logger
from odc import stac as odc_stac

from .exceptions import MspcQueryError

if TYPE_CHECKING:
    from .providers import StacProvider


class MspcQuery:
    """STAC-based query builder and data processor.

    This class provides a fluent interface for building STAC queries, filtering
    by spatial and temporal criteria, and downloading or converting data to
    various formats. Implements full functionality as specified in section 13.3.2.

    Examples:
        Basic usage:
        >>> from mspc.client import MspcClient
        >>> client = MspcClient()
        >>> query = client.search_collection("sentinel-2-l2a")
        >>> query = query.filter_by_geometry([10.7522, 59.9139])  # Oslo
        >>> query = query.filter_by_time("2024-01-01", "2024-12-31")
        >>> items = query.search()

        Download data:
        >>> downloaded_files = query.download(
        ...     output_dir=Path("./downloads"),
        ...     location_name="oslo"
        ... )

        Convert to xarray:
        >>> dataset = query.to_xarray(assets=["B04", "B03", "B02"])
    """

    def __init__(
        self,
        client: Client,
        collection_id: str | None = None,
        provider: "StacProvider | None" = None,
    ):
        """Initialize query with STAC client.

        Args:
            client: Authenticated pystac_client.Client instance.
            collection_id: Optional collection ID to filter by initially.
            provider: STAC provider for authentication/signing (defaults to generic).

        Examples:
            >>> from pystac_client import Client
            >>> client = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
            >>> query = MspcQuery(client, "sentinel-2-l2a")

            >>> # Query without initial collection filter
            >>> query = MspcQuery(client)
            >>> query = query.filter_by_geometry([10.75, 59.91])
        """
        self._client = client
        self._search_params: dict[str, Any] = {}
        if collection_id:
            self._search_params["collections"] = [collection_id]
        self._search_result: pystac.ItemCollection | None = None

        # Use provided provider or fallback to generic
        if provider is None:
            from .providers import GenericProvider

            self.provider: StacProvider = GenericProvider("unknown")
        else:
            self.provider = provider

        logger.debug(
            f"Initialized MspcQuery with collection_id: {collection_id}, provider: {self.provider.get_name()}"
        )

    def filter_by_geometry(
        self, geometry: gpd.GeoDataFrame | dict | list
    ) -> "MspcQuery":
        """Add spatial filter using STAC intersects/bbox.

        Supports multiple geometry input formats:
        - GeoDataFrame: Uses first geometry from the dataframe
        - Dict: GeoJSON geometry object
        - List: Point coordinates [longitude, latitude]

        Args:
            geometry: Geographic filter specification.

        Returns:
            Self for method chaining.

        Raises:
            MspcQueryError: If geometry format is unsupported or invalid.

        Examples:
            >>> # Point coordinates
            >>> query = query.filter_by_geometry([10.7522, 59.9139])  # Oslo

            >>> # GeoJSON geometry
            >>> polygon = {
            ...     "type": "Polygon",
            ...     "coordinates": [[[10.7, 59.9], [10.8, 59.9], [10.8, 60.0], [10.7, 60.0], [10.7, 59.9]]]
            ... }
            >>> query = query.filter_by_geometry(polygon)

            >>> # From GeoDataFrame
            >>> import geopandas as gpd
            >>> gdf = gpd.read_file("area.gpkg")
            >>> query = query.filter_by_geometry(gdf)
        """
        try:
            if isinstance(geometry, gpd.GeoDataFrame):
                if geometry.empty:
                    raise MspcQueryError("GeoDataFrame is empty")
                # Convert to GeoJSON and get first geometry
                geom_json = geometry.geometry.iloc[0].__geo_interface__
                self._search_params["intersects"] = geom_json
                logger.debug("Applied GeoDataFrame spatial filter")

            elif isinstance(geometry, dict):
                # Validate basic GeoJSON structure
                if "type" not in geometry:
                    raise MspcQueryError("Invalid GeoJSON: missing 'type' field")
                self._search_params["intersects"] = geometry
                logger.debug(f"Applied GeoJSON spatial filter: {geometry['type']}")

            elif isinstance(geometry, list) and len(geometry) == 2:
                # Point coordinates [lon, lat]
                lon, lat = geometry
                if not (-180 <= lon <= 180 and -90 <= lat <= 90):
                    raise MspcQueryError(f"Invalid coordinates: [{lon}, {lat}]")

                self._search_params["intersects"] = {
                    "type": "Point",
                    "coordinates": [lon, lat],
                }
                logger.debug(f"Applied point spatial filter: [{lon}, {lat}]")

            else:
                raise MspcQueryError(
                    "Unsupported geometry format. Expected GeoDataFrame, "
                    "GeoJSON dict, or [lon, lat] coordinates."
                )

        except Exception as e:
            if isinstance(e, MspcQueryError):
                raise
            error_msg = f"Failed to apply geometry filter: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

        return self

    def filter_by_time(
        self, start_date: str | datetime, end_date: str | datetime
    ) -> "MspcQuery":
        """Add temporal filter using STAC datetime parameter.

        Args:
            start_date: Start date as ISO string (YYYY-MM-DD) or datetime object.
            end_date: End date as ISO string (YYYY-MM-DD) or datetime object.

        Returns:
            Self for method chaining.

        Raises:
            MspcQueryError: If date format is invalid or date range is invalid.

        Examples:
            >>> # String dates
            >>> query = query.filter_by_time("2024-01-01", "2024-12-31")

            >>> # DateTime objects
            >>> from datetime import datetime
            >>> start = datetime(2024, 1, 1)
            >>> end = datetime(2024, 12, 31)
            >>> query = query.filter_by_time(start, end)
        """
        try:
            if isinstance(start_date, datetime):
                start_str = start_date.isoformat()
            else:
                start_str = str(start_date)
                # Basic validation for string dates
                if len(start_str) < 10 or "-" not in start_str:
                    raise MspcQueryError(f"Invalid start date format: {start_str}")

            if isinstance(end_date, datetime):
                end_str = end_date.isoformat()
            else:
                end_str = str(end_date)
                # Basic validation for string dates
                if len(end_str) < 10 or "-" not in end_str:
                    raise MspcQueryError(f"Invalid end date format: {end_str}")

            # Validate date order
            if start_str > end_str:
                raise MspcQueryError(
                    f"Start date {start_str} is after end date {end_str}"
                )

            self._search_params["datetime"] = f"{start_str}/{end_str}"
            logger.debug(f"Applied temporal filter: {start_str}/{end_str}")

        except Exception as e:
            if isinstance(e, MspcQueryError):
                raise
            error_msg = f"Failed to apply temporal filter: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

        return self

    def filter_by_cloud_cover(self, max_cloud_cover: float) -> "MspcQuery":
        """Add cloud cover filter for optical collections.

        Args:
            max_cloud_cover: Maximum cloud cover percentage (0-100).

        Returns:
            Self for method chaining.

        Raises:
            MspcQueryError: If cloud cover value is invalid.

        Examples:
            >>> # Filter for images with <20% cloud cover
            >>> query = query.filter_by_cloud_cover(20.0)
        """
        try:
            if not (0 <= max_cloud_cover <= 100):
                raise MspcQueryError(
                    f"Cloud cover must be between 0 and 100, got {max_cloud_cover}"
                )

            if "query" not in self._search_params:
                self._search_params["query"] = {}
            self._search_params["query"]["eo:cloud_cover"] = {"lt": max_cloud_cover}

            logger.debug(f"Applied cloud cover filter: <{max_cloud_cover}%")

        except Exception as e:
            if isinstance(e, MspcQueryError):
                raise
            error_msg = f"Failed to apply cloud cover filter: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

        return self

    def filter_by_mgrs_tile(self, tile_id: str) -> "MspcQuery":
        """Add MGRS tile filter for Sentinel-2 collections.

        Args:
            tile_id: MGRS tile identifier (e.g., "31TCJ", "31UDQ").

        Returns:
            Self for method chaining.

        Raises:
            MspcQueryError: If tile_id format is invalid.

        Examples:
            >>> # Filter for specific MGRS tile
            >>> query = query.filter_by_mgrs_tile("31TCJ")

            >>> # Chain with other filters
            >>> query = query.filter_by_mgrs_tile("31TCJ").filter_by_cloud_cover(50)
        """
        try:
            # Basic validation of tile_id format (should be 5 characters: 2 digits + 3 letters)
            if not isinstance(tile_id, str) or len(tile_id) != 5:
                raise MspcQueryError(
                    f"MGRS tile ID must be a 5-character string (e.g., '31TCJ'), got '{tile_id}'"
                )

            # Check basic format: first 2 chars should be digits, last 3 should be letters
            if not (tile_id[:2].isdigit() and tile_id[2:].isalpha()):
                raise MspcQueryError(
                    f"Invalid MGRS tile format. Expected format: DDccc (e.g., '31TCJ'), got '{tile_id}'"
                )

            if "query" not in self._search_params:
                self._search_params["query"] = {}
            self._search_params["query"]["s2:mgrs_tile"] = {"eq": tile_id}

            logger.debug(f"Applied MGRS tile filter: {tile_id}")

        except Exception as e:
            if isinstance(e, MspcQueryError):
                raise
            error_msg = f"Failed to apply MGRS tile filter: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

        return self

    def add_query_filter(
        self, property_name: str, value: Any, operator: str = "eq"
    ) -> "MspcQuery":
        """Add custom property filter.

        Args:
            property_name: STAC item property name to filter on.
            value: Value to compare against.
            operator: Comparison operator ("eq", "lt", "gt", "lte", "gte", "ne").

        Returns:
            Self for method chaining.

        Raises:
            MspcQueryError: If operator is unsupported.

        Examples:
            >>> # Filter by platform
            >>> query = query.add_query_filter("platform", "sentinel-2a")

            >>> # Filter by sun elevation
            >>> query = query.add_query_filter("view:sun_elevation", 30, "gt")
        """
        try:
            valid_operators = {"eq", "lt", "gt", "lte", "gte", "ne"}
            if operator not in valid_operators:
                raise MspcQueryError(
                    f"Invalid operator '{operator}'. Valid operators: {valid_operators}"
                )

            if "query" not in self._search_params:
                self._search_params["query"] = {}
            self._search_params["query"][property_name] = {operator: value}

            logger.debug(f"Applied custom filter: {property_name} {operator} {value}")

        except Exception as e:
            if isinstance(e, MspcQueryError):
                raise
            error_msg = f"Failed to apply custom filter: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

        return self

    def search(self, limit: int | None = None) -> pystac.ItemCollection:
        """Execute search and return STAC items.

        Args:
            limit: Maximum number of items to return.

        Returns:
            Collection of STAC items matching the query criteria.

        Raises:
            MspcQueryError: If search execution fails.

        Examples:
            >>> items = query.search()
            >>> print(f"Found {len(items)} items")

            >>> # Limit results
            >>> items = query.search(limit=10)
        """
        try:
            if limit:
                self._search_params["limit"] = limit

            logger.debug(f"Executing search with parameters: {self._search_params}")
            search = self._client.search(**self._search_params)
            self._search_result = search.item_collection()

            # Sign URLs for access using provider-specific authentication
            self._search_result = self.provider.sign_items(self._search_result)

            logger.info(f"Search completed: {len(self._search_result)} items found")

        except Exception as e:
            error_msg = f"Search execution failed: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

        return self._search_result

    def download(
        self,
        output_dir: Path,
        filename_prefix: str = "mspc",
        assets: list[str] | None = None,
        format: str = "geotiff",
        parallel: bool = True,
        location_name: str | None = None,
        naming_convention: str = "{collection}_{date}_{location}_{item_id}_{asset}",
    ) -> list[Path]:
        """Download matched items to local filesystem with standardized naming.

        Args:
            output_dir: Directory to save downloaded files.
            filename_prefix: Prefix for generated filenames.
            assets: List of asset names to download (None for all available).
            format: Output format ("geotiff", "zarr", "netcdf").
            parallel: Enable parallel downloads.
            location_name: Location name for filename generation.
            naming_convention: Filename pattern with placeholders.

        Returns:
            List of paths to downloaded files.

        Raises:
            MspcDownloadError: If download fails.

        Examples:
            >>> # Download all assets with default naming
            >>> files = query.download(Path("./downloads"))

            >>> # Download specific assets with custom naming
            >>> files = query.download(
            ...     Path("./downloads"),
            ...     assets=["B04", "B03", "B02"],
            ...     location_name="oslo",
            ...     naming_convention="{collection}_{date}_{location}_{asset}"
            ... )
        """
        if self._search_result is None:
            logger.debug("No search result cached, executing search first")
            self._search_result = self.search()

        # Import here to avoid circular imports
        from .download import MspcDownloader

        downloader = MspcDownloader(max_workers=4 if parallel else 1, chunk_size=8192)

        return downloader.download_collection(
            self._search_result,
            output_dir,
            assets=assets,
            filename_prefix=filename_prefix,
            format=format,
            location_name=location_name,
            naming_convention=naming_convention,
        )

    def to_xarray(
        self, assets: list[str] | None = None, chunks: dict[str, int] | None = None
    ) -> xr.Dataset:
        """Convert STAC items to xarray Dataset using odc-stac.

        Args:
            assets: List of asset names to load (None for all available).
            chunks: Dask chunk sizes for dimensions.

        Returns:
            xarray Dataset containing the STAC data.

        Raises:
            MspcQueryError: If conversion fails.

        Examples:
            >>> # Convert all assets with default chunking
            >>> dataset = query.to_xarray()

            >>> # Convert specific assets with custom chunking
            >>> dataset = query.to_xarray(
            ...     assets=["B04", "B03", "B02"],
            ...     chunks={"x": 1024, "y": 1024}
            ... )
        """
        if self._search_result is None:
            logger.debug("No search result cached, executing search first")
            self._search_result = self.search()

        try:
            logger.debug(f"Converting {len(self._search_result)} items to xarray")

            dataset = odc_stac.load(
                self._search_result,
                assets=assets,
                chunks=chunks or {"x": 2048, "y": 2048},
            )

            logger.info(f"Created xarray dataset with shape: {dataset.dims}")
            return dataset

        except Exception as e:
            error_msg = f"Failed to convert STAC items to xarray: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

    def get_metadata(self, detailed: bool = False) -> dict[str, Any]:
        """Get metadata for matched items.

        Args:
            detailed: Include full item metadata in response.

        Returns:
            Dictionary containing search result metadata.

        Examples:
            >>> metadata = query.get_metadata()
            >>> print(f"Found {metadata['item_count']} items")

            >>> # Get detailed metadata including all item properties
            >>> detailed_metadata = query.get_metadata(detailed=True)
        """
        if self._search_result is None:
            logger.debug("No search result cached, executing search first")
            self._search_result = self.search()

        try:
            metadata = {
                "item_count": len(self._search_result),
                "collections": list(
                    {item.collection_id for item in self._search_result}
                ),
                "date_range": self._get_date_range(),
                "spatial_extent": self._get_spatial_extent(),
            }

            if detailed:
                metadata["items"] = [item.to_dict() for item in self._search_result]

            logger.debug(f"Generated metadata for {metadata['item_count']} items")
            return metadata

        except Exception as e:
            error_msg = f"Failed to generate metadata: {e}"
            logger.error(error_msg)
            raise MspcQueryError(error_msg) from e

    def _get_date_range(self) -> dict[str, str]:
        """Get temporal extent of search results."""
        if not self._search_result or len(self._search_result) == 0:
            return {"start": "", "end": ""}

        dates = []
        for item in self._search_result:
            if item.datetime:
                dates.append(item.datetime)

        if not dates:
            return {"start": "", "end": ""}

        dates.sort()
        return {"start": dates[0].isoformat(), "end": dates[-1].isoformat()}

    def _get_spatial_extent(self) -> dict[str, float]:
        """Get spatial extent of search results."""
        if not self._search_result or len(self._search_result) == 0:
            return {"bbox": 0.0}

        min_lon, min_lat = float("inf"), float("inf")
        max_lon, max_lat = float("-inf"), float("-inf")

        for item in self._search_result:
            if item.bbox:
                bbox = item.bbox
                min_lon = min(min_lon, bbox[0])
                min_lat = min(min_lat, bbox[1])
                max_lon = max(max_lon, bbox[2])
                max_lat = max(max_lat, bbox[3])

        if min_lon == float("inf"):
            return {"bbox": 0.0}

        return {"bbox": float(min_lon)}
