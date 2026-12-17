"""Abstract base collection handler for CDSE data products.

This module provides the abstract base class that defines the interface for
collection-specific handlers. All collection handlers must inherit from this
base class and implement the required abstract methods.
"""

from abc import ABC
from abc import abstractmethod
import asyncio
import contextlib
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.core.odata_translated import CDSEODataTranslatedClient
from cdse_download.core.stac_translated import CDSESTACTranslatedClient
from cdse_download.models.odata import ODataQuery
from cdse_download.models.stac import STACSearchQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent


class CollectionHandler(ABC):
    """Abstract base class for collection-specific handlers.

    This class provides a simplified interface over OData and STAC clients
    for accessing collection-specific data products with predefined filters
    and validation logic.
    """

    def __init__(
        self,
        auth: CDSEAuth | None = None,
        use_stac: bool = True,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        """Initialize collection handler.

        Args:
            auth: CDSEAuth instance for authentication
            use_stac: Use STAC API (True) or OData API (False)
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
        """
        self.auth = auth or CDSEAuth()
        self.use_stac = use_stac
        self.timeout = timeout
        self.max_retries = max_retries

        # Initialize clients with translation support
        if use_stac:
            self.stac_client = CDSESTACTranslatedClient(
                auth=self.auth,
                timeout=timeout,
                max_retries=max_retries,
            )
            self.odata_client = None
        else:
            self.odata_client = CDSEODataTranslatedClient(
                auth=self.auth,
                timeout=timeout,
                max_retries=max_retries,
            )
            self.stac_client = None

    @property
    @abstractmethod
    def collection_id(self) -> str:
        """Get the collection identifier."""

    @property
    @abstractmethod
    def supported_product_types(self) -> list[str]:
        """Get list of supported product types for this collection."""

    @property
    @abstractmethod
    def supported_processing_levels(self) -> list[str]:
        """Get list of supported processing levels for this collection."""

    @property
    @abstractmethod
    def platform_names(self) -> list[str]:
        """Get list of platform names for this collection."""

    @property
    @abstractmethod
    def instrument_names(self) -> list[str]:
        """Get list of instrument names for this collection."""

    def validate_product_type(self, product_type: str) -> bool:
        """Validate if product type is supported by this collection.

        Args:
            product_type: Product type to validate

        Returns:
            True if product type is supported
        """
        return product_type in self.supported_product_types

    def validate_processing_level(self, processing_level: str) -> bool:
        """Validate if processing level is supported by this collection.

        Args:
            processing_level: Processing level to validate

        Returns:
            True if processing level is supported
        """
        return processing_level in self.supported_processing_levels

    def validate_platform(self, platform: str) -> bool:
        """Validate if platform is supported by this collection.

        Args:
            platform: Platform name to validate

        Returns:
            True if platform is supported
        """
        return platform in self.platform_names

    def validate_instrument(self, instrument: str) -> bool:
        """Validate if instrument is supported by this collection.

        Args:
            instrument: Instrument name to validate

        Returns:
            True if instrument is supported
        """
        return instrument in self.instrument_names

    async def get_collection_metadata(self) -> dict[str, Any]:
        """Get collection metadata.

        Returns:
            Collection metadata dictionary

        Raises:
            CDSEError: If metadata retrieval fails
        """
        if self.use_stac and self.stac_client:
            collection = await self.stac_client.get_collection(self.collection_id)
            return {
                "id": collection.id,
                "title": collection.title,
                "description": collection.description,
                "extent": collection.extent.to_dict()
                if hasattr(collection.extent, "to_dict")
                else collection.extent,
                "license": collection.license,
                "providers": [
                    provider.to_dict() if hasattr(provider, "to_dict") else provider
                    for provider in collection.providers
                ],
                "summaries": collection.summaries,
                "item_count": collection.item_count,
            }
        # For OData, we would need to implement collection metadata retrieval
        # This is a placeholder implementation
        return {
            "id": self.collection_id,
            "title": f"{self.collection_id} Collection",
            "description": f"Collection for {self.collection_id} data products",
            "supported_product_types": self.supported_product_types,
            "supported_processing_levels": self.supported_processing_levels,
            "platform_names": self.platform_names,
            "instrument_names": self.instrument_names,
        }

    async def search_products(
        self,
        bbox: BoundingBox | None = None,
        temporal_extent: TemporalExtent | None = None,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> list[CDSEProduct]:
        """Search for products with collection-specific filters.

        Args:
            bbox: Spatial bounding box filter
            temporal_extent: Temporal extent filter
            product_types: List of product types to include
            processing_levels: List of processing levels to include
            platforms: List of platforms to include
            instruments: List of instruments to include
            cloud_cover: Cloud cover percentage range (min, max)
            limit: Maximum number of products to return
            **kwargs: Additional collection-specific filters

        Returns:
            List of matching products

        Raises:
            CDSEError: If search fails
            ValueError: If invalid filters are provided
        """
        # Validate filters
        if product_types:
            invalid_types = [
                pt for pt in product_types if not self.validate_product_type(pt)
            ]
            if invalid_types:
                raise ValueError(
                    f"Invalid product types for {self.collection_id}: {invalid_types}",
                )

        if processing_levels:
            invalid_levels = [
                pl for pl in processing_levels if not self.validate_processing_level(pl)
            ]
            if invalid_levels:
                raise ValueError(
                    f"Invalid processing levels for {self.collection_id}: {invalid_levels}",
                )

        if platforms:
            invalid_platforms = [p for p in platforms if not self.validate_platform(p)]
            if invalid_platforms:
                raise ValueError(
                    f"Invalid platforms for {self.collection_id}: {invalid_platforms}",
                )

        if instruments:
            invalid_instruments = [
                i for i in instruments if not self.validate_instrument(i)
            ]
            if invalid_instruments:
                raise ValueError(
                    f"Invalid instruments for {self.collection_id}: {invalid_instruments}",
                )

        logger.debug(
            f"Searching {self.collection_id} products with filters: bbox={bbox}, temporal={temporal_extent}",
        )

        if self.use_stac and self.stac_client:
            return await self._search_stac(
                bbox=bbox,
                temporal_extent=temporal_extent,
                product_types=product_types,
                processing_levels=processing_levels,
                platforms=platforms,
                instruments=instruments,
                cloud_cover=cloud_cover,
                limit=limit,
                **kwargs,
            )
        return await self._search_odata(
            bbox=bbox,
            temporal_extent=temporal_extent,
            product_types=product_types,
            processing_levels=processing_levels,
            platforms=platforms,
            instruments=instruments,
            cloud_cover=cloud_cover,
            limit=limit,
            **kwargs,
        )

    async def _search_stac(
        self,
        bbox: BoundingBox | None = None,
        temporal_extent: TemporalExtent | None = None,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> list[CDSEProduct]:
        """Search using STAC API."""
        if not self.stac_client:
            raise RuntimeError("STAC client not initialized")

        # Build STAC query
        query = STACSearchQuery(
            collections=[self.collection_id],
            limit=limit,
        )

        # Add spatial filter
        if bbox:
            query.bbox = bbox.to_list()

        # Add temporal filter
        if temporal_extent:
            # Ensure timezone-aware datetime strings for STAC API
            start_str = (
                temporal_extent.start.replace(tzinfo=UTC).isoformat()
                if temporal_extent.start.tzinfo is None
                else temporal_extent.start.isoformat()
            )
            end_str = (
                temporal_extent.end.replace(tzinfo=UTC).isoformat()
                if temporal_extent.end.tzinfo is None
                else temporal_extent.end.isoformat()
            )
            query.datetime = f"{start_str}/{end_str}"

        # Add collection-specific filters
        query = self._add_stac_filters(
            query,
            product_types=product_types,
            processing_levels=processing_levels,
            platforms=platforms,
            instruments=instruments,
            cloud_cover=cloud_cover,
            **kwargs,
        )

        # Search items
        result = await self.stac_client.search_items(query)

        # Convert STAC items to CDSEProduct objects
        return [self._stac_item_to_product(item) for item in result.features]

    async def _search_odata(
        self,
        bbox: BoundingBox | None = None,
        temporal_extent: TemporalExtent | None = None,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> list[CDSEProduct]:
        """Search using OData API."""
        if not self.odata_client:
            raise RuntimeError("OData client not initialized")

        # Build OData query
        query = ODataQuery()
        query.top = limit

        # Build filter conditions
        filter_conditions = [f"Collection eq '{self.collection_id}'"]

        # Add spatial filter
        if bbox:
            # OData spatial filters use OGC WKT format
            wkt_polygon = f"POLYGON(({bbox.west} {bbox.south},{bbox.east} {bbox.south},{bbox.east} {bbox.north},{bbox.west} {bbox.north},{bbox.west} {bbox.south}))"
            filter_conditions.append(
                f"OData.CSC.Intersects(area=geography'{wkt_polygon}')",
            )

        # Add temporal filter
        if temporal_extent:
            filter_conditions.append(
                f"ContentDate/Start ge {temporal_extent.start.isoformat()}Z",
            )
            filter_conditions.append(
                f"ContentDate/Start le {temporal_extent.end.isoformat()}Z",
            )

        # Add collection-specific filters
        additional_filters = self._build_odata_filters(
            product_types=product_types,
            processing_levels=processing_levels,
            platforms=platforms,
            instruments=instruments,
            cloud_cover=cloud_cover,
            **kwargs,
        )
        filter_conditions.extend(additional_filters)

        # Combine filters
        if filter_conditions:
            query.filter = " and ".join(filter_conditions)

        # Search products
        response = await self.odata_client.search_products(query)
        return response.products

    @abstractmethod
    def _add_stac_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> STACSearchQuery:
        """Add collection-specific filters to STAC query.

        Args:
            query: Base STAC search query
            product_types: Product types filter
            processing_levels: Processing levels filter
            platforms: Platforms filter
            instruments: Instruments filter
            cloud_cover: Cloud cover filter
            **kwargs: Additional collection-specific filters

        Returns:
            Updated STAC query
        """

    @abstractmethod
    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Build collection-specific OData filter conditions.

        Args:
            product_types: Product types filter
            processing_levels: Processing levels filter
            platforms: Platforms filter
            instruments: Instruments filter
            cloud_cover: Cloud cover filter
            **kwargs: Additional collection-specific filters

        Returns:
            List of OData filter conditions
        """

    def _stac_item_to_product(self, item: Any) -> CDSEProduct:
        """Convert STAC item to CDSEProduct.

        Args:
            item: STAC item object

        Returns:
            CDSEProduct object
        """
        # Extract basic properties
        properties = item.properties

        # Extract sensing time
        sensing_time = datetime.now()
        if "datetime" in properties:
            with contextlib.suppress(ValueError, AttributeError):
                sensing_time = datetime.fromisoformat(properties["datetime"])

        # Extract file size from assets
        file_size = 0
        assets = {}
        for key, asset in item.assets.items():
            if hasattr(asset, "file_size") and asset.file_size:
                file_size += asset.file_size
            # Convert STAC asset to CDSE asset format
            assets[key] = {
                "href": asset.href,
                "title": asset.title or key,
                "media_type": asset.type or "application/octet-stream",
                "file_size": asset.file_size,
                "checksum": asset.checksum,
                "roles": asset.roles or [],
            }

        # Extract download URL from data asset
        download_url = ""
        data_asset = item.assets.get("data")
        if data_asset and hasattr(data_asset, "href"):
            download_url = data_asset.href

        return CDSEProduct(
            id=item.id,
            collection=item.collection or self.collection_id,
            title=properties.get("title", item.id),
            description=properties.get("description", ""),
            geometry=item.geometry,
            properties=properties,
            assets=assets,  # Use converted assets
            download_url=download_url,
            file_size=file_size,
            checksum=None,  # Extract from assets if available
            processing_level=properties.get("processing:level", ""),
            platform=properties.get("platform", ""),
            instrument=properties.get("instruments", [""])[0]
            if properties.get("instruments")
            else "",
            product_type=properties.get("product_type", ""),
            sensing_time=sensing_time,
        )

    async def search_by_geopackage(
        self,
        geopackage_path: str | Path,
        temporal_extent: TemporalExtent | None = None,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> list[CDSEProduct]:
        """Search for products using geopackage bounds as spatial filter.

        Args:
            geopackage_path: Path to geopackage file for spatial bounds
            temporal_extent: Temporal extent filter
            product_types: List of product types to include
            processing_levels: List of processing levels to include
            platforms: List of platforms to include
            instruments: List of instruments to include
            cloud_cover: Cloud cover percentage range (min, max)
            limit: Maximum number of products to return
            **kwargs: Additional collection-specific filters

        Returns:
            List of matching products

        Raises:
            CDSEError: If search fails
            ValueError: If invalid filters are provided or geopackage cannot be read
        """
        try:
            # Extract bounds from geopackage
            bbox = BoundingBox.from_geopackage(str(geopackage_path))
            logger.info(f"Extracted spatial filter from geopackage: {bbox}")

            # Perform regular search with extracted bbox
            return await self.search_products(
                bbox=bbox,
                temporal_extent=temporal_extent,
                product_types=product_types,
                processing_levels=processing_levels,
                platforms=platforms,
                instruments=instruments,
                cloud_cover=cloud_cover,
                limit=limit,
                **kwargs,
            )
        except Exception as e:
            logger.error(f"Error in geopackage-based search: {e}")
            raise

    async def search_and_save(
        self,
        output_path: str | Path,
        bbox: BoundingBox | None = None,
        geopackage_path: str | Path | None = None,
        temporal_extent: TemporalExtent | None = None,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        limit: int | None = None,
        layer_name: str = "search_results",
        **kwargs: Any,
    ) -> tuple[list[CDSEProduct], Path]:
        """Search for products and save results to geopackage.

        Args:
            output_path: Path for output geopackage file
            bbox: Spatial bounding box filter (ignored if geopackage_path provided)
            geopackage_path: Path to geopackage file for spatial bounds (takes precedence over bbox)
            temporal_extent: Temporal extent filter
            product_types: List of product types to include
            processing_levels: List of processing levels to include
            platforms: List of platforms to include
            instruments: List of instruments to include
            cloud_cover: Cloud cover percentage range (min, max)
            limit: Maximum number of products to return
            layer_name: Name of the layer in the output geopackage
            **kwargs: Additional collection-specific filters

        Returns:
            Tuple of (list of products, path to saved geopackage)

        Raises:
            CDSEError: If search fails
            ValueError: If invalid filters are provided
        """
        # Determine spatial filter
        search_bbox = bbox
        if geopackage_path:
            search_bbox = BoundingBox.from_geopackage(str(geopackage_path))
            logger.info(f"Using spatial filter from geopackage: {search_bbox}")

        # Search for products
        products = await self.search_products(
            bbox=search_bbox,
            temporal_extent=temporal_extent,
            product_types=product_types,
            processing_levels=processing_levels,
            platforms=platforms,
            instruments=instruments,
            cloud_cover=cloud_cover,
            limit=limit,
            **kwargs,
        )

        # Save results to geopackage
        try:
            from cdse_download.utils.geopackage import save_search_results_to_geopackage

            saved_path = save_search_results_to_geopackage(
                products=products,
                output_path=output_path,
                layer_name=layer_name,
            )

            logger.info(
                f"Search completed: {len(products)} products saved to {saved_path}"
            )
            return products, saved_path

        except ImportError as e:
            raise ImportError(
                "Geopackage support requires geopandas. "
                "Install with: pip install geopandas"
            ) from e

    # Synchronous wrappers for backward compatibility
    def get_collection_metadata_sync(self) -> dict[str, Any]:
        """Synchronous wrapper for get_collection_metadata method."""
        return asyncio.run(self.get_collection_metadata())

    def search_products_sync(
        self,
        bbox: BoundingBox | None = None,
        temporal_extent: TemporalExtent | None = None,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> list[CDSEProduct]:
        """Synchronous wrapper for search_products method."""
        return asyncio.run(
            self.search_products(
                bbox=bbox,
                temporal_extent=temporal_extent,
                product_types=product_types,
                processing_levels=processing_levels,
                platforms=platforms,
                instruments=instruments,
                cloud_cover=cloud_cover,
                limit=limit,
                **kwargs,
            ),
        )

    def search_by_geopackage_sync(
        self,
        geopackage_path: str | Path,
        temporal_extent: TemporalExtent | None = None,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> list[CDSEProduct]:
        """Synchronous wrapper for search_by_geopackage method."""
        return asyncio.run(
            self.search_by_geopackage(
                geopackage_path=geopackage_path,
                temporal_extent=temporal_extent,
                product_types=product_types,
                processing_levels=processing_levels,
                platforms=platforms,
                instruments=instruments,
                cloud_cover=cloud_cover,
                limit=limit,
                **kwargs,
            ),
        )

    def search_and_save_sync(
        self,
        output_path: str | Path,
        bbox: BoundingBox | None = None,
        geopackage_path: str | Path | None = None,
        temporal_extent: TemporalExtent | None = None,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        limit: int | None = None,
        layer_name: str = "search_results",
        **kwargs: Any,
    ) -> tuple[list[CDSEProduct], Path]:
        """Synchronous wrapper for search_and_save method."""
        return asyncio.run(
            self.search_and_save(
                output_path=output_path,
                bbox=bbox,
                geopackage_path=geopackage_path,
                temporal_extent=temporal_extent,
                product_types=product_types,
                processing_levels=processing_levels,
                platforms=platforms,
                instruments=instruments,
                cloud_cover=cloud_cover,
                limit=limit,
                layer_name=layer_name,
                **kwargs,
            ),
        )
