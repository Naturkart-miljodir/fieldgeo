"""Landsat collection handlers for CDSE data products.

This module provides collection-specific handlers for Landsat satellite data products,
including Landsat 8 and Landsat 9 with OLI/TIRS instruments for land observation
and monitoring applications.
"""

from typing import Any

from loguru import logger

from cdse_download.models.stac import STACSearchQuery

from .base import CollectionHandler


class LandsatHandler(CollectionHandler):
    """Handler for Landsat satellite data products.

    Landsat missions provide long-term Earth observation data for land monitoring,
    environmental assessment, and scientific research applications.
    """

    @property
    def collection_id(self) -> str:
        """Get the Landsat collection identifier."""
        # Note: Landsat collections are not yet available in CDSE STAC API
        # They are available through S3 paths and EOData Catalogue
        # This will be updated when STAC support is added
        return "landsat-8-l1"

    def get_collection_id_for_product_type(
        self, product_type: str | None = None, platform: str | None = None
    ) -> str:
        """Get collection ID based on product type and platform.

        Args:
            product_type: Product type (L1TP, L1GT, L1GS, L2SP, L2SR)
            platform: Platform (LANDSAT-8, LANDSAT-9, etc.)

        Returns:
            Collection ID for the product type and platform

        Note:
            Landsat collections are not yet available in CDSE STAC API.
            They are available through S3 paths and EOData Catalogue.
            This mapping will be updated when STAC support is added.
        """
        # Default mappings - these may need to be updated when STAC support is added
        if (platform and "LANDSAT-8" in platform) or "LANDSAT_8" in platform:
            if product_type and "L2" in product_type:
                return "landsat-8-l2"
            return "landsat-8-l1"
        if (platform and "LANDSAT-9" in platform) or "LANDSAT_9" in platform:
            if product_type and "L2" in product_type:
                return "landsat-9-l2"
            return "landsat-9-l1"
        # Default to Landsat-8 L1
        return "landsat-8-l1"

    @property
    def supported_product_types(self) -> list[str]:
        """Get supported Landsat product types."""
        return [
            "L1TP",  # Level-1 Terrain Precision Corrected
            "L1GT",  # Level-1 Systematically Terrain Corrected
            "L1GS",  # Level-1 Systematically Corrected
            "L2SP",  # Level-2 Surface Reflectance
            "L2SR",  # Level-2 Surface Reflectance (alternative naming)
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get supported Landsat processing levels."""
        return ["LEVEL1", "LEVEL2"]

    @property
    def platform_names(self) -> list[str]:
        """Get Landsat platform names."""
        return [
            "LANDSAT-8",
            "LANDSAT_8",
            "LANDSAT-9",
            "LANDSAT_9",
            "LANDSAT-7",
            "LANDSAT_7",
            "LANDSAT-5",
            "LANDSAT_5",
        ]

    @property
    def instrument_names(self) -> list[str]:
        """Get Landsat instrument names."""
        return [
            "OLI",  # Operational Land Imager (Landsat 8/9)
            "TIRS",  # Thermal Infrared Sensor (Landsat 8/9)
            "OLI_TIRS",  # Combined OLI and TIRS
            "ETM+",  # Enhanced Thematic Mapper Plus (Landsat 7)
            "TM",  # Thematic Mapper (Landsat 5)
        ]

    @property
    def supported_collection_tiers(self) -> list[str]:
        """Get supported Landsat collection tiers."""
        return [
            "T1",  # Tier 1 - highest geometric accuracy
            "T2",  # Tier 2 - lower geometric accuracy
            "RT",  # Real-time - expedited processing
        ]

    @property
    def supported_collection_categories(self) -> list[str]:
        """Get supported Landsat collection categories."""
        return [
            "C01",  # Collection 1
            "C02",  # Collection 2 (current standard)
        ]

    @property
    def supported_wrs_paths(self) -> list[int]:
        """Get example WRS (Worldwide Reference System) path numbers."""
        return list(range(1, 234))  # WRS-2 paths 1-233

    @property
    def supported_wrs_rows(self) -> list[int]:
        """Get example WRS (Worldwide Reference System) row numbers."""
        return list(range(1, 249))  # WRS-2 rows 1-248

    def validate_wrs_path(self, path: int) -> bool:
        """Validate WRS path number.

        Args:
            path: WRS path number to validate

        Returns:
            True if path is valid
        """
        return 1 <= path <= 233

    def validate_wrs_row(self, row: int) -> bool:
        """Validate WRS row number.

        Args:
            row: WRS row number to validate

        Returns:
            True if row is valid
        """
        return 1 <= row <= 248

    def _add_stac_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        collection_tiers: list[str] | None = None,
        collection_categories: list[str] | None = None,
        wrs_path: int | None = None,
        wrs_row: int | None = None,
        wrs_paths: list[int] | None = None,
        wrs_rows: list[int] | None = None,
        **_kwargs: Any,
    ) -> STACSearchQuery:
        """Add Landsat specific filters to STAC query."""
        # Initialize query dict if not exists
        if not hasattr(query, "query") or query.query is None:
            query.query = {}

        # Add product type filter
        if product_types:
            query.query["product_type"] = {"in": product_types}

        # Add processing level filter
        if processing_levels:
            query.query["processing:level"] = {"in": processing_levels}

        # Add platform filter
        if platforms:
            query.query["platform"] = {"in": platforms}

        # Add instrument filter
        if instruments:
            query.query["instruments"] = {"in": instruments}

        # Add cloud cover filter
        if cloud_cover:
            min_cloud, max_cloud = cloud_cover
            query.query["eo:cloud_cover"] = {"gte": min_cloud, "lte": max_cloud}

        # Add collection tier filter
        if collection_tiers:
            query.query["landsat:collection_tier"] = {"in": collection_tiers}

        # Add collection category filter
        if collection_categories:
            query.query["landsat:collection_category"] = {"in": collection_categories}

        # Add WRS path filter (single value)
        if wrs_path is not None:
            if not self.validate_wrs_path(wrs_path):
                raise ValueError(
                    f"Invalid WRS path: {wrs_path}. Must be between 1 and 233.",
                )
            query.query["landsat:wrs_path"] = {"eq": wrs_path}

        # Add WRS row filter (single value)
        if wrs_row is not None:
            if not self.validate_wrs_row(wrs_row):
                raise ValueError(
                    f"Invalid WRS row: {wrs_row}. Must be between 1 and 248.",
                )
            query.query["landsat:wrs_row"] = {"eq": wrs_row}

        # Add WRS paths filter (multiple values)
        if wrs_paths:
            invalid_paths = [p for p in wrs_paths if not self.validate_wrs_path(p)]
            if invalid_paths:
                raise ValueError(
                    f"Invalid WRS paths: {invalid_paths}. Must be between 1 and 233.",
                )
            query.query["landsat:wrs_path"] = {"in": wrs_paths}

        # Add WRS rows filter (multiple values)
        if wrs_rows:
            invalid_rows = [r for r in wrs_rows if not self.validate_wrs_row(r)]
            if invalid_rows:
                raise ValueError(
                    f"Invalid WRS rows: {invalid_rows}. Must be between 1 and 248.",
                )
            query.query["landsat:wrs_row"] = {"in": wrs_rows}

        logger.debug(f"Added Landsat STAC filters: {query.query}")
        return query

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        collection_tiers: list[str] | None = None,
        collection_categories: list[str] | None = None,
        wrs_path: int | None = None,
        wrs_row: int | None = None,
        wrs_paths: list[int] | None = None,
        wrs_rows: list[int] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Build Landsat specific OData filter conditions."""
        filters = []

        # Add product type filter
        if product_types:
            type_conditions = [f"ProductType eq '{pt}'" for pt in product_types]
            filters.append(f"({' or '.join(type_conditions)})")

        # Add processing level filter
        if processing_levels:
            level_conditions = [
                f"ProcessingLevel eq '{pl}'" for pl in processing_levels
            ]
            filters.append(f"({' or '.join(level_conditions)})")

        # Add platform filter
        if platforms:
            platform_conditions = [f"contains(Name,'{p}')" for p in platforms]
            filters.append(f"({' or '.join(platform_conditions)})")

        # Add instrument filter
        if instruments:
            instrument_conditions = [f"Instrument eq '{i}'" for i in instruments]
            filters.append(f"({' or '.join(instrument_conditions)})")

        # Add cloud cover filter
        if cloud_cover:
            min_cloud, max_cloud = cloud_cover
            filters.append(f"CloudCoveragePercentage ge {min_cloud}")
            filters.append(f"CloudCoveragePercentage le {max_cloud}")

        # Add collection tier filter
        if collection_tiers:
            tier_conditions = [f"contains(Name,'{tier}')" for tier in collection_tiers]
            filters.append(f"({' or '.join(tier_conditions)})")

        # Add collection category filter
        if collection_categories:
            cat_conditions = [
                f"contains(Name,'{cat}')" for cat in collection_categories
            ]
            filters.append(f"({' or '.join(cat_conditions)})")

        # Add WRS path filter (single value)
        if wrs_path is not None:
            if not self.validate_wrs_path(wrs_path):
                raise ValueError(
                    f"Invalid WRS path: {wrs_path}. Must be between 1 and 233.",
                )
            path_str = f"{wrs_path:03d}"  # Zero-padded 3-digit format
            filters.append(f"contains(Name,'{path_str}')")

        # Add WRS row filter (single value)
        if wrs_row is not None:
            if not self.validate_wrs_row(wrs_row):
                raise ValueError(
                    f"Invalid WRS row: {wrs_row}. Must be between 1 and 248.",
                )
            row_str = f"{wrs_row:03d}"  # Zero-padded 3-digit format
            filters.append(f"contains(Name,'{row_str}')")

        # Add WRS paths filter (multiple values)
        if wrs_paths:
            invalid_paths = [p for p in wrs_paths if not self.validate_wrs_path(p)]
            if invalid_paths:
                raise ValueError(
                    f"Invalid WRS paths: {invalid_paths}. Must be between 1 and 233.",
                )
            path_conditions = [f"contains(Name,'{p:03d}')" for p in wrs_paths]
            filters.append(f"({' or '.join(path_conditions)})")

        # Add WRS rows filter (multiple values)
        if wrs_rows:
            invalid_rows = [r for r in wrs_rows if not self.validate_wrs_row(r)]
            if invalid_rows:
                raise ValueError(
                    f"Invalid WRS rows: {invalid_rows}. Must be between 1 and 248.",
                )
            row_conditions = [f"contains(Name,'{r:03d}')" for r in wrs_rows]
            filters.append(f"({' or '.join(row_conditions)})")

        logger.debug(f"Built Landsat OData filters: {filters}")
        return filters

    async def search_by_wrs_tile(
        self,
        path: int,
        row: int,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for Landsat products by WRS path/row tile.

        Args:
            path: WRS path number (1-233)
            row: WRS row number (1-248)
            product_types: List of product types to include
            processing_levels: List of processing levels to include
            platforms: List of platforms to include
            cloud_cover: Cloud cover percentage range (min, max)
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid WRS path or row
        """
        return await self.search_products(
            wrs_path=path,
            wrs_row=row,
            product_types=product_types,
            processing_levels=processing_levels,
            platforms=platforms,
            cloud_cover=cloud_cover,
            **kwargs,
        )

    async def search_by_collection_tier(
        self,
        tier: str,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for Landsat products by collection tier.

        Args:
            tier: Collection tier (T1, T2, RT)
            product_types: List of product types to include
            processing_levels: List of processing levels to include
            platforms: List of platforms to include
            cloud_cover: Cloud cover percentage range (min, max)
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid collection tier
        """
        if tier not in self.supported_collection_tiers:
            raise ValueError(
                f"Invalid collection tier: {tier}. Supported tiers: {self.supported_collection_tiers}",
            )

        return await self.search_products(
            collection_tiers=[tier],
            product_types=product_types,
            processing_levels=processing_levels,
            platforms=platforms,
            cloud_cover=cloud_cover,
            **kwargs,
        )

    # Synchronous wrappers
    def search_by_wrs_tile_sync(
        self,
        path: int,
        row: int,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_wrs_tile method."""
        import asyncio

        return asyncio.run(
            self.search_by_wrs_tile(
                path=path,
                row=row,
                product_types=product_types,
                processing_levels=processing_levels,
                platforms=platforms,
                cloud_cover=cloud_cover,
                **kwargs,
            ),
        )

    def search_by_collection_tier_sync(
        self,
        tier: str,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_collection_tier method."""
        import asyncio

        return asyncio.run(
            self.search_by_collection_tier(
                tier=tier,
                product_types=product_types,
                processing_levels=processing_levels,
                platforms=platforms,
                cloud_cover=cloud_cover,
                **kwargs,
            ),
        )
