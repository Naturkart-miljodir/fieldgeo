"""S2GLC (Sentinel-2 Global Land Cover) collection handler for CDSE data products.

This module provides collection-specific handler for S2GLC (Sentinel-2 Global Land Cover)
data products, a high-resolution land cover mapping dataset derived from Sentinel-2
multispectral imagery with 10m spatial resolution and 13 land cover classes.

The S2GLC dataset is part of the European Space Agency's (ESA) land monitoring activities
and provides land cover maps for specific geographic areas and temporal periods:
- Europe: 2017 coverage
- Poland: 2019-2021 coverage
"""

from typing import Any

from loguru import logger

from cdse_download.models.stac import STACSearchQuery

from .base import CollectionHandler


class S2GLCHandler(CollectionHandler):
    """Handler for S2GLC (Sentinel-2 Global Land Cover) data products.

    S2GLC provides high-resolution (10m) land cover classification maps derived from
    Sentinel-2 multispectral imagery. The dataset uses a 13-class nomenclature adapted
    from the CORINE Land Cover classification scheme and is specifically designed for
    land monitoring applications.

    Key features:
    - 10m spatial resolution (native Sentinel-2 MSI resolution)
    - 13 land cover classes
    - Geographic coverage: Europe (2017), Poland (2019-2021)
    - Based on Sentinel-2 Level-2A atmospherically corrected imagery
    - Analysis-ready land cover data products
    """

    @property
    def collection_id(self) -> str:
        """Get the S2GLC collection identifier."""
        return "S2GLC"

    def get_collection_id_for_product_type(
        self,
        product_type: str | None = None,
        geographic_scope: str | None = None,
        temporal_period: str | None = None,
    ) -> str:
        """Get collection ID based on product type and geographic parameters.

        Args:
            product_type: Product type (S2GLC_LC for land cover)
            geographic_scope: Geographic scope (Europe, Poland)
            temporal_period: Temporal period (2017, 2019-2021)

        Returns:
            Collection ID for the product configuration
        """
        # S2GLC currently has a single collection ID for all variants
        # The geographic scope and temporal period are handled through
        # metadata and product naming conventions
        return "S2GLC"

    @property
    def supported_product_types(self) -> list[str]:
        """Get supported S2GLC product types."""
        return [
            "S2GLC_LC",  # Land Cover classification
            "LAND_COVER",  # Generic land cover
            "LC",  # Short form land cover
            "CLASSIFICATION",  # Classification product
            "S2GLC",  # Main product identifier
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get supported S2GLC processing levels."""
        return [
            "LEVEL3",  # Analysis Ready Data (ARD) classification product
            "LEVEL4",  # Derived/composite land cover product
        ]

    @property
    def platform_names(self) -> list[str]:
        """Get S2GLC platform names."""
        return [
            "SENTINEL-2A",
            "SENTINEL-2B",
            "SENTINEL-2",  # Generic Sentinel-2
            "MULTISENSOR",  # Multi-temporal Sentinel-2 composite
        ]

    @property
    def instrument_names(self) -> list[str]:
        """Get S2GLC instrument names."""
        return [
            "MSI",  # Sentinel-2 MultiSpectral Instrument
            "MULTISPECTRAL",  # Generic multispectral
        ]

    @property
    def supported_geographic_scopes(self) -> list[str]:
        """Get supported geographic scopes for S2GLC products."""
        return [
            "europe",  # Europe coverage (2017)
            "poland",  # Poland coverage (2019-2021)
            "european",  # Alternative Europe naming
            "continental",  # Continental scale
            "national",  # National scale (Poland)
            "regional",  # Regional scale coverage
        ]

    @property
    def supported_temporal_periods(self) -> list[str]:
        """Get supported temporal periods for S2GLC products."""
        return [
            "2017",  # Europe 2017
            "2019-2021",  # Poland 2019-2021
            "2019",  # Single year subset
            "2020",  # Single year subset
            "2021",  # Single year subset
            "multi-annual",  # Multi-year composite
            "annual",  # Annual product
        ]

    @property
    def supported_land_cover_classes(self) -> list[str]:
        """Get supported land cover classification classes (13-class nomenclature)."""
        return [
            "1",  # Artificial surfaces (urban areas, infrastructure)
            "2",  # Agricultural areas (croplands)
            "3",  # Pastures (grasslands used for grazing)
            "4",  # Forest areas (broadleaf, coniferous, mixed)
            "5",  # Shrubland (natural shrubs and bushes)
            "6",  # Sparse vegetation (areas with limited vegetation)
            "7",  # Bare areas (exposed soil, rock surfaces)
            "8",  # Water bodies (rivers, lakes, coastal waters)
            "9",  # Wetlands (marshes, peatlands)
            "10",  # Snow and ice (permanent snow, glaciers)
            "11",  # Clouds (cloud cover areas)
            "12",  # Cloud shadows (areas affected by cloud shadows)
            "13",  # No data (areas with no valid classification)
        ]

    @property
    def land_cover_class_descriptions(self) -> dict[str, str]:
        """Get detailed descriptions of S2GLC land cover classes."""
        return {
            "1": "Artificial surfaces - Urban areas, buildings, roads, and other infrastructure",
            "2": "Agricultural areas - Croplands, cultivated fields, and farming areas",
            "3": "Pastures - Grasslands used for grazing livestock",
            "4": "Forest areas - Trees including broadleaf, coniferous, and mixed forests",
            "5": "Shrubland - Natural shrubs, bushes, and woody vegetation",
            "6": "Sparse vegetation - Areas with limited or scattered vegetation cover",
            "7": "Bare areas - Exposed soil, rock surfaces, and unvegetated land",
            "8": "Water bodies - Rivers, lakes, reservoirs, and coastal waters",
            "9": "Wetlands - Marshes, swamps, peatlands, and other wetland areas",
            "10": "Snow and ice - Permanent snow cover, glaciers, and ice",
            "11": "Clouds - Areas obscured by cloud cover during acquisition",
            "12": "Cloud shadows - Areas affected by shadows cast by clouds",
            "13": "No data - Areas with no valid classification or missing data",
        }

    @property
    def supported_resolutions(self) -> list[str]:
        """Get supported spatial resolutions for S2GLC products."""
        return [
            "10m",  # Native resolution (10 meters)
        ]

    @property
    def supported_coordinate_systems(self) -> list[str]:
        """Get supported coordinate reference systems for S2GLC products."""
        return [
            "EPSG:3035",  # ETRS89 / LAEA Europe (primary for Europe coverage)
            "EPSG:2180",  # ETRS89 / Poland CS92 (for Poland-specific products)
            "EPSG:4326",  # WGS84 Geographic (for global compatibility)
            "UTM",  # Various UTM zones depending on geographic location
        ]

    @property
    def supported_data_formats(self) -> list[str]:
        """Get supported data formats for S2GLC products."""
        return [
            "GeoTIFF",  # Primary raster format
            "COG",  # Cloud Optimized GeoTIFF
            "NetCDF",  # Network Common Data Format
            "JP2",  # JPEG 2000 format
        ]

    def validate_geographic_scope(self, scope: str) -> bool:
        """Validate if geographic scope is supported by S2GLC products.

        Args:
            scope: Geographic scope to validate

        Returns:
            True if geographic scope is supported
        """
        return scope.lower() in [s.lower() for s in self.supported_geographic_scopes]

    def validate_temporal_period(self, period: str) -> bool:
        """Validate if temporal period is supported by S2GLC products.

        Args:
            period: Temporal period to validate

        Returns:
            True if temporal period is supported
        """
        return period in self.supported_temporal_periods

    def validate_land_cover_class(self, class_id: str) -> bool:
        """Validate if land cover class is supported by S2GLC products.

        Args:
            class_id: Land cover class identifier to validate

        Returns:
            True if land cover class is supported
        """
        return class_id in self.supported_land_cover_classes

    def validate_resolution(self, resolution: str) -> bool:
        """Validate if resolution is supported by S2GLC products.

        Args:
            resolution: Spatial resolution to validate

        Returns:
            True if resolution is supported
        """
        return resolution in self.supported_resolutions

    def _add_stac_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        geographic_scopes: list[str] | None = None,
        temporal_periods: list[str] | None = None,
        land_cover_classes: list[str] | None = None,
        resolutions: list[str] | None = None,
        coordinate_systems: list[str] | None = None,
        data_formats: list[str] | None = None,
        **_kwargs: Any,
    ) -> STACSearchQuery:
        """Add S2GLC specific filters to STAC query."""
        # Initialize query dict if not exists
        if not hasattr(query, "query") or query.query is None:
            query.query = {}

        # Add product type filter
        if product_types:
            if len(product_types) == 1:
                query.query["product_type"] = {"eq": product_types[0]}
            else:
                query.query["product_type"] = {"in": product_types}

        # Add processing level filter
        if processing_levels:
            if len(processing_levels) == 1:
                query.query["processing:level"] = {"eq": processing_levels[0]}
            else:
                query.query["processing:level"] = {"in": processing_levels}

        # Add platform filter
        if platforms:
            if len(platforms) == 1:
                query.query["platform"] = {"eq": platforms[0]}
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["platform"] = {"eq": platforms[0]}

        # Add instrument filter
        if instruments:
            if len(instruments) == 1:
                query.query["instruments"] = {"eq": instruments[0]}
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["instruments"] = {"eq": instruments[0]}

        # Cloud cover filtering is not typically applicable to S2GLC products
        # as they are derived classification products, but include for compatibility
        if cloud_cover:
            min_cloud, max_cloud = cloud_cover
            query.query["eo:cloud_cover"] = {"gte": min_cloud, "lte": max_cloud}

        # Add S2GLC-specific filters
        # Note: STAC API may not support "in" operator for all fields, use "eq" for first value
        if geographic_scopes:
            if len(geographic_scopes) == 1:
                query.query["s2glc:geographic_scope"] = {"eq": geographic_scopes[0]}
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["s2glc:geographic_scope"] = {"eq": geographic_scopes[0]}

        if temporal_periods:
            if len(temporal_periods) == 1:
                query.query["s2glc:temporal_period"] = {"eq": temporal_periods[0]}
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["s2glc:temporal_period"] = {"eq": temporal_periods[0]}

        if land_cover_classes:
            if len(land_cover_classes) == 1:
                query.query["s2glc:land_cover_classes"] = {"eq": land_cover_classes[0]}
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["s2glc:land_cover_classes"] = {"eq": land_cover_classes[0]}

        if resolutions:
            # S2GLC is fixed at 10m resolution, but include for filtering
            if len(resolutions) == 1:
                query.query["gsd"] = {
                    "eq": 10 if resolutions[0] == "10m" else resolutions[0]
                }
            else:
                # Use first resolution value with "eq" when "in" is not supported
                first_res = resolutions[0]
                query.query["gsd"] = {"eq": 10 if first_res == "10m" else first_res}

        if coordinate_systems:
            if len(coordinate_systems) == 1:
                query.query["proj:epsg"] = {"eq": coordinate_systems[0]}
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["proj:epsg"] = {"eq": coordinate_systems[0]}

        if data_formats:
            if len(data_formats) == 1:
                query.query["file:format"] = {"eq": data_formats[0]}
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["file:format"] = {"eq": data_formats[0]}

        logger.debug(f"Added S2GLC STAC filters: {query.query}")
        return query

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        geographic_scopes: list[str] | None = None,
        temporal_periods: list[str] | None = None,
        land_cover_classes: list[str] | None = None,
        resolutions: list[str] | None = None,
        coordinate_systems: list[str] | None = None,
        data_formats: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Build S2GLC specific OData filter conditions."""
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

        # Cloud cover filtering (less relevant for classification products)
        if cloud_cover:
            min_cloud, max_cloud = cloud_cover
            filters.append(f"CloudCoveragePercentage ge {min_cloud}")
            filters.append(f"CloudCoveragePercentage le {max_cloud}")

        # Add S2GLC-specific filters using name-based filtering
        if geographic_scopes:
            scope_conditions = [
                f"contains(Name,'{scope}')" for scope in geographic_scopes
            ]
            filters.append(f"({' or '.join(scope_conditions)})")

        if temporal_periods:
            period_conditions = [
                f"contains(Name,'{period}')" for period in temporal_periods
            ]
            filters.append(f"({' or '.join(period_conditions)})")

        if land_cover_classes:
            # Filter by specific land cover classes if products support it
            class_conditions = [
                f"contains(Name,'class_{cls}')" for cls in land_cover_classes
            ]
            filters.append(f"({' or '.join(class_conditions)})")

        if resolutions:
            # S2GLC is primarily 10m resolution
            resolution_conditions = [f"contains(Name,'{res}')" for res in resolutions]
            filters.append(f"({' or '.join(resolution_conditions)})")

        if coordinate_systems:
            crs_conditions = [f"contains(Name,'{crs}')" for crs in coordinate_systems]
            filters.append(f"({' or '.join(crs_conditions)})")

        if data_formats:
            format_conditions = [f"contains(Name,'{fmt}')" for fmt in data_formats]
            filters.append(f"({' or '.join(format_conditions)})")

        logger.debug(f"Built S2GLC OData filters: {filters}")
        return filters

    async def search_by_geographic_scope(
        self,
        scope: str,
        temporal_periods: list[str] | None = None,
        land_cover_classes: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for S2GLC products by geographic scope.

        Args:
            scope: Geographic scope (e.g., 'europe', 'poland')
            temporal_periods: List of temporal periods to include
            land_cover_classes: List of land cover classes to include
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid geographic scope
        """
        if not self.validate_geographic_scope(scope):
            raise ValueError(
                f"Invalid geographic scope: {scope}. "
                f"Supported scopes: {self.supported_geographic_scopes}"
            )

        return await self.search_products(
            geographic_scopes=[scope],
            temporal_periods=temporal_periods,
            land_cover_classes=land_cover_classes,
            **kwargs,
        )

    async def search_by_temporal_period(
        self,
        period: str,
        geographic_scopes: list[str] | None = None,
        land_cover_classes: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for S2GLC products by temporal period.

        Args:
            period: Temporal period (e.g., '2017', '2019-2021')
            geographic_scopes: List of geographic scopes to include
            land_cover_classes: List of land cover classes to include
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid temporal period
        """
        if not self.validate_temporal_period(period):
            raise ValueError(
                f"Invalid temporal period: {period}. "
                f"Supported periods: {self.supported_temporal_periods}"
            )

        return await self.search_products(
            temporal_periods=[period],
            geographic_scopes=geographic_scopes,
            land_cover_classes=land_cover_classes,
            **kwargs,
        )

    async def search_by_land_cover_classes(
        self,
        classes: list[str],
        geographic_scopes: list[str] | None = None,
        temporal_periods: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for S2GLC products by land cover classes.

        Args:
            classes: List of land cover class identifiers
            geographic_scopes: List of geographic scopes to include
            temporal_periods: List of temporal periods to include
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid land cover classes
        """
        invalid_classes = [
            cls for cls in classes if not self.validate_land_cover_class(cls)
        ]
        if invalid_classes:
            raise ValueError(
                f"Invalid land cover classes: {invalid_classes}. "
                f"Supported classes: {self.supported_land_cover_classes}"
            )

        return await self.search_products(
            land_cover_classes=classes,
            geographic_scopes=geographic_scopes,
            temporal_periods=temporal_periods,
            **kwargs,
        )

    def get_land_cover_class_description(self, class_id: str) -> str:
        """Get description for a specific land cover class.

        Args:
            class_id: Land cover class identifier

        Returns:
            Description of the land cover class

        Raises:
            ValueError: If invalid class identifier
        """
        if not self.validate_land_cover_class(class_id):
            raise ValueError(
                f"Invalid land cover class: {class_id}. "
                f"Supported classes: {self.supported_land_cover_classes}"
            )

        return self.land_cover_class_descriptions[class_id]

    def get_available_coverage_info(self) -> dict[str, dict[str, Any]]:
        """Get information about available S2GLC coverage areas and periods.

        Returns:
            Dictionary with coverage information
        """
        return {
            "europe": {
                "temporal_period": "2017",
                "description": "Complete European coverage for the year 2017",
                "coordinate_system": "EPSG:3035",
                "spatial_resolution": "10m",
                "land_cover_classes": 13,
                "total_area_km2": "approximately 10,000,000",
                "data_source": "Sentinel-2 L2A multispectral imagery",
            },
            "poland": {
                "temporal_period": "2019-2021",
                "description": "Poland national coverage for the period 2019-2021",
                "coordinate_system": "EPSG:2180",
                "spatial_resolution": "10m",
                "land_cover_classes": 13,
                "total_area_km2": "approximately 312,000",
                "data_source": "Sentinel-2 L2A multispectral imagery",
            },
        }

    # Synchronous wrappers for S2GLC-specific methods
    def search_by_geographic_scope_sync(
        self,
        scope: str,
        temporal_periods: list[str] | None = None,
        land_cover_classes: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_geographic_scope method."""
        import asyncio

        return asyncio.run(
            self.search_by_geographic_scope(
                scope=scope,
                temporal_periods=temporal_periods,
                land_cover_classes=land_cover_classes,
                **kwargs,
            )
        )

    def search_by_temporal_period_sync(
        self,
        period: str,
        geographic_scopes: list[str] | None = None,
        land_cover_classes: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_temporal_period method."""
        import asyncio

        return asyncio.run(
            self.search_by_temporal_period(
                period=period,
                geographic_scopes=geographic_scopes,
                land_cover_classes=land_cover_classes,
                **kwargs,
            )
        )

    def search_by_land_cover_classes_sync(
        self,
        classes: list[str],
        geographic_scopes: list[str] | None = None,
        temporal_periods: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_land_cover_classes method."""
        import asyncio

        return asyncio.run(
            self.search_by_land_cover_classes(
                classes=classes,
                geographic_scopes=geographic_scopes,
                temporal_periods=temporal_periods,
                **kwargs,
            )
        )
