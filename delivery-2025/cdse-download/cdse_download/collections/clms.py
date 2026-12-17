"""CLMS (Copernicus Land Monitoring Service) collection handlers for CDSE data products.

This module provides collection-specific handlers for CLMS land monitoring data products,
including global land cover, vegetation indices, soil moisture, snow, temperature,
water bodies, and other bio-geophysical parameters for land monitoring applications.
"""

from typing import Any

from loguru import logger

from cdse_download.models.stac import STACSearchQuery

from .base import CollectionHandler


class CLMSHandler(CollectionHandler):
    """Handler for CLMS (Copernicus Land Monitoring Service) data products.

    CLMS provides geospatial information on land cover and its changes, land use,
    vegetation state, water cycle and Earth's surface energy variables through
    systematic monitoring of biophysical parameters.
    """

    @property
    def collection_id(self) -> str:
        """Get the default CLMS collection identifier."""
        return "clms-global-lc"

    def get_collection_id_for_product_type(
        self, product_type: str | None = None, resolution: str | None = None
    ) -> str:
        """Get collection ID based on product type and resolution.

        Args:
            product_type: Product type (e.g., LC_GLOBAL, LST_GLOBAL, NDVI_GLOBAL)
            resolution: Spatial resolution (e.g., 100m, 300m, 1km)

        Returns:
            Collection ID for the product type and resolution
        """
        if product_type is None:
            return "clms-global-lc"

        # Land Cover products
        if product_type == "LC_GLOBAL":
            if resolution == "10m":
                return "clms-lcm-global-10m-yearly-v1"
            return "clms-lc-global-100m-yearly-v3"
        if product_type == "LCM_GLOBAL":
            return "clms-lcm-global-10m-yearly-v1"
        if product_type == "TCD_PANTROPICAL":
            return "clms-tcd-pantropical-10m-yearly-v1"

        # Soil Moisture products
        if product_type == "SSM_EUROPE":
            return "clms-ssm-europe-1km-daily-v1"

        # Snow products
        if product_type == "SCE_EUROPE":
            return "clms-sce-europe-500m-daily-v1"
        if product_type == "SCE_NH":
            return "clms-sce-northernhemisphere-1km-daily-v1"
        if product_type == "SWE_NH":
            return "clms-swe-northernhemisphere-5km-daily-v2"

        # Temperature and Reflectance products
        if product_type == "LST_GLOBAL":
            if resolution == "hourly":
                return "clms-lst-global-1km-hourly-v2"
            return "clms-lst-global-1km-10daily-v2"
        if product_type == "TOC_GLOBAL":
            return "clms-toc-global-300m-daily-v2"

        # Vegetation products
        if product_type == "BA_GLOBAL":
            if resolution == "daily":
                return "clms-ba-global-300m-daily-v3"
            return "clms-ba-global-300m-monthly-v3"
        if product_type == "FAPAR_GLOBAL":
            return "clms-fapar-global-300m-10daily-v2"
        if product_type == "FCOVER_GLOBAL":
            return "clms-fcover-global-300m-10daily-v2"
        if product_type == "LAI_GLOBAL":
            return "clms-lai-global-300m-10daily-v2"
        if product_type == "NDVI_GLOBAL":
            return "clms-ndvi-global-300m-10daily-v2"
        if product_type == "GDMP_GLOBAL":
            return "clms-gdmp-global-300m-10daily-v3"

        # Water Bodies products
        if product_type == "WB_GLOBAL":
            if resolution == "100m":
                return "clms-wb-global-100m-monthly-v1"
            return "clms-wb-global-300m-monthly-v2"
        if product_type == "LWQ_GLOBAL":
            return "clms-lwq-global-300m-daily-v1"
        if product_type == "RLIE_GLOBAL":
            return "clms-rlie-global-1km-daily-v1"

        # Forest monitoring products
        if product_type == "LCFM_GLOBAL":
            return "clms-lcfm-global-10m-yearly-v1"

        # Priority areas monitoring
        if product_type == "HOTSPOTS_GLOBAL":
            return "clms-hotspots-global-10m-v1"

        # European products (future availability)
        if product_type == "CORINE":
            return "clms-corine-land-cover-v2"
        if product_type == "URBAN_ATLAS":
            return "clms-urban-atlas-v2"
        if product_type == "COASTAL_ZONES":
            return "clms-coastal-zones-v1"
        if product_type == "RIPARIAN_ZONES":
            return "clms-riparian-zones-v1"

        # Default fallback
        return "clms-global-lc"

    @property
    def supported_product_types(self) -> list[str]:
        """Get supported CLMS product types."""
        return [
            # Land Cover products
            "LC_GLOBAL",  # Global Land Cover
            "LCM_GLOBAL",  # Global Land Cover Map 10m
            "TCD_PANTROPICAL",  # Tree Cover Density Pantropical
            # Soil Moisture products
            "SSM_EUROPE",  # Surface Soil Moisture Europe
            # Snow products
            "SCE_EUROPE",  # Snow Cover Extent Europe
            "SCE_NH",  # Snow Cover Extent Northern Hemisphere
            "SWE_NH",  # Snow Water Equivalent Northern Hemisphere
            # Temperature and Reflectance products
            "LST_GLOBAL",  # Land Surface Temperature Global
            "TOC_GLOBAL",  # Top-of-Canopy Reflectance Global
            # Vegetation products
            "BA_GLOBAL",  # Burnt Area Global
            "FAPAR_GLOBAL",  # Fraction of Absorbed Photosynthetically Active Radiation
            "FCOVER_GLOBAL",  # Fraction of Green Vegetation Cover
            "LAI_GLOBAL",  # Leaf Area Index Global
            "NDVI_GLOBAL",  # Normalized Difference Vegetation Index Global
            "GDMP_GLOBAL",  # Gross Dry Matter Productivity Global
            # Water Bodies products
            "WB_GLOBAL",  # Water Bodies Global
            "LWQ_GLOBAL",  # Lake Water Quality Global
            "RLIE_GLOBAL",  # River and Lake Ice Extent Global
            # Forest monitoring products
            "LCFM_GLOBAL",  # Land Cover and Forest Monitoring Global
            # Priority areas monitoring
            "HOTSPOTS_GLOBAL",  # Priority Areas Monitoring (Hot Spots)
            # European products (planned for later release)
            "CORINE",  # CORINE Land Cover
            "URBAN_ATLAS",  # Urban Atlas
            "COASTAL_ZONES",  # Coastal Zones
            "RIPARIAN_ZONES",  # Riparian Zones
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get supported CLMS processing levels."""
        return [
            "LEVEL3",  # Analysis Ready Data products
            "LEVEL4",  # Derived/composite products
        ]

    @property
    def platform_names(self) -> list[str]:
        """Get CLMS platform names."""
        return [
            "SENTINEL-1",
            "SENTINEL-2",
            "SENTINEL-3",
            "LANDSAT-8",
            "LANDSAT-9",
            "SPOT",
            "PLEIADES",
            "MODIS",
            "AVHRR",
            "PROBA-V",
            "MULTISENSOR",  # Multi-sensor derived products
        ]

    @property
    def instrument_names(self) -> list[str]:
        """Get CLMS instrument names."""
        return [
            "MSI",  # Sentinel-2 MultiSpectral Instrument
            "OLCI",  # Sentinel-3 Ocean and Land Colour Instrument
            "SLSTR",  # Sentinel-3 Sea and Land Surface Temperature Radiometer
            "SAR",  # Sentinel-1 Synthetic Aperture Radar
            "OLI",  # Landsat Operational Land Imager
            "TIRS",  # Landsat Thermal Infrared Sensor
            "HRG",  # SPOT High Resolution Geometric
            "MODIS",  # MODIS instrument
            "AVHRR",  # Advanced Very High Resolution Radiometer
            "VEGETATION",  # PROBA-V VEGETATION instrument
            "MULTISENSOR",  # Multi-sensor fusion
        ]

    @property
    def supported_resolutions(self) -> list[str]:
        """Get supported spatial resolutions for CLMS products."""
        return [
            "10m",  # High resolution products
            "100m",  # Medium resolution products
            "300m",  # Standard global products
            "500m",  # Regional products
            "1km",  # Coarse resolution products
            "5km",  # Very coarse resolution products
        ]

    @property
    def supported_temporal_frequencies(self) -> list[str]:
        """Get supported temporal frequencies for CLMS products."""
        return [
            "hourly",  # Land Surface Temperature
            "daily",  # Dynamic products like soil moisture
            "10daily",  # Dekadal products (vegetation indices)
            "monthly",  # Monthly composites
            "yearly",  # Annual products (land cover)
        ]

    @property
    def supported_versions(self) -> list[str]:
        """Get supported product versions for CLMS products."""
        return [
            "v1",  # Version 1
            "v2",  # Version 2 (current for many products)
            "v3",  # Version 3 (latest for some products)
        ]

    @property
    def supported_geographic_scopes(self) -> list[str]:
        """Get supported geographic scopes for CLMS products."""
        return [
            "global",  # Global coverage
            "europe",  # European coverage
            "northernhemisphere",  # Northern Hemisphere
            "pantropical",  # Pantropical regions
        ]

    @property
    def supported_product_categories(self) -> list[str]:
        """Get supported CLMS product categories."""
        return [
            "land-cover",  # Land cover and land use mapping
            "vegetation",  # Vegetation properties and indices
            "water",  # Water bodies and quality
            "snow",  # Snow and ice products
            "soil",  # Soil moisture products
            "temperature",  # Land surface temperature
            "reflectance",  # Surface reflectance
            "biophysical",  # Bio-geophysical parameters
        ]

    def validate_resolution(self, resolution: str) -> bool:
        """Validate if resolution is supported by CLMS products.

        Args:
            resolution: Spatial resolution to validate

        Returns:
            True if resolution is supported
        """
        return resolution in self.supported_resolutions

    def validate_temporal_frequency(self, frequency: str) -> bool:
        """Validate if temporal frequency is supported by CLMS products.

        Args:
            frequency: Temporal frequency to validate

        Returns:
            True if frequency is supported
        """
        return frequency in self.supported_temporal_frequencies

    def validate_version(self, version: str) -> bool:
        """Validate if version is supported by CLMS products.

        Args:
            version: Product version to validate

        Returns:
            True if version is supported
        """
        return version in self.supported_versions

    def validate_geographic_scope(self, scope: str) -> bool:
        """Validate if geographic scope is supported by CLMS products.

        Args:
            scope: Geographic scope to validate

        Returns:
            True if scope is supported
        """
        return scope in self.supported_geographic_scopes

    def _add_stac_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        resolutions: list[str] | None = None,
        temporal_frequencies: list[str] | None = None,
        versions: list[str] | None = None,
        geographic_scopes: list[str] | None = None,
        product_categories: list[str] | None = None,
        **_kwargs: Any,
    ) -> STACSearchQuery:
        """Add CLMS specific filters to STAC query."""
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
                query.query["platform"] = {"in": platforms}

        # Add instrument filter
        if instruments:
            if len(instruments) == 1:
                query.query["instruments"] = {"eq": instruments[0]}
            else:
                query.query["instruments"] = {"in": instruments}

        # CLMS products generally don't use cloud cover filtering
        # as they are analysis-ready composite products
        if cloud_cover:
            min_cloud, max_cloud = cloud_cover
            query.query["eo:cloud_cover"] = {"gte": min_cloud, "lte": max_cloud}

        # Add CLMS-specific filters
        if resolutions:
            if len(resolutions) == 1:
                query.query["clms:resolution"] = {"eq": resolutions[0]}
            else:
                query.query["clms:resolution"] = {"in": resolutions}

        if temporal_frequencies:
            if len(temporal_frequencies) == 1:
                query.query["clms:temporal_frequency"] = {"eq": temporal_frequencies[0]}
            else:
                query.query["clms:temporal_frequency"] = {"in": temporal_frequencies}

        if versions:
            if len(versions) == 1:
                query.query["clms:version"] = {"eq": versions[0]}
            else:
                query.query["clms:version"] = {"in": versions}

        if geographic_scopes:
            if len(geographic_scopes) == 1:
                query.query["clms:geographic_scope"] = {"eq": geographic_scopes[0]}
            else:
                query.query["clms:geographic_scope"] = {"in": geographic_scopes}

        if product_categories:
            if len(product_categories) == 1:
                query.query["clms:product_category"] = {"eq": product_categories[0]}
            else:
                query.query["clms:product_category"] = {"in": product_categories}

        logger.debug(f"Added CLMS STAC filters: {query.query}")
        return query

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        resolutions: list[str] | None = None,
        temporal_frequencies: list[str] | None = None,
        versions: list[str] | None = None,
        geographic_scopes: list[str] | None = None,
        product_categories: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Build CLMS specific OData filter conditions."""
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

        # CLMS products generally don't use cloud cover filtering
        if cloud_cover:
            min_cloud, max_cloud = cloud_cover
            filters.append(f"CloudCoveragePercentage ge {min_cloud}")
            filters.append(f"CloudCoveragePercentage le {max_cloud}")

        # Add CLMS-specific filters
        if resolutions:
            resolution_conditions = [f"contains(Name,'{res}')" for res in resolutions]
            filters.append(f"({' or '.join(resolution_conditions)})")

        if temporal_frequencies:
            freq_conditions = [
                f"contains(Name,'{freq}')" for freq in temporal_frequencies
            ]
            filters.append(f"({' or '.join(freq_conditions)})")

        if versions:
            version_conditions = [f"contains(Name,'{ver}')" for ver in versions]
            filters.append(f"({' or '.join(version_conditions)})")

        if geographic_scopes:
            scope_conditions = [
                f"contains(Name,'{scope}')" for scope in geographic_scopes
            ]
            filters.append(f"({' or '.join(scope_conditions)})")

        if product_categories:
            category_conditions = [
                f"contains(Name,'{cat}')" for cat in product_categories
            ]
            filters.append(f"({' or '.join(category_conditions)})")

        logger.debug(f"Built CLMS OData filters: {filters}")
        return filters

    async def search_by_resolution(
        self,
        resolution: str,
        product_types: list[str] | None = None,
        temporal_frequencies: list[str] | None = None,
        versions: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for CLMS products by spatial resolution.

        Args:
            resolution: Spatial resolution (e.g., '10m', '300m', '1km')
            product_types: List of product types to include
            temporal_frequencies: List of temporal frequencies to include
            versions: List of product versions to include
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid resolution
        """
        if not self.validate_resolution(resolution):
            raise ValueError(
                f"Invalid resolution: {resolution}. "
                f"Supported resolutions: {self.supported_resolutions}"
            )

        return await self.search_products(
            resolutions=[resolution],
            product_types=product_types,
            temporal_frequencies=temporal_frequencies,
            versions=versions,
            **kwargs,
        )

    async def search_by_product_category(
        self,
        category: str,
        resolutions: list[str] | None = None,
        temporal_frequencies: list[str] | None = None,
        versions: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for CLMS products by product category.

        Args:
            category: Product category (e.g., 'vegetation', 'water', 'land-cover')
            resolutions: List of spatial resolutions to include
            temporal_frequencies: List of temporal frequencies to include
            versions: List of product versions to include
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid product category
        """
        if category not in self.supported_product_categories:
            raise ValueError(
                f"Invalid product category: {category}. "
                f"Supported categories: {self.supported_product_categories}"
            )

        return await self.search_products(
            product_categories=[category],
            resolutions=resolutions,
            temporal_frequencies=temporal_frequencies,
            versions=versions,
            **kwargs,
        )

    async def search_by_geographic_scope(
        self,
        scope: str,
        product_types: list[str] | None = None,
        resolutions: list[str] | None = None,
        versions: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for CLMS products by geographic scope.

        Args:
            scope: Geographic scope (e.g., 'global', 'europe', 'northernhemisphere')
            product_types: List of product types to include
            resolutions: List of spatial resolutions to include
            versions: List of product versions to include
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
            product_types=product_types,
            resolutions=resolutions,
            versions=versions,
            **kwargs,
        )

    async def _search_stac(
        self,
        bbox=None,
        temporal_extent=None,
        product_types=None,
        processing_levels=None,
        platforms=None,
        instruments=None,
        cloud_cover=None,
        limit=None,
        **kwargs,
    ):
        """Override STAC search to use dynamic collection ID based on product type."""
        if not self.stac_client:
            raise RuntimeError("STAC client not initialized")

        # Determine collection ID based on product type
        collection_id = self.collection_id  # Default
        if product_types and len(product_types) == 1:
            # For single product type, use specific collection
            product_type = product_types[0]
            resolution = (
                kwargs.get("resolutions", [None])[0]
                if kwargs.get("resolutions")
                else None
            )
            collection_id = self.get_collection_id_for_product_type(
                product_type, resolution
            )

        # Build STAC query with dynamic collection ID
        from cdse_download.models.stac import STACSearchQuery

        query = STACSearchQuery(
            collections=[collection_id],
            limit=limit,
        )

        # Add spatial filter
        if bbox:
            query.bbox = bbox.to_list()

        # Add temporal filter
        if temporal_extent:
            # Ensure timezone-aware datetime strings for STAC API
            from datetime import UTC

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

        # Add collection-specific filters using the existing method
        query = self._add_stac_filters(
            query,
            product_types=product_types,
            processing_levels=processing_levels,
            platforms=platforms,
            instruments=instruments,
            cloud_cover=cloud_cover,
            **kwargs,
        )

        # Execute search
        result = await self.stac_client.search_items(query)

        # Convert results to CDSEProduct objects
        return [self._stac_item_to_product(item) for item in result.features]

    # Synchronous wrappers for CLMS-specific methods
    def search_by_resolution_sync(
        self,
        resolution: str,
        product_types: list[str] | None = None,
        temporal_frequencies: list[str] | None = None,
        versions: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_resolution method."""
        import asyncio

        return asyncio.run(
            self.search_by_resolution(
                resolution=resolution,
                product_types=product_types,
                temporal_frequencies=temporal_frequencies,
                versions=versions,
                **kwargs,
            )
        )

    def search_by_product_category_sync(
        self,
        category: str,
        resolutions: list[str] | None = None,
        temporal_frequencies: list[str] | None = None,
        versions: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_product_category method."""
        import asyncio

        return asyncio.run(
            self.search_by_product_category(
                category=category,
                resolutions=resolutions,
                temporal_frequencies=temporal_frequencies,
                versions=versions,
                **kwargs,
            )
        )

    def search_by_geographic_scope_sync(
        self,
        scope: str,
        product_types: list[str] | None = None,
        resolutions: list[str] | None = None,
        versions: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_geographic_scope method."""
        import asyncio

        return asyncio.run(
            self.search_by_geographic_scope(
                scope=scope,
                product_types=product_types,
                resolutions=resolutions,
                versions=versions,
                **kwargs,
            )
        )
