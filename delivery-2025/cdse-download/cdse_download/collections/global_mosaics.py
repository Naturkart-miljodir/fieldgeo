"""GLOBAL-MOSAICS collection handler for CDSE Sentinel global mosaics data products.

This module provides collection-specific handler for GLOBAL-MOSAICS data products,
which include Sentinel-1 monthly backscatter mosaics and Sentinel-2 quarterly
cloudless optical mosaics.

The GLOBAL-MOSAICS collections provide analysis-ready mosaic datasets:
- Sentinel-1: Monthly terrain-corrected backscatter mosaics (IW and DH modes)
- Sentinel-2: Quarterly cloudless optical mosaics (B02, B03, B04, B08 bands)
"""

from typing import Any

from loguru import logger

from cdse_download.models.stac import STACSearchQuery

from .base import CollectionHandler


class GlobalMosaicsHandler(CollectionHandler):
    """Handler for GLOBAL-MOSAICS (Sentinel Global Mosaics) data products.

    GLOBAL-MOSAICS provides analysis-ready mosaic datasets derived from Sentinel-1
    and Sentinel-2 observations, offering global coverage with reduced temporal and
    atmospheric effects.

    Key features:
    - Sentinel-1: Monthly terrain-corrected backscatter mosaics
    - Sentinel-2: Quarterly cloudless optical mosaics
    - Global coverage with standardized processing
    - Analysis-ready data products optimized for large-scale applications
    - Cloud Optimized GeoTIFF (COG) format for efficient access
    """

    @property
    def collection_id(self) -> str:
        """Get the default GLOBAL-MOSAICS collection identifier."""
        return "sentinel-2-global-mosaics"

    def get_collection_id_for_product_type(
        self,
        product_type: str | None = None,
        temporal_frequency: str | None = None,
        mission: str | None = None,
    ) -> str:
        """Get collection ID based on product type and parameters.

        Args:
            product_type: Product type (S1_MOSAICS, S2_MOSAICS, BACKSCATTER, CLOUDLESS)
            temporal_frequency: Temporal frequency (monthly, quarterly)
            mission: Mission name (SENTINEL-1, SENTINEL-2)

        Returns:
            Collection ID for the product configuration
        """
        if product_type and "s1" in product_type.lower():
            return "sentinel-1-global-mosaics"
        if product_type and "sentinel-1" in product_type.lower():
            return "sentinel-1-global-mosaics"
        if product_type and (
            "backscatter" in product_type.lower() or "sar" in product_type.lower()
        ):
            return "sentinel-1-global-mosaics"

        if temporal_frequency and temporal_frequency.lower() == "monthly":
            return "sentinel-1-global-mosaics"

        if mission and "sentinel-1" in mission.lower():
            return "sentinel-1-global-mosaics"
        if mission and "s1" in mission.lower():
            return "sentinel-1-global-mosaics"

        # Default to Sentinel-2 quarterly cloudless mosaics
        return "sentinel-2-global-mosaics"

    @property
    def supported_product_types(self) -> list[str]:
        """Get supported GLOBAL-MOSAICS product types."""
        return [
            # Sentinel-1 products
            "S1_MOSAICS",  # Sentinel-1 mosaics
            "S1_BACKSCATTER",  # Backscatter mosaics
            "S1_IW_MOSAICS",  # Interferometric Wide swath mosaics
            "S1_DH_MOSAICS",  # Dual polarization HH/HV mosaics
            "BACKSCATTER_MOSAICS",  # Generic backscatter
            "SAR_MOSAICS",  # SAR mosaics
            "MONTHLY_MOSAICS",  # Monthly frequency
            # Sentinel-2 products
            "S2_MOSAICS",  # Sentinel-2 mosaics
            "S2_CLOUDLESS",  # Cloudless mosaics
            "CLOUDLESS_MOSAICS",  # Cloudless optical mosaics
            "OPTICAL_MOSAICS",  # Optical mosaics
            "QUARTERLY_MOSAICS",  # Quarterly frequency
            # Generic product types
            "GLOBAL_MOSAICS",  # Generic global mosaics
            "MOSAICS",  # Generic mosaics
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get supported GLOBAL-MOSAICS processing levels."""
        return [
            "LEVEL3",  # Analysis Ready Data (ARD) mosaics
            "L3",  # Short form
        ]

    @property
    def platform_names(self) -> list[str]:
        """Get GLOBAL-MOSAICS platform names."""
        return [
            "SENTINEL-1A",
            "SENTINEL-1B",
            "SENTINEL-1",  # Generic Sentinel-1
            "SENTINEL-2A",
            "SENTINEL-2B",
            "SENTINEL-2",  # Generic Sentinel-2
            "MULTISENSOR",  # Multi-mission mosaics
        ]

    @property
    def instrument_names(self) -> list[str]:
        """Get GLOBAL-MOSAICS instrument names."""
        return [
            "C-SAR",  # Sentinel-1 C-band SAR
            "SAR",  # Generic SAR
            "MSI",  # Sentinel-2 MultiSpectral Instrument
            "MULTISPECTRAL",  # Generic multispectral
        ]

    @property
    def supported_temporal_frequencies(self) -> list[str]:
        """Get supported temporal frequencies for GLOBAL-MOSAICS products."""
        return [
            "monthly",  # Sentinel-1 monthly mosaics
            "quarterly",  # Sentinel-2 quarterly mosaics
            "seasonal",  # Alternative for quarterly
        ]

    @property
    def supported_bands(self) -> dict[str, list[str]]:
        """Get supported bands for different mosaic types."""
        return {
            "sentinel-1": [
                "VV",  # Vertical-Vertical polarization
                "VH",  # Vertical-Horizontal polarization
                "HH",  # Horizontal-Horizontal polarization
                "HV",  # Horizontal-Vertical polarization
                "backscatter",  # Generic backscatter
                "sigma0",  # Backscatter coefficient
            ],
            "sentinel-2": [
                "B02",  # Blue (10m)
                "B03",  # Green (10m)
                "B04",  # Red (10m)
                "B08",  # NIR (10m)
                "observations",  # Observation count band
                "cloudless",  # Cloudless composite
            ],
        }

    @property
    def supported_resolutions(self) -> list[str]:
        """Get supported spatial resolutions for GLOBAL-MOSAICS products."""
        return [
            "10m",  # Sentinel-2 mosaics native resolution
            "20m",  # Sentinel-1 mosaics native resolution
            "100m",  # Resampled lower resolution
        ]

    @property
    def supported_coordinate_systems(self) -> list[str]:
        """Get supported coordinate reference systems for GLOBAL-MOSAICS products."""
        return [
            "EPSG:4326",  # WGS84 Geographic (global standard)
            "UTM",  # Various UTM zones depending on location
            "EPSG:3857",  # Web Mercator (for web mapping)
        ]

    @property
    def supported_data_formats(self) -> list[str]:
        """Get supported data formats for GLOBAL-MOSAICS products."""
        return [
            "COG",  # Cloud Optimized GeoTIFF (primary format)
            "GeoTIFF",  # Standard GeoTIFF
            "TIFF",  # Generic TIFF
        ]

    @property
    def supported_mosaic_types(self) -> list[str]:
        """Get supported mosaic types."""
        return [
            "iw",  # Interferometric Wide swath (Sentinel-1)
            "dh",  # Dual polarization HH/HV (Sentinel-1)
            "cloudless",  # Cloudless optical (Sentinel-2)
            "quarterly",  # Quarterly composite (Sentinel-2)
            "monthly",  # Monthly composite (Sentinel-1)
        ]

    def validate_temporal_frequency(self, frequency: str) -> bool:
        """Validate if temporal frequency is supported by GLOBAL-MOSAICS products.

        Args:
            frequency: Temporal frequency to validate

        Returns:
            True if temporal frequency is supported
        """
        return frequency.lower() in [
            f.lower() for f in self.supported_temporal_frequencies
        ]

    def validate_mosaic_type(self, mosaic_type: str) -> bool:
        """Validate if mosaic type is supported by GLOBAL-MOSAICS products.

        Args:
            mosaic_type: Mosaic type to validate

        Returns:
            True if mosaic type is supported
        """
        return mosaic_type.lower() in [mt.lower() for mt in self.supported_mosaic_types]

    def validate_bands(self, bands: list[str], mission: str = "sentinel-2") -> bool:
        """Validate if bands are supported for the specified mission.

        Args:
            bands: List of bands to validate
            mission: Mission name (sentinel-1 or sentinel-2)

        Returns:
            True if all bands are supported for the mission
        """
        mission_key = mission.lower()
        if mission_key not in self.supported_bands:
            return False

        supported = [band.lower() for band in self.supported_bands[mission_key]]
        return all(band.lower() in supported for band in bands)

    def validate_resolution(self, resolution: str) -> bool:
        """Validate if resolution is supported by GLOBAL-MOSAICS products.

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
        temporal_frequencies: list[str] | None = None,
        mosaic_types: list[str] | None = None,
        bands: list[str] | None = None,
        resolutions: list[str] | None = None,
        coordinate_systems: list[str] | None = None,
        data_formats: list[str] | None = None,
        **_kwargs: Any,
    ) -> STACSearchQuery:
        """Add GLOBAL-MOSAICS specific filters to STAC query."""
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

        # Add GLOBAL-MOSAICS specific filters
        if temporal_frequencies:
            if len(temporal_frequencies) == 1:
                query.query["mosaics:temporal_frequency"] = {
                    "eq": temporal_frequencies[0]
                }
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["mosaics:temporal_frequency"] = {
                    "eq": temporal_frequencies[0]
                }

        if mosaic_types:
            if len(mosaic_types) == 1:
                query.query["mosaics:type"] = {"eq": mosaic_types[0]}
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["mosaics:type"] = {"eq": mosaic_types[0]}

        if bands:
            if len(bands) == 1:
                query.query["eo:bands"] = {"eq": bands[0]}
            else:
                # Use first value with "eq" when "in" is not supported
                query.query["eo:bands"] = {"eq": bands[0]}

        if resolutions:
            if len(resolutions) == 1:
                # Convert resolution string to numeric GSD value
                gsd_value = self._resolution_to_gsd(resolutions[0])
                query.query["gsd"] = {"eq": gsd_value}
            else:
                # Use first resolution value
                gsd_value = self._resolution_to_gsd(resolutions[0])
                query.query["gsd"] = {"eq": gsd_value}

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

        logger.debug(f"Added GLOBAL-MOSAICS STAC filters: {query.query}")
        return query

    def _resolution_to_gsd(self, resolution: str) -> int:
        """Convert resolution string to Ground Sample Distance (GSD) value.

        Args:
            resolution: Resolution string (e.g., "10m", "20m")

        Returns:
            GSD value in meters
        """
        if resolution == "10m":
            return 10
        if resolution == "20m":
            return 20
        if resolution == "100m":
            return 100
        # Try to extract numeric value
        import re

        match = re.search(r"(\d+)", resolution)
        return int(match.group(1)) if match else 20  # Default to 20m

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        temporal_frequencies: list[str] | None = None,
        mosaic_types: list[str] | None = None,
        bands: list[str] | None = None,
        resolutions: list[str] | None = None,
        coordinate_systems: list[str] | None = None,
        data_formats: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Build GLOBAL-MOSAICS specific OData filter conditions."""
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

        # Add GLOBAL-MOSAICS specific filters using name-based filtering
        if temporal_frequencies:
            freq_conditions = [
                f"contains(Name,'{freq}')" for freq in temporal_frequencies
            ]
            filters.append(f"({' or '.join(freq_conditions)})")

        if mosaic_types:
            type_conditions = [f"contains(Name,'{mtype}')" for mtype in mosaic_types]
            filters.append(f"({' or '.join(type_conditions)})")

        if bands:
            band_conditions = [f"contains(Name,'{band}')" for band in bands]
            filters.append(f"({' or '.join(band_conditions)})")

        if resolutions:
            resolution_conditions = [f"contains(Name,'{res}')" for res in resolutions]
            filters.append(f"({' or '.join(resolution_conditions)})")

        if coordinate_systems:
            crs_conditions = [f"contains(Name,'{crs}')" for crs in coordinate_systems]
            filters.append(f"({' or '.join(crs_conditions)})")

        if data_formats:
            format_conditions = [f"contains(Name,'{fmt}')" for fmt in data_formats]
            filters.append(f"({' or '.join(format_conditions)})")

        logger.debug(f"Built GLOBAL-MOSAICS OData filters: {filters}")
        return filters

    async def search_by_temporal_frequency(
        self,
        frequency: str,
        product_types: list[str] | None = None,
        mosaic_types: list[str] | None = None,
        bands: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for GLOBAL-MOSAICS products by temporal frequency.

        Args:
            frequency: Temporal frequency (monthly, quarterly)
            product_types: List of product types to include
            mosaic_types: List of mosaic types to include
            bands: List of bands to include
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid temporal frequency
        """
        if not self.validate_temporal_frequency(frequency):
            raise ValueError(
                f"Invalid temporal frequency: {frequency}. "
                f"Supported frequencies: {self.supported_temporal_frequencies}"
            )

        return await self.search_products(
            temporal_frequencies=[frequency],
            product_types=product_types,
            mosaic_types=mosaic_types,
            bands=bands,
            **kwargs,
        )

    async def search_by_mosaic_type(
        self,
        mosaic_type: str,
        temporal_frequencies: list[str] | None = None,
        bands: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for GLOBAL-MOSAICS products by mosaic type.

        Args:
            mosaic_type: Mosaic type (iw, dh, cloudless, etc.)
            temporal_frequencies: List of temporal frequencies to include
            bands: List of bands to include
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid mosaic type
        """
        if not self.validate_mosaic_type(mosaic_type):
            raise ValueError(
                f"Invalid mosaic type: {mosaic_type}. "
                f"Supported types: {self.supported_mosaic_types}"
            )

        return await self.search_products(
            mosaic_types=[mosaic_type],
            temporal_frequencies=temporal_frequencies,
            bands=bands,
            **kwargs,
        )

    async def search_by_bands(
        self,
        bands: list[str],
        mission: str = "sentinel-2",
        temporal_frequencies: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Search for GLOBAL-MOSAICS products by spectral bands.

        Args:
            bands: List of bands to search for
            mission: Mission name (sentinel-1 or sentinel-2)
            temporal_frequencies: List of temporal frequencies to include
            **kwargs: Additional search parameters

        Returns:
            List of matching products

        Raises:
            ValueError: If invalid bands for the mission
        """
        if not self.validate_bands(bands, mission):
            supported = self.supported_bands.get(mission.lower(), [])
            raise ValueError(
                f"Invalid bands for {mission}: {bands}. Supported bands: {supported}"
            )

        return await self.search_products(
            bands=bands,
            temporal_frequencies=temporal_frequencies,
            **kwargs,
        )

    def get_mosaic_info(self) -> dict[str, dict[str, Any]]:
        """Get information about available GLOBAL-MOSAICS types and coverage.

        Returns:
            Dictionary with mosaic information
        """
        return {
            "sentinel-1-monthly": {
                "description": "Monthly terrain-corrected backscatter mosaics from Sentinel-1",
                "temporal_frequency": "monthly",
                "spatial_resolution": "20m",
                "bands": ["VV", "VH", "HH", "HV"],
                "mosaic_types": ["iw", "dh"],
                "coverage": "Global (Sentinel-1 Mission Observation Scenario)",
                "data_format": "COG",
                "processing": "Terrain flattening and weighted sum of backscatter intensities",
                "current_availability": "2023 (full year), 2020+ planned",
            },
            "sentinel-2-quarterly": {
                "description": "Quarterly cloudless optical mosaics from Sentinel-2",
                "temporal_frequency": "quarterly",
                "spatial_resolution": "10m",
                "bands": ["B02", "B03", "B04", "B08", "observations"],
                "mosaic_types": ["cloudless"],
                "coverage": "Global",
                "data_format": "COG",
                "processing": "Cloud masking and first quartile compositing",
                "current_availability": "2023 (full year), 2014+ archive processing in progress",
            },
        }

    # Synchronous wrappers for GLOBAL-MOSAICS-specific methods
    def search_by_temporal_frequency_sync(
        self,
        frequency: str,
        product_types: list[str] | None = None,
        mosaic_types: list[str] | None = None,
        bands: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_temporal_frequency method."""
        import asyncio

        return asyncio.run(
            self.search_by_temporal_frequency(
                frequency=frequency,
                product_types=product_types,
                mosaic_types=mosaic_types,
                bands=bands,
                **kwargs,
            )
        )

    def search_by_mosaic_type_sync(
        self,
        mosaic_type: str,
        temporal_frequencies: list[str] | None = None,
        bands: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_mosaic_type method."""
        import asyncio

        return asyncio.run(
            self.search_by_mosaic_type(
                mosaic_type=mosaic_type,
                temporal_frequencies=temporal_frequencies,
                bands=bands,
                **kwargs,
            )
        )

    def search_by_bands_sync(
        self,
        bands: list[str],
        mission: str = "sentinel-2",
        temporal_frequencies: list[str] | None = None,
        **kwargs: Any,
    ) -> list:
        """Synchronous wrapper for search_by_bands method."""
        import asyncio

        return asyncio.run(
            self.search_by_bands(
                bands=bands,
                mission=mission,
                temporal_frequencies=temporal_frequencies,
                **kwargs,
            )
        )
