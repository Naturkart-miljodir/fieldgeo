"""Sentinel collection handlers for CDSE data products.

This module provides collection-specific handlers for Sentinel satellite data products,
including Sentinel-1 (SAR), Sentinel-2 (MSI optical), Sentinel-3 (OLCI/SLSTR), and
Sentinel-5P (TROPOMI atmospheric) data.
"""

from typing import Any

from loguru import logger

from cdse_download.models.stac import STACSearchQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent

from .base import CollectionHandler


class SentinelHandler(CollectionHandler):
    """Base handler for Sentinel satellite data products.

    This is a base class for all Sentinel mission handlers, providing
    common functionality and validation for Sentinel data products.
    """

    @property
    def platform_names(self) -> list[str]:
        """Get list of Sentinel platform names."""
        return [
            "SENTINEL-1A",
            "SENTINEL-1B",
            "SENTINEL-2A",
            "SENTINEL-2B",
            "SENTINEL-3A",
            "SENTINEL-3B",
            "SENTINEL-5P",
        ]

    def _add_common_sentinel_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        **_kwargs: Any,
    ) -> STACSearchQuery:
        """Add common Sentinel filters to STAC query."""
        # Initialize query dict if not exists
        if not hasattr(query, "query") or query.query is None:
            query.query = {}

        # Product type filtering for Sentinel data is handled by collection selection
        # Do not add product_type filters to the query as collection IDs already specify product types

        # Add processing level filter
        if processing_levels:
            if len(processing_levels) == 1:
                query.query["processing:level"] = {"eq": processing_levels[0]}
            else:
                logger.warning(
                    f"Multiple processing levels not supported in STAC queries, using first: {processing_levels[0]}"
                )
                query.query["processing:level"] = {"eq": processing_levels[0]}

        # Add platform filter
        if platforms:
            if len(platforms) == 1:
                query.query["platform"] = {"eq": platforms[0]}
            else:
                logger.warning(
                    f"Multiple platforms not supported in STAC queries, using first: {platforms[0]}"
                )
                query.query["platform"] = {"eq": platforms[0]}

        # Add instrument filter
        if instruments:
            if len(instruments) == 1:
                query.query["instruments"] = {"eq": instruments[0]}
            else:
                logger.warning(
                    f"Multiple instruments not supported in STAC queries, using first: {instruments[0]}"
                )
                query.query["instruments"] = {"eq": instruments[0]}

        return query

    def _build_common_sentinel_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Build common Sentinel OData filter conditions."""
        filters = []

        if product_types:
            type_conditions = [f"ProductType eq '{pt}'" for pt in product_types]
            filters.append(f"({' or '.join(type_conditions)})")

        if processing_levels:
            level_conditions = [
                f"ProcessingLevel eq '{pl}'" for pl in processing_levels
            ]
            filters.append(f"({' or '.join(level_conditions)})")

        if platforms:
            platform_conditions = [f"contains(Name,'{p}')" for p in platforms]
            filters.append(f"({' or '.join(platform_conditions)})")

        if instruments:
            instrument_conditions = [f"Instrument eq '{i}'" for i in instruments]
            filters.append(f"({' or '.join(instrument_conditions)})")

        return filters


class Sentinel1Handler(SentinelHandler):
    """Handler for Sentinel-1 SAR data products.

    Sentinel-1 carries C-band Synthetic Aperture Radar (SAR) instruments
    providing all-weather, day-and-night radar imagery.
    """

    @property
    def collection_id(self) -> str:
        """Get the Sentinel-1 collection identifier."""
        return "sentinel-1-grd"

    def get_collection_id_for_product_type(
        self, product_type: str | None = None
    ) -> str:
        """Get collection ID based on product type.

        Args:
            product_type: Product type (GRD, SLC, MOSAIC, etc.)

        Returns:
            Collection ID for the product type
        """
        # Check for global mosaics product types
        if product_type and product_type.upper() in [
            "MOSAIC",
            "MOSAICS",
            "GLOBAL_MOSAIC",
            "GLOBAL_MOSAICS",
            "S1_MOSAIC",
            "S1_MOSAICS",
            "SAR_MOSAIC",
            "SAR_MOSAICS",
            "BACKSCATTER_MOSAIC",
            "BACKSCATTER_MOSAICS",
            "MONTHLY_MOSAIC",
            "MONTHLY_MOSAICS",
            "IW_MOSAIC",
            "DH_MOSAIC",
        ]:
            return "sentinel-1-global-mosaics"

        # For Sentinel-1, we primarily use GRD products in CDSE
        # Other product types like SLC are available but less common
        if product_type == "GRD" or product_type is None:
            return "sentinel-1-grd"
        # For other product types, use the same collection for now
        # This may need to be expanded as CDSE adds more Sentinel-1 collections
        return "sentinel-1-grd"

    @property
    def supported_product_types(self) -> list[str]:
        """Get supported Sentinel-1 product types."""
        return [
            # Standard SAR products
            "GRD",  # Ground Range Detected
            "SLC",  # Single Look Complex
            "OCN",  # Ocean products
            "RAW",  # Raw data
            # Global mosaics products
            "MOSAIC",  # Generic mosaic products
            "MOSAICS",  # Plural form
            "GLOBAL_MOSAIC",  # Global mosaic products
            "GLOBAL_MOSAICS",  # Global mosaics (plural)
            "S1_MOSAIC",  # Sentinel-1 specific mosaics
            "S1_MOSAICS",  # Sentinel-1 mosaics (plural)
            "SAR_MOSAIC",  # SAR mosaics
            "SAR_MOSAICS",  # SAR mosaics (plural)
            "BACKSCATTER_MOSAIC",  # Backscatter mosaics
            "BACKSCATTER_MOSAICS",  # Backscatter mosaics (plural)
            "MONTHLY_MOSAIC",  # Monthly mosaics
            "MONTHLY_MOSAICS",  # Monthly mosaics (plural)
            "IW_MOSAIC",  # Interferometric Wide swath mosaics
            "DH_MOSAIC",  # Dual polarization HH/HV mosaics
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get supported Sentinel-1 processing levels."""
        return ["LEVEL0", "LEVEL1", "LEVEL2"]

    @property
    def platform_names(self) -> list[str]:
        """Get Sentinel-1 platform names."""
        return ["SENTINEL-1A", "SENTINEL-1B"]

    @property
    def instrument_names(self) -> list[str]:
        """Get Sentinel-1 instrument names."""
        return ["SAR", "SAR-C"]

    @property
    def supported_polarizations(self) -> list[str]:
        """Get supported polarization modes for Sentinel-1."""
        return ["VV", "VH", "HH", "HV", "VV+VH", "HH+HV"]

    @property
    def supported_sensor_modes(self) -> list[str]:
        """Get supported sensor modes for Sentinel-1."""
        return [
            "SM",  # StripMap
            "IW",  # Interferometric Wide Swath
            "EW",  # Extended Wide Swath
            "WV",  # Wave
        ]

    def _add_stac_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        _cloud_cover: tuple[float, float] | None = None,
        polarizations: list[str] | None = None,
        sensor_modes: list[str] | None = None,
        orbit_direction: str | None = None,
        **_kwargs: Any,
    ) -> STACSearchQuery:
        """Add Sentinel-1 specific filters to STAC query."""
        # Add common Sentinel filters
        query = self._add_common_sentinel_filters(
            query,
            product_types,
            processing_levels,
            platforms,
            instruments,
        )

        # Add Sentinel-1 specific filters
        if polarizations:
            if len(polarizations) == 1:
                query.query["sar:polarizations"] = {"eq": polarizations[0]}
            else:
                logger.warning(
                    f"Multiple polarizations not supported in STAC queries, using first: {polarizations[0]}"
                )
                query.query["sar:polarizations"] = {"eq": polarizations[0]}

        if sensor_modes:
            if len(sensor_modes) == 1:
                query.query["sar:instrument_mode"] = {"eq": sensor_modes[0]}
            else:
                logger.warning(
                    f"Multiple sensor modes not supported in STAC queries, using first: {sensor_modes[0]}"
                )
                query.query["sar:instrument_mode"] = {"eq": sensor_modes[0]}

        if orbit_direction:
            query.query["sat:orbit_state"] = {"eq": orbit_direction.lower()}

        logger.debug(f"Added Sentinel-1 STAC filters: {query.query}")
        return query

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        _cloud_cover: tuple[float, float] | None = None,
        polarizations: list[str] | None = None,
        sensor_modes: list[str] | None = None,
        orbit_direction: str | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Build Sentinel-1 specific OData filter conditions."""
        filters = self._build_common_sentinel_odata_filters(
            product_types,
            processing_levels,
            platforms,
            instruments,
        )

        # Add Sentinel-1 specific filters
        if polarizations:
            pol_conditions = [f"contains(Name,'{pol}')" for pol in polarizations]
            filters.append(f"({' or '.join(pol_conditions)})")

        if sensor_modes:
            mode_conditions = [f"contains(Name,'{mode}')" for mode in sensor_modes]
            filters.append(f"({' or '.join(mode_conditions)})")

        if orbit_direction and orbit_direction.upper() in ["ASCENDING", "DESCENDING"]:
            filters.append(f"contains(Name,'{orbit_direction.upper()}')")

        logger.debug(f"Built Sentinel-1 OData filters: {filters}")
        return filters


class Sentinel2Handler(SentinelHandler):
    """Handler for Sentinel-2 MSI optical data products.

    Sentinel-2 carries MultiSpectral Instrument (MSI) providing high-resolution
    optical imagery for land monitoring applications.
    """

    @property
    def collection_id(self) -> str:
        """Get the Sentinel-2 collection identifier."""
        return "sentinel-2-l2a"

    def get_collection_id_for_product_type(
        self, product_type: str | None = None
    ) -> str:
        """Get collection ID based on product type.

        Args:
            product_type: Product type (L1C, L2A)

        Returns:
            Collection ID for the product type
        """
        if product_type == "L1C":
            return "sentinel-2-l1c"
        if product_type == "L2A" or product_type is None:
            return "sentinel-2-l2a"
        # Default to L2A for unknown types
        return "sentinel-2-l2a"

    @property
    def supported_product_types(self) -> list[str]:
        """Get supported Sentinel-2 product types."""
        return [
            "L1C",  # Level-1C Top-of-Atmosphere reflectances
            "L2A",  # Level-2A Bottom-of-Atmosphere reflectances
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get supported Sentinel-2 processing levels."""
        return ["LEVEL1C", "LEVEL2A"]

    @property
    def platform_names(self) -> list[str]:
        """Get Sentinel-2 platform names."""
        return ["SENTINEL-2A", "SENTINEL-2B"]

    @property
    def instrument_names(self) -> list[str]:
        """Get Sentinel-2 instrument names."""
        return ["MSI"]

    @property
    def supported_tile_ids(self) -> list[str]:
        """Get example tile ID patterns for Sentinel-2."""
        return [
            # Common European tiles
            "31TCJ",
            "32TKS",
            "33TUG",
            "34TCR",
            # Common US tiles
            "15TVG",
            "16TDM",
            "17TKM",
            "18TWK",
        ]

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
        """Search using STAC API with proper collection selection for product types."""
        if not self.stac_client:
            raise RuntimeError("STAC client not initialized")

        # Determine collections based on product types
        collections = []
        if product_types:
            for product_type in product_types:
                collection_id = self.get_collection_id_for_product_type(product_type)
                if collection_id not in collections:
                    collections.append(collection_id)
        else:
            collections = [self.collection_id]

        # Search across all relevant collections
        all_products = []
        remaining_limit = limit

        for collection_id in collections:
            # Skip if we've reached the limit
            if remaining_limit is not None and remaining_limit <= 0:
                break

            # Build STAC query for this collection
            query = STACSearchQuery(
                collections=[collection_id],
                limit=remaining_limit,
            )

            # Add spatial filter
            if bbox:
                query.bbox = bbox.to_list()

            # Add temporal filter
            if temporal_extent:
                from datetime import UTC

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

            # Add collection-specific filters (but NOT product_type since collection handles that)
            query = self._add_stac_filters(
                query,
                product_types=None,  # Don't pass product_types to avoid filtering
                processing_levels=processing_levels,
                platforms=platforms,
                instruments=instruments,
                cloud_cover=cloud_cover,
                **kwargs,
            )

            # Search items
            result = await self.stac_client.search_items(query)

            # Convert STAC items to CDSEProduct objects
            products = [self._stac_item_to_product(item) for item in result.features]
            all_products.extend(products)

            # Update remaining limit
            if remaining_limit is not None:
                remaining_limit -= len(products)

        return all_products

    def _add_stac_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        tile_ids: list[str] | None = None,
        **_kwargs: Any,
    ) -> STACSearchQuery:
        """Add Sentinel-2 specific filters to STAC query."""
        # Add common Sentinel filters
        query = self._add_common_sentinel_filters(
            query,
            product_types,
            processing_levels,
            platforms,
            instruments,
        )

        # Add cloud cover filter
        if cloud_cover:
            min_cloud, max_cloud = cloud_cover
            query.query["eo:cloud_cover"] = {"gte": min_cloud, "lte": max_cloud}

        # Add tile ID filter
        if tile_ids:
            if len(tile_ids) == 1:
                query.query["mgrs:utm_zone"] = {"eq": tile_ids[0]}
            else:
                logger.warning(
                    f"Multiple tile IDs not supported in STAC queries, using first: {tile_ids[0]}"
                )
                query.query["mgrs:utm_zone"] = {"eq": tile_ids[0]}

        logger.debug(f"Added Sentinel-2 STAC filters: {query.query}")
        return query

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        tile_ids: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Build Sentinel-2 specific OData filter conditions."""
        filters = self._build_common_sentinel_odata_filters(
            product_types,
            processing_levels,
            platforms,
            instruments,
        )

        # Add cloud cover filter
        if cloud_cover:
            min_cloud, max_cloud = cloud_cover
            filters.append(f"CloudCoveragePercentage ge {min_cloud}")
            filters.append(f"CloudCoveragePercentage le {max_cloud}")

        # Add tile ID filter
        if tile_ids:
            tile_conditions = [f"contains(Name,'{tile_id}')" for tile_id in tile_ids]
            filters.append(f"({' or '.join(tile_conditions)})")

        logger.debug(f"Built Sentinel-2 OData filters: {filters}")
        return filters


class Sentinel3Handler(SentinelHandler):
    """Handler for Sentinel-3 OLCI/SLSTR data products.

    Sentinel-3 carries Ocean and Land Colour Instrument (OLCI) and
    Sea and Land Surface Temperature Radiometer (SLSTR) for ocean
    and land monitoring.
    """

    @property
    def collection_id(self) -> str:
        """Get the Sentinel-3 collection identifier."""
        return "sentinel-3-olci-1-efr-nrt"

    def get_collection_id_for_product_type(
        self, product_type: str | None = None, processing_mode: str | None = None
    ) -> str:
        """Get collection ID based on product type and processing mode.

        Args:
            product_type: Product type (e.g., OL_1_EFR, SL_2_LST, etc.)
            processing_mode: Processing mode (NRT, NTC, STC)

        Returns:
            Collection ID for the product type and processing mode
        """
        if product_type is None:
            return "sentinel-3-olci-1-efr-nrt"

        # Default processing mode
        if processing_mode is None:
            processing_mode = "nrt"
        else:
            processing_mode = processing_mode.lower()

        # Map product types to base collection names
        base_mapping = {
            # OLCI products
            "OL_1_EFR": "sentinel-3-olci-1-efr",
            "OL_1_ERR": "sentinel-3-olci-1-err",
            "OL_2_LFR": "sentinel-3-olci-2-lfr",
            "OL_2_LRR": "sentinel-3-olci-2-lrr",
            "OL_2_WFR": "sentinel-3-olci-2-wfr",
            "OL_2_WRR": "sentinel-3-olci-2-wrr",
            "OL_2_OTCI": "sentinel-3-olci-2-otci",
            "OL_2_OGVI": "sentinel-3-olci-2-ogvi",
            "OL_2_IGA": "sentinel-3-olci-2-iga",
            "OL_2_IWV": "sentinel-3-olci-2-iwv",
            "OL_2_PAR": "sentinel-3-olci-2-par",
            "OL_2_RC_": "sentinel-3-olci-2-rc",
            "OL_2_CHL": "sentinel-3-olci-2-chl",
            "OL_2_TSM": "sentinel-3-olci-2-tsm",
            # SLSTR products
            "SL_1_RBT": "sentinel-3-sl-1-rbt",
            "SL_2_LST": "sentinel-3-sl-2-lst",
            "SL_2_FRP": "sentinel-3-sl-2-frp",
            "SL_2_WST": "sentinel-3-sl-2-wst",
            # SRAL products
            "SR_1_SRA": "sentinel-3-sr-1-sra",
            "SR_2_LAN": "sentinel-3-sr-2-lan",
            "SR_2_WAT": "sentinel-3-sr-2-wat",
            "SR_1_SRA_A": "sentinel-3-sr-1-sra-a",
            "SR_1_SRA_BS": "sentinel-3-sr-1-sra-bs",
            # SYNERGY products
            "SY_1_SYN": "sentinel-3-syn-1-syn",
            "SY_2_SYN": "sentinel-3-syn-2-syn",
            "SY_2_V10": "sentinel-3-syn-2-v10",
            "SY_2_VG1": "sentinel-3-syn-2-vg1",
            "SY_2_VGP": "sentinel-3-syn-2-vgp",
            "SY_2_AOD": "sentinel-3-syn-2-aod",
            "SY_2_AER": "sentinel-3-syn-2-aer",
        }

        base_collection = base_mapping.get(product_type)
        if base_collection:
            # Special handling for SYNERGY STC products
            if product_type.startswith("SY_2_") and processing_mode == "stc":
                return f"{base_collection}-stc"
            # Special handling for enhanced SRAL products (always NTC)
            if product_type in ("SR_1_SRA_A", "SR_1_SRA_BS") or product_type in (
                "OL_2_OTCI",
                "OL_2_OGVI",
                "OL_2_IGA",
                "OL_2_IWV",
                "OL_2_PAR",
                "OL_2_RC_",
                "OL_2_CHL",
                "OL_2_TSM",
                "SY_2_AER",
            ):
                return f"{base_collection}-ntc"
            # Special handling for AOD product (NRT only)
            if product_type == "SY_2_AOD":
                return f"{base_collection}-nrt"
            return f"{base_collection}-{processing_mode}"

        return "sentinel-3-olci-1-efr-nrt"

    @property
    def supported_product_types(self) -> list[str]:
        """Get supported Sentinel-3 product types."""
        return [
            # OLCI products - Level 1
            "OL_1_EFR",  # Full Resolution
            "OL_1_ERR",  # Reduced Resolution
            # OLCI products - Level 2 Ocean/Land
            "OL_2_LFR",  # Land Full Resolution
            "OL_2_LRR",  # Land Reduced Resolution
            "OL_2_WFR",  # Water Full Resolution
            "OL_2_WRR",  # Water Reduced Resolution
            # OLCI products - Level 2 Enhanced Land
            "OL_2_OTCI",  # Terrestrial Chlorophyll Index
            "OL_2_OGVI",  # Global Vegetation Index
            "OL_2_IGA",  # Integrated Atmospheric Products
            "OL_2_IWV",  # Integrated Water Vapour
            "OL_2_PAR",  # Photosynthetically Active Radiation
            "OL_2_RC_",  # Radiance & Reflectance
            # OLCI products - Level 2 Marine
            "OL_2_CHL",  # Chlorophyll-a concentration
            "OL_2_TSM",  # Total Suspended Matter
            # SLSTR products - Level 1
            "SL_1_RBT",  # Radiance and Brightness Temperature
            # SLSTR products - Level 2
            "SL_2_LST",  # Land Surface Temperature
            "SL_2_FRP",  # Fire Radiative Power
            "SL_2_WST",  # Water Surface Temperature
            # SRAL products (altimetry) - Level 1
            "SR_1_SRA",  # SAR Altimetry
            # SRAL products - Level 2
            "SR_2_LAN",  # Land Altimetry
            "SR_2_WAT",  # Water Altimetry
            # SRAL enhanced products
            "SR_1_SRA_A",  # SAR Altimetry A
            "SR_1_SRA_BS",  # SAR Altimetry BS
            # SYNERGY products - Level 1
            "SY_1_SYN",  # Synergy Level 1
            # SYNERGY products - Level 2
            "SY_2_SYN",  # Synergy Products
            "SY_2_V10",  # 10-day Vegetation
            "SY_2_VG1",  # 1km Vegetation
            "SY_2_VGP",  # Vegetation Parameters
            "SY_2_AOD",  # Aerosol Optical Depth
            "SY_2_AER",  # Aerosol Parameters
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get supported Sentinel-3 processing levels."""
        return ["LEVEL1", "LEVEL2"]

    @property
    def platform_names(self) -> list[str]:
        """Get Sentinel-3 platform names."""
        return ["SENTINEL-3A", "SENTINEL-3B"]

    @property
    def instrument_names(self) -> list[str]:
        """Get Sentinel-3 instrument names."""
        return ["OLCI", "SLSTR", "SRAL", "MWR", "SYNERGY"]

    @property
    def supported_processing_modes(self) -> list[str]:
        """Get supported Sentinel-3 processing modes."""
        return ["NRT", "NTC", "STC"]

    def _add_stac_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        **_kwargs: Any,
    ) -> STACSearchQuery:
        """Add Sentinel-3 specific filters to STAC query."""
        # Add common Sentinel filters
        query = self._add_common_sentinel_filters(
            query,
            product_types,
            processing_levels,
            platforms,
            instruments,
        )

        # Add cloud cover filter for optical products
        if cloud_cover and any(
            pt.startswith(("OL_", "SL_", "SY_")) for pt in (product_types or [])
        ):
            min_cloud, max_cloud = cloud_cover
            query.query["eo:cloud_cover"] = {"gte": min_cloud, "lte": max_cloud}

        logger.debug(f"Added Sentinel-3 STAC filters: {query.query}")
        return query

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Build Sentinel-3 specific OData filter conditions."""
        filters = self._build_common_sentinel_odata_filters(
            product_types,
            processing_levels,
            platforms,
            instruments,
        )

        # Add cloud cover filter for optical products
        if cloud_cover and any(
            pt.startswith(("OL_", "SL_", "SY_")) for pt in (product_types or [])
        ):
            min_cloud, max_cloud = cloud_cover
            filters.append(f"CloudCoveragePercentage ge {min_cloud}")
            filters.append(f"CloudCoveragePercentage le {max_cloud}")

        logger.debug(f"Built Sentinel-3 OData filters: {filters}")
        return filters


class Sentinel5PHandler(SentinelHandler):
    """Handler for Sentinel-5P TROPOMI atmospheric data products.

    Sentinel-5P carries TROPOspheric Monitoring Instrument (TROPOMI)
    for monitoring atmospheric composition and air quality.
    """

    @property
    def collection_id(self) -> str:
        """Get the Sentinel-5P collection identifier."""
        return "sentinel-5p-l2-no2-offl"

    def get_collection_id_for_product_type(
        self, product_type: str | None = None
    ) -> str:
        """Get collection ID based on product type.

        Args:
            product_type: Product type (e.g., L2__NO2___, L2__O3____, etc.)

        Returns:
            Collection ID for the product type
        """
        if product_type is None:
            return "sentinel-5p-l2-no2-offl"

        # Map product types to collection IDs (defaults to OFFL processing mode)
        product_type_mapping = {
            # Level 2 atmospheric products
            "L2__NO2___": "sentinel-5p-l2-no2-offl",
            "L2__O3____": "sentinel-5p-l2-o3-offl",
            "L2__SO2___": "sentinel-5p-l2-so2-offl",
            "L2__CH4___": "sentinel-5p-l2-ch4-offl",
            "L2__CO____": "sentinel-5p-l2-co-offl",
            "L2__HCHO__": "sentinel-5p-l2-hcho-offl",
            "L2__AER_AI": "sentinel-5p-l2-aer-ai-offl",
            "L2__AER_LH": "sentinel-5p-l2-aer-lh-offl",
            "L2__CLOUD_": "sentinel-5p-l2-cloud-offl",
            "L2__O3_PR_": "sentinel-5p-l2-o3-pr-offl",
            "L2__O3_TCL": "sentinel-5p-l2-o3-tcl-offl",
            # Level 2 normalized radiance products
            "L2__NP_BD3": "sentinel-5p-l2-np-bd3-offl",
            "L2__NP_BD6": "sentinel-5p-l2-np-bd6-offl",
            "L2__NP_BD7": "sentinel-5p-l2-np-bd7-offl",
            # Level 1B products
            "L1B_IR_SIR": "sentinel-5p-l1-ra-bd1-offl",
            "L1B_IR_UVN": "sentinel-5p-l1-ra-bd1-offl",
            "L1B_RA_BD1": "sentinel-5p-l1-ra-bd1-offl",
            "L1B_RA_BD2": "sentinel-5p-l1-ra-bd2-offl",
            "L1B_RA_BD3": "sentinel-5p-l1-ra-bd3-offl",
            "L1B_RA_BD4": "sentinel-5p-l1-ra-bd4-offl",
            "L1B_RA_BD5": "sentinel-5p-l1-ra-bd5-offl",
            "L1B_RA_BD6": "sentinel-5p-l1-ra-bd6-offl",
            "L1B_RA_BD7": "sentinel-5p-l1-ra-bd7-offl",
            "L1B_RA_BD8": "sentinel-5p-l1-ra-bd8-offl",
        }

        return product_type_mapping.get(product_type, "sentinel-5p-l2-no2-offl")

    @property
    def supported_product_types(self) -> list[str]:
        """Get supported Sentinel-5P product types."""
        return [
            # Level 1B products
            "L1B_IR_SIR",  # Level 1B Infrared Spectral Irradiance
            "L1B_IR_UVN",  # Level 1B Infrared UV-VIS-NIR
            "L1B_RA_BD1",  # Level 1B Radiance Band 1
            "L1B_RA_BD2",  # Level 1B Radiance Band 2
            "L1B_RA_BD3",  # Level 1B Radiance Band 3
            "L1B_RA_BD4",  # Level 1B Radiance Band 4
            "L1B_RA_BD5",  # Level 1B Radiance Band 5
            "L1B_RA_BD6",  # Level 1B Radiance Band 6
            "L1B_RA_BD7",  # Level 1B Radiance Band 7
            "L1B_RA_BD8",  # Level 1B Radiance Band 8
            # Level 2 atmospheric products
            "L2__AER_AI",  # Aerosol Index
            "L2__AER_LH",  # Aerosol Layer Height
            "L2__CH4___",  # Methane
            "L2__CLOUD_",  # Cloud
            "L2__CO____",  # Carbon Monoxide
            "L2__HCHO__",  # Formaldehyde
            "L2__NO2___",  # Nitrogen Dioxide
            "L2__O3____",  # Ozone
            "L2__SO2___",  # Sulphur Dioxide
            "L2__O3_PR_",  # Ozone Profile
            "L2__O3_TCL",  # Ozone Total Column
            # Level 2 normalized radiance products
            "L2__NP_BD3",  # Normalized Radiance Band 3
            "L2__NP_BD6",  # Normalized Radiance Band 6
            "L2__NP_BD7",  # Normalized Radiance Band 7
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get supported Sentinel-5P processing levels."""
        return ["LEVEL1B", "LEVEL2"]

    @property
    def platform_names(self) -> list[str]:
        """Get Sentinel-5P platform names."""
        return ["SENTINEL-5P"]

    @property
    def instrument_names(self) -> list[str]:
        """Get Sentinel-5P instrument names."""
        return ["TROPOMI"]

    @property
    def supported_atmospheric_parameters(self) -> list[str]:
        """Get supported atmospheric parameters for Sentinel-5P."""
        return [
            "NO2",
            "O3",
            "SO2",
            "HCHO",
            "CH4",
            "CO",
            "AER_AI",
            "AER_LH",
            "CLOUD",
            "O3_PR",
            "O3_TCL",
        ]

    @property
    def supported_processing_modes(self) -> list[str]:
        """Get supported Sentinel-5P processing modes."""
        return ["OFFL", "NRTI", "RPRO"]

    def get_collection_id_for_product_and_mode(
        self, product_type: str | None = None, processing_mode: str | None = None
    ) -> str:
        """Get collection ID based on product type and processing mode.

        Args:
            product_type: Product type (e.g., L2__NO2___, L2__O3____, etc.)
            processing_mode: Processing mode (OFFL, NRTI, RPRO)

        Returns:
            Collection ID for the product type and processing mode
        """
        if product_type is None:
            return "sentinel-5p-l2-no2-offl"

        # Default to OFFL if no processing mode specified
        if processing_mode is None:
            processing_mode = "OFFL"

        processing_mode = processing_mode.lower()

        # Extract base product type without processing mode suffix
        base_mapping = {
            # Level 2 atmospheric products
            "L2__NO2___": "sentinel-5p-l2-no2",
            "L2__O3____": "sentinel-5p-l2-o3",
            "L2__SO2___": "sentinel-5p-l2-so2",
            "L2__CH4___": "sentinel-5p-l2-ch4",
            "L2__CO____": "sentinel-5p-l2-co",
            "L2__HCHO__": "sentinel-5p-l2-hcho",
            "L2__AER_AI": "sentinel-5p-l2-aer-ai",
            "L2__AER_LH": "sentinel-5p-l2-aer-lh",
            "L2__CLOUD_": "sentinel-5p-l2-cloud",
            "L2__O3_PR_": "sentinel-5p-l2-o3-pr",
            "L2__O3_TCL": "sentinel-5p-l2-o3-tcl",
            # Level 2 normalized radiance products
            "L2__NP_BD3": "sentinel-5p-l2-np-bd3",
            "L2__NP_BD6": "sentinel-5p-l2-np-bd6",
            "L2__NP_BD7": "sentinel-5p-l2-np-bd7",
            # Level 1B products
            "L1B_IR_SIR": "sentinel-5p-l1-ra-bd1",
            "L1B_IR_UVN": "sentinel-5p-l1-ra-bd1",
            "L1B_RA_BD1": "sentinel-5p-l1-ra-bd1",
            "L1B_RA_BD2": "sentinel-5p-l1-ra-bd2",
            "L1B_RA_BD3": "sentinel-5p-l1-ra-bd3",
            "L1B_RA_BD4": "sentinel-5p-l1-ra-bd4",
            "L1B_RA_BD5": "sentinel-5p-l1-ra-bd5",
            "L1B_RA_BD6": "sentinel-5p-l1-ra-bd6",
            "L1B_RA_BD7": "sentinel-5p-l1-ra-bd7",
            "L1B_RA_BD8": "sentinel-5p-l1-ra-bd8",
        }

        base_collection = base_mapping.get(product_type)
        if base_collection:
            return f"{base_collection}-{processing_mode}"

        return "sentinel-5p-l2-no2-offl"

    def _add_stac_filters(
        self,
        query: STACSearchQuery,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        _cloud_cover: tuple[float, float] | None = None,
        atmospheric_parameters: list[str] | None = None,
        **_kwargs: Any,
    ) -> STACSearchQuery:
        """Add Sentinel-5P specific filters to STAC query."""
        # Add common Sentinel filters
        query = self._add_common_sentinel_filters(
            query,
            product_types,
            processing_levels,
            platforms,
            instruments,
        )

        # Add atmospheric parameter filter
        if atmospheric_parameters:
            # Filter product types based on atmospheric parameters
            filtered_types = []
            for param in atmospheric_parameters:
                param_types = [pt for pt in self.supported_product_types if param in pt]
                filtered_types.extend(param_types)

            if filtered_types:
                query.query["product_type"] = {"in": filtered_types}

        logger.debug(f"Added Sentinel-5P STAC filters: {query.query}")
        return query

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        _cloud_cover: tuple[float, float] | None = None,
        atmospheric_parameters: list[str] | None = None,
        **_kwargs: Any,
    ) -> list[str]:
        """Build Sentinel-5P specific OData filter conditions."""
        filters = self._build_common_sentinel_odata_filters(
            product_types,
            processing_levels,
            platforms,
            instruments,
        )

        # Add atmospheric parameter filter
        if atmospheric_parameters:
            param_conditions = [
                f"contains(Name,'{param}')" for param in atmospheric_parameters
            ]
            filters.append(f"({' or '.join(param_conditions)})")

        logger.debug(f"Built Sentinel-5P OData filters: {filters}")
        return filters
