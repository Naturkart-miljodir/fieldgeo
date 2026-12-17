"""CCM (Copernicus Contributing Missions) collection handlers for CDSE data products.

This module provides collection-specific handlers for Copernicus Contributing Missions data products,
including VHR optical imagery, Urban Atlas data, SAR sea ice monitoring, and high-resolution
European coverages from various commercial operators.
"""

from typing import Any

from loguru import logger

from cdse_download.models.stac import STACSearchQuery

from .base import CollectionHandler


class CCMHandler(CollectionHandler):
    """Handler for Copernicus Contributing Missions data products.

    This handler provides access to CCM collections including:
    - VHR optical imagery collections (VHR_IMAGE_2024, VHR_IMAGE_2021, etc.)
    - Urban Atlas collections (Urban Atlas 2006, 2009, 2012)
    - SAR sea ice collections for Arctic, Antarctic, and Baltic monitoring
    - High-resolution European coverages
    - Contributing mission data from various commercial operators
    """

    def __init__(self, collection_id: str = "ccm-optical", **kwargs):
        """Initialize CCM handler.

        Args:
            collection_id: CCM collection ID (default: ccm-optical)
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(**kwargs)
        self._collection_id = collection_id

    @property
    def collection_id(self) -> str:
        """Get the CCM collection identifier."""
        return self._collection_id

    @property
    def supported_product_types(self) -> list[str]:
        """Get list of supported product types for CCM collections."""
        if self._collection_id == "ccm-optical":
            # CCM Optical collection supports all optical product types
            return [
                "VHR_IMAGE",
                "HR_IMAGE",
                "MR_IMAGE",
                "RGB",
                "RGBI",
                "MULTISPECTRAL",
                "OPTICAL",
                "PAN",
                "PANCHROMATIC",
                "URBAN_ATLAS",
            ]
        if self._collection_id == "ccm-sar":
            # CCM SAR collection for sea ice monitoring
            return [
                "SAR",
                "SEA_ICE",
                "ICE_MONITORING",
                "RADAR",
                "C_BAND",
                "X_BAND",
            ]
        if self._collection_id == "ccm-dem":
            return [
                "DEM",
                "ELEVATION",
                "DTM",
                "DSM",
            ]
        # Generic CCM product types
        return [
            "VHR_IMAGE",
            "HR_IMAGE",
            "MR_IMAGE",
            "SAR",
            "DEM",
            "OPTICAL",
            "RADAR",
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get list of supported processing levels for CCM collections."""
        if (
            self._collection_id.startswith("VHR_IMAGE")
            or self._collection_id.startswith("HR_IMAGE")
            or self._collection_id.startswith("MR_IMAGE")
        ):
            return [
                "L1C",
                "L2A",
                "L3",
                "ORTHO",
                "CALIBRATED",
                "ANALYSIS_READY",
            ]
        if "Urban_Atlas" in self._collection_id:
            return [
                "L2A",
                "L3",
                "ORTHO",
                "ANALYSIS_READY",
            ]
        if self._collection_id == "SAR_SEA_ICE" or "DWH_MG1" in self._collection_id:
            return [
                "L1",
                "L2",
                "GRD",
                "SLC",
                "PROCESSED",
            ]
        if "DEM" in self._collection_id:
            return [
                "L3",
                "DTM",
                "DSM",
                "PROCESSED",
            ]
        return [
            "L1C",
            "L2A",
            "L3",
            "GRD",
            "SLC",
            "ORTHO",
            "PROCESSED",
        ]

    @property
    def platform_names(self) -> list[str]:
        """Get list of platform names for CCM collections."""
        if (
            self._collection_id.startswith("VHR_IMAGE")
            or self._collection_id.startswith("HR_IMAGE")
            or self._collection_id.startswith("MR_IMAGE")
        ):
            return [
                "WORLDVIEW-2",
                "WORLDVIEW-3",
                "WORLDVIEW-4",
                "QUICKBIRD",
                "GEOEYE-1",
                "IKONOS",
                "PLEIADES-1A",
                "PLEIADES-1B",
                "SPOT-6",
                "SPOT-7",
                "KOMPSAT-2",
                "KOMPSAT-3",
                "KOMPSAT-3A",
                "TRIPLESAT",
                "SKYSAT",
                "SUPERVIEW-1",
            ]
        if "Urban_Atlas" in self._collection_id:
            return [
                "WORLDVIEW-2",
                "WORLDVIEW-3",
                "QUICKBIRD",
                "GEOEYE-1",
                "IKONOS",
                "PLEIADES-1A",
                "PLEIADES-1B",
                "SPOT-5",
                "SPOT-6",
                "SPOT-7",
            ]
        if self._collection_id == "SAR_SEA_ICE" or "DWH_MG1" in self._collection_id:
            return [
                "RADARSAT-2",
                "COSMO-SKYMED-1",
                "COSMO-SKYMED-2",
                "COSMO-SKYMED-3",
                "COSMO-SKYMED-4",
                "TERRASAR-X",
                "TANDEM-X",
                "PAZ",
                "ICEYE-X2",
                "ICEYE-X4",
                "ICEYE-X5",
            ]
        if self._collection_id == "ccm-dem" or "DEM" in self._collection_id:
            return [
                "ALOS",
                "ALOS-1",
                "ALOS-2",
                "SRTM",
                "ASTER",
                "TERRA",
                "TANDEM-X",
                "TERRASAR-X",
            ]
        # Combined list for generic CCM
        return [
            "WORLDVIEW-2",
            "WORLDVIEW-3",
            "WORLDVIEW-4",
            "PLEIADES-1A",
            "PLEIADES-1B",
            "SPOT-6",
            "SPOT-7",
            "RADARSAT-2",
            "COSMO-SKYMED",
            "TERRASAR-X",
            "PAZ",
            "ICEYE",
        ]

    @property
    def instrument_names(self) -> list[str]:
        """Get list of instrument names for CCM collections."""
        if (
            self._collection_id.startswith("VHR_IMAGE")
            or self._collection_id.startswith("HR_IMAGE")
            or self._collection_id.startswith("MR_IMAGE")
        ):
            return [
                "WV110",  # WorldView-2/3/4
                "MS",  # Multispectral
                "PAN",  # Panchromatic
                "CAVIS",  # QuickBird
                "GeoEye",  # GeoEye-1
                "OSA",  # IKONOS
                "HiRI",  # Pleiades
                "HRVIR",  # SPOT
                "MSC",  # KOMPSAT
                "APOLLO",  # TripleSat
                "MSI",  # Generic multispectral
            ]
        if "Urban_Atlas" in self._collection_id:
            return [
                "WV110",
                "MS",
                "PAN",
                "HiRI",
                "HRVIR",
                "OSA",
            ]
        if self._collection_id == "SAR_SEA_ICE" or "DWH_MG1" in self._collection_id:
            return [
                "SAR-C",  # RADARSAT-2, PAZ
                "SAR-X",  # TerraSAR-X, TanDEM-X, COSMO-SkyMed, ICEYE
                "COSMO",  # COSMO-SkyMed
                "TSX",  # TerraSAR-X
                "ICEYE-SAR",  # ICEYE
            ]
        return [
            "WV110",
            "MS",
            "PAN",
            "HiRI",
            "SAR-C",
            "SAR-X",
            "MSI",
        ]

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
        """Add CCM-specific filters to STAC query.

        Args:
            query: Base STAC search query
            product_types: Product types filter
            processing_levels: Processing levels filter
            platforms: Platforms filter
            instruments: Instruments filter
            cloud_cover: Cloud cover filter (min, max) percentage
            **kwargs: Additional CCM-specific filters

        Returns:
            Updated STAC query
        """
        # Initialize query dict if not exists
        if not hasattr(query, "query") or query.query is None:
            query.query = {}

        logger.debug(f"Adding CCM filters for collection: {self._collection_id}")

        # Add product type filter
        if product_types:
            query.query["product_type"] = {"eq": product_types[0]}
            logger.debug(f"Added product type filter: {product_types[0]}")

        # Add processing level filter
        if processing_levels:
            query.query["processing:level"] = {"eq": processing_levels[0]}
            logger.debug(f"Added processing level filter: {processing_levels[0]}")

        # Add platform filter
        if platforms:
            query.query["platform"] = {"eq": platforms[0]}
            logger.debug(f"Added platform filter: {platforms[0]}")

        # Add instrument filter
        if instruments:
            query.query["instruments"] = {"eq": instruments[0]}
            logger.debug(f"Added instrument filter: {instruments[0]}")

        # Add cloud cover filter for optical collections
        if cloud_cover and self._is_optical_collection():
            min_cover, max_cover = cloud_cover
            if min_cover > 0 or max_cover < 100:
                query.query["eo:cloud_cover"] = {
                    "gte": min_cover,
                    "lte": max_cover,
                }
                logger.debug(f"Added cloud cover filter: {min_cover}% - {max_cover}%")

        # Add CCM-specific filters from kwargs
        if kwargs.get("acquisition_date"):
            query.query["datetime"] = {"eq": kwargs["acquisition_date"]}
            logger.debug(f"Added acquisition date filter: {kwargs['acquisition_date']}")

        if kwargs.get("resolution"):
            query.query["gsd"] = {"lte": kwargs["resolution"]}
            logger.debug(f"Added resolution filter: <= {kwargs['resolution']}m")

        if kwargs.get("coverage_type"):
            # For Urban Atlas or European coverage filtering
            query.query["ccm:coverage_type"] = {"eq": kwargs["coverage_type"]}
            logger.debug(f"Added coverage type filter: {kwargs['coverage_type']}")

        return query

    def _build_odata_filters(
        self,
        product_types: list[str] | None = None,
        processing_levels: list[str] | None = None,
        platforms: list[str] | None = None,
        instruments: list[str] | None = None,
        cloud_cover: tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Build CCM-specific OData filter conditions.

        Args:
            product_types: Product types filter
            processing_levels: Processing levels filter
            platforms: Platforms filter
            instruments: Instruments filter
            cloud_cover: Cloud cover filter (min, max) percentage
            **kwargs: Additional CCM-specific filters

        Returns:
            List of OData filter conditions
        """
        filters = []

        logger.debug(
            f"Building CCM OData filters for collection: {self._collection_id}"
        )

        if product_types:
            type_conditions = [f"ProductType eq '{pt}'" for pt in product_types]
            filters.append(f"({' or '.join(type_conditions)})")

        if processing_levels:
            level_conditions = [
                f"ProcessingLevel eq '{pl}'" for pl in processing_levels
            ]
            filters.append(f"({' or '.join(level_conditions)})")

        if platforms:
            platform_conditions = [f"PlatformName eq '{p}'" for p in platforms]
            filters.append(f"({' or '.join(platform_conditions)})")

        if instruments:
            instrument_conditions = [f"InstrumentName eq '{i}'" for i in instruments]
            filters.append(f"({' or '.join(instrument_conditions)})")

        # Add cloud cover filter for optical collections
        if cloud_cover and self._is_optical_collection():
            min_cover, max_cover = cloud_cover
            if min_cover > 0:
                filters.append(f"CloudCover ge {min_cover}")
            if max_cover < 100:
                filters.append(f"CloudCover le {max_cover}")

        # Add CCM-specific filters from kwargs
        if kwargs.get("acquisition_date"):
            filters.append(f"BeginPosition ge '{kwargs['acquisition_date']}'")

        if kwargs.get("resolution"):
            filters.append(f"Resolution le {kwargs['resolution']}")

        if kwargs.get("coverage_type"):
            filters.append(f"CoverageType eq '{kwargs['coverage_type']}'")

        logger.debug(f"Built {len(filters)} OData filter conditions")
        return filters

    def validate_platform(self, platform: str) -> bool:
        """Validate if platform is supported by this collection.

        Args:
            platform: Platform name to validate

        Returns:
            True if platform is supported
        """
        # Case-insensitive platform validation
        platform_upper = platform.upper()
        return platform_upper in [p.upper() for p in self.platform_names]

    def _is_optical_collection(self) -> bool:
        """Check if this is an optical collection that supports cloud cover filtering."""
        return (
            self._collection_id.startswith("VHR_IMAGE")
            or self._collection_id.startswith("HR_IMAGE")
            or self._collection_id.startswith("MR_IMAGE")
            or "Urban_Atlas" in self._collection_id
            or "DAP_MG2" in self._collection_id
            or "DWH_MG2" in self._collection_id
        )


class VHRHandler(CCMHandler):
    """Handler for Very High Resolution (VHR) optical imagery collections."""

    def __init__(self, year: int = 2024, **kwargs):
        """Initialize VHR handler.

        Args:
            year: Year of VHR collection (2015, 2018, 2021, 2024)
            **kwargs: Additional arguments passed to parent class
        """
        collection_id = f"VHR_IMAGE_{year}"
        if year == 2018 and kwargs.get("enhanced", False):
            collection_id = "VHR_IMAGE_2018_ENHANCED"
        super().__init__(collection_id=collection_id, **kwargs)


class UrbanAtlasHandler(CCMHandler):
    """Handler for Urban Atlas collections."""

    def __init__(self, year: int = 2012, **kwargs):
        """Initialize Urban Atlas handler.

        Args:
            year: Year of Urban Atlas collection (2006, 2009, 2012)
            **kwargs: Additional arguments passed to parent class
        """
        if year == 2012:
            collection_id = "VHR1-2_Urban_Atlas_2012"
        elif year == 2006:
            collection_id = "DAP_MG2b_01"
        elif year == 2009:
            collection_id = "DAP_MG2b_02"
        else:
            raise ValueError(
                f"Unsupported Urban Atlas year: {year}. Supported years: 2006, 2009, 2012"
            )

        super().__init__(collection_id=collection_id, **kwargs)


class SARSeaIceHandler(CCMHandler):
    """Handler for SAR Sea Ice monitoring collections."""

    def __init__(self, **kwargs):
        """Initialize SAR Sea Ice handler.

        Args:
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(collection_id="SAR_SEA_ICE", **kwargs)
