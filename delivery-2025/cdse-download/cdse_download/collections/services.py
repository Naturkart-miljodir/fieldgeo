"""Copernicus Services collection handlers for CDSE data products.

This module provides collection-specific handlers for Copernicus Services data products,
including Emergency Management Service (CEMS), Marine Environment Monitoring Service (CMEMS),
and Atmosphere Monitoring Service (CAMS).
"""

from typing import Any

from loguru import logger

from cdse_download.models.stac import STACSearchQuery

from .base import CollectionHandler


class ServicesHandler(CollectionHandler):
    """Base handler for Copernicus Services data products.

    This is a base class for all Copernicus Services handlers, providing
    common functionality for CEMS, CMEMS, and CAMS data products.
    """

    def __init__(self, service_type: str = "CEMS", **kwargs):
        """Initialize Services handler.

        Args:
            service_type: Type of service (CEMS, CMEMS, CAMS)
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(**kwargs)
        self._service_type = service_type.upper()

    @property
    def collection_id(self) -> str:
        """Get the service collection identifier."""
        return self._service_type

    @property
    def supported_product_types(self) -> list[str]:
        """Get list of supported product types for services."""
        if self._service_type == "CEMS":
            return [
                "RAPID_MAPPING",
                "FLOOD_MAPPING",
                "FIRE_MAPPING",
                "EARTHQUAKE_MAPPING",
                "STORM_MAPPING",
                "VOLCANIC_MAPPING",
                "HUMANITARIAN_MAPPING",
                "DELINEATION",
                "GRADING",
                "REFERENCE",
                "POST_EVENT",
                "PRE_EVENT",
            ]
        if self._service_type == "CMEMS":
            return [
                "OCEAN_PHYSICS",
                "OCEAN_BIOGEOCHEMISTRY",
                "SEA_ICE",
                "WAVES",
                "SST",  # Sea Surface Temperature
                "SSH",  # Sea Surface Height
                "CURRENTS",
                "SALINITY",
                "CHLOROPHYLL",
                "OXYGEN",
                "NUTRIENTS",
                "PRIMARY_PRODUCTIVITY",
                "NRT",  # Near Real Time
                "REP",  # Reprocessed
            ]
        if self._service_type == "CAMS":
            return [
                "ATMOSPHERIC_COMPOSITION",
                "AIR_QUALITY",
                "GREENHOUSE_GASES",
                "AEROSOLS",
                "OZONE",
                "TRACE_GASES",
                "CO2",
                "CH4",
                "NO2",
                "SO2",
                "PM2_5",
                "PM10",
                "FORECAST",
                "REANALYSIS",
                "ANALYSIS",
            ]
        return [
            "RAPID_MAPPING",
            "OCEAN_PHYSICS",
            "ATMOSPHERIC_COMPOSITION",
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get list of supported processing levels for services."""
        if self._service_type == "CEMS":
            return [
                "L2",
                "L3",
                "L4",
                "PROCESSED",
                "ANALYSIS_READY",
                "VECTOR",
                "RASTER",
            ]
        if self._service_type == "CMEMS":
            return [
                "L2",
                "L3",
                "L4",
                "PROCESSED",
                "GRIDDED",
                "REPROCESSED",
                "NRT",
            ]
        if self._service_type == "CAMS":
            return [
                "L2",
                "L3",
                "L4",
                "PROCESSED",
                "FORECAST",
                "REANALYSIS",
                "ANALYSIS",
            ]
        return [
            "L2",
            "L3",
            "L4",
            "PROCESSED",
        ]

    @property
    def platform_names(self) -> list[str]:
        """Get list of platform names for services."""
        if self._service_type == "CEMS":
            # Emergency services use various satellite platforms
            return [
                "SENTINEL-1A",
                "SENTINEL-1B",
                "SENTINEL-2A",
                "SENTINEL-2B",
                "SENTINEL-3A",
                "SENTINEL-3B",
                "LANDSAT-8",
                "LANDSAT-9",
                "WORLDVIEW-2",
                "WORLDVIEW-3",
                "PLEIADES-1A",
                "PLEIADES-1B",
                "SPOT-6",
                "SPOT-7",
            ]
        if self._service_type == "CMEMS":
            # Marine services use various ocean observation platforms
            return [
                "SENTINEL-3A",
                "SENTINEL-3B",
                "SENTINEL-6A",
                "JASON-3",
                "SARAL",
                "CRYOSAT-2",
                "SMOS",
                "AQUA",
                "TERRA",
                "METOP-A",
                "METOP-B",
                "METOP-C",
                "NOAA-18",
                "NOAA-19",
                "NOAA-20",
            ]
        if self._service_type == "CAMS":
            # Atmospheric services use various atmospheric monitoring platforms
            return [
                "SENTINEL-5P",
                "METOP-A",
                "METOP-B",
                "METOP-C",
                "AQUA",
                "TERRA",
                "AURA",
                "SUOMI-NPP",
                "NOAA-18",
                "NOAA-19",
                "NOAA-20",
                "ENVISAT",
            ]
        return [
            "SENTINEL-1A",
            "SENTINEL-2A",
            "SENTINEL-3A",
            "SENTINEL-5P",
        ]

    @property
    def instrument_names(self) -> list[str]:
        """Get list of instrument names for services."""
        if self._service_type == "CEMS":
            return [
                "SAR-C",  # Sentinel-1
                "MSI",  # Sentinel-2
                "OLCI",  # Sentinel-3
                "SLSTR",  # Sentinel-3
                "OLI",  # Landsat
                "ETM+",  # Landsat
                "WV110",  # WorldView
                "HiRI",  # Pleiades
                "HRVIR",  # SPOT
            ]
        if self._service_type == "CMEMS":
            return [
                "OLCI",  # Sentinel-3
                "SLSTR",  # Sentinel-3
                "SRAL",  # Sentinel-3/6
                "AMR",  # Sentinel-6
                "POSEIDON",  # Jason-3
                "MIRAS",  # SMOS
                "MODIS",  # Aqua/Terra
                "AVHRR",  # METOP/NOAA
                "IASI",  # METOP
                "AMSU-A",  # METOP/NOAA
            ]
        if self._service_type == "CAMS":
            return [
                "TROPOMI",  # Sentinel-5P
                "IASI",  # METOP
                "GOME-2",  # METOP
                "MODIS",  # Aqua/Terra
                "OMI",  # Aura
                "MLS",  # Aura
                "AIRS",  # Aqua
                "VIIRS",  # Suomi-NPP/NOAA
                "SCIAMACHY",  # ENVISAT
                "MIPAS",  # ENVISAT
            ]
        return [
            "SAR-C",
            "MSI",
            "OLCI",
            "TROPOMI",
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
        """Add Services-specific filters to STAC query."""
        # Initialize query dict if not exists
        if not hasattr(query, "query") or query.query is None:
            query.query = {}

        logger.debug(f"Adding {self._service_type} filters")

        # Add standard filters
        if product_types:
            query.query["product_type"] = {"eq": product_types[0]}

        if processing_levels:
            query.query["processing:level"] = {"eq": processing_levels[0]}

        if platforms:
            query.query["platform"] = {"eq": platforms[0]}

        if instruments:
            query.query["instruments"] = {"eq": instruments[0]}

        # Service-specific filters
        if self._service_type == "CEMS" and "emergency_type" in kwargs:
            query.query["cems:emergency_type"] = {"eq": kwargs["emergency_type"]}

        if self._service_type == "CMEMS":
            if "ocean_region" in kwargs:
                query.query["cmems:ocean_region"] = {"eq": kwargs["ocean_region"]}
            if "data_mode" in kwargs:  # NRT or REP
                query.query["cmems:data_mode"] = {"eq": kwargs["data_mode"]}

        if self._service_type == "CAMS":
            if "forecast_type" in kwargs:
                query.query["cams:forecast_type"] = {"eq": kwargs["forecast_type"]}
            if "vertical_level" in kwargs:
                query.query["cams:vertical_level"] = {"eq": kwargs["vertical_level"]}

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
        """Build Services-specific OData filter conditions."""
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
            platform_conditions = [f"PlatformName eq '{p}'" for p in platforms]
            filters.append(f"({' or '.join(platform_conditions)})")

        if instruments:
            instrument_conditions = [f"InstrumentName eq '{i}'" for i in instruments]
            filters.append(f"({' or '.join(instrument_conditions)})")

        # Service-specific filters
        if self._service_type == "CEMS" and "emergency_type" in kwargs:
            filters.append(f"EmergencyType eq '{kwargs['emergency_type']}'")

        if self._service_type == "CMEMS":
            if "ocean_region" in kwargs:
                filters.append(f"OceanRegion eq '{kwargs['ocean_region']}'")
            if "data_mode" in kwargs:
                filters.append(f"DataMode eq '{kwargs['data_mode']}'")

        if self._service_type == "CAMS":
            if "forecast_type" in kwargs:
                filters.append(f"ForecastType eq '{kwargs['forecast_type']}'")
            if "vertical_level" in kwargs:
                filters.append(f"VerticalLevel eq '{kwargs['vertical_level']}'")

        return filters


class CEMSHandler(ServicesHandler):
    """Handler for CEMS (Copernicus Emergency Management Service) data products."""

    def __init__(self, **kwargs):
        """Initialize CEMS handler."""
        super().__init__(service_type="CEMS", **kwargs)


class CMEMSHandler(ServicesHandler):
    """Handler for CMEMS (Copernicus Marine Environment Monitoring Service) data products."""

    def __init__(self, **kwargs):
        """Initialize CMEMS handler."""
        super().__init__(service_type="CMEMS", **kwargs)


class CAMSHandler(ServicesHandler):
    """Handler for CAMS (Copernicus Atmosphere Monitoring Service) data products."""

    def __init__(self, **kwargs):
        """Initialize CAMS handler."""
        super().__init__(service_type="CAMS", **kwargs)
