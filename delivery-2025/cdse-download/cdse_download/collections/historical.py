"""Historical Missions collection handlers for CDSE data products.

This module provides collection-specific handlers for Historical Earth observation missions
including ENVISAT, SMOS, TERRAAQUA (Terra and Aqua satellites), SUOMI-NPP, and
historical Landsat missions (LANDSAT-5, LANDSAT-7, LANDSAT-8-ESA).
"""

from typing import Any

from loguru import logger

from cdse_download.models.stac import STACSearchQuery

from .base import CollectionHandler


class HistoricalHandler(CollectionHandler):
    """Base handler for Historical mission data products.

    This is a base class for all historical mission handlers, providing
    common functionality for ENVISAT, SMOS, TERRAAQUA, SUOMI-NPP, and historical Landsat.
    """

    def __init__(self, mission: str = "ENVISAT", **kwargs):
        """Initialize Historical handler.

        Args:
            mission: Type of historical mission (ENVISAT, SMOS, TERRAAQUA, SUOMI-NPP, LANDSAT-5, LANDSAT-7, LANDSAT-8-ESA)
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(**kwargs)
        self._mission = mission.upper()

    @property
    def collection_id(self) -> str:
        """Get the historical mission collection identifier."""
        return self._mission

    @property
    def supported_product_types(self) -> list[str]:
        """Get list of supported product types for historical missions."""
        if self._mission == "ENVISAT":
            return [
                "MER_FR",  # MERIS Full Resolution
                "MER_RR",  # MERIS Reduced Resolution
                "ASA_IM",  # ASAR Image Mode
                "ASA_AP",  # ASAR Alternating Polarization
                "ASA_GM",  # ASAR Global Monitoring
                "ASA_WS",  # ASAR Wave Spectra
                "ATS_TOA",  # AATSR Level 1B
                "ATS_NR",  # AATSR Level 2
                "MIP_NL",  # MIPAS Level 1B
                "MIP_NL2",  # MIPAS Level 2
                "GOM_NL",  # GOMOS Level 1B
                "GOM_NL2",  # GOMOS Level 2
                "SCI_NL",  # SCIAMACHY Level 1B
                "SCI_NL2",  # SCIAMACHY Level 2
                "RA2_MWS",  # RA-2 Microwave Radiometer
                "DOR_VOR",  # DORIS
            ]
        if self._mission == "SMOS":
            return [
                "SM_REPR",  # Soil Moisture Reprocessed
                "SM_OPER",  # Soil Moisture Operational
                "OS_REPR",  # Ocean Salinity Reprocessed
                "OS_OPER",  # Ocean Salinity Operational
                "AUX_ECMWF",  # ECMWF Auxiliary
                "MIR_SCLF1C",  # SMOS Level 1C
                "MIR_SMUDP2",  # SMOS Level 2
                "MIR_OSUDP2",  # Ocean Salinity Level 2
                "MIR_CLF1C",  # Calibrated and Formatted L1C
                "MIR_BWLF1C",  # Browse Level 1C
            ]
        if self._mission == "TERRAAQUA":
            return [
                "MOD",  # Terra MODIS
                "MYD",  # Aqua MODIS
                "AST",  # ASTER
                "MIL",  # MISR
                "MOT",  # MOPITT
                "CER",  # CERES
                "AIR",  # AIRS
                "AMS",  # AMSR-E
                "HSB",  # HSB
                "L1A",  # Level 1A
                "L1B",  # Level 1B
                "L2",  # Level 2
                "L3",  # Level 3
            ]
        if self._mission == "SUOMI-NPP":
            return [
                "VIIRS",  # Visible Infrared Imaging Radiometer Suite
                "CrIS",  # Cross-track Infrared Sounder
                "ATMS",  # Advanced Technology Microwave Sounder
                "OMPS",  # Ozone Mapping and Profiler Suite
                "CERES",  # Clouds and Earth's Radiant Energy System
                "SDR",  # Sensor Data Records
                "EDR",  # Environmental Data Records
                "TDR",  # Thematic Data Records
                "L1",  # Level 1
                "L2",  # Level 2
                "L3",  # Level 3
            ]
        if self._mission == "LANDSAT-5":
            return [
                "L1TP",  # Terrain Precision Corrected
                "L1GT",  # Systematic Terrain Corrected
                "L1GS",  # Systematic Corrected
                "L2",  # Surface Reflectance
                "L2SP",  # Surface Reflectance and Temperature
                "TM",  # Thematic Mapper (Landsat-5)
                "MSS",  # Multispectral Scanner
            ]
        if self._mission == "LANDSAT-7":
            return [
                "L1TP",  # Terrain Precision Corrected
                "L1GT",  # Systematic Terrain Corrected
                "L1GS",  # Systematic Corrected
                "L2",  # Surface Reflectance
                "L2SP",  # Surface Reflectance and Temperature
                "ETM+",  # Enhanced Thematic Mapper Plus (Landsat-7)
            ]
        if self._mission == "LANDSAT-8-ESA":
            return [
                "L1TP",  # Terrain Precision Corrected
                "L1GT",  # Systematic Terrain Corrected
                "L1GS",  # Systematic Corrected
                "L2",  # Surface Reflectance
                "L2SP",  # Surface Reflectance and Temperature
                "OLI",  # Operational Land Imager (Landsat-8)
                "TIRS",  # Thermal Infrared Sensor (Landsat-8)
            ]
        return [
            "L1B",
            "L2",
            "L3",
            "PROCESSED",
        ]

    @property
    def supported_processing_levels(self) -> list[str]:
        """Get list of supported processing levels for historical missions."""
        if self._mission == "ENVISAT":
            return [
                "L0",
                "L1A",
                "L1B",
                "L1C",
                "L2",
                "L3",
                "RAW",
                "PROCESSED",
                "CALIBRATED",
            ]
        if self._mission == "SMOS":
            return [
                "L0",
                "L1A",
                "L1B",
                "L1C",
                "L2",
                "L3",
                "L4",
                "REPR",
                "OPER",
                "AUX",
            ]
        if self._mission == "TERRAAQUA":
            return [
                "L0",
                "L1A",
                "L1B",
                "L2",
                "L3",
                "L4",
                "MODIS_L1A",
                "MODIS_L1B",
                "MODIS_L2",
                "MODIS_L3",
                "ASTER_L1A",
                "ASTER_L1B",
                "ASTER_L2",
                "ASTER_L3",
            ]
        if self._mission == "SUOMI-NPP":
            return [
                "L0",
                "L1",
                "L2",
                "L3",
                "SDR",
                "EDR",
                "TDR",
                "VIIRS_SDR",
                "VIIRS_EDR",
            ]
        if self._mission in ["LANDSAT-5", "LANDSAT-7", "LANDSAT-8-ESA"]:
            return [
                "L1",
                "L1TP",
                "L1GT",
                "L1GS",
                "L2",
                "L2SP",
                "Collection_1",
                "Collection_2",
            ]
        return [
            "L1B",
            "L2",
            "L3",
            "PROCESSED",
        ]

    @property
    def platform_names(self) -> list[str]:
        """Get list of platform names for historical missions."""
        if self._mission == "ENVISAT":
            return ["ENVISAT"]
        if self._mission == "SMOS":
            return ["SMOS"]
        if self._mission == "TERRAAQUA":
            return ["TERRA", "AQUA"]
        if self._mission == "SUOMI-NPP":
            return ["SUOMI-NPP", "NPP"]
        if self._mission == "LANDSAT-5":
            return ["LANDSAT-5", "LANDSAT_5"]
        if self._mission == "LANDSAT-7":
            return ["LANDSAT-7", "LANDSAT_7"]
        if self._mission == "LANDSAT-8-ESA":
            return ["LANDSAT-8", "LANDSAT_8"]
        return [self._mission]

    @property
    def instrument_names(self) -> list[str]:
        """Get list of instrument names for historical missions."""
        if self._mission == "ENVISAT":
            return [
                "MERIS",  # Medium Resolution Imaging Spectrometer
                "ASAR",  # Advanced Synthetic Aperture Radar
                "AATSR",  # Advanced Along Track Scanning Radiometer
                "MIPAS",  # Michelson Interferometer for Passive Atmospheric Sounding
                "GOMOS",  # Global Ozone Monitoring by Occultation of Stars
                "SCIAMACHY",  # Scanning Imaging Absorption Spectrometer for Atmospheric Cartography
                "RA2",  # Radar Altimeter 2
                "MWR",  # Microwave Radiometer
                "DORIS",  # Doppler Orbitography and Radiopositioning Integrated by Satellite
                "LRR",  # Laser Retroreflector
            ]
        if self._mission == "SMOS":
            return [
                "MIRAS",  # Microwave Imaging Radiometer with Aperture Synthesis
            ]
        if self._mission == "TERRAAQUA":
            return [
                "MODIS",  # Moderate Resolution Imaging Spectroradiometer
                "ASTER",  # Advanced Spaceborne Thermal Emission and Reflection Radiometer
                "MISR",  # Multi-angle Imaging SpectroRadiometer
                "MOPITT",  # Measurements of Pollution in the Troposphere
                "CERES",  # Clouds and Earth's Radiant Energy System
                "AIRS",  # Atmospheric Infrared Sounder
                "AMSR-E",  # Advanced Microwave Scanning Radiometer-EOS
                "AMSU-A",  # Advanced Microwave Sounding Unit-A
                "HSB",  # Humidity Sounder for Brazil
            ]
        if self._mission == "SUOMI-NPP":
            return [
                "VIIRS",  # Visible Infrared Imaging Radiometer Suite
                "CrIS",  # Cross-track Infrared Sounder
                "ATMS",  # Advanced Technology Microwave Sounder
                "OMPS",  # Ozone Mapping and Profiler Suite
                "CERES",  # Clouds and Earth's Radiant Energy System
            ]
        if self._mission == "LANDSAT-5":
            return [
                "TM",  # Thematic Mapper
                "MSS",  # Multispectral Scanner
            ]
        if self._mission == "LANDSAT-7":
            return [
                "ETM+",  # Enhanced Thematic Mapper Plus
            ]
        if self._mission == "LANDSAT-8-ESA":
            return [
                "OLI",  # Operational Land Imager
                "TIRS",  # Thermal Infrared Sensor
            ]
        return ["UNKNOWN"]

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
        """Add Historical mission-specific filters to STAC query."""
        # Initialize query dict if not exists
        if not hasattr(query, "query") or query.query is None:
            query.query = {}

        logger.debug(f"Adding {self._mission} historical filters")

        # Add standard filters
        if product_types:
            query.query["product_type"] = {"eq": product_types[0]}

        if processing_levels:
            query.query["processing:level"] = {"eq": processing_levels[0]}

        if platforms:
            query.query["platform"] = {"eq": platforms[0]}

        if instruments:
            query.query["instruments"] = {"eq": instruments[0]}

        # Cloud cover for optical missions
        if cloud_cover and self._is_optical_mission():
            min_cover, max_cover = cloud_cover
            if min_cover > 0 or max_cover < 100:
                query.query["eo:cloud_cover"] = {
                    "gte": min_cover,
                    "lte": max_cover,
                }

        # Mission-specific filters
        if self._mission == "ENVISAT":
            if "orbit_direction" in kwargs:
                query.query["sat:orbit_state"] = {"eq": kwargs["orbit_direction"]}
            if "acquisition_mode" in kwargs:
                query.query["sar:instrument_mode"] = {"eq": kwargs["acquisition_mode"]}

        if self._mission == "SMOS":
            if "processing_mode" in kwargs:
                query.query["smos:processing_mode"] = {"eq": kwargs["processing_mode"]}

        if self._mission in ["LANDSAT-5", "LANDSAT-7", "LANDSAT-8-ESA"]:
            if "path" in kwargs and "row" in kwargs:
                query.query["landsat:wrs_path"] = {"eq": kwargs["path"]}
                query.query["landsat:wrs_row"] = {"eq": kwargs["row"]}
            if "collection_category" in kwargs:
                query.query["landsat:collection_category"] = {
                    "eq": kwargs["collection_category"]
                }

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
        """Build Historical mission-specific OData filter conditions."""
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

        # Cloud cover for optical missions
        if cloud_cover and self._is_optical_mission():
            min_cover, max_cover = cloud_cover
            if min_cover > 0:
                filters.append(f"CloudCover ge {min_cover}")
            if max_cover < 100:
                filters.append(f"CloudCover le {max_cover}")

        # Mission-specific filters
        if self._mission == "ENVISAT":
            if "orbit_direction" in kwargs:
                filters.append(f"OrbitDirection eq '{kwargs['orbit_direction']}'")
            if "acquisition_mode" in kwargs:
                filters.append(f"AcquisitionMode eq '{kwargs['acquisition_mode']}'")

        if self._mission == "SMOS":
            if "processing_mode" in kwargs:
                filters.append(f"ProcessingMode eq '{kwargs['processing_mode']}'")

        if self._mission in ["LANDSAT-5", "LANDSAT-7", "LANDSAT-8-ESA"]:
            if "path" in kwargs:
                filters.append(f"WrsPath eq {kwargs['path']}")
            if "row" in kwargs:
                filters.append(f"WrsRow eq {kwargs['row']}")
            if "collection_category" in kwargs:
                filters.append(
                    f"CollectionCategory eq '{kwargs['collection_category']}'"
                )

        return filters

    def _is_optical_mission(self) -> bool:
        """Check if this is an optical mission that supports cloud cover filtering."""
        return self._mission in [
            "TERRAAQUA",
            "LANDSAT-5",
            "LANDSAT-7",
            "LANDSAT-8-ESA",
            "SUOMI-NPP",
        ]


class ENVISATHandler(HistoricalHandler):
    """Handler for ENVISAT mission data products."""

    def __init__(self, **kwargs):
        """Initialize ENVISAT handler."""
        super().__init__(mission="ENVISAT", **kwargs)


class SMOSHandler(HistoricalHandler):
    """Handler for SMOS mission data products."""

    def __init__(self, **kwargs):
        """Initialize SMOS handler."""
        super().__init__(mission="SMOS", **kwargs)


class TERRAAQUAHandler(HistoricalHandler):
    """Handler for TERRAAQUA (Terra and Aqua) mission data products."""

    def __init__(self, **kwargs):
        """Initialize TERRAAQUA handler."""
        super().__init__(mission="TERRAAQUA", **kwargs)


class SuomiNPPHandler(HistoricalHandler):
    """Handler for SUOMI-NPP mission data products."""

    def __init__(self, **kwargs):
        """Initialize SUOMI-NPP handler."""
        super().__init__(mission="SUOMI-NPP", **kwargs)


class HistoricalLandsatHandler(HistoricalHandler):
    """Handler for Historical Landsat mission data products."""

    def __init__(self, satellite: str = "LANDSAT-8-ESA", **kwargs):
        """Initialize Historical Landsat handler.

        Args:
            satellite: Landsat satellite (LANDSAT-5, LANDSAT-7, LANDSAT-8-ESA)
            **kwargs: Additional arguments passed to parent class
        """
        valid_satellites = ["LANDSAT-5", "LANDSAT-7", "LANDSAT-8-ESA"]
        if satellite.upper() not in valid_satellites:
            raise ValueError(
                f"Invalid Landsat satellite: {satellite}. Must be one of {valid_satellites}"
            )

        super().__init__(mission=satellite.upper(), **kwargs)
