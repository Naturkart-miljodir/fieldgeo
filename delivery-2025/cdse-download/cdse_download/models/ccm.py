"""CCM-specific data models for Copernicus Contributing Missions.

This module provides data models specifically designed for CCM (Copernicus Contributing
Missions) products and metadata. It integrates with the existing CDSE type system and
extends the base models for CCM-specific functionality.

CCM provides high-resolution Earth observation data from various commercial operators:
- VHR optical imagery (Very High Resolution)
- Urban Atlas collections for city planning
- SAR sea ice monitoring for polar regions
- High-resolution European coverages
- Contributing mission data from multiple satellite operators
"""

from dataclasses import dataclass
from dataclasses import field
from enum import Enum
from typing import Any

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent


class CCMDataCategory(Enum):
    """CCM data categories."""

    VHR_OPTICAL = "vhr_optical"
    HR_OPTICAL = "hr_optical"
    MR_OPTICAL = "mr_optical"
    URBAN_ATLAS = "urban_atlas"
    SAR_SEA_ICE = "sar_sea_ice"
    ELEVATION_MODEL = "elevation_model"


class CCMCoverageType(Enum):
    """CCM coverage types."""

    EUROPEAN = "european"
    GLOBAL = "global"
    REGIONAL = "regional"
    URBAN = "urban"
    POLAR = "polar"
    SUB_SAHARAN = "sub_saharan"


class CCMProductType(Enum):
    """CCM product types."""

    # VHR Optical Products
    VHR_IMAGE = "vhr_image"
    VHR_MULTISPECTRAL = "vhr_multispectral"
    VHR_PANCHROMATIC = "vhr_panchromatic"
    VHR_RGB = "vhr_rgb"
    VHR_RGBI = "vhr_rgbi"

    # HR Optical Products
    HR_IMAGE = "hr_image"
    HR_MULTISPECTRAL = "hr_multispectral"
    HR_RGB = "hr_rgb"

    # MR Optical Products
    MR_IMAGE = "mr_image"
    MR_MULTISPECTRAL = "mr_multispectral"

    # Urban Atlas Products
    URBAN_ATLAS = "urban_atlas"
    URBAN_VHR = "urban_vhr"

    # SAR Sea Ice Products
    SAR_SEA_ICE = "sar_sea_ice"
    ICE_MONITORING = "ice_monitoring"
    SAR_C_BAND = "sar_c_band"
    SAR_X_BAND = "sar_x_band"

    # DEM Products
    VHR_DEM = "vhr_dem"
    DTM = "dtm"
    DSM = "dsm"


class CCMProcessingLevel(Enum):
    """CCM processing levels."""

    L1C = "L1C"
    L2A = "L2A"
    L3 = "L3"
    ORTHO = "ORTHO"
    CALIBRATED = "CALIBRATED"
    ANALYSIS_READY = "ANALYSIS_READY"
    GRD = "GRD"
    SLC = "SLC"
    PROCESSED = "PROCESSED"
    DTM = "DTM"
    DSM = "DSM"


class CCMPlatform(Enum):
    """CCM satellite platforms."""

    # Commercial Optical Satellites
    WORLDVIEW_2 = "WORLDVIEW-2"
    WORLDVIEW_3 = "WORLDVIEW-3"
    WORLDVIEW_4 = "WORLDVIEW-4"
    QUICKBIRD = "QUICKBIRD"
    GEOEYE_1 = "GEOEYE-1"
    IKONOS = "IKONOS"
    PLEIADES_1A = "PLEIADES-1A"
    PLEIADES_1B = "PLEIADES-1B"
    SPOT_6 = "SPOT-6"
    SPOT_7 = "SPOT-7"
    KOMPSAT_2 = "KOMPSAT-2"
    KOMPSAT_3 = "KOMPSAT-3"
    KOMPSAT_3A = "KOMPSAT-3A"
    TRIPLESAT = "TRIPLESAT"
    SKYSAT = "SKYSAT"
    SUPERVIEW_1 = "SUPERVIEW-1"

    # SAR Satellites
    RADARSAT_2 = "RADARSAT-2"
    COSMO_SKYMED_1 = "COSMO-SKYMED-1"
    COSMO_SKYMED_2 = "COSMO-SKYMED-2"
    COSMO_SKYMED_3 = "COSMO-SKYMED-3"
    COSMO_SKYMED_4 = "COSMO-SKYMED-4"
    TERRASAR_X = "TERRASAR-X"
    TANDEM_X = "TANDEM-X"
    PAZ = "PAZ"
    ICEYE_X2 = "ICEYE-X2"
    ICEYE_X4 = "ICEYE-X4"
    ICEYE_X5 = "ICEYE-X5"


class CCMInstrument(Enum):
    """CCM instrument types."""

    # Optical Instruments
    WV110 = "WV110"  # WorldView instruments
    MS = "MS"  # Multispectral
    PAN = "PAN"  # Panchromatic
    CAVIS = "CAVIS"  # QuickBird
    GEOEYE = "GeoEye"  # GeoEye-1
    OSA = "OSA"  # IKONOS
    HIRI = "HiRI"  # Pleiades
    HRVIR = "HRVIR"  # SPOT
    MSC = "MSC"  # KOMPSAT
    APOLLO = "APOLLO"  # TripleSat
    MSI = "MSI"  # Generic multispectral

    # SAR Instruments
    SAR_C = "SAR-C"  # C-band SAR
    SAR_X = "SAR-X"  # X-band SAR
    COSMO = "COSMO"  # COSMO-SkyMed
    TSX = "TSX"  # TerraSAR-X
    ICEYE_SAR = "ICEYE-SAR"  # ICEYE


@dataclass
class CCMMetadata:
    """Extended metadata for CCM products."""

    data_category: CCMDataCategory
    coverage_type: CCMCoverageType
    product_type: CCMProductType
    processing_level: CCMProcessingLevel
    platform: CCMPlatform
    instrument: CCMInstrument
    spatial_resolution: float  # in meters
    temporal_resolution: str | None = None
    spectral_bands: list[str] = field(default_factory=list)
    acquisition_parameters: dict[str, Any] = field(default_factory=dict)
    quality_indicators: dict[str, Any] = field(default_factory=dict)


@dataclass
class VHRImageProduct(CDSEProduct):
    """Very High Resolution image product."""

    ccm_metadata: CCMMetadata | None = None
    spatial_resolution: float | None = None  # in meters
    off_nadir_angle: float | None = None  # in degrees
    sun_elevation: float | None = None  # in degrees
    sun_azimuth: float | None = None  # in degrees
    target_azimuth: float | None = None  # in degrees
    cloud_cover_percentage: float | None = None
    snow_cover_percentage: float | None = None
    spectral_bands: list[str] = field(default_factory=list)

    def __post_init__(self):
        """Post-initialization validation and setup."""
        # Set default CCM metadata if not provided
        if self.ccm_metadata is None:
            self.ccm_metadata = CCMMetadata(
                data_category=CCMDataCategory.VHR_OPTICAL,
                coverage_type=CCMCoverageType.EUROPEAN,
                product_type=CCMProductType.VHR_IMAGE,
                processing_level=CCMProcessingLevel.L2A,
                platform=CCMPlatform.WORLDVIEW_2,
                instrument=CCMInstrument.WV110,
                spatial_resolution=self.spatial_resolution or 2.0,
            )


@dataclass
class UrbanAtlasProduct(CDSEProduct):
    """Urban Atlas product for city planning."""

    ccm_metadata: CCMMetadata | None = None
    urban_zones_count: int | None = None
    cities_covered: list[str] = field(default_factory=list)
    spatial_resolution: float | None = None
    land_cover_classes: list[str] = field(default_factory=list)

    def __post_init__(self):
        """Post-initialization validation and setup."""
        if self.ccm_metadata is None:
            self.ccm_metadata = CCMMetadata(
                data_category=CCMDataCategory.URBAN_ATLAS,
                coverage_type=CCMCoverageType.URBAN,
                product_type=CCMProductType.URBAN_ATLAS,
                processing_level=CCMProcessingLevel.L3,
                platform=CCMPlatform.WORLDVIEW_2,
                instrument=CCMInstrument.WV110,
                spatial_resolution=self.spatial_resolution or 2.0,
            )


@dataclass
class SARSeaIceProduct(CDSEProduct):
    """SAR Sea Ice monitoring product."""

    ccm_metadata: CCMMetadata | None = None
    monitoring_region: str | None = None  # Arctic, Antarctic, Baltic, etc.
    ice_concentration: float | None = None  # percentage
    ice_type: str | None = None  # first year, multi-year, etc.
    sar_band: str | None = None  # C-band, X-band
    polarization: str | None = None  # HH, HV, VV, VH
    incidence_angle: float | None = None  # in degrees
    spatial_resolution: float | None = None  # in meters

    def __post_init__(self):
        """Post-initialization validation and setup."""
        if self.ccm_metadata is None:
            self.ccm_metadata = CCMMetadata(
                data_category=CCMDataCategory.SAR_SEA_ICE,
                coverage_type=CCMCoverageType.POLAR,
                product_type=CCMProductType.SAR_SEA_ICE,
                processing_level=CCMProcessingLevel.L2A,
                platform=CCMPlatform.RADARSAT_2,
                instrument=CCMInstrument.SAR_C,
                spatial_resolution=self.spatial_resolution or 100.0,
            )


@dataclass
class CCMSearchParams:
    """Search parameters specific to CCM collections."""

    collection_id: str
    bbox: BoundingBox | None = None
    temporal_extent: TemporalExtent | None = None
    data_category: CCMDataCategory | None = None
    coverage_type: CCMCoverageType | None = None
    product_types: list[CCMProductType] | None = None
    processing_levels: list[CCMProcessingLevel] | None = None
    platforms: list[CCMPlatform] | None = None
    instruments: list[CCMInstrument] | None = None
    min_spatial_resolution: float | None = None  # in meters
    max_spatial_resolution: float | None = None  # in meters
    max_cloud_cover: float | None = None  # percentage
    max_snow_cover: float | None = None  # percentage
    monitoring_region: str | None = None  # for SAR sea ice
    urban_zones: list[str] | None = None  # for Urban Atlas
    limit: int | None = None

    def to_search_kwargs(self) -> dict[str, Any]:
        """Convert to keyword arguments for collection handler search."""
        kwargs = {}

        if self.bbox:
            kwargs["bbox"] = self.bbox
        if self.temporal_extent:
            kwargs["temporal_extent"] = self.temporal_extent
        if self.product_types:
            kwargs["product_types"] = [pt.value for pt in self.product_types]
        if self.processing_levels:
            kwargs["processing_levels"] = [pl.value for pl in self.processing_levels]
        if self.platforms:
            kwargs["platforms"] = [p.value for p in self.platforms]
        if self.instruments:
            kwargs["instruments"] = [i.value for i in self.instruments]
        if self.max_cloud_cover is not None:
            kwargs["cloud_cover"] = (0.0, self.max_cloud_cover)
        if self.limit:
            kwargs["limit"] = self.limit

        # CCM-specific filters
        if self.min_spatial_resolution or self.max_spatial_resolution:
            if self.max_spatial_resolution:
                kwargs["resolution"] = self.max_spatial_resolution
        if self.monitoring_region:
            kwargs["monitoring_region"] = self.monitoring_region
        if self.urban_zones:
            kwargs["urban_zones"] = self.urban_zones
        if self.coverage_type:
            kwargs["coverage_type"] = self.coverage_type.value

        return kwargs


def create_ccm_product_from_stac(stac_item: Any, collection_id: str) -> CDSEProduct:
    """Create CCM product from STAC item.

    Args:
        stac_item: STAC item object
        collection_id: CCM collection identifier

    Returns:
        Appropriate CCM product instance
    """
    # Determine product type based on collection ID
    if collection_id.startswith("VHR_IMAGE"):
        return VHRImageProduct.from_stac_item(stac_item)
    if "Urban_Atlas" in collection_id or "DAP_MG2b" in collection_id:
        return UrbanAtlasProduct.from_stac_item(stac_item)
    if collection_id == "SAR_SEA_ICE" or "DWH_MG1" in collection_id:
        return SARSeaIceProduct.from_stac_item(stac_item)
    # Fall back to generic CCM product
    return CDSEProduct.from_stac_item(stac_item)


def get_ccm_collection_info(collection_id: str) -> dict[str, Any]:
    """Get information about a CCM collection.

    Args:
        collection_id: CCM collection identifier

    Returns:
        Dictionary with collection information
    """
    info = {
        "collection_id": collection_id,
        "mission": "CCM",
        "data_provider": "Copernicus Contributing Missions",
    }

    if collection_id.startswith("VHR_IMAGE"):
        info.update(
            {
                "data_category": "VHR Optical",
                "spatial_resolution": "0.5-4m",
                "coverage": "European",
                "temporal_coverage": collection_id.split("_")[-1],
                "spectral_bands": ["RGB", "NIR", "Panchromatic"],
            }
        )
    elif "Urban_Atlas" in collection_id:
        info.update(
            {
                "data_category": "Urban Atlas",
                "spatial_resolution": "2-4m",
                "coverage": "318 large urban zones",
                "purpose": "City planning and urban monitoring",
            }
        )
    elif collection_id == "SAR_SEA_ICE":
        info.update(
            {
                "data_category": "SAR Sea Ice",
                "spatial_resolution": "10-100m",
                "coverage": "Arctic, Antarctic, Baltic",
                "sensors": ["RADARSAT-2", "COSMO-SkyMed", "TerraSAR-X", "PAZ", "ICEYE"],
            }
        )
    elif "HR_IMAGE" in collection_id:
        info.update(
            {
                "data_category": "HR Optical",
                "spatial_resolution": "5-20m",
                "coverage": "European/Regional",
            }
        )
    elif "MR_IMAGE" in collection_id:
        info.update(
            {
                "data_category": "MR Optical",
                "spatial_resolution": "10-50m",
                "coverage": "European/Regional",
            }
        )
    elif "DEM" in collection_id:
        info.update(
            {
                "data_category": "Digital Elevation Model",
                "spatial_resolution": "10-30m",
                "coverage": "European",
            }
        )

    return info
