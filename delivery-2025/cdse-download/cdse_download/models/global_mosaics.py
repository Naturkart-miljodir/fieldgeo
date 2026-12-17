"""GLOBAL-MOSAICS-specific data models for Sentinel Global Mosaics products.

This module provides data models specifically designed for GLOBAL-MOSAICS data products
and metadata. It integrates with the existing CDSE type system and extends the base
models for GLOBAL-MOSAICS-specific functionality.

GLOBAL-MOSAICS provides analysis-ready mosaic datasets:
- Sentinel-1: Monthly terrain-corrected backscatter mosaics
- Sentinel-2: Quarterly cloudless optical mosaics
"""

from dataclasses import dataclass
from dataclasses import field
from enum import Enum
from typing import Any

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent


class GlobalMosaicsMission(Enum):
    """GLOBAL-MOSAICS mission types."""

    SENTINEL_1 = "sentinel-1"
    SENTINEL_2 = "sentinel-2"
    MULTISENSOR = "multisensor"


class GlobalMosaicsTemporalFrequency(Enum):
    """GLOBAL-MOSAICS temporal frequencies."""

    MONTHLY = "monthly"
    QUARTERLY = "quarterly"
    SEASONAL = "seasonal"


class GlobalMosaicsProductType(Enum):
    """GLOBAL-MOSAICS product types."""

    # Sentinel-1 products
    S1_MOSAICS = "S1_MOSAICS"
    S1_BACKSCATTER = "S1_BACKSCATTER"
    S1_IW_MOSAICS = "S1_IW_MOSAICS"
    S1_DH_MOSAICS = "S1_DH_MOSAICS"
    BACKSCATTER_MOSAICS = "BACKSCATTER_MOSAICS"
    SAR_MOSAICS = "SAR_MOSAICS"
    MONTHLY_MOSAICS = "MONTHLY_MOSAICS"

    # Sentinel-2 products
    S2_MOSAICS = "S2_MOSAICS"
    S2_CLOUDLESS = "S2_CLOUDLESS"
    CLOUDLESS_MOSAICS = "CLOUDLESS_MOSAICS"
    OPTICAL_MOSAICS = "OPTICAL_MOSAICS"
    QUARTERLY_MOSAICS = "QUARTERLY_MOSAICS"

    # Generic products
    GLOBAL_MOSAICS = "GLOBAL_MOSAICS"
    MOSAICS = "MOSAICS"


class GlobalMosaicsProcessingLevel(Enum):
    """GLOBAL-MOSAICS processing levels."""

    LEVEL3 = "LEVEL3"  # Analysis Ready Data (ARD) mosaics
    L3 = "L3"  # Short form


class GlobalMosaicsMosaicType(Enum):
    """GLOBAL-MOSAICS mosaic types."""

    # Sentinel-1 types
    IW = "iw"  # Interferometric Wide swath
    DH = "dh"  # Dual polarization HH/HV
    BACKSCATTER = "backscatter"  # Generic backscatter

    # Sentinel-2 types
    CLOUDLESS = "cloudless"  # Cloudless optical
    QUARTERLY = "quarterly"  # Quarterly composite
    OPTICAL = "optical"  # Optical composite

    # Generic types
    MONTHLY = "monthly"  # Monthly composite
    TERRAIN_CORRECTED = "terrain_corrected"  # Terrain corrected


class GlobalMosaicsBand(Enum):
    """GLOBAL-MOSAICS band types."""

    # Sentinel-1 bands (polarizations)
    VV = "VV"  # Vertical-Vertical polarization
    VH = "VH"  # Vertical-Horizontal polarization
    HH = "HH"  # Horizontal-Horizontal polarization
    HV = "HV"  # Horizontal-Vertical polarization
    SIGMA0 = "sigma0"  # Backscatter coefficient

    # Sentinel-2 bands
    B02 = "B02"  # Blue (10m)
    B03 = "B03"  # Green (10m)
    B04 = "B04"  # Red (10m)
    B08 = "B08"  # NIR (10m)
    OBSERVATIONS = "observations"  # Observation count


class GlobalMosaicsResolution(Enum):
    """GLOBAL-MOSAICS spatial resolution options."""

    RES_10M = "10m"  # Sentinel-2 native resolution
    RES_20M = "20m"  # Sentinel-1 native resolution
    RES_100M = "100m"  # Resampled lower resolution


class GlobalMosaicsCoordinateSystem(Enum):
    """GLOBAL-MOSAICS coordinate reference systems."""

    EPSG_4326 = "EPSG:4326"  # WGS84 Geographic (global standard)
    EPSG_3857 = "EPSG:3857"  # Web Mercator (for web mapping)
    UTM = "UTM"  # Various UTM zones


class GlobalMosaicsDataFormat(Enum):
    """GLOBAL-MOSAICS data formats."""

    COG = "COG"  # Cloud Optimized GeoTIFF (primary)
    GEOTIFF = "GeoTIFF"  # Standard GeoTIFF
    TIFF = "TIFF"  # Generic TIFF


@dataclass
class GlobalMosaicsMetadata:
    """GLOBAL-MOSAICS-specific metadata extending base product metadata.

    Contains metadata fields specific to GLOBAL-MOSAICS products including
    mission, temporal frequency, mosaic type, and processing details.
    """

    mission: GlobalMosaicsMission
    temporal_frequency: GlobalMosaicsTemporalFrequency
    product_type: GlobalMosaicsProductType
    processing_level: GlobalMosaicsProcessingLevel
    mosaic_type: GlobalMosaicsMosaicType
    spatial_resolution: GlobalMosaicsResolution
    coordinate_system: GlobalMosaicsCoordinateSystem
    data_format: GlobalMosaicsDataFormat
    version: str
    bands: list[GlobalMosaicsBand] = field(default_factory=list)
    platform: str = "MULTISENSOR"
    instrument: str = "MULTISENSOR"
    s3_path: str | None = None
    odata_link: str | None = None
    wms_endpoint: str | None = None
    processing_algorithm: str | None = None
    observation_count: int | None = None
    cloud_coverage_threshold: float | None = None
    terrain_correction_applied: bool = True
    keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert GLOBAL-MOSAICS metadata to dictionary representation."""
        return {
            "mission": self.mission.value,
            "temporal_frequency": self.temporal_frequency.value,
            "product_type": self.product_type.value,
            "processing_level": self.processing_level.value,
            "mosaic_type": self.mosaic_type.value,
            "spatial_resolution": self.spatial_resolution.value,
            "coordinate_system": self.coordinate_system.value,
            "data_format": self.data_format.value,
            "version": self.version,
            "bands": [band.value for band in self.bands],
            "platform": self.platform,
            "instrument": self.instrument,
            "s3_path": self.s3_path,
            "odata_link": self.odata_link,
            "wms_endpoint": self.wms_endpoint,
            "processing_algorithm": self.processing_algorithm,
            "observation_count": self.observation_count,
            "cloud_coverage_threshold": self.cloud_coverage_threshold,
            "terrain_correction_applied": self.terrain_correction_applied,
            "keywords": self.keywords,
        }


@dataclass
class GlobalMosaicsProduct(CDSEProduct):
    """GLOBAL-MOSAICS product extending the base CDSEProduct with GLOBAL-MOSAICS-specific features.

    Represents a complete GLOBAL-MOSAICS dataset with enhanced metadata and
    GLOBAL-MOSAICS-specific functionality for mosaic data products.
    """

    global_mosaics_metadata: GlobalMosaicsMetadata
    temporal_coverage: TemporalExtent | None = None
    spatial_coverage: BoundingBox | None = None

    def get_dataset_identifier(self) -> str:
        """Generate dataset identifier following GLOBAL-MOSAICS naming convention."""
        parts = [
            self.global_mosaics_metadata.mission.value,
            self.global_mosaics_metadata.product_type.value,
            self.global_mosaics_metadata.temporal_frequency.value,
            self.global_mosaics_metadata.spatial_resolution.value,
            self.global_mosaics_metadata.version,
        ]
        return "_".join(parts)

    def get_wms_asset(self) -> CDSEAsset | None:
        """Get WMS asset if available."""
        if self.global_mosaics_metadata.wms_endpoint:
            return CDSEAsset(
                href=self.global_mosaics_metadata.wms_endpoint,
                title=f"WMS - {self.title}",
                media_type="application/xml",
                roles=["wms", "visualization"],
            )
        return None

    def get_s3_asset(self) -> CDSEAsset | None:
        """Get S3 asset if available."""
        if self.global_mosaics_metadata.s3_path:
            return CDSEAsset(
                href=self.global_mosaics_metadata.s3_path,
                title=f"S3 Data - {self.title}",
                media_type="application/octet-stream",
                roles=["data", "download"],
            )
        return None

    def get_bands_count(self) -> int:
        """Get number of bands in the mosaic product."""
        return len(self.global_mosaics_metadata.bands)

    def has_band(self, band: GlobalMosaicsBand) -> bool:
        """Check if product contains a specific band."""
        return band in self.global_mosaics_metadata.bands

    def is_sentinel_1_product(self) -> bool:
        """Check if product is from Sentinel-1 mission."""
        return self.global_mosaics_metadata.mission == GlobalMosaicsMission.SENTINEL_1

    def is_sentinel_2_product(self) -> bool:
        """Check if product is from Sentinel-2 mission."""
        return self.global_mosaics_metadata.mission == GlobalMosaicsMission.SENTINEL_2

    def is_monthly_mosaic(self) -> bool:
        """Check if product is a monthly mosaic."""
        return (
            self.global_mosaics_metadata.temporal_frequency
            == GlobalMosaicsTemporalFrequency.MONTHLY
        )

    def is_quarterly_mosaic(self) -> bool:
        """Check if product is a quarterly mosaic."""
        return (
            self.global_mosaics_metadata.temporal_frequency
            == GlobalMosaicsTemporalFrequency.QUARTERLY
        )

    def is_cloudless_product(self) -> bool:
        """Check if product is a cloudless mosaic."""
        return (
            self.global_mosaics_metadata.mosaic_type
            == GlobalMosaicsMosaicType.CLOUDLESS
        )

    def is_backscatter_product(self) -> bool:
        """Check if product is a backscatter mosaic."""
        return self.global_mosaics_metadata.mosaic_type in [
            GlobalMosaicsMosaicType.BACKSCATTER,
            GlobalMosaicsMosaicType.IW,
            GlobalMosaicsMosaicType.DH,
        ]

    def get_native_resolution_meters(self) -> int:
        """Get native spatial resolution in meters."""
        if (
            self.global_mosaics_metadata.spatial_resolution
            == GlobalMosaicsResolution.RES_10M
        ):
            return 10
        if (
            self.global_mosaics_metadata.spatial_resolution
            == GlobalMosaicsResolution.RES_20M
        ):
            return 20
        if (
            self.global_mosaics_metadata.spatial_resolution
            == GlobalMosaicsResolution.RES_100M
        ):
            return 100
        return 20  # Default

    def to_dict(self) -> dict[str, Any]:
        """Convert GLOBAL-MOSAICS product to dictionary representation."""
        base_dict = super().to_dict()
        base_dict.update(
            {
                "global_mosaics_metadata": self.global_mosaics_metadata.to_dict(),
                "temporal_coverage": self.temporal_coverage.to_dict()
                if self.temporal_coverage
                else None,
                "spatial_coverage": self.spatial_coverage.to_dict()
                if self.spatial_coverage
                else None,
                "dataset_identifier": self.get_dataset_identifier(),
                "bands_count": self.get_bands_count(),
                "native_resolution_meters": self.get_native_resolution_meters(),
            }
        )
        return base_dict


@dataclass
class GlobalMosaicsSearchParameters:
    """Search parameters specific to GLOBAL-MOSAICS products.

    Provides structured search capabilities for GLOBAL-MOSAICS data including
    mission, temporal frequency, mosaic type, and band filters.
    """

    missions: list[GlobalMosaicsMission] | None = None
    temporal_frequencies: list[GlobalMosaicsTemporalFrequency] | None = None
    product_types: list[GlobalMosaicsProductType] | None = None
    processing_levels: list[GlobalMosaicsProcessingLevel] | None = None
    mosaic_types: list[GlobalMosaicsMosaicType] | None = None
    bands: list[GlobalMosaicsBand] | None = None
    resolutions: list[GlobalMosaicsResolution] | None = None
    coordinate_systems: list[GlobalMosaicsCoordinateSystem] | None = None
    data_formats: list[GlobalMosaicsDataFormat] | None = None
    versions: list[str] | None = None
    bbox: BoundingBox | None = None
    temporal_extent: TemporalExtent | None = None
    keywords: list[str] | None = None
    min_observation_count: int | None = None
    max_cloud_coverage: float | None = None
    terrain_correction_required: bool | None = None
    online_only: bool = True

    def to_odata_filter_dict(self) -> dict[str, Any]:
        """Convert search parameters to OData filter dictionary."""
        filters = {}

        if self.missions:
            filters["mission"] = [mission.value for mission in self.missions]

        if self.temporal_frequencies:
            filters["temporal_frequency"] = [
                freq.value for freq in self.temporal_frequencies
            ]

        if self.product_types:
            filters["product_type"] = [pt.value for pt in self.product_types]

        if self.processing_levels:
            filters["processing_level"] = [
                level.value for level in self.processing_levels
            ]

        if self.mosaic_types:
            filters["mosaic_type"] = [mtype.value for mtype in self.mosaic_types]

        if self.bands:
            filters["bands"] = [band.value for band in self.bands]

        if self.resolutions:
            filters["spatial_resolution"] = [res.value for res in self.resolutions]

        if self.coordinate_systems:
            filters["coordinate_system"] = [
                crs.value for crs in self.coordinate_systems
            ]

        if self.data_formats:
            filters["data_format"] = [fmt.value for fmt in self.data_formats]

        if self.versions:
            filters["version"] = self.versions

        if self.keywords:
            filters["keywords"] = self.keywords

        if self.min_observation_count is not None:
            filters["min_observation_count"] = self.min_observation_count

        if self.max_cloud_coverage is not None:
            filters["max_cloud_coverage"] = self.max_cloud_coverage

        if self.terrain_correction_required is not None:
            filters["terrain_correction_required"] = self.terrain_correction_required

        if self.online_only:
            filters["online"] = True

        return filters

    def to_dict(self) -> dict[str, Any]:
        """Convert search parameters to dictionary representation."""
        result = {}

        if self.missions:
            result["missions"] = [mission.value for mission in self.missions]

        if self.temporal_frequencies:
            result["temporal_frequencies"] = [
                freq.value for freq in self.temporal_frequencies
            ]

        if self.product_types:
            result["product_types"] = [pt.value for pt in self.product_types]

        if self.processing_levels:
            result["processing_levels"] = [
                level.value for level in self.processing_levels
            ]

        if self.mosaic_types:
            result["mosaic_types"] = [mtype.value for mtype in self.mosaic_types]

        if self.bands:
            result["bands"] = [band.value for band in self.bands]

        if self.resolutions:
            result["resolutions"] = [res.value for res in self.resolutions]

        if self.coordinate_systems:
            result["coordinate_systems"] = [
                crs.value for crs in self.coordinate_systems
            ]

        if self.data_formats:
            result["data_formats"] = [fmt.value for fmt in self.data_formats]

        if self.versions:
            result["versions"] = self.versions

        if self.bbox:
            result["bbox"] = self.bbox.to_dict()

        if self.temporal_extent:
            result["temporal_extent"] = self.temporal_extent.to_dict()

        if self.keywords:
            result["keywords"] = self.keywords

        if self.min_observation_count is not None:
            result["min_observation_count"] = self.min_observation_count

        if self.max_cloud_coverage is not None:
            result["max_cloud_coverage"] = self.max_cloud_coverage

        if self.terrain_correction_required is not None:
            result["terrain_correction_required"] = self.terrain_correction_required

        result["online_only"] = self.online_only

        return result


@dataclass
class GlobalMosaicsCollection:
    """GLOBAL-MOSAICS collection representing a group of related GLOBAL-MOSAICS products.

    Collections organize GLOBAL-MOSAICS products by mission, temporal frequency,
    or thematic grouping with shared characteristics.
    """

    id: str
    title: str
    description: str
    mission: GlobalMosaicsMission
    temporal_frequency: GlobalMosaicsTemporalFrequency
    product_types: list[GlobalMosaicsProductType]
    spatial_extent: BoundingBox | None = None
    temporal_extent: TemporalExtent | None = None
    available_resolutions: list[GlobalMosaicsResolution] = field(default_factory=list)
    available_bands: list[GlobalMosaicsBand] = field(default_factory=list)
    available_mosaic_types: list[GlobalMosaicsMosaicType] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    license: str = "https://dataspace.copernicus.eu/terms-and-conditions"
    provider: str = "Copernicus Data Space Ecosystem"
    item_count: int | None = None
    total_size_gb: float | None = None
    update_frequency: str | None = None

    def get_product_types_list(self) -> list[str]:
        """Get list of product type values."""
        return [pt.value for pt in self.product_types]

    def get_resolutions_list(self) -> list[str]:
        """Get list of available resolution values."""
        return [res.value for res in self.available_resolutions]

    def get_bands_list(self) -> list[str]:
        """Get list of available band values."""
        return [band.value for band in self.available_bands]

    def get_mosaic_types_list(self) -> list[str]:
        """Get list of available mosaic type values."""
        return [mtype.value for mtype in self.available_mosaic_types]

    def get_bands_description(self) -> dict[str, str]:
        """Get descriptions for available bands."""
        descriptions = {
            # Sentinel-1 bands
            "VV": "Vertical-Vertical polarization backscatter",
            "VH": "Vertical-Horizontal polarization backscatter",
            "HH": "Horizontal-Horizontal polarization backscatter",
            "HV": "Horizontal-Vertical polarization backscatter",
            "sigma0": "Backscatter coefficient (normalized radar cross-section)",
            # Sentinel-2 bands
            "B02": "Blue band (490nm, 10m resolution)",
            "B03": "Green band (560nm, 10m resolution)",
            "B04": "Red band (665nm, 10m resolution)",
            "B08": "Near Infrared band (842nm, 10m resolution)",
            "observations": "Number of observations used in the mosaic",
        }
        return {
            band.value: descriptions.get(band.value, f"{band.value} band")
            for band in self.available_bands
        }

    def to_dict(self) -> dict[str, Any]:
        """Convert GLOBAL-MOSAICS collection to dictionary representation."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "mission": self.mission.value,
            "temporal_frequency": self.temporal_frequency.value,
            "product_types": self.get_product_types_list(),
            "spatial_extent": self.spatial_extent.to_dict()
            if self.spatial_extent
            else None,
            "temporal_extent": self.temporal_extent.to_dict()
            if self.temporal_extent
            else None,
            "available_resolutions": self.get_resolutions_list(),
            "available_bands": self.get_bands_list(),
            "available_mosaic_types": self.get_mosaic_types_list(),
            "bands_descriptions": self.get_bands_description(),
            "keywords": self.keywords,
            "license": self.license,
            "provider": self.provider,
            "item_count": self.item_count,
            "total_size_gb": self.total_size_gb,
            "update_frequency": self.update_frequency,
        }


# Convenience functions for creating common GLOBAL-MOSAICS filters
def create_sentinel_1_monthly_search(
    mosaic_types: list[GlobalMosaicsMosaicType] | None = None,
    bands: list[GlobalMosaicsBand] | None = None,
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
) -> GlobalMosaicsSearchParameters:
    """Create search parameters for Sentinel-1 monthly mosaics.

    Args:
        mosaic_types: List of mosaic types (IW, DH)
        bands: List of bands (VV, VH, HH, HV)
        bbox: Spatial bounding box
        temporal_extent: Temporal extent

    Returns:
        GLOBAL-MOSAICS search parameters for Sentinel-1 monthly mosaics
    """
    return GlobalMosaicsSearchParameters(
        missions=[GlobalMosaicsMission.SENTINEL_1],
        temporal_frequencies=[GlobalMosaicsTemporalFrequency.MONTHLY],
        mosaic_types=mosaic_types,
        bands=bands,
        bbox=bbox,
        temporal_extent=temporal_extent,
    )


def create_sentinel_2_quarterly_search(
    bands: list[GlobalMosaicsBand] | None = None,
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
) -> GlobalMosaicsSearchParameters:
    """Create search parameters for Sentinel-2 quarterly cloudless mosaics.

    Args:
        bands: List of bands (B02, B03, B04, B08, observations)
        bbox: Spatial bounding box
        temporal_extent: Temporal extent

    Returns:
        GLOBAL-MOSAICS search parameters for Sentinel-2 quarterly mosaics
    """
    return GlobalMosaicsSearchParameters(
        missions=[GlobalMosaicsMission.SENTINEL_2],
        temporal_frequencies=[GlobalMosaicsTemporalFrequency.QUARTERLY],
        mosaic_types=[GlobalMosaicsMosaicType.CLOUDLESS],
        bands=bands,
        bbox=bbox,
        temporal_extent=temporal_extent,
    )


def create_backscatter_mosaics_search(
    bands: list[GlobalMosaicsBand] | None = None,
    mosaic_types: list[GlobalMosaicsMosaicType] | None = None,
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
) -> GlobalMosaicsSearchParameters:
    """Create search parameters for backscatter mosaics.

    Args:
        bands: List of polarization bands
        mosaic_types: List of mosaic types
        bbox: Spatial bounding box
        temporal_extent: Temporal extent

    Returns:
        GLOBAL-MOSAICS search parameters for backscatter products
    """
    return GlobalMosaicsSearchParameters(
        missions=[GlobalMosaicsMission.SENTINEL_1],
        product_types=[GlobalMosaicsProductType.BACKSCATTER_MOSAICS],
        mosaic_types=mosaic_types,
        bands=bands,
        bbox=bbox,
        temporal_extent=temporal_extent,
    )


def create_cloudless_mosaics_search(
    bands: list[GlobalMosaicsBand] | None = None,
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
) -> GlobalMosaicsSearchParameters:
    """Create search parameters for cloudless optical mosaics.

    Args:
        bands: List of optical bands
        bbox: Spatial bounding box
        temporal_extent: Temporal extent

    Returns:
        GLOBAL-MOSAICS search parameters for cloudless products
    """
    return GlobalMosaicsSearchParameters(
        missions=[GlobalMosaicsMission.SENTINEL_2],
        product_types=[GlobalMosaicsProductType.CLOUDLESS_MOSAICS],
        mosaic_types=[GlobalMosaicsMosaicType.CLOUDLESS],
        bands=bands,
        bbox=bbox,
        temporal_extent=temporal_extent,
    )
