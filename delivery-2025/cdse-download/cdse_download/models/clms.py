"""CLMS-specific data models for Copernicus Land Monitoring Service.

This module provides data models specifically designed for CLMS (Copernicus Land
Monitoring Service) products and metadata. It integrates with the existing CDSE
type system and extends the base models for CLMS-specific functionality.

CLMS provides land monitoring data organized into categories:
- Land Cover and Land Use Mapping
- Bio-geophysical Parameters
- High Resolution Snow & Ice (HR-S&I)

Product types include global, pan-European, and local datasets with various
spatial and temporal resolutions.
"""

from dataclasses import dataclass
from dataclasses import field
from enum import Enum
from typing import Any

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent


class CLMSDataCategory(Enum):
    """CLMS data categories."""

    LAND_COVER_LAND_USE = "land_cover_land_use"
    BIO_GEOPHYSICAL = "bio_geophysical"
    HIGH_RESOLUTION_SNOW_ICE = "high_resolution_snow_ice"
    IMAGERY_AND_REFERENCE = "imagery_and_reference"


class CLMSCoverageType(Enum):
    """CLMS coverage types."""

    GLOBAL = "global"
    PAN_EUROPEAN = "pan_european"
    LOCAL = "local"


class CLMSProductType(Enum):
    """CLMS product types."""

    # Land Cover and Land Use
    CORINE_LAND_COVER = "corine_land_cover"
    URBAN_ATLAS = "urban_atlas"
    COASTAL_ZONES = "coastal_zones"

    # Bio-geophysical Parameters
    VEGETATION_INDICES = "vegetation_indices"
    PHENOLOGY = "phenology"
    LEAF_AREA_INDEX = "leaf_area_index"
    FRACTION_VEGETATION_COVER = "fraction_vegetation_cover"
    SOIL_MOISTURE = "soil_moisture"
    TEMPERATURE = "temperature"
    WATER_BODIES = "water_bodies"

    # High Resolution Snow & Ice
    FRACTIONAL_SNOW_COVER = "fractional_snow_cover"  # FSC
    PERSISTENT_SNOW_AREA = "persistent_snow_area"  # PSA
    SNOW_WATER_EQUIVALENT = "snow_water_equivalent"  # SWS
    WATER_DEFICIT = "water_deficit"  # WDS
    GLOBAL_FRACTIONAL_SNOW_COVER = "global_fractional_snow_cover"  # GFSC
    RELATIVE_LAKE_ICE_EXTENT = "relative_lake_ice_extent"  # RLIE


class CLMSFrequency(Enum):
    """CLMS temporal frequency options."""

    DAILY = "daily"
    WEEKLY = "weekly"
    TEN_DAILY = "10_daily"
    MONTHLY = "monthly"
    SEASONAL = "seasonal"
    YEARLY = "yearly"
    ON_DEMAND = "on_demand"


class CLMSResolution(Enum):
    """CLMS spatial resolution options."""

    # Common resolutions in meters
    RES_10M = "10m"
    RES_20M = "20m"
    RES_100M = "100m"
    RES_300M = "300m"
    RES_1KM = "1km"
    RES_5KM = "5km"

    # Degree-based resolutions
    RES_0_01_DEG = "0.01deg"
    RES_0_1_DEG = "0.1deg"


@dataclass
class CLMSMetadata:
    """CLMS-specific metadata extending base product metadata.

    Contains metadata fields specific to CLMS products including
    data category, coverage type, resolution, and frequency.
    """

    data_category: CLMSDataCategory
    coverage_type: CLMSCoverageType
    product_type: CLMSProductType
    spatial_resolution: CLMSResolution
    frequency: CLMSFrequency
    version: str
    s3_path: str | None = None
    odata_link: str | None = None
    wms_endpoint: str | None = None
    doi: str | None = None
    keywords: list[str] = field(default_factory=list)
    variable_units: str | None = None
    measurement_type: str | None = None
    coordinate_reference_system: str = "EPSG:4326"

    def to_dict(self) -> dict[str, Any]:
        """Convert CLMS metadata to dictionary representation."""
        return {
            "data_category": self.data_category.value,
            "coverage_type": self.coverage_type.value,
            "product_type": self.product_type.value,
            "spatial_resolution": self.spatial_resolution.value,
            "frequency": self.frequency.value,
            "version": self.version,
            "s3_path": self.s3_path,
            "odata_link": self.odata_link,
            "wms_endpoint": self.wms_endpoint,
            "doi": self.doi,
            "keywords": self.keywords,
            "variable_units": self.variable_units,
            "measurement_type": self.measurement_type,
            "coordinate_reference_system": self.coordinate_reference_system,
        }


@dataclass
class CLMSProduct(CDSEProduct):
    """CLMS product extending the base CDSEProduct with CLMS-specific features.

    Represents a complete CLMS dataset with enhanced metadata and
    CLMS-specific functionality for land monitoring data.
    """

    clms_metadata: CLMSMetadata
    temporal_coverage: TemporalExtent | None = None
    spatial_coverage: BoundingBox | None = None

    def get_dataset_identifier(self) -> str:
        """Generate dataset identifier following CLMS naming convention."""
        parts = [
            self.clms_metadata.product_type.value,
            self.clms_metadata.coverage_type.value,
            self.clms_metadata.spatial_resolution.value,
            self.clms_metadata.frequency.value,
            self.clms_metadata.version,
        ]
        return "_".join(parts)

    def get_wms_asset(self) -> CDSEAsset | None:
        """Get WMS asset if available."""
        if self.clms_metadata.wms_endpoint:
            return CDSEAsset(
                href=self.clms_metadata.wms_endpoint,
                title=f"WMS - {self.title}",
                media_type="application/xml",
                roles=["wms", "visualization"],
            )
        return None

    def get_s3_asset(self) -> CDSEAsset | None:
        """Get S3 asset if available."""
        if self.clms_metadata.s3_path:
            return CDSEAsset(
                href=self.clms_metadata.s3_path,
                title=f"S3 Data - {self.title}",
                media_type="application/octet-stream",
                roles=["data", "download"],
            )
        return None

    def is_high_resolution_snow_ice(self) -> bool:
        """Check if product is a High Resolution Snow & Ice product."""
        return (
            self.clms_metadata.data_category
            == CLMSDataCategory.HIGH_RESOLUTION_SNOW_ICE
        )

    def is_global_coverage(self) -> bool:
        """Check if product has global coverage."""
        return self.clms_metadata.coverage_type == CLMSCoverageType.GLOBAL

    def to_dict(self) -> dict[str, Any]:
        """Convert CLMS product to dictionary representation."""
        base_dict = super().to_dict()
        base_dict.update(
            {
                "clms_metadata": self.clms_metadata.to_dict(),
                "temporal_coverage": self.temporal_coverage.to_dict()
                if self.temporal_coverage
                else None,
                "spatial_coverage": self.spatial_coverage.to_dict()
                if self.spatial_coverage
                else None,
                "dataset_identifier": self.get_dataset_identifier(),
            }
        )
        return base_dict


@dataclass
class CLMSSearchParameters:
    """Search parameters specific to CLMS products.

    Provides structured search capabilities for CLMS data including
    category-specific filters and temporal/spatial constraints.
    """

    data_categories: list[CLMSDataCategory] | None = None
    product_types: list[CLMSProductType] | None = None
    coverage_types: list[CLMSCoverageType] | None = None
    spatial_resolutions: list[CLMSResolution] | None = None
    frequencies: list[CLMSFrequency] | None = None
    versions: list[str] | None = None
    bbox: BoundingBox | None = None
    temporal_extent: TemporalExtent | None = None
    keywords: list[str] | None = None
    has_doi: bool | None = None
    has_wms: bool | None = None
    has_s3_access: bool | None = None
    online_only: bool = True

    def to_odata_filter_dict(self) -> dict[str, Any]:
        """Convert search parameters to OData filter dictionary."""
        filters = {}

        if self.data_categories:
            filters["data_category"] = [cat.value for cat in self.data_categories]

        if self.product_types:
            filters["product_type"] = [pt.value for pt in self.product_types]

        if self.coverage_types:
            filters["coverage_type"] = [ct.value for ct in self.coverage_types]

        if self.spatial_resolutions:
            filters["spatial_resolution"] = [
                sr.value for sr in self.spatial_resolutions
            ]

        if self.frequencies:
            filters["frequency"] = [freq.value for freq in self.frequencies]

        if self.versions:
            filters["version"] = self.versions

        if self.keywords:
            filters["keywords"] = self.keywords

        if self.has_doi is not None:
            filters["has_doi"] = self.has_doi

        if self.has_wms is not None:
            filters["has_wms"] = self.has_wms

        if self.has_s3_access is not None:
            filters["has_s3_access"] = self.has_s3_access

        if self.online_only:
            filters["online"] = True

        return filters

    def to_dict(self) -> dict[str, Any]:
        """Convert search parameters to dictionary representation."""
        result = {}

        if self.data_categories:
            result["data_categories"] = [cat.value for cat in self.data_categories]

        if self.product_types:
            result["product_types"] = [pt.value for pt in self.product_types]

        if self.coverage_types:
            result["coverage_types"] = [ct.value for ct in self.coverage_types]

        if self.spatial_resolutions:
            result["spatial_resolutions"] = [
                sr.value for sr in self.spatial_resolutions
            ]

        if self.frequencies:
            result["frequencies"] = [freq.value for freq in self.frequencies]

        if self.versions:
            result["versions"] = self.versions

        if self.bbox:
            result["bbox"] = self.bbox.to_dict()

        if self.temporal_extent:
            result["temporal_extent"] = self.temporal_extent.to_dict()

        if self.keywords:
            result["keywords"] = self.keywords

        if self.has_doi is not None:
            result["has_doi"] = self.has_doi

        if self.has_wms is not None:
            result["has_wms"] = self.has_wms

        if self.has_s3_access is not None:
            result["has_s3_access"] = self.has_s3_access

        result["online_only"] = self.online_only

        return result


@dataclass
class CLMSCollection:
    """CLMS collection representing a group of related CLMS products.

    Collections organize CLMS products by data category, coverage type,
    or thematic grouping with shared characteristics.
    """

    id: str
    title: str
    description: str
    data_category: CLMSDataCategory
    coverage_type: CLMSCoverageType
    product_types: list[CLMSProductType]
    spatial_extent: BoundingBox | None = None
    temporal_extent: TemporalExtent | None = None
    available_resolutions: list[CLMSResolution] = field(default_factory=list)
    available_frequencies: list[CLMSFrequency] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    license: str = "https://land.copernicus.eu/en/data-policy"
    provider: str = "Copernicus Land Monitoring Service"
    item_count: int | None = None

    def get_product_types_list(self) -> list[str]:
        """Get list of product type values."""
        return [pt.value for pt in self.product_types]

    def get_resolutions_list(self) -> list[str]:
        """Get list of available resolution values."""
        return [res.value for res in self.available_resolutions]

    def get_frequencies_list(self) -> list[str]:
        """Get list of available frequency values."""
        return [freq.value for freq in self.available_frequencies]

    def to_dict(self) -> dict[str, Any]:
        """Convert CLMS collection to dictionary representation."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "data_category": self.data_category.value,
            "coverage_type": self.coverage_type.value,
            "product_types": self.get_product_types_list(),
            "spatial_extent": self.spatial_extent.to_dict()
            if self.spatial_extent
            else None,
            "temporal_extent": self.temporal_extent.to_dict()
            if self.temporal_extent
            else None,
            "available_resolutions": self.get_resolutions_list(),
            "available_frequencies": self.get_frequencies_list(),
            "keywords": self.keywords,
            "license": self.license,
            "provider": self.provider,
            "item_count": self.item_count,
        }


# Convenience functions for creating common CLMS filters
def create_clms_land_cover_search(
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
    resolution: CLMSResolution | None = None,
) -> CLMSSearchParameters:
    """Create search parameters for CLMS land cover products.

    Args:
        bbox: Spatial bounding box
        temporal_extent: Temporal extent
        resolution: Spatial resolution

    Returns:
        CLMS search parameters for land cover products
    """
    return CLMSSearchParameters(
        data_categories=[CLMSDataCategory.LAND_COVER_LAND_USE],
        bbox=bbox,
        temporal_extent=temporal_extent,
        spatial_resolutions=[resolution] if resolution else None,
    )


def create_clms_vegetation_search(
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
    frequency: CLMSFrequency | None = None,
) -> CLMSSearchParameters:
    """Create search parameters for CLMS vegetation products.

    Args:
        bbox: Spatial bounding box
        temporal_extent: Temporal extent
        frequency: Temporal frequency

    Returns:
        CLMS search parameters for vegetation products
    """
    vegetation_types = [
        CLMSProductType.VEGETATION_INDICES,
        CLMSProductType.PHENOLOGY,
        CLMSProductType.LEAF_AREA_INDEX,
        CLMSProductType.FRACTION_VEGETATION_COVER,
    ]

    return CLMSSearchParameters(
        data_categories=[CLMSDataCategory.BIO_GEOPHYSICAL],
        product_types=vegetation_types,
        bbox=bbox,
        temporal_extent=temporal_extent,
        frequencies=[frequency] if frequency else None,
    )


def create_clms_snow_ice_search(
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
    product_type: CLMSProductType | None = None,
) -> CLMSSearchParameters:
    """Create search parameters for CLMS High Resolution Snow & Ice products.

    Args:
        bbox: Spatial bounding box
        temporal_extent: Temporal extent
        product_type: Specific snow/ice product type

    Returns:
        CLMS search parameters for snow & ice products
    """
    snow_ice_types = [
        CLMSProductType.FRACTIONAL_SNOW_COVER,
        CLMSProductType.PERSISTENT_SNOW_AREA,
        CLMSProductType.SNOW_WATER_EQUIVALENT,
        CLMSProductType.WATER_DEFICIT,
        CLMSProductType.GLOBAL_FRACTIONAL_SNOW_COVER,
        CLMSProductType.RELATIVE_LAKE_ICE_EXTENT,
    ]

    return CLMSSearchParameters(
        data_categories=[CLMSDataCategory.HIGH_RESOLUTION_SNOW_ICE],
        product_types=[product_type]
        if product_type and product_type in snow_ice_types
        else snow_ice_types,
        bbox=bbox,
        temporal_extent=temporal_extent,
    )
