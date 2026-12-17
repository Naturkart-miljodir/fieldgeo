"""S2GLC-specific data models for Sentinel-2 Global Land Cover products.

This module provides data models specifically designed for S2GLC (Sentinel-2 Global
Land Cover) products and metadata. It integrates with the existing CDSE type system
and extends the base models for S2GLC-specific functionality.

S2GLC provides high-resolution land cover classification maps derived from Sentinel-2
multispectral imagery with 10m spatial resolution and 13 land cover classes.
The dataset includes:
- Europe: 2017 coverage
- Poland: 2019-2021 coverage
"""

from dataclasses import dataclass
from dataclasses import field
from enum import Enum
from typing import Any

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent


class S2GLCGeographicScope(Enum):
    """S2GLC geographic coverage scopes."""

    EUROPE = "europe"
    POLAND = "poland"
    EUROPEAN = "european"
    CONTINENTAL = "continental"
    NATIONAL = "national"
    REGIONAL = "regional"


class S2GLCTemporalPeriod(Enum):
    """S2GLC temporal periods."""

    YEAR_2017 = "2017"
    PERIOD_2019_2021 = "2019-2021"
    YEAR_2019 = "2019"
    YEAR_2020 = "2020"
    YEAR_2021 = "2021"
    MULTI_ANNUAL = "multi-annual"
    ANNUAL = "annual"


class S2GLCProductType(Enum):
    """S2GLC product types."""

    S2GLC_LC = "S2GLC_LC"  # Land Cover classification
    LAND_COVER = "LAND_COVER"  # Generic land cover
    LC = "LC"  # Short form land cover
    CLASSIFICATION = "CLASSIFICATION"  # Classification product
    S2GLC = "S2GLC"  # Main product identifier


class S2GLCProcessingLevel(Enum):
    """S2GLC processing levels."""

    LEVEL3 = "LEVEL3"  # Analysis Ready Data (ARD) classification product
    LEVEL4 = "LEVEL4"  # Derived/composite land cover product


class S2GLCLandCoverClass(Enum):
    """S2GLC land cover classification classes (13-class nomenclature)."""

    ARTIFICIAL_SURFACES = "1"  # Urban areas, infrastructure
    AGRICULTURAL_AREAS = "2"  # Croplands
    PASTURES = "3"  # Grasslands used for grazing
    FOREST_AREAS = "4"  # Broadleaf, coniferous, mixed forests
    SHRUBLAND = "5"  # Natural shrubs and bushes
    SPARSE_VEGETATION = "6"  # Areas with limited vegetation
    BARE_AREAS = "7"  # Exposed soil, rock surfaces
    WATER_BODIES = "8"  # Rivers, lakes, coastal waters
    WETLANDS = "9"  # Marshes, peatlands
    SNOW_AND_ICE = "10"  # Permanent snow, glaciers
    CLOUDS = "11"  # Cloud cover areas
    CLOUD_SHADOWS = "12"  # Areas affected by cloud shadows
    NO_DATA = "13"  # Areas with no valid classification


class S2GLCResolution(Enum):
    """S2GLC spatial resolution options."""

    RES_10M = "10m"  # Native resolution (10 meters)


class S2GLCCoordinateSystem(Enum):
    """S2GLC coordinate reference systems."""

    EPSG_3035 = "EPSG:3035"  # ETRS89 / LAEA Europe (primary for Europe coverage)
    EPSG_2180 = "EPSG:2180"  # ETRS89 / Poland CS92 (for Poland-specific products)
    EPSG_4326 = "EPSG:4326"  # WGS84 Geographic (for global compatibility)
    UTM = "UTM"  # Various UTM zones depending on geographic location


class S2GLCDataFormat(Enum):
    """S2GLC data formats."""

    GEOTIFF = "GeoTIFF"  # Primary raster format
    COG = "COG"  # Cloud Optimized GeoTIFF
    NETCDF = "NetCDF"  # Network Common Data Format
    JP2 = "JP2"  # JPEG 2000 format


@dataclass
class S2GLCMetadata:
    """S2GLC-specific metadata extending base product metadata.

    Contains metadata fields specific to S2GLC products including
    geographic scope, temporal period, land cover classes, and processing details.
    """

    geographic_scope: S2GLCGeographicScope
    temporal_period: S2GLCTemporalPeriod
    product_type: S2GLCProductType
    processing_level: S2GLCProcessingLevel
    spatial_resolution: S2GLCResolution
    coordinate_system: S2GLCCoordinateSystem
    data_format: S2GLCDataFormat
    version: str
    land_cover_classes: list[S2GLCLandCoverClass] = field(default_factory=list)
    platform: str = "SENTINEL-2"
    instrument: str = "MSI"
    s3_path: str | None = None
    odata_link: str | None = None
    wms_endpoint: str | None = None
    doi: str | None = None
    keywords: list[str] = field(default_factory=list)
    classification_accuracy: float | None = None
    training_data_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert S2GLC metadata to dictionary representation."""
        return {
            "geographic_scope": self.geographic_scope.value,
            "temporal_period": self.temporal_period.value,
            "product_type": self.product_type.value,
            "processing_level": self.processing_level.value,
            "spatial_resolution": self.spatial_resolution.value,
            "coordinate_system": self.coordinate_system.value,
            "data_format": self.data_format.value,
            "version": self.version,
            "land_cover_classes": [cls.value for cls in self.land_cover_classes],
            "platform": self.platform,
            "instrument": self.instrument,
            "s3_path": self.s3_path,
            "odata_link": self.odata_link,
            "wms_endpoint": self.wms_endpoint,
            "doi": self.doi,
            "keywords": self.keywords,
            "classification_accuracy": self.classification_accuracy,
            "training_data_source": self.training_data_source,
        }


@dataclass
class S2GLCProduct(CDSEProduct):
    """S2GLC product extending the base CDSEProduct with S2GLC-specific features.

    Represents a complete S2GLC dataset with enhanced metadata and
    S2GLC-specific functionality for land cover classification data.
    """

    s2glc_metadata: S2GLCMetadata
    temporal_coverage: TemporalExtent | None = None
    spatial_coverage: BoundingBox | None = None

    def get_dataset_identifier(self) -> str:
        """Generate dataset identifier following S2GLC naming convention."""
        parts = [
            self.s2glc_metadata.product_type.value,
            self.s2glc_metadata.geographic_scope.value,
            self.s2glc_metadata.temporal_period.value,
            self.s2glc_metadata.spatial_resolution.value,
            self.s2glc_metadata.version,
        ]
        return "_".join(parts)

    def get_wms_asset(self) -> CDSEAsset | None:
        """Get WMS asset if available."""
        if self.s2glc_metadata.wms_endpoint:
            return CDSEAsset(
                href=self.s2glc_metadata.wms_endpoint,
                title=f"WMS - {self.title}",
                media_type="application/xml",
                roles=["wms", "visualization"],
            )
        return None

    def get_s3_asset(self) -> CDSEAsset | None:
        """Get S3 asset if available."""
        if self.s2glc_metadata.s3_path:
            return CDSEAsset(
                href=self.s2glc_metadata.s3_path,
                title=f"S3 Data - {self.title}",
                media_type="application/octet-stream",
                roles=["data", "download"],
            )
        return None

    def get_land_cover_classes_count(self) -> int:
        """Get number of land cover classes in the product."""
        return len(self.s2glc_metadata.land_cover_classes)

    def has_land_cover_class(self, class_id: S2GLCLandCoverClass) -> bool:
        """Check if product contains a specific land cover class."""
        return class_id in self.s2glc_metadata.land_cover_classes

    def is_europe_coverage(self) -> bool:
        """Check if product covers Europe."""
        return self.s2glc_metadata.geographic_scope in [
            S2GLCGeographicScope.EUROPE,
            S2GLCGeographicScope.EUROPEAN,
            S2GLCGeographicScope.CONTINENTAL,
        ]

    def is_poland_coverage(self) -> bool:
        """Check if product covers Poland."""
        return self.s2glc_metadata.geographic_scope in [
            S2GLCGeographicScope.POLAND,
            S2GLCGeographicScope.NATIONAL,
        ]

    def get_temporal_year_range(self) -> tuple[int, int]:
        """Get temporal year range for the product."""
        period = self.s2glc_metadata.temporal_period
        if period == S2GLCTemporalPeriod.YEAR_2017:
            return (2017, 2017)
        if period == S2GLCTemporalPeriod.PERIOD_2019_2021:
            return (2019, 2021)
        if period == S2GLCTemporalPeriod.YEAR_2019:
            return (2019, 2019)
        if period == S2GLCTemporalPeriod.YEAR_2020:
            return (2020, 2020)
        if period == S2GLCTemporalPeriod.YEAR_2021:
            return (2021, 2021)
        # Default to full range for multi-annual products
        return (2017, 2021)

    def to_dict(self) -> dict[str, Any]:
        """Convert S2GLC product to dictionary representation."""
        base_dict = super().to_dict()
        base_dict.update(
            {
                "s2glc_metadata": self.s2glc_metadata.to_dict(),
                "temporal_coverage": self.temporal_coverage.to_dict()
                if self.temporal_coverage
                else None,
                "spatial_coverage": self.spatial_coverage.to_dict()
                if self.spatial_coverage
                else None,
                "dataset_identifier": self.get_dataset_identifier(),
                "land_cover_classes_count": self.get_land_cover_classes_count(),
                "temporal_year_range": self.get_temporal_year_range(),
            }
        )
        return base_dict


@dataclass
class S2GLCSearchParameters:
    """Search parameters specific to S2GLC products.

    Provides structured search capabilities for S2GLC data including
    geographic scope, temporal period, and land cover class filters.
    """

    geographic_scopes: list[S2GLCGeographicScope] | None = None
    temporal_periods: list[S2GLCTemporalPeriod] | None = None
    product_types: list[S2GLCProductType] | None = None
    processing_levels: list[S2GLCProcessingLevel] | None = None
    land_cover_classes: list[S2GLCLandCoverClass] | None = None
    resolutions: list[S2GLCResolution] | None = None
    coordinate_systems: list[S2GLCCoordinateSystem] | None = None
    data_formats: list[S2GLCDataFormat] | None = None
    versions: list[str] | None = None
    bbox: BoundingBox | None = None
    temporal_extent: TemporalExtent | None = None
    keywords: list[str] | None = None
    has_doi: bool | None = None
    has_wms: bool | None = None
    has_s3_access: bool | None = None
    min_accuracy: float | None = None
    online_only: bool = True

    def to_odata_filter_dict(self) -> dict[str, Any]:
        """Convert search parameters to OData filter dictionary."""
        filters = {}

        if self.geographic_scopes:
            filters["geographic_scope"] = [
                scope.value for scope in self.geographic_scopes
            ]

        if self.temporal_periods:
            filters["temporal_period"] = [
                period.value for period in self.temporal_periods
            ]

        if self.product_types:
            filters["product_type"] = [pt.value for pt in self.product_types]

        if self.processing_levels:
            filters["processing_level"] = [
                level.value for level in self.processing_levels
            ]

        if self.land_cover_classes:
            filters["land_cover_classes"] = [
                cls.value for cls in self.land_cover_classes
            ]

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

        if self.has_doi is not None:
            filters["has_doi"] = self.has_doi

        if self.has_wms is not None:
            filters["has_wms"] = self.has_wms

        if self.has_s3_access is not None:
            filters["has_s3_access"] = self.has_s3_access

        if self.min_accuracy is not None:
            filters["min_accuracy"] = self.min_accuracy

        if self.online_only:
            filters["online"] = True

        return filters

    def to_dict(self) -> dict[str, Any]:
        """Convert search parameters to dictionary representation."""
        result = {}

        if self.geographic_scopes:
            result["geographic_scopes"] = [
                scope.value for scope in self.geographic_scopes
            ]

        if self.temporal_periods:
            result["temporal_periods"] = [
                period.value for period in self.temporal_periods
            ]

        if self.product_types:
            result["product_types"] = [pt.value for pt in self.product_types]

        if self.processing_levels:
            result["processing_levels"] = [
                level.value for level in self.processing_levels
            ]

        if self.land_cover_classes:
            result["land_cover_classes"] = [
                cls.value for cls in self.land_cover_classes
            ]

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

        if self.has_doi is not None:
            result["has_doi"] = self.has_doi

        if self.has_wms is not None:
            result["has_wms"] = self.has_wms

        if self.has_s3_access is not None:
            result["has_s3_access"] = self.has_s3_access

        if self.min_accuracy is not None:
            result["min_accuracy"] = self.min_accuracy

        result["online_only"] = self.online_only

        return result


@dataclass
class S2GLCCollection:
    """S2GLC collection representing a group of related S2GLC products.

    Collections organize S2GLC products by geographic scope, temporal period,
    or thematic grouping with shared characteristics.
    """

    id: str
    title: str
    description: str
    geographic_scope: S2GLCGeographicScope
    temporal_period: S2GLCTemporalPeriod
    product_types: list[S2GLCProductType]
    spatial_extent: BoundingBox | None = None
    temporal_extent: TemporalExtent | None = None
    available_resolutions: list[S2GLCResolution] = field(default_factory=list)
    available_land_cover_classes: list[S2GLCLandCoverClass] = field(
        default_factory=list
    )
    keywords: list[str] = field(default_factory=list)
    license: str = "https://land.copernicus.eu/en/data-policy"
    provider: str = "European Space Agency (ESA)"
    item_count: int | None = None
    total_area_km2: float | None = None
    classification_accuracy: float | None = None

    def get_product_types_list(self) -> list[str]:
        """Get list of product type values."""
        return [pt.value for pt in self.product_types]

    def get_resolutions_list(self) -> list[str]:
        """Get list of available resolution values."""
        return [res.value for res in self.available_resolutions]

    def get_land_cover_classes_list(self) -> list[str]:
        """Get list of available land cover class values."""
        return [cls.value for cls in self.available_land_cover_classes]

    def get_land_cover_classes_descriptions(self) -> dict[str, str]:
        """Get descriptions for all available land cover classes."""
        descriptions = {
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
        return {
            cls.value: descriptions[cls.value]
            for cls in self.available_land_cover_classes
        }

    def to_dict(self) -> dict[str, Any]:
        """Convert S2GLC collection to dictionary representation."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "geographic_scope": self.geographic_scope.value,
            "temporal_period": self.temporal_period.value,
            "product_types": self.get_product_types_list(),
            "spatial_extent": self.spatial_extent.to_dict()
            if self.spatial_extent
            else None,
            "temporal_extent": self.temporal_extent.to_dict()
            if self.temporal_extent
            else None,
            "available_resolutions": self.get_resolutions_list(),
            "available_land_cover_classes": self.get_land_cover_classes_list(),
            "land_cover_classes_descriptions": self.get_land_cover_classes_descriptions(),
            "keywords": self.keywords,
            "license": self.license,
            "provider": self.provider,
            "item_count": self.item_count,
            "total_area_km2": self.total_area_km2,
            "classification_accuracy": self.classification_accuracy,
        }


# Convenience functions for creating common S2GLC filters
def create_s2glc_europe_search(
    temporal_period: S2GLCTemporalPeriod | None = None,
    land_cover_classes: list[S2GLCLandCoverClass] | None = None,
    bbox: BoundingBox | None = None,
) -> S2GLCSearchParameters:
    """Create search parameters for S2GLC Europe products.

    Args:
        temporal_period: Temporal period (defaults to 2017)
        land_cover_classes: List of land cover classes to include
        bbox: Spatial bounding box

    Returns:
        S2GLC search parameters for Europe products
    """
    return S2GLCSearchParameters(
        geographic_scopes=[S2GLCGeographicScope.EUROPE],
        temporal_periods=[temporal_period or S2GLCTemporalPeriod.YEAR_2017],
        land_cover_classes=land_cover_classes,
        bbox=bbox,
    )


def create_s2glc_poland_search(
    temporal_period: S2GLCTemporalPeriod | None = None,
    land_cover_classes: list[S2GLCLandCoverClass] | None = None,
    bbox: BoundingBox | None = None,
) -> S2GLCSearchParameters:
    """Create search parameters for S2GLC Poland products.

    Args:
        temporal_period: Temporal period (defaults to 2019-2021)
        land_cover_classes: List of land cover classes to include
        bbox: Spatial bounding box

    Returns:
        S2GLC search parameters for Poland products
    """
    return S2GLCSearchParameters(
        geographic_scopes=[S2GLCGeographicScope.POLAND],
        temporal_periods=[temporal_period or S2GLCTemporalPeriod.PERIOD_2019_2021],
        land_cover_classes=land_cover_classes,
        bbox=bbox,
    )


def create_s2glc_classification_search(
    land_cover_classes: list[S2GLCLandCoverClass],
    geographic_scope: S2GLCGeographicScope | None = None,
    bbox: BoundingBox | None = None,
    temporal_extent: TemporalExtent | None = None,
) -> S2GLCSearchParameters:
    """Create search parameters for specific S2GLC land cover classes.

    Args:
        land_cover_classes: List of land cover classes to search for
        geographic_scope: Geographic scope filter
        bbox: Spatial bounding box
        temporal_extent: Temporal extent

    Returns:
        S2GLC search parameters for classification products
    """
    return S2GLCSearchParameters(
        land_cover_classes=land_cover_classes,
        geographic_scopes=[geographic_scope] if geographic_scope else None,
        bbox=bbox,
        temporal_extent=temporal_extent,
    )
