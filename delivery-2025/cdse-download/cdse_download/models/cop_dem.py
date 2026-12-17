"""COP-DEM (Copernicus Digital Elevation Model) data models.

This module provides data models specifically designed for COP-DEM products and metadata.
It integrates with the existing CDSE type system and extends the base models for COP-DEM
specific functionality including grid-based spatial filtering, coordinate conversion,
and validation for DEM-specific parameters.

COP-DEM provides harmonized digital elevation models derived from the Copernicus
Programme's WorldDEM products:
- EEA-10: 10m resolution DEM covering Europe
- GLO-30: 30m resolution global DEM
- GLO-90: 90m resolution global DEM

Supported formats include DGED (Digital Elevation Grid), DTED (Digital Terrain
Elevation Data), and INSP (Inspector) format for European products.
"""

import re
from dataclasses import dataclass
from dataclasses import field
from enum import Enum
from typing import Any

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent


class COPDEMResolution(Enum):
    """COP-DEM spatial resolution options."""

    RES_10M = "10m"  # European Environment Agency coverage only
    RES_30M = "30m"  # Global coverage
    RES_90M = "90m"  # Global coverage


class COPDEMCoverage(Enum):
    """COP-DEM coverage area options."""

    EUROPE = "europe"  # European Environment Agency (EEA)
    GLOBAL = "global"  # Global coverage


class COPDEMFormat(Enum):
    """COP-DEM data format options."""

    DGED = "dged"  # Digital Elevation Grid
    DTED = "dted"  # Digital Terrain Elevation Data
    INSP = "insp"  # Inspector format (Europe only)


class COPDEMProductType(Enum):
    """COP-DEM product type options."""

    DEM = "DEM"
    DTM = "DTM"
    ELEVATION = "ELEVATION"
    COPERNICUS_DEM = "COPERNICUS_DEM"
    COP_DEM = "COP_DEM"
    EEA_10_DGED = "EEA_10_DGED"
    EEA_10_INSP = "EEA_10_INSP"
    GLO_30_DGED = "GLO_30_DGED"
    GLO_30_DTED = "GLO_30_DTED"
    GLO_90_DGED = "GLO_90_DGED"
    GLO_90_DTED = "GLO_90_DTED"
    GLO_30_DGED_R = "GLO_30_DGED_R"  # Reprocessed
    GLO_30_DTED_R = "GLO_30_DTED_R"  # Reprocessed
    DIGITAL_ELEVATION_MODEL = "DIGITAL_ELEVATION_MODEL"
    DIGITAL_TERRAIN_MODEL = "DIGITAL_TERRAIN_MODEL"
    TERRAIN_MODEL = "TERRAIN_MODEL"


class COPDEMProcessingLevel(Enum):
    """COP-DEM processing level options."""

    LEVEL3 = "LEVEL3"  # Analysis Ready Data
    L3 = "L3"
    ARD = "ARD"
    PROCESSED = "PROCESSED"


class COPDEMPlatform(Enum):
    """COP-DEM platform options."""

    TANDEM_X = "TANDEM-X"
    TERRASAR_X = "TERRASAR-X"
    SRTM = "SRTM"
    COPERNICUS_DEM = "COPERNICUS-DEM"
    WORLDDEM = "WORLDDEM"
    MULTIMISSION = "MULTIMISSION"  # Multi-mission derived products


class COPDEMInstrument(Enum):
    """COP-DEM instrument options."""

    SAR = "SAR"  # Synthetic Aperture Radar
    SRTM = "SRTM"  # Shuttle Radar Topography Mission
    X_SAR = "X-SAR"  # TerraSAR-X/TanDEM-X SAR
    INTERFEROMETRIC_SAR = "INTERFEROMETRIC_SAR"
    RADAR_ALTIMETER = "RADAR_ALTIMETER"
    MULTISENSOR = "MULTISENSOR"  # Multi-sensor fusion


@dataclass
class COPDEMGridID:
    """COP-DEM grid identifier with coordinate information.

    COP-DEM uses a grid-based tiling system where each tile is identified
    by a grid ID following the format: [N|S]YY[E|W]XXX
    - N/S: North/South hemisphere
    - YY: Latitude value (00-90)
    - E/W: East/West hemisphere
    - XXX: Longitude value (000-180)
    """

    grid_id: str

    def __post_init__(self) -> None:
        """Validate grid ID format and extract coordinates."""
        if not self.is_valid_grid_id(self.grid_id):
            raise ValueError(f"Invalid COP-DEM grid ID format: {self.grid_id}")

    @staticmethod
    def is_valid_grid_id(grid_id: str) -> bool:
        """Validate COP-DEM grid ID format.

        Args:
            grid_id: Grid identifier to validate

        Returns:
            True if grid ID format is valid
        """
        # Pattern: [N|S]YY[E|W]XXX
        pattern = r"^[NS]\d{2}[EW]\d{3}$"
        if not re.match(pattern, grid_id):
            return False

        # Extract and validate coordinate values
        lat_part = grid_id[1:3]
        lon_part = grid_id[4:7]

        try:
            lat_val = int(lat_part)
            lon_val = int(lon_part)
            return 0 <= lat_val <= 90 and 0 <= lon_val <= 180
        except ValueError:
            return False

    @property
    def latitude_hemisphere(self) -> str:
        """Get latitude hemisphere (N or S)."""
        return self.grid_id[0]

    @property
    def longitude_hemisphere(self) -> str:
        """Get longitude hemisphere (E or W)."""
        return self.grid_id[3]

    @property
    def latitude_value(self) -> int:
        """Get latitude tile value."""
        return int(self.grid_id[1:3])

    @property
    def longitude_value(self) -> int:
        """Get longitude tile value."""
        return int(self.grid_id[4:7])

    @property
    def latitude_degrees(self) -> float:
        """Get latitude in decimal degrees."""
        lat = float(self.latitude_value)
        return lat if self.latitude_hemisphere == "N" else -lat

    @property
    def longitude_degrees(self) -> float:
        """Get longitude in decimal degrees."""
        lon = float(self.longitude_value)
        return lon if self.longitude_hemisphere == "E" else -lon

    def get_tile_bounds(self) -> BoundingBox:
        """Get bounding box for this grid tile.

        Returns:
            BoundingBox covering the grid tile area
        """
        lat = self.latitude_degrees
        lon = self.longitude_degrees

        # COP-DEM uses 1-degree tiles
        south = lat
        north = lat + 1 if self.latitude_hemisphere == "N" else lat - 1
        west = lon
        east = lon + 1 if self.longitude_hemisphere == "E" else lon - 1

        return BoundingBox(
            west=min(west, east),
            south=min(south, north),
            east=max(west, east),
            north=max(south, north),
        )

    @classmethod
    def from_coordinates(cls, latitude: float, longitude: float) -> "COPDEMGridID":
        """Create grid ID from decimal coordinates.

        Args:
            latitude: Latitude in decimal degrees (-90 to 90)
            longitude: Longitude in decimal degrees (-180 to 180)

        Returns:
            COPDEMGridID instance

        Raises:
            ValueError: If coordinates are outside valid range
        """
        if not (-90 <= latitude <= 90):
            raise ValueError(f"Invalid latitude: {latitude} (must be -90 to 90)")
        if not (-180 <= longitude <= 180):
            raise ValueError(f"Invalid longitude: {longitude} (must be -180 to 180)")

        # Determine hemispheres
        lat_hem = "N" if latitude >= 0 else "S"
        lon_hem = "E" if longitude >= 0 else "W"

        # Convert to grid coordinates (1-degree tiles)
        lat_tile = int(abs(latitude))
        lon_tile = int(abs(longitude))

        # Format as grid ID
        grid_id = f"{lat_hem}{lat_tile:02d}{lon_hem}{lon_tile:03d}"
        return cls(grid_id=grid_id)

    def to_dict(self) -> dict[str, Any]:
        """Convert grid ID to dictionary representation."""
        return {
            "grid_id": self.grid_id,
            "latitude_hemisphere": self.latitude_hemisphere,
            "longitude_hemisphere": self.longitude_hemisphere,
            "latitude_value": self.latitude_value,
            "longitude_value": self.longitude_value,
            "latitude_degrees": self.latitude_degrees,
            "longitude_degrees": self.longitude_degrees,
            "tile_bounds": self.get_tile_bounds().to_dict(),
        }


@dataclass
class COPDEMMetadata:
    """COP-DEM-specific metadata extending base product metadata.

    Contains metadata fields specific to COP-DEM products including
    resolution, coverage, format, grid information, and elevation statistics.
    """

    resolution: COPDEMResolution
    coverage: COPDEMCoverage
    format_type: COPDEMFormat
    processing_level: COPDEMProcessingLevel
    platform: COPDEMPlatform
    instrument: COPDEMInstrument
    product_type: COPDEMProductType
    grid_id: COPDEMGridID | None = None
    version: str = "1.0"
    reprocessed: bool = False
    elevation_min: float | None = None
    elevation_max: float | None = None
    elevation_mean: float | None = None
    elevation_unit: str = "meters"
    vertical_datum: str = "EGM2008"
    horizontal_datum: str = "WGS84"
    spatial_reference_system: str = "EPSG:4326"
    file_size_mb: float | None = None
    compression: str | None = None
    nodata_value: float | None = None
    keywords: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Validate metadata consistency."""
        # Validate resolution/coverage combinations
        if (
            self.resolution == COPDEMResolution.RES_10M
            and self.coverage != COPDEMCoverage.EUROPE
        ):
            raise ValueError("10m resolution is only available for Europe coverage")

        # Validate format/coverage combinations
        if (
            self.format_type == COPDEMFormat.INSP
            and self.coverage != COPDEMCoverage.EUROPE
        ):
            raise ValueError("INSP format is only available for Europe coverage")

        # Set default keywords based on product characteristics
        if not self.keywords:
            self.keywords = self._generate_default_keywords()

    def _generate_default_keywords(self) -> list[str]:
        """Generate default keywords based on product characteristics."""
        keywords = ["COP-DEM", "Digital Elevation Model", "Copernicus"]

        keywords.append(f"{self.resolution.value}")
        keywords.append(f"{self.coverage.value}")
        keywords.append(f"{self.format_type.value.upper()}")

        if self.reprocessed:
            keywords.append("reprocessed")

        return keywords

    def get_collection_id(self) -> str:
        """Generate collection ID based on metadata configuration."""
        if self.coverage == COPDEMCoverage.EUROPE:
            if self.format_type == COPDEMFormat.INSP:
                return "cop-dem-eea-10-insp"
            return "cop-dem-eea-10-dged"
        # Global products
        res = self.resolution.value.replace("m", "")
        suffix = "-r" if self.reprocessed and res == "30" else ""

        if self.format_type == COPDEMFormat.DTED:
            return f"cop-dem-glo-{res}-dted{suffix}"
        return f"cop-dem-glo-{res}-dged{suffix}"

    def is_compatible_configuration(self) -> bool:
        """Check if the metadata configuration is valid."""
        try:
            # This will raise ValueError if invalid
            self.__post_init__()
            return True
        except ValueError:
            return False

    def to_dict(self) -> dict[str, Any]:
        """Convert COP-DEM metadata to dictionary representation."""
        result = {
            "resolution": self.resolution.value,
            "coverage": self.coverage.value,
            "format_type": self.format_type.value,
            "processing_level": self.processing_level.value,
            "platform": self.platform.value,
            "instrument": self.instrument.value,
            "product_type": self.product_type.value,
            "version": self.version,
            "reprocessed": self.reprocessed,
            "elevation_min": self.elevation_min,
            "elevation_max": self.elevation_max,
            "elevation_mean": self.elevation_mean,
            "elevation_unit": self.elevation_unit,
            "vertical_datum": self.vertical_datum,
            "horizontal_datum": self.horizontal_datum,
            "spatial_reference_system": self.spatial_reference_system,
            "file_size_mb": self.file_size_mb,
            "compression": self.compression,
            "nodata_value": self.nodata_value,
            "keywords": self.keywords,
            "collection_id": self.get_collection_id(),
        }

        if self.grid_id:
            result["grid_id"] = self.grid_id.to_dict()

        return result


@dataclass
class COPDEMProduct(CDSEProduct):
    """COP-DEM product extending the base CDSEProduct with DEM-specific features.

    Represents a complete COP-DEM dataset with enhanced metadata and
    DEM-specific functionality for elevation data analysis.
    """

    cop_dem_metadata: COPDEMMetadata
    spatial_coverage: BoundingBox | None = None

    def get_elevation_range(self) -> tuple[float, float] | None:
        """Get elevation range for this product.

        Returns:
            Tuple of (min_elevation, max_elevation) or None if not available
        """
        if (
            self.cop_dem_metadata.elevation_min is not None
            and self.cop_dem_metadata.elevation_max is not None
        ):
            return (
                self.cop_dem_metadata.elevation_min,
                self.cop_dem_metadata.elevation_max,
            )
        return None

    def get_grid_bounds(self) -> BoundingBox | None:
        """Get bounding box for the grid tile if grid ID is available.

        Returns:
            BoundingBox for the grid tile or None if no grid ID
        """
        if self.cop_dem_metadata.grid_id:
            return self.cop_dem_metadata.grid_id.get_tile_bounds()
        return None

    def get_resolution_meters(self) -> int:
        """Get resolution value in meters.

        Returns:
            Resolution as integer meters
        """
        res_map = {
            COPDEMResolution.RES_10M: 10,
            COPDEMResolution.RES_30M: 30,
            COPDEMResolution.RES_90M: 90,
        }
        return res_map[self.cop_dem_metadata.resolution]

    def is_european_product(self) -> bool:
        """Check if product is European coverage (EEA)."""
        return self.cop_dem_metadata.coverage == COPDEMCoverage.EUROPE

    def is_global_product(self) -> bool:
        """Check if product is global coverage."""
        return self.cop_dem_metadata.coverage == COPDEMCoverage.GLOBAL

    def is_reprocessed(self) -> bool:
        """Check if product is a reprocessed version."""
        return self.cop_dem_metadata.reprocessed

    def get_vertical_accuracy(self) -> str:
        """Get expected vertical accuracy information.

        Returns:
            Vertical accuracy description
        """
        if self.cop_dem_metadata.resolution == COPDEMResolution.RES_10M:
            return "< 2m (90% linear error)"
        if self.cop_dem_metadata.resolution == COPDEMResolution.RES_30M:
            return "< 4m (90% linear error)"
        # 90m
        return "< 4m (90% linear error)"

    def get_data_asset(self) -> CDSEAsset | None:
        """Get the main DEM data asset."""
        # Look for main DEM data file
        data_roles = ["data", "elevation", "dem"]
        for role in data_roles:
            for asset in self.assets.values():
                if role in asset.roles:
                    return asset

        # If no specific role found, return first asset
        return next(iter(self.assets.values())) if self.assets else None

    def to_dict(self) -> dict[str, Any]:
        """Convert COP-DEM product to dictionary representation."""
        base_dict = super().to_dict()
        base_dict.update(
            {
                "cop_dem_metadata": self.cop_dem_metadata.to_dict(),
                "spatial_coverage": self.spatial_coverage.to_dict()
                if self.spatial_coverage
                else None,
                "elevation_range": self.get_elevation_range(),
                "grid_bounds": self.get_grid_bounds().to_dict()
                if self.get_grid_bounds()
                else None,
                "resolution_meters": self.get_resolution_meters(),
                "vertical_accuracy": self.get_vertical_accuracy(),
            }
        )
        return base_dict


@dataclass
class COPDEMSearchParameters:
    """Search parameters specific to COP-DEM products.

    Provides structured search capabilities for COP-DEM data including
    resolution, coverage, format filters and grid-based spatial constraints.
    """

    resolutions: list[COPDEMResolution] | None = None
    coverages: list[COPDEMCoverage] | None = None
    formats: list[COPDEMFormat] | None = None
    product_types: list[COPDEMProductType] | None = None
    processing_levels: list[COPDEMProcessingLevel] | None = None
    platforms: list[COPDEMPlatform] | None = None
    instruments: list[COPDEMInstrument] | None = None
    grid_ids: list[str] | None = None
    bbox: BoundingBox | None = None
    temporal_extent: TemporalExtent | None = None
    elevation_range: tuple[float, float] | None = None
    reprocessed_only: bool | None = None
    keywords: list[str] | None = None

    def __post_init__(self) -> None:
        """Validate search parameters."""
        # Validate grid IDs if provided
        if self.grid_ids:
            invalid_grids = [
                gid for gid in self.grid_ids if not COPDEMGridID.is_valid_grid_id(gid)
            ]
            if invalid_grids:
                raise ValueError(f"Invalid grid IDs: {invalid_grids}")

    def add_grid_id(self, grid_id: str) -> None:
        """Add a grid ID to the search parameters.

        Args:
            grid_id: Grid identifier to add

        Raises:
            ValueError: If grid ID format is invalid
        """
        if not COPDEMGridID.is_valid_grid_id(grid_id):
            raise ValueError(f"Invalid grid ID format: {grid_id}")

        if self.grid_ids is None:
            self.grid_ids = []
        if grid_id not in self.grid_ids:
            self.grid_ids.append(grid_id)

    def add_coordinates(self, latitude: float, longitude: float) -> None:
        """Add coordinates by converting to grid ID.

        Args:
            latitude: Latitude in decimal degrees
            longitude: Longitude in decimal degrees
        """
        grid_id = COPDEMGridID.from_coordinates(latitude, longitude)
        self.add_grid_id(grid_id.grid_id)

    def filter_compatible_configurations(self) -> None:
        """Filter parameters to only include valid combinations."""
        # If 10m resolution is selected, ensure Europe coverage
        if (
            self.resolutions
            and COPDEMResolution.RES_10M in self.resolutions
            and self.coverages
            and COPDEMCoverage.GLOBAL in self.coverages
        ):
            self.coverages = [COPDEMCoverage.EUROPE]

        # If INSP format is selected, ensure Europe coverage
        if (
            self.formats
            and COPDEMFormat.INSP in self.formats
            and self.coverages
            and COPDEMCoverage.GLOBAL in self.coverages
        ):
            self.coverages = [COPDEMCoverage.EUROPE]

    def to_odata_filter_dict(self) -> dict[str, Any]:
        """Convert search parameters to OData filter dictionary."""
        filters = {}

        if self.resolutions:
            filters["resolution"] = [res.value for res in self.resolutions]

        if self.coverages:
            filters["coverage"] = [cov.value for cov in self.coverages]

        if self.formats:
            filters["format_type"] = [fmt.value for fmt in self.formats]

        if self.product_types:
            filters["product_type"] = [pt.value for pt in self.product_types]

        if self.processing_levels:
            filters["processing_level"] = [pl.value for pl in self.processing_levels]

        if self.platforms:
            filters["platform"] = [p.value for p in self.platforms]

        if self.instruments:
            filters["instrument"] = [i.value for i in self.instruments]

        if self.grid_ids:
            filters["grid_ids"] = self.grid_ids

        if self.reprocessed_only is not None:
            filters["reprocessed"] = self.reprocessed_only

        if self.keywords:
            filters["keywords"] = self.keywords

        if self.elevation_range:
            filters["elevation_min"] = self.elevation_range[0]
            filters["elevation_max"] = self.elevation_range[1]

        return filters

    def to_dict(self) -> dict[str, Any]:
        """Convert search parameters to dictionary representation."""
        result = {}

        if self.resolutions:
            result["resolutions"] = [res.value for res in self.resolutions]

        if self.coverages:
            result["coverages"] = [cov.value for cov in self.coverages]

        if self.formats:
            result["formats"] = [fmt.value for fmt in self.formats]

        if self.product_types:
            result["product_types"] = [pt.value for pt in self.product_types]

        if self.processing_levels:
            result["processing_levels"] = [pl.value for pl in self.processing_levels]

        if self.platforms:
            result["platforms"] = [p.value for p in self.platforms]

        if self.instruments:
            result["instruments"] = [i.value for i in self.instruments]

        if self.grid_ids:
            result["grid_ids"] = self.grid_ids

        if self.bbox:
            result["bbox"] = self.bbox.to_dict()

        if self.temporal_extent:
            result["temporal_extent"] = self.temporal_extent.to_dict()

        if self.elevation_range:
            result["elevation_range"] = {
                "min": self.elevation_range[0],
                "max": self.elevation_range[1],
            }

        if self.reprocessed_only is not None:
            result["reprocessed_only"] = self.reprocessed_only

        if self.keywords:
            result["keywords"] = self.keywords

        return result


@dataclass
class COPDEMCollection:
    """COP-DEM collection representing a group of related DEM products.

    Collections organize COP-DEM products by resolution, coverage area,
    and format with shared characteristics and metadata.
    """

    id: str
    title: str
    description: str
    resolution: COPDEMResolution
    coverage: COPDEMCoverage
    format_type: COPDEMFormat
    spatial_extent: BoundingBox | None = None
    temporal_extent: TemporalExtent | None = None
    available_processing_levels: list[COPDEMProcessingLevel] = field(
        default_factory=list
    )
    available_platforms: list[COPDEMPlatform] = field(default_factory=list)
    available_instruments: list[COPDEMInstrument] = field(default_factory=list)
    grid_system: str = "1-degree tiles"
    vertical_datum: str = "EGM2008"
    horizontal_datum: str = "WGS84"
    keywords: list[str] = field(default_factory=list)
    license: str = "https://land.copernicus.eu/en/data-policy"
    provider: str = "Copernicus DEM"
    item_count: int | None = None

    def __post_init__(self) -> None:
        """Set default values based on collection characteristics."""
        if not self.keywords:
            self.keywords = self._generate_default_keywords()

        if not self.available_processing_levels:
            self.available_processing_levels = [COPDEMProcessingLevel.LEVEL3]

        if not self.available_platforms:
            self.available_platforms = [COPDEMPlatform.COPERNICUS_DEM]

        if not self.available_instruments:
            self.available_instruments = [COPDEMInstrument.SAR]

    def _generate_default_keywords(self) -> list[str]:
        """Generate default keywords for the collection."""
        keywords = ["COP-DEM", "Digital Elevation Model", "Copernicus", "DEM"]

        keywords.append(f"{self.resolution.value}")
        keywords.append(f"{self.coverage.value}")
        keywords.append(f"{self.format_type.value.upper()}")

        if self.coverage == COPDEMCoverage.EUROPE:
            keywords.extend(["Europe", "EEA"])
        else:
            keywords.append("Global")

        return keywords

    def get_processing_levels_list(self) -> list[str]:
        """Get list of processing level values."""
        return [pl.value for pl in self.available_processing_levels]

    def get_platforms_list(self) -> list[str]:
        """Get list of platform values."""
        return [p.value for p in self.available_platforms]

    def get_instruments_list(self) -> list[str]:
        """Get list of instrument values."""
        return [i.value for i in self.available_instruments]

    def to_dict(self) -> dict[str, Any]:
        """Convert COP-DEM collection to dictionary representation."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "resolution": self.resolution.value,
            "coverage": self.coverage.value,
            "format_type": self.format_type.value,
            "spatial_extent": self.spatial_extent.to_dict()
            if self.spatial_extent
            else None,
            "temporal_extent": self.temporal_extent.to_dict()
            if self.temporal_extent
            else None,
            "available_processing_levels": self.get_processing_levels_list(),
            "available_platforms": self.get_platforms_list(),
            "available_instruments": self.get_instruments_list(),
            "grid_system": self.grid_system,
            "vertical_datum": self.vertical_datum,
            "horizontal_datum": self.horizontal_datum,
            "keywords": self.keywords,
            "license": self.license,
            "provider": self.provider,
            "item_count": self.item_count,
        }


# Convenience functions for creating common COP-DEM searches


def create_cop_dem_european_search(
    format_type: COPDEMFormat | None = None,
    bbox: BoundingBox | None = None,
    grid_ids: list[str] | None = None,
) -> COPDEMSearchParameters:
    """Create search parameters for European COP-DEM products (10m resolution).

    Args:
        format_type: Format preference (DGED or INSP)
        bbox: Spatial bounding box
        grid_ids: Specific grid IDs to search

    Returns:
        COP-DEM search parameters for European products
    """
    return COPDEMSearchParameters(
        resolutions=[COPDEMResolution.RES_10M],
        coverages=[COPDEMCoverage.EUROPE],
        formats=[format_type] if format_type else None,
        bbox=bbox,
        grid_ids=grid_ids,
    )


def create_cop_dem_global_search(
    resolution: COPDEMResolution | None = None,
    format_type: COPDEMFormat | None = None,
    bbox: BoundingBox | None = None,
    grid_ids: list[str] | None = None,
    reprocessed_only: bool | None = None,
) -> COPDEMSearchParameters:
    """Create search parameters for global COP-DEM products.

    Args:
        resolution: Resolution preference (30m or 90m)
        format_type: Format preference (DGED or DTED)
        bbox: Spatial bounding box
        grid_ids: Specific grid IDs to search
        reprocessed_only: Include only reprocessed versions

    Returns:
        COP-DEM search parameters for global products
    """
    # Default to 30m if not specified
    if resolution is None:
        resolution = COPDEMResolution.RES_30M

    # Validate resolution for global coverage
    if resolution == COPDEMResolution.RES_10M:
        raise ValueError("10m resolution is only available for European coverage")

    return COPDEMSearchParameters(
        resolutions=[resolution],
        coverages=[COPDEMCoverage.GLOBAL],
        formats=[format_type] if format_type else None,
        bbox=bbox,
        grid_ids=grid_ids,
        reprocessed_only=reprocessed_only,
    )


def create_cop_dem_coordinates_search(
    latitude: float,
    longitude: float,
    resolution: COPDEMResolution | None = None,
    format_type: COPDEMFormat | None = None,
) -> COPDEMSearchParameters:
    """Create search parameters for COP-DEM products covering specific coordinates.

    Args:
        latitude: Latitude in decimal degrees
        longitude: Longitude in decimal degrees
        resolution: Resolution preference
        format_type: Format preference

    Returns:
        COP-DEM search parameters for coordinate-based search
    """
    # Determine appropriate coverage based on coordinates
    is_europe = 35 <= latitude <= 72 and -25 <= longitude <= 45

    if resolution is None:
        resolution = COPDEMResolution.RES_10M if is_europe else COPDEMResolution.RES_30M

    # Create grid ID from coordinates
    grid_id = COPDEMGridID.from_coordinates(latitude, longitude)

    coverage = COPDEMCoverage.EUROPE if is_europe else COPDEMCoverage.GLOBAL

    return COPDEMSearchParameters(
        resolutions=[resolution],
        coverages=[coverage],
        formats=[format_type] if format_type else None,
        grid_ids=[grid_id.grid_id],
    )


def create_cop_dem_bbox_search(
    bbox: BoundingBox,
    resolution: COPDEMResolution | None = None,
    format_type: COPDEMFormat | None = None,
) -> COPDEMSearchParameters:
    """Create search parameters for COP-DEM products covering a bounding box.

    Args:
        bbox: Spatial bounding box
        resolution: Resolution preference
        format_type: Format preference

    Returns:
        COP-DEM search parameters for bbox-based search
    """
    # Determine coverage based on bbox location
    is_europe = (
        bbox.south >= 35 and bbox.north <= 72 and bbox.west >= -25 and bbox.east <= 45
    )

    if resolution is None:
        resolution = COPDEMResolution.RES_10M if is_europe else COPDEMResolution.RES_30M

    coverage = COPDEMCoverage.EUROPE if is_europe else COPDEMCoverage.GLOBAL

    # Generate grid IDs covering the bbox
    grid_ids = []
    lat_start = int(bbox.south)
    lat_end = int(bbox.north) + 1
    lon_start = int(bbox.west)
    lon_end = int(bbox.east) + 1

    for lat in range(lat_start, lat_end):
        for lon in range(lon_start, lon_end):
            try:
                grid_id = COPDEMGridID.from_coordinates(lat, lon)
                grid_ids.append(grid_id.grid_id)
            except ValueError:
                continue  # Skip invalid coordinates

    return COPDEMSearchParameters(
        resolutions=[resolution],
        coverages=[coverage],
        formats=[format_type] if format_type else None,
        bbox=bbox,
        grid_ids=grid_ids if grid_ids else None,
    )
