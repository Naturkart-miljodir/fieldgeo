"""Generic GeoTIFF metadata tagging system.

This module provides a standardized system for adding metadata tags to GeoTIFF files
across all CDSE converters. It ensures consistent tag naming conventions and formats
regardless of the source collection.

Standard tag conventions:
- CDSE_COLLECTION: Collection identifier (e.g., "SENTINEL-2", "LANDSAT-8")
- CDSE_PRODUCT_ID: Full product identifier
- CDSE_PRODUCT_TYPE: Product type (e.g., "L1C", "L2A", "GRD")
- CDSE_SENSING_TIME: Acquisition datetime in ISO format
- CDSE_PROCESSING_TIME: Processing datetime in ISO format
- CDSE_CLOUD_COVER: Cloud cover percentage (0-100)
- CDSE_PLATFORM: Platform/satellite name
- CDSE_INSTRUMENT: Instrument name
- CDSE_ORBIT_NUMBER: Orbit number
- CDSE_ORBIT_DIRECTION: Orbit direction (ASCENDING/DESCENDING)
- CDSE_TILE_ID: Tile identifier (for tiled products)
- CDSE_MGRS_TILE: MGRS tile identifier
- CDSE_PROCESSING_LEVEL: Processing level
- CDSE_PROCESSOR_VERSION: Processor version
- CDSE_BANDS: Band information (JSON string)
- CDSE_CRS: Coordinate reference system
- CDSE_RESOLUTION: Spatial resolution in meters
- CDSE_SUN_ELEVATION: Sun elevation angle
- CDSE_SUN_AZIMUTH: Sun azimuth angle
- CDSE_INCIDENCE_ANGLE: Incidence angle
- CDSE_POLARIZATION: Polarization (for SAR)
- CDSE_SWATH: Swath identifier
- CDSE_RELATIVE_ORBIT: Relative orbit number
- CDSE_ABSOLUTE_ORBIT: Absolute orbit number
- CDSE_FOOTPRINT: Spatial footprint (WKT)
- CDSE_FILENAME: Original filename
- CDSE_FILESIZE: File size in bytes
- CDSE_CHECKSUM: File checksum
- CDSE_DOWNLOAD_URL: Download URL
- CDSE_CONVERSION_TIME: Conversion timestamp
- CDSE_CONVERTER_VERSION: Converter version
"""

import json
from datetime import datetime, UTC
from typing import Any

from loguru import logger

from cdse_download.models.types import CDSEProduct


class StandardGeoTIFFTags:
    """Standard GeoTIFF metadata tags for CDSE products."""

    # Core product identification
    COLLECTION = "CDSE_COLLECTION"
    PRODUCT_ID = "CDSE_PRODUCT_ID"
    PRODUCT_TYPE = "CDSE_PRODUCT_TYPE"
    PLATFORM = "CDSE_PLATFORM"
    INSTRUMENT = "CDSE_INSTRUMENT"
    PROCESSING_LEVEL = "CDSE_PROCESSING_LEVEL"

    # Temporal information
    SENSING_TIME = "CDSE_SENSING_TIME"
    PROCESSING_TIME = "CDSE_PROCESSING_TIME"
    CONVERSION_TIME = "CDSE_CONVERSION_TIME"

    # Quality metrics
    CLOUD_COVER = "CDSE_CLOUD_COVER"
    SNOW_COVER = "CDSE_SNOW_COVER"
    WATER_COVER = "CDSE_WATER_COVER"

    # Spatial information
    CRS = "CDSE_CRS"
    RESOLUTION = "CDSE_RESOLUTION"
    TILE_ID = "CDSE_TILE_ID"
    MGRS_TILE = "CDSE_MGRS_TILE"
    FOOTPRINT = "CDSE_FOOTPRINT"

    # Orbital information
    ORBIT_NUMBER = "CDSE_ORBIT_NUMBER"
    ORBIT_DIRECTION = "CDSE_ORBIT_DIRECTION"
    RELATIVE_ORBIT = "CDSE_RELATIVE_ORBIT"
    ABSOLUTE_ORBIT = "CDSE_ABSOLUTE_ORBIT"

    # Solar/viewing geometry
    SUN_ELEVATION = "CDSE_SUN_ELEVATION"
    SUN_AZIMUTH = "CDSE_SUN_AZIMUTH"
    INCIDENCE_ANGLE = "CDSE_INCIDENCE_ANGLE"
    VIEWING_ANGLE = "CDSE_VIEWING_ANGLE"

    # Sensor-specific
    POLARIZATION = "CDSE_POLARIZATION"
    SWATH = "CDSE_SWATH"
    PASS_DIRECTION = "CDSE_PASS_DIRECTION"  # noqa: S105

    # Band information
    BANDS = "CDSE_BANDS"
    BAND_COUNT = "CDSE_BAND_COUNT"
    BAND_NAMES = "CDSE_BAND_NAMES"

    # Processing information
    PROCESSOR_VERSION = "CDSE_PROCESSOR_VERSION"
    CONVERTER_VERSION = "CDSE_CONVERTER_VERSION"

    # File information
    FILENAME = "CDSE_FILENAME"
    FILESIZE = "CDSE_FILESIZE"
    CHECKSUM = "CDSE_CHECKSUM"
    DOWNLOAD_URL = "CDSE_DOWNLOAD_URL"


class GeoTIFFMetadataTagger:
    """Generic GeoTIFF metadata tagging system for CDSE products."""

    def __init__(self, converter_version: str = "1.0"):
        """Initialize the metadata tagger.

        Args:
            converter_version: Version of the converter
        """
        self.converter_version = converter_version
        self.tags = StandardGeoTIFFTags()

    def create_standard_tags(
        self,
        product: CDSEProduct,
        additional_tags: dict[str, Any] | None = None,
        band_info: list[dict[str, Any]] | None = None,
    ) -> dict[str, str]:
        """Create standard GeoTIFF tags from a CDSE product.

        Args:
            product: CDSE product to extract metadata from
            additional_tags: Additional custom tags to include
            band_info: Band information list

        Returns:
            Dictionary of tag names and values (all as strings)
        """
        tags = {}

        # Core product identification
        if product.collection:
            tags[self.tags.COLLECTION] = str(product.collection)
        if product.id:
            tags[self.tags.PRODUCT_ID] = str(product.id)
        if product.product_type:
            tags[self.tags.PRODUCT_TYPE] = str(product.product_type)
        if product.platform:
            tags[self.tags.PLATFORM] = str(product.platform)
        if product.instrument:
            tags[self.tags.INSTRUMENT] = str(product.instrument)
        if product.processing_level:
            tags[self.tags.PROCESSING_LEVEL] = str(product.processing_level)

        # Temporal information
        if product.sensing_time:
            tags[self.tags.SENSING_TIME] = product.sensing_time.isoformat()
        if hasattr(product, "processing_time") and product.processing_time:
            tags[self.tags.PROCESSING_TIME] = product.processing_time.isoformat()

        # Add current conversion time
        tags[self.tags.CONVERSION_TIME] = datetime.now(UTC).isoformat()

        # Quality metrics from properties
        if hasattr(product, "properties") and product.properties:
            # Cloud cover
            cloud_cover = self._extract_cloud_cover(product.properties)
            if cloud_cover is not None:
                tags[self.tags.CLOUD_COVER] = str(cloud_cover)

            # Snow cover
            snow_cover = self._extract_snow_cover(product.properties)
            if snow_cover is not None:
                tags[self.tags.SNOW_COVER] = str(snow_cover)

            # Water cover
            water_cover = self._extract_water_cover(product.properties)
            if water_cover is not None:
                tags[self.tags.WATER_COVER] = str(water_cover)

            # Orbital information
            orbit_number = self._extract_orbit_number(product.properties)
            if orbit_number is not None:
                tags[self.tags.ORBIT_NUMBER] = str(orbit_number)

            orbit_direction = self._extract_orbit_direction(product.properties)
            if orbit_direction:
                tags[self.tags.ORBIT_DIRECTION] = str(orbit_direction)

            relative_orbit = self._extract_relative_orbit(product.properties)
            if relative_orbit is not None:
                tags[self.tags.RELATIVE_ORBIT] = str(relative_orbit)

            # Solar geometry
            sun_elevation = self._extract_sun_elevation(product.properties)
            if sun_elevation is not None:
                tags[self.tags.SUN_ELEVATION] = str(sun_elevation)

            sun_azimuth = self._extract_sun_azimuth(product.properties)
            if sun_azimuth is not None:
                tags[self.tags.SUN_AZIMUTH] = str(sun_azimuth)

            # Viewing geometry
            viewing_angle = self._extract_viewing_angle(product.properties)
            if viewing_angle is not None:
                tags[self.tags.VIEWING_ANGLE] = str(viewing_angle)

            # Tile information
            tile_id = self._extract_tile_id(product.properties)
            if tile_id:
                tags[self.tags.TILE_ID] = str(tile_id)

            mgrs_tile = self._extract_mgrs_tile(product.properties)
            if mgrs_tile:
                tags[self.tags.MGRS_TILE] = str(mgrs_tile)

        # Band information
        if band_info:
            tags[self.tags.BANDS] = json.dumps(band_info)
            tags[self.tags.BAND_COUNT] = str(len(band_info))
            tags[self.tags.BAND_NAMES] = ",".join(
                [b.get("name", f"Band_{i + 1}") for i, b in enumerate(band_info)]
            )

        # File information
        if hasattr(product, "filename") and product.filename:
            tags[self.tags.FILENAME] = str(product.filename)
        if product.file_size:
            tags[self.tags.FILESIZE] = str(product.file_size)
        if product.checksum:
            tags[self.tags.CHECKSUM] = str(product.checksum)
        if product.download_url:
            tags[self.tags.DOWNLOAD_URL] = str(product.download_url)

        # Processing information
        tags[self.tags.CONVERTER_VERSION] = self.converter_version

        # Add footprint if available
        if product.geometry:
            try:
                from shapely.geometry import shape

                geom = (
                    shape(product.geometry)
                    if isinstance(product.geometry, dict)
                    else product.geometry
                )
                tags[self.tags.FOOTPRINT] = geom.wkt
            except Exception as e:
                logger.debug(f"Could not convert geometry to WKT: {e}")

        # Add additional custom tags
        if additional_tags:
            for key, value in additional_tags.items():
                if value is not None:
                    tags[key] = str(value)

        return tags

    def _extract_cloud_cover(self, properties: dict[str, Any]) -> float | None:
        """Extract cloud cover percentage from properties."""
        for key in [
            "eo:cloud_cover",
            "cloudCover",
            "cloud_cover",
            "cloudCoverPercentage",
        ]:
            if key in properties and properties[key] is not None:
                return float(properties[key])
        return None

    def _extract_snow_cover(self, properties: dict[str, Any]) -> float | None:
        """Extract snow cover percentage from properties."""
        for key in ["eo:snow_cover", "snowCover", "snow_cover", "snowCoverPercentage"]:
            if key in properties and properties[key] is not None:
                return float(properties[key])
        return None

    def _extract_water_cover(self, properties: dict[str, Any]) -> float | None:
        """Extract water cover percentage from properties."""
        for key in [
            "eo:water_cover",
            "waterCover",
            "water_cover",
            "waterCoverPercentage",
        ]:
            if key in properties and properties[key] is not None:
                return float(properties[key])
        return None

    def _extract_orbit_number(self, properties: dict[str, Any]) -> int | None:
        """Extract orbit number from properties."""
        for key in ["sat:orbit_number", "orbitNumber", "orbit_number"]:
            if key in properties and properties[key] is not None:
                return int(properties[key])
        return None

    def _extract_orbit_direction(self, properties: dict[str, Any]) -> str | None:
        """Extract orbit direction from properties."""
        for key in ["sat:orbit_state", "orbitDirection", "orbit_direction"]:
            if key in properties and properties[key] is not None:
                direction = str(properties[key]).upper()
                if direction in ["ASCENDING", "DESCENDING"]:
                    return direction
        return None

    def _extract_relative_orbit(self, properties: dict[str, Any]) -> int | None:
        """Extract relative orbit number from properties."""
        for key in ["sat:relative_orbit", "relativeOrbitNumber", "relative_orbit"]:
            if key in properties and properties[key] is not None:
                return int(properties[key])
        return None

    def _extract_sun_elevation(self, properties: dict[str, Any]) -> float | None:
        """Extract sun elevation angle from properties."""
        for key in [
            "view:sun_elevation",
            "sunElevation",
            "sun_elevation",
            "sunElevationAngle",
        ]:
            if key in properties and properties[key] is not None:
                return float(properties[key])
        return None

    def _extract_sun_azimuth(self, properties: dict[str, Any]) -> float | None:
        """Extract sun azimuth angle from properties."""
        for key in ["view:sun_azimuth", "sunAzimuth", "sun_azimuth", "sunAzimuthAngle"]:
            if key in properties and properties[key] is not None:
                return float(properties[key])
        return None

    def _extract_viewing_angle(self, properties: dict[str, Any]) -> float | None:
        """Extract viewing angle from properties."""
        for key in [
            "view:incidence_angle",
            "incidenceAngle",
            "viewing_angle",
            "viewingAngle",
        ]:
            if key in properties and properties[key] is not None:
                return float(properties[key])
        return None

    def _extract_tile_id(self, properties: dict[str, Any]) -> str | None:
        """Extract tile identifier from properties."""
        for key in ["grid:code", "tileId", "tile_id", "granuleId"]:
            if key in properties and properties[key] is not None:
                return str(properties[key])
        return None

    def _extract_mgrs_tile(self, properties: dict[str, Any]) -> str | None:
        """Extract MGRS tile identifier from properties."""
        for key in [
            "mgrs:utm_zone",
            "mgrs:latitude_band",
            "mgrs:grid_square",
            "mgrs_tile",
        ]:
            if key in properties and properties[key] is not None:
                return str(properties[key])
        return None

    def create_band_info(
        self,
        band_names: list[str],
        band_descriptions: list[str] | None = None,
        band_wavelengths: list[float] | None = None,
        band_resolutions: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Create standardized band information.

        Args:
            band_names: List of band names
            band_descriptions: List of band descriptions
            band_wavelengths: List of central wavelengths in nm
            band_resolutions: List of spatial resolutions in meters

        Returns:
            List of band information dictionaries
        """
        band_info = []

        for i, name in enumerate(band_names):
            info = {"name": name, "index": i + 1}

            if band_descriptions and i < len(band_descriptions):
                info["description"] = band_descriptions[i]

            if band_wavelengths and i < len(band_wavelengths):
                info["wavelength"] = band_wavelengths[i]

            if band_resolutions and i < len(band_resolutions):
                info["resolution"] = band_resolutions[i]

            band_info.append(info)

        return band_info

    def add_collection_specific_tags(
        self,
        base_tags: dict[str, str],
        collection_type: str,
        specific_metadata: dict[str, Any],
    ) -> dict[str, str]:
        """Add collection-specific tags to base tags.

        Args:
            base_tags: Base tags dictionary
            collection_type: Collection type (e.g., "LANDSAT", "SENTINEL")
            specific_metadata: Collection-specific metadata

        Returns:
            Enhanced tags dictionary
        """
        enhanced_tags = base_tags.copy()

        # Add collection-specific prefix
        prefix = f"CDSE_{collection_type.upper()}_"

        for key, value in specific_metadata.items():
            if value is not None:
                tag_name = f"{prefix}{key.upper()}"
                enhanced_tags[tag_name] = str(value)

        return enhanced_tags


def create_geotiff_tags(
    product: CDSEProduct,
    collection_type: str,
    band_info: list[dict[str, Any]] | None = None,
    additional_tags: dict[str, Any] | None = None,
    collection_specific: dict[str, Any] | None = None,
    converter_version: str = "1.0",
) -> dict[str, str]:
    """Convenience function to create standardized GeoTIFF tags.

    Args:
        product: CDSE product
        collection_type: Collection type identifier
        band_info: Band information list
        additional_tags: Additional custom tags
        collection_specific: Collection-specific metadata
        converter_version: Converter version

    Returns:
        Dictionary of standardized GeoTIFF tags
    """
    tagger = GeoTIFFMetadataTagger(converter_version)

    # Create base tags
    tags = tagger.create_standard_tags(
        product=product, additional_tags=additional_tags, band_info=band_info
    )

    # Add collection-specific tags
    if collection_specific:
        tags = tagger.add_collection_specific_tags(
            base_tags=tags,
            collection_type=collection_type,
            specific_metadata=collection_specific,
        )

    return tags
