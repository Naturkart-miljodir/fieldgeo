"""Global Mosaics COG processing utilities.

This module provides functionality to validate and enhance COG files
for Global Mosaics products.
"""

from pathlib import Path
from typing import Any

import rasterio
from loguru import logger

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.file_handling import FileHandler
from cdse_download.conversion.utils.geotiff_generation import (
    BandManager,
    GeoTIFFMetadataTagger,
)
from cdse_download.conversion.utils.validation import GeoTIFFValidator
from cdse_download.models.global_mosaics import GlobalMosaicsMetadata
from cdse_download.models.types import CDSEProduct


class GlobalMosaicsCOGProcessor:
    """Processes COG files for Global Mosaics products."""

    def __init__(self, options: ConversionOptions):
        """Initialize the COG processor.

        Args:
            options: Conversion options
        """
        self.options = options

    async def is_valid_cog(self, file_path: Path) -> bool:
        """Check if file is already a valid Cloud Optimized GeoTIFF.

        Args:
            file_path: Path to file to check

        Returns:
            True if file is a valid COG
        """
        try:
            validation_result = GeoTIFFValidator.validate_geotiff(
                file_path, check_cog=True
            )
            return validation_result.get("is_cog", False) and validation_result.get(
                "is_valid", False
            )
        except Exception as e:
            logger.debug(f"COG validation failed: {e}")
            return False

    async def enhance_cog_metadata(
        self,
        input_path: Path,
        output_path: Path,
        product: CDSEProduct,
        gm_metadata: GlobalMosaicsMetadata,
        band_info_list: list[dict[str, Any]],
        additional_tags: dict[str, str],
    ) -> Path:
        """Enhance existing COG with additional metadata tags.

        Args:
            input_path: Path to input COG file
            output_path: Path for enhanced output
            product: Original product information
            gm_metadata: Global Mosaics metadata
            band_info_list: List of band information
            additional_tags: Additional metadata tags

        Returns:
            Path to enhanced COG
        """
        logger.info("Enhancing COG metadata with standardized approach")

        # Copy file if different paths
        if input_path != output_path:
            FileHandler.safe_copy_file(
                input_path, output_path, overwrite=self.options.overwrite_existing
            )

        # Use standardized metadata tagger
        tagger = GeoTIFFMetadataTagger("2.0")
        tags = tagger.create_standard_tags(
            product=product,
            additional_tags=additional_tags,
            band_info=band_info_list,
        )

        # Add collection-specific tags
        collection_specific = {
            "TARGET_RESOLUTION": "NATIVE",
            "RESAMPLING_METHOD": "PRESERVED",
            "TILE_SIZE": "PRESERVED",
            "COMPRESSION": "PRESERVED",
            "BIGTIFF": "PRESERVED",
            "COG_OPTIMIZED": "VALIDATED",
        }
        tags = tagger.add_collection_specific_tags(
            base_tags=tags,
            collection_type="GLOBAL-MOSAICS",
            specific_metadata=collection_specific,
        )

        # Update metadata tags
        with rasterio.open(output_path, "r+") as dst:
            # Add comprehensive metadata tags
            dst.update_tags(**tags)

            # Add band-specific tags and descriptions using the standardized approach
            BandManager.add_band_tags(
                dataset=dst,
                band_info=band_info_list,
            )

        return output_path

    def create_global_mosaics_geotiff_tags(
        self,
        product: CDSEProduct,
        gm_metadata: GlobalMosaicsMetadata,
        converter_name: str,
    ) -> dict[str, str]:
        """Create comprehensive metadata tags for Global Mosaics GeoTIFF.

        Args:
            product: Original product information
            gm_metadata: Global Mosaics metadata
            converter_name: Name of the converter

        Returns:
            Dictionary of metadata tags
        """
        tags = {
            "AREA_OR_POINT": "Point",
            "TIFFTAG_SOFTWARE": f"cdse-download {converter_name}",
            "TIFFTAG_DATETIME": product.sensing_time.strftime("%Y:%m:%d %H:%M:%S")
            if product.sensing_time
            else "",
            # Product information
            "PRODUCT_ID": product.id,
            "PRODUCT_TITLE": getattr(product, "title", ""),
            "PLATFORM": product.platform,
            "INSTRUMENT": product.instrument,
            "PRODUCT_TYPE": product.product_type,
            "PROCESSING_LEVEL": product.processing_level,
            "COLLECTION": product.collection,
            "SENSING_TIME": product.sensing_time.isoformat()
            if product.sensing_time
            else "",
            # Global Mosaics specific metadata
            "GM_MISSION": gm_metadata.mission.value,
            "GM_TEMPORAL_FREQUENCY": gm_metadata.temporal_frequency.value,
            "GM_PRODUCT_TYPE": gm_metadata.product_type.value,
            "GM_PROCESSING_LEVEL": gm_metadata.processing_level.value,
            "GM_MOSAIC_TYPE": gm_metadata.mosaic_type.value,
            "GM_SPATIAL_RESOLUTION": gm_metadata.spatial_resolution.value,
            "GM_COORDINATE_SYSTEM": gm_metadata.coordinate_system.value,
            "GM_DATA_FORMAT": gm_metadata.data_format.value,
            "GM_VERSION": gm_metadata.version,
            "GM_TERRAIN_CORRECTION": str(gm_metadata.terrain_correction_applied),
            "TERRAIN_CORRECTION": str(gm_metadata.terrain_correction_applied),
            # Mosaic metadata
            "DATA_TYPE": "Global Mosaic",
            "MOSAIC_TYPE": f"{gm_metadata.mission.value} {gm_metadata.mosaic_type.value}",
            "TEMPORAL_FREQUENCY": gm_metadata.temporal_frequency.value,
            "SPATIAL_RESOLUTION": gm_metadata.spatial_resolution.value,
            "DATA_DESCRIPTION": f"Global {gm_metadata.mission.value} {gm_metadata.temporal_frequency.value} {gm_metadata.mosaic_type.value} mosaic",
        }

        # Add band information
        if gm_metadata.bands:
            band_list = [band.value for band in gm_metadata.bands]
            tags["BANDS"] = ",".join(band_list)
            tags["BAND_COUNT"] = str(len(gm_metadata.bands))

        # Add processing algorithm if available
        if gm_metadata.processing_algorithm:
            tags["PROCESSING_ALGORITHM"] = gm_metadata.processing_algorithm

        # Add observation count if available
        if gm_metadata.observation_count is not None:
            tags["OBSERVATION_COUNT"] = str(gm_metadata.observation_count)

        # Add cloud coverage threshold if available
        if gm_metadata.cloud_coverage_threshold is not None:
            tags["CLOUD_COVERAGE_THRESHOLD"] = str(gm_metadata.cloud_coverage_threshold)

        # Add keywords
        if gm_metadata.keywords:
            tags["KEYWORDS"] = ",".join(gm_metadata.keywords)

        return tags
