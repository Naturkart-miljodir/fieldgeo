"""Global Mosaics metadata generation utilities.

This module provides functionality to generate comprehensive metadata
for Global Mosaics products.
"""

from pathlib import Path
from typing import Any

import rasterio
from loguru import logger

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.metadata_extraction import MetadataExtractor
from cdse_download.models.global_mosaics import (
    GlobalMosaicsMetadata,
    GlobalMosaicsMission,
    GlobalMosaicsTemporalFrequency,
)
from cdse_download.models.types import CDSEProduct


class GlobalMosaicsMetadataGenerator:
    """Generates comprehensive metadata for Global Mosaics products."""

    def __init__(self, options: ConversionOptions, conversion_metadata: dict[str, Any]):
        """Initialize the metadata generator.

        Args:
            options: Conversion options
            conversion_metadata: Conversion metadata
        """
        self.options = options
        self.conversion_metadata = conversion_metadata

    async def generate_global_mosaics_metadata_json(
        self,
        output_path: Path,
        product: CDSEProduct,
        gm_metadata: GlobalMosaicsMetadata,
    ) -> None:
        """Generate comprehensive JSON metadata for the converted Global Mosaics file.

        Args:
            output_path: Path to output GeoTIFF
            product: Original product information
            gm_metadata: Global Mosaics metadata
        """
        try:
            # Extract spatial metadata from the converted file
            spatial_metadata = self._extract_spatial_metadata(output_path)

            # Create comprehensive metadata
            metadata = {
                "conversion_info": self.conversion_metadata,
                "product_info": {
                    "id": product.id,
                    "title": getattr(product, "title", ""),
                    "platform": product.platform,
                    "instrument": product.instrument,
                    "product_type": product.product_type,
                    "processing_level": product.processing_level,
                    "sensing_time": product.sensing_time.isoformat()
                    if product.sensing_time
                    else None,
                    "collection": product.collection,
                },
                "global_mosaics_metadata": gm_metadata.to_dict(),
                "spatial_info": spatial_metadata,
                "mosaic_info": self._generate_mosaic_metadata(gm_metadata),
                "bands_info": self._generate_bands_metadata(gm_metadata),
                "temporal_info": self._generate_temporal_metadata(gm_metadata),
                "quality_info": self._generate_quality_metadata(gm_metadata),
                "coordinate_system": {
                    "spatial_reference_system": gm_metadata.coordinate_system.value,
                    "spatial_resolution": gm_metadata.spatial_resolution.value,
                    "grid_system": "Regular grid",
                    "terrain_correction": gm_metadata.terrain_correction_applied,
                },
            }

            # Save metadata as JSON
            metadata_path = output_path.with_suffix(".json")
            MetadataExtractor.save_metadata_as_json(metadata, metadata_path)
            logger.info(f"Generated Global Mosaics metadata JSON: {metadata_path}")

        except Exception as e:
            logger.warning(f"Failed to generate Global Mosaics metadata JSON: {e}")

    def _extract_spatial_metadata(self, geotiff_path: Path) -> dict[str, Any]:
        """Extract spatial metadata from GeoTIFF.

        Args:
            geotiff_path: Path to GeoTIFF file

        Returns:
            Dictionary with spatial metadata
        """
        try:
            with rasterio.open(geotiff_path) as src:
                bounds = src.bounds
                return {
                    "width": src.width,
                    "height": src.height,
                    "count": src.count,
                    "dtype": str(src.dtypes[0]),
                    "crs": str(src.crs),
                    "crs_epsg": src.crs.to_epsg() if src.crs else None,
                    "transform": list(src.transform),
                    "bounds": {
                        "west": bounds.left,
                        "south": bounds.bottom,
                        "east": bounds.right,
                        "north": bounds.top,
                    },
                    "center": {
                        "longitude": (bounds.left + bounds.right) / 2,
                        "latitude": (bounds.bottom + bounds.top) / 2,
                    },
                    "pixel_size": {
                        "x": abs(src.transform[0]),
                        "y": abs(src.transform[4]),
                    },
                    "units": src.crs.linear_units if src.crs else "degrees",
                    "nodata": src.nodata,
                }
        except Exception as e:
            logger.warning(f"Failed to extract spatial metadata: {e}")
            return {}

    def _generate_mosaic_metadata(
        self, gm_metadata: GlobalMosaicsMetadata
    ) -> dict[str, Any]:
        """Generate mosaic-specific metadata.

        Args:
            gm_metadata: Global Mosaics metadata

        Returns:
            Dictionary with mosaic metadata
        """
        mosaic_info = {
            "mission": gm_metadata.mission.value,
            "mosaic_type": gm_metadata.mosaic_type.value,
            "temporal_frequency": gm_metadata.temporal_frequency.value,
            "spatial_resolution": gm_metadata.spatial_resolution.value,
            "data_format": gm_metadata.data_format.value,
            "version": gm_metadata.version,
            "terrain_correction_applied": gm_metadata.terrain_correction_applied,
        }

        # Add processing algorithm if available
        if gm_metadata.processing_algorithm:
            mosaic_info["processing_algorithm"] = gm_metadata.processing_algorithm

        # Add observation count if available
        if gm_metadata.observation_count is not None:
            mosaic_info["observation_count"] = gm_metadata.observation_count

        # Add cloud coverage threshold if available
        if gm_metadata.cloud_coverage_threshold is not None:
            mosaic_info["cloud_coverage_threshold"] = (
                gm_metadata.cloud_coverage_threshold
            )

        # Add keywords
        if gm_metadata.keywords:
            mosaic_info["keywords"] = gm_metadata.keywords

        return mosaic_info

    def _generate_bands_metadata(
        self, gm_metadata: GlobalMosaicsMetadata
    ) -> dict[str, Any]:
        """Generate bands-specific metadata.

        Args:
            gm_metadata: Global Mosaics metadata

        Returns:
            Dictionary with bands metadata
        """
        from cdse_download.conversion.global_mosaics.band_detector import (
            GlobalMosaicsBandDetector,
        )

        band_detector = GlobalMosaicsBandDetector()

        bands_info = {
            "band_count": len(gm_metadata.bands),
            "bands": [
                {
                    "name": band.value,
                    "description": band_detector.get_band_description(band),
                    "mission": gm_metadata.mission.value,
                }
                for band in gm_metadata.bands
            ],
        }

        # Add mission-specific information
        if gm_metadata.mission == GlobalMosaicsMission.SENTINEL_1:
            bands_info["data_type"] = "Radar backscatter"
            bands_info["units"] = "dB"
            bands_info["polarizations"] = [
                band.value
                for band in gm_metadata.bands
                if band.value in ["VV", "VH", "HH", "HV"]
            ]
        elif gm_metadata.mission == GlobalMosaicsMission.SENTINEL_2:
            bands_info["data_type"] = "Optical reflectance"
            bands_info["units"] = "Digital Numbers"
            bands_info["spectral_bands"] = [
                band.value
                for band in gm_metadata.bands
                if band.value in ["B02", "B03", "B04", "B08"]
            ]

        return bands_info

    def _generate_temporal_metadata(
        self, gm_metadata: GlobalMosaicsMetadata
    ) -> dict[str, Any]:
        """Generate temporal metadata.

        Args:
            gm_metadata: Global Mosaics metadata

        Returns:
            Dictionary with temporal metadata
        """
        temporal_info = {
            "temporal_frequency": gm_metadata.temporal_frequency.value,
            "composite_type": gm_metadata.mosaic_type.value,
        }

        # Add frequency-specific information
        if gm_metadata.temporal_frequency == GlobalMosaicsTemporalFrequency.MONTHLY:
            temporal_info["composite_period"] = "1 month"
            temporal_info["update_frequency"] = "Monthly"
        elif gm_metadata.temporal_frequency == GlobalMosaicsTemporalFrequency.QUARTERLY:
            temporal_info["composite_period"] = "3 months"
            temporal_info["update_frequency"] = "Quarterly"
        elif gm_metadata.temporal_frequency == GlobalMosaicsTemporalFrequency.SEASONAL:
            temporal_info["composite_period"] = "Seasonal"
            temporal_info["update_frequency"] = "Seasonal"

        return temporal_info

    def _generate_quality_metadata(
        self, gm_metadata: GlobalMosaicsMetadata
    ) -> dict[str, Any]:
        """Generate quality and processing metadata.

        Args:
            gm_metadata: Global Mosaics metadata

        Returns:
            Dictionary with quality metadata
        """
        quality_info = {
            "processing_level": gm_metadata.processing_level.value,
            "data_source": f"{gm_metadata.platform} {gm_metadata.instrument}",
            "spatial_resolution": gm_metadata.spatial_resolution.value,
            "temporal_frequency": gm_metadata.temporal_frequency.value,
            "terrain_correction_applied": gm_metadata.terrain_correction_applied,
            "format_compliance": {
                "cog_compliant": True,
                "tiled": True,
                "overviews": True,
                "compression": "LZW" if self.options.compress_output else None,
                "multi_band_preserved": True,
            },
        }

        # Add processing algorithm if available
        if gm_metadata.processing_algorithm:
            quality_info["processing_algorithm"] = gm_metadata.processing_algorithm

        # Add observation count if available
        if gm_metadata.observation_count is not None:
            quality_info["observation_count"] = gm_metadata.observation_count

        # Add cloud coverage threshold if available
        if gm_metadata.cloud_coverage_threshold is not None:
            quality_info["cloud_coverage_threshold"] = (
                gm_metadata.cloud_coverage_threshold
            )

        # Add mission-specific quality information
        if gm_metadata.mission == GlobalMosaicsMission.SENTINEL_1:
            quality_info["radiometric_accuracy"] = "±1 dB"
            quality_info["geometric_accuracy"] = "±5 m"
        elif gm_metadata.mission == GlobalMosaicsMission.SENTINEL_2:
            quality_info["radiometric_accuracy"] = "±5%"
            quality_info["geometric_accuracy"] = "±2 m"

        return quality_info
