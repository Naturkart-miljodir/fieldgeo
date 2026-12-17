"""Global Mosaics validation utilities.

This module provides functionality to validate Global Mosaics products
after conversion.
"""

from pathlib import Path

import rasterio
from loguru import logger

from cdse_download.conversion.utils.validation import GeoTIFFValidator
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.global_mosaics import (
    GlobalMosaicsMetadata,
    GlobalMosaicsMission,
)
from cdse_download.models.types import CDSEProduct
from cdse_download.conversion.global_mosaics.metadata_extractor import (
    GlobalMosaicsMetadataExtractor,
)


class GlobalMosaicsValidator:
    """Validates Global Mosaics products after conversion."""

    def __init__(self, output_format: str = "COG", compress_output: bool = False):
        """Initialize the validator.

        Args:
            output_format: Expected output format
            compress_output: Whether compression was applied
        """
        self.output_format = output_format
        self.compress_output = compress_output

    async def validate_converted_output(
        self,
        output_path: Path,
        original_product: CDSEProduct,
    ) -> bool:
        """Validate converted Global Mosaics output file.

        Args:
            output_path: Path to converted file
            original_product: Original product for comparison

        Returns:
            True if validation passes

        Raises:
            CDSEValidationError: If validation fails
        """
        try:
            # Check if file exists
            if not output_path.exists():
                raise CDSEValidationError(f"Output file does not exist: {output_path}")

            # Validate GeoTIFF structure and COG compliance
            validation_result = GeoTIFFValidator.validate_geotiff(
                output_path, check_cog=True
            )

            if not validation_result["is_valid"]:
                raise CDSEValidationError(
                    f"Invalid GeoTIFF: {validation_result['errors']}"
                )

            if not validation_result["is_geotiff"]:
                raise CDSEValidationError("Output is not a valid GeoTIFF")

            # Check basic properties
            with rasterio.open(output_path) as src:
                if src.count == 0:
                    raise CDSEValidationError("Output GeoTIFF has no bands")

                if src.width == 0 or src.height == 0:
                    raise CDSEValidationError("Output GeoTIFF has invalid dimensions")

                if src.crs is None:
                    raise CDSEValidationError("Output GeoTIFF has no CRS information")

                # Check for valid mosaic data
                first_band = src.read(1, masked=True)
                if first_band.mask.all():
                    raise CDSEValidationError(
                        "Output GeoTIFF contains only nodata values"
                    )

                # Check data type and range based on mission
                metadata_extractor = GlobalMosaicsMetadataExtractor()
                gm_metadata = self._detect_global_mosaics_metadata(
                    output_path, original_product, metadata_extractor
                )

                if gm_metadata.mission == GlobalMosaicsMission.SENTINEL_1:
                    # SAR data should be in reasonable backscatter range
                    valid_data = first_band.compressed()
                    if len(valid_data) > 0:
                        min_val = valid_data.min()
                        max_val = valid_data.max()
                        if min_val < -50 or max_val > 20:
                            logger.warning(
                                f"SAR backscatter values outside expected range (-50 to 20 dB): {min_val} to {max_val}"
                            )

                elif gm_metadata.mission == GlobalMosaicsMission.SENTINEL_2:
                    # Optical data should be in reasonable reflectance range
                    valid_data = first_band.compressed()
                    if len(valid_data) > 0:
                        min_val = valid_data.min()
                        max_val = valid_data.max()
                        if min_val < 0 or max_val > 10000:
                            logger.warning(
                                f"Optical reflectance values outside expected range (0 to 10000): {min_val} to {max_val}"
                            )

                # Check standardized format requirements
                if self.output_format.upper() == "COG":
                    # Check tiling requirements (256x256 tiles)
                    if not src.profile.get("tiled", False):
                        raise CDSEValidationError("Output is not tiled as required")

                    blockxsize = src.profile.get("blockxsize", 0)
                    blockysize = src.profile.get("blockysize", 0)
                    if blockxsize != 256 or blockysize != 256:
                        raise CDSEValidationError(
                            f"Incorrect tile size: expected 256x256, got {blockxsize}x{blockysize}"
                        )

                    # Check compression
                    compress_type = src.profile.get("compress")
                    if self.compress_output and compress_type != "lzw":
                        raise CDSEValidationError(
                            f"Expected LZW compression, got {compress_type}"
                        )

                    # Check BigTIFF (for files > 4GB)
                    file_size = output_path.stat().st_size
                    if file_size > 4 * 1024 * 1024 * 1024:  # 4GB
                        bigtiff_enabled = src.profile.get("bigtiff", False)
                        if not bigtiff_enabled:
                            logger.warning("BigTIFF not enabled for large file")

                    # Check overviews
                    if not src.overviews(1):
                        logger.warning("No overviews found - may impact performance")

                    # Check COG compliance
                    if not validation_result.get("is_cog", False):
                        logger.warning(
                            "Output is not COG compliant, but validation passed"
                        )

            logger.info(f"Global Mosaics validation passed for {output_path}")
            logger.debug(
                f"Output dimensions: {validation_result.get('width', 'unknown')}x{validation_result.get('height', 'unknown')}, "
                f"bands: {validation_result.get('band_count', 'unknown')}, "
                f"CRS: {validation_result.get('projection', 'unknown')}"
            )

            return True

        except Exception as e:
            raise CDSEValidationError(
                f"Global Mosaics output validation failed: {e}"
            ) from e

    def _detect_global_mosaics_metadata(
        self,
        file_path: Path,
        product: CDSEProduct,
        metadata_extractor: GlobalMosaicsMetadataExtractor,
    ) -> GlobalMosaicsMetadata:
        """Detect Global Mosaics metadata from file and product information.

        Args:
            file_path: Path to Global Mosaics file
            product: CDSE product information
            metadata_extractor: Metadata extractor instance

        Returns:
            GlobalMosaicsMetadata object with detected parameters
        """
        try:
            from cdse_download.models.global_mosaics import (
                GlobalMosaicsDataFormat,
                GlobalMosaicsMetadata,
                GlobalMosaicsMission,
                GlobalMosaicsTemporalFrequency,
                GlobalMosaicsProductType,
                GlobalMosaicsProcessingLevel,
                GlobalMosaicsMosaicType,
                GlobalMosaicsResolution,
                GlobalMosaicsCoordinateSystem,
            )
            from cdse_download.conversion.global_mosaics.band_detector import (
                GlobalMosaicsBandDetector,
            )

            # Extract metadata components from product
            mission = metadata_extractor.extract_mission(product)
            temporal_frequency = metadata_extractor.extract_temporal_frequency(product)
            product_type = metadata_extractor.extract_global_mosaics_product_type(
                product
            )
            processing_level = metadata_extractor.extract_processing_level(product)
            mosaic_type = metadata_extractor.extract_mosaic_type(product)
            spatial_resolution = metadata_extractor.extract_spatial_resolution(product)
            coordinate_system = metadata_extractor.extract_coordinate_system(product)
            data_format = GlobalMosaicsDataFormat(
                metadata_extractor.extract_product_format(product)
            )

            # Analyze mosaic data from file
            band_detector = GlobalMosaicsBandDetector()
            bands = band_detector.detect_bands(file_path, mission)

            # Extract version and processing details
            version = metadata_extractor.extract_version(product)
            processing_algorithm = metadata_extractor.extract_processing_algorithm(
                product
            )

            # Extract temporal and quality information
            observation_count = band_detector.extract_observation_count(file_path)
            cloud_coverage_threshold = metadata_extractor.extract_cloud_threshold(
                product
            )

            # Extract platform and instrument information
            platform = metadata_extractor.extract_platform(product)
            instrument = metadata_extractor.extract_instrument(product)

            return GlobalMosaicsMetadata(
                mission=mission,
                temporal_frequency=temporal_frequency,
                product_type=product_type,
                processing_level=processing_level,
                mosaic_type=mosaic_type,
                spatial_resolution=spatial_resolution,
                coordinate_system=coordinate_system,
                data_format=data_format,
                version=version,
                bands=bands,
                platform=platform,
                instrument=instrument,
                processing_algorithm=processing_algorithm,
                observation_count=observation_count,
                cloud_coverage_threshold=cloud_coverage_threshold,
                terrain_correction_applied=True,  # Global mosaics are terrain corrected
                keywords=metadata_extractor.extract_keywords(product),
            )

        except Exception as e:
            logger.warning(f"Failed to detect complete Global Mosaics metadata: {e}")
            # Return minimal metadata with defaults
            return GlobalMosaicsMetadata(
                mission=GlobalMosaicsMission.MULTISENSOR,
                temporal_frequency=GlobalMosaicsTemporalFrequency.MONTHLY,
                product_type=GlobalMosaicsProductType.GLOBAL_MOSAICS,
                processing_level=GlobalMosaicsProcessingLevel.LEVEL3,
                mosaic_type=GlobalMosaicsMosaicType.MONTHLY,
                spatial_resolution=GlobalMosaicsResolution.RES_20M,
                coordinate_system=GlobalMosaicsCoordinateSystem.EPSG_4326,
                data_format=GlobalMosaicsDataFormat.COG,
                version="1.0",
            )
