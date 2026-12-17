"""Global Mosaics format validation converter.

This module provides the main GlobalMosaicsConverter class that coordinates
the conversion of Global Mosaics products to validated COG format.
"""

from pathlib import Path
from typing import Any

from loguru import logger

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.global_mosaics.band_detector import (
    GlobalMosaicsBandDetector,
)
from cdse_download.conversion.global_mosaics.cog_processor import (
    GlobalMosaicsCOGProcessor,
)
from cdse_download.conversion.global_mosaics.geotiff_creator import (
    GlobalMosaicsGeoTIFFCreator,
)
from cdse_download.conversion.global_mosaics.metadata_extractor import (
    GlobalMosaicsMetadataExtractor,
)
from cdse_download.conversion.global_mosaics.metadata_generator import (
    GlobalMosaicsMetadataGenerator,
)
from cdse_download.conversion.global_mosaics.validation import GlobalMosaicsValidator
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.global_mosaics import (
    GlobalMosaicsDataFormat,
    GlobalMosaicsMetadata,
    GlobalMosaicsMission,
    GlobalMosaicsMosaicType,
    GlobalMosaicsProcessingLevel,
    GlobalMosaicsProductType,
    GlobalMosaicsResolution,
    GlobalMosaicsCoordinateSystem,
    GlobalMosaicsTemporalFrequency,
)
from cdse_download.models.types import CDSEProduct


class GlobalMosaicsConverter(BaseConverter):
    """Converter for Global Mosaics products to validated and optimized COG format.

    Handles format validation and optimization for:
    - Sentinel-1 monthly backscatter mosaics (VV, VH, HH, HV polarizations)
    - Sentinel-2 quarterly cloudless optical mosaics (B02, B03, B04, B08, observations)
    - COG validation and optimization with proper overviews and tiling
    - Multi-band structure preservation for RGB/multispectral data
    - Temporal composite information extraction
    - Global coverage with appropriate coordinate systems
    """

    def __init__(self, options: ConversionOptions, progress_callback: Any = None):
        """Initialize Global Mosaics converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        super().__init__(options, progress_callback)
        self.supported_missions = ["sentinel-1", "sentinel-2", "multisensor"]
        self.supported_temporal_frequencies = ["monthly", "quarterly", "seasonal"]
        self.supported_mosaic_types = [
            "iw",
            "dh",
            "backscatter",
            "cloudless",
            "quarterly",
            "optical",
            "monthly",
            "terrain_corrected",
        ]
        self.supported_bands = {
            "sentinel-1": ["VV", "VH", "HH", "HV", "sigma0"],
            "sentinel-2": ["B02", "B03", "B04", "B08", "observations"],
        }

        # Initialize component processors
        self.metadata_extractor = GlobalMosaicsMetadataExtractor()
        self.band_detector = GlobalMosaicsBandDetector()
        self.cog_processor = GlobalMosaicsCOGProcessor(options)
        self.geotiff_creator = GlobalMosaicsGeoTIFFCreator(options)
        self.metadata_generator = None  # Will be initialized during conversion
        self.validator = GlobalMosaicsValidator(
            options.output_format, options.compress_output
        )

    @property
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""
        return ["COG", "GeoTIFF", "TIFF"]

    @property
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""
        return ["COG", "GeoTIFF"]

    @property
    def converter_name(self) -> str:
        """Get the converter name/identifier."""
        return "GlobalMosaicsConverter"

    def _get_output_extension(self) -> str:
        """Get file extension for output format.

        Returns:
            File extension including the dot
        """
        return ".tif"

    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """
        return self.metadata_extractor.extract_product_format(product)

    # Compatibility methods for testing - delegate to appropriate modules
    def _extract_mission(self, product: CDSEProduct) -> GlobalMosaicsMission:
        """Extract mission from product information."""
        return self.metadata_extractor.extract_mission(product)

    def _extract_temporal_frequency(
        self, product: CDSEProduct
    ) -> GlobalMosaicsTemporalFrequency:
        """Extract temporal frequency from product information."""
        return self.metadata_extractor.extract_temporal_frequency(product)

    def _extract_spatial_resolution(
        self, product: CDSEProduct
    ) -> GlobalMosaicsResolution:
        """Extract spatial resolution from product information."""
        return self.metadata_extractor.extract_spatial_resolution(product)

    def _extract_coordinate_system(
        self, product: CDSEProduct
    ) -> GlobalMosaicsCoordinateSystem:
        """Extract coordinate system from product information."""
        return self.metadata_extractor.extract_coordinate_system(product)

    def _detect_bands(self, file_path: Path, mission: GlobalMosaicsMission) -> list:
        """Detect available bands from file and mission information."""
        return self.band_detector.detect_bands(file_path, mission)

    async def _is_valid_cog(self, file_path: Path) -> bool:
        """Check if file is already a valid Cloud Optimized GeoTIFF."""
        return await self.cog_processor.is_valid_cog(file_path)

    def _get_band_description(self, band) -> str:
        """Get description for a specific band."""
        return self.band_detector.get_band_description(band)

    def _create_global_mosaics_geotiff_tags(
        self, product: CDSEProduct, gm_metadata: GlobalMosaicsMetadata
    ) -> dict[str, str]:
        """Create comprehensive metadata tags for Global Mosaics GeoTIFF."""
        return self.cog_processor.create_global_mosaics_geotiff_tags(
            product, gm_metadata, self.converter_name
        )

    def _generate_mosaic_metadata(
        self, gm_metadata: GlobalMosaicsMetadata
    ) -> dict[str, Any]:
        """Generate mosaic-specific metadata."""
        # Initialize metadata generator if needed
        if self.metadata_generator is None:
            self.metadata_generator = GlobalMosaicsMetadataGenerator(self.options, {})
        return self.metadata_generator._generate_mosaic_metadata(gm_metadata)

    def _generate_bands_metadata(
        self, gm_metadata: GlobalMosaicsMetadata
    ) -> dict[str, Any]:
        """Generate bands-specific metadata."""
        # Initialize metadata generator if needed
        if self.metadata_generator is None:
            self.metadata_generator = GlobalMosaicsMetadataGenerator(self.options, {})
        return self.metadata_generator._generate_bands_metadata(gm_metadata)

    def _generate_temporal_metadata(
        self, gm_metadata: GlobalMosaicsMetadata
    ) -> dict[str, Any]:
        """Generate temporal metadata."""
        # Initialize metadata generator if needed
        if self.metadata_generator is None:
            self.metadata_generator = GlobalMosaicsMetadataGenerator(self.options, {})
        return self.metadata_generator._generate_temporal_metadata(gm_metadata)

    def _generate_quality_metadata(
        self, gm_metadata: GlobalMosaicsMetadata
    ) -> dict[str, Any]:
        """Generate quality and processing metadata."""
        # Initialize metadata generator if needed
        if self.metadata_generator is None:
            self.metadata_generator = GlobalMosaicsMetadataGenerator(self.options, {})
        return self.metadata_generator._generate_quality_metadata(gm_metadata)

    def _extract_spatial_metadata(self, geotiff_path: Path) -> dict[str, Any]:
        """Extract spatial metadata from GeoTIFF."""
        # Initialize metadata generator if needed
        if self.metadata_generator is None:
            self.metadata_generator = GlobalMosaicsMetadataGenerator(self.options, {})
        return self.metadata_generator._extract_spatial_metadata(geotiff_path)

    def _detect_global_mosaics_metadata(
        self, file_path: Path, product: CDSEProduct
    ) -> GlobalMosaicsMetadata:
        """Detect Global Mosaics metadata from file and product information.

        Args:
            file_path: Path to Global Mosaics file
            product: CDSE product information

        Returns:
            GlobalMosaicsMetadata object with detected parameters
        """
        try:
            # Extract metadata components from product
            mission = self.metadata_extractor.extract_mission(product)
            temporal_frequency = self.metadata_extractor.extract_temporal_frequency(
                product
            )
            product_type = self.metadata_extractor.extract_global_mosaics_product_type(
                product
            )
            processing_level = self.metadata_extractor.extract_processing_level(product)
            mosaic_type = self.metadata_extractor.extract_mosaic_type(product)
            spatial_resolution = self.metadata_extractor.extract_spatial_resolution(
                product
            )
            coordinate_system = self.metadata_extractor.extract_coordinate_system(
                product
            )
            data_format = GlobalMosaicsDataFormat(
                self.metadata_extractor.extract_product_format(product)
            )

            # Analyze mosaic data from file
            bands = self.band_detector.detect_bands(file_path, mission)

            # Extract version and processing details
            version = self.metadata_extractor.extract_version(product)
            processing_algorithm = self.metadata_extractor.extract_processing_algorithm(
                product
            )

            # Extract temporal and quality information
            observation_count = self.band_detector.extract_observation_count(file_path)
            cloud_coverage_threshold = self.metadata_extractor.extract_cloud_threshold(
                product
            )

            # Extract platform and instrument information
            platform = self.metadata_extractor.extract_platform(product)
            instrument = self.metadata_extractor.extract_instrument(product)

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
                keywords=self.metadata_extractor.extract_keywords(product),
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

    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single Global Mosaics product to validated COG format.

        Args:
            product: CDSE product to convert
            input_path: Path to input file
            output_path: Path for output GeoTIFF

        Returns:
            Path to converted output

        Raises:
            CDSEError: If conversion fails
        """
        logger.info(f"Converting Global Mosaics product {product.id}")

        try:
            # Validate input file
            if not input_path.exists():
                raise CDSEValidationError(f"Input file not found: {input_path}")

            # Detect Global Mosaics metadata
            gm_metadata = self._detect_global_mosaics_metadata(input_path, product)
            logger.info(
                f"Detected Global Mosaics metadata: {gm_metadata.mission.value} mission, "
                f"{gm_metadata.temporal_frequency.value} frequency, {gm_metadata.mosaic_type.value} type"
            )

            # Create band information
            band_info_list = self.band_detector.create_band_info_list(
                gm_metadata.bands, gm_metadata.mission, gm_metadata.spatial_resolution
            )

            # Create additional tags
            additional_tags = self.cog_processor.create_global_mosaics_geotiff_tags(
                product, gm_metadata, self.converter_name
            )

            # Check if input is already a valid COG
            if await self.cog_processor.is_valid_cog(input_path):
                logger.info(
                    "Input is already a valid COG, performing validation and metadata enhancement"
                )
                converted_path = await self.cog_processor.enhance_cog_metadata(
                    input_path,
                    output_path,
                    product,
                    gm_metadata,
                    band_info_list,
                    additional_tags,
                )
            else:
                # Convert to COG-compliant GeoTIFF with optimization
                converted_path = await self.geotiff_creator.convert_to_cog(
                    input_path,
                    output_path,
                    product,
                    gm_metadata,
                    band_info_list,
                    additional_tags,
                )

            # Generate comprehensive metadata JSON
            if self.options.preserve_metadata:
                # Initialize metadata generator with current conversion metadata
                if self.metadata_generator is None:
                    self.metadata_generator = GlobalMosaicsMetadataGenerator(
                        self.options, self.get_conversion_metadata(product)
                    )
                await self.metadata_generator.generate_global_mosaics_metadata_json(
                    converted_path, product, gm_metadata
                )

            logger.info(
                f"Successfully converted Global Mosaics product {product.id} to {converted_path}"
            )
            return converted_path

        except Exception as e:
            raise CDSEError(
                f"Failed to convert Global Mosaics product {product.id}: {e}"
            ) from e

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
        return await self.validator.validate_converted_output(
            output_path, original_product
        )
