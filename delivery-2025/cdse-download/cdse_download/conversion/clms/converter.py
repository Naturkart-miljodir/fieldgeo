"""CLMS converter core functionality.

This module contains the main CLMSConverter class and core conversion functionality.
"""

from pathlib import Path
from typing import Any

from loguru import logger

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.clms.metadata_detector import (
    detect_clms_metadata,
    _analyze_file_resolution,
)
from cdse_download.conversion.clms.raster_processor import (
    convert_raster_data,
    _is_categorical_data,
    _get_band_description,
)
from cdse_download.conversion.clms.vector_processor import convert_vector_data
from cdse_download.conversion.clms.classification import (
    load_land_cover_classes,
    load_vegetation_indices,
)
from cdse_download.conversion.clms.validation import (
    generate_clms_metadata_json,
    validate_converted_output,
)
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class CLMSConverter(BaseConverter):
    """Converter for CLMS products with native resolution/projection preservation.

    Handles format conversion for:
    - Raster products (GeoTIFF) - preserves native resolution and projection
    - Vector products (Shapefile) - converts to GeoPackage
    - High Resolution Layers (HRL) - forest, imperviousness, grassland, water/wetness
    - CORINE Land Cover (CLC) - 44-class classification
    - Biophysical parameters - NDVI, LAI, FAPAR, etc.
    - Pan-European and Global products
    - Seasonal and multi-temporal datasets
    - COG optimization for raster data while preserving native characteristics
    """

    def __init__(self, options: ConversionOptions, progress_callback: Any = None):
        """Initialize CLMS converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        super().__init__(options, progress_callback)
        self.supported_raster_formats = ["GeoTIFF", "TIFF"]
        self.supported_vector_formats = ["Shapefile", "ESRI Shapefile"]
        self.land_cover_classes = load_land_cover_classes()
        self.vegetation_indices = load_vegetation_indices()

    @property
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""
        return self.supported_raster_formats + self.supported_vector_formats

    @property
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""
        return ["GeoTIFF", "COG", "GPKG"]

    @property
    def converter_name(self) -> str:
        """Get the converter name/identifier."""
        return "CLMSConverter"

    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """
        # Check for vector format indicators
        if hasattr(product, "assets") and product.assets:
            for asset in product.assets.values():
                if hasattr(asset, "media_type"):
                    if "shapefile" in asset.media_type.lower():
                        return "Shapefile"
                    if "vector" in asset.media_type.lower():
                        return "Shapefile"
                if hasattr(asset, "href"):
                    if ".shp" in asset.href.lower():
                        return "Shapefile"

        # Check product type for format indicators
        product_type = getattr(product, "product_type", "").upper()
        if any(
            vec_indicator in product_type
            for vec_indicator in ["VECTOR", "SHAPE", "POLYGON"]
        ):
            return "Shapefile"

        # Check title for format indicators
        if hasattr(product, "title") and product.title:
            title_upper = product.title.upper()
            if any(
                vec_indicator in title_upper
                for vec_indicator in ["VECTOR", "SHAPE", "POLYGON"]
            ):
                return "Shapefile"

        # Default to GeoTIFF for CLMS products
        return "GeoTIFF"

    def _get_output_extension(self) -> str:
        """Get file extension for output format.

        Returns:
            File extension including the dot
        """
        if self.options.output_format.upper() == "GPKG":
            return ".gpkg"
        return ".tif"

    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single CLMS product to the target format.

        Args:
            product: CDSE product to convert
            input_path: Path to input file/directory
            output_path: Path for output file/directory

        Returns:
            Path to converted output

        Raises:
            CDSEError: If conversion fails
        """
        logger.info(f"Converting CLMS product {product.id}")

        try:
            # Validate input file
            if not input_path.exists():
                raise CDSEValidationError(f"Input file not found: {input_path}")

            # Detect CLMS metadata
            clms_metadata = detect_clms_metadata(input_path, product)
            logger.info(
                f"Detected CLMS metadata: {clms_metadata.data_category.value} category, "
                f"{clms_metadata.product_type.value} type, "
                f"{clms_metadata.spatial_resolution.value} resolution"
            )

            # Determine input format
            input_format = self._extract_product_format(product)
            logger.info(f"Input format detected: {input_format}")

            # Convert based on format
            if input_format in self.supported_vector_formats:
                converted_path = await convert_vector_data(
                    input_path, output_path, product, clms_metadata
                )
            else:
                converted_path = await convert_raster_data(
                    input_path, output_path, product, clms_metadata, self.options
                )

            # Generate comprehensive metadata JSON
            if self.options.preserve_metadata:
                await generate_clms_metadata_json(
                    converted_path, product, clms_metadata
                )

            logger.info(
                f"Successfully converted CLMS product {product.id} to {converted_path}"
            )
            return converted_path

        except Exception as e:
            raise CDSEError(f"Failed to convert CLMS product {product.id}: {e}") from e

    async def validate_converted_output(
        self,
        output_path: Path,
        original_product: CDSEProduct,
    ) -> bool:
        """Validate converted CLMS output file.

        Args:
            output_path: Path to converted file
            original_product: Original product for comparison

        Returns:
            True if validation passes

        Raises:
            CDSEValidationError: If validation fails
        """
        return await validate_converted_output(output_path, original_product)

    def _detect_clms_metadata(self, file_path: Path, product: CDSEProduct):
        """Detect CLMS metadata from file and product information.

        Args:
            file_path: Path to CLMS file
            product: CDSE product information

        Returns:
            CLMSMetadata object with detected parameters
        """
        return detect_clms_metadata(file_path, product)

    def _analyze_file_resolution(self, file_path: Path):
        """Analyze file to determine spatial resolution.

        Args:
            file_path: Path to file

        Returns:
            CLMSResolution if detected, None otherwise
        """
        return _analyze_file_resolution(file_path)

    def _is_categorical_data(self, clms_metadata):
        """Check if data is categorical (for compression optimization).

        Args:
            clms_metadata: CLMS metadata

        Returns:
            True if data is categorical
        """
        return _is_categorical_data(clms_metadata)

    def _get_band_description(self, clms_metadata, band_index: int):
        """Get descriptive band name for CLMS data.

        Args:
            clms_metadata: CLMS metadata
            band_index: Band index (1-based)

        Returns:
            Band description
        """
        return _get_band_description(clms_metadata, band_index)
