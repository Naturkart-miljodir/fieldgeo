"""Sentinel-1 SAFE to GeoTIFF converter.

This module provides conversion functionality for Sentinel-1 SAFE archives,
handling different product types (GRD, RTC, SLC), polarizations, and metadata
extraction while generating COG-compliant GeoTIFF outputs.
"""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import rasterio
import rasterio.features
import rasterio.warp
from loguru import logger

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.file_handling import FileHandler
from cdse_download.conversion.utils.geotiff_generation import BandManager
from cdse_download.conversion.utils.geotiff_generation import (
    create_standardized_geotiff,
)
from cdse_download.conversion.utils.geotiff_generation import DataType
from cdse_download.conversion.utils.metadata_extraction import MetadataExtractor
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class Sentinel1Converter(BaseConverter):
    """Converter for Sentinel-1 SAFE archives to GeoTIFF format.

    Supports:
    - GRD, RTC, and SLC product types (SLC maps to GRD in CDSE)
    - Single and dual polarization (VV, VH, HH, HV)
    - COG-compliant output generation
    - Comprehensive metadata extraction
    """

    def __init__(self, options: ConversionOptions, progress_callback: Any = None):
        """Initialize Sentinel-1 converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        super().__init__(options, progress_callback)
        self.supported_polarizations = ["VV", "VH", "HH", "HV"]
        self.supported_product_types = ["GRD", "RTC", "SLC"]

    @property
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""
        return ["SAFE"]

    @property
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""
        return ["GeoTIFF", "COG"]

    @property
    def converter_name(self) -> str:
        """Get the converter name/identifier."""
        return "Sentinel1Converter"

    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """
        # For Sentinel-1, products are always SAFE format
        if product.platform.upper().startswith("SENTINEL-1"):
            return "SAFE"
        return "UNKNOWN"

    def _get_output_extension(self) -> str:
        """Get file extension for output format.

        Returns:
            File extension including the dot
        """
        return ".tif"

    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single Sentinel-1 product to GeoTIFF.

        Args:
            product: CDSE product to convert
            input_path: Path to input SAFE archive
            output_path: Path for output GeoTIFF

        Returns:
            Path to converted output

        Raises:
            CDSEError: If conversion fails
        """
        logger.info(f"Converting Sentinel-1 product {product.id}")

        try:
            # Extract SAFE archive if needed
            safe_path = await self._extract_safe_archive(input_path)

            # Validate SAFE structure
            self._validate_sentinel1_safe(safe_path)

            # Extract measurement data files
            measurement_files = self._find_measurement_files(safe_path)
            if not measurement_files:
                raise CDSEValidationError(f"No measurement files found in {safe_path}")

            # Determine polarizations available
            polarization_info = self._analyze_polarizations(measurement_files)
            logger.info(f"Found polarizations: {list(polarization_info.keys())}")

            # Create multi-band or single-band GeoTIFF
            if len(polarization_info) > 1:
                converted_path = await self._create_multiband_geotiff(
                    polarization_info, output_path, product, safe_path
                )
            else:
                converted_path = await self._create_singleband_geotiff(
                    polarization_info, output_path, product, safe_path
                )

            # Generate metadata JSON
            if self.options.preserve_metadata:
                await self._generate_metadata_json(
                    converted_path, product, safe_path, polarization_info
                )

            # Clean up intermediate files if requested
            if self.options.cleanup_intermediate and safe_path != input_path:
                await self.cleanup_intermediate_files([safe_path])

            logger.info(f"Successfully converted {product.id} to {converted_path}")
            return converted_path

        except Exception as e:
            raise CDSEError(
                f"Failed to convert Sentinel-1 product {product.id}: {e}"
            ) from e

    async def _extract_safe_archive(self, input_path: Path) -> Path:
        """Extract SAFE archive if it's a ZIP file.

        Args:
            input_path: Path to input file or directory

        Returns:
            Path to SAFE directory
        """
        if input_path.is_dir():
            return input_path
        if input_path.suffix.lower() == ".zip":
            return FileHandler.extract_safe_archive(input_path)
        raise CDSEValidationError(f"Unsupported input format: {input_path}")

    def _validate_sentinel1_safe(self, safe_path: Path) -> None:
        """Validate Sentinel-1 SAFE archive structure.

        Args:
            safe_path: Path to SAFE directory

        Raises:
            CDSEValidationError: If SAFE structure is invalid
        """
        if not FileHandler.is_valid_safe_directory(safe_path):
            raise CDSEValidationError(f"Invalid SAFE directory: {safe_path}")

        # Check for Sentinel-1 specific structure
        manifest_path = safe_path / "manifest.safe"
        if not manifest_path.exists():
            raise CDSEValidationError(f"Missing manifest.safe in {safe_path}")

        # Check for measurement directory
        measurement_dir = safe_path / "measurement"
        if not measurement_dir.exists():
            raise CDSEValidationError(f"Missing measurement directory in {safe_path}")

    def _find_measurement_files(self, safe_path: Path) -> list[Path]:
        """Find measurement data files in SAFE archive.

        Args:
            safe_path: Path to SAFE directory

        Returns:
            List of measurement file paths
        """
        measurement_dir = safe_path / "measurement"
        if not measurement_dir.exists():
            return []

        # Look for GeoTIFF files in measurement directory
        measurement_files: list[Path] = []
        for pattern in ["*.tif", "*.tiff"]:
            measurement_files.extend(measurement_dir.glob(pattern))

        logger.debug(f"Found {len(measurement_files)} measurement files")
        return sorted(measurement_files)

    def _analyze_polarizations(self, measurement_files: list[Path]) -> dict[str, Path]:
        """Analyze available polarizations from measurement files.

        Args:
            measurement_files: List of measurement file paths

        Returns:
            Dictionary mapping polarization names to file paths
        """
        polarization_info = {}

        for file_path in measurement_files:
            # Extract polarization from filename
            # Typical Sentinel-1 measurement file pattern: s1x-iw-grd-vv-*.tiff
            filename = file_path.name.lower()

            for pol in self.supported_polarizations:
                pol_lower = pol.lower()
                if pol_lower in filename:
                    polarization_info[pol] = file_path
                    logger.debug(f"Found {pol} polarization: {file_path}")
                    break

        return polarization_info

    async def _create_multiband_geotiff(
        self,
        polarization_info: dict[str, Path],
        output_path: Path,
        product: CDSEProduct,
        safe_path: Path,
    ) -> Path:
        """Create multi-band GeoTIFF from multiple polarizations.

        Args:
            polarization_info: Dictionary of polarization to file path mappings
            output_path: Output path for GeoTIFF
            product: Original product information
            safe_path: Path to SAFE directory

        Returns:
            Path to created GeoTIFF
        """
        logger.info(
            f"Creating multi-band GeoTIFF with {len(polarization_info)} polarizations"
        )

        # Prepare input band files and metadata
        input_bands = list(polarization_info.values())
        band_names = list(polarization_info.keys())

        # Determine SAR resolution from first band
        with rasterio.open(input_bands[0]) as src:
            sar_resolution = min(abs(src.transform[0]), abs(src.transform[4]))

        # Create comprehensive band information
        band_info = BandManager.create_band_info(
            band_names=band_names,
            band_descriptions=[
                f"Sentinel-1 {pol} polarization backscatter coefficient"
                for pol in band_names
            ],
            band_units=["dB"] * len(band_names),
            band_resolutions=[sar_resolution] * len(band_names),
            # For SAR data, use bilinear resampling
            # SAR backscatter is continuous data
        )

        # Add SAR-specific metadata to each band
        for i, pol in enumerate(band_names):
            band_info[i]["data_type"] = DataType.CONTINUOUS
            band_info[i]["polarization"] = pol
            band_info[i]["is_quality_band"] = False
            band_info[i]["is_mask"] = False

        # Extract manifest-derived metadata for additional tags
        manifest_metadata = self._extract_manifest_metadata(safe_path)
        additional_tags = {
            "POLARIZATIONS": ",".join(band_names),
            "SENSING_TIME": product.sensing_time.isoformat(),
            "PRODUCT_TYPE": product.product_type,
            "PROCESSING_LEVEL": product.processing_level,
            "INSTRUMENT": product.instrument,
            "PLATFORM": product.platform,
            **manifest_metadata,
        }

        # Create standardized GeoTIFF using the new utility
        return create_standardized_geotiff(
            input_bands=input_bands,
            output_path=output_path,
            product=product,
            band_info=band_info,
            target_resolution=None,  # Auto-calculate from input
            target_crs=None,  # Use input CRS
            compress=self.options.compress_output,
            create_overviews=self.options.output_format.upper() == "COG",
            validate_output=True,
            collection_type="SENTINEL-1",
            converter_version="2.0",
            additional_tags=additional_tags,
        )

    async def _create_singleband_geotiff(
        self,
        polarization_info: dict[str, Path],
        output_path: Path,
        product: CDSEProduct,
        safe_path: Path,
    ) -> Path:
        """Create single-band GeoTIFF from single polarization.

        Args:
            polarization_info: Dictionary of polarization to file path mappings
            output_path: Output path for GeoTIFF
            product: Original product information
            safe_path: Path to SAFE directory

        Returns:
            Path to created GeoTIFF
        """
        pol, file_path = next(iter(polarization_info.items()))
        logger.info(f"Creating single-band GeoTIFF for {pol} polarization")

        # Prepare input band files and metadata
        input_bands = [file_path]
        band_names = [pol]

        # Create comprehensive band information
        band_info = BandManager.create_band_info(
            band_names=band_names,
            band_descriptions=[
                f"Sentinel-1 {pol} polarization backscatter coefficient"
            ],
            band_units=["dB"],
        )

        # Add SAR-specific metadata
        band_info[0]["data_type"] = DataType.CONTINUOUS
        band_info[0]["polarization"] = pol
        band_info[0]["is_quality_band"] = False
        band_info[0]["is_mask"] = False

        # Extract manifest-derived metadata for additional tags
        manifest_metadata = self._extract_manifest_metadata(safe_path)
        additional_tags = {
            "POLARIZATIONS": pol,
            "SENSING_TIME": product.sensing_time.isoformat(),
            "PRODUCT_TYPE": product.product_type,
            "PROCESSING_LEVEL": product.processing_level,
            "INSTRUMENT": product.instrument,
            "PLATFORM": product.platform,
            **manifest_metadata,
        }

        # Create standardized GeoTIFF using the new utility
        return create_standardized_geotiff(
            input_bands=input_bands,
            output_path=output_path,
            product=product,
            band_info=band_info,
            target_resolution=None,  # Auto-calculate from input
            target_crs=None,  # Use input CRS
            compress=self.options.compress_output,
            create_overviews=self.options.output_format.upper() == "COG",
            validate_output=True,
            collection_type="SENTINEL-1",
            converter_version="2.0",
            additional_tags=additional_tags,
        )

    # GeoTIFF metadata tags are now handled by the standardized utility

    def _create_geotiff_tags(
        self, product: CDSEProduct, safe_path: Path, polarizations: list[str]
    ) -> dict[str, str]:
        """Create GeoTIFF tags for Sentinel-1 products.

        Args:
            product: CDSE product information
            safe_path: Path to SAFE archive
            polarizations: List of polarizations

        Returns:
            Dictionary of GeoTIFF tags
        """
        # Extract manifest-derived metadata
        manifest_metadata = self._extract_manifest_metadata(safe_path)

        # Create tags
        return {
            "PRODUCT_ID": product.id,
            "PLATFORM": product.platform,
            "INSTRUMENT": product.instrument,
            "PRODUCT_TYPE": product.product_type,
            "PROCESSING_LEVEL": product.processing_level,
            "POLARIZATIONS": ",".join(polarizations),
            "SENSING_TIME": product.sensing_time.isoformat()
            if product.sensing_time
            else "",
            **manifest_metadata,
        }

    def _extract_manifest_metadata(self, safe_path: Path) -> dict[str, str]:
        """Extract key metadata from manifest.safe.

        Args:
            safe_path: Path to SAFE directory

        Returns:
            Dictionary of metadata from manifest
        """
        manifest_path = safe_path / "manifest.safe"
        metadata = {}

        try:
            tree = ET.parse(manifest_path)  # noqa: S314
            root = tree.getroot()

            # Define namespaces for both XFDU and SAFE
            ns = {
                "xfdu": "urn:ccsds:schema:xfdu:1",
                "safe": "http://www.esa.int/safe/sentinel-1.0",
            }

            # Extract key fields from metadataSection (try with and without namespace)
            metadata_section = root.find(".//xfdu:metadataSection", ns)
            if metadata_section is None:
                metadata_section = root.find(".//metadataSection")

            if metadata_section is not None:
                # Look for generalProductInformation in xmlData
                xml_data = metadata_section.find(".//xfdu:xmlData", ns)
                if xml_data is None:
                    xml_data = metadata_section.find(".//xmlData")

                if xml_data is not None:
                    # Find elements with or without namespace
                    for elem in xml_data.iter():
                        tag_name = (
                            elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
                        )

                        if tag_name == "mode" and elem.text:
                            metadata["ACQUISITION_MODE"] = elem.text
                        elif tag_name == "pass" and elem.text:
                            metadata["ORBIT_DIRECTION"] = elem.text
                        elif tag_name == "relativeOrbitNumber" and elem.text:
                            metadata["RELATIVE_ORBIT_NUMBER"] = elem.text
                        elif tag_name == "cycleNumber" and elem.text:
                            metadata["CYCLE_NUMBER"] = elem.text

        except ET.ParseError as e:
            logger.warning(f"Failed to parse manifest.safe: {e}")
        except Exception as e:
            logger.warning(f"Failed to extract manifest metadata: {e}")

        return metadata

    # Overview creation is now handled by the standardized utility

    async def _generate_metadata_json(
        self,
        output_path: Path,
        product: CDSEProduct,
        safe_path: Path,
        polarization_info: dict[str, Path],
    ) -> None:
        """Generate comprehensive JSON metadata for the converted file.

        Args:
            output_path: Path to output GeoTIFF
            product: Original product information
            safe_path: Path to SAFE directory
            polarization_info: Polarization information
        """
        try:
            # Extract SAFE metadata
            safe_metadata = MetadataExtractor.extract_safe_metadata(safe_path)

            # Create comprehensive metadata
            metadata = {
                "conversion_info": self.get_conversion_metadata(product),
                "product_info": {
                    "id": product.id,
                    "title": product.title,
                    "platform": product.platform,
                    "instrument": product.instrument,
                    "product_type": product.product_type,
                    "processing_level": product.processing_level,
                    "sensing_time": product.sensing_time.isoformat(),
                    "collection": product.collection,
                },
                "polarizations": {
                    "available_polarizations": list(polarization_info.keys()),
                    "band_mapping": {
                        f"band_{i + 1}": pol
                        for i, pol in enumerate(polarization_info.keys())
                    },
                },
                "spatial_info": self._extract_spatial_metadata(output_path),
                "safe_metadata": safe_metadata,
            }

            # Save metadata as JSON
            metadata_path = output_path.with_suffix(".json")
            MetadataExtractor.save_metadata_as_json(metadata, metadata_path)
            logger.info(f"Generated metadata JSON: {metadata_path}")

        except Exception as e:
            logger.warning(f"Failed to generate metadata JSON: {e}")

    def _extract_spatial_metadata(self, geotiff_path: Path) -> dict[str, Any]:
        """Extract spatial metadata from GeoTIFF.

        Args:
            geotiff_path: Path to GeoTIFF file

        Returns:
            Dictionary with spatial metadata
        """
        try:
            with rasterio.open(geotiff_path) as src:
                return {
                    "width": src.width,
                    "height": src.height,
                    "count": src.count,
                    "dtype": str(src.dtypes[0]),
                    "crs": str(src.crs),
                    "transform": list(src.transform),
                    "bounds": list(src.bounds),
                    "resolution": [src.res[0], src.res[1]],
                    "units": src.crs.linear_units if src.crs else None,
                }
        except Exception as e:
            logger.warning(f"Failed to extract spatial metadata: {e}")
            return {}

    async def validate_converted_output(
        self,
        output_path: Path,
        original_product: CDSEProduct,
    ) -> bool:
        """Validate converted output file.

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

            # Validate GeoTIFF structure
            with rasterio.open(output_path) as src:
                # Basic validation
                if src.count == 0:
                    raise CDSEValidationError("Output GeoTIFF has no bands")

                if src.width == 0 or src.height == 0:
                    raise CDSEValidationError("Output GeoTIFF has invalid dimensions")

                if src.crs is None:
                    raise CDSEValidationError("Output GeoTIFF has no CRS information")

                # Check for valid data
                first_band = src.read(1, masked=True)
                if first_band.mask.all():
                    raise CDSEValidationError(
                        "Output GeoTIFF contains only nodata values"
                    )

                # Check standardized GeoTIFF requirements
                if not src.profile.get("tiled", False):
                    raise CDSEValidationError("Output GeoTIFF is not tiled")

                # Check tile size
                blockxsize = src.profile.get("blockxsize", 0)
                blockysize = src.profile.get("blockysize", 0)
                if blockxsize != 256 or blockysize != 256:
                    raise CDSEValidationError(
                        f"Incorrect tile size: expected 256x256, got {blockxsize}x{blockysize}"
                    )

                # Check compression
                if self.options.compress_output:
                    compress = src.profile.get("compress")
                    if compress != "lzw":
                        raise CDSEValidationError(
                            f"Expected LZW compression, got {compress}"
                        )

                logger.info(f"Validation passed for {output_path}")
                logger.debug(
                    f"Output dimensions: {src.width}x{src.height}, "
                    f"bands: {src.count}, CRS: {src.crs}, "
                    f"tiled: {src.profile.get('tiled')}, "
                    f"compression: {src.profile.get('compress')}"
                )

            return True

        except Exception as e:
            raise CDSEValidationError(f"Output validation failed: {e}") from e
