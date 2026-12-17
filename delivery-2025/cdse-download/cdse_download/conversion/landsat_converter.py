"""Landsat format converter with band stacking.

This module provides conversion functionality for Landsat satellite data products,
handling multi-band GeoTIFF stacking for Landsat 8 and 9 OLI/TIRS instruments.

Supports:
- Landsat 8 and 9 OLI/TIRS data products
- Multi-band GeoTIFF stacking (11 bands)
- Resolution handling (15m, 30m, 100m)
- Level-1 and Level-2 processing levels
- WRS path/row tile system
- Comprehensive metadata extraction from MTL files
- Quality assessment band integration
- Radiometric calibration preservation
- COG optimization for output files
"""

import json
import re
from pathlib import Path
from typing import Any
import zipfile

import rasterio
from loguru import logger

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.geotiff_generation import (
    create_standardized_geotiff,
)
from cdse_download.conversion.utils.geotiff_generation import OverviewManager
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class LandsatConverter(BaseConverter):
    """Converter for Landsat products with multi-band stacking.

    Handles format conversion for:
    - Landsat 8 and 9 OLI/TIRS data products
    - Multi-band GeoTIFF stacking (11 bands: 9 OLI + 2 TIRS)
    - Resolution standardization (15m, 30m, 100m → 30m default)
    - Level-1 and Level-2 processing levels
    - WRS path/row tile system
    - Comprehensive metadata extraction from MTL files
    - Quality assessment band integration
    - COG optimization for output files
    """

    def __init__(self, options: ConversionOptions, progress_callback: Any = None):
        """Initialize Landsat converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        super().__init__(options, progress_callback)
        self.supported_platforms = ["LANDSAT-8", "LANDSAT-9", "LANDSAT_8", "LANDSAT_9"]
        self.supported_instruments = ["OLI", "TIRS", "OLI_TIRS"]
        self.supported_processing_levels = ["L1TP", "L1GT", "L1GS", "L2SP", "L2SR"]
        self.band_info = self._load_band_definitions()

    @property
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""
        return ["TAR", "TAR.GZ", "ZIP", "Directory"]

    @property
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""
        return ["GeoTIFF", "COG"]

    @property
    def converter_name(self) -> str:
        """Get the converter name/identifier."""
        return "LandsatConverter"

    def _load_band_definitions(self) -> dict[str, dict[str, Any]]:
        """Load Landsat band definitions and specifications."""
        return {
            "OLI": {
                "B1": {
                    "name": "Coastal/Aerosol",
                    "wavelength": 443,
                    "wavelength_range": (433, 453),
                    "resolution": 30,
                    "description": "Coastal zone observations and aerosol detection",
                },
                "B2": {
                    "name": "Blue",
                    "wavelength": 482,
                    "wavelength_range": (450, 515),
                    "resolution": 30,
                    "description": "Blue wavelength for atmospheric scattering",
                },
                "B3": {
                    "name": "Green",
                    "wavelength": 562,
                    "wavelength_range": (525, 600),
                    "resolution": 30,
                    "description": "Green wavelength for vegetation health",
                },
                "B4": {
                    "name": "Red",
                    "wavelength": 655,
                    "wavelength_range": (630, 680),
                    "resolution": 30,
                    "description": "Red wavelength for vegetation absorption",
                },
                "B5": {
                    "name": "Near Infrared (NIR)",
                    "wavelength": 865,
                    "wavelength_range": (845, 885),
                    "resolution": 30,
                    "description": "Near infrared for vegetation analysis",
                },
                "B6": {
                    "name": "Shortwave Infrared 1 (SWIR-1)",
                    "wavelength": 1610,
                    "wavelength_range": (1560, 1660),
                    "resolution": 30,
                    "description": "Short wave infrared for soil and rock discrimination",
                },
                "B7": {
                    "name": "Shortwave Infrared 2 (SWIR-2)",
                    "wavelength": 2200,
                    "wavelength_range": (2100, 2300),
                    "resolution": 30,
                    "description": "Short wave infrared for geological applications",
                },
                "B8": {
                    "name": "Panchromatic",
                    "wavelength": 590,
                    "wavelength_range": (500, 680),
                    "resolution": 15,
                    "description": "High resolution panchromatic",
                },
                "B9": {
                    "name": "Cirrus",
                    "wavelength": 1375,
                    "wavelength_range": (1360, 1390),
                    "resolution": 30,
                    "description": "Cirrus cloud detection",
                },
            },
            "TIRS": {
                "B10": {
                    "name": "Thermal Infrared 1",
                    "wavelength": 10800,
                    "wavelength_range": (10300, 11300),
                    "resolution": 100,
                    "description": "Thermal infrared for surface temperature",
                },
                "B11": {
                    "name": "Thermal Infrared 2",
                    "wavelength": 12000,
                    "wavelength_range": (11500, 12500),
                    "resolution": 100,
                    "description": "Thermal infrared for surface temperature",
                },
            },
        }

    def _get_output_extension(self) -> str:
        """Get file extension for output format."""
        return ".tif"

    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product."""
        # Check product ID for format indicators
        product_id = str(product.id)

        if product_id.endswith(".tar.gz"):
            return "TAR.GZ"
        if product_id.endswith(".tar"):
            return "TAR"
        if product_id.endswith(".zip"):
            return "ZIP"

        # Default to TAR for Landsat products
        return "TAR"

    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single Landsat product to multi-band GeoTIFF.

        Args:
            product: CDSE product to convert
            input_path: Path to input file/directory
            output_path: Path for output file

        Returns:
            Path to converted output

        Raises:
            CDSEError: If conversion fails
        """
        logger.info(f"Converting Landsat product {product.id}")

        try:
            # Validate input
            if not input_path.exists():
                raise CDSEValidationError(f"Input file not found: {input_path}")

            # Extract archive if needed
            extracted_path = await self._extract_archive(input_path)

            # Find band files and metadata
            band_files = self._find_band_files(extracted_path)
            metadata_file = self._find_metadata_file(extracted_path)

            if not band_files:
                raise CDSEValidationError(f"No band files found in {extracted_path}")

            logger.info(f"Found {len(band_files)} band files")

            # Parse metadata
            metadata = self._parse_mtl_metadata(metadata_file) if metadata_file else {}

            # Convert to multi-band GeoTIFF
            converted_path = await self._convert_to_multiband_geotiff(
                band_files, output_path, product, metadata
            )

            # Generate metadata JSON if requested
            if self.options.preserve_metadata:
                await self._generate_landsat_metadata_json(
                    converted_path, product, metadata
                )

            logger.info(
                f"Successfully converted Landsat product {product.id} to {converted_path}"
            )
            return converted_path

        except Exception as e:
            raise CDSEError(
                f"Failed to convert Landsat product {product.id}: {e}"
            ) from e

    async def _extract_archive(self, input_path: Path) -> Path:
        """Extract archive to temporary directory."""
        if input_path.is_dir():
            return input_path

        # Use FileHandler for extraction
        if input_path.suffix.lower() in [".tar", ".gz"]:
            # Handle tar files
            import tarfile

            extract_dir = input_path.parent / f"{input_path.stem}_extracted"
            extract_dir.mkdir(exist_ok=True)

            with tarfile.open(input_path, "r:*") as tar:
                # Safe extraction - only extract to designated directory
                for member in tar.getmembers():
                    # Validate member path to prevent directory traversal
                    if member.name.startswith("/") or ".." in member.name:
                        continue
                    tar.extract(member, extract_dir)

            # Find the actual data directory
            subdirs = [d for d in extract_dir.iterdir() if d.is_dir()]
            if subdirs:
                return subdirs[0]
            return extract_dir

        if input_path.suffix.lower() == ".zip":
            # Handle zip files
            extract_dir = input_path.parent / f"{input_path.stem}_extracted"
            extract_dir.mkdir(exist_ok=True)

            with zipfile.ZipFile(input_path, "r") as zip_ref:
                zip_ref.extractall(extract_dir)  # noqa: S202

            # Find the actual data directory
            subdirs = [d for d in extract_dir.iterdir() if d.is_dir()]
            if subdirs:
                return subdirs[0]
            return extract_dir

        return input_path

    def _find_band_files(self, data_dir: Path) -> dict[str, Path]:
        """Find all band files in the data directory."""
        band_files = {}

        # Look for band files with pattern *_B[N].TIF
        for band_num in range(1, 12):  # Bands 1-11
            band_pattern = f"*_B{band_num}.TIF"
            matches = list(data_dir.glob(band_pattern))

            if matches:
                band_files[f"B{band_num}"] = matches[0]

        logger.info(f"Found band files: {list(band_files.keys())}")
        return band_files

    def _find_metadata_file(self, data_dir: Path) -> Path | None:
        """Find the MTL metadata file."""
        # Look for MTL.txt file
        mtl_files = list(data_dir.glob("*_MTL.txt"))
        if mtl_files:
            return mtl_files[0]

        # Look for MTL.xml file as fallback
        xml_files = list(data_dir.glob("*_MTL.xml"))
        if xml_files:
            return xml_files[0]

        return None

    def _parse_mtl_metadata(self, mtl_file: Path) -> dict[str, Any]:
        """Parse MTL metadata file."""
        metadata = {}

        if not mtl_file.exists():
            return metadata

        try:
            with open(mtl_file) as f:
                content = f.read()

            # Parse MTL format (key = value pairs)
            lines = content.split("\n")
            for line in lines:
                line = line.strip()
                if (
                    "=" in line
                    and not line.startswith("GROUP")
                    and not line.startswith("END")
                ):
                    parts = line.split("=", 1)
                    if len(parts) == 2:
                        key = parts[0].strip()
                        value = parts[1].strip().strip('"')
                        metadata[key] = value

            logger.info(f"Parsed {len(metadata)} metadata fields from {mtl_file}")

        except Exception as e:
            logger.warning(f"Failed to parse MTL metadata: {e}")

        return metadata

    async def _convert_to_multiband_geotiff(
        self,
        band_files: dict[str, Path],
        output_path: Path,
        product: CDSEProduct,
        metadata: dict[str, Any],
    ) -> Path:
        """Convert individual band files to multi-band GeoTIFF using standardized utility."""
        logger.info("Converting to multi-band GeoTIFF using standardized utility")

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Determine target resolution (default to 30m)
        target_resolution = 30

        # Sort bands by number for consistent ordering
        sorted_bands = sorted(band_files.items(), key=lambda x: int(x[0][1:]))

        # Prepare input band paths and comprehensive band information
        input_band_paths = []
        band_info_list = []

        for i, (band_name, band_path) in enumerate(sorted_bands):
            input_band_paths.append(band_path)

            # Get band information
            band_info = self._get_band_info(band_name)

            # Determine if this is a quality band or continuous spectral band
            is_quality_band = band_name.lower() in ["qa", "quality", "bqa", "pixel_qa"]

            # Create comprehensive band information for the new utility
            comprehensive_band_info = {
                "name": band_name,
                "description": band_info["description"],
                "wavelength": band_info["wavelength"],
                "resolution": band_info["resolution"],
                "index": i + 1,
                "is_quality_band": is_quality_band,
                "is_mask": False,
                "data_type": "categorical" if is_quality_band else "continuous",
                "units": "DN",  # Digital Numbers
            }

            band_info_list.append(comprehensive_band_info)

        # Prepare additional tags for Landsat-specific metadata
        landsat_specific = {
            "CDSE_WRS_PATH": self._extract_wrs_path(product),
            "CDSE_WRS_ROW": self._extract_wrs_row(product),
            "CDSE_COLLECTION_TIER": self._extract_collection_tier(product),
            "CDSE_COLLECTION_CATEGORY": self._extract_collection_category(product),
            "CDSE_TARGET_RESOLUTION": target_resolution,
            "CDSE_BAND_COUNT": len(band_info_list),
        }

        # Use the standardized GeoTIFF generation utility
        converted_path = create_standardized_geotiff(
            input_bands=input_band_paths,
            output_path=output_path,
            product=product,
            band_info=band_info_list,
            target_resolution=target_resolution,
            compress=self.options.compress_output,
            create_overviews=(self.options.output_format.upper() == "COG"),
            validate_output=True,
            collection_type="LANDSAT",
            converter_version="1.0",
            additional_tags=landsat_specific,
        )

        logger.info(
            f"Created multi-band GeoTIFF with {len(band_info_list)} bands using standardized utility"
        )
        return converted_path

    def _get_band_info(self, band_name: str) -> dict[str, Any]:
        """Get band information from definitions."""
        # Check OLI bands
        if band_name in self.band_info["OLI"]:
            return self.band_info["OLI"][band_name]

        # Check TIRS bands
        if band_name in self.band_info["TIRS"]:
            return self.band_info["TIRS"][band_name]

        # Default info for unknown bands
        return {
            "name": band_name,
            "wavelength": 0,
            "resolution": 30,
            "description": f"Band {band_name}",
        }

    def _extract_wrs_path(self, product: CDSEProduct) -> int | None:
        """Extract WRS path from product."""
        # Try to extract from product ID
        if hasattr(product, "id") and product.id:
            # Pattern: LC08_L1TP_PPPRRR_YYYYMMDD_...
            match = re.search(r"_(\d{3})(\d{3})_", product.id)
            if match:
                return int(match.group(1))

        # Try to extract from properties
        if hasattr(product, "properties") and product.properties:
            for key in ["landsat:wrs_path", "wrs_path", "path"]:
                if key in product.properties:
                    return int(product.properties[key])

        return None

    def _extract_wrs_row(self, product: CDSEProduct) -> int | None:
        """Extract WRS row from product."""
        # Try to extract from product ID
        if hasattr(product, "id") and product.id:
            # Pattern: LC08_L1TP_PPPRRR_YYYYMMDD_...
            match = re.search(r"_(\d{3})(\d{3})_", product.id)
            if match:
                return int(match.group(2))

        # Try to extract from properties
        if hasattr(product, "properties") and product.properties:
            for key in ["landsat:wrs_row", "wrs_row", "row"]:
                if key in product.properties:
                    return int(product.properties[key])

        return None

    def _extract_collection_tier(self, product: CDSEProduct) -> str | None:
        """Extract collection tier from product."""
        # Try to extract from product ID
        if hasattr(product, "id") and product.id:
            # Pattern: ..._T1 or ..._T2
            if "_T1" in product.id:
                return "T1"
            if "_T2" in product.id:
                return "T2"
            if "_RT" in product.id:
                return "RT"

        # Try to extract from properties
        if hasattr(product, "properties") and product.properties:
            for key in ["landsat:collection_tier", "collection_tier", "tier"]:
                if key in product.properties:
                    return str(product.properties[key])

        return None

    def _extract_collection_category(self, product: CDSEProduct) -> str | None:
        """Extract collection category from product."""
        # Try to extract from product ID (usually C01 or C02)
        if hasattr(product, "id") and product.id:
            match = re.search(r"_(C\d{2})_", product.id)
            if match:
                return match.group(1)[
                    1:
                ]  # Return just the number part (e.g., "02" not "C02")

        # Try to extract from properties
        if hasattr(product, "properties") and product.properties:
            for key in [
                "landsat:collection_category",
                "collection_category",
                "collection",
            ]:
                if key in product.properties:
                    value = str(product.properties[key])
                    # If it starts with "C", return just the number part
                    if value.startswith("C"):
                        return value[1:]
                    return value

        return None

    async def _add_cog_overviews(self, geotiff_path: Path) -> None:
        """Add COG overviews to GeoTIFF using standardized OverviewManager."""
        try:
            # Use the standardized OverviewManager
            from rasterio.enums import Resampling

            with rasterio.open(geotiff_path) as src:
                # Calculate optimal overview levels
                overview_levels = OverviewManager.calculate_overview_levels(
                    width=src.width,
                    height=src.height,
                    target_size=384,  # 256-512px target
                    max_levels=10,
                )

                # Create overviews using appropriate resampling
                # For Landsat, use average for overviews as it's good for mixed data
                OverviewManager.create_overviews(
                    dataset_path=geotiff_path,
                    overview_levels=overview_levels,
                    resampling_method=Resampling.average,
                )

                if overview_levels:
                    logger.info(
                        f"Added COG overviews to GeoTIFF with factors: {overview_levels}"
                    )
                else:
                    logger.info("Image too small for overviews")

        except Exception as e:
            logger.warning(f"Could not add COG overviews: {e}")

    async def _generate_landsat_metadata_json(
        self, output_path: Path, product: CDSEProduct, metadata: dict[str, Any]
    ) -> None:
        """Generate comprehensive metadata JSON file."""
        metadata_path = output_path.with_suffix(".json")

        # Create comprehensive metadata
        landsat_metadata = {
            "product_info": {
                "id": product.id,
                "collection": product.collection,
                "platform": product.platform,
                "instrument": product.instrument,
                "product_type": product.product_type,
                "processing_level": product.processing_level,
                "sensing_time": product.sensing_time.isoformat()
                if product.sensing_time
                else None,
            },
            "spatial_info": {
                "wrs_path": self._extract_wrs_path(product),
                "wrs_row": self._extract_wrs_row(product),
                "collection_tier": self._extract_collection_tier(product),
                "collection_category": self._extract_collection_category(product),
            },
            "band_info": [
                {
                    "name": band_name,
                    "description": band_info["description"],
                    "wavelength": band_info["wavelength"],
                    "resolution": band_info["resolution"],
                }
                for instrument in self.band_info.values()
                for band_name, band_info in instrument.items()
            ],
            "conversion_info": {
                "converter": self.converter_name,
                "converter_version": "1.0",
                "target_resolution": 30,
                "output_format": self.options.output_format,
                "compressed": self.options.compress_output,
            },
            "mtl_metadata": metadata,
        }

        # Write metadata JSON
        with open(metadata_path, "w") as f:
            json.dump(landsat_metadata, f, indent=2, default=str)

        logger.info(f"Generated metadata JSON: {metadata_path}")

    async def validate_converted_output(
        self, output_path: Path, original_product: CDSEProduct
    ) -> bool:
        """Validate the converted output."""
        try:
            # Check if file exists
            if not output_path.exists():
                raise CDSEValidationError(f"Output file does not exist: {output_path}")

            # Validate GeoTIFF structure
            with rasterio.open(output_path) as src:
                # Check band count
                if src.count == 0:
                    raise CDSEValidationError("Output GeoTIFF has no bands")

                # Check that it's a valid GeoTIFF
                if not src.crs:
                    raise CDSEValidationError("Output GeoTIFF has no CRS")

                # Check for reasonable dimensions
                if src.width <= 0 or src.height <= 0:
                    raise CDSEValidationError("Output GeoTIFF has invalid dimensions")

                # Check for metadata tags
                tags = src.tags()
                if "CDSE_COLLECTION" not in tags:
                    logger.warning("Output GeoTIFF missing CDSE collection tag")

            logger.info(f"Landsat output validation successful: {output_path}")
            return True

        except Exception as e:
            raise CDSEValidationError(f"Landsat output validation failed: {e}") from e
