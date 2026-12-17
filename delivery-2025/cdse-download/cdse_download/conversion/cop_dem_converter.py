"""COP-DEM format standardization converter.

This module provides conversion functionality for COP-DEM (Copernicus Digital Elevation Model)
products, handling different input formats (GeoTIFF, DTED) and converting them to standardized
COG-compliant GeoTIFF outputs with comprehensive metadata extraction.

Supports:
- EEA-10 (Europe 10m), GLO-30 (Global 30m), GLO-90 (Global 90m) resolutions
- DGED, DTED, and INSP format types
- Grid-based 1°x1° tile organization
- Elevation data precision preservation (Int16/Float32)
- Comprehensive metadata extraction and JSON generation
- COG optimization and validation
"""

from pathlib import Path
from typing import Any

import rasterio
import rasterio.features
import rasterio.warp
from loguru import logger
from rasterio.crs import CRS

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.file_handling import FileHandler
from cdse_download.conversion.utils.geotiff_generation import (
    create_standardized_geotiff,
)
from cdse_download.conversion.utils.metadata_extraction import MetadataExtractor
from cdse_download.conversion.utils.validation import GeoTIFFValidator
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.cop_dem import COPDEMFormat
from cdse_download.models.cop_dem import COPDEMGridID
from cdse_download.models.cop_dem import COPDEMMetadata
from cdse_download.models.cop_dem import COPDEMResolution
from cdse_download.models.cop_dem import COPDEMCoverage
from cdse_download.models.types import CDSEProduct


class COPDEMConverter(BaseConverter):
    """Converter for COP-DEM products to standardized COG-compliant GeoTIFF format.

    Handles format standardization for:
    - GeoTIFF and DTED elevation files
    - EEA-10 (Europe 10m), GLO-30 (Global 30m), GLO-90 (Global 90m)
    - DGED, DTED, and INSP format types
    - Grid system preservation with 1°x1° tile organization
    - COG optimization with overviews and proper tiling
    """

    def __init__(self, options: ConversionOptions, progress_callback: Any = None):
        """Initialize COP-DEM converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        super().__init__(options, progress_callback)
        self.supported_resolutions = ["10m", "30m", "90m"]
        self.supported_coverage_types = ["europe", "global"]
        self.vertical_datum = "EGM2008"
        self.horizontal_datum = "WGS84-G1150"
        self.spatial_reference_system = "EPSG:4326"

    @property
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""
        return ["GeoTIFF", "TIFF", "DTED", "DGED", "INSP"]

    @property
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""
        return ["GeoTIFF", "COG"]

    @property
    def converter_name(self) -> str:
        """Get the converter name/identifier."""
        return "COPDEMConverter"

    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """
        # Check product type for format indicators
        product_type = getattr(product, "product_type", "").upper()

        if "DTED" in product_type:
            return "DTED"
        if "DGED" in product_type:
            return "DGED"
        if "INSP" in product_type:
            return "INSP"
        if product.title and any(
            fmt in product.title.upper() for fmt in ["DTED", "DGED", "INSP"]
        ):
            # Extract from title
            title_upper = product.title.upper()
            for fmt in ["DTED", "DGED", "INSP"]:
                if fmt in title_upper:
                    return fmt

        # Default to GeoTIFF for COP-DEM products
        return "GeoTIFF"

    def _get_output_extension(self) -> str:
        """Get file extension for output format.

        Returns:
            File extension including the dot
        """
        return ".tif"

    def _detect_cop_dem_metadata(
        self, file_path: Path, product: CDSEProduct
    ) -> COPDEMMetadata:
        """Detect COP-DEM metadata from file and product information.

        Args:
            file_path: Path to COP-DEM file
            product: CDSE product information

        Returns:
            COPDEMMetadata object with detected parameters
        """
        try:
            # Extract resolution from product title or metadata
            resolution = self._extract_resolution(product)
            coverage = self._extract_coverage(product)
            format_type = COPDEMFormat(self._extract_product_format(product).lower())

            # Extract grid ID if available
            grid_id = self._extract_grid_id(product, file_path)

            # Analyze elevation statistics from file
            elevation_stats = self._analyze_elevation_data(file_path)

            # Get file size
            file_size_mb = (
                file_path.stat().st_size / (1024 * 1024) if file_path.exists() else None
            )

            return COPDEMMetadata(
                resolution=resolution,
                coverage=coverage,
                format_type=format_type,
                processing_level=self._extract_processing_level(product),
                platform=self._extract_platform(product),
                instrument=self._extract_instrument(product),
                product_type=self._extract_product_type(product),
                grid_id=grid_id,
                elevation_min=elevation_stats.get("min"),
                elevation_max=elevation_stats.get("max"),
                elevation_mean=elevation_stats.get("mean"),
                vertical_datum=self.vertical_datum,
                horizontal_datum=self.horizontal_datum,
                spatial_reference_system=self.spatial_reference_system,
                file_size_mb=file_size_mb,
                nodata_value=elevation_stats.get("nodata"),
            )

        except Exception as e:
            logger.warning(f"Failed to detect complete COP-DEM metadata: {e}")
            # Return minimal metadata
            from cdse_download.models.cop_dem import (
                COPDEMProcessingLevel,
                COPDEMPlatform,
                COPDEMInstrument,
                COPDEMProductType,
            )

            return COPDEMMetadata(
                resolution=COPDEMResolution.RES_30M,
                coverage=COPDEMCoverage.GLOBAL,
                format_type=COPDEMFormat.DGED,
                processing_level=COPDEMProcessingLevel.LEVEL3,
                platform=COPDEMPlatform.COPERNICUS_DEM,
                instrument=COPDEMInstrument.SAR,
                product_type=COPDEMProductType.DEM,
            )

    def _extract_resolution(self, product: CDSEProduct) -> COPDEMResolution:
        """Extract resolution from product information."""
        product_title = getattr(product, "title", "").upper()
        product_type = getattr(product, "product_type", "").upper()

        text = f"{product_title} {product_type}"

        if any(x in text for x in ["10M", "10-M", "EEA-10", "EEA_10"]):
            return COPDEMResolution.RES_10M
        if any(x in text for x in ["30M", "30-M", "GLO-30", "GLO_30"]):
            return COPDEMResolution.RES_30M
        if any(x in text for x in ["90M", "90-M", "GLO-90", "GLO_90"]):
            return COPDEMResolution.RES_90M

        # Default to 30m
        return COPDEMResolution.RES_30M

    def _extract_coverage(self, product: CDSEProduct) -> COPDEMCoverage:
        """Extract coverage from product information."""
        product_title = getattr(product, "title", "").upper()
        product_type = getattr(product, "product_type", "").upper()

        text = f"{product_title} {product_type}"

        if any(x in text for x in ["EEA", "EUROPE", "EUR"]):
            return COPDEMCoverage.EUROPE

        return COPDEMCoverage.GLOBAL

    def _extract_processing_level(self, product: CDSEProduct):
        """Extract processing level from product information."""
        from cdse_download.models.cop_dem import COPDEMProcessingLevel

        processing_level = getattr(product, "processing_level", "").upper()

        if processing_level in ["LEVEL3", "L3"]:
            return COPDEMProcessingLevel.LEVEL3
        if "ARD" in processing_level:
            return COPDEMProcessingLevel.ARD

        return COPDEMProcessingLevel.LEVEL3

    def _extract_platform(self, product: CDSEProduct):
        """Extract platform from product information."""
        from cdse_download.models.cop_dem import COPDEMPlatform

        platform = getattr(product, "platform", "").upper()

        if "TANDEM" in platform:
            return COPDEMPlatform.TANDEM_X
        if "TERRASAR" in platform:
            return COPDEMPlatform.TERRASAR_X
        if "COPERNICUS" in platform or "COP" in platform:
            return COPDEMPlatform.COPERNICUS_DEM

        return COPDEMPlatform.COPERNICUS_DEM

    def _extract_instrument(self, product: CDSEProduct):
        """Extract instrument from product information."""
        from cdse_download.models.cop_dem import COPDEMInstrument

        instrument = getattr(product, "instrument", "").upper()

        if "SAR" in instrument:
            return COPDEMInstrument.SAR
        if "X-SAR" in instrument:
            return COPDEMInstrument.X_SAR

        return COPDEMInstrument.SAR

    def _extract_product_type(self, product: CDSEProduct):
        """Extract product type from product information."""
        from cdse_download.models.cop_dem import COPDEMProductType

        product_type = getattr(product, "product_type", "").upper()

        # Try to match specific COP-DEM product types
        for cop_type in COPDEMProductType:
            if cop_type.value in product_type:
                return cop_type

        # Default patterns
        if "DTM" in product_type:
            return COPDEMProductType.DTM
        if "ELEVATION" in product_type:
            return COPDEMProductType.ELEVATION

        return COPDEMProductType.DEM

    def _extract_grid_id(
        self, product: CDSEProduct, file_path: Path
    ) -> COPDEMGridID | None:
        """Extract grid ID from product title or filename."""
        try:
            # Try to extract from product title
            title = getattr(product, "title", "")
            if title:
                grid_id = self._parse_grid_id_from_text(title)
                if grid_id:
                    return COPDEMGridID(grid_id)

            # Try to extract from filename
            filename = file_path.name
            grid_id = self._parse_grid_id_from_text(filename)
            if grid_id:
                return COPDEMGridID(grid_id)

        except Exception as e:
            logger.debug(f"Could not extract grid ID: {e}")

        return None

    def _parse_grid_id_from_text(self, text: str) -> str | None:
        """Parse grid ID from text using regex pattern."""
        import re

        # COP-DEM grid ID pattern: [N|S]YY[E|W]XXX
        pattern = r"[NS]\d{2}[EW]\d{3}"
        match = re.search(pattern, text.upper())

        if match:
            return match.group()

        return None

    def _analyze_elevation_data(self, file_path: Path) -> dict[str, Any]:
        """Analyze elevation data statistics from file.

        Args:
            file_path: Path to elevation file

        Returns:
            Dictionary with elevation statistics
        """
        stats = {}

        try:
            with rasterio.open(file_path) as src:
                # Read first band for statistics
                data = src.read(1, masked=True)

                if data.mask.all():
                    logger.warning(f"File contains only nodata values: {file_path}")
                    return stats

                # Calculate statistics
                valid_data = data.compressed()
                if len(valid_data) > 0:
                    stats["min"] = float(valid_data.min())
                    stats["max"] = float(valid_data.max())
                    stats["mean"] = float(valid_data.mean())
                    stats["std"] = float(valid_data.std())

                # Get nodata value
                stats["nodata"] = src.nodata

                # Get data type
                stats["dtype"] = str(src.dtypes[0])

        except Exception as e:
            logger.warning(f"Failed to analyze elevation data: {e}")

        return stats

    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single COP-DEM product to standardized COG format.

        Args:
            product: CDSE product to convert
            input_path: Path to input file
            output_path: Path for output GeoTIFF

        Returns:
            Path to converted output

        Raises:
            CDSEError: If conversion fails
        """
        logger.info(f"Converting COP-DEM product {product.id}")

        try:
            # Validate input file
            if not input_path.exists():
                raise CDSEValidationError(f"Input file not found: {input_path}")

            # Detect COP-DEM metadata
            cop_dem_metadata = self._detect_cop_dem_metadata(input_path, product)
            logger.info(
                f"Detected COP-DEM metadata: {cop_dem_metadata.resolution.value} resolution, "
                f"{cop_dem_metadata.coverage.value} coverage, {cop_dem_metadata.format_type.value} format"
            )

            # Check if input is already a valid COG
            if await self._is_valid_cog(input_path):
                logger.info(
                    "Input is already a valid COG, performing metadata enhancement only"
                )
                converted_path = await self._enhance_cog_metadata(
                    input_path, output_path, product, cop_dem_metadata
                )
            else:
                # Convert to COG-compliant GeoTIFF
                converted_path = await self._convert_to_cog(
                    input_path, output_path, product, cop_dem_metadata
                )

            # Generate comprehensive metadata JSON
            if self.options.preserve_metadata:
                await self._generate_cop_dem_metadata_json(
                    converted_path, product, cop_dem_metadata
                )

            logger.info(
                f"Successfully converted COP-DEM product {product.id} to {converted_path}"
            )
            return converted_path

        except Exception as e:
            raise CDSEError(
                f"Failed to convert COP-DEM product {product.id}: {e}"
            ) from e

    async def _is_valid_cog(self, file_path: Path) -> bool:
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

    async def _enhance_cog_metadata(
        self,
        input_path: Path,
        output_path: Path,
        product: CDSEProduct,
        cop_dem_metadata: COPDEMMetadata,
    ) -> Path:
        """Enhance existing COG with additional metadata tags.

        Args:
            input_path: Path to input COG file
            output_path: Path for enhanced output
            product: Original product information
            cop_dem_metadata: COP-DEM metadata

        Returns:
            Path to enhanced COG
        """
        logger.info("Enhancing COG metadata")

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Copy file and update metadata
        if input_path != output_path:
            FileHandler.safe_copy_file(
                input_path, output_path, overwrite=self.options.overwrite_existing
            )

        # Update metadata tags using standardized approach
        with rasterio.open(output_path, "r+") as dst:
            # Add COP-DEM specific additional tags
            additional_tags = self._create_cop_dem_additional_tags(cop_dem_metadata)
            dst.update_tags(**additional_tags)

            # Set band descriptions
            for i in range(1, dst.count + 1):
                dst.set_band_description(
                    i, f"COP-DEM Elevation ({cop_dem_metadata.elevation_unit})"
                )

        return output_path

    async def _convert_to_cog(
        self,
        input_path: Path,
        output_path: Path,
        product: CDSEProduct,
        cop_dem_metadata: COPDEMMetadata,
    ) -> Path:
        """Convert elevation file to COG-compliant GeoTIFF using standardized generation.

        Args:
            input_path: Path to input elevation file
            output_path: Path for COG output
            product: Original product information
            cop_dem_metadata: COP-DEM metadata

        Returns:
            Path to created COG
        """
        logger.info("Converting to COG-compliant GeoTIFF using standardized generation")

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with rasterio.open(input_path) as src:
            # Get elevation resolution
            elevation_resolution = min(abs(src.transform[0]), abs(src.transform[4]))

            # Create band information for elevation data
            band_info = []
            for i in range(src.count):
                band_info.append(
                    {
                        "name": f"COP_DEM_Elevation_Band_{i + 1}",
                        "description": f"COP-DEM Elevation ({cop_dem_metadata.elevation_unit})",
                        "resolution": elevation_resolution,
                        "units": cop_dem_metadata.elevation_unit,
                        "data_type": "continuous",  # Elevation is continuous data
                        "is_mask": False,
                        "is_quality_band": False,
                        "nodata": src.nodata,
                    }
                )

            # Additional tags for COP-DEM specific metadata
            additional_tags = self._create_cop_dem_additional_tags(cop_dem_metadata)
            additional_tags.update(
                {"COP_DEM_CONVERTER_VERSION": "2.0", "ELEVATION_DATA": "true"}
            )

            # Use standardized GeoTIFF generation
            return create_standardized_geotiff(
                input_bands=[input_path],
                output_path=output_path,
                product=product,
                band_info=band_info,
                target_resolution=elevation_resolution,
                target_crs=src.crs or CRS.from_epsg(4326),
                compress=self.options.compress_output,
                create_overviews=self.options.output_format.upper() == "COG",
                validate_output=True,
                collection_type="COP_DEM",
                converter_version="2.0",
                additional_tags=additional_tags,
            )

    def _create_cop_dem_additional_tags(
        self,
        cop_dem_metadata: COPDEMMetadata,
    ) -> dict[str, str]:
        """Create COP-DEM specific additional metadata tags for standardized GeoTIFF generation.

        Args:
            cop_dem_metadata: COP-DEM metadata

        Returns:
            Dictionary of additional metadata tags
        """
        tags = {
            "AREA_OR_POINT": "Point",
            # COP-DEM specific metadata
            "COP_DEM_RESOLUTION": cop_dem_metadata.resolution.value,
            "COP_DEM_COVERAGE": cop_dem_metadata.coverage.value,
            "COP_DEM_FORMAT": cop_dem_metadata.format_type.value,
            "COP_DEM_VERSION": cop_dem_metadata.version,
            # Spatial reference information
            "VERTICAL_DATUM": cop_dem_metadata.vertical_datum,
            "HORIZONTAL_DATUM": cop_dem_metadata.horizontal_datum,
            "SPATIAL_REFERENCE_SYSTEM": cop_dem_metadata.spatial_reference_system,
            # Elevation metadata
            "ELEVATION_UNIT": cop_dem_metadata.elevation_unit,
            "DATA_TYPE": "Elevation",
            "DATA_DESCRIPTION": f"COP-DEM {cop_dem_metadata.resolution.value} resolution elevation data",
        }

        # Add grid information if available
        if cop_dem_metadata.grid_id:
            grid_info = cop_dem_metadata.grid_id
            tags.update(
                {
                    "GRID_ID": grid_info.grid_id,
                    "GRID_LAT_HEM": grid_info.latitude_hemisphere,
                    "GRID_LON_HEM": grid_info.longitude_hemisphere,
                    "GRID_LAT_DEG": str(grid_info.latitude_degrees),
                    "GRID_LON_DEG": str(grid_info.longitude_degrees),
                }
            )

        # Add elevation statistics if available
        if cop_dem_metadata.elevation_min is not None:
            tags["ELEVATION_MIN"] = str(cop_dem_metadata.elevation_min)
        if cop_dem_metadata.elevation_max is not None:
            tags["ELEVATION_MAX"] = str(cop_dem_metadata.elevation_max)
        if cop_dem_metadata.elevation_mean is not None:
            tags["ELEVATION_MEAN"] = str(cop_dem_metadata.elevation_mean)
        if cop_dem_metadata.nodata_value is not None:
            tags["NODATA_VALUE"] = str(cop_dem_metadata.nodata_value)

        return tags

    # Note: _add_cog_overviews method removed - now handled by standardized GeoTIFF generation

    async def _generate_cop_dem_metadata_json(
        self,
        output_path: Path,
        product: CDSEProduct,
        cop_dem_metadata: COPDEMMetadata,
    ) -> None:
        """Generate comprehensive JSON metadata for the converted COP-DEM file.

        Args:
            output_path: Path to output GeoTIFF
            product: Original product information
            cop_dem_metadata: COP-DEM metadata
        """
        try:
            # Extract spatial metadata from the converted file
            spatial_metadata = self._extract_spatial_metadata(output_path)

            # Create comprehensive metadata
            metadata = {
                "conversion_info": self.get_conversion_metadata(product),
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
                "cop_dem_metadata": cop_dem_metadata.to_dict(),
                "spatial_info": spatial_metadata,
                "grid_info": self._generate_grid_metadata(
                    cop_dem_metadata, spatial_metadata
                ),
                "elevation_info": self._generate_elevation_metadata(
                    cop_dem_metadata, output_path
                ),
                "quality_info": self._generate_quality_metadata(cop_dem_metadata),
                "coordinate_system": {
                    "horizontal_datum": cop_dem_metadata.horizontal_datum,
                    "vertical_datum": cop_dem_metadata.vertical_datum,
                    "spatial_reference_system": cop_dem_metadata.spatial_reference_system,
                    "grid_system": "1-degree tiles",
                },
            }

            # Save metadata as JSON
            metadata_path = output_path.with_suffix(".json")
            MetadataExtractor.save_metadata_as_json(metadata, metadata_path)
            logger.info(f"Generated COP-DEM metadata JSON: {metadata_path}")

        except Exception as e:
            logger.warning(f"Failed to generate COP-DEM metadata JSON: {e}")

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

    def _generate_grid_metadata(
        self, cop_dem_metadata: COPDEMMetadata, spatial_info: dict[str, Any]
    ) -> dict[str, Any]:
        """Generate grid-specific metadata.

        Args:
            cop_dem_metadata: COP-DEM metadata
            spatial_info: Spatial metadata from the file

        Returns:
            Dictionary with grid metadata
        """
        grid_info = {
            "grid_system": "1-degree tiles",
            "tile_size_degrees": 1.0,
        }

        if cop_dem_metadata.grid_id:
            grid_info.update(cop_dem_metadata.grid_id.to_dict())

        # Calculate grid coverage from spatial info
        if spatial_info.get("bounds"):
            bounds = spatial_info["bounds"]
            grid_info.update(
                {
                    "bounds_decimal_degrees": bounds,
                    "tile_coverage": {
                        "width_degrees": bounds["east"] - bounds["west"],
                        "height_degrees": bounds["north"] - bounds["south"],
                    },
                }
            )

        return grid_info

    def _generate_elevation_metadata(
        self, cop_dem_metadata: COPDEMMetadata, file_path: Path
    ) -> dict[str, Any]:
        """Generate elevation-specific metadata.

        Args:
            cop_dem_metadata: COP-DEM metadata
            file_path: Path to elevation file

        Returns:
            Dictionary with elevation metadata
        """
        elevation_info = {
            "unit": cop_dem_metadata.elevation_unit,
            "vertical_datum": cop_dem_metadata.vertical_datum,
            "data_type": "Digital Elevation Model",
        }

        # Add statistics if available
        if cop_dem_metadata.elevation_min is not None:
            elevation_info["statistics"] = {
                "minimum": cop_dem_metadata.elevation_min,
                "maximum": cop_dem_metadata.elevation_max,
                "mean": cop_dem_metadata.elevation_mean,
            }

        # Add nodata information
        if cop_dem_metadata.nodata_value is not None:
            elevation_info["nodata_value"] = cop_dem_metadata.nodata_value

        # Add resolution information
        resolution_meters = {
            COPDEMResolution.RES_10M: 10,
            COPDEMResolution.RES_30M: 30,
            COPDEMResolution.RES_90M: 90,
        }.get(cop_dem_metadata.resolution, 30)

        elevation_info["resolution"] = {
            "value": resolution_meters,
            "unit": "meters",
            "description": f"{resolution_meters}m resolution elevation data",
        }

        return elevation_info

    def _generate_quality_metadata(
        self, cop_dem_metadata: COPDEMMetadata
    ) -> dict[str, Any]:
        """Generate quality and accuracy metadata.

        Args:
            cop_dem_metadata: COP-DEM metadata

        Returns:
            Dictionary with quality metadata
        """
        # Vertical accuracy based on resolution
        vertical_accuracy = {
            COPDEMResolution.RES_10M: "< 2m (90% linear error)",
            COPDEMResolution.RES_30M: "< 4m (90% linear error)",
            COPDEMResolution.RES_90M: "< 4m (90% linear error)",
        }.get(cop_dem_metadata.resolution, "< 4m (90% linear error)")

        return {
            "vertical_accuracy": vertical_accuracy,
            "processing_level": cop_dem_metadata.processing_level.value,
            "data_source": f"{cop_dem_metadata.platform.value} {cop_dem_metadata.instrument.value}",
            "reprocessed": cop_dem_metadata.reprocessed,
            "format_compliance": {
                "cog_compliant": True,
                "tiled": True,
                "overviews": True,
                "compression": "LZW" if cop_dem_metadata.compression else None,
            },
        }

    async def validate_converted_output(
        self,
        output_path: Path,
        original_product: CDSEProduct,
    ) -> bool:
        """Validate converted COP-DEM output file.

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

                # Check for valid elevation data
                first_band = src.read(1, masked=True)
                if first_band.mask.all():
                    raise CDSEValidationError(
                        "Output GeoTIFF contains only nodata values"
                    )

                # Validate elevation range (reasonable for Earth's surface)
                valid_data = first_band.compressed()
                if len(valid_data) > 0:
                    min_elev = valid_data.min()
                    max_elev = valid_data.max()

                    # Check for reasonable elevation range (-500m to 9000m)
                    if min_elev < -500 or max_elev > 9000:
                        logger.warning(
                            f"Elevation range may be unrealistic: {min_elev} to {max_elev} meters"
                        )

            # Check COG compliance if requested
            if self.options.output_format.upper() == "COG":
                if not validation_result.get("is_cog", False):
                    logger.warning("Output is not COG compliant, but validation passed")

            logger.info(f"COP-DEM validation passed for {output_path}")
            logger.debug(
                f"Output dimensions: {validation_result.get('width', 'unknown')}x{validation_result.get('height', 'unknown')}, "
                f"bands: {validation_result.get('band_count', 'unknown')}, "
                f"CRS: {validation_result.get('projection', 'unknown')}"
            )

            return True

        except Exception as e:
            raise CDSEValidationError(f"COP-DEM output validation failed: {e}") from e
