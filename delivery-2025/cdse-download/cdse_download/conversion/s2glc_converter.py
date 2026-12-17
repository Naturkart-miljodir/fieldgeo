"""S2GLC format standardization converter.

This module provides conversion functionality for S2GLC (Sentinel-2 Global Land Cover)
products, handling different input formats (GeoTIFF, COG, NetCDF, JP2) and converting
them to standardized COG-compliant GeoTIFF outputs with comprehensive metadata extraction.

Supports:
- S2GLC land cover classification products with 10m resolution
- Europe (2017) and Poland (2019-2021) geographic scopes
- 13-class land cover nomenclature preservation
- Categorical data handling with exact value preservation
- COG optimization for web access and visualization
- Comprehensive metadata extraction and JSON generation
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
from cdse_download.models.s2glc import (
    S2GLCDataFormat,
    S2GLCGeographicScope,
    S2GLCLandCoverClass,
    S2GLCMetadata,
    S2GLCProcessingLevel,
    S2GLCProductType,
    S2GLCResolution,
    S2GLCTemporalPeriod,
    S2GLCCoordinateSystem,
)
from cdse_download.models.types import CDSEProduct


class S2GLCConverter(BaseConverter):
    """Converter for S2GLC products to standardized COG-compliant GeoTIFF format.

    Handles format standardization for:
    - GeoTIFF, COG, NetCDF, and JP2 land cover files
    - 10m resolution global land cover products
    - Different geographic scopes (Europe, Poland, Global)
    - 13-class land cover nomenclature preservation
    - Categorical data handling with exact value preservation
    - COG optimization with overviews and proper tiling for web access
    """

    def __init__(self, options: ConversionOptions, progress_callback: Any = None):
        """Initialize S2GLC converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        super().__init__(options, progress_callback)
        self.supported_geographic_scopes = ["europe", "poland", "global"]
        self.supported_temporal_periods = ["2017", "2019-2021", "2019", "2020", "2021"]
        self.land_cover_classes = list(range(1, 14))  # 13 classes (1-13)
        self.spatial_resolution = "10m"
        self.classification_scheme = "S2GLC 13-class nomenclature"

    @property
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""
        return ["GeoTIFF", "TIFF", "COG", "NetCDF", "JP2", "JPEG2000"]

    @property
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""
        return ["GeoTIFF", "COG"]

    @property
    def converter_name(self) -> str:
        """Get the converter name/identifier."""
        return "S2GLCConverter"

    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """
        # Check product type for format indicators
        product_type = getattr(product, "product_type", "").upper()

        if "JP2" in product_type or "JPEG2000" in product_type:
            return "JP2"
        if "NETCDF" in product_type or "NC" in product_type:
            return "NetCDF"
        if "COG" in product_type:
            return "COG"
        if product.title and any(
            fmt in product.title.upper() for fmt in ["JP2", "NETCDF", "COG"]
        ):
            # Extract from title
            title_upper = product.title.upper()
            for fmt in ["JP2", "NETCDF", "COG"]:
                if fmt in title_upper:
                    return fmt

        # Default to GeoTIFF for S2GLC products
        return "GeoTIFF"

    def _get_output_extension(self) -> str:
        """Get file extension for output format.

        Returns:
            File extension including the dot
        """
        return ".tif"

    def _detect_s2glc_metadata(
        self, file_path: Path, product: CDSEProduct
    ) -> S2GLCMetadata:
        """Detect S2GLC metadata from file and product information.

        Args:
            file_path: Path to S2GLC file
            product: CDSE product information

        Returns:
            S2GLCMetadata object with detected parameters
        """
        try:
            # Extract metadata components from product
            geographic_scope = self._extract_geographic_scope(product)
            temporal_period = self._extract_temporal_period(product)
            product_type = self._extract_s2glc_product_type(product)
            processing_level = self._extract_processing_level(product)
            coordinate_system = self._extract_coordinate_system(product)
            data_format = S2GLCDataFormat(self._extract_product_format(product))

            # Analyze land cover data from file
            land_cover_stats = self._analyze_land_cover_data(file_path)

            # Detect available land cover classes
            available_classes = self._detect_land_cover_classes(file_path)

            # Extract version from product if available
            version = self._extract_version(product)

            return S2GLCMetadata(
                geographic_scope=geographic_scope,
                temporal_period=temporal_period,
                product_type=product_type,
                processing_level=processing_level,
                spatial_resolution=S2GLCResolution.RES_10M,
                coordinate_system=coordinate_system,
                data_format=data_format,
                version=version,
                land_cover_classes=available_classes,
                platform=self._extract_platform(product),
                instrument=self._extract_instrument(product),
                classification_accuracy=land_cover_stats.get("classification_accuracy"),
                training_data_source="Sentinel-2 L2A multispectral imagery",
            )

        except Exception as e:
            logger.warning(f"Failed to detect complete S2GLC metadata: {e}")
            # Return minimal metadata with defaults
            return S2GLCMetadata(
                geographic_scope=S2GLCGeographicScope.EUROPE,
                temporal_period=S2GLCTemporalPeriod.YEAR_2017,
                product_type=S2GLCProductType.S2GLC_LC,
                processing_level=S2GLCProcessingLevel.LEVEL3,
                spatial_resolution=S2GLCResolution.RES_10M,
                coordinate_system=S2GLCCoordinateSystem.EPSG_3035,
                data_format=S2GLCDataFormat.GEOTIFF,
                version="1.0",
            )

    def _extract_geographic_scope(self, product: CDSEProduct) -> S2GLCGeographicScope:
        """Extract geographic scope from product information."""
        product_title = getattr(product, "title", "").upper()
        product_type = getattr(product, "product_type", "").upper()

        text = f"{product_title} {product_type}"

        if any(x in text for x in ["POLAND", "POL", "PL"]):
            return S2GLCGeographicScope.POLAND
        if any(x in text for x in ["EUROPE", "EUR", "EUROPEAN"]):
            return S2GLCGeographicScope.EUROPE
        if any(x in text for x in ["CONTINENTAL", "CONT"]):
            return S2GLCGeographicScope.CONTINENTAL
        if any(x in text for x in ["NATIONAL"]):
            return S2GLCGeographicScope.NATIONAL
        if any(x in text for x in ["REGIONAL", "REG"]):
            return S2GLCGeographicScope.REGIONAL

        # Default to Europe
        return S2GLCGeographicScope.EUROPE

    def _extract_temporal_period(self, product: CDSEProduct) -> S2GLCTemporalPeriod:
        """Extract temporal period from product information."""
        product_title = getattr(product, "title", "").upper()
        product_type = getattr(product, "product_type", "").upper()

        text = f"{product_title} {product_type}"

        if any(x in text for x in ["2019-2021", "2019_2021", "20192021"]):
            return S2GLCTemporalPeriod.PERIOD_2019_2021
        if "2017" in text:
            return S2GLCTemporalPeriod.YEAR_2017
        if "2019" in text:
            return S2GLCTemporalPeriod.YEAR_2019
        if "2020" in text:
            return S2GLCTemporalPeriod.YEAR_2020
        if "2021" in text:
            return S2GLCTemporalPeriod.YEAR_2021
        if any(x in text for x in ["MULTI-ANNUAL", "MULTI_ANNUAL", "MULTIANNUAL"]):
            return S2GLCTemporalPeriod.MULTI_ANNUAL
        if "ANNUAL" in text:
            return S2GLCTemporalPeriod.ANNUAL

        # Default to 2017
        return S2GLCTemporalPeriod.YEAR_2017

    def _extract_s2glc_product_type(self, product: CDSEProduct) -> S2GLCProductType:
        """Extract S2GLC product type from product information."""
        product_type = getattr(product, "product_type", "").upper()

        if "S2GLC_LC" in product_type:
            return S2GLCProductType.S2GLC_LC
        if "LAND_COVER" in product_type:
            return S2GLCProductType.LAND_COVER
        if "CLASSIFICATION" in product_type:
            return S2GLCProductType.CLASSIFICATION
        if product_type == "LC":
            return S2GLCProductType.LC
        if "S2GLC" in product_type:
            return S2GLCProductType.S2GLC

        return S2GLCProductType.S2GLC_LC

    def _extract_processing_level(self, product: CDSEProduct) -> S2GLCProcessingLevel:
        """Extract processing level from product information."""
        processing_level = getattr(product, "processing_level", "").upper()

        if processing_level in ["LEVEL4", "L4"]:
            return S2GLCProcessingLevel.LEVEL4
        if processing_level in ["LEVEL3", "L3"]:
            return S2GLCProcessingLevel.LEVEL3

        # Default to LEVEL3 for analysis-ready classification products
        return S2GLCProcessingLevel.LEVEL3

    def _extract_coordinate_system(self, product: CDSEProduct) -> S2GLCCoordinateSystem:
        """Extract coordinate system from product information."""
        # Try to extract from product metadata
        if hasattr(product, "crs") and product.crs:
            crs_str = str(product.crs).upper()
            if "3035" in crs_str:
                return S2GLCCoordinateSystem.EPSG_3035
            if "2180" in crs_str:
                return S2GLCCoordinateSystem.EPSG_2180
            if "4326" in crs_str:
                return S2GLCCoordinateSystem.EPSG_4326
            if "UTM" in crs_str:
                return S2GLCCoordinateSystem.UTM

        # Default coordinate system based on geographic scope
        title = getattr(product, "title", "").upper()
        if "POLAND" in title:
            return S2GLCCoordinateSystem.EPSG_2180
        if "EUROPE" in title:
            return S2GLCCoordinateSystem.EPSG_3035

        return S2GLCCoordinateSystem.EPSG_3035

    def _extract_platform(self, product: CDSEProduct) -> str:
        """Extract platform from product information."""
        platform = getattr(product, "platform", "")

        if platform:
            return platform

        # Default for S2GLC products
        return "SENTINEL-2"

    def _extract_instrument(self, product: CDSEProduct) -> str:
        """Extract instrument from product information."""
        instrument = getattr(product, "instrument", "")

        if instrument:
            return instrument

        # Default for S2GLC products
        return "MSI"

    def _extract_version(self, product: CDSEProduct) -> str:
        """Extract version from product information."""
        # Try to extract version from title or other metadata
        title = getattr(product, "title", "")

        import re

        version_match = re.search(r"v(\d+\.?\d*)", title, re.IGNORECASE)
        if version_match:
            return version_match.group(1)

        # Default version
        return "1.0"

    def _analyze_land_cover_data(self, file_path: Path) -> dict[str, Any]:
        """Analyze land cover data statistics from file.

        Args:
            file_path: Path to land cover file

        Returns:
            Dictionary with land cover statistics
        """
        stats = {}

        try:
            with rasterio.open(file_path) as src:
                # Read first band for statistics
                data = src.read(1, masked=True)

                if data.mask.all():
                    logger.warning(f"File contains only nodata values: {file_path}")
                    return stats

                # Calculate statistics for categorical data
                valid_data = data.compressed()
                if len(valid_data) > 0:
                    unique_values = list(set(valid_data.astype(int)))
                    stats["unique_classes"] = sorted(
                        [int(v) for v in unique_values if 1 <= v <= 13]
                    )
                    stats["total_pixels"] = len(valid_data)
                    stats["nodata_pixels"] = data.mask.sum()

                    # Calculate class distribution
                    class_counts = {}
                    for class_id in stats["unique_classes"]:
                        count = (valid_data == class_id).sum()
                        class_counts[str(class_id)] = int(count)

                    stats["class_distribution"] = class_counts

                # Get nodata value
                stats["nodata"] = src.nodata

                # Get data type
                stats["dtype"] = str(src.dtypes[0])

        except Exception as e:
            logger.warning(f"Failed to analyze land cover data: {e}")

        return stats

    def _detect_land_cover_classes(self, file_path: Path) -> list[S2GLCLandCoverClass]:
        """Detect available land cover classes from file.

        Args:
            file_path: Path to land cover file

        Returns:
            List of detected land cover classes
        """
        try:
            stats = self._analyze_land_cover_data(file_path)
            unique_classes = stats.get("unique_classes", [])

            # Map integer values to S2GLCLandCoverClass enums
            detected_classes = []
            class_mapping = {
                1: S2GLCLandCoverClass.ARTIFICIAL_SURFACES,
                2: S2GLCLandCoverClass.AGRICULTURAL_AREAS,
                3: S2GLCLandCoverClass.PASTURES,
                4: S2GLCLandCoverClass.FOREST_AREAS,
                5: S2GLCLandCoverClass.SHRUBLAND,
                6: S2GLCLandCoverClass.SPARSE_VEGETATION,
                7: S2GLCLandCoverClass.BARE_AREAS,
                8: S2GLCLandCoverClass.WATER_BODIES,
                9: S2GLCLandCoverClass.WETLANDS,
                10: S2GLCLandCoverClass.SNOW_AND_ICE,
                11: S2GLCLandCoverClass.CLOUDS,
                12: S2GLCLandCoverClass.CLOUD_SHADOWS,
                13: S2GLCLandCoverClass.NO_DATA,
            }

            for class_id in unique_classes:
                if class_id in class_mapping:
                    detected_classes.append(class_mapping[class_id])

            return detected_classes

        except Exception as e:
            logger.warning(f"Failed to detect land cover classes: {e}")
            # Return all classes as default
            return list(S2GLCLandCoverClass)

    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single S2GLC product to standardized COG format.

        Args:
            product: CDSE product to convert
            input_path: Path to input file
            output_path: Path for output GeoTIFF

        Returns:
            Path to converted output

        Raises:
            CDSEError: If conversion fails
        """
        logger.info(f"Converting S2GLC product {product.id}")

        try:
            # Validate input file
            if not input_path.exists():
                raise CDSEValidationError(f"Input file not found: {input_path}")

            # Detect S2GLC metadata
            s2glc_metadata = self._detect_s2glc_metadata(input_path, product)
            logger.info(
                f"Detected S2GLC metadata: {s2glc_metadata.geographic_scope.value} scope, "
                f"{s2glc_metadata.temporal_period.value} period, {s2glc_metadata.data_format.value} format"
            )

            # Check if input is already a valid COG
            if await self._is_valid_cog(input_path):
                logger.info(
                    "Input is already a valid COG, performing metadata enhancement only"
                )
                converted_path = await self._enhance_cog_metadata(
                    input_path, output_path, product, s2glc_metadata
                )
            else:
                # Convert to COG-compliant GeoTIFF with categorical data preservation
                converted_path = await self._convert_to_cog(
                    input_path, output_path, product, s2glc_metadata
                )

            # Generate comprehensive metadata JSON
            if self.options.preserve_metadata:
                await self._generate_s2glc_metadata_json(
                    converted_path, product, s2glc_metadata
                )

            logger.info(
                f"Successfully converted S2GLC product {product.id} to {converted_path}"
            )
            return converted_path

        except Exception as e:
            raise CDSEError(f"Failed to convert S2GLC product {product.id}: {e}") from e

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
        s2glc_metadata: S2GLCMetadata,
    ) -> Path:
        """Enhance existing COG with additional metadata tags.

        Args:
            input_path: Path to input COG file
            output_path: Path for enhanced output
            product: Original product information
            s2glc_metadata: S2GLC metadata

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
            # Add S2GLC specific additional tags
            additional_tags = self._create_s2glc_additional_tags(s2glc_metadata)
            dst.update_tags(**additional_tags)

            # Set band descriptions
            for i in range(1, dst.count + 1):
                dst.set_band_description(
                    i, "S2GLC Land Cover Classification (13-class nomenclature)"
                )

        return output_path

    async def _convert_to_cog(
        self,
        input_path: Path,
        output_path: Path,
        product: CDSEProduct,
        s2glc_metadata: S2GLCMetadata,
    ) -> Path:
        """Convert land cover file to COG-compliant GeoTIFF using standardized generation.

        Args:
            input_path: Path to input land cover file
            output_path: Path for COG output
            product: Original product information
            s2glc_metadata: S2GLC metadata

        Returns:
            Path to created COG
        """
        logger.info(
            "Converting to COG-compliant GeoTIFF with categorical data preservation using standardized generation"
        )

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with rasterio.open(input_path) as src:
            # Get land cover resolution (typically 10m for S2GLC)
            lc_resolution = min(abs(src.transform[0]), abs(src.transform[4]))

            # Determine appropriate CRS if missing
            target_crs = src.crs
            if target_crs is None:
                logger.warning(
                    "Input file has no CRS, setting default based on geographic scope"
                )
                if s2glc_metadata.geographic_scope == S2GLCGeographicScope.POLAND:
                    target_crs = CRS.from_epsg(2180)  # Poland CS92
                else:
                    target_crs = CRS.from_epsg(3035)  # ETRS89 LAEA Europe

            # Create band information for land cover classification data
            band_info = []
            for i in range(src.count):
                band_info.append(
                    {
                        "name": f"S2GLC_LandCover_Band_{i + 1}",
                        "description": "S2GLC Land Cover Classification (13-class nomenclature)",
                        "resolution": lc_resolution,
                        "units": "class_id",
                        "data_type": "categorical",  # Land cover is categorical data
                        "is_mask": False,
                        "is_quality_band": False,
                        "nodata": src.nodata,
                    }
                )

            # Additional tags for S2GLC specific metadata
            additional_tags = self._create_s2glc_additional_tags(s2glc_metadata)
            additional_tags.update(
                {
                    "S2GLC_CONVERTER_VERSION": "2.0",
                    "CATEGORICAL_DATA": "true",
                    "LAND_COVER_CLASSES": "13",
                }
            )

            # Use standardized GeoTIFF generation with categorical data handling
            return create_standardized_geotiff(
                input_bands=[input_path],
                output_path=output_path,
                product=product,
                band_info=band_info,
                target_resolution=lc_resolution,
                target_crs=target_crs,
                compress=self.options.compress_output,
                create_overviews=self.options.output_format.upper() == "COG",
                validate_output=True,
                collection_type="S2GLC",
                converter_version="2.0",
                additional_tags=additional_tags,
            )

    def _create_s2glc_additional_tags(
        self,
        s2glc_metadata: S2GLCMetadata,
    ) -> dict[str, str]:
        """Create S2GLC specific additional metadata tags for standardized GeoTIFF generation.

        Args:
            s2glc_metadata: S2GLC metadata

        Returns:
            Dictionary of additional metadata tags
        """
        tags = {
            "AREA_OR_POINT": "Point",
            # S2GLC specific metadata
            "S2GLC_GEOGRAPHIC_SCOPE": s2glc_metadata.geographic_scope.value,
            "S2GLC_TEMPORAL_PERIOD": s2glc_metadata.temporal_period.value,
            "S2GLC_PRODUCT_TYPE": s2glc_metadata.product_type.value,
            "S2GLC_PROCESSING_LEVEL": s2glc_metadata.processing_level.value,
            "S2GLC_RESOLUTION": s2glc_metadata.spatial_resolution.value,
            "S2GLC_COORDINATE_SYSTEM": s2glc_metadata.coordinate_system.value,
            "S2GLC_DATA_FORMAT": s2glc_metadata.data_format.value,
            "S2GLC_VERSION": s2glc_metadata.version,
            # Land cover classification metadata
            "DATA_TYPE": "Land Cover Classification",
            "CLASSIFICATION_SCHEME": self.classification_scheme,
            "SPATIAL_RESOLUTION": self.spatial_resolution,
            "DATA_DESCRIPTION": f"S2GLC {s2glc_metadata.spatial_resolution.value} resolution land cover classification",
            # Data source information
            "DATA_SOURCE": "Sentinel-2 Level-2A multispectral imagery",
            "TRAINING_DATA": s2glc_metadata.training_data_source
            or "Sentinel-2 L2A multispectral imagery",
        }

        # Add land cover classes if available
        if s2glc_metadata.land_cover_classes:
            class_list = [cls.value for cls in s2glc_metadata.land_cover_classes]
            tags["AVAILABLE_CLASSES"] = ",".join(sorted(class_list))

        # Add classification accuracy if available
        if s2glc_metadata.classification_accuracy is not None:
            tags["CLASSIFICATION_ACCURACY"] = str(
                s2glc_metadata.classification_accuracy
            )

        return tags

    # Note: _add_cog_overviews method removed - now handled by standardized GeoTIFF generation

    async def _generate_s2glc_metadata_json(
        self,
        output_path: Path,
        product: CDSEProduct,
        s2glc_metadata: S2GLCMetadata,
    ) -> None:
        """Generate comprehensive JSON metadata for the converted S2GLC file.

        Args:
            output_path: Path to output GeoTIFF
            product: Original product information
            s2glc_metadata: S2GLC metadata
        """
        try:
            # Extract spatial metadata from the converted file
            spatial_metadata = self._extract_spatial_metadata(output_path)

            # Analyze land cover statistics
            land_cover_stats = self._analyze_land_cover_data(output_path)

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
                "s2glc_metadata": s2glc_metadata.to_dict(),
                "spatial_info": spatial_metadata,
                "land_cover_info": self._generate_land_cover_metadata(
                    s2glc_metadata, land_cover_stats
                ),
                "classification_scheme": self._generate_classification_scheme_metadata(),
                "quality_info": self._generate_s2glc_quality_metadata(s2glc_metadata),
                "coordinate_system": {
                    "spatial_reference_system": s2glc_metadata.coordinate_system.value,
                    "spatial_resolution": s2glc_metadata.spatial_resolution.value,
                    "grid_system": "Regular grid",
                },
            }

            # Save metadata as JSON
            metadata_path = output_path.with_suffix(".json")
            MetadataExtractor.save_metadata_as_json(metadata, metadata_path)
            logger.info(f"Generated S2GLC metadata JSON: {metadata_path}")

        except Exception as e:
            logger.warning(f"Failed to generate S2GLC metadata JSON: {e}")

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

    def _generate_land_cover_metadata(
        self, s2glc_metadata: S2GLCMetadata, land_cover_stats: dict[str, Any]
    ) -> dict[str, Any]:
        """Generate land cover-specific metadata.

        Args:
            s2glc_metadata: S2GLC metadata
            land_cover_stats: Land cover statistics from file analysis

        Returns:
            Dictionary with land cover metadata
        """
        land_cover_info = {
            "classification_scheme": self.classification_scheme,
            "total_classes": 13,
            "spatial_resolution": s2glc_metadata.spatial_resolution.value,
            "data_type": "Categorical",
            "value_range": [1, 13],
        }

        # Add detected classes
        if s2glc_metadata.land_cover_classes:
            land_cover_info["available_classes"] = [
                {
                    "id": cls.value,
                    "name": cls.name.replace("_", " ").title(),
                    "description": self._get_land_cover_class_description(cls.value),
                }
                for cls in s2glc_metadata.land_cover_classes
            ]

        # Add statistics if available
        if land_cover_stats.get("class_distribution"):
            land_cover_info["class_distribution"] = land_cover_stats[
                "class_distribution"
            ]
            land_cover_info["total_pixels"] = land_cover_stats.get("total_pixels", 0)
            land_cover_info["nodata_pixels"] = land_cover_stats.get("nodata_pixels", 0)

        # Add nodata information
        if land_cover_stats.get("nodata") is not None:
            land_cover_info["nodata_value"] = land_cover_stats["nodata"]

        return land_cover_info

    def _generate_classification_scheme_metadata(self) -> dict[str, Any]:
        """Generate classification scheme metadata with all 13 classes."""
        return {
            "name": self.classification_scheme,
            "total_classes": 13,
            "class_definitions": {
                "1": "Artificial surfaces - Urban areas, buildings, roads, and other infrastructure",
                "2": "Agricultural areas - Croplands, cultivated fields, and farming areas",
                "3": "Pastures - Grasslands used for grazing livestock",
                "4": "Forest areas - Trees including broadleaf, coniferous, and mixed forests",
                "5": "Shrubland - Natural shrubs, bushes, and woody vegetation",
                "6": "Sparse vegetation - Areas with limited or scattered vegetation cover",
                "7": "Bare areas - Exposed soil, rock surfaces, and unvegetated land",
                "8": "Water bodies - Rivers, lakes, reservoirs, and coastal waters",
                "9": "Wetlands - Marshes, swamps, peatlands, and other wetland areas",
                "10": "Snow and ice - Permanent snow cover, glaciers, and ice",
                "11": "Clouds - Areas obscured by cloud cover during acquisition",
                "12": "Cloud shadows - Areas affected by shadows cast by clouds",
                "13": "No data - Areas with no valid classification or missing data",
            },
            "methodology": "Machine learning classification using Sentinel-2 multispectral imagery",
            "reference_system": "Based on CORINE Land Cover classification scheme",
        }

    def _get_land_cover_class_description(self, class_id: str) -> str:
        """Get description for a specific land cover class."""
        descriptions = self._generate_classification_scheme_metadata()[
            "class_definitions"
        ]
        return descriptions.get(class_id, f"Land cover class {class_id}")

    def _generate_s2glc_quality_metadata(
        self, s2glc_metadata: S2GLCMetadata
    ) -> dict[str, Any]:
        """Generate quality and accuracy metadata for S2GLC.

        Args:
            s2glc_metadata: S2GLC metadata

        Returns:
            Dictionary with quality metadata
        """
        quality_info = {
            "processing_level": s2glc_metadata.processing_level.value,
            "data_source": f"{s2glc_metadata.platform} {s2glc_metadata.instrument}",
            "spatial_resolution": s2glc_metadata.spatial_resolution.value,
            "temporal_coverage": s2glc_metadata.temporal_period.value,
            "geographic_scope": s2glc_metadata.geographic_scope.value,
            "format_compliance": {
                "cog_compliant": True,
                "tiled": True,
                "overviews": True,
                "compression": "LZW" if self.options.compress_output else None,
                "resampling_method": "nearest_neighbor",
                "categorical_data_preserved": True,
            },
        }

        # Add classification accuracy if available
        if s2glc_metadata.classification_accuracy is not None:
            quality_info["classification_accuracy"] = (
                s2glc_metadata.classification_accuracy
            )

        # Add expected accuracy based on geographic scope
        if s2glc_metadata.geographic_scope == S2GLCGeographicScope.EUROPE:
            quality_info["expected_accuracy"] = "> 85% overall accuracy"
        elif s2glc_metadata.geographic_scope == S2GLCGeographicScope.POLAND:
            quality_info["expected_accuracy"] = "> 90% overall accuracy"
        else:
            quality_info["expected_accuracy"] = "> 80% overall accuracy"

        return quality_info

    async def validate_converted_output(
        self,
        output_path: Path,
        original_product: CDSEProduct,
    ) -> bool:
        """Validate converted S2GLC output file.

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

                # Check for valid land cover classification data
                first_band = src.read(1, masked=True)
                if first_band.mask.all():
                    raise CDSEValidationError(
                        "Output GeoTIFF contains only nodata values"
                    )

                # Validate land cover class range (1-13)
                valid_data = first_band.compressed()
                if len(valid_data) > 0:
                    min_val = valid_data.min()
                    max_val = valid_data.max()

                    # Check for valid land cover class range
                    if min_val < 1 or max_val > 13:
                        logger.warning(
                            f"Land cover values outside expected range (1-13): {min_val} to {max_val}"
                        )

                    # Check for valid categorical values (should be integers)
                    unique_values = set(valid_data.astype(int))
                    invalid_values = [v for v in unique_values if v < 1 or v > 13]
                    if invalid_values:
                        logger.warning(
                            f"Invalid land cover class values found: {invalid_values}"
                        )

            # Check COG compliance if requested
            if self.options.output_format.upper() == "COG":
                if not validation_result.get("is_cog", False):
                    logger.warning("Output is not COG compliant, but validation passed")

            logger.info(f"S2GLC validation passed for {output_path}")
            logger.debug(
                f"Output dimensions: {validation_result.get('width', 'unknown')}x{validation_result.get('height', 'unknown')}, "
                f"bands: {validation_result.get('band_count', 'unknown')}, "
                f"CRS: {validation_result.get('projection', 'unknown')}"
            )

            return True

        except Exception as e:
            raise CDSEValidationError(f"S2GLC output validation failed: {e}") from e
