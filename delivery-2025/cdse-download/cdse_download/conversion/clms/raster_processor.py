"""CLMS raster data processing.

This module contains methods for converting and processing CLMS raster data.
"""

from pathlib import Path

import rasterio
from loguru import logger

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.geotiff_generation import (
    create_standardized_geotiff,
)
from cdse_download.models.clms import CLMSMetadata, CLMSProductType
from cdse_download.models.types import CDSEProduct


async def convert_raster_data(
    input_path: Path,
    output_path: Path,
    product: CDSEProduct,
    clms_metadata: CLMSMetadata,
    options: ConversionOptions,
) -> Path:
    """Convert raster data while preserving native characteristics.

    Args:
        input_path: Path to input raster file
        output_path: Path for output raster
        product: Original product information
        clms_metadata: CLMS metadata
        options: Conversion options

    Returns:
        Path to converted raster
    """
    logger.info(
        "Converting raster data with native resolution/projection preservation using standardized GeoTIFF generation"
    )

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # For CLMS, we need to preserve native resolution/projection
    # Use standardized generation but with native characteristics preserved
    with rasterio.open(input_path) as src:
        # CRITICAL: Preserve native characteristics - get current resolution
        native_resolution = min(abs(src.transform[0]), abs(src.transform[4]))
        native_crs = src.crs

        logger.info(f"Preserving native CRS: {native_crs}")
        logger.info(f"Preserving native resolution: {native_resolution:.6f}")

        # Create band information for CLMS data
        band_info = []
        for i in range(src.count):
            band_desc = _get_band_description(clms_metadata, i + 1)
            band_info.append(
                {
                    "name": f"CLMS_Band_{i + 1}",
                    "description": band_desc,
                    "resolution": native_resolution,
                    "units": clms_metadata.variable_units or "dimensionless",
                    "data_type": "categorical"
                    if _is_categorical_data(clms_metadata)
                    else "continuous",
                    "is_mask": False,
                    "is_quality_band": False,
                }
            )

        # Additional tags for CLMS-specific metadata
        additional_tags = _create_clms_additional_tags(clms_metadata)
        additional_tags.update(
            {
                "NATIVE_RESOLUTION_PRESERVED": "true",
                "NATIVE_PROJECTION_PRESERVED": "true",
                "CLMS_CONVERTER_VERSION": "2.0",
            }
        )

        # Use standardized GeoTIFF generation with native preservation
        return create_standardized_geotiff(
            input_bands=[input_path],
            output_path=output_path,
            product=product,
            band_info=band_info,
            target_resolution=native_resolution,  # Preserve native resolution
            target_crs=native_crs,  # Preserve native CRS
            compress=options.compress_output,
            create_overviews=options.output_format.upper() == "COG",
            validate_output=True,
            collection_type="CLMS",
            converter_version="2.0",
            additional_tags=additional_tags,
        )


def _is_categorical_data(clms_metadata: CLMSMetadata) -> bool:
    """Check if data is categorical (for compression optimization).

    Args:
        clms_metadata: CLMS metadata

    Returns:
        True if data is categorical
    """
    categorical_products = [
        CLMSProductType.CORINE_LAND_COVER,
        CLMSProductType.URBAN_ATLAS,
        CLMSProductType.COASTAL_ZONES,
    ]

    return clms_metadata.product_type in categorical_products


def _get_band_description(clms_metadata: CLMSMetadata, band_index: int) -> str:
    """Get descriptive band name for CLMS data.

    Args:
        clms_metadata: CLMS metadata
        band_index: Band index (1-based)

    Returns:
        Band description
    """
    product_type = clms_metadata.product_type

    base_descriptions = {
        CLMSProductType.CORINE_LAND_COVER: "CORINE Land Cover Classification",
        CLMSProductType.URBAN_ATLAS: "Urban Atlas Classification",
        CLMSProductType.VEGETATION_INDICES: "Vegetation Index",
        CLMSProductType.LEAF_AREA_INDEX: "Leaf Area Index",
        CLMSProductType.FRACTION_VEGETATION_COVER: "Fraction of Vegetation Cover",
        CLMSProductType.FRACTIONAL_SNOW_COVER: "Fractional Snow Cover",
        CLMSProductType.SOIL_MOISTURE: "Soil Moisture",
        CLMSProductType.TEMPERATURE: "Land Surface Temperature",
    }

    base_desc = base_descriptions.get(product_type, "CLMS Land Monitoring Data")

    # Add units if available
    if clms_metadata.variable_units:
        base_desc += f" ({clms_metadata.variable_units})"

    return base_desc


def _create_clms_additional_tags(clms_metadata: CLMSMetadata) -> dict[str, str]:
    """Create CLMS-specific additional metadata tags for standardized GeoTIFF generation.

    Args:
        clms_metadata: CLMS metadata

    Returns:
        Dictionary of additional metadata tags
    """
    tags = {
        # CLMS specific metadata
        "CLMS_DATA_CATEGORY": clms_metadata.data_category.value,
        "CLMS_COVERAGE_TYPE": clms_metadata.coverage_type.value,
        "CLMS_PRODUCT_TYPE": clms_metadata.product_type.value,
        "CLMS_SPATIAL_RESOLUTION": clms_metadata.spatial_resolution.value,
        "CLMS_FREQUENCY": clms_metadata.frequency.value,
        "CLMS_VERSION": clms_metadata.version,
        "CLMS_CRS": clms_metadata.coordinate_reference_system,
        # Data characteristics
        "DATA_TYPE": "Land Monitoring",
        "DATA_DESCRIPTION": f"CLMS {clms_metadata.product_type.value} at {clms_metadata.spatial_resolution.value} resolution",
    }

    # Add variable units if available
    if clms_metadata.variable_units:
        tags["VARIABLE_UNITS"] = clms_metadata.variable_units

    # Add measurement type if available
    if clms_metadata.measurement_type:
        tags["MEASUREMENT_TYPE"] = clms_metadata.measurement_type

    # Add keywords
    if clms_metadata.keywords:
        tags["KEYWORDS"] = ", ".join(clms_metadata.keywords)

    return tags
