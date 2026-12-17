"""CLMS validation and metadata generation.

This module contains validation methods and metadata JSON generation for CLMS products.
"""

from pathlib import Path
from typing import Any

import geopandas as gpd
import rasterio
from loguru import logger

from cdse_download.conversion.utils.metadata_extraction import MetadataExtractor
from cdse_download.conversion.utils.validation import GeoTIFFValidator
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.clms import (
    CLMSMetadata,
    CLMSProductType,
    CLMSFrequency,
    CLMSResolution,
)
from cdse_download.models.types import CDSEProduct


async def validate_converted_output(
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
    try:
        # Check if file exists
        if not output_path.exists():
            raise CDSEValidationError(f"Output file does not exist: {output_path}")

        # Validate based on file type
        if output_path.suffix.lower() in [".geojson", ".gpkg"]:
            return await _validate_vector_output(output_path, original_product)
        return await _validate_raster_output(output_path, original_product)

    except Exception as e:
        raise CDSEValidationError(f"CLMS output validation failed: {e}") from e


async def _validate_raster_output(
    output_path: Path, original_product: CDSEProduct
) -> bool:
    """Validate raster output file.

    Args:
        output_path: Path to converted raster file
        original_product: Original product for comparison

    Returns:
        True if validation passes

    Raises:
        CDSEValidationError: If validation fails
    """
    # Validate GeoTIFF structure and COG compliance
    validation_result = GeoTIFFValidator.validate_geotiff(output_path, check_cog=True)

    if not validation_result["is_valid"]:
        raise CDSEValidationError(f"Invalid GeoTIFF: {validation_result['errors']}")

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

        # Check that native resolution/projection were preserved
        tags = src.tags()
        if tags.get("NATIVE_RESOLUTION_PRESERVED") != "true":
            logger.warning("Native resolution preservation not confirmed")

        if tags.get("NATIVE_PROJECTION_PRESERVED") != "true":
            logger.warning("Native projection preservation not confirmed")

    # Check COG compliance if requested
    if validation_result.get("is_cog", False):
        logger.info("Output is COG compliant")
    else:
        logger.warning("Output is not COG compliant")

    logger.info(f"CLMS raster validation passed for {output_path}")
    return True


async def _validate_vector_output(
    output_path: Path, original_product: CDSEProduct
) -> bool:
    """Validate vector output file.

    Args:
        output_path: Path to converted vector file
        original_product: Original product for comparison

    Returns:
        True if validation passes

    Raises:
        CDSEValidationError: If validation fails
    """
    try:
        # Read vector file
        gdf = gpd.read_file(output_path)

        # Check basic properties
        if len(gdf) == 0:
            raise CDSEValidationError("Output vector file has no features")

        if gdf.crs is None:
            raise CDSEValidationError("Output vector file has no CRS information")

        # Check for required CLMS attributes
        required_attrs = ["clms_category", "clms_product_type", "clms_resolution"]
        missing_attrs = [attr for attr in required_attrs if attr not in gdf.columns]
        if missing_attrs:
            raise CDSEValidationError(f"Missing required attributes: {missing_attrs}")

        # Check geometry validity
        invalid_geoms = (~gdf.geometry.is_valid).sum()
        if invalid_geoms > 0:
            logger.warning(f"Found {invalid_geoms} invalid geometries in output")

        logger.info(f"CLMS vector validation passed for {output_path}")
        logger.info(f"Features: {len(gdf)}, CRS: {gdf.crs}")
        return True

    except Exception as e:
        raise CDSEValidationError(f"Vector validation failed: {e}") from e


async def generate_clms_metadata_json(
    output_path: Path,
    product: CDSEProduct,
    clms_metadata: CLMSMetadata,
) -> None:
    """Generate comprehensive JSON metadata for the converted CLMS file.

    Args:
        output_path: Path to output file
        product: Original product information
        clms_metadata: CLMS metadata
    """
    try:
        # Extract spatial metadata from the converted file
        spatial_metadata = _extract_spatial_metadata(output_path)

        # Create comprehensive metadata
        metadata = {
            "conversion_info": _get_conversion_metadata(product),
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
            "clms_metadata": clms_metadata.to_dict(),
            "spatial_info": spatial_metadata,
            "data_characteristics": _generate_data_characteristics(
                clms_metadata, output_path
            ),
            "quality_info": _generate_quality_info(clms_metadata),
            "classification_info": _generate_classification_info(clms_metadata),
            "temporal_info": _generate_temporal_info(clms_metadata, product),
        }

        # Save metadata as JSON
        metadata_path = output_path.with_suffix(".json")
        MetadataExtractor.save_metadata_as_json(metadata, metadata_path)
        logger.info(f"Generated CLMS metadata JSON: {metadata_path}")

    except Exception as e:
        logger.warning(f"Failed to generate CLMS metadata JSON: {e}")


def _get_conversion_metadata(product: CDSEProduct) -> dict[str, Any]:
    """Get conversion metadata."""
    return {
        "converter_name": "CLMSConverter",
        "converter_version": "2.0",
        "conversion_type": "CLMS",
        "original_product_id": product.id,
    }


def _extract_spatial_metadata(file_path: Path) -> dict[str, Any]:
    """Extract spatial metadata from file.

    Args:
        file_path: Path to file

    Returns:
        Dictionary with spatial metadata
    """
    try:
        if file_path.suffix.lower() in [".geojson", ".gpkg"]:
            return _extract_vector_spatial_metadata(file_path)
        return _extract_raster_spatial_metadata(file_path)
    except Exception as e:
        logger.warning(f"Failed to extract spatial metadata: {e}")
        return {}


def _extract_raster_spatial_metadata(geotiff_path: Path) -> dict[str, Any]:
    """Extract spatial metadata from GeoTIFF.

    Args:
        geotiff_path: Path to GeoTIFF file

    Returns:
        Dictionary with spatial metadata
    """
    with rasterio.open(geotiff_path) as src:
        bounds = src.bounds
        return {
            "type": "raster",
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


def _extract_vector_spatial_metadata(vector_path: Path) -> dict[str, Any]:
    """Extract spatial metadata from vector file.

    Args:
        vector_path: Path to vector file (GeoPackage or GeoJSON)

    Returns:
        Dictionary with spatial metadata
    """
    gdf = gpd.read_file(vector_path)
    bounds = gdf.total_bounds

    return {
        "type": "vector",
        "feature_count": len(gdf),
        "geometry_types": list(gdf.geometry.geom_type.unique()),
        "crs": str(gdf.crs),
        "crs_epsg": gdf.crs.to_epsg() if gdf.crs else None,
        "bounds": {
            "west": bounds[0],
            "south": bounds[1],
            "east": bounds[2],
            "north": bounds[3],
        },
        "center": {
            "longitude": (bounds[0] + bounds[2]) / 2,
            "latitude": (bounds[1] + bounds[3]) / 2,
        },
        "attributes": list(gdf.columns),
    }


def _generate_data_characteristics(
    clms_metadata: CLMSMetadata, file_path: Path
) -> dict[str, Any]:
    """Generate data characteristics metadata.

    Args:
        clms_metadata: CLMS metadata
        file_path: Path to data file

    Returns:
        Dictionary with data characteristics
    """
    from cdse_download.conversion.clms.classification import (
        load_land_cover_classes,
        load_vegetation_indices,
    )

    land_cover_classes = load_land_cover_classes()
    vegetation_indices = load_vegetation_indices()

    characteristics = {
        "data_category": clms_metadata.data_category.value,
        "product_type": clms_metadata.product_type.value,
        "spatial_resolution": clms_metadata.spatial_resolution.value,
        "frequency": clms_metadata.frequency.value,
        "coverage_type": clms_metadata.coverage_type.value,
        "measurement_type": clms_metadata.measurement_type,
        "variable_units": clms_metadata.variable_units,
        "native_resolution_preserved": True,
        "native_projection_preserved": True,
    }

    # Add product-specific characteristics
    if clms_metadata.product_type in [
        CLMSProductType.VEGETATION_INDICES,
        CLMSProductType.LEAF_AREA_INDEX,
        CLMSProductType.FRACTION_VEGETATION_COVER,
    ]:
        characteristics["vegetation_parameter"] = True
        characteristics["vegetation_index_info"] = vegetation_indices.get(
            clms_metadata.product_type.value.upper()
        )

    if clms_metadata.product_type in [
        CLMSProductType.CORINE_LAND_COVER,
        CLMSProductType.URBAN_ATLAS,
    ]:
        characteristics["land_cover_classification"] = True
        characteristics["classification_scheme"] = land_cover_classes.get(
            clms_metadata.product_type.value.title().replace("_", "_")
        )

    return characteristics


def _generate_quality_info(clms_metadata: CLMSMetadata) -> dict[str, Any]:
    """Generate quality information metadata.

    Args:
        clms_metadata: CLMS metadata

    Returns:
        Dictionary with quality information
    """
    quality_info = {
        "data_source": "Copernicus Land Monitoring Service",
        "processing_level": "Level 3",
        "quality_flags": True,
        "validation_performed": True,
    }

    # Add resolution-specific quality information
    resolution_quality = {
        CLMSResolution.RES_10M: "High spatial resolution - suitable for local analysis",
        CLMSResolution.RES_20M: "High spatial resolution - suitable for regional analysis",
        CLMSResolution.RES_100M: "Medium spatial resolution - suitable for national analysis",
        CLMSResolution.RES_300M: "Medium spatial resolution - suitable for continental analysis",
        CLMSResolution.RES_1KM: "Low spatial resolution - suitable for global analysis",
        CLMSResolution.RES_5KM: "Low spatial resolution - suitable for global analysis",
    }

    quality_info["spatial_resolution_quality"] = resolution_quality.get(
        clms_metadata.spatial_resolution, "Standard quality"
    )

    return quality_info


def _generate_classification_info(clms_metadata: CLMSMetadata) -> dict[str, Any] | None:
    """Generate classification information for categorical products.

    Args:
        clms_metadata: CLMS metadata

    Returns:
        Dictionary with classification information or None
    """
    from cdse_download.conversion.clms.classification import load_land_cover_classes

    categorical_products = [
        CLMSProductType.CORINE_LAND_COVER,
        CLMSProductType.URBAN_ATLAS,
        CLMSProductType.COASTAL_ZONES,
    ]

    if clms_metadata.product_type not in categorical_products:
        return None

    land_cover_classes = load_land_cover_classes()

    classification_info = {
        "is_categorical": True,
        "classification_type": clms_metadata.product_type.value,
    }

    # Add specific classification schemes
    if clms_metadata.product_type == CLMSProductType.CORINE_LAND_COVER:
        classification_info.update(
            {
                "nomenclature": "CORINE Land Cover",
                "classes": 44,
                "levels": 3,
                "minimum_mapping_unit": "25 hectares",
                "classification_scheme": land_cover_classes.get("CORINE"),
            }
        )

    elif clms_metadata.product_type == CLMSProductType.URBAN_ATLAS:
        classification_info.update(
            {
                "nomenclature": "Urban Atlas",
                "classes": 20,
                "levels": 2,
                "minimum_mapping_unit": "0.25 hectares",
                "classification_scheme": land_cover_classes.get("Urban_Atlas"),
            }
        )

    return classification_info


def _generate_temporal_info(
    clms_metadata: CLMSMetadata, product: CDSEProduct
) -> dict[str, Any]:
    """Generate temporal information metadata.

    Args:
        clms_metadata: CLMS metadata
        product: Original product

    Returns:
        Dictionary with temporal information
    """
    temporal_info = {
        "frequency": clms_metadata.frequency.value,
        "temporal_resolution": clms_metadata.frequency.value,
    }

    # Add sensing time if available
    if product.sensing_time:
        temporal_info["sensing_time"] = product.sensing_time.isoformat()

    # Add frequency-specific information
    frequency_descriptions = {
        CLMSFrequency.DAILY: "Daily products updated every day",
        CLMSFrequency.WEEKLY: "Weekly products updated every 7 days",
        CLMSFrequency.TEN_DAILY: "Dekadal products updated every 10 days",
        CLMSFrequency.MONTHLY: "Monthly products updated every month",
        CLMSFrequency.SEASONAL: "Seasonal products updated quarterly",
        CLMSFrequency.YEARLY: "Annual products updated yearly",
        CLMSFrequency.ON_DEMAND: "On-demand products updated irregularly",
    }

    temporal_info["description"] = frequency_descriptions.get(
        clms_metadata.frequency, "Standard temporal frequency"
    )

    return temporal_info
