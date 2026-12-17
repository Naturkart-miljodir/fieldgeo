"""CLMS metadata detection and extraction.

This module contains methods for detecting and extracting metadata from CLMS products.
"""

import re
from pathlib import Path

import fiona
import rasterio
from loguru import logger
from rasterio.crs import CRS

from cdse_download.models.clms import CLMSDataCategory
from cdse_download.models.clms import CLMSFrequency
from cdse_download.models.clms import CLMSMetadata
from cdse_download.models.clms import CLMSProductType
from cdse_download.models.clms import CLMSResolution
from cdse_download.models.clms import CLMSCoverageType
from cdse_download.models.types import CDSEProduct


def detect_clms_metadata(file_path: Path, product: CDSEProduct) -> CLMSMetadata:
    """Detect CLMS metadata from file and product information.

    Args:
        file_path: Path to CLMS file
        product: CDSE product information

    Returns:
        CLMSMetadata object with detected parameters
    """
    try:
        # Extract basic metadata from product
        data_category = _extract_data_category(product)
        coverage_type = _extract_coverage_type(product)
        product_type = _extract_product_type(product)
        spatial_resolution = _extract_spatial_resolution(product, file_path)
        frequency = _extract_frequency(product)
        version = _extract_version(product)

        # Extract coordinate reference system
        crs = _extract_crs(file_path)

        # Extract additional metadata
        keywords = _extract_keywords(product)
        variable_units = _extract_variable_units(product)
        measurement_type = _extract_measurement_type(product)

        return CLMSMetadata(
            data_category=data_category,
            coverage_type=coverage_type,
            product_type=product_type,
            spatial_resolution=spatial_resolution,
            frequency=frequency,
            version=version,
            coordinate_reference_system=crs,
            keywords=keywords,
            variable_units=variable_units,
            measurement_type=measurement_type,
        )

    except Exception as e:
        logger.warning(f"Failed to detect complete CLMS metadata: {e}")
        # Return minimal metadata
        return CLMSMetadata(
            data_category=CLMSDataCategory.LAND_COVER_LAND_USE,
            coverage_type=CLMSCoverageType.PAN_EUROPEAN,
            product_type=CLMSProductType.CORINE_LAND_COVER,
            spatial_resolution=CLMSResolution.RES_100M,
            frequency=CLMSFrequency.YEARLY,
            version="1.0",
        )


def _extract_data_category(product: CDSEProduct) -> CLMSDataCategory:
    """Extract data category from product information."""
    product_title = getattr(product, "title", "").upper()
    product_type = getattr(product, "product_type", "").upper()
    collection = getattr(product, "collection", "").upper()

    text = f"{product_title} {product_type} {collection}"

    # Bio-geophysical parameters (check first for more specific matching)
    if any(
        x in text
        for x in [
            "NDVI",
            "LAI",
            "FAPAR",
            "PHENOLOGY",
            "VEGETATION",
            "SOIL_MOISTURE",
            "TEMPERATURE",
        ]
    ):
        return CLMSDataCategory.BIO_GEOPHYSICAL

    # High Resolution Snow & Ice (check for more specific snow/ice terms)
    if any(
        x in text
        for x in [
            "SNOW_COVER",
            "ICE_COVER",
            "FRACTIONAL_SNOW",
            "PERSISTENT_SNOW",
            "SNOW_WATER",
            "WATER_DEFICIT",
            "GLOBAL_FRACTIONAL_SNOW",
            "RELATIVE_LAKE_ICE",
        ]
    ):
        return CLMSDataCategory.HIGH_RESOLUTION_SNOW_ICE

    # Imagery and reference data
    if any(x in text for x in ["IMAGERY", "REFERENCE", "ORTHOIMAGERY"]):
        return CLMSDataCategory.IMAGERY_AND_REFERENCE

    # Default to land cover/land use
    return CLMSDataCategory.LAND_COVER_LAND_USE


def _extract_coverage_type(product: CDSEProduct) -> CLMSCoverageType:
    """Extract coverage type from product information."""
    product_title = getattr(product, "title", "").upper()
    product_type = getattr(product, "product_type", "").upper()
    collection = getattr(product, "collection", "").upper()

    text = f"{product_title} {product_type} {collection}"

    if any(x in text for x in ["GLOBAL", "WORLD", "WORLDWIDE"]):
        return CLMSCoverageType.GLOBAL

    if any(x in text for x in ["LOCAL", "NATIONAL", "REGIONAL"]):
        return CLMSCoverageType.LOCAL

    # Default to Pan-European
    return CLMSCoverageType.PAN_EUROPEAN


def _extract_product_type(product: CDSEProduct) -> CLMSProductType:
    """Extract product type from product information."""
    product_title = getattr(product, "title", "").upper()
    product_type = getattr(product, "product_type", "").upper()
    collection = getattr(product, "collection", "").upper()

    text = f"{product_title} {product_type} {collection}"

    # Land Cover and Land Use
    if any(x in text for x in ["CORINE", "CLC"]):
        return CLMSProductType.CORINE_LAND_COVER
    if any(x in text for x in ["URBAN", "ATLAS"]):
        return CLMSProductType.URBAN_ATLAS
    if any(x in text for x in ["COASTAL", "ZONE"]):
        return CLMSProductType.COASTAL_ZONES

    # Bio-geophysical parameters
    if any(x in text for x in ["NDVI", "VEGETATION_INDEX", "VEGETATION_INDICES"]):
        return CLMSProductType.VEGETATION_INDICES
    if any(x in text for x in ["PHENOLOGY", "PHENOLOGICAL"]):
        return CLMSProductType.PHENOLOGY
    if any(x in text for x in ["LAI", "LEAF_AREA"]):
        return CLMSProductType.LEAF_AREA_INDEX
    if any(x in text for x in ["FAPAR", "FRACTION_VEGETATION", "FCOVER"]):
        return CLMSProductType.FRACTION_VEGETATION_COVER
    if any(x in text for x in ["SOIL_MOISTURE", "MOISTURE"]):
        return CLMSProductType.SOIL_MOISTURE
    if any(x in text for x in ["TEMPERATURE", "TEMP"]):
        return CLMSProductType.TEMPERATURE
    if any(x in text for x in ["WATER", "BODIES", "WATER_BODIES"]):
        return CLMSProductType.WATER_BODIES

    # High Resolution Snow & Ice
    if any(x in text for x in ["FSC", "FRACTIONAL_SNOW"]):
        return CLMSProductType.FRACTIONAL_SNOW_COVER
    if any(x in text for x in ["PSA", "PERSISTENT_SNOW"]):
        return CLMSProductType.PERSISTENT_SNOW_AREA
    if any(x in text for x in ["SWE", "SNOW_WATER"]):
        return CLMSProductType.SNOW_WATER_EQUIVALENT
    if any(x in text for x in ["WDS", "WATER_DEFICIT"]):
        return CLMSProductType.WATER_DEFICIT
    if any(x in text for x in ["GFSC", "GLOBAL_FRACTIONAL_SNOW"]):
        return CLMSProductType.GLOBAL_FRACTIONAL_SNOW_COVER
    if any(x in text for x in ["RLIE", "RELATIVE_LAKE_ICE"]):
        return CLMSProductType.RELATIVE_LAKE_ICE_EXTENT

    # Default to CORINE Land Cover
    return CLMSProductType.CORINE_LAND_COVER


def _extract_spatial_resolution(
    product: CDSEProduct, file_path: Path
) -> CLMSResolution:
    """Extract spatial resolution from product information and file.

    Args:
        product: CDSE product
        file_path: Path to file for resolution analysis

    Returns:
        CLMSResolution enum value
    """
    product_title = getattr(product, "title", "").upper()
    product_type = getattr(product, "product_type", "").upper()

    text = f"{product_title} {product_type}"

    # Check for explicit resolution in product metadata
    if any(x in text for x in ["10M", "10-M", "10_M"]):
        return CLMSResolution.RES_10M
    if any(x in text for x in ["20M", "20-M", "20_M"]):
        return CLMSResolution.RES_20M
    if any(x in text for x in ["100M", "100-M", "100_M"]):
        return CLMSResolution.RES_100M
    if any(x in text for x in ["300M", "300-M", "300_M"]):
        return CLMSResolution.RES_300M
    if any(x in text for x in ["1KM", "1-KM", "1_KM"]):
        return CLMSResolution.RES_1KM
    if any(x in text for x in ["5KM", "5-KM", "5_KM"]):
        return CLMSResolution.RES_5KM
    if any(x in text for x in ["0.01DEG", "0.01-DEG", "0.01_DEG"]):
        return CLMSResolution.RES_0_01_DEG
    if any(x in text for x in ["0.1DEG", "0.1-DEG", "0.1_DEG"]):
        return CLMSResolution.RES_0_1_DEG

    # Try to extract from file if it's a raster
    if file_path.exists():
        try:
            detected_resolution = _analyze_file_resolution(file_path)
            if detected_resolution:
                return detected_resolution
        except Exception as e:
            logger.debug(f"Could not analyze file resolution: {e}")

    # Default based on product type
    product_type_enum = _extract_product_type(product)
    if product_type_enum == CLMSProductType.CORINE_LAND_COVER:
        return CLMSResolution.RES_100M  # CORINE is typically 100m

    # Default to 100m for land cover products
    return CLMSResolution.RES_100M


def _analyze_file_resolution(file_path: Path) -> CLMSResolution | None:
    """Analyze file to determine spatial resolution.

    Args:
        file_path: Path to file

    Returns:
        CLMSResolution if detected, None otherwise
    """
    try:
        with rasterio.open(file_path) as src:
            # Get pixel size in map units
            pixel_size_x = abs(src.transform[0])
            pixel_size_y = abs(src.transform[4])

            # Use the average pixel size
            pixel_size = (pixel_size_x + pixel_size_y) / 2

            # Check if coordinates are in geographic (degrees) or projected (meters)
            if src.crs and src.crs.is_geographic:
                # Geographic coordinates (degrees)
                if abs(pixel_size - 0.01) < 0.001:
                    return CLMSResolution.RES_0_01_DEG
                if abs(pixel_size - 0.1) < 0.01:
                    return CLMSResolution.RES_0_1_DEG
            else:
                # Projected coordinates (meters)
                if abs(pixel_size - 10) < 5:
                    return CLMSResolution.RES_10M
                if abs(pixel_size - 20) < 5:
                    return CLMSResolution.RES_20M
                if abs(pixel_size - 100) < 10:
                    return CLMSResolution.RES_100M
                if abs(pixel_size - 300) < 50:
                    return CLMSResolution.RES_300M
                if abs(pixel_size - 1000) < 100:
                    return CLMSResolution.RES_1KM
                if abs(pixel_size - 5000) < 500:
                    return CLMSResolution.RES_5KM

    except Exception as e:
        logger.debug(f"Failed to analyze file resolution: {e}")

    return None


def _extract_frequency(product: CDSEProduct) -> CLMSFrequency:
    """Extract temporal frequency from product information."""
    product_title = getattr(product, "title", "").upper()
    product_type = getattr(product, "product_type", "").upper()

    text = f"{product_title} {product_type}"

    # Check for 10-daily first (more specific than daily)
    if any(x in text for x in ["10-DAILY", "10_DAILY", "10D", "10-D", "10_D", "DEKAD"]):
        return CLMSFrequency.TEN_DAILY
    # Check for daily (after 10-daily check)
    if any(x in text for x in ["DAILY", "DAY", "1D"]):
        return CLMSFrequency.DAILY
    if any(x in text for x in ["WEEKLY", "WEEK", "7D"]):
        return CLMSFrequency.WEEKLY
    if any(x in text for x in ["MONTHLY", "MONTH", "1M"]):
        return CLMSFrequency.MONTHLY
    if any(x in text for x in ["SEASONAL", "SEASON", "QUARTERLY"]):
        return CLMSFrequency.SEASONAL
    if any(x in text for x in ["YEARLY", "YEAR", "ANNUAL", "1Y"]):
        return CLMSFrequency.YEARLY
    if any(x in text for x in ["ON_DEMAND", "ON-DEMAND", "IRREGULAR"]):
        return CLMSFrequency.ON_DEMAND

    # Default to yearly for land cover products
    return CLMSFrequency.YEARLY


def _extract_version(product: CDSEProduct) -> str:
    """Extract version from product information."""
    # Try to extract from various product fields
    for field in ["version", "processing_version", "product_version"]:
        if hasattr(product, field):
            version = getattr(product, field)
            if version:
                return str(version)

    # Try to extract from title
    if hasattr(product, "title") and product.title:
        version_match = re.search(r"[vV](\d+\.?\d*)", product.title)
        if version_match:
            return version_match.group(1)

    # Default version
    return "1.0"


def _extract_crs(file_path: Path) -> str:
    """Extract coordinate reference system from file.

    Args:
        file_path: Path to file

    Returns:
        CRS string (default: EPSG:4326)
    """
    try:
        if file_path.suffix.lower() in [".tif", ".tiff"]:
            with rasterio.open(file_path) as src:
                if src.crs:
                    return str(src.crs)
        elif file_path.suffix.lower() == ".shp":
            with fiona.open(file_path) as src:
                if src.crs:
                    return str(CRS.from_dict(src.crs))
    except Exception as e:
        logger.debug(f"Could not extract CRS from file: {e}")

    return "EPSG:4326"


def _extract_keywords(product: CDSEProduct) -> list[str]:
    """Extract keywords from product information."""
    keywords = []

    # Add standard CLMS keywords
    keywords.extend(["CLMS", "Copernicus", "Land Monitoring"])

    # Add product-specific keywords
    if hasattr(product, "keywords") and product.keywords:
        keywords.extend(product.keywords)

    # Add derived keywords from product type
    product_type = getattr(product, "product_type", "")
    if product_type:
        keywords.append(product_type.replace("_", " ").title())

    return list(set(keywords))  # Remove duplicates


def _extract_variable_units(product: CDSEProduct) -> str | None:
    """Extract variable units from product information."""
    product_title = getattr(product, "title", "").upper()
    product_type = getattr(product, "product_type", "").upper()

    text = f"{product_title} {product_type}"

    # Common units for different product types
    if any(x in text for x in ["NDVI", "VEGETATION_INDEX"]):
        return "dimensionless"
    if any(x in text for x in ["LAI", "LEAF_AREA"]):
        return "m²/m²"
    if any(x in text for x in ["FAPAR", "FRACTION"]):
        return "fraction"
    if any(x in text for x in ["TEMPERATURE"]):
        return "Kelvin"
    if any(x in text for x in ["SNOW_COVER", "FRACTIONAL_SNOW"]):
        return "fraction"
    if any(x in text for x in ["SOIL_MOISTURE"]):
        return "m³/m³"

    return None


def _extract_measurement_type(product: CDSEProduct) -> str | None:
    """Extract measurement type from product information."""
    product_title = getattr(product, "title", "").upper()
    product_type = getattr(product, "product_type", "").upper()

    text = f"{product_title} {product_type}"

    if any(x in text for x in ["LAND_COVER", "CORINE", "CLASSIFICATION"]):
        return "categorical"
    if any(x in text for x in ["NDVI", "LAI", "FAPAR", "TEMPERATURE", "MOISTURE"]):
        return "continuous"
    if any(x in text for x in ["FRACTION", "COVER"]):
        return "fraction"

    return None
