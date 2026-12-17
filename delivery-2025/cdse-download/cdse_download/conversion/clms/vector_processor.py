"""CLMS vector data processing.

This module contains methods for converting and processing CLMS vector data.
"""

from pathlib import Path

import geopandas as gpd
from loguru import logger

from cdse_download.conversion.utils.file_handling import save_gpkg
from cdse_download.exceptions import CDSEError
from cdse_download.models.clms import CLMSMetadata, CLMSProductType
from cdse_download.models.types import CDSEProduct


async def convert_vector_data(
    input_path: Path,
    output_path: Path,
    product: CDSEProduct,
    clms_metadata: CLMSMetadata,
) -> Path:
    """Convert vector data to GeoPackage format.

    Args:
        input_path: Path to input vector file
        output_path: Path for output GeoPackage
        product: Original product information
        clms_metadata: CLMS metadata

    Returns:
        Path to converted GeoPackage
    """
    logger.info("Converting vector data to GeoPackage")

    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Read vector data
    try:
        gdf = gpd.read_file(input_path)

        # Preserve original CRS information
        original_crs = gdf.crs
        logger.info(f"Original vector CRS: {original_crs}")

        # Add CLMS-specific attributes
        gdf = _enhance_vector_attributes(gdf, clms_metadata)

        # Save as GeoPackage (preserving CRS) using safe method
        save_gpkg(gdf, output_path)

        logger.info(f"Converted vector data to GeoPackage: {output_path}")
        logger.info(f"Features: {len(gdf)}, CRS: {original_crs}")

        return output_path

    except Exception as e:
        raise CDSEError(f"Failed to convert vector data: {e}") from e


def _enhance_vector_attributes(
    gdf: gpd.GeoDataFrame, clms_metadata: CLMSMetadata
) -> gpd.GeoDataFrame:
    """Enhance vector data with CLMS-specific attributes.

    Args:
        gdf: GeoDataFrame to enhance
        clms_metadata: CLMS metadata

    Returns:
        Enhanced GeoDataFrame
    """
    # Add CLMS metadata as attributes
    gdf["clms_category"] = clms_metadata.data_category.value
    gdf["clms_product_type"] = clms_metadata.product_type.value
    gdf["clms_resolution"] = clms_metadata.spatial_resolution.value
    gdf["clms_frequency"] = clms_metadata.frequency.value
    gdf["clms_version"] = clms_metadata.version

    # Add land cover class information if applicable
    if clms_metadata.product_type == CLMSProductType.CORINE_LAND_COVER:
        gdf = _add_corine_class_names(gdf)

    return gdf


def _add_corine_class_names(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add CORINE land cover class names to vector data.

    Args:
        gdf: GeoDataFrame with CORINE data

    Returns:
        Enhanced GeoDataFrame with class names
    """
    # Look for code field (common names: CODE, CLASS, LEVEL3)
    code_field = None
    for field in ["CODE", "CLASS", "LEVEL3", "CODE_3", "L3_CODE"]:
        if field in gdf.columns:
            code_field = field
            break

    if code_field:
        # Add class names (this would be expanded with full CORINE nomenclature)
        gdf["class_name"] = gdf[code_field].map(lambda x: _get_corine_class_name(x))

    return gdf


def _get_corine_class_name(code: int) -> str:
    """Get CORINE class name for code.

    Args:
        code: CORINE class code

    Returns:
        Class name
    """
    # Simplified mapping - would be expanded with full CORINE nomenclature
    corine_classes = {
        111: "Continuous urban fabric",
        112: "Discontinuous urban fabric",
        121: "Industrial or commercial units",
        122: "Road and rail networks",
        123: "Port areas",
        124: "Airports",
        131: "Mineral extraction sites",
        132: "Dump sites",
        133: "Construction sites",
        141: "Green urban areas",
        142: "Sport and leisure facilities",
        211: "Non-irrigated arable land",
        212: "Permanently irrigated land",
        213: "Rice fields",
        221: "Vineyards",
        222: "Fruit trees and berry plantations",
        223: "Olive groves",
        231: "Pastures",
        241: "Annual crops associated with permanent crops",
        242: "Complex cultivation patterns",
        243: "Land principally occupied by agriculture",
        244: "Agro-forestry areas",
        311: "Broad-leaved forest",
        312: "Coniferous forest",
        313: "Mixed forest",
        321: "Natural grasslands",
        322: "Moors and heathland",
        323: "Sclerophyllous vegetation",
        324: "Transitional woodland-shrub",
        331: "Beaches, dunes, sands",
        332: "Bare rocks",
        333: "Sparsely vegetated areas",
        334: "Burnt areas",
        335: "Glaciers and perpetual snow",
        411: "Inland marshes",
        412: "Peat bogs",
        421: "Salt marshes",
        422: "Salines",
        423: "Intertidal flats",
        511: "Water courses",
        512: "Water bodies",
        521: "Coastal lagoons",
        522: "Estuaries",
        523: "Sea and ocean",
    }

    return corine_classes.get(code, f"Unknown class {code}")
