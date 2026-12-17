"""Geopackage utility functions for spatial data handling.

This module provides functions to extract spatial bounds from geopackage files
and save search results to geopackage format for further analysis.
"""

from pathlib import Path

import geopandas as gpd
from loguru import logger
from shapely.geometry import box

from cdse_download.conversion.utils.file_handling import save_gpkg
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct


def extract_bounds_from_geopackage(geopackage_path: str | Path) -> BoundingBox:
    """Extract total bounds from a geopackage file.

    Args:
        geopackage_path: Path to the geopackage file

    Returns:
        BoundingBox object representing the total bounds

    Raises:
        FileNotFoundError: If geopackage file doesn't exist
        ValueError: If geopackage is empty or has no valid geometry
        Exception: For other geopackage reading errors
    """
    geopackage_path = Path(geopackage_path)

    if not geopackage_path.exists():
        raise FileNotFoundError(f"Geopackage file not found: {geopackage_path}")

    logger.debug(f"Extracting bounds from geopackage: {geopackage_path}")

    try:
        # Read the geopackage
        gdf = gpd.read_file(geopackage_path)

        if gdf.empty:
            raise ValueError(f"Geopackage is empty: {geopackage_path}")

        if gdf.geometry.isna().all():
            raise ValueError(
                f"No valid geometries found in geopackage: {geopackage_path}"
            )

        # Get total bounds
        bounds = gdf.total_bounds

        if len(bounds) != 4:
            raise ValueError(f"Invalid bounds format from geopackage: {bounds}")

        # Convert to WGS84 if not already
        if gdf.crs is not None and gdf.crs != "EPSG:4326":
            logger.debug(f"Reprojecting from {gdf.crs} to EPSG:4326")
            gdf_wgs84 = gdf.to_crs("EPSG:4326")
            bounds = gdf_wgs84.total_bounds

        bbox = BoundingBox(
            west=float(bounds[0]),
            south=float(bounds[1]),
            east=float(bounds[2]),
            north=float(bounds[3]),
            crs="EPSG:4326",
        )

        logger.info(f"Extracted bounds: {bbox}")
        return bbox

    except Exception as e:
        logger.error(f"Error reading geopackage {geopackage_path}: {e}")
        raise


def _extract_platform_from_product(product) -> str:
    """Extract platform name from product information.
    
    Analyzes product name, title, and S3 path to determine the satellite platform.
    
    Args:
        product: CDSE product object
        
    Returns:
        Platform name string (e.g., 'Pleiades-Neo', 'Sentinel-2A', 'Landsat-8')
    """
    # Get product identifiers
    name = product.title or ""
    product_id = product.id or ""
    
    # Extract S3 path if available
    s3path = ""
    if hasattr(product, 'properties') and product.properties:
        s3path = product.properties.get('s3Path', '')
    
    # Combine all sources for analysis
    text_to_analyze = f"{name} {product_id} {s3path}".upper()
    
    # VHR/Commercial satellites (most specific first)
    if any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze or f'_{pattern}-' in text_to_analyze for pattern in ['PN04', 'PNE']):
        return 'Pleiades-Neo'
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze or f'_{pattern}-' in text_to_analyze for pattern in ['PHR1A', 'PHR1B', 'PH1A', 'PH1B']) or 'PHR_' in text_to_analyze:
        return 'Pleiades-HR' 
    elif text_to_analyze.startswith('WV02') or '_WV02_' in text_to_analyze or '-WV02-' in text_to_analyze:
        return 'WorldView-2'
    elif text_to_analyze.startswith('WV03') or '_WV03_' in text_to_analyze or '-WV03-' in text_to_analyze:
        return 'WorldView-3'
    elif text_to_analyze.startswith('WV04') or text_to_analyze.startswith('WV4') or '_WV04_' in text_to_analyze or '_WV4_' in text_to_analyze:
        return 'WorldView-4'
    elif text_to_analyze.startswith('WV01') or text_to_analyze.startswith('WV1') or '_WV01_' in text_to_analyze or '_WV1_' in text_to_analyze:
        return 'WorldView-1'
    # More WorldView patterns
    elif 'EW03_WV3' in text_to_analyze or 'EW03-WV3' in text_to_analyze:
        return 'WorldView-3'
    elif 'EW02_WV2' in text_to_analyze or 'EW02-WV2' in text_to_analyze:
        return 'WorldView-2'
    elif 'EW01_WV1' in text_to_analyze or 'EW01-WV1' in text_to_analyze:
        return 'WorldView-1'
    elif text_to_analyze.startswith('GE01') or '_GE01_' in text_to_analyze or '-GE01-' in text_to_analyze:
        return 'GeoEye-1'
    elif text_to_analyze.startswith('QB02') or '_QB02_' in text_to_analyze or '-QB02-' in text_to_analyze:
        return 'QuickBird'
    elif text_to_analyze.startswith('IK01') or '_IK01_' in text_to_analyze or '-IK01-' in text_to_analyze:
        return 'IKONOS'
    elif text_to_analyze.startswith('SPOT6') or text_to_analyze.startswith('SP06') or '_SPOT6_' in text_to_analyze or '_SP06_' in text_to_analyze or '-SPOT-6-' in text_to_analyze:
        return 'SPOT-6'
    elif text_to_analyze.startswith('SPOT7') or text_to_analyze.startswith('SP07') or '_SPOT7_' in text_to_analyze or '_SP07_' in text_to_analyze or '-SPOT-7-' in text_to_analyze:
        return 'SPOT-7'
    elif text_to_analyze.startswith('SPOT5') or text_to_analyze.startswith('SP05') or '_SPOT5_' in text_to_analyze or '_SP05_' in text_to_analyze or '-SPOT-5-' in text_to_analyze:
        return 'SPOT-5'
    elif text_to_analyze.startswith('SPOT4') or text_to_analyze.startswith('SP04') or '_SPOT4_' in text_to_analyze or '_SP04_' in text_to_analyze or '-SPOT-4-' in text_to_analyze:
        return 'SPOT-4'
    elif text_to_analyze.startswith('SPOT3') or text_to_analyze.startswith('SP03') or '_SPOT3_' in text_to_analyze or '_SP03_' in text_to_analyze or '-SPOT-3-' in text_to_analyze:
        return 'SPOT-3'
    elif text_to_analyze.startswith('SPOT2') or text_to_analyze.startswith('SP02') or '_SPOT2_' in text_to_analyze or '_SP02_' in text_to_analyze or '-SPOT-2-' in text_to_analyze:
        return 'SPOT-2'
    elif text_to_analyze.startswith('SPOT1') or text_to_analyze.startswith('SP01') or '_SPOT1_' in text_to_analyze or '_SP01_' in text_to_analyze or '-SPOT-1-' in text_to_analyze:
        return 'SPOT-1'
    elif text_to_analyze.startswith('KS2') or text_to_analyze.startswith('KS02') or '_KS2_' in text_to_analyze or '_KS02_' in text_to_analyze or 'KOMPSAT-2' in text_to_analyze:
        return 'KOMPSAT-2'
    elif text_to_analyze.startswith('KS3') or text_to_analyze.startswith('KS03') or '_KS3_' in text_to_analyze or '_KS03_' in text_to_analyze or 'KOMPSAT-3' in text_to_analyze:
        return 'KOMPSAT-3'
    elif text_to_analyze.startswith('KS5') or text_to_analyze.startswith('KS05') or '_KS5_' in text_to_analyze or '_KS05_' in text_to_analyze or 'KOMPSAT-5' in text_to_analyze:
        return 'KOMPSAT-5'
    elif text_to_analyze.startswith('KS4') or text_to_analyze.startswith('KS04') or '_KS4_' in text_to_analyze or '_KS04_' in text_to_analyze or 'KOMPSAT-4' in text_to_analyze:
        return 'KOMPSAT-4'
    elif text_to_analyze.startswith('SV1') or '_SV1_' in text_to_analyze or '-SV1-' in text_to_analyze:
        return 'SuperView-1'
    elif text_to_analyze.startswith('TS1') or '_TS1_' in text_to_analyze or '-TS1-' in text_to_analyze:
        return 'TripleSat'
    elif text_to_analyze.startswith('SK') or text_to_analyze.startswith('SKYSAT') or '_SK_' in text_to_analyze or '_SKYSAT_' in text_to_analyze:
        return 'SkySat'
    # Maxar/DigitalGlobe satellites and Planet Labs
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['DM02', 'DM01', 'DM03', 'DM04']):
        return 'DOVE/PlanetScope'
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['PL00', 'PL01', 'PL02', 'PL03', 'PL04']):
        return 'DOVE/PlanetScope'
    elif text_to_analyze.startswith('DOV') and any(p in text_to_analyze for p in ['_MS_', '_L3A_']):
        return 'DOVE/PlanetScope'
    elif text_to_analyze.startswith('RE') and ('RAPIDEYE' in text_to_analyze or '_HRS_' in text_to_analyze):
        return 'RapidEye'
    # RapidEye constellation variations
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['RE00', 'RE01', 'RE02', 'RE03', 'RE04']):
        return 'RapidEye'
    elif text_to_analyze.startswith('MSI') and '_IMG_' in text_to_analyze and '_3C_' in text_to_analyze:
        return 'RapidEye-MSI'
    # Airbus Defence & Space
    elif text_to_analyze.startswith('TDX') or '_TDX_' in text_to_analyze:
        return 'TerraSAR-X/TanDEM-X'
    elif text_to_analyze.startswith('TSX') or '_TSX_' in text_to_analyze:
        return 'TerraSAR-X'
    # Additional patterns
    elif any(pattern in text_to_analyze for pattern in ['VS01', 'VS02', 'VS03']):
        return 'VisionSat' 
    elif 'DEIMOS' in text_to_analyze:
        return 'Deimos'
    elif any(pattern in text_to_analyze for pattern in ['FORMOSAT', 'FO01', 'FO02', 'FO03', 'FO05', 'FO06', 'FO07', 'FO08']):
        return 'FORMOSAT'
    elif 'RSI' in text_to_analyze and 'FUS' in text_to_analyze:
        return 'FORMOSAT'
    elif 'CARTOSAT' in text_to_analyze:
        return 'CartoSat'
    elif 'RESOURCESAT' in text_to_analyze:
        return 'ResourceSat'
    # TripleSat and other Planet/Dove variants
    elif any(pattern in text_to_analyze for pattern in ['TR00', 'TR01', 'TR02']):
        return 'TripleSat'
    elif 'VHI' in text_to_analyze:
        return 'Vision-1'
    # High-resolution commercial satellites
    elif any(pattern in text_to_analyze for pattern in ['HRS', 'HRG']) and any(p in text_to_analyze for p in ['MS2', 'MS4']):
        return 'High-Resolution-SAT'
    # Beijing series satellites  
    elif any(pattern in text_to_analyze for pattern in ['BJ02', 'BJ03', 'BJ04']):
        return 'Beijing-Satellite'
    # KOMPSAT series (more patterns)
    elif any(pattern in text_to_analyze for pattern in ['KMP', 'KOMPSAT']):
        return 'KOMPSAT'
    # SuperView series
    elif any(pattern in text_to_analyze for pattern in ['SV01', 'SV02', 'SV03', 'SV04']):
        return 'SuperView'
    # Jilin series satellites
    elif any(pattern in text_to_analyze for pattern in ['JL1', 'JL01', 'JL02', 'JL03']):
        return 'Jilin'
    # Gaofen series
    elif any(pattern in text_to_analyze for pattern in ['GF1', 'GF2', 'GF3', 'GF4', 'GF6', 'GF7', 'GAOFEN']):
        return 'Gaofen'
    # ALOS PALSAR and variants
    elif any(pattern in text_to_analyze for pattern in ['ALOS', 'PALSAR', 'AL01', 'AL02']):
        return 'ALOS-PALSAR'
    elif 'AV2' in text_to_analyze and 'OBS' in text_to_analyze:
        return 'ALOS-AVNIR'
    # COSMO-SkyMed
    elif any(pattern in text_to_analyze for pattern in ['CSK', 'COSMO', 'SKYMED']):
        return 'COSMO-SkyMed'
    # RadarSat
    elif any(pattern in text_to_analyze for pattern in ['RS1', 'RS2', 'RADARSAT']):
        return 'RadarSat'
    # IRS series (more patterns)
    elif any(pattern in text_to_analyze for pattern in ['IRS', 'CARTOSAT', 'IR07', 'IR06', 'IR05']):
        return 'IRS/CartoSat'
    elif 'LI3' in text_to_analyze and 'X___' in text_to_analyze:
        return 'IRS-LISS'
    # DMC constellation
    elif any(pattern in text_to_analyze for pattern in ['DMC', 'UK-DMC']):
        return 'DMC-Constellation'
    # NigeriaSat
    elif 'NIGERIASAT' in text_to_analyze:
        return 'NigeriaSat'
    # TopSat
    elif 'TOPSAT' in text_to_analyze:
        return 'TopSat'
    # EROS satellites
    elif any(pattern in text_to_analyze for pattern in ['EROS-A', 'EROS-B', 'EROS']):
        return 'EROS'
    # OFEQ satellites
    elif 'OFEQ' in text_to_analyze:
        return 'OFEQ'
    # THEOS satellite
    elif 'THEOS' in text_to_analyze:
        return 'THEOS'
    # HJ constellation
    elif any(pattern in text_to_analyze for pattern in ['HJ1A', 'HJ1B', 'HJ-1']):
        return 'HJ-1'
    # ZY series
    elif any(pattern in text_to_analyze for pattern in ['ZY1', 'ZY3', 'ZY02C', 'ZIYUAN']):
        return 'ZiYuan'
    # CBERS
    elif any(pattern in text_to_analyze for pattern in ['CBERS', 'CB04']):
        return 'CBERS'
    # Generic commercial high-res patterns
    elif any(pattern in text_to_analyze for pattern in ['_HRS_', '_HRG_', '_VHR_']):
        return 'Commercial-HRS'
    elif any(pattern in text_to_analyze for pattern in ['_BGI_', '_RGB_', '_CIR_']):
        return 'Commercial-Optical'
    # Additional patterns from product names
    elif any(pattern in text_to_analyze for pattern in ['_MS2_', '_MS4_', '_PAN_']):
        return 'Commercial-MS'
    elif 'COG' in text_to_analyze and any(p in text_to_analyze for p in ['_1C_', '_1D_']):
        return 'Commercial-COG'
    # AIS - Advanced Imaging System
    elif 'AIS' in text_to_analyze and 'MSP' in text_to_analyze:
        return 'Advanced-Imaging-System'
    # Additional commercial satellite patterns
    elif any(pattern in text_to_analyze for pattern in ['_PM4_', '_PM2_']):
        return 'Commercial-PM'
    elif any(pattern in text_to_analyze for pattern in ['_SO_', '_SV_']):
        return 'Commercial-Standard'
    # Additional satellite patterns found in CCM
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['SW00', 'SW01', 'SW02']):
        return 'SkyWatch'
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['GY01', 'GY02']):
        return 'GeysatEye'
    elif text_to_analyze.startswith('NAO') and '_MS4_' in text_to_analyze:
        return 'SPOT-NAO'
    elif text_to_analyze.startswith('HIR') or '_HIR_' in text_to_analyze:
        return 'SPOT-HIR'
    elif text_to_analyze.startswith('HRG') and 'J___' in text_to_analyze:
        return 'SPOT-HRG'
    elif text_to_analyze.startswith('OPT') and any(p in text_to_analyze for p in ['_MS4_', '_MS2_']):
        return 'Optical-Satellite'
    # MSI patterns (Multi-Spectral Instrument)
    elif text_to_analyze.startswith('MSI') and any(p in text_to_analyze for p in ['_IM_', '_1C_']):
        return 'Multi-Spectral-Instrument'
    # UK satellites and other patterns
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['UK02', 'UK01', 'UK-DMC']):
        return 'UK-Satellite'
    elif text_to_analyze.startswith('SL6') or '_SL6_' in text_to_analyze:
        return 'Surrey-Satellite'
    # Additional generic patterns
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['22S', '22P', '11P']) and '_1T_' in text_to_analyze:
        return 'Commercial-Imaging'
    # ASTER DEM from Terra satellite
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['AR3D', 'A3D']) or (text_to_analyze.startswith('ASTER') and '_DEM_' in text_to_analyze):
        return 'ASTER-Terra'
    
    # Sentinel missions (multiple patterns)
    elif text_to_analyze.startswith('S1A') or text_to_analyze.startswith('S10A') or 'SENTINEL-1A' in text_to_analyze or '_S1A_' in text_to_analyze:
        return 'Sentinel-1A'
    elif text_to_analyze.startswith('S1B') or text_to_analyze.startswith('S10B') or 'SENTINEL-1B' in text_to_analyze or '_S1B_' in text_to_analyze:
        return 'Sentinel-1B'
    elif text_to_analyze.startswith('S2A') or text_to_analyze.startswith('S20A') or 'SENTINEL-2A' in text_to_analyze or '_S2A_' in text_to_analyze:
        return 'Sentinel-2A'
    elif text_to_analyze.startswith('S2B') or text_to_analyze.startswith('S20B') or 'SENTINEL-2B' in text_to_analyze or '_S2B_' in text_to_analyze:
        return 'Sentinel-2B'
    elif text_to_analyze.startswith('S3A') or 'SENTINEL-3A' in text_to_analyze or '_S3A_' in text_to_analyze:
        return 'Sentinel-3A'
    elif text_to_analyze.startswith('S3B') or 'SENTINEL-3B' in text_to_analyze or '_S3B_' in text_to_analyze:
        return 'Sentinel-3B'
    elif text_to_analyze.startswith('S5P') or 'SENTINEL-5P' in text_to_analyze or '_S5P_' in text_to_analyze:
        return 'Sentinel-5P'
    
    # Landsat missions
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['LC08', 'LO08', 'LT08']):
        return 'Landsat-8'
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['LC09', 'LO09', 'LT09']):
        return 'Landsat-9'
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['LE07', 'LT07']):
        return 'Landsat-7'
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['LT05', 'LM05']):
        return 'Landsat-5'
    elif any(text_to_analyze.startswith(pattern) or f'_{pattern}_' in text_to_analyze for pattern in ['LT04', 'LM04']):
        return 'Landsat-4'
    
    # Generic patterns (less specific)
    elif '/SENTINEL-1/' in text_to_analyze or text_to_analyze.startswith('S1_'):
        return 'Sentinel-1'
    elif '/SENTINEL-2/' in text_to_analyze or text_to_analyze.startswith('S2_'):
        return 'Sentinel-2'
    elif '/SENTINEL-3/' in text_to_analyze or text_to_analyze.startswith('S3_'):
        return 'Sentinel-3'
    elif '/SENTINEL-5P/' in text_to_analyze:
        return 'Sentinel-5P'
    elif '/CCM/' in text_to_analyze or text_to_analyze.startswith('VHR_IMAGE'):
        return 'VHR/CCM'
    elif '/LANDSAT' in text_to_analyze or text_to_analyze.startswith('LANDSAT_'):
        return 'Landsat'
    
    # If no pattern matches, return Unknown
    return 'Unknown'


def save_search_results_to_geopackage(
    products: list[CDSEProduct],
    output_path: str | Path,
    layer_name: str = "search_results",
    api_source: str = "auto",
) -> Path:
    """Save search results to a geopackage with metadata and geometry.

    Creates a GeoPackage with the following columns:
    - geometry: Footprint geometry reprojected to EPSG:4326
    - native_crs: Original coordinate system of the geometry (e.g. EPSG:32633)
    - title: Product title/filename from the metadata
    - date: Representative date of the product (sensing_time)  
    - collection: Data collection name
    - dataset: Dataset/product type
    - product_id: Unique product identifier
    - file_size: Product file size in bytes
    - api: API source (odata, stac, or auto)
    - download_link: Direct download URL
    - platform: Satellite platform name (e.g. 'Pleiades-Neo', 'Sentinel-2A', 'Landsat-8')

    Args:
        products: List of CDSE products to save
        output_path: Path for the output geopackage file
        layer_name: Name of the layer in the geopackage
        api_source: API source used for the search ('odata', 'stac', or 'auto')

    Returns:
        Path to the created geopackage file

    Raises:
        ValueError: If products list is empty or contains invalid data
        Exception: For file writing errors
    """
    if not products:
        raise ValueError("Products list is empty")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.debug(f"Saving {len(products)} products to geopackage: {output_path}")

    try:
        # Import required geometry handling modules
        from shapely.geometry import shape

        # Prepare data for GeoDataFrame
        data = []

        for product in products:
            # Extract geometry and determine native CRS
            geometry = None
            native_crs = "EPSG:4326"  # Default assumption

            # Try to extract geometry from product
            if product.geometry and isinstance(product.geometry, dict):
                if product.geometry.get("type") == "Polygon":
                    # GeoJSON polygon - assume EPSG:4326 unless specified
                    geometry = shape(product.geometry)
                    # Try to detect CRS from properties
                    if "crs" in product.geometry:
                        crs_info = product.geometry["crs"]
                        if isinstance(crs_info, dict) and "properties" in crs_info:
                            native_crs = f"EPSG:{crs_info['properties'].get('code', '4326')}"
                elif "bbox" in product.geometry:
                    # Simple bbox - create box geometry
                    bbox = product.geometry["bbox"]
                    if len(bbox) >= 4:
                        geometry = box(bbox[0], bbox[1], bbox[2], bbox[3])

            # Try to extract geometry from properties if not found
            if geometry is None and hasattr(product, "properties") and product.properties:
                if "bbox" in product.properties:
                    bbox = product.properties["bbox"]
                    if len(bbox) >= 4:
                        geometry = box(bbox[0], bbox[1], bbox[2], bbox[3])
                # Check for CRS info in properties
                for crs_key in ["crs", "coordinate_reference_system", "spatial_reference"]:
                    if crs_key in product.properties:
                        crs_value = product.properties[crs_key]
                        if isinstance(crs_value, str) and "EPSG:" in crs_value.upper():
                            native_crs = crs_value.upper()
                        elif isinstance(crs_value, int):
                            native_crs = f"EPSG:{crs_value}"
                        break

            # Try to infer CRS from platform-specific patterns
            if native_crs == "EPSG:4326" and hasattr(product, "platform") and product.platform:
                # For Sentinel data, try to infer UTM zone from geometry center
                if "SENTINEL" in product.platform.upper() and geometry:
                    try:
                        # Get geometry centroid to determine UTM zone
                        centroid = geometry.centroid
                        lon, lat = centroid.x, centroid.y
                        # Simple UTM zone calculation
                        utm_zone = int((lon + 180) / 6) + 1
                        hemisphere = "N" if lat >= 0 else "S"
                        # Most Sentinel data uses UTM projection
                        if hemisphere == "N":
                            native_crs = f"EPSG:{32600 + utm_zone}"  # UTM North
                        else:
                            native_crs = f"EPSG:{32700 + utm_zone}"  # UTM South
                        logger.debug(f"Inferred UTM CRS for {product.id}: {native_crs}")
                    except Exception as e:
                        logger.debug(f"Could not infer UTM CRS for {product.id}: {e}")

            # Default geometry if none found
            if geometry is None:
                geometry = box(0, 0, 1, 1)  # Default small box
                logger.warning(f"No geometry found for product {product.id}, using default")

            # Reproject geometry to EPSG:4326 if needed
            final_geometry = geometry
            if native_crs != "EPSG:4326":
                try:
                    # Create temporary GeoSeries for reprojection
                    temp_gdf = gpd.GeoDataFrame([1], geometry=[geometry], crs=native_crs)
                    reprojected = temp_gdf.to_crs("EPSG:4326")
                    final_geometry = reprojected.geometry.iloc[0]
                    logger.debug(f"Reprojected {product.id} from {native_crs} to EPSG:4326")
                except Exception as e:
                    logger.warning(f"Failed to reproject {product.id} from {native_crs}: {e}")
                    # Keep original geometry and assume it's already in EPSG:4326
                    native_crs = "EPSG:4326"

            # Determine representative date
            rep_date = product.sensing_time if product.sensing_time else None

            # Extract platform information from product name and path
            platform_name = _extract_platform_from_product(product)

            # Prepare row data with required columns
            row_data = {
                "geometry": final_geometry,
                "native_crs": native_crs,
                "date": rep_date,
                "collection": product.collection,
                "dataset": product.product_type or "Unknown",
                "product_id": product.id,
                "title": product.title or "",  # Add product title for filename
                "file_size": product.file_size,
                "api": api_source,
                "download_link": product.download_url or "",
                "platform": platform_name,
            }

            data.append(row_data)

        # Create GeoDataFrame with EPSG:4326 CRS
        gdf = gpd.GeoDataFrame(data, crs="EPSG:4326")

        # Save to geopackage using safe method
        save_gpkg(gdf, output_path, layer=layer_name)

        logger.info(f"Saved {len(products)} products to geopackage: {output_path}")
        return output_path

    except Exception as e:
        logger.error(f"Error saving to geopackage {output_path}: {e}")
        raise


def create_bounding_box_from_geopackage(geopackage_path: str | Path) -> BoundingBox:
    """Create a BoundingBox object from a geopackage file.

    This is a convenience function that wraps extract_bounds_from_geopackage.

    Args:
        geopackage_path: Path to the geopackage file

    Returns:
        BoundingBox object representing the total bounds
    """
    return extract_bounds_from_geopackage(geopackage_path)


def validate_geopackage(geopackage_path: str | Path) -> bool:
    """Validate that a file is a readable geopackage.

    Args:
        geopackage_path: Path to the geopackage file

    Returns:
        True if file is a valid readable geopackage, False otherwise
    """
    try:
        geopackage_path = Path(geopackage_path)

        if not geopackage_path.exists():
            return False

        # Try to read the file
        gdf = gpd.read_file(geopackage_path)

        # Check if it has at least one row and valid CRS
        return not gdf.empty and gdf.crs is not None

    except Exception:
        return False
