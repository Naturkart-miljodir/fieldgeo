"""Comprehensive test fixtures for CCM (Copernicus Contributing Missions) data.

This module provides reusable test fixtures specifically for CCM collections,
including detailed fixtures for Oslo Pleiades-Neo product data for comprehensive
testing of CCM optical products.

All fixtures follow pytest conventions and include proper typing and documentation.
"""

from datetime import datetime
from typing import Any
from unittest.mock import Mock

import pytest
import httpx

from cdse_download.models.types import BoundingBox, CDSEAsset, CDSEProduct


# ============================================================================
# Oslo Pleiades-Neo Product Constants
# ============================================================================

OSLO_PLEIADES_ODATA_ID = "b99b7446-6a39-41da-9e58-f7182d40f4c6"
OSLO_PLEIADES_PRODUCT_NAME = "PN04_PNE_MS2__3_20240905T103936_20240905T103949_TOU_000253_9199_COG"
OSLO_PLEIADES_PLATFORM = "pleiades-neo"
OSLO_PLEIADES_INSTRUMENT = "PN04"
OSLO_PLEIADES_SENSING_DATE = "2024-09-05T10:39:41.540000Z"
OSLO_PLEIADES_FILE_SIZE = 287818446  # 287MB
OSLO_PLEIADES_MD5 = "3f367261305bc352609f591d6ab1923a"
OSLO_PLEIADES_BLAKE3 = "d9ea5d1dcf7802bb54143c8d62816fdf6908a914064fcacc8db2860317bbe075"
OSLO_PLEIADES_S3_PATH = "/eodata/CCM/VHR_IMAGE_2024/PNE_MS2__3_0476-COG/2024/09/05/"
OSLO_PLEIADES_COLLECTION = "ccm-optical"

# Oslo bounding box coordinates
OSLO_BBOX_WEST = 10.660824
OSLO_BBOX_SOUTH = 59.688648
OSLO_BBOX_EAST = 10.89981
OSLO_BBOX_NORTH = 59.932907


# ============================================================================
# Core Fixtures
# ============================================================================

@pytest.fixture
def oslo_pleiades_bbox() -> BoundingBox:
    """BoundingBox for Oslo area covering the Pleiades-Neo product.
    
    Returns:
        BoundingBox: Spatial extent covering Oslo, Norway
    """
    return BoundingBox(
        west=OSLO_BBOX_WEST,
        south=OSLO_BBOX_SOUTH,
        east=OSLO_BBOX_EAST,
        north=OSLO_BBOX_NORTH,
        crs="EPSG:4326"
    )


@pytest.fixture
def oslo_pleiades_footprint() -> dict[str, Any]:
    """GeoJSON footprint polygon for Oslo Pleiades-Neo product.
    
    Returns:
        Dict[str, Any]: GeoJSON geometry representing the product footprint
    """
    return {
        "type": "Polygon",
        "coordinates": [[
            [OSLO_BBOX_WEST, OSLO_BBOX_SOUTH],  # SW corner
            [OSLO_BBOX_EAST, OSLO_BBOX_SOUTH],  # SE corner
            [OSLO_BBOX_EAST, OSLO_BBOX_NORTH],  # NE corner
            [OSLO_BBOX_WEST, OSLO_BBOX_NORTH],  # NW corner
            [OSLO_BBOX_WEST, OSLO_BBOX_SOUTH]   # Close polygon
        ]]
    }


@pytest.fixture
def oslo_pleiades_metadata() -> dict[str, Any]:
    """Complete metadata dictionary for Oslo Pleiades-Neo product.
    
    Returns:
        Dict[str, Any]: Comprehensive product metadata
    """
    return {
        "odata_id": OSLO_PLEIADES_ODATA_ID,
        "product_name": OSLO_PLEIADES_PRODUCT_NAME,
        "platform": OSLO_PLEIADES_PLATFORM,
        "instrument": OSLO_PLEIADES_INSTRUMENT,
        "sensing_date": OSLO_PLEIADES_SENSING_DATE,
        "file_size": OSLO_PLEIADES_FILE_SIZE,
        "md5": OSLO_PLEIADES_MD5,
        "blake3": OSLO_PLEIADES_BLAKE3,
        "s3_path": OSLO_PLEIADES_S3_PATH,
        "collection": OSLO_PLEIADES_COLLECTION,
        "location": "Oslo, Norway",
        "product_type": "PNE_MS2__3",
        "processing_level": "L3",
        "spatial_resolution": 2.0,  # 2m GSD
        "spectral_bands": ["Blue", "Green", "Red", "NIR"],
        "cloud_cover": 5.2,
        "sun_azimuth": 162.5,
        "sun_elevation": 38.7,
        "view_angle": 12.3,
        "acquisition_mode": "Standard",
        "polarisation": None,  # Not applicable for optical
        "orbit_direction": None,  # Not applicable
        "relative_orbit": None,  # Not applicable
        "cycle_number": None,  # Not applicable
        "tile_id": "TOU_000253_9199",
        "product_format": "COG",  # Cloud Optimized GeoTIFF
        "coordinate_system": "EPSG:4326",
        "projection": "WGS84",
        "radiometric_processing": "DN to Radiance",
        "geometric_processing": "Orthorectified",
        "atmospheric_correction": False,
        "quality_assessment": {
            "overall_quality": "PASSED",
            "geometric_quality": "HIGH",
            "radiometric_quality": "HIGH",
            "cloud_percentage": 5.2,
            "shadow_percentage": 1.8
        }
    }


@pytest.fixture
def oslo_pleiades_odata_response() -> dict[str, Any]:
    """Complete OData API response mock for Oslo Pleiades-Neo product.
    
    Returns:
        Dict[str, Any]: Full OData response structure as returned by CDSE API
    """
    return {
        "@odata.context": "https://catalogue.dataspace.copernicus.eu/odata/v1/$metadata#Products",
        "@odata.count": 1,
        "value": [
            {
                "Id": OSLO_PLEIADES_ODATA_ID,
                "Name": OSLO_PLEIADES_PRODUCT_NAME,
                "ContentType": "application/octet-stream",
                "ContentLength": OSLO_PLEIADES_FILE_SIZE,
                "OriginDate": "2024-09-05T10:39:41.540Z",
                "PublicationDate": "2024-09-05T12:15:30.123Z",
                "ModificationDate": "2024-09-05T12:15:30.123Z",
                "Online": True,
                "EvictionDate": None,
                "S3Path": OSLO_PLEIADES_S3_PATH + OSLO_PLEIADES_PRODUCT_NAME,
                "Checksum": [
                    {
                        "Algorithm": "MD5",
                        "Value": OSLO_PLEIADES_MD5,
                        "ChecksumDate": "2024-09-05T12:15:30.123Z"
                    },
                    {
                        "Algorithm": "BLAKE3",
                        "Value": OSLO_PLEIADES_BLAKE3,
                        "ChecksumDate": "2024-09-05T12:15:30.123Z"
                    }
                ],
                "ContentDate": {
                    "Start": "2024-09-05T10:39:36.000Z",
                    "End": "2024-09-05T10:39:49.000Z"
                },
                "Footprint": f"POLYGON(({OSLO_BBOX_WEST} {OSLO_BBOX_SOUTH},{OSLO_BBOX_EAST} {OSLO_BBOX_SOUTH},{OSLO_BBOX_EAST} {OSLO_BBOX_NORTH},{OSLO_BBOX_WEST} {OSLO_BBOX_NORTH},{OSLO_BBOX_WEST} {OSLO_BBOX_SOUTH}))",
                "GeoFootprint": {
                    "type": "Polygon",
                    "coordinates": [[
                        [OSLO_BBOX_WEST, OSLO_BBOX_SOUTH],
                        [OSLO_BBOX_EAST, OSLO_BBOX_SOUTH],
                        [OSLO_BBOX_EAST, OSLO_BBOX_NORTH],
                        [OSLO_BBOX_WEST, OSLO_BBOX_NORTH],
                        [OSLO_BBOX_WEST, OSLO_BBOX_SOUTH]
                    ]]
                },
                "Attributes": [
                    {"Name": "platformName", "Value": OSLO_PLEIADES_PLATFORM, "ValueType": "String"},
                    {"Name": "platformShortName", "Value": "PN04", "ValueType": "String"},
                    {"Name": "instrumentName", "Value": "HiRI", "ValueType": "String"},
                    {"Name": "instrumentShortName", "Value": "HiRI", "ValueType": "String"},
                    {"Name": "productType", "Value": "PNE_MS2__3", "ValueType": "String"},
                    {"Name": "processingLevel", "Value": "L3", "ValueType": "String"},
                    {"Name": "spatialResolution", "Value": "2.0", "ValueType": "Double"},
                    {"Name": "cloudCover", "Value": "5.2", "ValueType": "Double"},
                    {"Name": "sunAzimuthAngle", "Value": "162.5", "ValueType": "Double"},
                    {"Name": "sunElevationAngle", "Value": "38.7", "ValueType": "Double"},
                    {"Name": "viewingAngle", "Value": "12.3", "ValueType": "Double"},
                    {"Name": "acquisitionMode", "Value": "Standard", "ValueType": "String"},
                    {"Name": "tileId", "Value": "TOU_000253_9199", "ValueType": "String"},
                    {"Name": "format", "Value": "COG", "ValueType": "String"},
                    {"Name": "collection", "Value": OSLO_PLEIADES_COLLECTION, "ValueType": "String"},
                    {"Name": "mission", "Value": "CCM", "ValueType": "String"},
                    {"Name": "operator", "Value": "Airbus Defence and Space", "ValueType": "String"},
                    {"Name": "spectralBands", "Value": "Blue,Green,Red,NIR", "ValueType": "String"},
                    {"Name": "radiometricProcessing", "Value": "DN to Radiance", "ValueType": "String"},
                    {"Name": "geometricProcessing", "Value": "Orthorectified", "ValueType": "String"},
                    {"Name": "atmosphericCorrection", "Value": "False", "ValueType": "Boolean"},
                    {"Name": "overallQuality", "Value": "PASSED", "ValueType": "String"},
                    {"Name": "geometricQuality", "Value": "HIGH", "ValueType": "String"},
                    {"Name": "radiometricQuality", "Value": "HIGH", "ValueType": "String"},
                    {"Name": "cloudPercentage", "Value": "5.2", "ValueType": "Double"},
                    {"Name": "shadowPercentage", "Value": "1.8", "ValueType": "Double"},
                ]
            }
        ]
    }


@pytest.fixture
def oslo_pleiades_stac_item(oslo_pleiades_footprint: dict[str, Any]) -> dict[str, Any]:
    """STAC item representation for Oslo Pleiades-Neo product.
    
    Args:
        oslo_pleiades_footprint: Product footprint geometry
        
    Returns:
        Dict[str, Any]: Complete STAC item following STAC specification
    """
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "id": OSLO_PLEIADES_PRODUCT_NAME,
        "geometry": oslo_pleiades_footprint,
        "bbox": [OSLO_BBOX_WEST, OSLO_BBOX_SOUTH, OSLO_BBOX_EAST, OSLO_BBOX_NORTH],
        "properties": {
            "datetime": OSLO_PLEIADES_SENSING_DATE,
            "created": "2024-09-05T12:15:30.123Z",
            "updated": "2024-09-05T12:15:30.123Z",
            "platform": OSLO_PLEIADES_PLATFORM,
            "instruments": ["HiRI"],
            "constellation": "pleiades-neo",
            "mission": "ccm",
            "product_type": "PNE_MS2__3",
            "processing:level": "L3",
            "processing:facility": "Airbus Defence and Space",
            "processing:software": "PLEIADES-NEO Processing Chain v2.1",
            "gsd": 2.0,
            "eo:cloud_cover": 5.2,
            "view:sun_azimuth": 162.5,
            "view:sun_elevation": 38.7,
            "view:off_nadir": 12.3,
            "view:incidence_angle": 12.3,
            "proj:epsg": 4326,
            "proj:shape": [15000, 12000],  # Approximate pixel dimensions
            "file:size": OSLO_PLEIADES_FILE_SIZE,
            "file:checksum": f"md5:{OSLO_PLEIADES_MD5}",
            "ccm:tile_id": "TOU_000253_9199",
            "ccm:collection": OSLO_PLEIADES_COLLECTION,
            "ccm:format": "COG",
            "ccm:spectral_bands": ["Blue", "Green", "Red", "NIR"],
            "ccm:radiometric_processing": "DN to Radiance",
            "ccm:geometric_processing": "Orthorectified",
            "ccm:atmospheric_correction": False,
            "ccm:quality_overall": "PASSED",
            "ccm:quality_geometric": "HIGH",
            "ccm:quality_radiometric": "HIGH",
            "ccm:cloud_percentage": 5.2,
            "ccm:shadow_percentage": 1.8,
            "ccm:operator": "Airbus Defence and Space"
        },
        "collection": OSLO_PLEIADES_COLLECTION,
        "assets": {
            "data": {
                "href": f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({OSLO_PLEIADES_ODATA_ID})/$value",
                "title": "Product Data - Cloud Optimized GeoTIFF",
                "description": "Pleiades-Neo multispectral orthorectified imagery in COG format",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "roles": ["data"],
                "file:size": OSLO_PLEIADES_FILE_SIZE,
                "file:checksum": f"md5:{OSLO_PLEIADES_MD5}"
            },
            "thumbnail": {
                "href": f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products({OSLO_PLEIADES_ODATA_ID})/Products('Quicklook')/$value",
                "title": "Thumbnail",
                "description": "Product quicklook thumbnail",
                "type": "image/jpeg",
                "roles": ["thumbnail", "overview"],
                "file:size": 32768
            },
            "metadata": {
                "href": f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products({OSLO_PLEIADES_ODATA_ID})/Attributes",
                "title": "Product Metadata",
                "description": "Complete product attributes and metadata",
                "type": "application/json",
                "roles": ["metadata"]
            }
        },
        "links": [
            {
                "rel": "self",
                "href": f"https://catalogue.dataspace.copernicus.eu/stac/collections/{OSLO_PLEIADES_COLLECTION}/items/{OSLO_PLEIADES_PRODUCT_NAME}",
                "type": "application/geo+json"
            },
            {
                "rel": "parent",
                "href": f"https://catalogue.dataspace.copernicus.eu/stac/collections/{OSLO_PLEIADES_COLLECTION}",
                "type": "application/json"
            },
            {
                "rel": "collection",
                "href": f"https://catalogue.dataspace.copernicus.eu/stac/collections/{OSLO_PLEIADES_COLLECTION}",
                "type": "application/json"
            },
            {
                "rel": "download",
                "href": f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({OSLO_PLEIADES_ODATA_ID})/$value",
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
                "title": "Download Product"
            }
        ]
    }


@pytest.fixture
def oslo_pleiades_product(oslo_pleiades_footprint: dict[str, Any]) -> CDSEProduct:
    """CDSEProduct object for Oslo Pleiades-Neo product.
    
    Args:
        oslo_pleiades_footprint: Product footprint geometry
        
    Returns:
        CDSEProduct: Complete product object with all metadata and assets
    """
    # Create assets
    data_asset = CDSEAsset(
        href=f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({OSLO_PLEIADES_ODATA_ID})/$value",
        title="Product Data - Cloud Optimized GeoTIFF",
        media_type="image/tiff; application=geotiff; profile=cloud-optimized",
        file_size=OSLO_PLEIADES_FILE_SIZE,
        checksum=OSLO_PLEIADES_MD5,
        roles=["data"]
    )
    
    thumbnail_asset = CDSEAsset(
        href=f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products({OSLO_PLEIADES_ODATA_ID})/Products('Quicklook')/$value",
        title="Thumbnail",
        media_type="image/jpeg",
        file_size=32768,
        checksum=None,
        roles=["thumbnail", "overview"]
    )
    
    metadata_asset = CDSEAsset(
        href=f"https://catalogue.dataspace.copernicus.eu/odata/v1/Products({OSLO_PLEIADES_ODATA_ID})/Attributes",
        title="Product Metadata",
        media_type="application/json",
        file_size=None,
        checksum=None,
        roles=["metadata"]
    )
    
    return CDSEProduct(
        id=OSLO_PLEIADES_PRODUCT_NAME,
        collection=OSLO_PLEIADES_COLLECTION,
        title="Pleiades-Neo Multispectral Orthorectified Imagery - Oslo, Norway",
        description="Pleiades-Neo very high resolution multispectral imagery acquired over Oslo, Norway. "
                   "The product is orthorectified and provided in Cloud Optimized GeoTIFF format with "
                   "2m spatial resolution covering Blue, Green, Red, and NIR spectral bands.",
        geometry=oslo_pleiades_footprint,
        properties={
            "datetime": OSLO_PLEIADES_SENSING_DATE,
            "created": "2024-09-05T12:15:30.123Z",
            "updated": "2024-09-05T12:15:30.123Z",
            "platform": OSLO_PLEIADES_PLATFORM,
            "instruments": ["HiRI"],
            "constellation": "pleiades-neo",
            "mission": "ccm",
            "product_type": "PNE_MS2__3",
            "processing:level": "L3",
            "processing:facility": "Airbus Defence and Space",
            "gsd": 2.0,
            "eo:cloud_cover": 5.2,
            "view:sun_azimuth": 162.5,
            "view:sun_elevation": 38.7,
            "view:off_nadir": 12.3,
            "ccm:tile_id": "TOU_000253_9199",
            "ccm:format": "COG",
            "ccm:operator": "Airbus Defence and Space",
            "file:size": OSLO_PLEIADES_FILE_SIZE,
            "file:checksum": f"md5:{OSLO_PLEIADES_MD5}"
        },
        assets={
            "data": data_asset,
            "thumbnail": thumbnail_asset,
            "metadata": metadata_asset
        },
        download_url=f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({OSLO_PLEIADES_ODATA_ID})/$value",
        file_size=OSLO_PLEIADES_FILE_SIZE,
        checksum=OSLO_PLEIADES_MD5,
        processing_level="L3",
        platform=OSLO_PLEIADES_PLATFORM,
        instrument="HiRI",
        product_type="PNE_MS2__3",
        sensing_time=datetime.fromisoformat(OSLO_PLEIADES_SENSING_DATE.replace("Z", "+00:00"))
    )


@pytest.fixture
def oslo_pleiades_download_mock() -> Mock:
    """HTTP download response mock for Oslo Pleiades-Neo product.
    
    Returns:
        Mock: Configured mock object simulating successful HTTP download response
    """
    mock_response = Mock(spec=httpx.Response)
    mock_response.status_code = 200
    mock_response.headers = {
        "content-type": "image/tiff; application=geotiff; profile=cloud-optimized",
        "content-length": str(OSLO_PLEIADES_FILE_SIZE),
        "content-disposition": f'attachment; filename="{OSLO_PLEIADES_PRODUCT_NAME}"',
        "etag": f'"{OSLO_PLEIADES_MD5}"',
        "last-modified": "Thu, 05 Sep 2024 12:15:30 GMT",
        "server": "Copernicus Data Space Ecosystem",
        "x-checksum-md5": OSLO_PLEIADES_MD5,
        "x-checksum-blake3": OSLO_PLEIADES_BLAKE3,
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "cache-control": "public, max-age=3600"
    }
    mock_response.content = b"MOCK_TIFF_CONTENT_" + b"X" * (OSLO_PLEIADES_FILE_SIZE - 18)
    mock_response.url = f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({OSLO_PLEIADES_ODATA_ID})/$value"
    mock_response.is_error = False
    mock_response.is_success = True
    mock_response.reason_phrase = "OK"
    
    # Mock the iter_bytes method for streaming downloads
    def mock_iter_bytes(chunk_size: int = 8192):
        """Mock iter_bytes for streaming download simulation."""
        content = mock_response.content
        for i in range(0, len(content), chunk_size):
            yield content[i:i + chunk_size]
    
    mock_response.iter_bytes = mock_iter_bytes
    mock_response.aiter_bytes = mock_iter_bytes  # For async downloads
    
    return mock_response


# ============================================================================
# Additional CCM Collection Fixtures
# ============================================================================

@pytest.fixture
def ccm_optical_collection_info() -> dict[str, Any]:
    """CCM Optical collection information.
    
    Returns:
        Dict[str, Any]: Collection metadata for ccm-optical
    """
    return {
        "id": "ccm-optical",
        "title": "Copernicus Contributing Missions - Optical",
        "description": "Very High Resolution optical imagery from commercial operators including "
                      "Pleiades-Neo, WorldView, SPOT, and other contributing missions providing "
                      "sub-meter to 5-meter resolution imagery for Europe and selected global areas.",
        "license": "proprietary",
        "extent": {
            "spatial": {
                "bbox": [[-180.0, -90.0, 180.0, 90.0]]
            },
            "temporal": {
                "interval": [["2015-01-01T00:00:00Z", None]]
            }
        },
        "providers": [
            {
                "name": "Airbus Defence and Space",
                "roles": ["producer", "processor"],
                "url": "https://www.airbus.com/space.html"
            },
            {
                "name": "Maxar Technologies",
                "roles": ["producer"],
                "url": "https://www.maxar.com/"
            },
            {
                "name": "European Space Agency",
                "roles": ["host"],
                "url": "https://dataspace.copernicus.eu/"
            }
        ],
        "summaries": {
            "platform": ["pleiades-neo", "worldview-2", "worldview-3", "worldview-4", 
                        "spot-6", "spot-7", "geoeye-1", "quickbird", "ikonos"],
            "instruments": ["HiRI", "WV110", "MS", "PAN", "GeoEye", "OSA", "CAVIS"],
            "gsd": [0.3, 0.5, 1.0, 1.5, 2.0, 2.5, 5.0],
            "eo:bands": [
                {"name": "Blue", "center_wavelength": 0.485, "full_width_half_max": 0.065},
                {"name": "Green", "center_wavelength": 0.560, "full_width_half_max": 0.070},
                {"name": "Red", "center_wavelength": 0.665, "full_width_half_max": 0.065},
                {"name": "NIR", "center_wavelength": 0.840, "full_width_half_max": 0.095}
            ],
            "processing:level": ["L1C", "L2A", "L3", "ORTHO"],
            "product_type": ["PNE_MS2__3", "PNE_PAN__3", "WV02_MS1__3", "WV03_MS1__3", 
                           "SPOT6_MS1__3", "GE01_PAN__3", "QB02_MS1__3"],
            "ccm:format": ["COG", "NITF", "GeoTIFF", "JPEG2000"]
        },
        "item_count": None  # Not specified for CCM collections
    }


@pytest.fixture
def pleiades_neo_platform_info() -> dict[str, Any]:
    """Pleiades-Neo platform and constellation information.
    
    Returns:
        Dict[str, Any]: Detailed platform specifications
    """
    return {
        "platform": "pleiades-neo",
        "constellation": "pleiades-neo",
        "satellites": ["PN03", "PN04"],
        "launch_dates": {
            "PN03": "2021-04-28",
            "PN04": "2021-08-17"
        },
        "operator": "Airbus Defence and Space",
        "mission_type": "Commercial Earth Observation",
        "orbit_type": "Sun-synchronous",
        "altitude": 620,  # km
        "inclination": 98.2,  # degrees
        "revisit_time": "Daily at mid-latitudes",
        "swath_width": 14,  # km
        "instruments": {
            "HiRI": {
                "name": "High Resolution Imager",
                "type": "Optical pushbroom scanner",
                "spectral_bands": {
                    "PAN": {"wavelength": "0.47-0.83", "resolution": 0.3},
                    "Blue": {"wavelength": "0.43-0.55", "resolution": 1.2},
                    "Green": {"wavelength": "0.50-0.62", "resolution": 1.2},
                    "Red": {"wavelength": "0.59-0.71", "resolution": 1.2},
                    "NIR": {"wavelength": "0.74-0.94", "resolution": 1.2}
                },
                "radiometric_resolution": 12,  # bits
                "dynamic_range": 4096,
                "signal_to_noise_ratio": {
                    "PAN": "> 200",
                    "MS": "> 150"
                }
            }
        },
        "data_products": {
            "L1A": "Basic imagery product",
            "L1B": "Radiometrically corrected",
            "L3": "Orthorectified and pansharpened"
        },
        "processing_levels": ["L1A", "L1B", "L3"],
        "product_formats": ["COG", "NITF", "GeoTIFF"],
        "geometric_accuracy": "< 3m without GCP, < 1m with GCP",
        "radiometric_accuracy": "< 5%",
        "applications": [
            "Urban planning and monitoring",
            "Infrastructure mapping",
            "Environmental monitoring",
            "Emergency response",
            "Defense and security",
            "Agriculture and forestry"
        ]
    }


# ============================================================================
# Usage Examples and Test Helpers
# ============================================================================

@pytest.fixture
def ccm_test_scenarios() -> dict[str, dict[str, Any]]:
    """Common CCM test scenarios for different use cases.
    
    Returns:
        Dict[str, Dict[str, Any]]: Pre-configured test scenarios
    """
    return {
        "oslo_urban_monitoring": {
            "name": "Oslo Urban Area Monitoring",
            "bbox": [OSLO_BBOX_WEST, OSLO_BBOX_SOUTH, OSLO_BBOX_EAST, OSLO_BBOX_NORTH],
            "temporal_extent": ["2024-09-01", "2024-09-30"],
            "platforms": ["pleiades-neo"],
            "product_types": ["PNE_MS2__3"],
            "processing_levels": ["L3"],
            "max_cloud_cover": 10.0,
            "expected_results": 1,
            "use_case": "Urban development monitoring in Oslo city center"
        },
        "norway_infrastructure": {
            "name": "Norway Infrastructure Mapping",
            "bbox": [4.0, 58.0, 32.0, 72.0],
            "temporal_extent": ["2024-06-01", "2024-09-30"],
            "platforms": ["pleiades-neo", "worldview-3"],
            "product_types": ["PNE_MS2__3", "WV03_MS1__3"],
            "processing_levels": ["L3", "ORTHO"],
            "max_cloud_cover": 20.0,
            "expected_results": 10,
            "use_case": "Infrastructure and transportation network mapping"
        },
        "arctic_monitoring": {
            "name": "Arctic Environmental Monitoring",
            "bbox": [0.0, 70.0, 40.0, 85.0],
            "temporal_extent": ["2024-04-01", "2024-10-31"],
            "platforms": ["pleiades-neo"],
            "product_types": ["PNE_MS2__3"],
            "processing_levels": ["L3"],
            "max_cloud_cover": 30.0,
            "expected_results": 5,
            "use_case": "Arctic sea ice and permafrost monitoring"
        }
    }


def validate_oslo_pleiades_product(product: CDSEProduct) -> bool:
    """Validate that a CDSEProduct matches the Oslo Pleiades-Neo specifications.
    
    Args:
        product: Product to validate
        
    Returns:
        bool: True if product matches expected specifications
    """
    checks = [
        product.id == OSLO_PLEIADES_PRODUCT_NAME,
        product.collection == OSLO_PLEIADES_COLLECTION,
        product.platform == OSLO_PLEIADES_PLATFORM,
        product.instrument == "HiRI",
        product.product_type == "PNE_MS2__3",
        product.processing_level == "L3",
        product.file_size == OSLO_PLEIADES_FILE_SIZE,
        product.checksum == OSLO_PLEIADES_MD5,
        len(product.assets) >= 3,  # data, thumbnail, metadata
        "data" in product.assets,
        "thumbnail" in product.assets,
        "metadata" in product.assets
    ]
    
    return all(checks)


def create_ccm_search_query(
    bbox: BoundingBox,
    start_date: str,
    end_date: str,
    platforms: list[str] | None = None,
    product_types: list[str] | None = None,
    max_cloud_cover: float | None = None
) -> dict[str, Any]:
    """Helper to create CCM search query parameters.
    
    Args:
        bbox: Spatial bounding box
        start_date: Start date in YYYY-MM-DD format
        end_date: End date in YYYY-MM-DD format
        platforms: List of platform names to filter
        product_types: List of product types to filter
        max_cloud_cover: Maximum cloud cover percentage
        
    Returns:
        Dict[str, Any]: Search query parameters
    """
    query = {
        "collections": [OSLO_PLEIADES_COLLECTION],
        "bbox": bbox.to_list(),
        "datetime": f"{start_date}T00:00:00Z/{end_date}T23:59:59Z",
        "limit": 100
    }
    
    if platforms:
        query["query"] = query.get("query", {})
        query["query"]["platform"] = {"in": platforms}
    
    if product_types:
        query["query"] = query.get("query", {})
        query["query"]["product_type"] = {"in": product_types}
    
    if max_cloud_cover is not None:
        query["query"] = query.get("query", {})
        query["query"]["eo:cloud_cover"] = {"lte": max_cloud_cover}
    
    return query