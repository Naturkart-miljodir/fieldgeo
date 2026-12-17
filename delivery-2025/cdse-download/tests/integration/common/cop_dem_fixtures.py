"""Shared fixtures for COP-DEM integration tests.

This module contains shared fixtures used across COP-DEM integration tests,
including mock STAC responses, handlers, and test data.
"""

from datetime import datetime
from unittest.mock import Mock

import pytest

from cdse_download.collections.cop_dem import COPDEMHandler
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection


@pytest.fixture
def cop_dem_handler():
    """Create COP-DEM handler for testing."""
    return COPDEMHandler(use_stac=True)


@pytest.fixture
def cop_dem_europe_handler():
    """Create COP-DEM handler for European products."""
    return COPDEMHandler(
        resolution="10m", coverage="europe", format_type="dged", use_stac=True
    )


@pytest.fixture
def cop_dem_global_handler():
    """Create COP-DEM handler for global products."""
    return COPDEMHandler(
        resolution="30m", coverage="global", format_type="dged", use_stac=True
    )


@pytest.fixture
def cop_dem_odata_handler():
    """Create COP-DEM handler using OData API."""
    return COPDEMHandler(use_stac=False)


@pytest.fixture
def mock_cop_dem_europe_stac_response():
    """Mock STAC response for European COP-DEM products (10m resolution)."""
    return STACItemCollection(
        type="FeatureCollection",
        features=[
            STACItem(
                id="COP-DEM_EEA-10-DGED_N60E010_100_01",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [[[10, 60], [11, 60], [11, 61], [10, 61], [10, 60]]],
                },
                bbox=[10, 60, 11, 61],
                properties={
                    "datetime": "2023-01-01T00:00:00Z",
                    "platform": "COPERNICUS-DEM",
                    "instruments": ["SAR"],
                    "product_type": "EEA_10_DGED",
                    "processing:level": "LEVEL3",
                    "dem:resolution": "10m",
                    "dem:coverage": "europe",
                    "dem:format": "dged",
                    "dem:grid_id": "N60E010",
                    "dem:vertical_datum": "EGM2008",
                    "dem:horizontal_datum": "WGS84",
                    "dem:spatial_reference_system": "EPSG:4326",
                    "dem:elevation_min": -5.2,
                    "dem:elevation_max": 847.3,
                    "dem:elevation_mean": 234.7,
                    "dem:nodata_value": -32768.0,
                    "cop-dem:version": "v1.0",
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/COP-DEM_EEA-10-DGED_N60E010_100_01.tif",
                        type="image/tiff",
                        title="COP-DEM European 10m DGED N60E010",
                        file_size=127834567,
                        roles=["data", "elevation", "dem"],
                    ),
                    "preview": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/preview/COP-DEM_EEA-10-DGED_N60E010_100_01.png",
                        type="image/png",
                        title="Preview Image",
                        file_size=45678,
                        roles=["thumbnail", "overview"],
                    ),
                },
                collection="cop-dem-eea-10-dged",
                links=[],
            )
        ],
        links=[],
        context={},
    )


@pytest.fixture
def mock_cop_dem_global_30m_stac_response():
    """Mock STAC response for Global COP-DEM products (30m resolution)."""
    return STACItemCollection(
        type="FeatureCollection",
        features=[
            STACItem(
                id="COP-DEM_GLO-30-DGED_N45E002_100_01",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [[[2, 45], [3, 45], [3, 46], [2, 46], [2, 45]]],
                },
                bbox=[2, 45, 3, 46],
                properties={
                    "datetime": "2023-01-01T00:00:00Z",
                    "platform": "COPERNICUS-DEM",
                    "instruments": ["SAR"],
                    "product_type": "GLO_30_DGED",
                    "processing:level": "LEVEL3",
                    "dem:resolution": "30m",
                    "dem:coverage": "global",
                    "dem:format": "dged",
                    "dem:grid_id": "N45E002",
                    "dem:vertical_datum": "EGM2008",
                    "dem:horizontal_datum": "WGS84",
                    "dem:spatial_reference_system": "EPSG:4326",
                    "dem:elevation_min": 0.8,
                    "dem:elevation_max": 1247.9,
                    "dem:elevation_mean": 456.2,
                    "dem:nodata_value": -32768.0,
                    "cop-dem:version": "v1.0",
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/COP-DEM_GLO-30-DGED_N45E002_100_01.tif",
                        type="image/tiff",
                        title="COP-DEM Global 30m DGED N45E002",
                        file_size=47834567,
                        roles=["data", "elevation", "dem"],
                    ),
                },
                collection="cop-dem-glo-30-dged",
                links=[],
            ),
            STACItem(
                id="COP-DEM_GLO-30-DGED-R_N45E002_100_02",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [[[2, 45], [3, 45], [3, 46], [2, 46], [2, 45]]],
                },
                bbox=[2, 45, 3, 46],
                properties={
                    "datetime": "2023-06-01T00:00:00Z",
                    "platform": "COPERNICUS-DEM",
                    "instruments": ["SAR"],
                    "product_type": "GLO_30_DGED_R",
                    "processing:level": "LEVEL3",
                    "dem:resolution": "30m",
                    "dem:coverage": "global",
                    "dem:format": "dged",
                    "dem:grid_id": "N45E002",
                    "dem:vertical_datum": "EGM2008",
                    "dem:horizontal_datum": "WGS84",
                    "dem:spatial_reference_system": "EPSG:4326",
                    "dem:elevation_min": 0.5,
                    "dem:elevation_max": 1248.2,
                    "dem:elevation_mean": 456.8,
                    "dem:nodata_value": -32768.0,
                    "cop-dem:version": "v2.0",
                    "cop-dem:reprocessed": True,
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/COP-DEM_GLO-30-DGED-R_N45E002_100_02.tif",
                        type="image/tiff",
                        title="COP-DEM Global 30m DGED Reprocessed N45E002",
                        file_size=48123789,
                        roles=["data", "elevation", "dem"],
                    ),
                },
                collection="cop-dem-glo-30-dged-r",
                links=[],
            ),
        ],
        links=[],
        context={},
    )


@pytest.fixture
def mock_cop_dem_global_90m_stac_response():
    """Mock STAC response for Global COP-DEM products (90m resolution)."""
    return STACItemCollection(
        type="FeatureCollection",
        features=[
            STACItem(
                id="COP-DEM_GLO-90-DTED_N45E002_100_01",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [[[2, 45], [3, 45], [3, 46], [2, 46], [2, 45]]],
                },
                bbox=[2, 45, 3, 46],
                properties={
                    "datetime": "2023-01-01T00:00:00Z",
                    "platform": "COPERNICUS-DEM",
                    "instruments": ["SAR"],
                    "product_type": "GLO_90_DTED",
                    "processing:level": "LEVEL3",
                    "dem:resolution": "90m",
                    "dem:coverage": "global",
                    "dem:format": "dted",
                    "dem:grid_id": "N45E002",
                    "dem:vertical_datum": "EGM2008",
                    "dem:horizontal_datum": "WGS84",
                    "dem:spatial_reference_system": "EPSG:4326",
                    "dem:elevation_min": 1.2,
                    "dem:elevation_max": 1247.1,
                    "dem:elevation_mean": 455.8,
                    "dem:nodata_value": -32768.0,
                    "cop-dem:version": "v1.0",
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/COP-DEM_GLO-90-DTED_N45E002_100_01.dt2",
                        type="application/x-dted",
                        title="COP-DEM Global 90m DTED N45E002",
                        file_size=5634567,
                        roles=["data", "elevation", "dem"],
                    ),
                },
                collection="cop-dem-glo-90-dted",
                links=[],
            ),
        ],
        links=[],
        context={},
    )


@pytest.fixture
def mock_cop_dem_insp_stac_response():
    """Mock STAC response for European COP-DEM INSP format products."""
    return STACItemCollection(
        type="FeatureCollection",
        features=[
            STACItem(
                id="COP-DEM_EEA-10-INSP_N60E010_100_01",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [[[10, 60], [11, 60], [11, 61], [10, 61], [10, 60]]],
                },
                bbox=[10, 60, 11, 61],
                properties={
                    "datetime": "2023-01-01T00:00:00Z",
                    "platform": "COPERNICUS-DEM",
                    "instruments": ["SAR"],
                    "product_type": "EEA_10_INSP",
                    "processing:level": "LEVEL3",
                    "dem:resolution": "10m",
                    "dem:coverage": "europe",
                    "dem:format": "insp",
                    "dem:grid_id": "N60E010",
                    "dem:vertical_datum": "EGM2008",
                    "dem:horizontal_datum": "WGS84",
                    "dem:spatial_reference_system": "EPSG:4326",
                    "dem:elevation_min": -5.2,
                    "dem:elevation_max": 847.3,
                    "dem:elevation_mean": 234.7,
                    "dem:nodata_value": -32768.0,
                    "cop-dem:version": "v1.0",
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/COP-DEM_EEA-10-INSP_N60E010_100_01.zip",
                        type="application/zip",
                        title="COP-DEM European 10m INSP N60E010",
                        file_size=98765432,
                        roles=["data", "elevation", "dem"],
                    ),
                    "metadata": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/COP-DEM_EEA-10-INSP_N60E010_100_01.xml",
                        type="application/xml",
                        title="Metadata",
                        file_size=12345,
                        roles=["metadata"],
                    ),
                },
                collection="cop-dem-eea-10-insp",
                links=[],
            ),
        ],
        links=[],
        context={},
    )


@pytest.fixture
def mock_cop_dem_collection_metadata():
    """Mock COP-DEM collection metadata."""
    mock_collection = Mock()
    mock_collection.id = "cop-dem-glo-30-dged"
    mock_collection.title = "COP-DEM Global 30m DGED"
    mock_collection.description = (
        "Copernicus Digital Elevation Model - Global 30m resolution in DGED format"
    )
    mock_collection.extent = Mock()
    mock_collection.extent.to_dict = Mock(
        return_value={
            "spatial": {"bbox": [[-180, -90, 180, 90]]},
            "temporal": {
                "interval": [["2021-01-01T00:00:00Z", "2023-12-31T23:59:59Z"]]
            },
        }
    )
    mock_collection.license = "https://land.copernicus.eu/en/data-policy"
    mock_collection.providers = [Mock(name="Copernicus DEM", roles=["producer"])]
    mock_collection.summaries = {
        "product_type": ["GLO_30_DGED"],
        "dem:resolution": ["30m"],
        "dem:coverage": ["global"],
        "dem:format": ["dged"],
    }
    mock_collection.item_count = 259200  # 360 * 180 * 4 tiles
    return mock_collection
