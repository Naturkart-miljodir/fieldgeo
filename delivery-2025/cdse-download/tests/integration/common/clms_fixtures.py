"""Common fixtures for CLMS integration tests."""

from unittest.mock import Mock

import pytest

from cdse_download.collections.clms import CLMSHandler
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection


@pytest.fixture
def clms_handler():
    """Create CLMS handler for testing."""
    return CLMSHandler(use_stac=True)


@pytest.fixture
def clms_odata_handler():
    """Create CLMS handler using OData API."""
    return CLMSHandler(use_stac=False)


@pytest.fixture
def mock_clms_stac_response():
    """Mock STAC response for CLMS Land Cover products."""
    return STACItemCollection(
        type="FeatureCollection",
        features=[
            STACItem(
                id="CLMS_LC_GLOBAL_100m_2020_v3.0.1",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-180, -90],
                            [180, -90],
                            [180, 90],
                            [-180, 90],
                            [-180, -90],
                        ]
                    ],
                },
                bbox=[-180, -90, 180, 90],
                properties={
                    "datetime": "2020-01-01T00:00:00Z",
                    "platform": "MULTISENSOR",
                    "instruments": ["MULTISENSOR"],
                    "product_type": "LC_GLOBAL",
                    "processing:level": "LEVEL3",
                    "clms:resolution": "100m",
                    "clms:temporal_frequency": "yearly",
                    "clms:version": "v3",
                    "clms:geographic_scope": "global",
                    "clms:product_category": "land-cover",
                    "clms:data_category": "land_cover_land_use",
                    "clms:coverage_type": "global",
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/CLMS_LC_GLOBAL_100m_2020_v3.0.1.tif",
                        type="image/tiff",
                        title="Global Land Cover 100m 2020",
                        file_size=987654321,
                        roles=["data"],
                    ),
                    "wms": Mock(
                        href="https://land.copernicus.eu/en/map-viewer?webmap=...",
                        type="application/xml",
                        title="WMS Service",
                        file_size=None,
                        roles=["wms", "visualization"],
                    ),
                },
                collection="clms-lc-global-100m-yearly-v3",
                links=[],
            )
        ],
        links=[],
        context={},
    )


@pytest.fixture
def mock_clms_vegetation_stac_response():
    """Mock STAC response for CLMS Vegetation products."""
    return STACItemCollection(
        type="FeatureCollection",
        features=[
            STACItem(
                id="CLMS_NDVI_GLOBAL_300m_2023_10d_001_v2.1.0",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-180, -60],
                            [180, -60],
                            [180, 75],
                            [-180, 75],
                            [-180, -60],
                        ]
                    ],
                },
                bbox=[-180, -60, 180, 75],
                properties={
                    "datetime": "2023-01-01T00:00:00Z",
                    "platform": "SENTINEL-3",
                    "instruments": ["OLCI", "SLSTR"],
                    "product_type": "NDVI_GLOBAL",
                    "processing:level": "LEVEL3",
                    "clms:resolution": "300m",
                    "clms:temporal_frequency": "10daily",
                    "clms:version": "v2",
                    "clms:geographic_scope": "global",
                    "clms:product_category": "vegetation",
                    "clms:data_category": "bio_geophysical",
                    "clms:coverage_type": "global",
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/CLMS_NDVI_GLOBAL_300m_2023_10d_001_v2.1.0.nc",
                        type="application/x-netcdf",
                        title="NDVI Global 300m 10-daily",
                        file_size=123456789,
                        roles=["data"],
                    ),
                },
                collection="clms-ndvi-global-300m-10daily-v2",
                links=[],
            ),
            STACItem(
                id="CLMS_LAI_GLOBAL_300m_2023_10d_001_v2.1.0",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-180, -60],
                            [180, -60],
                            [180, 75],
                            [-180, 75],
                            [-180, -60],
                        ]
                    ],
                },
                bbox=[-180, -60, 180, 75],
                properties={
                    "datetime": "2023-01-01T00:00:00Z",
                    "platform": "SENTINEL-3",
                    "instruments": ["OLCI", "SLSTR"],
                    "product_type": "LAI_GLOBAL",
                    "processing:level": "LEVEL3",
                    "clms:resolution": "300m",
                    "clms:temporal_frequency": "10daily",
                    "clms:version": "v2",
                    "clms:geographic_scope": "global",
                    "clms:product_category": "vegetation",
                    "clms:data_category": "bio_geophysical",
                    "clms:coverage_type": "global",
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/CLMS_LAI_GLOBAL_300m_2023_10d_001_v2.1.0.nc",
                        type="application/x-netcdf",
                        title="LAI Global 300m 10-daily",
                        file_size=134567890,
                        roles=["data"],
                    ),
                },
                collection="clms-lai-global-300m-10daily-v2",
                links=[],
            ),
        ],
        links=[],
        context={},
    )


@pytest.fixture
def mock_clms_snow_stac_response():
    """Mock STAC response for CLMS Snow products."""
    return STACItemCollection(
        type="FeatureCollection",
        features=[
            STACItem(
                id="CLMS_SCE_EUROPE_500m_20231201_v1.0.0",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [
                        [[-25, 30], [45, 30], [45, 75], [-25, 75], [-25, 30]]
                    ],
                },
                bbox=[-25, 30, 45, 75],
                properties={
                    "datetime": "2023-12-01T00:00:00Z",
                    "platform": "SENTINEL-2",
                    "instruments": ["MSI"],
                    "product_type": "SCE_EUROPE",
                    "processing:level": "LEVEL3",
                    "clms:resolution": "500m",
                    "clms:temporal_frequency": "daily",
                    "clms:version": "v1",
                    "clms:geographic_scope": "europe",
                    "clms:product_category": "snow",
                    "clms:data_category": "high_resolution_snow_ice",
                    "clms:coverage_type": "pan_european",
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/CLMS_SCE_EUROPE_500m_20231201_v1.0.0.tif",
                        type="image/tiff",
                        title="Snow Cover Extent Europe 500m Daily",
                        file_size=45678901,
                        roles=["data"],
                    ),
                },
                collection="clms-sce-europe-500m-daily-v1",
                links=[],
            ),
        ],
        links=[],
        context={},
    )
