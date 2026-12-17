"""Common fixtures for Global Mosaics integration tests."""

from datetime import datetime
from unittest.mock import Mock

import pytest

from cdse_download.collections.global_mosaics import GlobalMosaicsHandler
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.types import CDSEProduct


@pytest.fixture
def global_mosaics_handler():
    """Create GLOBAL-MOSAICS handler for testing."""
    return GlobalMosaicsHandler(use_stac=True)


@pytest.fixture
def global_mosaics_odata_handler():
    """Create GLOBAL-MOSAICS handler using OData API."""
    return GlobalMosaicsHandler(use_stac=False)


@pytest.fixture
def mock_sentinel_2_quarterly_stac_response():
    """Mock STAC response for Sentinel-2 quarterly cloudless mosaics."""
    return STACItemCollection(
        type="FeatureCollection",
        features=[
            STACItem(
                id="Sentinel-2_mosaic_2023_Q3_global_v1.0",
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
                    "datetime": "2023-09-15T00:00:00Z",  # Q3 midpoint
                    "platform": "SENTINEL-2",
                    "instruments": ["MSI"],
                    "product_type": "S2_CLOUDLESS",
                    "processing:level": "LEVEL3",
                    "mosaics:temporal_frequency": "quarterly",
                    "mosaics:type": "cloudless",
                    "eo:bands": ["B02", "B03", "B04", "B08", "observations"],
                    "gsd": 10,
                    "proj:epsg": "EPSG:4326",
                    "file:format": "COG",
                    "mosaics:version": "v1.0",
                    "mosaics:observation_count": 1500000,
                    "mosaics:cloud_threshold": 10.0,
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/Sentinel-2_mosaic_2023_Q3_global_v1.0.tif",
                        type="image/tiff; application=geotiff; profile=cloud-optimized",
                        title="Sentinel-2 Q3 2023 Cloudless Mosaic",
                        file_size=15678901234,
                        roles=["data"],
                    ),
                    "thumbnail": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/thumbnail/Sentinel-2_mosaic_2023_Q3_global_v1.0.png",
                        type="image/png",
                        title="Thumbnail",
                        file_size=567890,
                        roles=["thumbnail"],
                    ),
                },
                collection="sentinel-2-global-mosaics",
                links=[],
            )
        ],
        links=[],
        context={},
    )


@pytest.fixture
def mock_sentinel_1_monthly_stac_response():
    """Mock STAC response for Sentinel-1 monthly backscatter mosaics."""
    return STACItemCollection(
        type="FeatureCollection",
        features=[
            STACItem(
                id="Sentinel-1_IW_mosaic_2023_12_global_v1.0",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-180, -85],
                            [180, -85],
                            [180, 85],
                            [-180, 85],
                            [-180, -85],
                        ]
                    ],
                },
                bbox=[-180, -85, 180, 85],
                properties={
                    "datetime": "2023-12-15T00:00:00Z",  # December midpoint
                    "platform": "SENTINEL-1",
                    "instruments": ["C-SAR"],
                    "product_type": "S1_BACKSCATTER",
                    "processing:level": "LEVEL3",
                    "mosaics:temporal_frequency": "monthly",
                    "mosaics:type": "iw",
                    "eo:bands": ["VV", "VH"],
                    "gsd": 20,
                    "proj:epsg": "EPSG:4326",
                    "file:format": "COG",
                    "mosaics:version": "v1.0",
                    "mosaics:terrain_correction": True,
                    "mosaics:polarizations": ["VV", "VH"],
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/Sentinel-1_IW_mosaic_2023_12_global_v1.0.tif",
                        type="image/tiff; application=geotiff; profile=cloud-optimized",
                        title="Sentinel-1 IW December 2023 Monthly Mosaic",
                        file_size=8901234567,
                        roles=["data"],
                    ),
                    "s3": Mock(
                        href="s3://sentinel-1-mosaics/monthly/2023/12/Sentinel-1_IW_mosaic_2023_12_global_v1.0.tif",
                        type="image/tiff; application=geotiff; profile=cloud-optimized",
                        title="S3 Direct Access",
                        file_size=8901234567,
                        roles=["data", "s3"],
                    ),
                },
                collection="sentinel-1-global-mosaics",
                links=[],
            ),
            STACItem(
                id="Sentinel-1_DH_mosaic_2023_12_global_v1.0",
                type="Feature",
                geometry={
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [-180, -85],
                            [180, -85],
                            [180, 85],
                            [-180, 85],
                            [-180, -85],
                        ]
                    ],
                },
                bbox=[-180, -85, 180, 85],
                properties={
                    "datetime": "2023-12-15T00:00:00Z",  # December midpoint
                    "platform": "SENTINEL-1",
                    "instruments": ["C-SAR"],
                    "product_type": "S1_BACKSCATTER",
                    "processing:level": "LEVEL3",
                    "mosaics:temporal_frequency": "monthly",
                    "mosaics:type": "dh",
                    "eo:bands": ["HH", "HV"],
                    "gsd": 20,
                    "proj:epsg": "EPSG:4326",
                    "file:format": "COG",
                    "mosaics:version": "v1.0",
                    "mosaics:terrain_correction": True,
                    "mosaics:polarizations": ["HH", "HV"],
                },
                assets={
                    "data": Mock(
                        href="https://catalogue.dataspace.copernicus.eu/download/Sentinel-1_DH_mosaic_2023_12_global_v1.0.tif",
                        type="image/tiff; application=geotiff; profile=cloud-optimized",
                        title="Sentinel-1 DH December 2023 Monthly Mosaic",
                        file_size=7890123456,
                        roles=["data"],
                    ),
                },
                collection="sentinel-1-global-mosaics",
                links=[],
            ),
        ],
        links=[],
        context={},
    )


@pytest.fixture
def mock_global_mosaics_product():
    """Mock CDSEProduct for GLOBAL-MOSAICS testing."""
    return CDSEProduct(
        id="Sentinel-2_mosaic_2023_Q3_global_v1.0",
        collection="sentinel-2-global-mosaics",
        title="Sentinel-2 Q3 2023 Global Cloudless Mosaic",
        description="Quarterly cloudless optical mosaic from Sentinel-2",
        geometry={
            "type": "Polygon",
            "coordinates": [
                [[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]
            ],
        },
        properties={},
        assets={},
        download_url="https://catalogue.dataspace.copernicus.eu/download/Sentinel-2_mosaic_2023_Q3_global_v1.0.tif",
        file_size=15678901234,
        checksum="mosaics123def456",
        processing_level="LEVEL3",
        platform="SENTINEL-2",
        instrument="MSI",
        product_type="S2_CLOUDLESS",
        sensing_time=datetime(2023, 9, 15),
    )


@pytest.fixture
def mock_collection_metadata():
    """Mock collection metadata for GLOBAL-MOSAICS testing."""
    mock_collection = Mock()
    mock_collection.id = "sentinel-2-global-mosaics"
    mock_collection.title = "Sentinel-2 Global Mosaics"
    mock_collection.description = (
        "Quarterly cloudless optical mosaics derived from Sentinel-2 "
        "multispectral imagery with global coverage"
    )
    mock_collection.extent = Mock()
    mock_collection.extent.to_dict = Mock(
        return_value={
            "spatial": {"bbox": [[-180, -90, 180, 90]]},  # Global extent
            "temporal": {
                "interval": [["2023-01-01T00:00:00Z", "2023-12-31T23:59:59Z"]]
            },
        }
    )
    mock_collection.license = "https://dataspace.copernicus.eu/terms-and-conditions"
    mock_collection.providers = [
        Mock(name="Copernicus Data Space Ecosystem", roles=["producer"])
    ]
    mock_collection.summaries = {
        "product_type": ["S2_CLOUDLESS"],
        "mosaics:temporal_frequency": ["quarterly"],
        "mosaics:type": ["cloudless"],
        "eo:bands": ["B02", "B03", "B04", "B08", "observations"],
        "gsd": [10],
    }
    mock_collection.item_count = 4
    return mock_collection
