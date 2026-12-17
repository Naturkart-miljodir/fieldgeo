"""
Pytest configuration and fixtures for CLMS download tests.
"""

import pytest
import tempfile
import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch
import geopandas as gpd
from shapely.geometry import box

from clms_download.clms import CLMSClient, CLMSAuth
from clms_download.wekeo import WEKEOAuth, WEKEOClient
from clms_download.download import CLMSDownloader


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def mock_clms_auth(temp_dir):
    """Create a mock CLMS auth instance with test config."""
    config_path = temp_dir / "clms_config.yml"
    auth = CLMSAuth(config_path=config_path)
    return auth


@pytest.fixture
def configured_clms_auth(temp_dir):
    """Create a configured CLMS auth instance."""
    config_path = temp_dir / "clms_config.yml"
    auth = CLMSAuth(config_path=config_path)
    auth.save_config(
        client_id="test_client_id",
        private_key="test_private_key",
        token_endpoint="https://land.copernicus.eu/@@oauth2-token",
    )
    return auth


@pytest.fixture
def mock_wekeo_auth(temp_dir):
    """Create a mock WEKEO auth instance with test config."""
    config_path = temp_dir / "wekeo_config.yml"
    auth = WEKEOAuth(config_path=config_path)
    return auth


@pytest.fixture
def configured_wekeo_auth(temp_dir):
    """Create a configured WEKEO auth instance."""
    config_path = temp_dir / "wekeo_config.yml"
    auth = WEKEOAuth(config_path=config_path)
    auth.save_config(
        username="test_user",
        password="test_password",
        base_url="https://gateway.prod.wekeo2.eu",
    )
    return auth


@pytest.fixture
def mock_clms_client():
    """Create a mock CLMS client with mocked HTTP client."""
    with patch(
        "clms_download.clms.CLMSClient.__init__", return_value=None
    ) as mock_init:
        client = CLMSClient.__new__(CLMSClient)
        client.base_url = "https://land.copernicus.eu"
        client.auth = MagicMock()
        client.auth.is_configured.return_value = False
        client.client = MagicMock()
        client.wekeo_client = MagicMock()
        yield client


@pytest.fixture
def mock_wekeo_client():
    """Create a mock WEKEO client with mocked HTTP client."""
    with patch(
        "clms_download.wekeo_auth.WEKEOClient.__init__", return_value=None
    ) as mock_init:
        client = WEKEOClient.__new__(WEKEOClient)
        client.base_url = "https://gateway.prod.wekeo2.eu"
        client.auth = MagicMock()
        client.auth.is_configured.return_value = False
        client.client = MagicMock()
        yield client


@pytest.fixture
def mock_downloader():
    """Create a mock downloader instance."""
    downloader = CLMSDownloader()
    downloader.session_stats = {
        "total_files": 0,
        "downloaded_files": 0,
        "failed_files": 0,
        "total_bytes": 0,
        "start_time": None,
    }
    return downloader


@pytest.fixture
def sample_geopackage(temp_dir):
    """Create a sample geopackage for testing."""
    geopackage_path = temp_dir / "sample.gpkg"

    # Create sample data
    test_data = {
        "dataset_uid": ["test-dataset-1", "test-dataset-2", "test-dataset-3"],
        "filename": ["file1.tif", "file2.tif", "file3.tif"],
        "download_url": [
            "https://example.com/file1.tif",
            "https://example.com/file2.tif",
            "wekeo://dataset_3",
        ],
        "file_size": [1000, 2000, 3000],
        "checksum": ["sha256:abc123", "sha256:def456", "sha256:ghi789"],
        "wekeo_choices": ["", "", '{"datasetId": "EO:CLMS:DAT:TEST"}'],
        "download_method": ["direct", "direct", "wekeo"],
        "geometry": [box(0, 0, 1, 1), box(1, 1, 2, 2), box(2, 2, 3, 3)],
    }

    gdf = gpd.GeoDataFrame(test_data, crs="EPSG:4326")
    gdf.to_file(geopackage_path, driver="GPKG", layer="clms_downloads")

    return geopackage_path


@pytest.fixture
def sample_datasets():
    """Create sample dataset data for testing."""
    return [
        {
            "uid": "test-dataset-1",
            "title": "Test Dataset 1",
            "description": "First test dataset",
            "formats": ["GeoTIFF"],
            "download_info": [
                {
                    "id": "test-1",
                    "prepackaged": True,
                    "file_size": "1000",
                }
            ],
            "is_prepackaged": True,
            "download_method": "direct",
            "web_url": "https://example.com/dataset1",
            "streaming_services": {},
            "streaming_capabilities": {},
            "total_size_mb": 1000,
        },
        {
            "uid": "test-dataset-2",
            "title": "Test Dataset 2",
            "description": "Second test dataset",
            "formats": ["NetCDF"],
            "download_info": [
                {
                    "id": "test-2",
                    "prepackaged": False,
                    "file_size": "2000",
                }
            ],
            "is_prepackaged": False,
            "download_method": "wekeo",
            "web_url": "https://example.com/dataset2",
            "streaming_services": {
                "wms": "https://example.com/wms",
                "wmts": "https://example.com/wmts",
            },
            "streaming_capabilities": {
                "wms": {
                    "status": "success",
                    "info": "WMS v1.3.0, 5 layers",
                    "error": "",
                },
                "wmts": {
                    "status": "success",
                    "info": "WMTS v1.0.0, 5 layers",
                    "error": "",
                },
            },
            "total_size_mb": 2000,
        },
    ]


@pytest.fixture
def sample_features():
    """Create sample feature data for testing."""
    return [
        {
            "dataset_uid": "test-dataset",
            "year": "2020",
            "filename": "test_2020.tif",
            "download_url": "https://example.com/test_2020.tif",
            "file_size": 1024 * 1024,  # 1MB
            "checksum": "sha256:abc123",
            "temporal_extent": "2020-01-01/2020-12-31",
            "spatial_resolution": "10m",
            "projection": "EPSG:3035",
            "web_url": "https://example.com/dataset",
            "streaming_services": {},
            "streaming_capabilities": {},
            "geometry": box(5.0, 58.0, 10.0, 62.0),
            "country": "NO",
            "format": "GeoTIFF",
        },
        {
            "dataset_uid": "test-dataset",
            "year": "2021",
            "filename": "test_2021.tif",
            "download_url": "https://example.com/test_2021.tif",
            "file_size": 2 * 1024 * 1024,  # 2MB
            "checksum": "sha256:def456",
            "temporal_extent": "2021-01-01/2021-12-31",
            "spatial_resolution": "10m",
            "projection": "EPSG:3035",
            "web_url": "https://example.com/dataset",
            "streaming_services": {},
            "streaming_capabilities": {},
            "geometry": box(5.0, 58.0, 10.0, 62.0),
            "country": "NO",
            "format": "GeoTIFF",
        },
    ]


@pytest.fixture
def mock_httpx_response():
    """Create a mock httpx response."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {
        "content-type": "application/json",
        "content-length": "1000",
    }
    mock_response.json.return_value = {"result": "success"}
    mock_response.raise_for_status = MagicMock()
    return mock_response


@pytest.fixture
def mock_async_httpx_response():
    """Create a mock async httpx response."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {
        "content-type": "application/json",
        "content-length": "1000",
    }
    mock_response.json.return_value = {"result": "success"}
    mock_response.raise_for_status = MagicMock()

    # Mock async iteration
    async def mock_aiter_bytes(chunk_size=8192):
        yield b"test_chunk_1"
        yield b"test_chunk_2"

    mock_response.aiter_bytes = mock_aiter_bytes
    return mock_response


@pytest.fixture
def mock_wms_service():
    """Create a mock WMS service."""
    mock_wms = MagicMock()
    mock_wms.contents = {
        "layer1": {"title": "Layer 1"},
        "layer2": {"title": "Layer 2"},
        "layer3": {"title": "Layer 3"},
    }
    mock_wms.version = "1.3.0"
    return mock_wms


@pytest.fixture
def mock_wmts_service():
    """Create a mock WMTS service."""
    mock_wmts = MagicMock()
    mock_wmts.contents = {
        "layer1": {"title": "Layer 1"},
        "layer2": {"title": "Layer 2"},
    }
    mock_wmts.version = "1.0.0"
    return mock_wmts


@pytest.fixture
def mock_wfs_service():
    """Create a mock WFS service."""
    mock_wfs = MagicMock()
    mock_wfs.contents = {"feature1": {"title": "Feature 1"}}
    mock_wfs.version = "2.0.0"
    return mock_wfs


@pytest.fixture(scope="function")
def event_loop():
    """Create an event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# Pytest configuration
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line("markers", "integration: mark test as integration test")
    config.addinivalue_line("markers", "network: mark test as requiring network access")


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers."""
    for item in items:
        # Add slow marker to tests that might be slow
        if "test_download" in item.nodeid or "test_streaming" in item.nodeid:
            item.add_marker(pytest.mark.slow)

        # Add integration marker to tests that test multiple components
        if "test_cli" in item.nodeid or "test_error_handling" in item.nodeid:
            item.add_marker(pytest.mark.integration)

        # Add network marker to tests that might make network calls
        if "test_wekeo" in item.nodeid or "test_streaming" in item.nodeid:
            item.add_marker(pytest.mark.network)


# Custom assertion helpers
def assert_valid_dataset(dataset):
    """Assert that a dataset has the expected structure."""
    required_fields = [
        "uid",
        "title",
        "description",
        "formats",
        "download_info",
        "is_prepackaged",
        "download_method",
        "web_url",
        "streaming_services",
        "streaming_capabilities",
        "total_size_mb",
    ]

    for field in required_fields:
        assert field in dataset, f"Dataset missing required field: {field}"

    assert isinstance(dataset["formats"], list)
    assert isinstance(dataset["download_info"], list)
    assert isinstance(dataset["streaming_services"], dict)
    assert isinstance(dataset["streaming_capabilities"], dict)
    assert isinstance(dataset["total_size_mb"], (int, float))


def assert_valid_feature(feature):
    """Assert that a feature has the expected structure."""
    required_fields = [
        "dataset_uid",
        "filename",
        "download_url",
        "file_size",
        "geometry",
        "format",
    ]

    for field in required_fields:
        assert field in feature, f"Feature missing required field: {field}"

    assert isinstance(feature["file_size"], (int, float))
    assert feature["geometry"] is not None
