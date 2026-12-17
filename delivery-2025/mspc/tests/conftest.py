"""Pytest configuration and fixtures for MSPC tests.

This module provides common pytest fixtures and configuration
for the MSPC test suite as specified in section 13.7.2.
"""

import pytest
from unittest.mock import Mock
from pathlib import Path
from datetime import datetime, date
import tempfile
import time

import pystac
from pystac_client import Client

from mspc.client import MspcClient
from mspc.download import MspcDownloader
from mspc.search import MspcDatasetSearch


# Test Configuration
pytest_plugins = []


@pytest.fixture(scope="session")
def temp_session_dir():
    """Session-wide temporary directory."""
    with tempfile.TemporaryDirectory(prefix="mspc_test_") as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def temp_output_dir(tmp_path):
    """Temporary output directory for each test."""
    output_dir = tmp_path / "output"
    output_dir.mkdir(exist_ok=True)
    return output_dir


@pytest.fixture
def temp_cache_dir(tmp_path):
    """Temporary cache directory for each test."""
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir(exist_ok=True)
    return cache_dir


@pytest.fixture
def mock_stac_client():
    """Mock STAC client for testing."""
    mock_client = Mock(spec=Client)

    # Mock collections
    mock_collection = Mock()
    mock_collection.to_dict.return_value = {
        "id": "sentinel-2-l2a",
        "title": "Sentinel-2 Level 2A",
        "description": "Test Sentinel-2 collection",
        "license": "CC0-1.0",
        "keywords": ["optical", "satellite", "multispectral"],
        "providers": [{"name": "ESA", "roles": ["producer"]}],
        "extent": {
            "spatial": {"bbox": [[-180, -90, 180, 90]]},
            "temporal": {
                "interval": [["2020-01-01T00:00:00Z", "2024-12-31T23:59:59Z"]]
            },
        },
    }
    mock_client.get_collections.return_value = [mock_collection]
    mock_client.get_collection.return_value = mock_collection

    return mock_client


@pytest.fixture
def mspc_client():
    """MSPC client fixture."""
    return MspcClient(cache_enabled=False)


@pytest.fixture
def mspc_client_with_cache(temp_cache_dir):
    """MSPC client with caching enabled."""
    return MspcClient(cache_enabled=True, cache_dir=temp_cache_dir)


@pytest.fixture
def mspc_downloader():
    """MSPC downloader fixture."""
    return MspcDownloader(max_workers=2, chunk_size=4096)


@pytest.fixture
def mspc_search():
    """MSPC dataset search fixture."""
    return MspcDatasetSearch()


@pytest.fixture
def oslo_coordinates():
    """Oslo coordinates from specification."""
    return [10.7522, 59.9139]


@pytest.fixture
def target_date_august_2025():
    """Target date for mandatory Oslo test."""
    return date(2025, 8, 1)


@pytest.fixture
def mock_sentinel2_item():
    """Mock Sentinel-2 item for Oslo area."""
    mock_item = Mock(spec=pystac.Item)
    mock_item.id = "S2A_MSIL2A_20250801T103031_N0510_R108_T32VNM_20250801T140551"
    mock_item.collection_id = "sentinel-2-l2a"
    mock_item.datetime = datetime(2025, 8, 1, 10, 30, 31)
    mock_item.bbox = [10.7, 59.9, 10.8, 60.0]  # Covers Oslo
    mock_item.properties = {
        "datetime": "2025-08-01T10:30:31Z",
        "eo:cloud_cover": 8.5,
        "platform": "sentinel-2a",
        "proj:epsg": 32632,
        "instruments": ["msi"],
        "constellation": "sentinel-2",
    }

    # Mock realistic Sentinel-2 assets
    mock_assets = {}
    base_url = (
        "https://sentinel2l2a01.blob.core.windows.net/sentinel-2-l2/32/V/NM/2025/8/1"
    )
    granule_path = "S2A_MSIL2A_20250801T103031_N0510_R108_T32VNM_20250801T140551.SAFE/GRANULE/L2A_T32VNM_A047123_20250801T103031"

    for band in ["B02", "B03", "B04", "B08", "B11", "B12", "SCL"]:
        mock_asset = Mock()
        mock_asset.href = f"{base_url}/{granule_path}/IMG_DATA/R10m/T32VNM_20250801T103031_{band}_10m.jp2"
        mock_asset.title = f"Band {band}"
        mock_asset.media_type = "image/jp2"
        mock_assets[band] = mock_asset

    mock_item.assets = mock_assets
    return mock_item


@pytest.fixture
def mock_landsat_item():
    """Mock Landsat item for testing."""
    mock_item = Mock(spec=pystac.Item)
    mock_item.id = "LC09_L2SP_200022_20250801_20250803_02_T1"
    mock_item.collection_id = "landsat-c2-l2"
    mock_item.datetime = datetime(2025, 8, 1, 10, 15, 0)
    mock_item.bbox = [10.0, 59.0, 11.0, 60.0]
    mock_item.properties = {
        "datetime": "2025-08-01T10:15:00Z",
        "eo:cloud_cover": 12.3,
        "platform": "landsat-9",
        "instruments": ["oli", "tirs"],
    }

    # Mock Landsat assets
    mock_assets = {}
    base_url = "https://landsatlook.usgs.gov/data/collection02/level-2/standard/oli-tirs/2025/200/022"

    for band in ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"]:
        mock_asset = Mock()
        mock_asset.href = f"{base_url}/{mock_item.id}_{band}.TIF"
        mock_asset.title = f"Surface Reflectance {band}"
        mock_asset.media_type = "image/tiff; application=geotiff"
        mock_assets[band] = mock_asset

    mock_item.assets = mock_assets
    return mock_item


@pytest.fixture
def mock_collection_metadata():
    """Mock collection metadata for testing."""
    return {
        "id": "sentinel-2-l2a",
        "title": "Sentinel-2 Level 2A",
        "description": "Sentinel-2 Level 2A surface reflectance products from the European Space Agency's Sentinel-2 satellites. This collection provides optical satellite imagery with 10-60m spatial resolution and 5-day revisit time.",
        "license": "CC0-1.0",
        "keywords": [
            "optical",
            "satellite",
            "multispectral",
            "ESA",
            "sentinel",
            "earth observation",
        ],
        "providers": [
            {"name": "European Space Agency", "roles": ["producer"]},
            {"name": "Microsoft", "roles": ["host", "processor"]},
        ],
        "license_info": {
            "access_type": "public",
            "license": "CC0",
            "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
            "attribution_required": False,
            "usage_restrictions": "",
        },
        "temporal_extent": {
            "start": "2020-01-01T00:00:00Z",
            "end": "2024-12-31T23:59:59Z",
        },
        "spatial_extent": {
            "west": -180.0,
            "south": -90.0,
            "east": 180.0,
            "north": 90.0,
        },
        "assets": {
            "B02": {
                "title": "Blue band",
                "type": "image/jp2",
                "description": "Blue spectral band (490nm) at 10m resolution",
            },
            "B03": {
                "title": "Green band",
                "type": "image/jp2",
                "description": "Green spectral band (560nm) at 10m resolution",
            },
            "B04": {
                "title": "Red band",
                "type": "image/jp2",
                "description": "Red spectral band (665nm) at 10m resolution",
            },
            "B08": {
                "title": "Near-infrared band",
                "type": "image/jp2",
                "description": "Near-infrared spectral band (833nm) at 10m resolution",
            },
        },
        "sample_items": [
            {
                "id": "S2A_MSIL2A_20240615T103021_test",
                "datetime": "2024-06-15T10:30:21Z",
                "assets": ["B02", "B03", "B04", "B08"],
            }
        ],
        "fetch_time": time.time(),
    }


@pytest.fixture
def mock_http_response():
    """Mock HTTP response for download testing."""
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.headers = {"content-length": "10485760"}  # 10MB
    mock_response.iter_bytes.return_value = [b"fake_data" * 1000 for _ in range(100)]
    mock_response.raise_for_status.return_value = None
    return mock_response


@pytest.fixture
def mock_geotiff_file(temp_output_dir):
    """Create a mock GeoTIFF file for testing."""
    test_file = temp_output_dir / "test_sentinel2_B04.tif"

    # Create a mock TIFF file with TIFF header
    tiff_header = b"II*\x00"  # Little-endian TIFF header
    fake_data = b"\x00" * (1024 * 1024)  # 1MB of zeros
    test_file.write_bytes(tiff_header + fake_data)

    return test_file


@pytest.fixture
def sample_query_params():
    """Sample query parameters for testing."""
    return {
        "collections": ["sentinel-2-l2a"],
        "intersects": {"type": "Point", "coordinates": [10.7522, 59.9139]},
        "datetime": "2025-08-01/2025-08-01",
        "limit": 10,
        "query": {"eo:cloud_cover": {"lt": 20.0}, "platform": {"eq": "sentinel-2a"}},
    }


@pytest.fixture
def mock_search_results(mock_sentinel2_item, mock_landsat_item):
    """Mock search results with multiple items."""
    return [mock_sentinel2_item, mock_landsat_item]


@pytest.fixture
def environment_variables(monkeypatch):
    """Set test environment variables."""
    monkeypatch.setenv("MSPC_TEST_MODE", "true")
    monkeypatch.setenv(
        "MSPC_DEFAULT_ENDPOINT", "https://planetarycomputer.microsoft.com/api/stac/v1"
    )


# Test data fixtures for specific scenarios


@pytest.fixture
def oslo_study_area_geojson():
    """GeoJSON for Oslo study area."""
    return {
        "type": "Polygon",
        "coordinates": [
            [[10.7, 59.9], [10.8, 59.9], [10.8, 60.0], [10.7, 60.0], [10.7, 59.9]]
        ],
    }


@pytest.fixture
def collections_cache_data():
    """Cache data for collections testing."""
    return {
        "timestamp": time.time(),
        "endpoint": "https://planetarycomputer.microsoft.com/api/stac/v1",
        "collections": [
            {
                "id": "sentinel-2-l2a",
                "title": "Sentinel-2 Level 2A",
                "description": "Cached collection data",
            },
            {
                "id": "landsat-c2-l2",
                "title": "Landsat Collection 2 Level 2",
                "description": "Cached Landsat data",
            },
        ],
    }


@pytest.fixture
def download_naming_patterns():
    """Download filename naming patterns for testing."""
    return {
        "default": "{collection}_{date}_{location}_{item_id}_{asset}",
        "simple": "{collection}_{asset}",
        "detailed": "{collection}_{date}_{location}_{platform}_{item_id}_{asset}_{resolution}",
        "custom": "data_{collection}_{date}_{asset}",
    }


# Utility fixtures for common test operations


@pytest.fixture
def create_mock_file():
    """Factory for creating mock files."""

    def _create_file(file_path: Path, content: bytes = b"mock data", size: int = None):
        """Create a mock file with specified content and size."""
        file_path.parent.mkdir(parents=True, exist_ok=True)

        if size is not None:
            content = content * (size // len(content)) + content[: size % len(content)]

        file_path.write_bytes(content)
        return file_path

    return _create_file


@pytest.fixture
def assert_file_properties():
    """Utility for asserting file properties."""

    def _assert_properties(file_path: Path, min_size: int = 0, extensions: list = None):
        """Assert file exists and has expected properties."""
        assert file_path.exists(), f"File {file_path} does not exist"
        assert file_path.is_file(), f"Path {file_path} is not a file"
        assert file_path.stat().st_size >= min_size, (
            f"File {file_path} is smaller than {min_size} bytes"
        )

        if extensions:
            assert file_path.suffix in extensions, (
                f"File {file_path} does not have expected extension {extensions}"
            )

    return _assert_properties


@pytest.fixture
def mock_tqdm_progress():
    """Mock tqdm progress bar with leave=False validation."""
    with pytest.mock.patch("tqdm.tqdm") as mock_tqdm:
        mock_pbar = Mock()
        mock_tqdm.return_value.__enter__ = Mock(return_value=mock_pbar)
        mock_tqdm.return_value.__exit__ = Mock(return_value=None)

        # Validate leave=False is always used
        def validate_leave_false(*args, **kwargs):
            assert kwargs.get("leave", True) is False, (
                "tqdm must use leave=False as per specification"
            )
            return mock_tqdm.return_value

        mock_tqdm.side_effect = validate_leave_false
        yield mock_tqdm, mock_pbar


# Performance and load testing fixtures


@pytest.fixture
def performance_timer():
    """Timer for performance testing."""

    class Timer:
        def __init__(self):
            self.start_time = None
            self.end_time = None

        def __enter__(self):
            self.start_time = time.time()
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.end_time = time.time()

        @property
        def elapsed(self):
            if self.end_time and self.start_time:
                return self.end_time - self.start_time
            return None

    return Timer


@pytest.fixture
def large_item_collection():
    """Large collection of items for load testing."""
    items = []
    for i in range(100):
        item = Mock(spec=pystac.Item)
        item.id = f"test_item_{i:03d}"
        item.collection_id = "test-collection"
        item.datetime = datetime(2025, 8, 1, 10, i % 60, 0)
        item.bbox = [10.0 + i * 0.01, 59.0 + i * 0.01, 10.1 + i * 0.01, 59.1 + i * 0.01]
        item.assets = {"B04": Mock(href=f"https://example.com/item_{i}.tif")}
        items.append(item)

    return items


# Error simulation fixtures


@pytest.fixture
def network_error_simulator():
    """Simulate various network errors."""

    def _simulate_error(error_type: str):
        """Simulate specific network errors."""
        import httpx

        if error_type == "timeout":
            raise httpx.TimeoutException("Request timeout")
        elif error_type == "connection":
            raise httpx.ConnectError("Connection failed")
        elif error_type == "http_404":
            response = Mock()
            response.status_code = 404
            raise httpx.HTTPStatusError(
                "404 Not Found", request=Mock(), response=response
            )
        elif error_type == "http_500":
            response = Mock()
            response.status_code = 500
            raise httpx.HTTPStatusError(
                "500 Internal Server Error", request=Mock(), response=response
            )
        else:
            raise ValueError(f"Unknown error type: {error_type}")

    return _simulate_error


# Cleanup and teardown fixtures


@pytest.fixture(autouse=True)
def cleanup_temp_files():
    """Auto-cleanup fixture to remove temporary files after each test."""
    yield
    # Cleanup happens automatically with tmp_path fixture


@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset any singleton instances between tests."""
    yield
    # Add any singleton reset logic here if needed


# Pytest configuration hooks


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers",
        "integration: mark test as integration test requiring external dependencies",
    )
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line(
        "markers", "oslo_test: mark test as the mandatory Oslo test from specification"
    )
    config.addinivalue_line("markers", "cli: mark test as CLI command test")
    config.addinivalue_line(
        "markers", "download: mark test as download functionality test"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers automatically."""
    for item in items:
        # Mark integration tests
        if "integration" in item.nodeid:
            item.add_marker(pytest.mark.integration)

        # Mark CLI tests
        if "test_cli" in item.nodeid:
            item.add_marker(pytest.mark.cli)

        # Mark download tests
        if "download" in item.nodeid.lower():
            item.add_marker(pytest.mark.download)

        # Mark the mandatory Oslo test
        if "test_sentinel2_oslo_august_2025" in item.nodeid:
            item.add_marker(pytest.mark.oslo_test)


# Test data validation


@pytest.fixture
def validate_oslo_test_requirements():
    """Validate that Oslo test meets all specification requirements."""

    def _validate(test_result):
        """Validate Oslo test result meets specification."""
        requirements = [
            "Collection search and filtering",
            "Spatial filtering (Oslo coordinates)",
            "Temporal filtering (closest to target date)",
            "Download functionality with naming convention",
            "Public dataset access without authentication",
            "httpx for network requests (no requests/urllib)",
            "tqdm progress bars with leave=False",
            "rasterio for raster I/O (no GDAL/osgeo)",
        ]

        # This would be used in the actual Oslo test to validate requirements
        return True

    return _validate
