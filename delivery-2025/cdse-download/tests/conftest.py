"""Pytest configuration and common fixtures for cdse_download tests."""

from datetime import datetime
from datetime import timedelta
import json
from pathlib import Path
import tempfile
from typing import Any
from unittest.mock import Mock

import httpx
import pytest
import pytest_asyncio
import respx

from cdse_download.auth import CDSEAuth
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSECollection
from cdse_download.models.types import CDSECredentials
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import CDSETokenInfo
from cdse_download.models.types import DownloadError
from cdse_download.models.types import DownloadInfo
from cdse_download.models.types import DownloadStats
from cdse_download.models.types import StorageConfig
from cdse_download.models.types import TemporalExtent

# Configure pytest-asyncio
pytest_asyncio.asyncio_mode = "auto"


@pytest.fixture
def sample_credentials() -> CDSECredentials:
    """Sample CDSE credentials for testing."""
    return CDSECredentials(
        username="test_user",
        password="test_password",
        client_id="test_client",
        client_secret="test_secret",
    )


@pytest.fixture
def sample_credentials_dict() -> dict[str, Any]:
    """Sample credentials as dictionary."""
    return {
        "username": "test_user",
        "password": "test_password",
        "client_id": "test_client",
        "client_secret": "test_secret",
    }


@pytest.fixture
def sample_token_info() -> CDSETokenInfo:
    """Sample token info for testing."""
    return CDSETokenInfo(
        access_token="test_access_token",
        token_type="Bearer",
        expires_in=3600,
        refresh_token="test_refresh_token",
        scope="read write",
        issued_at=datetime.now(),
    )


@pytest.fixture
def expired_token_info() -> CDSETokenInfo:
    """Expired token info for testing."""
    return CDSETokenInfo(
        access_token="expired_access_token",
        token_type="Bearer",
        expires_in=3600,
        refresh_token="expired_refresh_token",
        scope="read write",
        issued_at=datetime.now() - timedelta(hours=2),
    )


@pytest.fixture
def sample_bounding_box() -> BoundingBox:
    """Sample bounding box for testing."""
    return BoundingBox(west=-10.0, south=35.0, east=30.0, north=70.0, crs="EPSG:4326")


@pytest.fixture
def sample_temporal_extent() -> TemporalExtent:
    """Sample temporal extent for testing."""
    return TemporalExtent(start=datetime(2023, 1, 1), end=datetime(2023, 12, 31))


@pytest.fixture
def sample_asset() -> CDSEAsset:
    """Sample CDSE asset for testing."""
    return CDSEAsset(
        href="https://example.com/data.tif",
        title="Sample Data Asset",
        media_type="image/tiff",
        file_size=1024000,
        checksum="abc123def456",
        roles=["data", "overview"],
    )


@pytest.fixture
def sample_product() -> CDSEProduct:
    """Sample CDSE product for testing."""
    asset = CDSEAsset(
        href="https://example.com/data.tif",
        title="Sample Data Asset",
        media_type="image/tiff",
        file_size=1024000,
        checksum="abc123def456",
        roles=["data", "overview"],
    )

    return CDSEProduct(
        id="S2A_MSIL2A_20231101T000000_N0509_R000_T32TQM_20231101T000000",
        collection="sentinel-2-l2a",
        title="Sentinel-2 L2A Product",
        description="Sentinel-2 Level 2A product",
        geometry={
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
        },
        properties={
            "datetime": "2023-11-01T00:00:00Z",
            "platform": "sentinel-2a",
            "instrument": "msi",
            "processing_level": "L2A",
        },
        assets={"data": asset},
        download_url="https://example.com/download/product.zip",
        file_size=1024000,
        checksum="abc123def456",
        processing_level="L2A",
        platform="sentinel-2a",
        instrument="msi",
        product_type="L2A",
        sensing_time=datetime(2023, 11, 1),
    )


@pytest.fixture
def sample_collection() -> CDSECollection:
    """Sample CDSE collection for testing."""
    return CDSECollection(
        id="sentinel-2-l2a",
        title="Sentinel-2 Level 2A",
        description="Sentinel-2 Level 2A products",
        extent={
            "spatial": {"bbox": [[-180, -90, 180, 90]]},
            "temporal": {
                "interval": [["2015-06-23T00:00:00Z", "2023-12-31T23:59:59Z"]]
            },
        },
        license="proprietary",
        providers=[
            {"name": "ESA", "roles": ["producer"], "url": "https://sentinel.esa.int/"}
        ],
        summaries={"platform": ["sentinel-2a", "sentinel-2b"], "instrument": ["msi"]},
        item_count=1000000,
    )


@pytest.fixture
def sample_download_info() -> DownloadInfo:
    """Sample download info for testing."""
    return DownloadInfo(
        url="https://example.com/data.tif",
        filename="test_data.tif",
        file_size=1024000,
        checksum="abc123def456",
        checksum_algorithm="sha256",
        content_type="image/tiff",
    )


@pytest.fixture
def sample_storage_config() -> StorageConfig:
    """Sample storage configuration for testing."""
    return StorageConfig(
        base_path="/tmp/cdse_data",
        organize_by="collection",
        filename_pattern="{platform}_{instrument}_{product_type}_{sensing_date}_{processing_level}",
        create_subdirs=True,
        verify_checksums=True,
    )


@pytest.fixture
def sample_download_stats() -> DownloadStats:
    """Sample download statistics for testing."""
    return DownloadStats(
        session_id="test_session_123",
        total_products=10,
        completed_products=7,
        failed_products=1,
        total_bytes=10485760,
        downloaded_bytes=7340032,
        start_time=datetime.now() - timedelta(hours=1),
        end_time=None,
        average_speed=1048576.0,
        estimated_completion=datetime.now() + timedelta(minutes=30),
    )


@pytest.fixture
def sample_download_error() -> DownloadError:
    """Sample download error for testing."""
    return DownloadError(
        product_id="S2A_MSIL2A_20231101T000000_N0509_R000_T32TQM_20231101T000000",
        error_type="NetworkError",
        error_message="Connection timeout",
        timestamp=datetime.now(),
        retry_count=3,
    )


@pytest.fixture
def temp_config_dir() -> Path:
    """Temporary directory for configuration files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def temp_token_cache_dir() -> Path:
    """Temporary directory for token cache files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def sample_config_file(temp_config_dir: Path) -> Path:
    """Sample configuration file for testing."""
    config_path = temp_config_dir / "config.yml"
    config_content = """
auth:
  username: test_user
  password: test_password
  client_id: test_client
  client_secret: test_secret
  token_cache_dir: /tmp/cdse_tokens
"""
    config_path.write_text(config_content)
    return config_path


@pytest.fixture
def sample_netrc_file(temp_config_dir: Path) -> Path:
    """Sample .netrc file for testing."""
    netrc_path = temp_config_dir / ".netrc"
    netrc_content = """
machine dataspace.copernicus.eu
login test_user
password test_password
"""
    netrc_path.write_text(netrc_content)
    netrc_path.chmod(0o600)
    return netrc_path


@pytest.fixture
def mock_token_response() -> dict[str, Any]:
    """Mock token response from CDSE OAuth2 endpoint."""
    return {
        "access_token": "test_access_token",
        "token_type": "Bearer",
        "expires_in": 3600,
        "refresh_token": "test_refresh_token",
        "scope": "read write",
    }


@pytest.fixture
def mock_token_error_response() -> dict[str, Any]:
    """Mock error response from CDSE OAuth2 endpoint."""
    return {
        "error": "invalid_grant",
        "error_description": "Invalid username or password",
    }


@pytest.fixture
def mock_userinfo_response() -> dict[str, Any]:
    """Mock userinfo response from CDSE endpoint."""
    return {
        "sub": "test_user",
        "preferred_username": "test_user",
        "email": "test@example.com",
        "email_verified": True,
    }


@pytest.fixture
def mock_httpx_client():
    """Mock httpx client for testing."""
    return Mock(spec=httpx.AsyncClient)


@pytest.fixture
def auth_instance(temp_config_dir: Path) -> CDSEAuth:
    """CDSEAuth instance for testing."""
    return CDSEAuth(config_path=None)


@pytest.fixture
def auth_with_config(sample_config_file: Path) -> CDSEAuth:
    """CDSEAuth instance with configuration file."""
    return CDSEAuth(config_path=sample_config_file)


@pytest.fixture
def respx_mock():
    """Respx mock for HTTP requests."""
    with respx.mock(
        base_url="https://identity.dataspace.copernicus.eu", assert_all_called=False
    ) as mock:
        yield mock


@pytest.fixture
def mock_successful_auth(respx_mock, mock_token_response):
    """Mock successful authentication response."""
    respx_mock.post("/auth/realms/CDSE/protocol/openid-connect/token").mock(
        return_value=httpx.Response(200, json=mock_token_response)
    )
    return mock_token_response


@pytest.fixture
def mock_failed_auth(respx_mock, mock_token_error_response):
    """Mock failed authentication response."""
    respx_mock.post("/auth/realms/CDSE/protocol/openid-connect/token").mock(
        return_value=httpx.Response(401, json=mock_token_error_response)
    )
    return mock_token_error_response


@pytest.fixture
def mock_userinfo_success(respx_mock, mock_userinfo_response):
    """Mock successful userinfo response."""
    respx_mock.get("/auth/realms/CDSE/protocol/openid-connect/userinfo").mock(
        return_value=httpx.Response(200, json=mock_userinfo_response)
    )
    return mock_userinfo_response


@pytest.fixture
def mock_userinfo_failed(respx_mock):
    """Mock failed userinfo response."""
    respx_mock.get("/auth/realms/CDSE/protocol/openid-connect/userinfo").mock(
        return_value=httpx.Response(401, json={"error": "invalid_token"})
    )


@pytest.fixture
def mock_network_error(respx_mock):
    """Mock network error for testing."""
    respx_mock.post("/auth/realms/CDSE/protocol/openid-connect/token").mock(
        side_effect=httpx.ConnectError("Connection failed")
    )


@pytest.fixture
def api_responses_dir() -> Path:
    """Directory containing API response fixtures."""
    return Path(__file__).parent / "fixtures" / "api_responses"


@pytest.fixture
def load_api_response(api_responses_dir: Path):
    """Helper function to load API response fixtures."""

    def _load_response(filename: str) -> dict[str, Any]:
        response_file = api_responses_dir / filename
        if response_file.exists():
            with open(response_file) as f:
                return json.load(f)
        return {}

    return _load_response


# Import CCM fixtures to make them available
# This makes the fixtures available to all tests in the project
from tests.fixtures.ccm_fixtures import (
    oslo_pleiades_bbox,
    oslo_pleiades_footprint,
    oslo_pleiades_metadata,
    oslo_pleiades_odata_response,
    oslo_pleiades_stac_item,
    oslo_pleiades_product,
    oslo_pleiades_download_mock,
    ccm_optical_collection_info,
    pleiades_neo_platform_info,
    ccm_test_scenarios,
)

# Test markers
pytest.mark.unit = pytest.mark.unit
pytest.mark.integration = pytest.mark.integration
pytest.mark.async_test = pytest.mark.asyncio
pytest.mark.auth = pytest.mark.auth
pytest.mark.network = pytest.mark.network
pytest.mark.ccm = pytest.mark.ccm  # Add CCM marker
