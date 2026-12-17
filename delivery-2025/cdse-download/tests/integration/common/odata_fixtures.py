"""Common fixtures and setup methods for OData integration tests."""

import os
from unittest.mock import patch

import httpx
import pytest
import respx

from cdse_download.auth import CDSEAuth
from cdse_download.core.odata import CDSEODataClient


# Configure pytest markers
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "integration: mark test as integration test")


@pytest.fixture(scope="class")
def auth_mock():
    """Create context manager for auth mocking."""
    return respx.mock(
        base_url="https://identity.dataspace.copernicus.eu",
        assert_all_called=False,
    )


@pytest.fixture(scope="class")
def odata_mock():
    """Create context manager for OData API mocking."""
    return respx.mock(
        base_url="https://catalogue.dataspace.copernicus.eu",
        assert_all_called=False,
    )


@pytest.fixture(scope="class")
def auth():
    """Create authenticated CDSE auth instance with environment variables."""
    with patch.dict(
        os.environ,
        {
            "CDSE_USERNAME": "test_user",
            "CDSE_PASSWORD": "test_pass",
        },
    ):
        auth = CDSEAuth()
        # Clear any cached tokens
        auth._token_info = None
        auth._token_cache = {}
        # Clear cache files for test users
        auth._clear_token_cache("user_test_user")
        auth._clear_token_cache("client_test_client")
        return auth


@pytest.fixture(scope="class")
def client(auth):
    """Create OData client with authentication."""
    return CDSEODataClient(auth=auth)


def setup_auth_mock(mock):
    """Setup authentication mock responses."""
    mock.post("/auth/realms/CDSE/protocol/openid-connect/token").mock(
        return_value=httpx.Response(
            200,
            json={
                "access_token": "test_token_123",
                "token_type": "Bearer",
                "expires_in": 3600,
                "refresh_token": "refresh_123",
            },
        )
    )

    # Mock token validation endpoint
    mock.get("/auth/realms/CDSE/protocol/openid-connect/userinfo").mock(
        return_value=httpx.Response(
            200,
            json={
                "sub": "test_user_id",
                "preferred_username": "test_user",
                "email": "test_user@example.com",
            },
        )
    )


def setup_odata_search_mock(mock, products=None, count=None):
    """Setup OData search mock responses."""
    if products is None:
        products = [
            {
                "Id": "test-product-1",
                "Name": "S2A_MSIL1C_20231201T100000_N0509_R122_T31TCJ_20231201T120000",
                "Collection": {"Name": "SENTINEL-2"},
                "Attributes": [
                    {"Name": "productType", "Value": "L1C"},
                    {"Name": "platformName", "Value": "SENTINEL-2"},
                    {"Name": "cloudCoveragePercentage", "Value": "15.5"},
                ],
                "ContentDate": {
                    "Start": "2023-12-01T10:00:00.000Z",
                    "End": "2023-12-01T10:00:00.000Z",
                },
                "ContentLength": 987654321,
                "Checksum": [{"Value": "abc123def456", "Algorithm": "MD5"}],
                "Online": True,
                "EvictionDate": "9999-12-31T23:59:59.999Z",
            }
        ]

    # Set default count if not provided
    if count is None:
        count = len(products)

    # Define a custom response handler
    def response_handler(request):
        # Check if this is a single product request (contains Product(id))
        if "/Products(" in str(request.url):
            # Return single product data
            if products:
                return httpx.Response(200, json=products[0])
            return httpx.Response(404, json={"error": "Product not found"})

        # Check if this is a count-only request (contains $top=0&$count=true)
        query_string = str(request.url.query)
        if "$top=0" in query_string and "$count=true" in query_string:
            # Return just the count wrapped in JSON
            return httpx.Response(200, json={"@odata.count": count})
        # Return full product data
        response_data = {
            "@odata.context": "https://catalogue.dataspace.copernicus.eu/odata/v1/$metadata#Products",
            "@odata.count": count,
            "value": products,
        }
        return httpx.Response(200, json=response_data)

    # Match any GET request to Products endpoint
    mock.get(path__regex=r"/odata/v1/Products.*").mock(side_effect=response_handler)


def setup_odata_product_mock(mock, product_id="test-product-1"):
    """Setup OData single product mock responses."""
    product_data = {
        "Id": product_id,
        "Name": "S2A_MSIL1C_20231201T100000_N0509_R122_T31TCJ_20231201T120000",
        "Collection": {"Name": "SENTINEL-2"},
        "Attributes": [
            {"Name": "productType", "Value": "L1C"},
            {"Name": "platformName", "Value": "SENTINEL-2"},
        ],
        "ContentDate": {
            "Start": "2023-12-01T10:00:00.000Z",
            "End": "2023-12-01T10:00:00.000Z",
        },
        "ContentLength": 987654321,
        "Checksum": [{"Value": "abc123def456", "Algorithm": "MD5"}],
        "Online": True,
    }

    mock.get(f"/odata/v1/Products('{product_id}')").mock(
        return_value=httpx.Response(200, json=product_data)
    )


@pytest.fixture(scope="class")
def authenticated_client():
    """Create pre-authenticated OData client."""
    with patch.dict(
        os.environ,
        {
            "CDSE_USERNAME": "test_user",
            "CDSE_PASSWORD": "test_pass",
        },
    ):
        auth = CDSEAuth()
        # Clear any cached tokens
        auth._token_info = None
        auth._token_cache = {}
        # Clear cache files for test users
        auth._clear_token_cache("user_test_user")
        auth._clear_token_cache("client_test_client")
        return CDSEODataClient(auth=auth)


def setup_sentinel2_mock(mock):
    """Setup Sentinel-2 search mock responses."""
    products = [
        {
            "Id": "s2-product-1",
            "Name": "S2A_MSIL2A_20231201T100000_N0509_R122_T31TCJ_20231201T120000",
            "Collection": {"Name": "SENTINEL-2"},
            "Attributes": [
                {"Name": "productType", "Value": "L2A"},
                {"Name": "platformName", "Value": "SENTINEL-2A"},
                {"Name": "cloudCoveragePercentage", "Value": "5.2"},
            ],
            "ContentDate": {
                "Start": "2023-12-01T10:00:00.000Z",
                "End": "2023-12-01T10:00:00.000Z",
            },
            "ContentLength": 1234567890,
            "Online": True,
        }
    ]

    response_data = {
        "@odata.context": "https://catalogue.dataspace.copernicus.eu/odata/v1/$metadata#Products",
        "@odata.count": len(products),
        "value": products,
    }

    # Match any GET request to Products endpoint
    mock.get(path__regex=r"/odata/v1/Products.*").mock(
        return_value=httpx.Response(200, json=response_data)
    )


def setup_error_mock(
    mock, error_code=400, error_message="Invalid query", url_pattern=None
):
    """Setup mock responses for error scenarios."""
    if url_pattern is None:
        url_pattern = r"/odata/v1/Products.*%24top%3D999999.*"

    mock.get(path__regex=url_pattern).mock(
        return_value=httpx.Response(error_code, json={"error": error_message})
    )


def setup_count_response_mock(mock, count=42):
    """Setup mock for count-only responses."""

    def count_response_handler(request):
        query_string = str(request.url.query)
        if "%24top=0" in query_string and "%24count=true" in query_string:
            return httpx.Response(200, json={"@odata.count": count})
        # Fallback for other requests
        return httpx.Response(200, json={"@odata.count": 0, "value": []})

    mock.get(path__regex=r"/odata/v1/Products.*").mock(
        side_effect=count_response_handler
    )


def create_large_product_list(num_products=100):
    """Create a large list of mock products for testing."""
    large_product_list = []
    for i in range(num_products):
        large_product_list.append(
            {
                "Id": f"test-product-{i}",
                "Name": f"S2A_MSIL1C_2023120{i % 10}T100000_N0509_R122_T31TCJ_20231201T120000",
                "Collection": {"Name": "SENTINEL-2"},
                "Attributes": [
                    {"Name": "productType", "Value": "L1C"},
                    {"Name": "platformName", "Value": "SENTINEL-2"},
                ],
                "ContentDate": {
                    "Start": "2023-12-01T10:00:00.000Z",
                    "End": "2023-12-01T10:00:00.000Z",
                },
                "ContentLength": 987654321,
                "Online": True,
            }
        )
    return large_product_list
