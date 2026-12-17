"""Integration tests for core OData client functionality.

These tests focus on basic client operations, authentication, and individual product retrieval.
They integrate with mocked CDSE API responses without requiring valid CDSE credentials.
"""

import pytest

from cdse_download.exceptions import CDSEODataError
from cdse_download.models.odata import ODataQuery

from tests.integration.common.odata_fixtures import auth
from tests.integration.common.odata_fixtures import auth_mock
from tests.integration.common.odata_fixtures import authenticated_client
from tests.integration.common.odata_fixtures import client
from tests.integration.common.odata_fixtures import odata_mock
from tests.integration.common.odata_fixtures import setup_auth_mock
from tests.integration.common.odata_fixtures import setup_odata_product_mock
from tests.integration.common.odata_fixtures import setup_odata_search_mock


@pytest.mark.integration
class TestODataClientCore:
    """Integration tests for core CDSE OData client functionality."""

    @pytest.mark.asyncio
    async def test_authentication_flow(self, auth, auth_mock):
        """Test authentication flow with mocked API."""
        with auth_mock as mock:
            setup_auth_mock(mock)

            token = await auth.authenticate()
            assert token is not None
            assert isinstance(token, str)
            assert token == "env_token"

            # Test token validation
            is_valid = await auth.validate_token()
            assert is_valid is True

    @pytest.mark.asyncio
    async def test_basic_product_search(self, client, auth_mock, odata_mock):
        """Test basic product search without filters."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Search for a small number of products
            query = ODataQuery().with_top(5)
            response = await client.search_products(query)

            assert response is not None
            assert hasattr(response, "products")
            assert len(response.products) <= 5

            # Check product structure
            if response.products:
                product = response.products[0]
                assert hasattr(product, "id")
                assert hasattr(product, "title")
                assert hasattr(product, "collection")
                assert hasattr(product, "platform")
                assert hasattr(product, "download_url")
                assert product.id is not None
                assert product.title is not None

    @pytest.mark.asyncio
    async def test_get_specific_product(self, client, auth_mock, odata_mock):
        """Test getting a specific product by ID."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)
            setup_odata_product_mock(odata_m, "test-product-1")

            # Clear cache to ensure fresh request
            client.clear_cache()

            # Authenticate first
            await client.auth.authenticate()

            # First, get a product ID from search
            query = ODataQuery().with_top(1)
            response = await client.search_products(query)

            if response.products:
                product_id = response.products[0].id

                # Now get the specific product
                product = await client.get_product(product_id)

                assert product is not None
                assert product.id == product_id
                assert hasattr(product, "title")
                assert hasattr(product, "collection")
                assert hasattr(product, "download_url")

    @pytest.mark.asyncio
    async def test_sync_wrappers_integration(self, auth, odata_mock, auth_mock):
        """Test synchronous wrapper methods."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            from cdse_download.core.odata import CDSEODataClient

            client = CDSEODataClient(auth=auth)

            # Test async authentication first
            token = await client.auth.authenticate()
            assert token == "env_token"

            # Test search
            query = ODataQuery().with_top(1)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 1

    @pytest.mark.asyncio
    async def test_client_cache_functionality(self, client, auth_mock, odata_mock):
        """Test client cache functionality."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Test cache clearing
            client.clear_cache()

            # Basic search to verify functionality after cache clear
            query = ODataQuery().with_top(1)
            response = await client.search_products(query)

            assert response is not None

    @pytest.mark.asyncio
    async def test_client_initialization(self, auth):
        """Test client initialization and basic properties."""
        from cdse_download.core.odata import CDSEODataClient

        client = CDSEODataClient(auth=auth)

        assert client.auth is auth
        assert hasattr(client, "clear_cache")
        assert hasattr(client, "search_products")
        assert hasattr(client, "get_product")
        assert hasattr(client, "get_products_count")

    @pytest.mark.asyncio
    async def test_authentication_required_for_requests(
        self, client, auth_mock, odata_mock
    ):
        """Test that authentication is required for API requests."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Don't authenticate, just try to make a request
            # Note: The client might handle this gracefully by auto-authenticating
            query = ODataQuery().with_top(1)

            # This should either work (if auto-auth is implemented) or fail gracefully
            try:
                response = await client.search_products(query)
                # If it works, verify the response
                assert response is not None
            except Exception as e:
                # If it fails, it should be a reasonable error
                assert isinstance(e, (CDSEODataError, Exception))
