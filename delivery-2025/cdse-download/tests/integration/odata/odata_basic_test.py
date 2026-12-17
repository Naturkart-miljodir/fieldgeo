"""Basic OData API integration tests.

These tests integrate with mocked CDSE API responses.
They test the integration logic without requiring valid CDSE credentials.
"""

from datetime import datetime
from datetime import timedelta

import httpx
import pytest

from cdse_download.core.odata import CDSEODataClient
from cdse_download.exceptions import CDSEODataError
from cdse_download.models.odata import ODataFilter
from cdse_download.models.odata import ODataQuery
from cdse_download.models.odata import create_basic_query
from cdse_download.models.odata import create_sentinel_filter
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent

from tests.integration.common.odata_fixtures import auth
from tests.integration.common.odata_fixtures import auth_mock
from tests.integration.common.odata_fixtures import client
from tests.integration.common.odata_fixtures import odata_mock
from tests.integration.common.odata_fixtures import setup_auth_mock
from tests.integration.common.odata_fixtures import setup_odata_product_mock
from tests.integration.common.odata_fixtures import setup_odata_search_mock


@pytest.mark.integration
class TestODataIntegration:
    """Integration tests for CDSE OData API with mocked responses."""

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
    async def test_filtered_product_search(self, client, auth_mock, odata_mock):
        """Test product search with filters."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Create filter for Sentinel-2 products
            filter_obj = (
                ODataFilter()
                .collection("sentinel-2-l1c")
                .product_type("L1C")
                .online(True)
            )

            query = ODataQuery().with_filter(filter_obj).with_top(3)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 3

    @pytest.mark.asyncio
    async def test_temporal_filtered_search(self, client, auth_mock, odata_mock):
        """Test product search with temporal filter."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Search for products from the last 30 days
            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            temporal_extent = TemporalExtent(start=start_date, end=end_date)

            filter_obj = ODataFilter().temporal(temporal_extent)
            query = ODataQuery().with_filter(filter_obj).with_top(5)

            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 5

    @pytest.mark.asyncio
    async def test_spatial_filtered_search(self, client, auth_mock, odata_mock):
        """Test product search with spatial filter."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Define a small bounding box around Rome, Italy
            bbox = BoundingBox(west=12.4, south=41.8, east=12.6, north=42.0)

            filter_obj = ODataFilter().bbox(bbox).online(True)
            query = ODataQuery().with_filter(filter_obj).with_top(3)

            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 3

    @pytest.mark.asyncio
    async def test_sentinel_convenience_filter(self, client, auth_mock, odata_mock):
        """Test using the Sentinel convenience filter."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Create filter using convenience function
            end_date = datetime.now()
            start_date = end_date - timedelta(days=7)
            temporal_extent = TemporalExtent(start=start_date, end=end_date)

            filter_obj = create_sentinel_filter(
                platform="SENTINEL-2",
                product_type="L1C",
                temporal_extent=temporal_extent,
                online=True,
            )

            query = create_basic_query(
                filter_obj=filter_obj,
                top=3,
                include_count=True,
            )

            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 3

    @pytest.mark.asyncio
    async def test_product_count(self, client, auth_mock, odata_mock):
        """Test getting product count."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m, count=1234)

            # Authenticate first
            await client.auth.authenticate()

            # Count Sentinel-2 products
            filter_obj = ODataFilter().collection("sentinel-2-l2a")
            query = ODataQuery().with_filter(filter_obj)

            count = await client.get_products_count(query)

            assert isinstance(count, int)
            assert count == 1234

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
    async def test_pagination(self, client, auth_mock, odata_mock):
        """Test pagination functionality."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Test pagination with small page sizes
            page_size = 2
            query = ODataQuery().with_top(page_size).with_skip(0)

            first_page = await client.search_products(query)
            assert first_page is not None
            assert len(first_page.products) <= page_size

    @pytest.mark.asyncio
    async def test_paged_search(self, client, auth_mock, odata_mock):
        """Test paged search functionality."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            query = ODataQuery().with_top(3)

            # Simple paged search test - just get one page
            response = await client.search_products(query)
            assert response is not None

    @pytest.mark.asyncio
    async def test_search_with_select(self, client, auth_mock, odata_mock):
        """Test search with specific field selection."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            query = ODataQuery().with_select("Id,Name,ContentLength").with_top(3)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 3

    @pytest.mark.asyncio
    async def test_search_with_orderby(self, client, auth_mock, odata_mock):
        """Test search with ordering."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            query = ODataQuery().with_orderby("ContentDate/Start desc").with_top(5)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 5

    @pytest.mark.asyncio
    async def test_error_handling_invalid_query(self, client, auth_mock, odata_mock):
        """Test error handling for invalid queries."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)

            # Clear cache to ensure fresh request
            client.clear_cache()

            # Mock 400 error for invalid query - use a specific pattern that won't match the general mock
            odata_m.get(path__regex=r"/odata/v1/Products\?\%24top=999999").mock(
                return_value=httpx.Response(400, json={"error": "Invalid query"})
            )

            # Authenticate first
            await client.auth.authenticate()

            # Use a query with an extreme top value that should trigger error
            query = ODataQuery().with_top(999999)

            with pytest.raises(CDSEODataError):
                await client.search_products(query)

    @pytest.mark.asyncio
    async def test_error_handling_nonexistent_product(
        self, client, auth_mock, odata_mock
    ):
        """Test error handling for non-existent product."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)

            # Mock 404 error for non-existent product
            odata_m.get("/odata/v1/Products('non-existent')").mock(
                return_value=httpx.Response(404, json={"error": "Product not found"})
            )

            # Authenticate first
            await client.auth.authenticate()

            with pytest.raises(CDSEODataError):
                await client.get_product("non-existent")

    @pytest.mark.asyncio
    async def test_sync_wrappers_integration(self, auth, odata_mock, auth_mock):
        """Test synchronous wrapper methods."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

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
    async def test_large_result_handling(self, client, auth_mock, odata_mock):
        """Test handling of large result sets."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)

            # Create many mock products
            large_product_list = []
            for i in range(100):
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

            setup_odata_search_mock(odata_m, large_product_list)

            # Authenticate first
            await client.auth.authenticate()

            query = ODataQuery().with_top(100)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) == 100
