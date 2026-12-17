"""Integration tests for OData search operations and filtering.

These tests focus on search functionality, filters, queries, pagination, and ordering.
They integrate with mocked CDSE API responses without requiring valid CDSE credentials.
"""

from datetime import datetime
from datetime import timedelta

import pytest

from cdse_download.models.odata import ODataFilter
from cdse_download.models.odata import ODataQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent

from tests.integration.common.odata_fixtures import auth_mock
from tests.integration.common.odata_fixtures import client
from tests.integration.common.odata_fixtures import create_large_product_list
from tests.integration.common.odata_fixtures import odata_mock
from tests.integration.common.odata_fixtures import setup_auth_mock
from tests.integration.common.odata_fixtures import setup_odata_search_mock


@pytest.mark.integration
class TestODataSearchOperations:
    """Integration tests for OData search operations and filtering."""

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
    async def test_large_result_handling(self, client, auth_mock, odata_mock):
        """Test handling of large result sets."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)

            # Create many mock products
            large_product_list = create_large_product_list(100)
            setup_odata_search_mock(odata_m, large_product_list)

            # Authenticate first
            await client.auth.authenticate()

            query = ODataQuery().with_top(100)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) == 100

    @pytest.mark.asyncio
    async def test_complex_combined_filters(self, client, auth_mock, odata_mock):
        """Test search with multiple combined filters."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Create complex filter combining spatial, temporal, and collection filters
            end_date = datetime.now()
            start_date = end_date - timedelta(days=7)
            temporal_extent = TemporalExtent(start=start_date, end=end_date)
            bbox = BoundingBox(west=0.0, south=50.0, east=5.0, north=55.0)

            filter_obj = (
                ODataFilter()
                .collection("sentinel-2-l2a")
                .product_type("L2A")
                .temporal(temporal_extent)
                .bbox(bbox)
                .online(True)
            )

            query = ODataQuery().with_filter(filter_obj).with_top(10)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 10

    @pytest.mark.asyncio
    async def test_search_with_skip_and_top(self, client, auth_mock, odata_mock):
        """Test search with both skip and top parameters."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Test skipping results and limiting
            query = ODataQuery().with_skip(5).with_top(3)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 3

    @pytest.mark.asyncio
    async def test_empty_search_results(self, client, auth_mock, odata_mock):
        """Test handling of empty search results."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            # Setup mock with empty product list
            setup_odata_search_mock(odata_m, products=[], count=0)

            # Authenticate first
            await client.auth.authenticate()

            query = ODataQuery().with_top(10)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) == 0
            assert hasattr(response, "products")

    @pytest.mark.asyncio
    async def test_search_ordering_variations(self, client, auth_mock, odata_mock):
        """Test different ordering variations."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Test ascending order
            query_asc = ODataQuery().with_orderby("ContentDate/Start asc").with_top(3)
            response_asc = await client.search_products(query_asc)
            assert response_asc is not None

            # Test descending order
            query_desc = ODataQuery().with_orderby("ContentDate/Start desc").with_top(3)
            response_desc = await client.search_products(query_desc)
            assert response_desc is not None

            # Test ordering by different field
            query_size = ODataQuery().with_orderby("ContentLength desc").with_top(3)
            response_size = await client.search_products(query_size)
            assert response_size is not None
