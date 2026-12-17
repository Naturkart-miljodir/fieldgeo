"""Integration tests for OData model validation and data structures.

These tests focus on model validation, response parsing, convenience functions, and real-world scenarios.
They integrate with mocked CDSE API responses without requiring valid CDSE credentials.
"""

from datetime import datetime
from datetime import timedelta

import pytest

from cdse_download.models.odata import ODataFilter
from cdse_download.models.odata import ODataQuery
from cdse_download.models.odata import create_basic_query
from cdse_download.models.odata import create_sentinel_filter
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent

from tests.integration.common.odata_fixtures import auth_mock
from tests.integration.common.odata_fixtures import authenticated_client
from tests.integration.common.odata_fixtures import client
from tests.integration.common.odata_fixtures import odata_mock
from tests.integration.common.odata_fixtures import setup_auth_mock
from tests.integration.common.odata_fixtures import setup_count_response_mock
from tests.integration.common.odata_fixtures import setup_odata_search_mock
from tests.integration.common.odata_fixtures import setup_sentinel2_mock


@pytest.mark.integration
class TestODataModelsAndConvenience:
    """Integration tests for OData models and convenience functions."""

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
    async def test_basic_query_creation(self, client, auth_mock, odata_mock):
        """Test basic query creation convenience function."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Test basic query creation without filter
            query = create_basic_query(top=5, skip=2, include_count=True)
            response = await client.search_products(query)

            assert response is not None
            assert len(response.products) <= 5

            # Test basic query with filter
            filter_obj = ODataFilter().online(True)
            query_with_filter = create_basic_query(
                filter_obj=filter_obj, top=3
            ).with_orderby("ContentDate/Start desc")
            response_with_filter = await client.search_products(query_with_filter)

            assert response_with_filter is not None
            assert len(response_with_filter.products) <= 3

    @pytest.mark.asyncio
    async def test_product_model_attributes(self, client, auth_mock, odata_mock):
        """Test product model attributes and structure."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            query = ODataQuery().with_top(1)
            response = await client.search_products(query)

            assert response is not None
            if response.products:
                product = response.products[0]

                # Test required attributes
                assert hasattr(product, "id")
                assert hasattr(product, "title")
                assert hasattr(product, "collection")
                assert hasattr(product, "platform")
                assert hasattr(product, "download_url")

                # Test attribute types
                assert isinstance(product.id, str)
                assert isinstance(product.title, str)
                assert product.id is not None
                assert product.title is not None

                # Test optional attributes that should exist
                assert hasattr(product, "product_type")
                assert hasattr(product, "file_size")
                assert hasattr(product, "checksum")
                # Note: 'online' attribute may not be directly available on the product model

    @pytest.mark.asyncio
    async def test_temporal_extent_model(self, client, auth_mock, odata_mock):
        """Test temporal extent model functionality."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Test temporal extent creation and usage
            start_date = datetime(2023, 12, 1)
            end_date = datetime(2023, 12, 31)
            temporal_extent = TemporalExtent(start=start_date, end=end_date)

            assert temporal_extent.start == start_date
            assert temporal_extent.end == end_date

            # Test with filter
            filter_obj = ODataFilter().temporal(temporal_extent)
            query = ODataQuery().with_filter(filter_obj).with_top(1)
            response = await client.search_products(query)

            assert response is not None

    @pytest.mark.asyncio
    async def test_bounding_box_model(self, client, auth_mock, odata_mock):
        """Test bounding box model functionality."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Test bounding box creation and usage
            bbox = BoundingBox(west=1.0, south=45.0, east=5.0, north=50.0)

            assert bbox.west == 1.0
            assert bbox.south == 45.0
            assert bbox.east == 5.0
            assert bbox.north == 50.0

            # Test with filter
            filter_obj = ODataFilter().bbox(bbox)
            query = ODataQuery().with_filter(filter_obj).with_top(1)
            response = await client.search_products(query)

            assert response is not None

    @pytest.mark.asyncio
    async def test_filter_chaining(self, client, auth_mock, odata_mock):
        """Test filter chaining functionality."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Test method chaining
            filter_obj = (
                ODataFilter()
                .collection("sentinel-2-l2a")
                .product_type("L2A")
                .online(True)
            )

            query = ODataQuery().with_filter(filter_obj).with_top(1)
            response = await client.search_products(query)

            assert response is not None

    @pytest.mark.asyncio
    async def test_query_builder_methods(self, client, auth_mock, odata_mock):
        """Test query builder methods."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_odata_search_mock(odata_m)

            # Authenticate first
            await client.auth.authenticate()

            # Test query builder chaining
            query = (
                ODataQuery()
                .with_top(5)
                .with_skip(2)
                .with_select("Id,Name,ContentLength")
                .with_orderby("ContentDate/Start desc")
            )

            response = await client.search_products(query)
            assert response is not None
            assert len(response.products) <= 5


@pytest.mark.integration
class TestODataRealWorldScenarios:
    """Integration tests for real-world OData usage scenarios."""

    @pytest.mark.asyncio
    async def test_find_recent_sentinel2_over_area(
        self, authenticated_client, auth_mock, odata_mock
    ):
        """Test finding recent Sentinel-2 data over a specific area."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_sentinel2_mock(odata_m)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Define area of interest (e.g., around Paris)
            bbox = BoundingBox(west=2.0, south=48.5, east=2.7, north=49.0)

            # Look for recent Sentinel-2 L2A data with low cloud cover
            recent_date = datetime.now() - timedelta(days=10)
            temporal_extent = TemporalExtent(start=recent_date, end=datetime.now())

            filter_obj = (
                ODataFilter()
                .collection("sentinel-2-l2a")
                .product_type("L2A")
                .bbox(bbox)
                .temporal(temporal_extent)
                .online(True)
            )

            query = ODataQuery().with_filter(filter_obj).with_top(5)
            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) <= 5

    @pytest.mark.asyncio
    async def test_monitor_data_availability(
        self, authenticated_client, auth_mock, odata_mock
    ):
        """Test monitoring data availability for a specific mission."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)

            # Clear cache to ensure fresh request
            authenticated_client.clear_cache()

            setup_count_response_mock(odata_m, count=42)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Check how much Sentinel-1 data is available for the last month
            end_date = datetime.now()
            start_date = end_date - timedelta(days=30)
            temporal_extent = TemporalExtent(start=start_date, end=end_date)

            filter_obj = (
                ODataFilter()
                .collection("sentinel-1-grd")
                .temporal(temporal_extent)
                .online(True)
            )

            query = ODataQuery().with_filter(filter_obj)
            count = await authenticated_client.get_products_count(query)

            assert isinstance(count, int)
            assert count == 42

    @pytest.mark.asyncio
    async def test_data_discovery_workflow(
        self, authenticated_client, auth_mock, odata_mock
    ):
        """Test a complete data discovery workflow."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_sentinel2_mock(odata_m)

            # Clear cache to ensure fresh request
            authenticated_client.clear_cache()

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Step 1: Discover what collections are available (simplified)
            # In real scenario, you'd query collection metadata

            # Step 2: Find data for a specific use case
            # Example: Land cover classification over agricultural area
            agricultural_area = BoundingBox(west=1.0, south=45.0, east=2.0, north=46.0)
            growing_season = TemporalExtent(
                start=datetime(2023, 4, 1), end=datetime(2023, 9, 30)
            )

            # Look for Sentinel-2 data with good quality
            filter_obj = (
                ODataFilter()
                .collection("sentinel-2-l2a")
                .bbox(agricultural_area)
                .temporal(growing_season)
                .online(True)
            )

            query = (
                ODataQuery().with_filter(filter_obj).with_orderby("ContentDate/Start")
            )
            response = await authenticated_client.search_products(query)

            # Step 3: Analyze the results
            assert response is not None

            if response.products:
                # Check that products match our criteria
                for product in response.products:
                    assert product.platform.startswith("SENTINEL-2")
                    assert product.product_type == "L2A"
                    # Additional checks would verify temporal and spatial constraints

    @pytest.mark.asyncio
    async def test_convenience_function_integration(
        self, authenticated_client, auth_mock, odata_mock
    ):
        """Test integration of all convenience functions together."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            setup_sentinel2_mock(odata_m)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Use convenience functions for a complete workflow
            end_date = datetime.now()
            start_date = end_date - timedelta(days=14)
            temporal_extent = TemporalExtent(start=start_date, end=end_date)

            # Create filter using convenience function
            filter_obj = create_sentinel_filter(
                platform="SENTINEL-2",
                product_type="L2A",
                temporal_extent=temporal_extent,
                online=True,
            )

            # Create query using convenience function
            query = create_basic_query(
                filter_obj=filter_obj,
                top=10,
                include_count=True,
            ).with_orderby("ContentDate/Start desc")

            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) <= 10
