"""Real-world OData usage scenarios integration tests."""

import os
from datetime import datetime
from datetime import timedelta
from unittest.mock import patch

import httpx
import pytest
import respx

from cdse_download.auth import CDSEAuth
from cdse_download.core.odata import CDSEODataClient
from cdse_download.models.odata import ODataFilter
from cdse_download.models.odata import ODataQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent

from tests.integration.common.odata_fixtures import setup_auth_mock


@pytest.mark.integration
class TestODataRealWorldScenarios:
    """Integration tests for real-world OData usage scenarios."""

    @pytest.fixture(scope="class")
    def auth_mock(self):
        """Create context manager for auth mocking."""
        return respx.mock(
            base_url="https://identity.dataspace.copernicus.eu",
            assert_all_called=False,
        )

    @pytest.fixture(scope="class")
    def odata_mock(self):
        """Create context manager for OData API mocking."""
        return respx.mock(
            base_url="https://catalogue.dataspace.copernicus.eu",
            assert_all_called=False,
        )

    @pytest.fixture(scope="class")
    def authenticated_client(self):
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

    def setup_sentinel2_mock(self, mock):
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

    @pytest.mark.asyncio
    async def test_find_recent_sentinel2_over_area(
        self, authenticated_client, auth_mock, odata_mock
    ):
        """Test finding recent Sentinel-2 data over a specific area."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            self.setup_sentinel2_mock(odata_m)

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

            # Mock count response for any Products request with count=true and top=0
            def count_response_handler(request):
                query_string = str(request.url.query)
                if "%24top=0" in query_string and "%24count=true" in query_string:
                    return httpx.Response(200, json={"@odata.count": 42})
                # Fallback for other requests
                return httpx.Response(200, json={"@odata.count": 0, "value": []})

            odata_m.get(path__regex=r"/odata/v1/Products.*").mock(
                side_effect=count_response_handler
            )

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
            self.setup_sentinel2_mock(odata_m)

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
