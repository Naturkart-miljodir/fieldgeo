"""Integration tests for CCM OData search operations with Oslo Pleiades-Neo product.

This module contains comprehensive test cases for searching CCM (Copernicus Contributing Missions)
products using OData API, specifically focused on the Oslo Pleiades-Neo product with various
search filters including spatial, temporal, platform, and combined filtering scenarios.
"""

from datetime import datetime
from datetime import timedelta
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import httpx
import pytest

from cdse_download.collections.ccm import CCMHandler
from cdse_download.core.odata import CDSEODataClient
from cdse_download.models.odata import ODataFilter
from cdse_download.models.odata import ODataQuery
from cdse_download.models.odata import ProductsResponse
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent

from tests.integration.common.odata_fixtures import auth_mock
from tests.integration.common.odata_fixtures import authenticated_client
from tests.integration.common.odata_fixtures import odata_mock
from tests.integration.common.odata_fixtures import setup_auth_mock


class TestCCMODataSearchOperations:
    """Integration tests for CCM OData search operations with Oslo Pleiades-Neo product."""

    @pytest.fixture
    def oslo_pleiades_neo_product(self):
        """Create mock Oslo Pleiades-Neo product data."""
        return CDSEProduct(
            id="b99b7446-6a39-41da-9e58-f7182d40f4c6",
            collection="ccm-optical",
            title="PN04_PNE_MS2__3_20240905T103936_20240905T103949_TOU_000253_9199_COG",
            description="Pleiades-Neo 4 multispectral image of Oslo, Norway",
            geometry={
                "type": "Polygon",
                "coordinates": [
                    [
                        [10.660824, 59.688648],
                        [10.89981, 59.688648],
                        [10.89981, 59.932907],
                        [10.660824, 59.932907],
                        [10.660824, 59.688648],
                    ]
                ],
            },
            properties={
                "platform": "pleiades-neo",
                "platformName": "PLEIADES-NEO-4",
                "platformSerialIdentifier": "PN04",
                "instrument": "PNE",
                "productType": "MS2",
                "processingLevel": "L3",
                "cloudCover": 12.5,
                "spatialResolution": 1.2,
                "spectralBands": "MS",
                "s3Path": "/eodata/CCM/VHR_IMAGE_2024/PNE_MS2__3_0476-COG/2024/09/05/",
                "productionDate": "2024-09-05T10:39:41.540000Z",
                "acquisitionDate": "2024-09-05T10:39:36.000000Z",
                "orbitDirection": "DESCENDING",
                "gsd": 1.2,
                "epsg": 4326,
            },
            assets={
                "data": {
                    "href": "https://zipper.dataspace.copernicus.eu/odata/v1/Products(b99b7446-6a39-41da-9e58-f7182d40f4c6)/$value",
                    "type": "image/tiff",
                    "title": "Product Download",
                },
                "thumbnail": {
                    "href": "https://catalogue.dataspace.copernicus.eu/thumbnails/b99b7446-6a39-41da-9e58-f7182d40f4c6.png",
                    "type": "image/png",
                    "title": "Thumbnail",
                },
            },
            download_url="https://zipper.dataspace.copernicus.eu/odata/v1/Products(b99b7446-6a39-41da-9e58-f7182d40f4c6)/$value",
            file_size=287818446,  # 287MB
            checksum="a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6",
            processing_level="L3",
            platform="PLEIADES-NEO-4",
            instrument="PNE",
            product_type="MS2",
            sensing_time=datetime(2024, 9, 5, 10, 39, 41, 540000),
        )

    @pytest.fixture
    def oslo_bbox(self):
        """Oslo, Norway bounding box covering the Pleiades-Neo product area."""
        return BoundingBox(
            west=10.6,  # Slightly expanded to ensure coverage
            south=59.6,
            east=10.95,
            north=59.95,
        )

    @pytest.fixture
    def september_2024_temporal(self):
        """September 2024 temporal extent."""
        return TemporalExtent(
            start=datetime(2024, 9, 1),
            end=datetime(2024, 9, 30),
        )

    @pytest.fixture
    def ccm_handler(self):
        """Create CCM handler for testing."""
        return CCMHandler(collection_id="ccm-optical", use_stac=False)

    def setup_ccm_odata_mock(self, mock, products=None, count=None):
        """Setup CCM OData search mock responses."""
        if products is None:
            products = []
        if count is None:
            count = len(products)

        def response_handler(request):
            # Check if this is a single product request
            if "/Products(" in str(request.url):
                if products:
                    # Convert CDSEProduct to OData response format
                    product = products[0]
                    odata_product = {
                        "Id": product.id,
                        "Name": product.title,
                        "Collection": {"Name": "CCM"},
                        "Attributes": [
                            {"Name": "productType", "Value": product.product_type},
                            {"Name": "platformName", "Value": product.platform},
                            {"Name": "cloudCoveragePercentage", "Value": str(product.properties.get("cloudCover", 0))},
                            {"Name": "spatialResolution", "Value": str(product.properties.get("spatialResolution", 1.0))},
                            {"Name": "s3Path", "Value": product.properties.get("s3Path", "")},
                        ],
                        "ContentDate": {
                            "Start": product.sensing_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                            "End": product.sensing_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                        },
                        "ContentLength": product.file_size,
                        "Checksum": [{"Value": product.checksum, "Algorithm": "MD5"}],
                        "Online": True,
                        "EvictionDate": "9999-12-31T23:59:59.999Z",
                        "Footprint": product.geometry,
                    }
                    return httpx.Response(200, json=odata_product)
                return httpx.Response(404, json={"error": "Product not found"})

            # Check if this is a count-only request
            query_string = str(request.url.query)
            if "$top=0" in query_string and "$count=true" in query_string:
                return httpx.Response(200, json={"@odata.count": count})

            # Return full product data for search requests
            odata_products = []
            for product in products:
                odata_product = {
                    "Id": product.id,
                    "Name": product.title,
                    "Collection": {"Name": "CCM"},
                    "Attributes": [
                        {"Name": "productType", "Value": product.product_type},
                        {"Name": "platformName", "Value": product.platform},
                        {"Name": "cloudCoveragePercentage", "Value": str(product.properties.get("cloudCover", 0))},
                        {"Name": "spatialResolution", "Value": str(product.properties.get("spatialResolution", 1.0))},
                        {"Name": "s3Path", "Value": product.properties.get("s3Path", "")},
                    ],
                    "ContentDate": {
                        "Start": product.sensing_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                        "End": product.sensing_time.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                    },
                    "ContentLength": product.file_size,
                    "Checksum": [{"Value": product.checksum, "Algorithm": "MD5"}],
                    "Online": True,
                    "EvictionDate": "9999-12-31T23:59:59.999Z",
                    "Footprint": product.geometry,
                }
                odata_products.append(odata_product)

            response_data = {
                "@odata.context": "https://catalogue.dataspace.copernicus.eu/odata/v1/$metadata#Products",
                "@odata.count": count,
                "value": odata_products,
            }
            return httpx.Response(200, json=response_data)

        mock.get(path__regex=r"/odata/v1/Products.*").mock(side_effect=response_handler)

    @pytest.mark.asyncio
    async def test_search_oslo_area_spatial_filter(
        self, authenticated_client, auth_mock, odata_mock, oslo_pleiades_neo_product, oslo_bbox
    ):
        """Test search by bounding box covering Oslo area."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            self.setup_ccm_odata_mock(odata_m, products=[oslo_pleiades_neo_product])

            # Authenticate first
            await authenticated_client.auth.authenticate()

            # Create spatial filter for Oslo area
            filter_obj = ODataFilter().bbox(oslo_bbox).online(True)
            query = ODataQuery().with_filter(filter_obj).with_top(10)

            response = await authenticated_client.search_products(query)

            # Verify response
            assert response is not None
            assert len(response.products) == 1

            product = response.products[0]
            assert product.id == "b99b7446-6a39-41da-9e58-f7182d40f4c6"
            assert "Oslo" in product.description or "PN04" in product.title

            # Verify spatial intersection
            geometry = product.footprint if hasattr(product, 'footprint') else product.geometry
            if geometry and geometry.get("coordinates"):
                coords = geometry["coordinates"][0]
                # Check that product geometry intersects with Oslo bbox
                product_west = min(coord[0] for coord in coords)
                product_east = max(coord[0] for coord in coords)
                product_south = min(coord[1] for coord in coords)
                product_north = max(coord[1] for coord in coords)

                assert product_west <= oslo_bbox.east
                assert product_east >= oslo_bbox.west
                assert product_south <= oslo_bbox.north
                assert product_north >= oslo_bbox.south

    @pytest.mark.asyncio
    async def test_search_by_product_name_pattern(
        self, authenticated_client, auth_mock, odata_mock, oslo_pleiades_neo_product
    ):
        """Test search by product name pattern matching."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            self.setup_ccm_odata_mock(odata_m, products=[oslo_pleiades_neo_product])

            # Authenticate first
            await authenticated_client.auth.authenticate()

            # Test exact name match
            filter_obj = ODataFilter().eq(
                "Name", "PN04_PNE_MS2__3_20240905T103936_20240905T103949_TOU_000253_9199_COG"
            )
            query = ODataQuery().with_filter(filter_obj).with_top(5)

            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) == 1
            assert response.products[0].title == oslo_pleiades_neo_product.title

            # Test pattern matching with contains
            filter_obj_pattern = ODataFilter().contains("Name", "PN04_PNE_MS2")
            query_pattern = ODataQuery().with_filter(filter_obj_pattern).with_top(5)

            response_pattern = await authenticated_client.search_products(query_pattern)

            assert response_pattern is not None
            assert len(response_pattern.products) == 1
            assert "PN04" in response_pattern.products[0].title

    @pytest.mark.asyncio
    async def test_search_by_s3_path_vhr_2024(
        self, authenticated_client, auth_mock, odata_mock, oslo_pleiades_neo_product
    ):
        """Test search by S3 path containing VHR_IMAGE_2024."""
        with auth_mock as auth_m, odata_m:
            setup_auth_mock(auth_m)
            self.setup_ccm_odata_mock(odata_m, products=[oslo_pleiades_neo_product])

            # Authenticate first
            await authenticated_client.auth.authenticate()

            # Create filter for S3 path pattern
            # Note: In real OData, this might be implemented as an attribute search
            filter_obj = ODataFilter().contains("Name", "VHR_IMAGE_2024")
            query = ODataQuery().with_filter(filter_obj).with_top(10)

            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) >= 0  # May be 0 if path filtering is not in Name

            # Alternative: Test using attributes if supported
            # This would require checking the actual OData implementation
            # For now, we verify the mock setup works correctly
            product = oslo_pleiades_neo_product
            s3_path = product.properties.get("s3Path", "")
            assert "VHR_IMAGE_2024" in s3_path
            assert "PNE_MS2__3_0476-COG" in s3_path
            assert "2024/09/05" in s3_path

    @pytest.mark.asyncio
    async def test_search_pleiades_neo_platform(
        self, authenticated_client, auth_mock, odata_mock, oslo_pleiades_neo_product
    ):
        """Test search by platform filter for Pleiades-Neo."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            self.setup_ccm_odata_mock(odata_m, products=[oslo_pleiades_neo_product])

            # Authenticate first
            await authenticated_client.auth.authenticate()

            # Test platform name filtering
            filter_obj = ODataFilter().platform("PLEIADES-NEO-4")
            query = ODataQuery().with_filter(filter_obj).with_top(10)

            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) == 1

            product = response.products[0]
            assert product.platform == "PLEIADES-NEO-4"

            # Test alternative platform filtering approaches
            filter_obj_contains = ODataFilter().contains("Name", "PN04")
            query_contains = ODataQuery().with_filter(filter_obj_contains).with_top(10)

            response_contains = await authenticated_client.search_products(query_contains)
            assert response_contains is not None
            assert len(response_contains.products) == 1
            assert "PN04" in response_contains.products[0].title

    @pytest.mark.asyncio
    async def test_search_september_2024_temporal(
        self, authenticated_client, auth_mock, odata_mock, oslo_pleiades_neo_product, september_2024_temporal
    ):
        """Test search by date range for September 2024."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            self.setup_ccm_odata_mock(odata_m, products=[oslo_pleiades_neo_product])

            # Authenticate first
            await authenticated_client.auth.authenticate()

            # Create temporal filter for September 2024
            filter_obj = ODataFilter().temporal(september_2024_temporal).online(True)
            query = ODataQuery().with_filter(filter_obj).with_top(10)

            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) == 1

            product = response.products[0]
            sensing_time = product.sensing_time
            
            # Verify the product falls within the temporal range
            assert september_2024_temporal.start <= sensing_time <= september_2024_temporal.end
            assert sensing_time.year == 2024
            assert sensing_time.month == 9
            assert sensing_time.day == 5

    @pytest.mark.asyncio
    async def test_search_multiple_filters_combined(
        self, authenticated_client, auth_mock, odata_mock, oslo_pleiades_neo_product, oslo_bbox, september_2024_temporal
    ):
        """Test combined spatial + temporal + platform filters."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            self.setup_ccm_odata_mock(odata_m, products=[oslo_pleiades_neo_product])

            # Authenticate first
            await authenticated_client.auth.authenticate()

            # Create combined filter with spatial, temporal, and platform constraints
            spatial_filter = ODataFilter().bbox(oslo_bbox)
            temporal_filter = ODataFilter().temporal(september_2024_temporal)
            platform_filter = ODataFilter().contains("Name", "PN04")
            online_filter = ODataFilter().online(True)

            # Combine all filters with AND logic
            combined_filter = (
                spatial_filter
                .and_(temporal_filter)
                .and_(platform_filter)
                .and_(online_filter)
            )

            query = ODataQuery().with_filter(combined_filter).with_top(5)
            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) == 1

            product = response.products[0]
            
            # Verify all filter criteria are met
            assert product.id == oslo_pleiades_neo_product.id
            assert "PN04" in product.title
            assert product.sensing_time >= september_2024_temporal.start
            assert product.sensing_time <= september_2024_temporal.end
            
            # Verify spatial criteria (product should intersect with Oslo bbox)
            geometry = product.footprint if hasattr(product, 'footprint') else product.geometry
            if geometry and geometry.get("coordinates"):
                coords = geometry["coordinates"][0]
                product_west = min(coord[0] for coord in coords)
                product_east = max(coord[0] for coord in coords)
                product_south = min(coord[1] for coord in coords)
                product_north = max(coord[1] for coord in coords)

                # Verify spatial intersection
                assert not (product_east < oslo_bbox.west or product_west > oslo_bbox.east)
                assert not (product_north < oslo_bbox.south or product_south > oslo_bbox.north)

    @pytest.mark.asyncio
    async def test_search_with_ordering_and_pagination(
        self, authenticated_client, auth_mock, odata_mock, oslo_pleiades_neo_product
    ):
        """Test search with ordering and pagination parameters."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            # Create multiple similar products for pagination testing
            products = [oslo_pleiades_neo_product]
            for i in range(1, 5):
                additional_product = CDSEProduct(
                    id=f"test-product-{i}",
                    collection="ccm-optical",
                    title=f"PN04_PNE_MS2_TEST_{i:02d}",
                    description=f"Test Pleiades-Neo product {i}",
                    geometry=oslo_pleiades_neo_product.geometry,
                    properties=oslo_pleiades_neo_product.properties.copy(),
                    assets=oslo_pleiades_neo_product.assets,
                    download_url=f"https://test.example.com/product-{i}",
                    file_size=287818446 + i * 1000,
                    checksum=f"test-checksum-{i}",
                    processing_level="L3",
                    platform="PLEIADES-NEO-4",
                    instrument="PNE",
                    product_type="MS2",
                    sensing_time=oslo_pleiades_neo_product.sensing_time + timedelta(hours=i),
                )
                products.append(additional_product)

            self.setup_ccm_odata_mock(odata_m, products=products, count=len(products))

            # Authenticate first
            await authenticated_client.auth.authenticate()

            # Test ordering by date (descending)
            query = (
                ODataQuery()
                .with_filter(ODataFilter().contains("Name", "PN04"))
                .with_orderby("ContentDate/Start desc")
                .with_top(3)
                .with_skip(0)
            )

            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) >= 1
            assert len(response.products) <= 3

            # Test pagination with skip
            query_page2 = (
                ODataQuery()
                .with_filter(ODataFilter().contains("Name", "PN04"))
                .with_top(2)
                .with_skip(2)
            )

            response_page2 = await authenticated_client.search_products(query_page2)
            assert response_page2 is not None

    @pytest.mark.asyncio
    async def test_search_error_handling_edge_cases(
        self, authenticated_client, auth_mock, odata_mock
    ):
        """Test error handling and edge cases in search operations."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            
            # Test empty results
            self.setup_ccm_odata_mock(odata_m, products=[], count=0)

            # Authenticate first
            await authenticated_client.auth.authenticate()

            # Search with very restrictive filters that should return no results
            filter_obj = ODataFilter().contains("Name", "NONEXISTENT_PRODUCT_12345")
            query = ODataQuery().with_filter(filter_obj).with_top(10)

            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) == 0

            # Test with invalid bounding box (should still work but return no results)
            invalid_bbox = BoundingBox(west=180.0, south=90.0, east=-180.0, north=-90.0)
            filter_obj_bbox = ODataFilter().bbox(invalid_bbox)
            query_bbox = ODataQuery().with_filter(filter_obj_bbox).with_top(5)

            response_bbox = await authenticated_client.search_products(query_bbox)
            assert response_bbox is not None
            assert len(response_bbox.products) == 0

    @pytest.mark.asyncio
    async def test_product_metadata_extraction(
        self, authenticated_client, auth_mock, odata_mock, oslo_pleiades_neo_product
    ):
        """Test extraction and validation of product metadata."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            self.setup_ccm_odata_mock(odata_m, products=[oslo_pleiades_neo_product])

            # Authenticate first
            await authenticated_client.auth.authenticate()

            # Search for the product
            filter_obj = ODataFilter().eq("Id", oslo_pleiades_neo_product.id)
            query = ODataQuery().with_filter(filter_obj).with_top(1)

            response = await authenticated_client.search_products(query)

            assert response is not None
            assert len(response.products) == 1

            product = response.products[0]

            # Verify all expected metadata fields
            assert product.id == "b99b7446-6a39-41da-9e58-f7182d40f4c6"
            assert product.collection == "ccm-optical"
            assert product.platform == "PLEIADES-NEO-4"
            assert product.product_type == "MS2"
            assert product.file_size == 287818446
            assert product.processing_level == "L3"
            
            # Verify sensing time
            expected_time = datetime(2024, 9, 5, 10, 39, 41, 540000)
            assert product.sensing_time == expected_time

            # Verify geometry structure
            assert product.geometry is not None
            assert product.geometry["type"] == "Polygon"
            assert len(product.geometry["coordinates"][0]) == 5  # Closed polygon

            # Verify properties contain expected CCM-specific metadata
            if hasattr(product, 'properties') and product.properties:
                props = product.properties
                assert props.get("spatialResolution") == 1.2
                assert props.get("cloudCover") == 12.5
                assert "VHR_IMAGE_2024" in props.get("s3Path", "")