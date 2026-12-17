"""Unit tests for CDSE OData client functionality."""

import json
from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

import httpx
import pytest

from cdse_download.auth import CDSEAuth
from cdse_download.core.odata import CDSEODataClient
from cdse_download.exceptions import CDSEAuthenticationError
from cdse_download.exceptions import CDSEODataError
from cdse_download.exceptions import CDSERateLimitError
from cdse_download.exceptions import CDSEServiceUnavailableError
from cdse_download.models.odata import ODataFilter
from cdse_download.models.odata import ODataQuery
from cdse_download.models.odata import ProductsResponse


class TestCDSEODataClient:
    """Test CDSE OData client functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.auth = MagicMock(spec=CDSEAuth)
        self.auth.is_token_valid.return_value = True
        self.auth.get_auth_headers.return_value = {"Authorization": "Bearer test-token"}
        self.auth.get_auth_headers_with_refresh = AsyncMock(
            return_value={"Authorization": "Bearer test-token"}
        )
        self.client = CDSEODataClient(auth=self.auth)

    def test_client_initialization(self):
        """Test client initialization."""
        client = CDSEODataClient()
        assert client.auth is not None
        assert client.timeout == 30.0
        assert client.max_retries == 3
        assert client.backoff_factor == 1.0

    def test_client_initialization_with_params(self):
        """Test client initialization with custom parameters."""
        auth = MagicMock(spec=CDSEAuth)
        client = CDSEODataClient(
            auth=auth,
            timeout=60.0,
            max_retries=5,
            backoff_factor=2.0,
        )

        assert client.auth == auth
        assert client.timeout == 60.0
        assert client.max_retries == 5
        assert client.backoff_factor == 2.0

    def test_build_query_string_empty(self):
        """Test building query string with empty query."""
        query = ODataQuery()
        query_string = self.client._build_query_string(query)
        assert query_string == ""

    def test_build_query_string_with_filter(self):
        """Test building query string with filter."""
        filter_obj = ODataFilter().platform("SENTINEL-1")
        query = ODataQuery().with_filter(filter_obj)
        query_string = self.client._build_query_string(query)
        assert "%24filter=Platform%20eq%20%27SENTINEL-1%27" in query_string

    def test_build_query_string_with_select(self):
        """Test building query string with select."""
        query = ODataQuery().with_select("Id", "Name", "Platform")
        query_string = self.client._build_query_string(query)
        assert "%24select=Id%2CName%2CPlatform" in query_string

    def test_build_query_string_with_pagination(self):
        """Test building query string with pagination."""
        query = ODataQuery().with_top(10).with_skip(20)
        query_string = self.client._build_query_string(query)
        assert "%24top=10" in query_string
        assert "%24skip=20" in query_string

    def test_build_query_string_with_count(self):
        """Test building query string with count."""
        query = ODataQuery().with_count(True)
        query_string = self.client._build_query_string(query)
        assert "%24count=true" in query_string

    def test_build_query_string_complete(self):
        """Test building query string with all parameters."""
        filter_obj = ODataFilter().platform("SENTINEL-1")
        query = (
            ODataQuery()
            .with_filter(filter_obj)
            .with_select("Id", "Name")
            .with_expand("Attributes")
            .with_orderby("OriginDate desc")
            .with_top(10)
            .with_skip(20)
            .with_count(True)
            .with_custom_param("format", "json")
        )

        query_string = self.client._build_query_string(query)

        assert "%24filter=Platform%20eq%20%27SENTINEL-1%27" in query_string
        assert "%24select=Id%2CName" in query_string
        assert "%24expand=Attributes" in query_string
        assert "%24orderby=OriginDate%20desc" in query_string
        assert "%24top=10" in query_string
        assert "%24skip=20" in query_string
        assert "%24count=true" in query_string
        assert "format=json" in query_string

    @pytest.mark.asyncio
    async def test_make_request_success(self):
        """Test successful request."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"value": []}

        with patch("httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.request = AsyncMock(
                return_value=mock_response
            )

            response = await self.client._make_request("GET", "http://test.com")
            assert response == mock_response

    @pytest.mark.asyncio
    async def test_make_request_rate_limit(self):
        """Test rate limit handling."""
        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.headers = {"Retry-After": "60"}
        mock_response.text = "Rate limit exceeded"

        with patch("httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.request = AsyncMock(
                return_value=mock_response
            )

            with pytest.raises(CDSERateLimitError) as exc_info:
                await self.client._make_request("GET", "http://test.com")

            assert exc_info.value.retry_after == 60

    @pytest.mark.asyncio
    async def test_make_request_service_unavailable(self):
        """Test service unavailable handling."""
        mock_response = MagicMock()
        mock_response.status_code = 503
        mock_response.text = "Service unavailable"

        with patch("httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.request = AsyncMock(
                return_value=mock_response
            )

            with pytest.raises(CDSEServiceUnavailableError):
                await self.client._make_request("GET", "http://test.com")

    @pytest.mark.asyncio
    async def test_make_request_auth_error(self):
        """Test authentication error handling."""
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"

        with patch("httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.request = AsyncMock(
                return_value=mock_response
            )

            with pytest.raises(CDSEAuthenticationError):
                await self.client._make_request("GET", "http://test.com")

    @pytest.mark.asyncio
    async def test_make_request_client_error(self):
        """Test client error handling."""
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = "Bad request"

        with patch("httpx.AsyncClient") as mock_client:
            mock_client.return_value.__aenter__.return_value.request = AsyncMock(
                return_value=mock_response
            )

            with pytest.raises(CDSEODataError):
                await self.client._make_request("GET", "http://test.com")

    @pytest.mark.asyncio
    async def test_make_request_network_error_retry(self):
        """Test network error retry logic."""
        # Mock network error on first call, success on second
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"value": []}

        with patch("httpx.AsyncClient") as mock_client:
            mock_request = AsyncMock(
                side_effect=[httpx.RequestError("Network error"), mock_response]
            )
            mock_client.return_value.__aenter__.return_value.request = mock_request

            with patch("asyncio.sleep") as mock_sleep:
                response = await self.client._make_request("GET", "http://test.com")
                assert response == mock_response
                mock_sleep.assert_called_once_with(1.0)  # backoff_factor * 2^0

    @pytest.mark.asyncio
    async def test_get_json_success(self):
        """Test successful JSON response."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"test": "data"}

        with patch.object(
            self.client.http_client, "make_request", return_value=mock_response
        ):
            result = await self.client._get_json("http://test.com")
            assert result == {"test": "data"}

    @pytest.mark.asyncio
    async def test_get_json_invalid_json(self):
        """Test invalid JSON response."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.side_effect = json.JSONDecodeError("Invalid JSON", "", 0)

        with (
            patch.object(
                self.client.http_client, "make_request", return_value=mock_response
            ),
            pytest.raises(CDSEODataError),
        ):
            await self.client._get_json("http://test.com/different")

    def test_parse_date_formats(self):
        """Test date parsing with various formats."""
        # ISO format with microseconds
        date_str = "2023-01-01T12:30:45.123456Z"
        result = self.client._parse_date(date_str)
        assert result == datetime(2023, 1, 1, 12, 30, 45, 123456)

        # ISO format without microseconds
        date_str = "2023-01-01T12:30:45Z"
        result = self.client._parse_date(date_str)
        assert result == datetime(2023, 1, 1, 12, 30, 45)

        # Date only
        date_str = "2023-01-01"
        result = self.client._parse_date(date_str)
        assert result == datetime(2023, 1, 1, 0, 0, 0)

    def test_parse_date_invalid_format(self):
        """Test date parsing with invalid format."""
        with pytest.raises(CDSEODataError):
            self.client._parse_date("invalid-date")

    def test_parse_date_empty(self):
        """Test date parsing with empty string."""
        result = self.client._parse_date("")
        assert isinstance(result, datetime)

        result = self.client._parse_date(None)
        assert isinstance(result, datetime)

    def test_parse_products_response(self):
        """Test parsing products response."""
        response_data = {
            "value": [
                {
                    "Id": "test-product-1",
                    "Name": "Test Product 1",
                    "Collection": "TEST",
                    "Platform": "TEST-PLATFORM",
                    "Instrument": "TEST-INSTRUMENT",
                    "ProductType": "TEST-TYPE",
                    "ProcessingLevel": "L1",
                    "ContentLength": 1000,
                    "OriginDate": "2023-01-01T00:00:00Z",
                    "Online": True,
                    "Checksum": {"Value": "test-checksum"},
                    "Footprint": {"type": "Polygon", "coordinates": []},
                }
            ],
            "@odata.count": 1,
            "@odata.nextLink": "http://test.com/next",
            "@odata.context": "http://test.com/context",
        }

        result = self.client._parse_products_response(response_data)

        assert isinstance(result, ProductsResponse)
        assert len(result.products) == 1
        assert result.total_count == 1
        assert result.next_link == "http://test.com/next"
        assert result.context == "http://test.com/context"

        product = result.products[0]
        assert product.id == "test-product-1"
        assert product.title == "Test Product 1"
        assert product.collection == "TEST"
        assert product.platform == "TEST-PLATFORM"
        assert product.instrument == "TEST-INSTRUMENT"
        assert product.product_type == "TEST-TYPE"
        assert product.processing_level == "L1"
        assert product.file_size == 1000
        assert product.checksum == "test-checksum"

    def test_parse_products_response_empty(self):
        """Test parsing empty products response."""
        response_data = {
            "value": [],
            "@odata.count": 0,
        }

        result = self.client._parse_products_response(response_data)

        assert isinstance(result, ProductsResponse)
        assert len(result.products) == 0
        assert result.total_count == 0
        assert result.next_link is None

    def test_parse_products_response_invalid(self):
        """Test parsing invalid products response."""
        # Test with response that causes parsing to fail
        response_data = {
            "value": [
                {
                    "Id": "test",
                    "OriginDate": "invalid-date-format",
                }  # Invalid date will cause error
            ]
        }

        with (
            patch(
                "cdse_download.core.odata_parser.ODataResponseParser.parse_product",
                side_effect=Exception("Parse error"),
            ),
            pytest.raises(CDSEODataError),
        ):
            self.client._parse_products_response(response_data)

    @pytest.mark.asyncio
    async def test_search_products_success(self):
        """Test successful product search."""
        mock_response_data = {
            "value": [
                {
                    "Id": "test-product-1",
                    "Name": "Test Product 1",
                    "Collection": "TEST",
                    "Platform": "TEST-PLATFORM",
                    "Instrument": "TEST-INSTRUMENT",
                    "ProductType": "TEST-TYPE",
                    "ProcessingLevel": "L1",
                    "ContentLength": 1000,
                    "OriginDate": "2023-01-01T00:00:00Z",
                    "Online": True,
                    "Checksum": {"Value": "test-checksum"},
                    "Footprint": {"type": "Polygon", "coordinates": []},
                }
            ],
            "@odata.count": 1,
        }

        with patch.object(
            self.client.http_client, "get_json", return_value=mock_response_data
        ):
            query = ODataQuery().with_filter(ODataFilter().platform("TEST-PLATFORM"))
            result = await self.client.search_products(query)

            assert isinstance(result, ProductsResponse)
            assert len(result.products) == 1
            assert result.total_count == 1

    @pytest.mark.asyncio
    async def test_get_product_success(self):
        """Test successful product retrieval."""
        mock_response_data = {
            "Id": "test-product-1",
            "Name": "Test Product 1",
            "Collection": "TEST",
            "Platform": "TEST-PLATFORM",
            "Instrument": "TEST-INSTRUMENT",
            "ProductType": "TEST-TYPE",
            "ProcessingLevel": "L1",
            "ContentLength": 1000,
            "OriginDate": "2023-01-01T00:00:00Z",
            "Online": True,
            "Checksum": {"Value": "test-checksum"},
            "Footprint": {"type": "Polygon", "coordinates": []},
        }

        with patch.object(
            self.client.http_client, "get_json", return_value=mock_response_data
        ):
            result = await self.client.get_product("test-product-1")

            assert result.id == "test-product-1"
            assert result.title == "Test Product 1"
            assert result.collection == "TEST"

    @pytest.mark.asyncio
    async def test_get_products_count_success(self):
        """Test successful product count retrieval."""
        mock_response_data = {
            "value": [],
            "@odata.count": 42,
        }

        with patch.object(
            self.client.http_client, "get_json", return_value=mock_response_data
        ):
            result = await self.client.get_products_count()
            assert result == 42

    @pytest.mark.asyncio
    async def test_search_products_paged_success(self):
        """Test successful paged product search."""
        # Mock responses for multiple pages
        page1_data = {
            "value": [
                {
                    "Id": f"product-{i}",
                    "Name": f"Product {i}",
                    "Collection": "TEST",
                    "Platform": "TEST",
                    "Instrument": "TEST",
                    "ProductType": "TEST",
                    "ProcessingLevel": "L1",
                    "ContentLength": 1000,
                    "OriginDate": "2023-01-01T00:00:00Z",
                    "Online": True,
                    "Checksum": {"Value": "checksum"},
                    "Footprint": {},
                }
                for i in range(10)
            ],
            "@odata.nextLink": "http://test.com/next",
        }

        page2_data = {
            "value": [
                {
                    "Id": f"product-{i}",
                    "Name": f"Product {i}",
                    "Collection": "TEST",
                    "Platform": "TEST",
                    "Instrument": "TEST",
                    "ProductType": "TEST",
                    "ProcessingLevel": "L1",
                    "ContentLength": 1000,
                    "OriginDate": "2023-01-01T00:00:00Z",
                    "Online": True,
                    "Checksum": {"Value": "checksum"},
                    "Footprint": {},
                }
                for i in range(10, 15)
            ],
        }

        with patch.object(self.client, "search_products") as mock_search:
            # Configure mock to return different responses for different calls
            mock_search.side_effect = [
                self.client._parse_products_response(page1_data),
                self.client._parse_products_response(page2_data),
            ]

            result = await self.client.search_products_paged(page_size=10)

            assert len(result) == 15
            assert result[0].id == "product-0"
            assert result[14].id == "product-14"

    def test_sync_wrappers(self):
        """Test synchronous wrapper methods."""
        # Create async mocks that return values properly
        async_mock_search = AsyncMock(return_value="test_result")
        async_mock_get = AsyncMock(return_value="test_result")
        async_mock_count = AsyncMock(return_value=42)
        async_mock_paged = AsyncMock(return_value=[])

        # Test search_products_sync
        with patch.object(self.client, "search_products", async_mock_search):
            result = self.client.search_products_sync()
            assert result == "test_result"
            async_mock_search.assert_called_once()

        # Test get_product_sync
        with patch.object(self.client, "get_product", async_mock_get):
            result = self.client.get_product_sync("test-id")
            assert result == "test_result"
            async_mock_get.assert_called_once_with("test-id")

        # Test get_products_count_sync
        with patch.object(self.client, "get_products_count", async_mock_count):
            result = self.client.get_products_count_sync()
            assert result == 42
            async_mock_count.assert_called_once()

        # Test search_products_paged_sync
        with patch.object(self.client, "search_products_paged", async_mock_paged):
            result = self.client.search_products_paged_sync()
            assert result == []
            async_mock_paged.assert_called_once()
