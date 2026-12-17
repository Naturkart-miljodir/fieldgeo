"""Unit tests for basic STAC client functionality."""

from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest

from cdse_download.core.stac import CDSESTACClient
from cdse_download.exceptions import CDSESTACError
from cdse_download.models.stac import STACCollection
from cdse_download.models.stac import STACCollectionsResponse
from cdse_download.models.stac import STACConformance
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.stac import STACLandingPage

# Import shared fixtures
pytest_plugins = ["tests.unit.conf_stac_test"]


class TestSTACClientBasic:
    """Test cases for basic STAC client functionality."""

    def test_client_initialization(self):
        """Test STAC client initialization."""
        client = CDSESTACClient()
        assert client.http_client.auth is not None
        assert client.http_client.timeout == 30.0
        assert client.http_client.max_retries == 3
        assert client.http_client.backoff_factor == 1.0

    def test_client_initialization_with_params(self, mock_auth):
        """Test STAC client initialization with parameters."""
        client = CDSESTACClient(
            auth=mock_auth,
            timeout=60.0,
            max_retries=5,
            backoff_factor=2.0,
        )
        assert client.http_client.auth == mock_auth
        assert client.http_client.timeout == 60.0
        assert client.http_client.max_retries == 5
        assert client.http_client.backoff_factor == 2.0

    @pytest.mark.asyncio
    async def test_get_landing_page(self, stac_client, mock_landing_page_response):
        """Test getting landing page."""
        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_landing_page_response

            result = await stac_client.get_landing_page()

            assert isinstance(result, STACLandingPage)
            assert result.id == "cdse-stac"
            assert result.title == "CDSE STAC API"
            assert result.stac_version == "1.0.0"
            assert len(result.links) == 3
            assert len(result.conforms_to) == 3

            mock_get.assert_called_once_with(
                stac_client.LANDING_PAGE_ENDPOINT, cache_ttl=86400
            )

    @pytest.mark.asyncio
    async def test_get_conformance(self, stac_client):
        """Test getting conformance."""
        mock_response = {
            "conformsTo": [
                "https://api.stacspec.org/v1.0.0/core",
                "https://api.stacspec.org/v1.0.0/collections",
                "https://api.stacspec.org/v1.0.0/item-search",
            ]
        }

        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_response

            result = await stac_client.get_conformance()

            assert isinstance(result, STACConformance)
            assert len(result.conforms_to) == 3
            assert "https://api.stacspec.org/v1.0.0/core" in result.conforms_to

            mock_get.assert_called_once_with(
                stac_client.CONFORMANCE_ENDPOINT, cache_ttl=86400
            )

    @pytest.mark.asyncio
    async def test_get_collections(self, stac_client, mock_collection_response):
        """Test getting collections."""
        mock_response = {
            "collections": [mock_collection_response],
            "links": [
                {
                    "rel": "self",
                    "href": "https://catalogue.dataspace.copernicus.eu/stac/collections",
                    "type": "application/json",
                }
            ],
        }

        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_response

            result = await stac_client.get_collections()

            assert isinstance(result, STACCollectionsResponse)
            assert len(result.collections) == 1
            assert result.collections[0].id == "SENTINEL-2"
            assert len(result.links) == 1

            mock_get.assert_called_once_with(
                stac_client.COLLECTIONS_ENDPOINT, params={}, cache_ttl=86400
            )

    @pytest.mark.asyncio
    async def test_get_collections_with_params(
        self, stac_client, mock_collection_response
    ):
        """Test getting collections with parameters."""
        mock_response = {
            "collections": [mock_collection_response],
            "links": [],
        }

        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_response

            result = await stac_client.get_collections(limit=10, offset=5)

            assert isinstance(result, STACCollectionsResponse)
            assert len(result.collections) == 1

            mock_get.assert_called_once_with(
                stac_client.COLLECTIONS_ENDPOINT,
                params={"limit": 10, "offset": 5},
                cache_ttl=86400,
            )

    @pytest.mark.asyncio
    async def test_get_collection(self, stac_client, mock_collection_response):
        """Test getting a specific collection."""
        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_collection_response

            result = await stac_client.get_collection("SENTINEL-2")

            assert isinstance(result, STACCollection)
            assert result.id == "SENTINEL-2"
            assert result.title == "Sentinel-2 MSI"
            assert result.license == "proprietary"
            assert len(result.providers) == 1
            assert result.providers[0].name == "ESA"

            expected_url = f"{stac_client.COLLECTIONS_ENDPOINT}/SENTINEL-2"
            mock_get.assert_called_once_with(expected_url, cache_ttl=86400)

    @pytest.mark.asyncio
    async def test_get_collection_items(self, stac_client, mock_item_response):
        """Test getting items from a collection."""
        mock_response = {
            "type": "FeatureCollection",
            "features": [mock_item_response],
            "links": [
                {
                    "rel": "self",
                    "href": "https://catalogue.dataspace.copernicus.eu/stac/collections/SENTINEL-2/items",
                    "type": "application/json",
                }
            ],
        }

        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_response

            result = await stac_client.get_collection_items("SENTINEL-2", limit=10)

            assert isinstance(result, STACItemCollection)
            assert len(result.features) == 1
            assert result.features[0].id.startswith("S2A_MSIL2A_20230101T100319")
            assert result.features[0].collection == "SENTINEL-2"

            expected_url = f"{stac_client.COLLECTIONS_ENDPOINT}/SENTINEL-2/items"
            mock_get.assert_called_once_with(expected_url, params={"limit": 10})

    @pytest.mark.asyncio
    async def test_get_item(self, stac_client, mock_item_response):
        """Test getting a specific item."""
        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_item_response

            item_id = "S2A_MSIL2A_20230101T100319_N0509_R122_T32UPU_20230101T134027"
            result = await stac_client.get_item("SENTINEL-2", item_id)

            assert isinstance(result, STACItem)
            assert result.id == item_id
            assert result.collection == "SENTINEL-2"
            assert len(result.assets) == 2
            assert "visual" in result.assets
            assert "metadata" in result.assets

            expected_url = (
                f"{stac_client.COLLECTIONS_ENDPOINT}/SENTINEL-2/items/{item_id}"
            )
            mock_get.assert_called_once_with(expected_url)

    @pytest.mark.asyncio
    async def test_make_request_error_handling(self, stac_client):
        """Test error handling in HTTP requests."""
        with patch.object(stac_client.http_client, "get_json") as mock_get_json:
            # Mock response with error status
            mock_get_json.side_effect = CDSESTACError("HTTP 404: Not found")

            # Test through a public method that calls get_json
            with pytest.raises(CDSESTACError) as exc_info:
                await stac_client.get_landing_page()

            assert "HTTP 404" in str(exc_info.value)
            assert "Not found" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_parse_invalid_json(self, stac_client):
        """Test handling of invalid JSON responses."""
        with patch.object(stac_client.http_client, "get_json") as mock_get_json:
            mock_get_json.side_effect = CDSESTACError(
                "Invalid JSON response: Invalid JSON"
            )

            with pytest.raises(CDSESTACError) as exc_info:
                await stac_client.get_landing_page()

            assert "Invalid JSON response" in str(exc_info.value)

    def test_sync_wrappers(self, stac_client, mock_landing_page_response):
        """Test synchronous wrapper methods."""
        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_landing_page_response

            # Test sync wrapper
            result = stac_client.get_landing_page_sync()

            assert isinstance(result, STACLandingPage)
            assert result.id == "cdse-stac"

    @pytest.mark.asyncio
    async def test_collections_caching(self, stac_client, mock_collection_response):
        """Test that collections are properly cached."""
        mock_response = {
            "collections": [mock_collection_response],
            "links": [],
        }

        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_response

            # Call twice
            await stac_client.get_collections()
            await stac_client.get_collections()

            # Should be called with cache_ttl parameter
            assert all(
                call[1].get("cache_ttl") == 86400 for call in mock_get.call_args_list
            )

    @pytest.mark.asyncio
    async def test_landing_page_caching(self, stac_client, mock_landing_page_response):
        """Test that landing page is properly cached."""
        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_landing_page_response

            # Call twice
            await stac_client.get_landing_page()
            await stac_client.get_landing_page()

            # Should be called with cache_ttl parameter
            assert all(
                call[1].get("cache_ttl") == 86400 for call in mock_get.call_args_list
            )
