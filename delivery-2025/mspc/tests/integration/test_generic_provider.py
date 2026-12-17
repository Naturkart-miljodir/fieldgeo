"""Integration tests for Generic Provider system.

This module provides comprehensive unit tests for the Generic Provider system,
including provider detection logic, GenericProvider class functionality,
no-op signing behavior, and integration testing with mock STAC endpoints.

Test Coverage:
1. Provider detection logic in MspcClient
2. GenericProvider class functionality
3. No-op signing behavior verification
4. Integration testing with mock STAC endpoints
5. Edge cases and error conditions
"""

import pytest
from unittest.mock import Mock, patch
from datetime import datetime
import pystac
from pystac_client import Client

from mspc.client import MspcClient
from mspc.providers.generic import GenericProvider
from mspc.providers.planetary_computer import PlanetaryComputerProvider
from mspc.providers.base import StacProvider
from mspc.query import MspcQuery
from mspc.exceptions import MspcConnectionError


class TestProviderDetection:
    """Test provider detection logic in MspcClient."""

    def test_microsoft_endpoint_uses_planetary_computer_provider(self):
        """Test that Microsoft endpoint automatically uses PlanetaryComputerProvider."""
        client = MspcClient()

        assert isinstance(client.provider, PlanetaryComputerProvider)
        assert client.provider.get_name() == "Microsoft Planetary Computer"
        assert client.endpoint == "https://planetarycomputer.microsoft.com/api/stac/v1"

    def test_microsoft_custom_endpoint_uses_planetary_computer_provider(self):
        """Test custom Microsoft endpoint uses PlanetaryComputerProvider."""
        custom_ms_endpoint = "https://planetarycomputer.microsoft.com/api/stac/v2"
        client = MspcClient(endpoint=custom_ms_endpoint)

        assert isinstance(client.provider, PlanetaryComputerProvider)
        assert client.provider.get_name() == "Microsoft Planetary Computer"
        assert client.endpoint == custom_ms_endpoint

    def test_usgs_endpoint_uses_generic_provider(self):
        """Test that USGS endpoint uses GenericProvider."""
        usgs_endpoint = "https://landsatlook.usgs.gov/stac/v1"
        client = MspcClient(endpoint=usgs_endpoint)

        assert isinstance(client.provider, GenericProvider)
        assert client.provider.get_name() == f"Generic STAC ({usgs_endpoint})"
        assert client.endpoint == usgs_endpoint
        assert client.provider.get_default_endpoint() == usgs_endpoint

    def test_unknown_endpoint_uses_generic_provider(self):
        """Test that unknown endpoint uses GenericProvider."""
        unknown_endpoint = "https://example.com/stac/v1"
        client = MspcClient(endpoint=unknown_endpoint)

        assert isinstance(client.provider, GenericProvider)
        assert client.provider.get_name() == f"Generic STAC ({unknown_endpoint})"
        assert client.endpoint == unknown_endpoint
        assert client.provider.get_default_endpoint() == unknown_endpoint

    def test_custom_endpoint_uses_generic_provider(self):
        """Test that custom endpoint uses GenericProvider."""
        custom_endpoint = "https://custom-stac-api.org/v1"
        client = MspcClient(endpoint=custom_endpoint)

        assert isinstance(client.provider, GenericProvider)
        assert client.provider.get_name() == f"Generic STAC ({custom_endpoint})"
        assert client.endpoint == custom_endpoint
        assert client.provider.get_default_endpoint() == custom_endpoint

    def test_none_endpoint_uses_default_microsoft(self):
        """Test that None endpoint defaults to Microsoft Planetary Computer."""
        client = MspcClient(endpoint=None)

        assert isinstance(client.provider, PlanetaryComputerProvider)
        assert client.endpoint == MspcClient.DEFAULT_ENDPOINT

    @pytest.mark.parametrize(
        "endpoint,expected_provider_type",
        [
            (
                "https://planetarycomputer.microsoft.com/api/stac/v1",
                PlanetaryComputerProvider,
            ),
            (
                "https://planetarycomputer.microsoft.com/custom/path",
                PlanetaryComputerProvider,
            ),
            ("https://landsatlook.usgs.gov/stac/v1", GenericProvider),
            ("https://earth-search.aws.element84.com/v1", GenericProvider),
            ("https://stac.example.org/api/v1", GenericProvider),
            ("http://localhost:8000/stac", GenericProvider),
            ("https://custom-domain.com/stac-api", GenericProvider),
        ],
    )
    def test_provider_detection_parametrized(self, endpoint, expected_provider_type):
        """Test provider detection with various endpoints."""
        client = MspcClient(endpoint=endpoint)
        assert isinstance(client.provider, expected_provider_type)


class TestGenericProvider:
    """Test GenericProvider class functionality."""

    def test_initialization_with_endpoint(self):
        """Test GenericProvider initialization with endpoint."""
        endpoint = "https://example.com/stac/v1"
        provider = GenericProvider(endpoint)

        assert provider.endpoint == endpoint
        assert isinstance(provider, StacProvider)

    def test_get_name_returns_correct_format(self):
        """Test that get_name() returns correct format."""
        endpoint = "https://example.com/stac/v1"
        provider = GenericProvider(endpoint)

        expected_name = f"Generic STAC ({endpoint})"
        assert provider.get_name() == expected_name

    def test_get_name_with_different_endpoints(self):
        """Test get_name() with different endpoint formats."""
        endpoints = [
            "https://example.com/stac/v1",
            "http://localhost:8000",
            "https://very-long-domain-name.example.org/api/stac/version/1.0.0",
        ]

        for endpoint in endpoints:
            provider = GenericProvider(endpoint)
            assert provider.get_name() == f"Generic STAC ({endpoint})"

    def test_get_default_endpoint_returns_provided_endpoint(self):
        """Test that get_default_endpoint() returns provided endpoint."""
        endpoint = "https://example.com/stac/v1"
        provider = GenericProvider(endpoint)

        assert provider.get_default_endpoint() == endpoint

    def test_get_default_endpoint_consistency(self):
        """Test get_default_endpoint() consistency across calls."""
        endpoint = "https://example.com/stac/v1"
        provider = GenericProvider(endpoint)

        # Should return same value on multiple calls
        assert provider.get_default_endpoint() == endpoint
        assert provider.get_default_endpoint() == endpoint
        assert provider.get_default_endpoint() == provider.endpoint

    def test_sign_items_is_noop_with_single_item(self):
        """Test that sign_items() is no-op with single STAC item."""
        provider = GenericProvider("https://example.com/stac/v1")

        # Create mock STAC item
        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item_001"
        mock_item.assets = {"B04": Mock(href="https://example.com/data.tif")}

        # sign_items should return exact same object
        result = provider.sign_items(mock_item)
        assert result is mock_item  # Same object reference
        assert result == mock_item

    def test_sign_items_is_noop_with_item_list(self):
        """Test that sign_items() is no-op with list of items."""
        provider = GenericProvider("https://example.com/stac/v1")

        # Create mock STAC items
        mock_items = []
        for i in range(3):
            mock_item = Mock(spec=pystac.Item)
            mock_item.id = f"test_item_{i:03d}"
            mock_item.assets = {"B04": Mock(href=f"https://example.com/data_{i}.tif")}
            mock_items.append(mock_item)

        # sign_items should return exact same list
        result = provider.sign_items(mock_items)
        assert result is mock_items  # Same object reference
        assert result == mock_items
        assert len(result) == 3

    def test_sign_items_is_noop_with_item_collection(self):
        """Test that sign_items() is no-op with ItemCollection."""
        provider = GenericProvider("https://example.com/stac/v1")

        # Create mock ItemCollection
        mock_collection = Mock()
        mock_collection.type = "FeatureCollection"

        # sign_items should return exact same collection
        result = provider.sign_items(mock_collection)
        assert result is mock_collection  # Same object reference
        assert result == mock_collection

    def test_sign_items_preserves_data_integrity(self):
        """Test that sign_items() preserves all data without modification."""
        provider = GenericProvider("https://example.com/stac/v1")

        # Create complex mock item with nested data
        original_href = "https://example.com/complex/path/data.tif"
        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "complex_test_item"
        mock_item.collection_id = "test-collection"
        mock_item.datetime = datetime(2024, 8, 15, 10, 30, 0)
        mock_item.bbox = [10.0, 59.0, 11.0, 60.0]
        mock_item.geometry = {
            "type": "Polygon",
            "coordinates": [
                [[10.0, 59.0], [11.0, 59.0], [11.0, 60.0], [10.0, 60.0], [10.0, 59.0]]
            ],
        }
        mock_item.properties = {
            "datetime": "2024-08-15T10:30:00Z",
            "eo:cloud_cover": 15.5,
            "platform": "test-satellite",
        }
        mock_item.assets = {
            "B04": Mock(href=original_href, title="Red Band"),
            "metadata": Mock(href="https://example.com/metadata.xml"),
        }

        # Apply signing
        result = provider.sign_items(mock_item)

        # Verify all data is preserved exactly
        assert result is mock_item
        assert result.id == "complex_test_item"
        assert result.collection_id == "test-collection"
        assert result.datetime == datetime(2024, 8, 15, 10, 30, 0)
        assert result.bbox == [10.0, 59.0, 11.0, 60.0]
        assert result.properties["eo:cloud_cover"] == 15.5
        assert result.assets["B04"].href == original_href  # Unchanged
        assert result.assets["metadata"].href == "https://example.com/metadata.xml"

    def test_sign_items_with_none(self):
        """Test sign_items behavior with None input."""
        provider = GenericProvider("https://example.com/stac/v1")

        result = provider.sign_items(None)
        assert result is None

    def test_sign_items_with_empty_list(self):
        """Test sign_items behavior with empty list."""
        provider = GenericProvider("https://example.com/stac/v1")

        empty_list = []
        result = provider.sign_items(empty_list)
        assert result is empty_list
        assert len(result) == 0


class TestGenericProviderIntegration:
    """Test integration of GenericProvider with MspcClient and query flow."""

    @pytest.fixture
    def mock_stac_client(self):
        """Mock STAC client with collections and search capabilities."""
        mock_client = Mock(spec=Client)

        # Mock collections
        mock_collection = Mock()
        mock_collection.to_dict.return_value = {
            "id": "test-collection",
            "title": "Test Collection",
            "description": "Test collection for generic provider",
            "license": "CC0-1.0",
            "extent": {
                "spatial": {"bbox": [[-180, -90, 180, 90]]},
                "temporal": {
                    "interval": [["2020-01-01T00:00:00Z", "2024-12-31T23:59:59Z"]]
                },
            },
        }
        mock_client.get_collections.return_value = [mock_collection]
        mock_client.get_collection.return_value = mock_collection

        # Mock search
        mock_search = Mock()
        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item_001"
        mock_item.collection_id = "test-collection"
        mock_item.datetime = datetime(2024, 8, 15, 10, 30, 0)
        mock_item.bbox = [10.0, 59.0, 11.0, 60.0]
        mock_item.assets = {"data": Mock(href="https://example.com/data.tif")}

        mock_search.items.return_value = [mock_item]
        mock_search.item_collection.return_value = [mock_item]
        mock_client.search.return_value = mock_search

        return mock_client

    @pytest.fixture
    def generic_client(self):
        """MspcClient configured with generic provider."""
        return MspcClient(endpoint="https://example-stac.com/v1")

    def test_client_uses_generic_provider(self, generic_client):
        """Test that client correctly uses GenericProvider."""
        assert isinstance(generic_client.provider, GenericProvider)
        assert generic_client.endpoint == "https://example-stac.com/v1"
        assert (
            generic_client.provider.get_name()
            == "Generic STAC (https://example-stac.com/v1)"
        )

    @patch("pystac_client.Client.open")
    def test_get_collections_with_generic_provider(
        self, mock_client_open, generic_client, mock_stac_client
    ):
        """Test collections retrieval with GenericProvider."""
        mock_client_open.return_value = mock_stac_client

        collections = generic_client.get_collections()

        assert len(collections) == 1
        assert collections[0]["id"] == "test-collection"
        assert collections[0]["title"] == "Test Collection"

    @patch("pystac_client.Client.open")
    def test_search_flow_with_generic_provider(
        self, mock_client_open, generic_client, mock_stac_client
    ):
        """Test complete search flow with GenericProvider."""
        mock_client_open.return_value = mock_stac_client

        # Create query
        query = generic_client.search_collection("test-collection")

        # Verify query is created with generic provider
        assert isinstance(query, MspcQuery)
        assert query.provider is generic_client.provider
        assert isinstance(query.provider, GenericProvider)

    @patch("pystac_client.Client.open")
    def test_no_authentication_applied(
        self, mock_client_open, generic_client, mock_stac_client
    ):
        """Test that no authentication/signing is applied with GenericProvider."""
        mock_client_open.return_value = mock_stac_client

        # Set the underlying _client directly to avoid property issues
        generic_client._client = mock_stac_client

        # Create mock items with original URLs
        mock_item = Mock(spec=pystac.Item)
        original_href = "https://example.com/data.tif"
        mock_item.assets = {"data": Mock(href=original_href)}

        # Mock search results
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_item]
        mock_stac_client.search.return_value = mock_search

        # Create query and execute search
        query = generic_client.search_collection("test-collection")
        items = query.search()

        # Verify no signing occurred (URLs unchanged)
        assert len(items) == 1
        assert items[0].assets["data"].href == original_href  # Unchanged

    def test_provider_fallback_behavior(self):
        """Test provider fallback behavior for unknown endpoints."""
        unknown_endpoints = [
            "https://unknown-stac.example.org/v1",
            "http://localhost:9000/stac",
            "https://research-institute.edu/stac-api",
        ]

        for endpoint in unknown_endpoints:
            client = MspcClient(endpoint=endpoint)
            assert isinstance(client.provider, GenericProvider)
            assert client.provider.get_default_endpoint() == endpoint
            assert f"({endpoint})" in client.provider.get_name()


class TestEdgeCasesAndErrors:
    """Test edge cases and error conditions for GenericProvider."""

    def test_generic_provider_with_empty_endpoint(self):
        """Test GenericProvider behavior with empty endpoint."""
        provider = GenericProvider("")

        assert provider.endpoint == ""
        assert provider.get_default_endpoint() == ""
        assert provider.get_name() == "Generic STAC ()"

    def test_generic_provider_with_whitespace_endpoint(self):
        """Test GenericProvider behavior with whitespace endpoint."""
        endpoint = "  https://example.com/stac  "
        provider = GenericProvider(endpoint)

        assert provider.endpoint == endpoint  # Preserves whitespace
        assert provider.get_default_endpoint() == endpoint
        assert provider.get_name() == f"Generic STAC ({endpoint})"

    def test_generic_provider_with_special_characters(self):
        """Test GenericProvider with special characters in endpoint."""
        endpoint = "https://api.example.com/stac/v1?param=value&other=123"
        provider = GenericProvider(endpoint)

        assert provider.endpoint == endpoint
        assert provider.get_default_endpoint() == endpoint
        assert provider.get_name() == f"Generic STAC ({endpoint})"

    def test_sign_items_with_various_types(self):
        """Test sign_items with various input types."""
        provider = GenericProvider("https://example.com/stac/v1")

        test_inputs = [
            "string_input",
            123,
            {"key": "value"},
            [1, 2, 3],
            True,
            False,
        ]

        for test_input in test_inputs:
            result = provider.sign_items(test_input)
            assert result is test_input  # Should return exactly the same object

    @patch("pystac_client.Client.open")
    def test_connection_failure_with_generic_provider(self, mock_client_open):
        """Test connection failure handling with GenericProvider."""
        mock_client_open.side_effect = Exception("Connection failed")

        client = MspcClient(endpoint="https://unreachable.example.com/stac/v1")

        with pytest.raises(MspcConnectionError) as exc_info:
            client.connect()

        assert "Failed to connect" in str(exc_info.value)
        assert "https://unreachable.example.com/stac/v1" in str(exc_info.value)

    def test_provider_inheritance_structure(self):
        """Test that GenericProvider properly inherits from StacProvider."""
        provider = GenericProvider("https://example.com/stac/v1")

        assert isinstance(provider, StacProvider)
        assert hasattr(provider, "sign_items")
        assert hasattr(provider, "get_default_endpoint")
        assert hasattr(provider, "get_name")
        assert callable(provider.sign_items)
        assert callable(provider.get_default_endpoint)
        assert callable(provider.get_name)


class TestUrlFormatHandling:
    """Test GenericProvider with various URL formats."""

    @pytest.mark.parametrize(
        "endpoint,expected_provider",
        [
            # HTTP vs HTTPS
            ("http://example.com/stac/v1", GenericProvider),
            ("https://example.com/stac/v1", GenericProvider),
            # Different ports
            ("http://localhost:8000", GenericProvider),
            ("https://api.example.com:443/stac", GenericProvider),
            ("http://dev.example.com:3000/api/stac/v1", GenericProvider),
            # Different paths
            ("https://example.com/", GenericProvider),
            ("https://example.com/api", GenericProvider),
            ("https://example.com/api/stac", GenericProvider),
            ("https://example.com/api/stac/v1", GenericProvider),
            ("https://example.com/very/deep/path/to/stac/api", GenericProvider),
            # Subdomains
            ("https://stac.example.com", GenericProvider),
            ("https://api.stac.example.com/v1", GenericProvider),
            ("https://geo.data.example.org/stac", GenericProvider),
            # Special Microsoft cases (should use PlanetaryComputerProvider)
            (
                "https://planetarycomputer.microsoft.com/api/stac/v1",
                PlanetaryComputerProvider,
            ),
            (
                "https://planetarycomputer.microsoft.com/custom",
                PlanetaryComputerProvider,
            ),
            (
                "https://dev.planetarycomputer.microsoft.com/api",
                PlanetaryComputerProvider,
            ),
        ],
    )
    def test_url_format_provider_detection(self, endpoint, expected_provider):
        """Test provider detection with various URL formats."""
        client = MspcClient(endpoint=endpoint)
        assert isinstance(client.provider, expected_provider)

    def test_generic_provider_name_formats(self):
        """Test GenericProvider name generation with different URL formats."""
        test_cases = [
            ("https://example.com", "Generic STAC (https://example.com)"),
            ("http://localhost:8000", "Generic STAC (http://localhost:8000)"),
            (
                "https://very-long-domain-name.example.org/api/stac/v1",
                "Generic STAC (https://very-long-domain-name.example.org/api/stac/v1)",
            ),
        ]

        for endpoint, expected_name in test_cases:
            provider = GenericProvider(endpoint)
            assert provider.get_name() == expected_name


class TestMockStacIntegration:
    """Test integration with mock STAC API responses."""

    @pytest.fixture
    def mock_stac_api_response(self):
        """Mock comprehensive STAC API response."""
        return {
            "stac_version": "1.0.0",
            "type": "Catalog",
            "id": "test-catalog",
            "title": "Test STAC Catalog",
            "description": "Mock STAC catalog for testing",
            "links": [
                {"rel": "self", "href": "https://example.com/stac/v1"},
                {
                    "rel": "collections",
                    "href": "https://example.com/stac/v1/collections",
                },
            ],
        }

    @pytest.fixture
    def mock_collections_response(self):
        """Mock STAC collections response."""
        return [
            {
                "id": "landsat-8",
                "title": "Landsat 8",
                "description": "Landsat 8 imagery",
                "license": "CC0-1.0",
                "extent": {
                    "spatial": {"bbox": [[-180, -90, 180, 90]]},
                    "temporal": {"interval": [["2013-01-01T00:00:00Z", None]]},
                },
            },
            {
                "id": "sentinel-2",
                "title": "Sentinel-2",
                "description": "Sentinel-2 imagery",
                "license": "CC-BY-4.0",
                "extent": {
                    "spatial": {"bbox": [[-180, -90, 180, 90]]},
                    "temporal": {"interval": [["2015-01-01T00:00:00Z", None]]},
                },
            },
        ]

    @pytest.fixture
    def mock_search_response(self):
        """Mock STAC search response with items."""
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "stac_version": "1.0.0",
                    "id": "test_item_001",
                    "collection": "landsat-8",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [10.0, 59.0],
                                [11.0, 59.0],
                                [11.0, 60.0],
                                [10.0, 60.0],
                                [10.0, 59.0],
                            ]
                        ],
                    },
                    "bbox": [10.0, 59.0, 11.0, 60.0],
                    "properties": {
                        "datetime": "2024-08-15T10:30:00Z",
                        "eo:cloud_cover": 5.2,
                        "platform": "landsat-8",
                    },
                    "assets": {
                        "B4": {
                            "href": "https://example.com/landsat8/B4.tif",
                            "type": "image/tiff; application=geotiff",
                            "title": "Red Band",
                        },
                        "B5": {
                            "href": "https://example.com/landsat8/B5.tif",
                            "type": "image/tiff; application=geotiff",
                            "title": "Near Infrared Band",
                        },
                    },
                }
            ],
        }

    @patch("pystac_client.Client.open")
    def test_mock_search_with_no_authentication(
        self, mock_client_open, mock_search_response
    ):
        """Test search execution with no authentication applied."""
        # Set up mock client
        mock_client = Mock(spec=Client)
        mock_search = Mock()

        # Mock collections to allow connection
        mock_client.get_collections.return_value = iter([])  # Empty but iterable

        # Create mock items from search response
        mock_items = []
        for feature in mock_search_response["features"]:
            mock_item = Mock(spec=pystac.Item)
            mock_item.id = feature["id"]
            mock_item.collection_id = feature["collection"]
            mock_item.properties = feature["properties"]

            # Mock assets with original URLs
            mock_assets = {}
            for asset_key, asset_data in feature["assets"].items():
                mock_asset = Mock()
                mock_asset.href = asset_data["href"]
                mock_asset.title = asset_data["title"]
                mock_assets[asset_key] = mock_asset
            mock_item.assets = mock_assets
            mock_items.append(mock_item)

        mock_search.item_collection.return_value = mock_items
        mock_client.search.return_value = mock_search
        mock_client_open.return_value = mock_client

        # Create client
        client = MspcClient(endpoint="https://example.com/stac/v1")

        # Set the underlying _client directly to avoid property issues
        client._client = mock_client

        query = client.search_collection("landsat-8")

        # Execute the actual search method (which will use our mock)
        results = query.search()

        # Verify no authentication was applied (URLs unchanged)
        assert len(results) == 1
        item = results[0]
        assert item.assets["B4"].href == "https://example.com/landsat8/B4.tif"
        assert item.assets["B5"].href == "https://example.com/landsat8/B5.tif"

        # URLs should not contain authentication tokens
        for asset in item.assets.values():
            assert "sig=" not in asset.href  # No SAS tokens
            assert "token=" not in asset.href  # No auth tokens
            assert "access_token=" not in asset.href  # No access tokens

    def test_provider_comparison_with_planetary_computer(self):
        """Test that GenericProvider behavior differs from PlanetaryComputerProvider."""
        # Create both providers
        generic_provider = GenericProvider("https://example.com/stac/v1")
        pc_provider = PlanetaryComputerProvider()

        # Compare names
        assert "Generic STAC" in generic_provider.get_name()
        assert "Microsoft Planetary Computer" == pc_provider.get_name()

        # Compare endpoints
        assert generic_provider.get_default_endpoint() == "https://example.com/stac/v1"
        assert (
            pc_provider.get_default_endpoint()
            == "https://planetarycomputer.microsoft.com/api/stac/v1"
        )

        # Create mock item for signing comparison
        mock_item = Mock(spec=pystac.Item)
        mock_item.assets = {"B04": Mock(href="https://example.com/data.tif")}

        # Generic provider should not modify items (no-op)
        generic_result = generic_provider.sign_items(mock_item)
        assert generic_result is mock_item  # Same object reference

        # This test demonstrates the difference without actually calling PC signing
        # (which requires the planetary_computer package and network calls)
        assert (
            generic_provider.sign_items != pc_provider.sign_items
        )  # Different methods
