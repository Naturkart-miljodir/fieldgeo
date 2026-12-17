"""Tests for the client module.

This module contains comprehensive tests for the MspcClient class,
including connection handling, collections retrieval, query creation,
and caching functionality as specified in section 13.3.1.
"""

import pytest
from unittest.mock import Mock, patch
from pystac_client import Client

from mspc.client import MspcClient
from mspc.query import MspcQuery
from mspc.exceptions import MspcConnectionError


class TestMspcClient:
    """Test suite for MspcClient class."""

    def test_init_default_values(self):
        """Test initialization with default values."""
        client = MspcClient()
        assert client.endpoint == MspcClient.DEFAULT_ENDPOINT
        assert client._client is None
        assert hasattr(client, "provider")  # Should have a provider

    def test_init_custom_values(self):
        """Test initialization with custom values."""
        custom_endpoint = "https://custom-stac.example.com/v1"

        client = MspcClient(endpoint=custom_endpoint)

        assert client.endpoint == custom_endpoint
        assert client._client is None
        assert hasattr(client, "provider")  # Should have a provider

    def test_init_creates_provider(self):
        """Test that initialization creates the correct provider."""
        # Test Microsoft Planetary Computer detection
        mpc_client = MspcClient("https://planetarycomputer.microsoft.com/api/stac/v1")
        assert "Microsoft" in mpc_client.provider.get_name()

        # Test generic provider for other endpoints
        generic_client = MspcClient("https://stac.example.com/v1")
        assert "Generic" in generic_client.provider.get_name()

    def test_init_default_endpoint(self):
        """Test initialization with default endpoint."""
        client = MspcClient()
        assert client.endpoint == MspcClient.DEFAULT_ENDPOINT
        assert "Microsoft" in client.provider.get_name()

    @patch("mspc.client.Client.open")
    def test_connect_success(self, mock_client_open):
        """Test successful connection to STAC API."""
        # Mock the client
        mock_client = Mock(spec=Client)
        mock_client_open.return_value = mock_client

        # Also mock the cached_get_collections call in connect
        with patch("mspc.catalog.cached_get_collections") as mock_cached:
            mock_cached.return_value = [{"id": "test-collection"}]

            client = MspcClient()
            client.connect()

            assert client._client == mock_client
            mock_client_open.assert_called_once_with(client.endpoint)

    @patch("mspc.client.Client.open")
    def test_connect_failure(self, mock_client_open):
        """Test connection failure handling."""
        mock_client_open.side_effect = Exception("Connection failed")

        client = MspcClient()

        with pytest.raises(MspcConnectionError) as exc_info:
            client.connect()

        assert "Failed to connect" in str(exc_info.value)
        assert "Connection failed" in str(exc_info.value)

    @patch("mspc.client.Client.open")
    def test_client_property_auto_connects(self, mock_client_open):
        """Test that client property auto-connects when needed."""
        mock_client = Mock(spec=Client)
        mock_client_open.return_value = mock_client

        with patch("mspc.catalog.cached_get_collections") as mock_cached:
            mock_cached.return_value = [{"id": "test-collection"}]

            client = MspcClient()
            assert client._client is None

            # Access client property should trigger connection
            result_client = client.client

            assert result_client == mock_client
            assert client._client == mock_client
            mock_client_open.assert_called_once()

    @patch("mspc.client.Client.open")
    def test_client_property_returns_existing(self, mock_client_open):
        """Test that client property returns existing connection."""
        mock_client = Mock(spec=Client)
        mock_collection = Mock()
        mock_client.get_collections.return_value = [mock_collection]
        mock_client_open.return_value = mock_client

        client = MspcClient()
        client.connect()

        # Second access should not trigger new connection
        result_client = client.client

        assert result_client == mock_client
        mock_client_open.assert_called_once()  # Only called once

    def test_get_collections_exists(self):
        """Test that get_collections method exists and returns list."""
        client = MspcClient()
        # Just verify the method exists and returns a list (uses real cache)
        result = client.get_collections()
        assert isinstance(result, list)

    def test_search_collection_returns_query(self):
        """Test search_collection returns MspcQuery instance."""
        with patch("mspc.client.MspcClient.client") as mock_client:
            client = MspcClient()

            result = client.search_collection("sentinel-2-l2a")

            assert isinstance(result, MspcQuery)
            # Verify the query was initialized with the client and collection
            assert result._client == mock_client
            assert result._search_params["collections"] == ["sentinel-2-l2a"]

    def test_filter_by_geometry_returns_query(self):
        """Test filter_by_geometry returns MspcQuery with geometry filter."""
        with patch("mspc.client.MspcClient.client") as mock_client:
            client = MspcClient()
            geometry = [10.7522, 59.9139]  # Oslo coordinates

            result = client.filter_by_geometry(geometry)

            assert isinstance(result, MspcQuery)
            assert result._client == mock_client
            # Verify geometry filter was applied
            assert "intersects" in result._search_params
            expected_geometry = {"type": "Point", "coordinates": [10.7522, 59.9139]}
            assert result._search_params["intersects"] == expected_geometry

    def test_filter_by_time_returns_query(self):
        """Test filter_by_time returns MspcQuery with temporal filter."""
        with patch("mspc.client.MspcClient.client") as mock_client:
            client = MspcClient()
            start_date = "2024-01-01"
            end_date = "2024-12-31"

            result = client.filter_by_time(start_date, end_date)

            assert isinstance(result, MspcQuery)
            assert result._client == mock_client
            # Verify temporal filter was applied
            assert "datetime" in result._search_params
            assert result._search_params["datetime"] == "2024-01-01/2024-12-31"

    def test_search_collection_with_provider(self):
        """Test search_collection uses correct provider."""
        with patch("mspc.catalog.cached_get_collections"):  # Prevent real API calls
            with patch("mspc.query.MspcQuery") as mock_query_class:
                client = MspcClient()

                result = client.search_collection("test-collection")

                # Should create query with client, collection_id, and provider
                mock_query_class.assert_called_once()
                call_args = mock_query_class.call_args
                # Positional args: (self.client, collection_id, provider=self.provider)
                assert call_args[0][1] == "test-collection"  # Second positional arg
                assert call_args[1]["provider"] == client.provider  # Keyword arg

    def test_multiple_clients_different_endpoints(self):
        """Test multiple clients with different endpoints."""
        client1 = MspcClient("https://stac1.example.com/v1")
        client2 = MspcClient("https://stac2.example.com/v1")

        assert client1.endpoint != client2.endpoint
        assert client1.provider != client2.provider

    def test_client_initialization_logging(self):
        """Test that client initialization logs correctly."""
        with patch("loguru.logger.debug") as mock_debug:
            client = MspcClient("https://test.example.com/v1")

            # Should log initialization with endpoint and provider
            mock_debug.assert_called()
            log_call = mock_debug.call_args[0][0]
            assert "Initialized MspcClient" in log_call
            assert "https://test.example.com/v1" in log_call
