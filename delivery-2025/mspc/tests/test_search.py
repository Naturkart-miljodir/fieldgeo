"""Tests for the search module.

This module contains comprehensive tests for the MspcDatasetSearch class,
including all public methods and license information handling as specified
in section 2.3.
"""

import pytest
from unittest.mock import Mock, patch
from pystac_client import Client

from mspc.search import MspcDatasetSearch
from mspc.exceptions import MspcConnectionError, MspcQueryError


class TestMspcDatasetSearch:
    """Test suite for MspcDatasetSearch class."""

    def test_init_default_endpoint(self):
        """Test initialization with default endpoint."""
        search = MspcDatasetSearch()
        assert search.endpoint == MspcDatasetSearch.DEFAULT_ENDPOINT
        assert search._client is None
        assert search._collections_cache is None

    def test_init_custom_endpoint(self):
        """Test initialization with custom endpoint."""
        custom_endpoint = "https://custom-stac.example.com/v1"
        search = MspcDatasetSearch(endpoint=custom_endpoint)
        assert search.endpoint == custom_endpoint

    @patch("mspc.search.Client.open")
    def test_get_client_success(self, mock_client_open):
        """Test successful client connection."""
        # Mock the client and collections response
        mock_client = Mock(spec=Client)
        mock_client.get_collections.return_value = [Mock() for _ in range(5)]
        mock_client_open.return_value = mock_client

        search = MspcDatasetSearch()
        client = search._get_client()

        assert client == mock_client
        assert search._client == mock_client
        mock_client_open.assert_called_once_with(search.endpoint)
        mock_client.get_collections.assert_called_once()

    @patch("mspc.search.Client.open")
    def test_get_client_connection_error(self, mock_client_open):
        """Test client connection failure."""
        mock_client_open.side_effect = Exception("Connection failed")

        search = MspcDatasetSearch()

        with pytest.raises(MspcConnectionError) as exc_info:
            search._get_client()

        assert "Failed to connect" in str(exc_info.value)
        assert "Connection failed" in str(exc_info.value)

    def test_matches_keyword(self):
        """Test keyword matching functionality."""
        search = MspcDatasetSearch()

        # Test collection with various metadata
        collection = {
            "id": "sentinel-2-l2a",
            "title": "Sentinel-2 Level 2A",
            "description": "Optical imagery from Sentinel satellites",
            "keywords": ["optical", "satellite", "ESA"],
            "providers": [{"name": "European Space Agency"}],
        }

        # Test positive matches
        assert search._matches_keyword(collection, "sentinel") is True
        assert (
            search._matches_keyword(collection, "SENTINEL") is True
        )  # Case insensitive
        assert search._matches_keyword(collection, "optical") is True
        assert search._matches_keyword(collection, "Level 2A") is True
        assert search._matches_keyword(collection, "satellite") is True
        assert search._matches_keyword(collection, "ESA") is True
        assert search._matches_keyword(collection, "European") is True

        # Test negative matches
        assert search._matches_keyword(collection, "landsat") is False
        assert search._matches_keyword(collection, "nonexistent") is False

    def test_matches_type(self):
        """Test collection type matching."""
        search = MspcDatasetSearch()

        # Test optical collection
        optical_collection = {
            "id": "sentinel-2-l2a",
            "keywords": ["optical", "multispectral"],
        }

        assert search._matches_type(optical_collection, "optical") is True
        assert search._matches_type(optical_collection, "sar") is False

        # Test SAR collection
        sar_collection = {"id": "sentinel-1-grd", "keywords": ["sar", "radar"]}

        assert search._matches_type(sar_collection, "sar") is True
        assert search._matches_type(sar_collection, "optical") is False

        # Test unknown type
        assert search._matches_type(optical_collection, "unknown_type") is False

    def test_extract_temporal_extent(self):
        """Test temporal extent extraction."""
        search = MspcDatasetSearch()

        # Test valid temporal extent
        collection = {
            "extent": {
                "temporal": {
                    "interval": [["2020-01-01T00:00:00Z", "2023-12-31T23:59:59Z"]]
                }
            }
        }

        result = search._extract_temporal_extent(collection)
        assert result is not None
        assert result["start"] == "2020-01-01T00:00:00Z"
        assert result["end"] == "2023-12-31T23:59:59Z"

        # Test missing temporal extent
        collection_no_extent = {"extent": {}}
        result = search._extract_temporal_extent(collection_no_extent)
        assert result is None

        # Test malformed temporal extent
        collection_malformed = {"extent": {"temporal": {"interval": []}}}
        result = search._extract_temporal_extent(collection_malformed)
        assert result is None

    def test_extract_spatial_extent(self):
        """Test spatial extent extraction."""
        search = MspcDatasetSearch()

        # Test valid spatial extent
        collection = {"extent": {"spatial": {"bbox": [[-180.0, -90.0, 180.0, 90.0]]}}}

        result = search._extract_spatial_extent(collection)
        assert result is not None
        assert result["west"] == -180.0
        assert result["south"] == -90.0
        assert result["east"] == 180.0
        assert result["north"] == 90.0

        # Test missing spatial extent
        collection_no_extent = {"extent": {}}
        result = search._extract_spatial_extent(collection_no_extent)
        assert result is None

    def test_determine_access_type(self):
        """Test access type determination."""
        search = MspcDatasetSearch()

        # Test known public collection
        sentinel_collection = {"id": "sentinel-2-l2a"}
        assert search._determine_access_type(sentinel_collection) == "public"

        landsat_collection = {"id": "landsat-c2-l2"}
        assert search._determine_access_type(landsat_collection) == "public"

        # Test collection with known public provider
        nasa_collection = {"id": "custom-collection", "providers": [{"name": "NASA"}]}
        assert search._determine_access_type(nasa_collection) == "public"

        # Test collection with authentication link
        auth_collection = {
            "id": "private-collection",
            "links": [{"href": "https://example.com/authenticate"}],
        }
        assert search._determine_access_type(auth_collection) == "login_required"

    def test_standardize_license(self):
        """Test license standardization."""
        search = MspcDatasetSearch()

        # Test CC0 variations
        assert search._standardize_license("CC0", "test") == "CC0"
        assert search._standardize_license("cc0", "test") == "CC0"
        assert search._standardize_license("public domain", "test") == "CC0"

        # Test CC-BY variations
        assert search._standardize_license("CC-BY-4.0", "test") == "CC-BY-4.0"
        assert search._standardize_license("cc by 4.0", "test") == "CC-BY-4.0"
        assert (
            search._standardize_license("Creative Commons Attribution", "test")
            == "CC-BY-4.0"
        )

        # Test MIT license
        assert search._standardize_license("MIT", "test") == "MIT"
        assert search._standardize_license("mit", "test") == "MIT"

        # Test commercial license
        assert search._standardize_license("Commercial", "test") == "Commercial"
        assert search._standardize_license("proprietary", "test") == "Commercial"

        # Test collection-specific inference
        assert search._standardize_license("", "sentinel-2-l2a") == "CC0"
        assert search._standardize_license("", "landsat-c2-l2") == "CC0"
        assert search._standardize_license("", "planet-scope") == "Commercial"

        # Test unknown license
        assert search._standardize_license("", "unknown-collection") == "Unknown"
        assert search._standardize_license("Custom License", "test") == "Custom License"

    def test_requires_attribution(self):
        """Test attribution requirement determination."""
        search = MspcDatasetSearch()

        # Test licenses that require attribution
        collection = {"description": "Test collection"}
        assert search._requires_attribution("CC-BY-4.0", collection) is True
        assert search._requires_attribution("MIT", collection) is True
        assert search._requires_attribution("Commercial", collection) is True

        # Test licenses that don't require attribution
        assert search._requires_attribution("CC0", collection) is False
        assert search._requires_attribution("Public Domain", collection) is False

        # Test explicit attribution in description
        attribution_collection = {
            "description": "Please provide attribution when using this data"
        }
        assert search._requires_attribution("Unknown", attribution_collection) is True

        cite_collection = {"description": "Cite this dataset in your publications"}
        assert search._requires_attribution("Unknown", cite_collection) is True

    def test_extract_license_url(self):
        """Test license URL extraction."""
        search = MspcDatasetSearch()

        # Test license link with 'license' rel
        collection = {
            "links": [
                {
                    "rel": "license",
                    "href": "https://creativecommons.org/licenses/by/4.0/",
                },
                {"rel": "self", "href": "https://example.com/collection"},
            ]
        }

        result = search._extract_license_url(collection)
        assert result == "https://creativecommons.org/licenses/by/4.0/"

        # Test license URL in href
        collection_href = {
            "links": [{"rel": "related", "href": "https://opensource.org/licenses/MIT"}]
        }

        result = search._extract_license_url(collection_href)
        assert result == "https://opensource.org/licenses/MIT"

        # Test no license URL
        collection_no_license = {
            "links": [{"rel": "self", "href": "https://example.com/collection"}]
        }

        result = search._extract_license_url(collection_no_license)
        assert result == ""

    def test_extract_usage_restrictions(self):
        """Test usage restrictions extraction."""
        search = MspcDatasetSearch()

        # Test restrictions in description
        collection_with_restrictions = {
            "description": "This dataset is for research only. Commercial use is prohibited.",
            "providers": [],
        }

        result = search._extract_usage_restrictions(collection_with_restrictions)
        assert "research only" in result.lower()

        # Test provider terms
        collection_with_provider_terms = {
            "description": "Test collection",
            "providers": [
                {
                    "name": "Test Provider",
                    "description": "See terms and conditions for usage restrictions",
                }
            ],
        }

        result = search._extract_usage_restrictions(collection_with_provider_terms)
        assert "Test Provider" in result

        # Test no restrictions
        collection_no_restrictions = {
            "description": "Free to use dataset",
            "providers": [],
        }

        result = search._extract_usage_restrictions(collection_no_restrictions)
        assert result == ""

    def test_get_license_info_complete(self):
        """Test complete license information extraction."""
        search = MspcDatasetSearch()

        # Test comprehensive collection with license info
        collection = {
            "id": "sentinel-2-l2a",
            "license": "CC-BY-4.0",
            "description": "Satellite imagery data. Attribution required for commercial use.",
            "providers": [{"name": "ESA"}],
            "links": [
                {
                    "rel": "license",
                    "href": "https://creativecommons.org/licenses/by/4.0/",
                }
            ],
        }

        result = search.get_license_info(collection)

        assert result["access_type"] == "public"
        assert result["license"] == "CC-BY-4.0"
        assert result["license_url"] == "https://creativecommons.org/licenses/by/4.0/"
        assert result["attribution_required"] is True
        assert "commercial use" in result["usage_restrictions"].lower()

    def test_get_license_info_defaults(self):
        """Test license info with missing data returns defaults."""
        search = MspcDatasetSearch()

        # Test empty collection
        empty_collection = {}

        result = search.get_license_info(empty_collection)

        assert result["access_type"] == "public"  # Default for MSPC endpoint
        assert result["license"] == "Unknown"
        assert result["license_url"] == ""
        assert result["attribution_required"] is False
        assert result["usage_restrictions"] == ""

    @patch("mspc.search.MspcDatasetSearch._get_all_collections")
    def test_search_collections_basic(self, mock_get_collections):
        """Test basic collection search functionality."""
        search = MspcDatasetSearch()

        # Mock collections data
        mock_collections = [
            {
                "id": "sentinel-2-l2a",
                "title": "Sentinel-2 Level 2A",
                "description": "Optical satellite imagery",
                "keywords": ["optical", "satellite"],
                "providers": [{"name": "ESA"}],
                "extent": {
                    "temporal": {
                        "interval": [["2020-01-01T00:00:00Z", "2023-12-31T23:59:59Z"]]
                    },
                    "spatial": {"bbox": [[-180, -90, 180, 90]]},
                },
            },
            {
                "id": "landsat-c2-l2",
                "title": "Landsat Collection 2 Level 2",
                "description": "Multispectral imagery",
                "keywords": ["optical", "multispectral"],
                "providers": [{"name": "USGS"}],
                "extent": {
                    "temporal": {
                        "interval": [["2020-01-01T00:00:00Z", "2023-12-31T23:59:59Z"]]
                    },
                    "spatial": {"bbox": [[-180, -90, 180, 90]]},
                },
            },
        ]
        mock_get_collections.return_value = mock_collections

        # Test search without filters
        results = search.search_collections(show_license=False)
        assert len(results) == 2
        assert results[0]["id"] == "sentinel-2-l2a"
        assert results[1]["id"] == "landsat-c2-l2"

        # Test keyword search
        results = search.search_collections(keyword="sentinel", show_license=False)
        assert len(results) == 1
        assert results[0]["id"] == "sentinel-2-l2a"

        # Test type filter
        results = search.search_collections(
            collection_type="optical", show_license=False
        )
        assert len(results) == 2

        # Test max results
        results = search.search_collections(max_results=1, show_license=False)
        assert len(results) == 1

    @patch("mspc.search.MspcDatasetSearch._get_all_collections")
    def test_search_collections_with_license(self, mock_get_collections):
        """Test collection search with license information."""
        search = MspcDatasetSearch()

        # Mock single collection
        mock_collections = [
            {
                "id": "sentinel-2-l2a",
                "title": "Sentinel-2 Level 2A",
                "description": "Test collection",
                "keywords": [],
                "providers": [],
                "extent": {},
            }
        ]
        mock_get_collections.return_value = mock_collections

        with patch.object(search, "get_license_info") as mock_license:
            mock_license.return_value = {
                "access_type": "public",
                "license": "CC0",
                "license_url": "",
                "attribution_required": False,
                "usage_restrictions": "",
            }

            results = search.search_collections(show_license=True)

            assert len(results) == 1
            assert "license_info" in results[0]
            assert results[0]["license_info"]["license"] == "CC0"
            mock_license.assert_called_once()

    @patch("mspc.search.MspcDatasetSearch._get_all_collections")
    def test_list_popular_collections(self, mock_get_collections):
        """Test popular collections listing."""
        search = MspcDatasetSearch()

        # Mock collections including popular ones
        mock_collections = [
            {
                "id": "sentinel-2-l2a",
                "title": "Sentinel-2 Level 2A",
                "description": "Test",
                "keywords": [],
                "providers": [],
                "extent": {},
            },
            {
                "id": "landsat-c2-l2",
                "title": "Landsat Collection 2 Level 2",
                "description": "Test",
                "keywords": [],
                "providers": [],
                "extent": {},
            },
            {
                "id": "unknown-collection",
                "title": "Unknown",
                "description": "Test",
                "keywords": [],
                "providers": [],
                "extent": {},
            },
        ]
        mock_get_collections.return_value = mock_collections

        with patch.object(search, "get_license_info") as mock_license:
            mock_license.return_value = {
                "access_type": "public",
                "license": "CC0",
                "license_url": "",
                "attribution_required": False,
                "usage_restrictions": "",
            }

            results = search.list_popular_collections()

            # Should only return collections that are in POPULAR_COLLECTIONS list
            assert len(results) == 2  # sentinel-2-l2a and landsat-c2-l2
            assert results[0]["id"] == "sentinel-2-l2a"
            assert results[1]["id"] == "landsat-c2-l2"
            assert results[0]["popularity_rank"] == 1
            assert results[1]["popularity_rank"] == 2

    @patch("mspc.search.MspcDatasetSearch._get_client")
    @patch("mspc.search.MspcDatasetSearch._get_sample_items")
    def test_get_collection_info(self, mock_sample_items, mock_get_client):
        """Test detailed collection info retrieval."""
        search = MspcDatasetSearch()

        # Mock STAC client and collection
        mock_client = Mock()
        mock_collection = Mock()
        mock_collection.to_dict.return_value = {
            "id": "sentinel-2-l2a",
            "title": "Sentinel-2 Level 2A",
            "description": "Test collection",
            "keywords": ["optical"],
            "providers": [{"name": "ESA"}],
            "license": "CC0",
            "assets": {"B04": {"title": "Red band"}},
            "summaries": {"instruments": ["MSI"]},
            "stac_version": "1.0.0",
            "stac_extensions": [],
            "links": [],
            "extent": {},
        }

        mock_get_client.return_value = mock_client
        mock_client.get_collection.return_value = mock_collection
        mock_sample_items.return_value = [
            {
                "id": "test_item",
                "datetime": "2023-01-01T00:00:00Z",
                "assets": ["B04"],
                "properties": {},
                "geometry": {},
            }
        ]

        with patch.object(search, "get_license_info") as mock_license:
            mock_license.return_value = {
                "access_type": "public",
                "license": "CC0",
                "license_url": "",
                "attribution_required": False,
                "usage_restrictions": "",
            }

            result = search.get_collection_info(
                "sentinel-2-l2a", include_sample_items=True
            )

            assert result["id"] == "sentinel-2-l2a"
            assert result["title"] == "Sentinel-2 Level 2A"
            assert "license_info" in result
            assert "sample_items" in result
            assert len(result["sample_items"]) == 1
            assert "fetch_time" in result

            mock_client.get_collection.assert_called_once_with("sentinel-2-l2a")

    @patch("mspc.search.MspcDatasetSearch._get_client")
    def test_get_collection_info_not_found(self, mock_get_client):
        """Test collection info retrieval for non-existent collection."""
        search = MspcDatasetSearch()

        mock_client = Mock()
        mock_client.get_collection.side_effect = Exception("Collection not found")
        mock_get_client.return_value = mock_client

        with pytest.raises(MspcQueryError) as exc_info:
            search.get_collection_info("non-existent-collection")

        assert "not found" in str(exc_info.value)

    @patch("mspc.search.MspcDatasetSearch._get_client")
    def test_get_sample_items(self, mock_get_client):
        """Test sample items retrieval."""
        search = MspcDatasetSearch()

        # Mock STAC client and search
        mock_client = Mock()
        mock_search = Mock()
        mock_item = Mock()
        mock_item.to_dict.return_value = {
            "id": "test_item",
            "properties": {"datetime": "2023-01-01T00:00:00Z"},
            "assets": {"B04": {"title": "Red"}},
            "geometry": {"type": "Polygon"},
        }

        mock_search.item_collection.return_value = [mock_item]
        mock_client.search.return_value = mock_search
        mock_get_client.return_value = mock_client

        result = search._get_sample_items("sentinel-2-l2a", limit=1)

        assert len(result) == 1
        assert result[0]["id"] == "test_item"
        assert result[0]["assets"] == ["B04"]

        mock_client.search.assert_called_once_with(
            collections=["sentinel-2-l2a"],
            limit=1,
            max_items=1,
            datetime="2020-01-01/..",
        )

    @patch("mspc.search.MspcDatasetSearch._get_all_collections")
    def test_search_collections_error(self, mock_get_collections):
        """Test search collections error handling."""
        search = MspcDatasetSearch()

        mock_get_collections.side_effect = Exception("API Error")

        with pytest.raises(MspcQueryError) as exc_info:
            search.search_collections()

        assert "Collection search failed" in str(exc_info.value)
        assert "API Error" in str(exc_info.value)

    def test_popular_collections_constant(self):
        """Test that POPULAR_COLLECTIONS contains expected collections."""
        assert "sentinel-2-l2a" in MspcDatasetSearch.POPULAR_COLLECTIONS
        assert "landsat-c2-l2" in MspcDatasetSearch.POPULAR_COLLECTIONS
        assert "sentinel-1-grd" in MspcDatasetSearch.POPULAR_COLLECTIONS
        assert "modis-09ga-061" in MspcDatasetSearch.POPULAR_COLLECTIONS
        assert "terraclimate" in MspcDatasetSearch.POPULAR_COLLECTIONS

        # Ensure it's a reasonable number of collections
        assert 5 <= len(MspcDatasetSearch.POPULAR_COLLECTIONS) <= 20

    def test_collection_types_constant(self):
        """Test that COLLECTION_TYPES contains expected mappings."""
        types = MspcDatasetSearch.COLLECTION_TYPES

        assert "optical" in types
        assert "sar" in types
        assert "climate" in types
        assert "elevation" in types

        # Test some expected patterns
        assert "sentinel-2" in types["optical"]
        assert "sentinel-1" in types["sar"]
        assert "terraclimate" in types["climate"]
        assert "nasadem" in types["elevation"]
