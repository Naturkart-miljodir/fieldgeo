"""Unit tests for STAC search query functionality."""

import pytest

from cdse_download.models.stac import STACSearchQuery


class TestSTACSearchQuery:
    """Test cases for STAC search query."""

    def test_search_query_creation(self):
        """Test creating a STAC search query."""
        query = STACSearchQuery(
            collections=["SENTINEL-2"],
            bbox=[-10, 40, 10, 50],
            datetime="2023-01-01T00:00:00Z/2023-12-31T23:59:59Z",
            limit=10,
        )

        assert query.collections == ["SENTINEL-2"]
        assert query.bbox == [-10, 40, 10, 50]
        assert query.datetime == "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z"
        assert query.limit == 10

    def test_search_query_to_dict(self):
        """Test converting search query to dictionary."""
        query = STACSearchQuery(
            collections=["SENTINEL-2"],
            bbox=[-10, 40, 10, 50],
            datetime="2023-01-01T00:00:00Z/2023-12-31T23:59:59Z",
            limit=10,
        )

        query_dict = query.to_dict()
        expected = {
            "collections": ["SENTINEL-2"],
            "bbox": [-10, 40, 10, 50],
            "datetime": "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z",
            "limit": 10,
        }

        assert query_dict == expected

    def test_search_query_empty(self):
        """Test creating an empty search query."""
        query = STACSearchQuery()
        query_dict = query.to_dict()
        assert query_dict == {}

    def test_search_query_partial(self):
        """Test creating a search query with partial parameters."""
        query = STACSearchQuery(collections=["SENTINEL-1"])
        query_dict = query.to_dict()
        assert query_dict == {"collections": ["SENTINEL-1"]}

    def test_search_query_multiple_collections(self):
        """Test creating a search query with multiple collections."""
        query = STACSearchQuery(collections=["SENTINEL-1", "SENTINEL-2"])
        query_dict = query.to_dict()
        assert query_dict == {"collections": ["SENTINEL-1", "SENTINEL-2"]}

    def test_search_query_with_all_parameters(self):
        """Test creating a search query with all parameters."""
        query = STACSearchQuery(
            collections=["SENTINEL-2"],
            bbox=[-10, 40, 10, 50],
            datetime="2023-01-01T00:00:00Z/2023-12-31T23:59:59Z",
            limit=100,
            query={"eo:cloud_cover": {"lt": 10}},
            filter="properties['eo:cloud_cover'] < 10",
            sortby=[{"field": "properties.datetime", "direction": "desc"}],
            fields={"include": ["id", "properties.datetime"], "exclude": ["assets"]},
        )

        query_dict = query.to_dict()
        assert len(query_dict) == 8
        assert query_dict["collections"] == ["SENTINEL-2"]
        assert query_dict["bbox"] == [-10, 40, 10, 50]
        assert query_dict["limit"] == 100
        assert "query" in query_dict
        assert "filter" in query_dict
        assert "sortby" in query_dict
        assert "fields" in query_dict
