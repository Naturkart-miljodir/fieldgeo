"""Unit tests for STAC client search functionality."""

from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest

from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.stac import STACLink
from cdse_download.models.stac import STACSearchQuery
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent

# Import shared fixtures
pytest_plugins = ["tests.unit.conf_stac_test"]


class TestSTACClientSearch:
    """Test cases for STAC client search functionality."""

    @pytest.mark.asyncio
    async def test_search_items(self, stac_client, mock_item_response):
        """Test searching for items."""
        mock_response = {
            "type": "FeatureCollection",
            "features": [mock_item_response],
            "links": [
                {
                    "rel": "self",
                    "href": "https://catalogue.dataspace.copernicus.eu/stac/search",
                    "type": "application/json",
                }
            ],
        }

        query = STACSearchQuery(
            collections=["SENTINEL-2"],
            bbox=[-10, 40, 10, 50],
            limit=10,
        )

        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_response

            result = await stac_client.search_items(query)

            assert isinstance(result, STACItemCollection)
            assert len(result.features) == 1
            assert result.features[0].collection == "SENTINEL-2"

            # Verify the query parameters
            call_args = mock_get.call_args
            assert call_args[0][0] == stac_client.SEARCH_ENDPOINT
            params = call_args[1]["params"]
            assert params["collections"] == "SENTINEL-2"
            assert params["bbox"] == "-10,40,10,50"
            assert params["limit"] == "10"

    @pytest.mark.asyncio
    async def test_search_items_by_bbox(self, stac_client, mock_item_response):
        """Test searching for items by bounding box."""
        bbox = BoundingBox(west=-10, south=40, east=10, north=50)

        with patch.object(
            stac_client.search_api, "search_items_by_bbox", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = STACItemCollection(
                type="FeatureCollection",
                features=[],
                links=[],
            )

            result = await stac_client.search_items_by_bbox(
                bbox, collections=["SENTINEL-2"], limit=10
            )

            assert isinstance(result, STACItemCollection)
            mock_search.assert_called_once_with(bbox, ["SENTINEL-2"], None, 10)

    @pytest.mark.asyncio
    async def test_search_items_by_temporal_extent(self, stac_client):
        """Test searching for items by temporal extent."""
        temporal_extent = TemporalExtent(
            start=datetime(2023, 1, 1),
            end=datetime(2023, 12, 31),
        )

        with patch.object(
            stac_client.search_api,
            "search_items_by_temporal_extent",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = STACItemCollection(
                type="FeatureCollection",
                features=[],
                links=[],
            )

            result = await stac_client.search_items_by_temporal_extent(
                temporal_extent, collections=["SENTINEL-2"], limit=10
            )

            assert isinstance(result, STACItemCollection)
            mock_search.assert_called_once_with(
                temporal_extent, ["SENTINEL-2"], None, 10
            )

    @pytest.mark.asyncio
    async def test_search_items_by_geometry(self, stac_client):
        """Test searching for items by geometry."""
        geometry = {
            "type": "Polygon",
            "coordinates": [
                [
                    [-10, 40],
                    [10, 40],
                    [10, 50],
                    [-10, 50],
                    [-10, 40],
                ]
            ],
        }

        with patch.object(
            stac_client.search_api, "search_items_by_geometry", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = STACItemCollection(
                type="FeatureCollection",
                features=[],
                links=[],
            )

            result = await stac_client.search_items_by_geometry(
                geometry, collections=["SENTINEL-2"], limit=10
            )

            assert isinstance(result, STACItemCollection)
            mock_search.assert_called_once_with(geometry, ["SENTINEL-2"], None, 10)

    @pytest.mark.asyncio
    async def test_search_items_paged(self, stac_client, mock_item_response):
        """Test searching for items with pagination."""

        with patch.object(
            stac_client.search_api, "search_items", new_callable=AsyncMock
        ) as mock_search:
            # Mock responses for each page
            from cdse_download.models.stac import STACItemCollection

            # Create a mock item
            mock_item = STACItem(
                id="test-item",
                type="Feature",
                geometry={"type": "Point", "coordinates": [0, 0]},
                bbox=[0, 0, 1, 1],
                properties={},
                assets={},
                collection="SENTINEL-2",
            )

            # Create next link for pagination
            next_link = STACLink(
                href="https://example.com/search?offset=1",
                rel="next",
                type="application/json",
            )

            mock_search.side_effect = [
                STACItemCollection(
                    type="FeatureCollection",
                    features=[mock_item],
                    links=[next_link],  # Add next link to trigger pagination
                ),
                STACItemCollection(
                    type="FeatureCollection",
                    features=[],
                    links=[],
                ),
            ]

            result = await stac_client.search_items_paged(
                STACSearchQuery(collections=["SENTINEL-2"]),
                page_size=1,
                max_pages=2,
            )

            assert isinstance(result, list)
            assert len(result) == 1
            assert result[0].collection == "SENTINEL-2"

            # Verify search_items was called twice
            assert mock_search.call_count == 2

    @pytest.mark.asyncio
    async def test_search_items_with_datetime_range(
        self, stac_client, mock_item_response
    ):
        """Test searching for items with datetime range."""
        mock_response = {
            "type": "FeatureCollection",
            "features": [mock_item_response],
            "links": [],
        }

        query = STACSearchQuery(
            collections=["SENTINEL-2"],
            datetime="2023-01-01T00:00:00Z/2023-12-31T23:59:59Z",
        )

        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_response

            result = await stac_client.search_items(query)

            assert isinstance(result, STACItemCollection)
            call_args = mock_get.call_args
            params = call_args[1]["params"]
            assert params["datetime"] == "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z"

    @pytest.mark.asyncio
    async def test_search_items_with_query_filter(
        self, stac_client, mock_item_response
    ):
        """Test searching for items with query filter."""
        mock_response = {
            "type": "FeatureCollection",
            "features": [mock_item_response],
            "links": [],
        }

        query = STACSearchQuery(
            collections=["SENTINEL-2"],
            query={"eo:cloud_cover": {"lt": 10}},
        )

        with patch.object(
            stac_client.search_api, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = STACItemCollection(
                type="FeatureCollection",
                features=[],
                links=[],
            )

            result = await stac_client.search_items(query)

            assert isinstance(result, STACItemCollection)
            mock_search.assert_called_once_with(query, False)

    @pytest.mark.asyncio
    async def test_search_items_empty_results(self, stac_client):
        """Test searching for items with empty results."""
        mock_response = {
            "type": "FeatureCollection",
            "features": [],
            "links": [],
        }

        query = STACSearchQuery(collections=["SENTINEL-2"])

        with patch.object(
            stac_client.http_client, "get_json", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_response

            result = await stac_client.search_items(query)

            assert isinstance(result, STACItemCollection)
            assert len(result.features) == 0

    @pytest.mark.asyncio
    async def test_search_items_paged_no_next_link(self, stac_client):
        """Test paginated search when there's no next link."""
        with patch.object(
            stac_client.search_api, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_item = STACItem(
                id="test-item",
                type="Feature",
                geometry={"type": "Point", "coordinates": [0, 0]},
                bbox=[0, 0, 1, 1],
                properties={},
                assets={},
                collection="SENTINEL-2",
            )

            mock_search.return_value = STACItemCollection(
                type="FeatureCollection",
                features=[mock_item],
                links=[],  # No next link
            )

            result = await stac_client.search_items_paged(
                STACSearchQuery(collections=["SENTINEL-2"]),
                page_size=10,
                max_pages=5,
            )

            assert isinstance(result, list)
            assert len(result) == 1
            # Should only be called once since there's no next link
            assert mock_search.call_count == 1

    @pytest.mark.asyncio
    async def test_search_items_paged_max_pages_limit(self, stac_client):
        """Test paginated search respects max_pages limit."""
        with patch.object(
            stac_client.search_api, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_item = STACItem(
                id="test-item",
                type="Feature",
                geometry={"type": "Point", "coordinates": [0, 0]},
                bbox=[0, 0, 1, 1],
                properties={},
                assets={},
                collection="SENTINEL-2",
            )

            next_link = STACLink(
                href="https://example.com/search?offset=1",
                rel="next",
                type="application/json",
            )

            # Always return a next link to simulate infinite pagination
            mock_search.return_value = STACItemCollection(
                type="FeatureCollection",
                features=[mock_item],
                links=[next_link],
            )

            result = await stac_client.search_items_paged(
                STACSearchQuery(collections=["SENTINEL-2"]),
                page_size=1,
                max_pages=3,
            )

            assert isinstance(result, list)
            assert len(result) == 3  # Should stop at max_pages
            assert mock_search.call_count == 3
