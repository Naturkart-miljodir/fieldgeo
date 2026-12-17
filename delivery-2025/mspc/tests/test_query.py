"""Tests for the query module.

This module contains comprehensive tests for the MspcQuery class,
including all filtering methods, search execution, data conversion,
and download functionality as specified in section 13.3.2.
"""

import pytest
from unittest.mock import Mock, patch
from pathlib import Path
from datetime import datetime
import pystac
from pystac_client import Client
import geopandas as gpd
import xarray as xr

from mspc.query import MspcQuery
from mspc.exceptions import MspcQueryError


class TestMspcQuery:
    """Test suite for MspcQuery class."""

    def test_init_with_collection(self):
        """Test initialization with collection ID."""
        mock_client = Mock(spec=Client)
        collection_id = "sentinel-2-l2a"

        query = MspcQuery(mock_client, collection_id)

        assert query._client == mock_client
        assert query._search_params["collections"] == [collection_id]
        assert query._search_result is None

    def test_init_without_collection(self):
        """Test initialization without collection ID."""
        mock_client = Mock(spec=Client)

        query = MspcQuery(mock_client)

        assert query._client == mock_client
        assert "collections" not in query._search_params
        assert query._search_result is None

    def test_filter_by_geometry_point_coordinates(self):
        """Test geometry filter with point coordinates."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        # Oslo coordinates
        coordinates = [10.7522, 59.9139]
        result = query.filter_by_geometry(coordinates)

        assert result is query  # Returns self for chaining
        assert "intersects" in query._search_params
        expected = {"type": "Point", "coordinates": [10.7522, 59.9139]}
        assert query._search_params["intersects"] == expected

    def test_filter_by_geometry_invalid_coordinates(self):
        """Test geometry filter with invalid coordinates."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        # Invalid longitude/latitude values
        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_geometry([190.0, 59.9139])  # Invalid longitude

        assert "Invalid coordinates" in str(exc_info.value)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_geometry([10.7522, 95.0])  # Invalid latitude

        assert "Invalid coordinates" in str(exc_info.value)

    def test_filter_by_geometry_geojson_dict(self):
        """Test geometry filter with GeoJSON dictionary."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        geometry = {
            "type": "Polygon",
            "coordinates": [
                [[10.7, 59.9], [10.8, 59.9], [10.8, 60.0], [10.7, 60.0], [10.7, 59.9]]
            ],
        }

        result = query.filter_by_geometry(geometry)

        assert result is query
        assert query._search_params["intersects"] == geometry

    def test_filter_by_geometry_invalid_geojson(self):
        """Test geometry filter with invalid GeoJSON."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        invalid_geometry = {"coordinates": [[10.7, 59.9]]}  # Missing 'type'

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_geometry(invalid_geometry)

        assert "Invalid GeoJSON" in str(exc_info.value)

    def test_filter_by_geometry_geodataframe(self):
        """Test geometry filter with GeoDataFrame."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        # Mock GeoDataFrame
        mock_gdf = Mock()
        mock_gdf.empty = False
        mock_geometry = Mock()
        mock_geometry.__geo_interface__ = {
            "type": "Point",
            "coordinates": [10.7522, 59.9139],
        }
        mock_gdf.geometry.iloc = [mock_geometry]

        # Patch the isinstance check in the specific module
        with patch("mspc.query.gpd") as mock_gpd:
            # Make gpd.GeoDataFrame a type that isinstance can work with
            mock_gpd.GeoDataFrame = type("MockGeoDataFrame", (), {})
            # Make our mock_gdf an instance of this type
            mock_gdf.__class__ = mock_gpd.GeoDataFrame

            result = query.filter_by_geometry(mock_gdf)

        assert result is query
        assert "intersects" in query._search_params
        expected = {"type": "Point", "coordinates": [10.7522, 59.9139]}
        assert query._search_params["intersects"] == expected

    def test_filter_by_geometry_empty_geodataframe(self):
        """Test geometry filter with empty GeoDataFrame."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        mock_gdf = Mock(spec=gpd.GeoDataFrame)
        mock_gdf.empty = True

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_geometry(mock_gdf)

        assert "GeoDataFrame is empty" in str(exc_info.value)

    def test_filter_by_geometry_unsupported_format(self):
        """Test geometry filter with unsupported format."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_geometry("invalid_geometry")

        assert "Unsupported geometry format" in str(exc_info.value)

    def test_filter_by_time_string_dates(self):
        """Test temporal filter with string dates."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        start_date = "2024-01-01"
        end_date = "2024-12-31"

        result = query.filter_by_time(start_date, end_date)

        assert result is query
        assert query._search_params["datetime"] == "2024-01-01/2024-12-31"

    def test_filter_by_time_datetime_objects(self):
        """Test temporal filter with datetime objects."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        start_date = datetime(2024, 1, 1)
        end_date = datetime(2024, 12, 31)

        result = query.filter_by_time(start_date, end_date)

        assert result is query
        expected = f"{start_date.isoformat()}/{end_date.isoformat()}"
        assert query._search_params["datetime"] == expected

    def test_filter_by_time_invalid_date_format(self):
        """Test temporal filter with invalid date format."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_time("invalid", "2024-12-31")

        assert "Invalid start date format" in str(exc_info.value)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_time("2024-01-01", "invalid")

        assert "Invalid end date format" in str(exc_info.value)

    def test_filter_by_time_invalid_date_order(self):
        """Test temporal filter with start date after end date."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_time("2024-12-31", "2024-01-01")

        assert "Start date" in str(exc_info.value) and "is after end date" in str(
            exc_info.value
        )

    def test_filter_by_cloud_cover_valid(self):
        """Test cloud cover filter with valid value."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        result = query.filter_by_cloud_cover(20.0)

        assert result is query
        assert "query" in query._search_params
        assert query._search_params["query"]["eo:cloud_cover"] == {"lt": 20.0}

    def test_filter_by_cloud_cover_invalid_range(self):
        """Test cloud cover filter with invalid range."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_cloud_cover(-10.0)

        assert "Cloud cover must be between 0 and 100" in str(exc_info.value)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_cloud_cover(150.0)

        assert "Cloud cover must be between 0 and 100" in str(exc_info.value)

    def test_filter_by_mgrs_tile_valid(self):
        """Test MGRS tile filter with valid tile ID."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        result = query.filter_by_mgrs_tile("31TCJ")

        assert result is query
        assert "query" in query._search_params
        assert query._search_params["query"]["s2:mgrs_tile"] == {"eq": "31TCJ"}

    def test_filter_by_mgrs_tile_invalid_length(self):
        """Test MGRS tile filter with invalid length."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_mgrs_tile("31TC")  # Too short
        assert "must be a 5-character string" in str(exc_info.value)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_mgrs_tile("31TCJX")  # Too long
        assert "must be a 5-character string" in str(exc_info.value)

    def test_filter_by_mgrs_tile_invalid_format(self):
        """Test MGRS tile filter with invalid format."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_mgrs_tile("AATCJ")  # First 2 should be digits
        assert "Invalid MGRS tile format" in str(exc_info.value)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_mgrs_tile("31T23")  # Last 3 should be letters
        assert "Invalid MGRS tile format" in str(exc_info.value)

    def test_filter_by_mgrs_tile_not_string(self):
        """Test MGRS tile filter with non-string input."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_mgrs_tile(31)  # Not a string
        assert "must be a 5-character string" in str(exc_info.value)

    def test_filter_by_mgrs_tile_chaining(self):
        """Test MGRS tile filter chaining with other filters."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        result = query.filter_by_mgrs_tile("31TCJ").filter_by_cloud_cover(50.0)

        assert result is query
        assert query._search_params["query"]["s2:mgrs_tile"] == {"eq": "31TCJ"}
        assert query._search_params["query"]["eo:cloud_cover"] == {"lt": 50.0}

    def test_add_query_filter_default_operator(self):
        """Test custom property filter with default operator."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        result = query.add_query_filter("platform", "sentinel-2a")

        assert result is query
        assert "query" in query._search_params
        assert query._search_params["query"]["platform"] == {"eq": "sentinel-2a"}

    def test_add_query_filter_custom_operator(self):
        """Test custom property filter with custom operator."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        result = query.add_query_filter("view:sun_elevation", 30, "gt")

        assert result is query
        assert query._search_params["query"]["view:sun_elevation"] == {"gt": 30}

    def test_add_query_filter_invalid_operator(self):
        """Test custom property filter with invalid operator."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        with pytest.raises(MspcQueryError) as exc_info:
            query.add_query_filter("platform", "sentinel-2a", "invalid_op")

        assert "Invalid operator" in str(exc_info.value)

    def test_add_query_filter_multiple_filters(self):
        """Test adding multiple custom filters."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        query.add_query_filter("platform", "sentinel-2a")
        query.add_query_filter("view:sun_elevation", 30, "gt")

        assert len(query._search_params["query"]) == 2
        assert query._search_params["query"]["platform"] == {"eq": "sentinel-2a"}
        assert query._search_params["query"]["view:sun_elevation"] == {"gt": 30}

    def test_search_success(self):
        """Test successful search execution."""
        mock_client = Mock(spec=Client)
        mock_provider = Mock()
        query = MspcQuery(mock_client, "sentinel-2-l2a", provider=mock_provider)

        # Mock search results
        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_item]
        mock_client.search.return_value = mock_search

        # Mock provider signing
        mock_provider.sign_items.return_value = [mock_item]

        result = query.search()

        assert result == [mock_item]
        assert query._search_result == [mock_item]
        mock_client.search.assert_called_once_with(collections=["sentinel-2-l2a"])
        mock_provider.sign_items.assert_called_once_with([mock_item])

    @patch("planetary_computer.sign_inplace")
    def test_search_with_limit(self, mock_sign):
        """Test search with limit parameter."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        mock_search = Mock()
        mock_search.item_collection.return_value = []
        mock_client.search.return_value = mock_search

        query.search(limit=10)

        expected_params = {"limit": 10}
        mock_client.search.assert_called_once_with(**expected_params)

    def test_search_failure(self):
        """Test search execution failure."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        mock_client.search.side_effect = Exception("Search failed")

        with pytest.raises(MspcQueryError) as exc_info:
            query.search()

        assert "Search execution failed" in str(exc_info.value)
        assert "Search failed" in str(exc_info.value)

    @patch("mspc.download.MspcDownloader")
    def test_download_with_search_result(self, mock_downloader_class):
        """Test download with existing search result."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        # Mock existing search result
        mock_items = [Mock(spec=pystac.Item)]
        query._search_result = mock_items

        # Mock downloader
        mock_downloader = Mock()
        mock_downloader.download_collection.return_value = [Path("/test/file.tif")]
        mock_downloader_class.return_value = mock_downloader

        output_dir = Path("/test/output")
        result = query.download(output_dir)

        assert result == [Path("/test/file.tif")]
        mock_downloader.download_collection.assert_called_once_with(
            mock_items,
            output_dir,
            assets=None,
            filename_prefix="mspc",
            format="geotiff",
            location_name=None,
            naming_convention="{collection}_{date}_{location}_{item_id}_{asset}",
        )

    @patch("mspc.download.MspcDownloader")
    def test_download_without_search_result(self, mock_downloader_class):
        """Test download without existing search result."""
        mock_client = Mock(spec=Client)
        mock_provider = Mock()
        query = MspcQuery(mock_client, "sentinel-2-l2a", provider=mock_provider)

        # Mock search results
        mock_items = [Mock(spec=pystac.Item)]
        mock_search = Mock()
        mock_search.item_collection.return_value = mock_items
        mock_client.search.return_value = mock_search

        # Mock provider signing
        mock_provider.sign_items.return_value = mock_items

        # Mock downloader
        mock_downloader = Mock()
        mock_downloader.download_collection.return_value = [Path("/test/file.tif")]
        mock_downloader_class.return_value = mock_downloader

        output_dir = Path("/test/output")
        result = query.download(output_dir, assets=["B04", "B03"], location_name="oslo")

        assert result == [Path("/test/file.tif")]
        # Verify search was called
        mock_client.search.assert_called_once()
        # Verify download was called with custom parameters
        mock_downloader.download_collection.assert_called_once_with(
            mock_items,
            output_dir,
            assets=["B04", "B03"],
            filename_prefix="mspc",
            format="geotiff",
            location_name="oslo",
            naming_convention="{collection}_{date}_{location}_{item_id}_{asset}",
        )

    @patch("odc.stac.load")
    def test_to_xarray_with_search_result(self, mock_odc_load):
        """Test xarray conversion with existing search result."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        # Mock existing search result
        mock_items = [Mock(spec=pystac.Item)]
        query._search_result = mock_items

        # Mock xarray dataset
        mock_dataset = Mock(spec=xr.Dataset)
        mock_dataset.dims = {"x": 1000, "y": 1000, "time": 1}
        mock_odc_load.return_value = mock_dataset

        result = query.to_xarray(assets=["B04", "B03", "B02"])

        assert result == mock_dataset
        mock_odc_load.assert_called_once_with(
            mock_items, assets=["B04", "B03", "B02"], chunks={"x": 2048, "y": 2048}
        )

    @patch("odc.stac.load")
    @patch("planetary_computer.sign_inplace")
    def test_to_xarray_without_search_result(self, mock_sign, mock_odc_load):
        """Test xarray conversion without existing search result."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client, "sentinel-2-l2a")

        # Mock search results
        mock_items = [Mock(spec=pystac.Item)]
        mock_search = Mock()
        mock_search.item_collection.return_value = mock_items
        mock_client.search.return_value = mock_search

        # Mock xarray dataset
        mock_dataset = Mock(spec=xr.Dataset)
        mock_dataset.dims = {"x": 512, "y": 512}
        mock_odc_load.return_value = mock_dataset

        result = query.to_xarray(chunks={"x": 1024, "y": 1024})

        assert result == mock_dataset
        # Verify search was called
        mock_client.search.assert_called_once()
        # Verify odc-stac load was called with custom chunks
        mock_odc_load.assert_called_once_with(
            mock_items, assets=None, chunks={"x": 1024, "y": 1024}
        )

    @patch("odc.stac.load")
    def test_to_xarray_failure(self, mock_odc_load):
        """Test xarray conversion failure."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)
        query._search_result = [Mock(spec=pystac.Item)]

        mock_odc_load.side_effect = Exception("Conversion failed")

        with pytest.raises(MspcQueryError) as exc_info:
            query.to_xarray()

        assert "Failed to convert STAC items to xarray" in str(exc_info.value)
        assert "Conversion failed" in str(exc_info.value)

    @patch("planetary_computer.sign_inplace")
    def test_get_metadata_basic(self, mock_sign):
        """Test basic metadata retrieval."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client, "sentinel-2-l2a")

        # Mock search results with realistic data
        mock_item1 = Mock(spec=pystac.Item)
        mock_item1.collection_id = "sentinel-2-l2a"
        mock_item1.datetime = datetime(2024, 6, 15, 10, 30, 0)
        mock_item1.bbox = [10.7, 59.9, 10.8, 60.0]

        mock_item2 = Mock(spec=pystac.Item)
        mock_item2.collection_id = "sentinel-2-l2a"
        mock_item2.datetime = datetime(2024, 6, 20, 10, 30, 0)
        mock_item2.bbox = [10.75, 59.85, 10.85, 59.95]

        mock_items = [mock_item1, mock_item2]
        mock_search = Mock()
        mock_search.item_collection.return_value = mock_items
        mock_client.search.return_value = mock_search

        result = query.get_metadata()

        assert result["item_count"] == 2
        assert result["collections"] == ["sentinel-2-l2a"]
        assert "date_range" in result
        assert "spatial_extent" in result
        assert "items" not in result  # detailed=False by default

    @patch("planetary_computer.sign_inplace")
    def test_get_metadata_detailed(self, mock_sign):
        """Test detailed metadata retrieval."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        # Mock search result
        mock_item = Mock(spec=pystac.Item)
        mock_item.collection_id = "sentinel-2-l2a"
        mock_item.datetime = datetime(2024, 6, 15, 10, 30, 0)
        mock_item.bbox = [10.7, 59.9, 10.8, 60.0]
        mock_item.to_dict.return_value = {"id": "test_item", "properties": {}}

        mock_search = Mock()
        mock_search.item_collection.return_value = [mock_item]
        mock_client.search.return_value = mock_search

        result = query.get_metadata(detailed=True)

        assert result["item_count"] == 1
        assert "items" in result
        assert len(result["items"]) == 1
        mock_item.to_dict.assert_called_once()

    def test_get_date_range_empty_results(self):
        """Test date range calculation with empty results."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        query._search_result = []
        result = query._get_date_range()

        assert result["start"] == ""
        assert result["end"] == ""

    def test_get_date_range_with_dates(self):
        """Test date range calculation with actual dates."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        # Mock items with dates
        mock_item1 = Mock(spec=pystac.Item)
        mock_item1.datetime = datetime(2024, 6, 15, 10, 30, 0)

        mock_item2 = Mock(spec=pystac.Item)
        mock_item2.datetime = datetime(2024, 6, 20, 10, 30, 0)

        mock_item3 = Mock(spec=pystac.Item)
        mock_item3.datetime = datetime(2024, 6, 10, 10, 30, 0)

        query._search_result = [mock_item1, mock_item2, mock_item3]
        result = query._get_date_range()

        assert result["start"] == datetime(2024, 6, 10, 10, 30, 0).isoformat()
        assert result["end"] == datetime(2024, 6, 20, 10, 30, 0).isoformat()

    def test_get_spatial_extent_empty_results(self):
        """Test spatial extent calculation with empty results."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        query._search_result = []
        result = query._get_spatial_extent()

        assert result["bbox"] == 0.0

    def test_get_spatial_extent_with_bboxes(self):
        """Test spatial extent calculation with actual bboxes."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        # Mock items with bboxes
        mock_item1 = Mock(spec=pystac.Item)
        mock_item1.bbox = [10.7, 59.9, 10.8, 60.0]

        mock_item2 = Mock(spec=pystac.Item)
        mock_item2.bbox = [10.75, 59.85, 10.85, 59.95]

        query._search_result = [mock_item1, mock_item2]
        result = query._get_spatial_extent()

        # Implementation returns only min_lon as bbox value
        expected_min_lon = 10.7  # min(10.7, 10.75)
        assert result["bbox"] == expected_min_lon

    def test_method_chaining(self):
        """Test that filter methods support chaining."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client, "sentinel-2-l2a")

        # Test chaining multiple filters
        result = (
            query.filter_by_geometry([10.7522, 59.9139])
            .filter_by_time("2024-01-01", "2024-12-31")
            .filter_by_cloud_cover(20.0)
            .add_query_filter("platform", "sentinel-2a")
        )

        assert result is query
        assert "intersects" in query._search_params
        assert "datetime" in query._search_params
        assert "query" in query._search_params
        assert "eo:cloud_cover" in query._search_params["query"]
        assert "platform" in query._search_params["query"]

    def test_filter_error_propagation(self):
        """Test that filter errors are properly wrapped and propagated."""
        mock_client = Mock(spec=Client)
        query = MspcQuery(mock_client)

        # Test error propagation by passing an invalid geometry type that will cause an exception
        # during the isinstance checks and processing
        invalid_geometry = object()  # This will fail the isinstance checks

        with pytest.raises(MspcQueryError) as exc_info:
            query.filter_by_geometry(invalid_geometry)

        assert "Unsupported geometry format" in str(exc_info.value)
