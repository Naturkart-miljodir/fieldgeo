"""Tests for the download_tile module."""

import pytest
from unittest.mock import Mock, patch
from pathlib import Path
import pystac

from mspc.download_tile import TileDownloader
from mspc.client import MspcClient
from mspc.exceptions import MspcDownloadError


class TestTileDownloader:
    """Test cases for TileDownloader class."""

    @pytest.fixture
    def mock_client(self):
        """Mock MspcClient for testing."""
        client = Mock(spec=MspcClient)
        return client

    @pytest.fixture
    def mock_query(self):
        """Mock query object with chaining methods."""
        query = Mock()
        query.filter_by_mgrs_tile.return_value = query
        query.filter_by_time.return_value = query
        query.filter_by_cloud_cover.return_value = query
        return query

    @pytest.fixture
    def mock_item(self):
        """Mock STAC item."""
        item = Mock(spec=pystac.Item)
        item.id = "S2A_MSIL2A_20241102T104211_R008_T31TCJ_20241102T151350"
        item.properties = {
            "datetime": "2024-11-02T10:42:11.024000Z",
            "eo:cloud_cover": 2.662148,
            "s2:mgrs_tile": "31TCJ",
            "s2:product_uri": "S2A_MSIL2A_20241102T104211_N0511_R008_T31TCJ_20241102T151350.SAFE",
        }
        return item

    @pytest.fixture
    def tile_downloader(self, mock_client):
        """TileDownloader instance for testing."""
        return TileDownloader(mock_client, max_workers=2)

    def test_init(self, mock_client):
        """Test TileDownloader initialization."""
        downloader = TileDownloader(
            mock_client, max_workers=8, overwrite=True, resume=False
        )

        assert downloader.client is mock_client
        assert downloader.downloader.max_workers == 8
        assert downloader.downloader.overwrite is True
        assert downloader.downloader.resume is False

    @patch("mspc.download_tile.Path.mkdir")
    def test_download_tile_timeseries_success(
        self, mock_mkdir, tile_downloader, mock_client, mock_query, mock_item, tmp_path
    ):
        """Test successful tile time series download."""
        # Setup mocks
        mock_client.search_collection.return_value = mock_query
        mock_query.search.return_value = [mock_item]

        with patch.object(tile_downloader.downloader, "download_item") as mock_download:
            mock_download.return_value = [Path("test_file.tif")]

            # Test download
            result = tile_downloader.download_tile_timeseries(
                tile_id="31TCJ",
                start_date="2024-11-01",
                end_date="2024-11-15",
                output_dir=tmp_path,
                max_cloud_cover=50.0,
                assets=["B04", "B03", "B02"],
            )

            # Verify calls
            mock_client.search_collection.assert_called_once_with("sentinel-2-l2a")
            mock_query.filter_by_mgrs_tile.assert_called_once_with("31TCJ")
            mock_query.filter_by_time.assert_called_once_with(
                "2024-11-01", "2024-11-15"
            )
            mock_query.filter_by_cloud_cover.assert_called_once_with(50.0)
            mock_query.search.assert_called_once()

            assert len(result) == 1
            assert result[0] == Path("test_file.tif")

    def test_download_tile_timeseries_no_items(
        self, tile_downloader, mock_client, mock_query, tmp_path
    ):
        """Test download when no items are found."""
        # Setup mocks
        mock_client.search_collection.return_value = mock_query
        mock_query.search.return_value = []

        result = tile_downloader.download_tile_timeseries(
            tile_id="31TCJ",
            start_date="2024-11-01",
            end_date="2024-11-15",
            output_dir=tmp_path,
        )

        assert result == []

    def test_download_tile_timeseries_cloud_filtering(
        self, tile_downloader, mock_client, mock_query, tmp_path
    ):
        """Test cloud cover filtering works correctly."""
        # Create items with different cloud covers
        high_cloud_item = Mock(spec=pystac.Item)
        high_cloud_item.properties = {
            "eo:cloud_cover": 80.0,
            "datetime": "2024-11-02T10:00:00Z",
        }

        low_cloud_item = Mock(spec=pystac.Item)
        low_cloud_item.properties = {
            "eo:cloud_cover": 10.0,
            "datetime": "2024-11-03T10:00:00Z",
        }
        low_cloud_item.id = "test_item"

        mock_client.search_collection.return_value = mock_query
        mock_query.search.return_value = [high_cloud_item, low_cloud_item]

        with patch.object(tile_downloader.downloader, "download_item") as mock_download:
            mock_download.return_value = [Path("test_file.tif")]

            result = tile_downloader.download_tile_timeseries(
                tile_id="31TCJ",
                start_date="2024-11-01",
                end_date="2024-11-15",
                output_dir=tmp_path,
                max_cloud_cover=50.0,
            )

            # Should only download the low cloud item
            assert mock_download.call_count == 1
            assert len(result) == 1

    def test_create_product_directory_compact(
        self, tile_downloader, mock_item, tmp_path
    ):
        """Test compact naming scheme for product directories."""
        tile_dir = tmp_path / "31TCJ"
        tile_dir.mkdir()

        result = tile_downloader._create_product_directory(
            mock_item, tile_dir, "compact"
        )

        expected_name = "20241102_S2A_R008"  # date_platform_orbit
        expected_path = tile_dir / expected_name

        assert result == expected_path
        assert result.exists()

    def test_create_product_directory_full(self, tile_downloader, mock_item, tmp_path):
        """Test full naming scheme for product directories."""
        tile_dir = tmp_path / "31TCJ"
        tile_dir.mkdir()

        result = tile_downloader._create_product_directory(mock_item, tile_dir, "full")

        expected_name = "S2A_MSIL2A_20241102T104211_N0511_R008_T31TCJ_20241102T151350"
        expected_path = tile_dir / expected_name

        assert result == expected_path
        assert result.exists()

    def test_create_product_directory_date(self, tile_downloader, mock_item, tmp_path):
        """Test date naming scheme for product directories."""
        tile_dir = tmp_path / "31TCJ"
        tile_dir.mkdir()

        result = tile_downloader._create_product_directory(mock_item, tile_dir, "date")

        expected_name = "20241102"
        expected_path = tile_dir / expected_name

        assert result == expected_path
        assert result.exists()

    def test_download_tile_timeseries_error_handling(
        self, tile_downloader, mock_client, tmp_path
    ):
        """Test error handling in download_tile_timeseries."""
        # Simulate exception in client
        mock_client.search_collection.side_effect = Exception("Connection failed")

        with pytest.raises(MspcDownloadError, match="Failed to download tile 31TCJ"):
            tile_downloader.download_tile_timeseries(
                tile_id="31TCJ",
                start_date="2024-11-01",
                end_date="2024-11-15",
                output_dir=tmp_path,
            )
