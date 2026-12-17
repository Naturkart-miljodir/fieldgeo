"""Tests for the download module.

This module contains comprehensive tests for the MspcDownloader class,
including parallel downloads, progress tracking, resume capability,
and filename generation as specified in section 2.4.
"""

import pytest
from unittest.mock import Mock, patch, mock_open
from pathlib import Path
import pystac
import httpx
from datetime import datetime

from mspc.download import MspcDownloader
from mspc.exceptions import MspcDownloadError


class TestMspcDownloader:
    """Test suite for MspcDownloader class."""

    def test_init_default_values(self):
        """Test initialization with default values."""
        downloader = MspcDownloader()

        assert downloader.max_workers == 4
        assert downloader.chunk_size == 8192

    def test_init_custom_values(self):
        """Test initialization with custom values."""
        downloader = MspcDownloader(max_workers=8, chunk_size=16384)

        assert downloader.max_workers == 8
        assert downloader.chunk_size == 16384

    @patch("pathlib.Path.mkdir")
    @patch("mspc.download.MspcDownloader._download_with_progress")
    @patch("mspc.download.MspcDownloader._generate_filename")
    def test_download_item_success(
        self, mock_generate_filename, mock_download, mock_mkdir
    ):
        """Test successful single item download."""
        downloader = MspcDownloader()

        # Mock STAC item
        mock_asset = Mock()
        mock_asset.href = "https://example.com/test.tif"

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.assets = {"B04": mock_asset, "B03": mock_asset}

        # Mock filename generation
        mock_generate_filename.side_effect = ["test_B04.tif", "test_B03.tif"]

        output_dir = Path("/test/output")
        result = downloader.download_item(mock_item, output_dir)

        assert len(result) == 2
        assert all(isinstance(path, Path) for path in result)
        mock_mkdir.assert_called_once_with(parents=True, exist_ok=True)
        assert mock_download.call_count == 2

    @patch("pathlib.Path.mkdir")
    def test_download_item_no_assets_requested(self, mock_mkdir):
        """Test download with requested assets not available."""
        downloader = MspcDownloader()

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.assets = {"B04": Mock(), "B03": Mock()}

        output_dir = Path("/test/output")
        result = downloader.download_item(mock_item, output_dir, assets=["B08", "B11"])

        assert result == []

    @patch("pathlib.Path.mkdir")
    @patch("mspc.download.MspcDownloader._download_with_progress")
    @patch("mspc.download.MspcDownloader._generate_filename")
    def test_download_item_partial_failure(
        self, mock_generate_filename, mock_download, mock_mkdir
    ):
        """Test download with some assets failing."""
        downloader = MspcDownloader()

        # Mock STAC item
        mock_asset = Mock()
        mock_asset.href = "https://example.com/test.tif"

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.assets = {"B04": mock_asset, "B03": mock_asset}

        # Mock filename generation
        mock_generate_filename.side_effect = ["test_B04.tif", "test_B03.tif"]

        # Make one download succeed, one fail
        mock_download.side_effect = [True, Exception("Download failed")]

        output_dir = Path("/test/output")
        result = downloader.download_item(mock_item, output_dir)

        # Should return only successful downloads
        assert len(result) == 1
        assert mock_download.call_count == 2

    def test_download_item_failure(self):
        """Test download item with major failure."""
        downloader = MspcDownloader()

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.assets = {}

        # Force an exception during processing
        with patch(
            "pathlib.Path.mkdir", side_effect=Exception("Directory creation failed")
        ):
            with pytest.raises(MspcDownloadError) as exc_info:
                downloader.download_item(mock_item, Path("/test/output"))

        assert "Failed to download item test_item" in str(exc_info.value)
        assert "Directory creation failed" in str(exc_info.value)

    @patch("pathlib.Path.mkdir")
    @patch("mspc.download.MspcDownloader.download_item")
    def test_download_collection_success(self, mock_download_item, mock_mkdir):
        """Test successful collection download with progress tracking."""
        downloader = MspcDownloader()

        # Mock items with required attributes
        mock_item1 = Mock(spec=pystac.Item)
        mock_item1.id = "item1"
        mock_item2 = Mock(spec=pystac.Item)
        mock_item2.id = "item2"
        mock_items = [mock_item1, mock_item2]

        # Mock download_item to return downloaded files
        mock_download_item.side_effect = [
            [Path("/test/file1.tif")],
            [Path("/test/file2.tif")],
        ]

        result = downloader.download_collection(mock_items, Path("/test/output"))

        assert len(result) == 2
        assert set(result) == {Path("/test/file1.tif"), Path("/test/file2.tif")}
        assert mock_download_item.call_count == 2

    @patch("pathlib.Path.mkdir")
    def test_download_collection_empty_items(self, mock_mkdir):
        """Test download collection with empty items list."""
        downloader = MspcDownloader()

        result = downloader.download_collection([], Path("/test/output"))

        assert result == []
        mock_mkdir.assert_called_once()

    @patch("pathlib.Path.mkdir")
    @patch("mspc.download.MspcDownloader.download_item")
    def test_download_collection_with_failures(self, mock_download_item, mock_mkdir):
        """Test collection download with some items failing."""
        downloader = MspcDownloader()

        # Mock items with required attributes
        mock_item1 = Mock(spec=pystac.Item)
        mock_item1.id = "item1"
        mock_item2 = Mock(spec=pystac.Item)
        mock_item2.id = "item2"
        mock_items = [mock_item1, mock_item2]

        # Mock download_item: one success, one failure
        mock_download_item.side_effect = [
            [Path("/test/file1.tif")],
            Exception("Download failed"),
        ]

        result = downloader.download_collection(mock_items, Path("/test/output"))

        # Should return only successful downloads
        assert len(result) == 1
        assert result == [Path("/test/file1.tif")]

    def test_download_collection_failure(self):
        """Test collection download with major failure."""
        downloader = MspcDownloader()

        mock_items = [Mock(spec=pystac.Item)]

        with patch("pathlib.Path.mkdir", side_effect=Exception("Directory error")):
            with pytest.raises(MspcDownloadError) as exc_info:
                downloader.download_collection(mock_items, Path("/test/output"))

        assert "Failed to download collection" in str(exc_info.value)
        assert "Directory error" in str(exc_info.value)

    @patch("httpx.stream")
    @patch("mspc.download.tqdm")
    @patch("builtins.open", new_callable=mock_open)
    @patch("pathlib.Path.exists")
    @patch("pathlib.Path.stat")
    def test_download_with_progress_success(
        self, mock_stat, mock_exists, mock_file_open, mock_tqdm, mock_httpx_stream
    ):
        """Test single file download with progress tracking."""
        downloader = MspcDownloader()

        # Mock file doesn't exist initially, then exists after download
        mock_exists.side_effect = [
            False,
            True,
        ]  # First call: doesn't exist, second call: exists

        # Mock HTTP response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.headers = {"content-length": "1024"}
        mock_response.iter_bytes.return_value = [b"chunk1", b"chunk2", b"chunk3"]
        mock_response.raise_for_status.return_value = None

        # Mock httpx.stream context manager
        mock_httpx_stream.return_value.__enter__.return_value = mock_response
        mock_httpx_stream.return_value.__exit__.return_value = None

        # Mock tqdm progress bar
        mock_pbar = Mock()
        mock_tqdm.return_value.__enter__.return_value = mock_pbar
        mock_tqdm.return_value.__exit__.return_value = None

        # Mock file operations
        mock_file_stat = Mock()
        mock_file_stat.st_size = 18  # Length of "chunk1chunk2chunk3"
        mock_stat.return_value = mock_file_stat

        url = "https://example.com/test.tif"
        output_path = Path("/test/output.tif")

        downloader._download_with_progress(url, output_path)

        # Verify HTTP request
        mock_httpx_stream.assert_called_once_with("GET", url, headers={}, timeout=300.0)

        # Verify tqdm was called with correct parameters
        mock_tqdm.assert_called_once()
        call_args = mock_tqdm.call_args
        assert call_args[1]["total"] == 1024
        assert call_args[1]["initial"] == 0
        assert call_args[1]["unit"] == "B"
        assert call_args[1]["unit_scale"] is True
        assert call_args[1]["desc"] == output_path.name
        assert call_args[1]["leave"] is False  # REQUIRED: leave=False

        # Verify file was written
        mock_file_open.assert_called_once_with(output_path, "wb")
        handle = mock_file_open()
        assert handle.write.call_count == 3  # Three chunks

    @patch("httpx.stream")
    @patch("mspc.download.tqdm")
    @patch("builtins.open", new_callable=mock_open)
    @patch("pathlib.Path.exists")
    @patch("pathlib.Path.stat")
    def test_download_with_progress_resume(
        self, mock_stat, mock_exists, mock_file_open, mock_tqdm, mock_httpx_stream
    ):
        """Test download with resume capability."""
        downloader = MspcDownloader()

        # Mock file exists (resume scenario)
        mock_exists.return_value = True
        existing_size = 512
        mock_file_stat = Mock()
        mock_file_stat.st_size = existing_size
        mock_stat.return_value = mock_file_stat

        # Mock HTTP response with partial content
        mock_response = Mock()
        mock_response.status_code = 206  # Partial Content
        mock_response.headers = {"content-length": "512"}
        mock_response.iter_bytes.return_value = [b"chunk1", b"chunk2"]
        mock_response.raise_for_status.return_value = None

        mock_httpx_stream.return_value.__enter__.return_value = mock_response
        mock_httpx_stream.return_value.__exit__.return_value = None

        mock_pbar = Mock()
        mock_tqdm.return_value.__enter__.return_value = mock_pbar
        mock_tqdm.return_value.__exit__.return_value = None

        url = "https://example.com/test.tif"
        output_path = Path("/test/output.tif")

        downloader._download_with_progress(url, output_path)

        # Verify resume request with Range header
        expected_headers = {"Range": f"bytes={existing_size}-"}
        mock_httpx_stream.assert_called_once_with(
            "GET", url, headers=expected_headers, timeout=300.0
        )

        # Verify file opened in append mode
        mock_file_open.assert_called_once_with(output_path, "ab")

        # Verify tqdm initialized with resume position
        call_args = mock_tqdm.call_args
        assert call_args[1]["initial"] == existing_size

    @patch("httpx.stream")
    def test_download_with_progress_http_error(self, mock_httpx_stream):
        """Test download with HTTP error."""
        downloader = MspcDownloader()

        # Mock HTTP error
        mock_response = Mock()
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "404 Not Found", request=Mock(), response=Mock()
        )

        mock_httpx_stream.return_value.__enter__.return_value = mock_response
        mock_httpx_stream.return_value.__exit__.return_value = None

        with pytest.raises(MspcDownloadError) as exc_info:
            downloader._download_with_progress(
                "https://example.com/test.tif", Path("/test/output.tif")
            )

        assert "Failed to download" in str(exc_info.value)

    @patch("httpx.stream")
    @patch("tqdm.tqdm")
    @patch("builtins.open", new_callable=mock_open)
    @patch("pathlib.Path.exists")
    @patch("pathlib.Path.stat")
    def test_download_with_progress_empty_file(
        self, mock_stat, mock_exists, mock_file_open, mock_tqdm, mock_httpx_stream
    ):
        """Test download resulting in empty file."""
        downloader = MspcDownloader()

        mock_exists.side_effect = [False, True]  # Not exists before, exists after

        # Mock successful response
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.headers = {"content-length": "1024"}
        mock_response.iter_bytes.return_value = []  # No chunks
        mock_response.raise_for_status.return_value = None

        mock_httpx_stream.return_value.__enter__.return_value = mock_response
        mock_httpx_stream.return_value.__exit__.return_value = None

        mock_pbar = Mock()
        mock_tqdm.return_value.__enter__.return_value = mock_pbar
        mock_tqdm.return_value.__exit__.return_value = None

        # Mock file stats - empty file
        mock_file_stat = Mock()
        mock_file_stat.st_size = 0
        mock_stat.return_value = mock_file_stat

        with pytest.raises(MspcDownloadError) as exc_info:
            downloader._download_with_progress(
                "https://example.com/test.tif", Path("/test/output.tif")
            )

        assert "Downloaded file is empty" in str(exc_info.value)

    @patch("httpx.stream")
    @patch("tqdm.tqdm")
    def test_stream_to_memory_success(self, mock_tqdm, mock_httpx_stream):
        """Test streaming assets to memory."""
        downloader = MspcDownloader()

        # Mock STAC item
        mock_asset1 = Mock()
        mock_asset1.href = "https://example.com/B04.tif"
        mock_asset2 = Mock()
        mock_asset2.href = "https://example.com/B03.tif"

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.assets = {"B04": mock_asset1, "B03": mock_asset2}

        # Mock HTTP responses
        mock_response1 = Mock()
        mock_response1.headers = {"content-length": "1024"}
        mock_response1.iter_bytes.return_value = [b"data1", b"data2"]
        mock_response1.raise_for_status.return_value = None

        mock_response2 = Mock()
        mock_response2.headers = {"content-length": "2048"}
        mock_response2.iter_bytes.return_value = [b"data3", b"data4"]
        mock_response2.raise_for_status.return_value = None

        # Mock httpx.stream for multiple calls
        mock_httpx_stream.side_effect = [
            Mock(
                __enter__=Mock(return_value=mock_response1),
                __exit__=Mock(return_value=None),
            ),
            Mock(
                __enter__=Mock(return_value=mock_response2),
                __exit__=Mock(return_value=None),
            ),
        ]

        # Mock tqdm progress bars
        mock_pbar = Mock()
        mock_tqdm.return_value.__enter__.return_value = mock_pbar
        mock_tqdm.return_value.__exit__.return_value = None

        result = downloader.stream_to_memory(mock_item, ["B04", "B03"])

        assert len(result) == 2
        assert "B04" in result
        assert "B03" in result
        assert result["B04"] == b"data1data2"
        assert result["B03"] == b"data3data4"

        # Verify tqdm was called with leave=False
        for call in mock_tqdm.call_args_list:
            assert call[1]["leave"] is False

    @patch("httpx.stream")
    def test_stream_to_memory_missing_asset(self, mock_httpx_stream):
        """Test streaming with missing asset."""
        downloader = MspcDownloader()

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.assets = {"B04": Mock()}

        result = downloader.stream_to_memory(
            mock_item, ["B04", "B08"]
        )  # B08 doesn't exist

        assert len(result) == 1
        assert "B04" in result
        assert "B08" not in result

    @patch("httpx.stream")
    def test_stream_to_memory_failure(self, mock_httpx_stream):
        """Test streaming to memory with HTTP error."""
        downloader = MspcDownloader()

        mock_asset = Mock()
        mock_asset.href = "https://example.com/test.tif"

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.assets = {"B04": mock_asset}

        # Mock HTTP error
        mock_httpx_stream.side_effect = Exception("Connection failed")

        with pytest.raises(MspcDownloadError) as exc_info:
            downloader.stream_to_memory(mock_item, ["B04"])

        assert "Failed to stream assets to memory" in str(exc_info.value)
        assert "Connection failed" in str(exc_info.value)

    def test_generate_filename_default_pattern(self):
        """Test filename generation with default pattern."""
        downloader = MspcDownloader()

        # Mock STAC item
        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "S2A_MSIL2A_20240615T103021_N0510_R108_T32VNM_20240615T140301"
        mock_item.collection_id = "sentinel-2-l2a"
        mock_item.datetime = datetime(2024, 6, 15, 10, 30, 21)

        asset_name = "B04"
        naming_convention = "{collection}_{date}_{location}_{item_id}_{asset}"
        location_name = "oslo"

        result = downloader._generate_filename(
            mock_item, asset_name, naming_convention, location_name, "geotiff"
        )

        expected = "sentinel-2-l2a_20240615_oslo_S2A_MSIL2A_20240615T103021_N0510_R108_T32VNM_20240615T140301_B04.tif"
        assert result == expected

    def test_generate_filename_no_datetime(self):
        """Test filename generation with no datetime."""
        downloader = MspcDownloader()

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.collection_id = "test-collection"
        mock_item.datetime = None
        mock_item.properties = {}

        result = downloader._generate_filename(
            mock_item, "B04", "{collection}_{date}_{asset}", None, "geotiff"
        )

        expected = "test-collection_unknown_B04.tif"
        assert result == expected

    def test_generate_filename_custom_format(self):
        """Test filename generation with custom format."""
        downloader = MspcDownloader()

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.collection_id = "test-collection"
        mock_item.datetime = datetime(2024, 6, 15)

        result = downloader._generate_filename(
            mock_item, "data", "{collection}_{date}_{asset}", None, "zarr"
        )

        expected = "test-collection_20240615_data.zarr"
        assert result == expected

    def test_generate_filename_image_format(self):
        """Test filename generation with image formats."""
        downloader = MspcDownloader()

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.collection_id = "test-collection"
        mock_item.datetime = datetime(2024, 6, 15)

        # Test JPEG asset
        result = downloader._generate_filename(
            mock_item, "thumbnail.jpg", "{collection}_{asset}", None, "geotiff"
        )
        assert result.endswith(".jpg")

        # Test PNG asset
        result = downloader._generate_filename(
            mock_item, "visual.png", "{collection}_{asset}", None, "geotiff"
        )
        assert result.endswith(".png")

    def test_generate_filename_fallback(self):
        """Test filename generation fallback on error."""
        downloader = MspcDownloader()

        # Mock item that causes error in naming convention
        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.collection_id = None  # This will cause an error
        mock_item.datetime = None

        result = downloader._generate_filename(
            mock_item, "B04", "{collection}_{date}_{asset}", None, "geotiff"
        )

        # Should fall back to simple naming
        assert "test_item" in result
        assert "B04" in result
        assert result.endswith(".tif")

    def test_sanitize_filename(self):
        """Test filename sanitization."""
        downloader = MspcDownloader()

        # Test with invalid characters
        dirty_filename = "test<file>name:with|invalid?chars*.tif"
        result = downloader._sanitize_filename(dirty_filename)

        expected = "test_file_name_with_invalid_chars_.tif"
        assert result == expected

        # Test with spaces
        spaced_filename = "test file name.tif"
        result = downloader._sanitize_filename(spaced_filename)
        assert result == "test_file_name.tif"

        # Test with long filename
        long_filename = "a" * 250 + ".tif"
        result = downloader._sanitize_filename(long_filename)
        assert len(result) <= 200
        assert result.endswith(".tif")

    def test_generate_filename_datetime_from_properties(self):
        """Test filename generation using datetime from properties."""
        downloader = MspcDownloader()

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.collection_id = "test-collection"
        mock_item.datetime = None
        mock_item.properties = {"datetime": "2024-06-15T10:30:21Z"}

        result = downloader._generate_filename(
            mock_item, "B04", "{collection}_{date}_{asset}", None, "geotiff"
        )

        expected = "test-collection_20240615_B04.tif"
        assert result == expected

    def test_generate_filename_invalid_datetime_property(self):
        """Test filename generation with invalid datetime in properties."""
        downloader = MspcDownloader()

        mock_item = Mock(spec=pystac.Item)
        mock_item.id = "test_item"
        mock_item.collection_id = "test-collection"
        mock_item.datetime = None
        mock_item.properties = {"datetime": "invalid-datetime"}

        result = downloader._generate_filename(
            mock_item, "B04", "{collection}_{date}_{asset}", None, "geotiff"
        )

        # Should fall back to "unknown" date
        expected = "test-collection_unknown_B04.tif"
        assert result == expected
