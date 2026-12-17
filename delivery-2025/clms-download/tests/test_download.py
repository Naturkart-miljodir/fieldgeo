"""
Tests for CLMS download functionality.
"""

import pytest
from pathlib import Path
import tempfile
from unittest.mock import patch, MagicMock, AsyncMock
import geopandas as gpd
from shapely.geometry import box

from clms_download.download import CLMSDownloader


class TestCLMSDownloader:
    """Test CLMS downloader."""

    def test_downloader_initialization(self):
        """Test downloader can be initialized."""
        downloader = CLMSDownloader()
        assert downloader.max_concurrent == 3
        assert downloader.session_stats["total_files"] == 0
        assert downloader.session_stats["downloaded_files"] == 0

    def test_downloader_with_custom_concurrency(self):
        """Test downloader with custom concurrency."""
        downloader = CLMSDownloader(max_concurrent=5)
        assert downloader.max_concurrent == 5

    @pytest.mark.asyncio
    async def test_verify_checksum_sha256(self):
        """Test checksum verification with SHA256."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            test_file = Path(tmp_dir) / "test.txt"
            test_content = b"Hello, World!"
            test_file.write_bytes(test_content)

            # Calculate expected checksum
            import hashlib

            expected_checksum = hashlib.sha256(test_content).hexdigest()

            # Test with algorithm prefix
            result = await downloader._verify_checksum(
                test_file, f"sha256:{expected_checksum}"
            )
            assert result is True

            # Test without algorithm prefix
            result = await downloader._verify_checksum(test_file, expected_checksum)
            assert result is True

            # Test with wrong checksum
            wrong_checksum = "sha256:wrong_checksum"
            result = await downloader._verify_checksum(test_file, wrong_checksum)
            assert result is False

    @pytest.mark.asyncio
    async def test_read_chunks(self):
        """Test reading file in chunks."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            test_file = Path(tmp_dir) / "test.txt"
            test_content = b"Hello, World!" * 1000  # Larger content
            test_file.write_bytes(test_content)

            # Use mock file object that simulates aiofiles behavior
            class MockAsyncFile:
                def __init__(self, content):
                    self.content = content
                    self.position = 0

                async def read(self, size):
                    if self.position >= len(self.content):
                        return b""
                    chunk = self.content[self.position : self.position + size]
                    self.position += len(chunk)
                    return chunk

            mock_file = MockAsyncFile(test_content)
            chunks = []
            async for chunk in downloader._read_chunks(mock_file, chunk_size=100):
                chunks.append(chunk)

            reconstructed = b"".join(chunks)
            assert reconstructed == test_content

    @pytest.mark.asyncio
    @patch("clms_download.download.httpx.AsyncClient")
    async def test_download_file_success(self, mock_client):
        """Test successful file download."""
        downloader = CLMSDownloader()

        # Mock response with proper async iteration
        mock_response = MagicMock()
        mock_response.headers = {"content-length": "12"}
        mock_response.raise_for_status = MagicMock()

        async def mock_aiter_bytes(chunk_size=8192):
            yield b"test_content"

        mock_response.aiter_bytes = mock_aiter_bytes

        mock_client_instance = MagicMock()
        mock_client_instance.get = AsyncMock(return_value=mock_response)
        mock_client.return_value.__aenter__ = AsyncMock(
            return_value=mock_client_instance
        )
        mock_client.return_value.__aexit__ = AsyncMock(return_value=None)

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_download.txt"

            result = await downloader.download_file(
                "https://example.com/test.txt", output_path
            )

            assert result is True
            assert output_path.exists()
            assert downloader.session_stats["downloaded_files"] == 1

    @pytest.mark.asyncio
    @patch("clms_download.download.httpx.AsyncClient")
    async def test_download_file_failure(self, mock_client):
        """Test failed file download."""
        downloader = CLMSDownloader()

        # Mock client that raises exception
        mock_client_instance = MagicMock()
        mock_client_instance.get = AsyncMock(side_effect=Exception("Network error"))
        mock_client.return_value.__aenter__ = AsyncMock(
            return_value=mock_client_instance
        )
        mock_client.return_value.__aexit__ = AsyncMock(return_value=None)

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_download.txt"

            result = await downloader.download_file(
                "https://example.com/test.txt", output_path
            )

            assert result is False
            assert downloader.session_stats["failed_files"] == 1

    @pytest.mark.asyncio
    async def test_download_batch(self):
        """Test batch download with mocked downloads."""
        downloader = CLMSDownloader(max_concurrent=2)

        with patch.object(
            downloader, "download_file", new_callable=AsyncMock
        ) as mock_download:
            mock_download.return_value = True

            with tempfile.TemporaryDirectory() as tmp_dir:
                download_tasks = [
                    (
                        "https://example.com/file1.txt",
                        Path(tmp_dir) / "file1.txt",
                        {"checksum": "checksum1"},
                    ),
                    (
                        "https://example.com/file2.txt",
                        Path(tmp_dir) / "file2.txt",
                        {"checksum": "checksum2"},
                    ),
                    (
                        "https://example.com/file3.txt",
                        Path(tmp_dir) / "file3.txt",
                        {"checksum": "checksum3"},
                    ),
                ]

                await downloader.download_batch(download_tasks)

                assert mock_download.call_count == 3

    def test_download_from_geopackage(self):
        """Test downloading from geopackage."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Create test geopackage
            geopackage_path = Path(tmp_dir) / "test.gpkg"
            output_dir = Path(tmp_dir) / "downloads"

            # Create test data
            test_data = {
                "dataset_uid": ["test-dataset"] * 3,
                "year": ["2020", "2021", "2022"],
                "filename": ["file1.tif", "file2.tif", "file3.tif"],
                "download_url": [
                    "https://example.com/file1.tif",
                    "https://example.com/file2.tif",
                    "https://example.com/file3.tif",
                ],
                "file_size": [1000, 2000, 3000],
                "checksum": ["sha256:abc123", "sha256:def456", "sha256:ghi789"],
                "geometry": [box(0, 0, 1, 1)] * 3,
            }

            gdf = gpd.GeoDataFrame(test_data, crs="EPSG:4326")
            gdf.to_file(geopackage_path, driver="GPKG", layer="clms_downloads")

            # Test that method runs without errors
            # The downloads will fail (404) but the method should not raise exceptions
            downloader.download_from_geopackage(geopackage_path, output_dir)
            # Check that session stats were updated
            assert downloader.session_stats["total_files"] == 3
            assert (
                downloader.session_stats["failed_files"] == 3
            )  # All downloads failed (expected)

    def test_download_from_geopackage_missing_file(self):
        """Test downloading from missing geopackage."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_path = Path(tmp_dir) / "missing.gpkg"
            output_dir = Path(tmp_dir) / "downloads"

            with pytest.raises(Exception):
                downloader.download_from_geopackage(missing_path, output_dir)

    def test_log_session_stats(self):
        """Test logging session statistics."""
        downloader = CLMSDownloader()

        # Set up some stats
        downloader.session_stats.update(
            {
                "total_files": 5,
                "downloaded_files": 3,
                "failed_files": 2,
                "total_bytes": 1024 * 1024,  # 1MB
                "start_time": 1000.0,
            }
        )

        with patch("time.time", return_value=1010.0):  # 10 seconds later
            # Should not raise any exceptions
            downloader._log_session_stats()

    def test_download_from_geopackage_skip_existing(self):
        """Test that existing files with correct checksums are skipped."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # Create test geopackage
            geopackage_path = Path(tmp_dir) / "test.gpkg"
            output_dir = Path(tmp_dir) / "downloads"
            output_dir.mkdir()

            # Create existing file
            existing_file = output_dir / "existing.tif"
            existing_content = b"existing content"
            existing_file.write_bytes(existing_content)

            # Calculate checksum
            import hashlib

            expected_checksum = f"sha256:{hashlib.sha256(existing_content).hexdigest()}"

            # Create test data with existing file
            test_data = {
                "dataset_uid": ["test-dataset"],
                "year": ["2020"],
                "filename": ["existing.tif"],
                "download_url": ["https://example.com/existing.tif"],
                "file_size": [1000],
                "checksum": [expected_checksum],
                "geometry": [box(0, 0, 1, 1)],
            }

            gdf = gpd.GeoDataFrame(test_data, crs="EPSG:4326")
            gdf.to_file(geopackage_path, driver="GPKG", layer="clms_downloads")

            # Test that method runs and skips existing files
            try:
                downloader.download_from_geopackage(geopackage_path, output_dir)
                # File should still exist and have correct content
                assert existing_file.exists()
                assert existing_file.read_bytes() == existing_content
            except Exception as e:
                pytest.fail(f"download_from_geopackage raised an exception: {e}")
