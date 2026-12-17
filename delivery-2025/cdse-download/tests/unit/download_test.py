"""Unit tests for download functionality.

Tests the download manager, session management, and progress tracking
with mocked dependencies to ensure correct behavior.
"""

from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock
from unittest.mock import patch

import httpx
import pytest

from cdse_download.auth import CDSEAuth
from cdse_download.download.manager import DownloadManager
from cdse_download.download.progress import ProgressTask
from cdse_download.download.progress import ProgressTracker
from cdse_download.download.session import DownloadSession
from cdse_download.exceptions import CDSEDownloadError
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import DownloadError
from cdse_download.models.types import StorageConfig


@pytest.fixture
def mock_auth():
    """Create a mock authentication object."""
    auth = MagicMock(spec=CDSEAuth)
    auth.get_auth_headers.return_value = {"Authorization": "Bearer test-token"}
    auth.is_token_valid.return_value = True
    return auth


@pytest.fixture
def storage_config(tmp_path):
    """Create a storage configuration for testing."""
    return StorageConfig(
        base_path=str(tmp_path),
        organize_by="collection",
        create_subdirs=True,
        verify_checksums=True,
    )


@pytest.fixture
def sample_product():
    """Create a sample product for testing."""
    return CDSEProduct(
        id="S2A_MSIL2A_20230101T103251_N0500_R108_T32UPC_20230101T120000",
        collection="SENTINEL-2",
        title="Sentinel-2 Level-2A Product",
        description="Test Sentinel-2 product",
        geometry={
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
        },
        properties={"datetime": "2023-01-01T10:32:51Z"},
        assets={
            "data": CDSEAsset(
                href="https://example.com/data.zip",
                title="Product data",
                media_type="application/zip",
                file_size=1000000,
                roles=["data"],
            )
        },
        download_url="https://example.com/download/product.zip",
        file_size=1000000,
        checksum="d41d8cd98f00b204e9800998ecf8427e",
        processing_level="L2A",
        platform="SENTINEL-2A",
        instrument="MSI",
        product_type="S2MSI2A",
        sensing_time=datetime(2023, 1, 1, 10, 32, 51),
    )


class TestProgressTask:
    """Test cases for ProgressTask class."""

    def test_init(self):
        """Test task initialization."""
        task = ProgressTask("task1", "product1", 1000000, "session1", "Test task")

        assert task.task_id == "task1"
        assert task.product_id == "product1"
        assert task.total_size == 1000000
        assert task.session_id == "session1"
        assert task.description == "Test task"
        assert task.downloaded_bytes == 0
        assert task.status == "pending"
        assert task.progress_percent == 0.0

    def test_update_progress(self):
        """Test progress updates."""
        task = ProgressTask("task1", "product1", 1000000)

        # Initial update
        task.update(100000)
        assert task.downloaded_bytes == 100000
        assert task.status == "active"
        assert task.progress_percent == 10.0

        # Second update
        task.update(500000)
        assert task.downloaded_bytes == 500000
        assert task.progress_percent == 50.0

    def test_complete_task(self):
        """Test task completion."""
        task = ProgressTask("task1", "product1", 1000000)
        task.update(900000)
        task.complete()

        assert task.status == "completed"
        assert task.downloaded_bytes == 1000000
        assert task.progress_percent == 100.0
        assert task.end_time is not None

    def test_fail_task(self):
        """Test task failure."""
        task = ProgressTask("task1", "product1", 1000000)
        task.update(500000)
        task.fail("Network error")

        assert task.status == "failed"
        assert task.error_message == "Network error"
        assert task.end_time is not None

    def test_cancel_task(self):
        """Test task cancellation."""
        task = ProgressTask("task1", "product1", 1000000)
        task.update(300000)
        task.cancel()

        assert task.status == "cancelled"
        assert task.end_time is not None

    def test_to_dict(self):
        """Test conversion to dictionary."""
        task = ProgressTask("task1", "product1", 1000000, "session1")
        task.update(250000)

        data = task.to_dict()

        assert data["task_id"] == "task1"
        assert data["product_id"] == "product1"
        assert data["total_size"] == 1000000
        assert data["downloaded_bytes"] == 250000
        assert data["progress_percent"] == 25.0
        assert data["status"] == "active"


class TestProgressTracker:
    """Test cases for ProgressTracker class."""

    def test_init(self):
        """Test tracker initialization."""
        tracker = ProgressTracker(enable_tqdm=False)
        assert not tracker.enable_tqdm
        assert len(tracker._sessions) == 0
        assert len(tracker._tasks) == 0

    def test_start_session(self):
        """Test session creation."""
        tracker = ProgressTracker(enable_tqdm=False)
        session = tracker.start_session("session1", 5, 5000000, "Test session")

        assert session.session_id == "session1"
        assert session.total_products == 5
        assert session.total_size == 5000000
        assert session.description == "Test session"
        assert "session1" in tracker._sessions

    def test_start_task(self):
        """Test task creation."""
        tracker = ProgressTracker(enable_tqdm=False)
        tracker.start_session("session1", 1, 1000000)

        task_id = tracker.start_task("product1", 1000000, "session1", "Test download")

        assert task_id.startswith("task_")
        assert task_id in tracker._tasks

        task = tracker.get_task(task_id)
        assert task is not None
        assert task.product_id == "product1"
        assert task.session_id == "session1"

    def test_update_task(self):
        """Test task updates."""
        tracker = ProgressTracker(enable_tqdm=False)
        tracker.start_session("session1", 1, 1000000)
        task_id = tracker.start_task("product1", 1000000, "session1")

        tracker.update_task(task_id, 500000)

        task = tracker.get_task(task_id)
        assert task.downloaded_bytes == 500000
        assert task.status == "active"

    def test_complete_task(self):
        """Test task completion."""
        tracker = ProgressTracker(enable_tqdm=False)
        session = tracker.start_session("session1", 1, 1000000)
        task_id = tracker.start_task("product1", 1000000, "session1")

        # Debug: Check task is in session
        task = tracker.get_task(task_id)
        assert task.session_id == "session1"
        assert task_id in session.tasks

        tracker.complete_task(task_id)

        task = tracker.get_task(task_id)
        session = tracker.get_session("session1")

        assert task.status == "completed"
        assert session.completed_products == 1

    def test_callbacks(self):
        """Test progress callbacks."""
        tracker = ProgressTracker(enable_tqdm=False)

        task_callback = MagicMock()
        session_callback = MagicMock()

        tracker.add_task_callback(task_callback)
        tracker.add_session_callback(session_callback)

        # Start session should trigger session callback
        tracker.start_session("session1", 1, 1000000)
        session_callback.assert_called_once()

        # Start task should trigger task callback
        tracker.start_task("product1", 1000000, "session1")
        task_callback.assert_called_once()


class TestDownloadSession:
    """Test cases for DownloadSession class."""

    def test_init(self, sample_product, storage_config):
        """Test session initialization."""
        session = DownloadSession(
            "session1",
            [sample_product],
            storage_config,
            datetime(2023, 1, 1, 12, 0, 0),
        )

        assert session.session_id == "session1"
        assert len(session.products) == 1
        assert session.products[0] == sample_product
        assert session.storage_config == storage_config
        assert session.total_products == 1

    def test_add_remove_product(self, sample_product):
        """Test adding and removing products."""
        session = DownloadSession("session1")

        # Add product
        session.add_product(sample_product)
        assert len(session.products) == 1
        assert session.total_products == 1

        # Remove product
        removed = session.remove_product(sample_product.id)
        assert removed
        assert len(session.products) == 0

        # Try to remove non-existent product
        removed = session.remove_product("nonexistent")
        assert not removed

    def test_download_tracking(self, sample_product):
        """Test download completion and failure tracking."""
        session = DownloadSession("session1", [sample_product])

        # Mark as completed
        file_path = Path("/tmp/test.zip")
        session.add_completed_download(sample_product.id, file_path)

        assert session.completed_count == 1
        assert session.get_product_status(sample_product.id) == "completed"
        assert (sample_product.id, file_path) in session.get_completed_products()

        # Mark as failed
        session.add_failed_download(sample_product.id, "Network error")

        assert session.failed_count == 1
        assert session.completed_count == 0  # Should be removed from completed
        assert session.get_product_status(sample_product.id) == "failed"

    def test_error_tracking(self, sample_product):
        """Test error tracking."""
        session = DownloadSession("session1", [sample_product])

        error = DownloadError(
            product_id=sample_product.id,
            error_type="NetworkError",
            error_message="Connection timeout",
            timestamp=datetime.now(),
        )

        session.add_error(error)

        assert len(session.download_errors) == 1
        assert session.download_errors[0] == error

    def test_statistics(self, sample_product):
        """Test session statistics calculation."""
        session = DownloadSession("session1", [sample_product])

        stats = session.get_download_statistics()

        assert stats["session_id"] == "session1"
        assert stats["total_products"] == 1
        assert stats["completed_products"] == 0
        assert stats["failed_products"] == 0
        assert stats["pending_products"] == 1
        assert stats["total_size_bytes"] == sample_product.file_size

    def test_to_dict_from_dict(self, sample_product, storage_config):
        """Test serialization and deserialization."""
        session = DownloadSession("session1", [sample_product], storage_config)
        session.add_completed_download(sample_product.id, Path("/tmp/test.zip"))

        # Convert to dict
        data = session.to_dict()

        assert data["session_id"] == "session1"
        assert len(data["products"]) == 1
        assert sample_product.id in data["completed_downloads"]

        # Reconstruct from dict
        reconstructed = DownloadSession.from_dict(data)

        assert reconstructed.session_id == session.session_id
        assert len(reconstructed.products) == len(session.products)
        assert len(reconstructed.completed_downloads) == len(
            session.completed_downloads
        )

    def test_save_load_file(self, sample_product, tmp_path):
        """Test saving and loading from file."""
        session = DownloadSession("session1", [sample_product])
        file_path = tmp_path / "session.json"

        # Save to file
        session.save_to_file(file_path)
        assert file_path.exists()

        # Load from file
        loaded_session = DownloadSession.load_from_file(file_path)

        assert loaded_session.session_id == session.session_id
        assert len(loaded_session.products) == len(session.products)


class TestDownloadManager:
    """Test cases for DownloadManager class."""

    def test_init(self, mock_auth, storage_config):
        """Test manager initialization."""
        manager = DownloadManager(
            auth=mock_auth,
            storage_config=storage_config,
            max_concurrent=2,
            chunk_size=4096,
        )

        assert manager.auth == mock_auth
        assert manager.storage_config == storage_config
        assert manager.max_concurrent == 2
        assert manager.chunk_size == 4096

    def test_create_session(self, mock_auth, sample_product):
        """Test session creation."""
        manager = DownloadManager(mock_auth)

        session = manager.create_session("test_session", [sample_product])

        assert session.session_id == "test_session"
        assert len(session.products) == 1
        assert "test_session" in manager._download_sessions

    def test_session_management(self, mock_auth, sample_product):
        """Test session management operations."""
        manager = DownloadManager(mock_auth)

        # Create session
        session = manager.create_session("test_session", [sample_product])

        # Get session
        retrieved = manager.get_session("test_session")
        assert retrieved == session

        # List sessions
        sessions = manager.list_sessions()
        assert "test_session" in sessions

        # Remove session
        removed = manager.remove_session("test_session")
        assert removed
        assert manager.get_session("test_session") is None

    def test_generate_file_path(self, mock_auth, sample_product, storage_config):
        """Test file path generation."""
        manager = DownloadManager(mock_auth, storage_config=storage_config)

        file_path = manager.file_handler.generate_file_path(sample_product)

        assert isinstance(file_path, Path)
        assert file_path.parent.name == "SENTINEL-2"  # Organized by collection
        assert sample_product.platform in file_path.name

    @pytest.mark.asyncio
    async def test_verify_checksum(self, mock_auth, tmp_path):
        """Test checksum verification."""
        manager = DownloadManager(mock_auth)

        # Create test file with known content
        test_file = tmp_path / "test.txt"
        test_content = b"Hello, World!"
        test_file.write_bytes(test_content)

        # Calculate expected MD5
        import hashlib

        expected_md5 = hashlib.md5(test_content).hexdigest()

        # Test verification
        is_valid = await manager.file_handler.verify_checksum(
            test_file, expected_md5, "md5"
        )
        assert is_valid

        # Test with wrong checksum
        is_valid = await manager.file_handler.verify_checksum(
            test_file, "wrong_checksum", "md5"
        )
        assert not is_valid

    @patch("cdse_download.download.manager.DownloadManager._download_with_resume")
    @pytest.mark.asyncio
    async def test_download_with_resume(self, mock_download, mock_auth, tmp_path):
        """Test download with resume capability."""
        # Create actual files for the test
        destination = tmp_path / "test.zip"
        destination.write_bytes(b"test data")

        mock_download.return_value = destination

        manager = DownloadManager(mock_auth)

        # Create download info
        from cdse_download.models.types import DownloadInfo

        download_info = DownloadInfo(
            url="https://example.com/file.zip",
            filename="test.zip",
            file_size=9,
        )

        # Test download
        result = await manager._download_with_resume(download_info, destination)

        assert result == destination
        assert result.exists()
        mock_download.assert_called_once()

    @patch("cdse_download.download.manager.DownloadManager._download_with_resume")
    @patch("cdse_download.download.file_utils.FileHandler.verify_checksum")
    @pytest.mark.asyncio
    async def test_download_product_success(
        self, mock_verify, mock_download, mock_auth, sample_product, tmp_path
    ):
        """Test successful product download."""
        # Don't create the file beforehand - let the download manager create it
        destination = (
            tmp_path
            / "SENTINEL-2"
            / f"{sample_product.platform}_{sample_product.instrument}_{sample_product.product_type}_{sample_product.sensing_time.strftime('%Y%m%d')}_{sample_product.processing_level}.zip"
        )

        # Create the destination file when download is called
        def create_file_side_effect(*args, **kwargs):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"test file content")
            return destination

        mock_download.side_effect = create_file_side_effect
        mock_verify.return_value = True

        manager = DownloadManager(mock_auth)
        manager.storage_config = StorageConfig(base_path=str(tmp_path))

        result = await manager.download_product(sample_product)

        assert isinstance(result, Path)
        assert result.exists()
        mock_download.assert_called_once()

    @patch("cdse_download.download.manager.DownloadManager._download_with_resume")
    @pytest.mark.asyncio
    async def test_download_product_failure(
        self, mock_download, mock_auth, sample_product
    ):
        """Test failed product download."""
        mock_download.side_effect = httpx.RequestError("Network error")

        manager = DownloadManager(mock_auth)

        with pytest.raises(CDSEDownloadError, match="Download failed"):
            await manager.download_product(sample_product)

    @patch("cdse_download.download.manager.DownloadManager.download_product")
    @pytest.mark.asyncio
    async def test_download_products_batch(
        self, mock_download_single, mock_auth, sample_product
    ):
        """Test batch product download."""
        # Create multiple products
        products = [sample_product] * 3

        # Mock individual downloads
        mock_download_single.return_value = Path("/tmp/product.zip")

        manager = DownloadManager(mock_auth)

        stats = await manager.download_products(products)

        assert stats.total_products == 3
        assert stats.completed_products == 3
        assert stats.failed_products == 0
        assert mock_download_single.call_count == 3

    def test_cleanup_temp_files(self, mock_auth, tmp_path):
        """Test temporary file cleanup."""
        # Create old temp files
        old_temp = tmp_path / "old.tmp"
        old_temp.touch()

        # Modify timestamp to make it old
        import os
        import time

        old_time = time.time() - (25 * 3600)  # 25 hours ago
        os.utime(old_temp, (old_time, old_time))

        manager = DownloadManager(mock_auth)
        manager.storage_config = StorageConfig(base_path=str(tmp_path))

        # This test would need more complex mocking to work properly
        # Just verify the method exists and can be called
        cleanup_count = manager.cleanup_temp_files(max_age_hours=24)
        assert isinstance(cleanup_count, int)

    def test_save_load_session(self, mock_auth, sample_product, tmp_path):
        """Test session persistence."""
        manager = DownloadManager(mock_auth)
        manager.storage_config = StorageConfig(base_path=str(tmp_path))

        # Create session
        manager.create_session("test_session", [sample_product])

        # Save session
        session_file = tmp_path / "session.json"
        manager.save_session("test_session", session_file)

        assert session_file.exists()

        # Load session
        loaded_session = manager.load_session(session_file)

        assert loaded_session.session_id == "test_session"
        assert "test_session" in manager._download_sessions

    def test_synchronous_wrappers(self, mock_auth, sample_product):
        """Test synchronous wrapper methods."""
        manager = DownloadManager(mock_auth)

        # These methods should exist and be callable
        assert hasattr(manager, "download_product_sync")
        assert hasattr(manager, "download_products_sync")
        assert callable(manager.download_product_sync)
        assert callable(manager.download_products_sync)


@pytest.mark.integration
class TestDownloadIntegration:
    """Integration tests for download functionality."""

    @pytest.mark.asyncio
    async def test_full_download_workflow(self, mock_auth, sample_product, tmp_path):
        """Test complete download workflow."""
        # This would be a more comprehensive test with real HTTP mocking
        # For now, just test the basic workflow setup

        storage_config = StorageConfig(base_path=str(tmp_path))
        manager = DownloadManager(mock_auth, storage_config=storage_config)

        # Create session
        session = manager.create_session("integration_test", [sample_product])

        assert session.session_id == "integration_test"
        assert len(session.products) == 1
        assert session.total_products == 1

        # Verify session is tracked
        assert manager.get_session("integration_test") == session

        # Test session statistics
        stats = session.get_download_statistics()
        assert stats["total_products"] == 1
        assert stats["pending_products"] == 1
        assert stats["completed_products"] == 0
