"""Integration tests for download functionality.

Tests download functionality with real HTTP requests using respx for mocking
and integration with other components of the system.
"""

from datetime import datetime
import hashlib

import httpx
import pytest
import respx

from cdse_download.auth import CDSEAuth
from cdse_download.download.manager import DownloadManager
from cdse_download.exceptions import CDSEDownloadError
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import StorageConfig


@pytest.fixture
def mock_auth_responses():
    """Mock auth server responses."""
    responses = {}

    # Token response
    responses["token"] = {
        "access_token": "test-access-token",
        "token_type": "Bearer",
        "expires_in": 3600,
        "refresh_token": "test-refresh-token",
    }

    # User info response
    responses["userinfo"] = {
        "sub": "test-user",
        "preferred_username": "testuser",
        "email": "test@example.com",
    }

    return responses


@pytest.fixture
def sample_product_large():
    """Create a larger sample product for download testing."""
    return CDSEProduct(
        id="S2A_MSIL2A_20230101T103251_N0500_R108_T32UPC_20230101T120000",
        collection="sentinel-2-l2a",
        title="Sentinel-2 Level-2A Product",
        description="Test Sentinel-2 product for download",
        geometry={
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
        },
        properties={"datetime": "2023-01-01T10:32:51Z"},
        assets={
            "data": CDSEAsset(
                href="https://download.example.com/data.zip",
                title="Product data",
                media_type="application/zip",
                file_size=5000000,  # 5MB
                roles=["data"],
            )
        },
        download_url="https://download.example.com/sentinel2_product.zip",
        file_size=5000000,
        checksum=None,  # Will be calculated based on test content
        processing_level="L2A",
        platform="SENTINEL-2A",
        instrument="MSI",
        product_type="S2MSI2A",
        sensing_time=datetime(2023, 1, 1, 10, 32, 51),
    )


@pytest.fixture
def test_file_content():
    """Create test file content for downloads."""
    # Create a 5MB test file content
    return b"This is test download content. " * 160000  # Approximately 5MB


@pytest.fixture
def download_manager_with_auth(tmp_path):
    """Create download manager with mocked authentication."""
    # Create auth instance (will be mocked)
    auth = CDSEAuth()

    # Storage configuration
    storage_config = StorageConfig(
        base_path=str(tmp_path),
        organize_by="collection",
        create_subdirs=True,
        verify_checksums=True,
    )

    # Create download manager
    return DownloadManager(
        auth=auth,
        storage_config=storage_config,
        max_concurrent=2,
        chunk_size=8192,
        timeout=30.0,
        max_retries=2,
    )


@pytest.mark.integration
class TestDownloadManagerIntegration:
    """Integration tests for download manager."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_single_product_download_success(
        self,
        download_manager_with_auth,
        sample_product_large,
        test_file_content,
        mock_auth_responses,
    ):
        """Test successful single product download."""
        manager = download_manager_with_auth

        # Mock authentication endpoints
        respx.post(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
        ).mock(return_value=httpx.Response(200, json=mock_auth_responses["token"]))

        respx.get(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/userinfo"
        ).mock(return_value=httpx.Response(200, json=mock_auth_responses["userinfo"]))

        # Mock download endpoint
        download_response = respx.get(sample_product_large.download_url).mock(
            return_value=httpx.Response(
                200,
                content=test_file_content,
                headers={"content-length": str(len(test_file_content))},
            )
        )

        # Authenticate first
        await manager.auth.authenticate("testuser", "testpass")

        # Download product
        result_path = await manager.download_product(sample_product_large)

        # Verify download
        assert result_path.exists()
        assert result_path.stat().st_size == len(test_file_content)

        # Verify content
        with result_path.open("rb") as f:
            downloaded_content = f.read()
        assert downloaded_content == test_file_content

        # Verify HTTP calls
        assert download_response.called

    @respx.mock
    @pytest.mark.asyncio
    async def test_download_with_checksum_verification(
        self,
        download_manager_with_auth,
        sample_product_large,
        test_file_content,
        mock_auth_responses,
    ):
        """Test download with checksum verification."""
        manager = download_manager_with_auth

        # Calculate correct checksum
        correct_checksum = hashlib.md5(test_file_content).hexdigest()
        sample_product_large.checksum = correct_checksum

        # Mock authentication
        respx.post(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
        ).mock(return_value=httpx.Response(200, json=mock_auth_responses["token"]))

        # Mock download
        respx.get(sample_product_large.download_url).mock(
            return_value=httpx.Response(
                200,
                content=test_file_content,
                headers={"content-length": str(len(test_file_content))},
            )
        )

        # Authenticate and download
        await manager.auth.authenticate("testuser", "testpass")
        result_path = await manager.download_product(sample_product_large)

        # Verify successful download
        assert result_path.exists()

        # Test with wrong checksum
        sample_product_large.checksum = "wrong_checksum"
        sample_product_large.id = "different_product_id"

        with pytest.raises(CDSEDownloadError, match="Checksum verification failed"):
            await manager.download_product(sample_product_large)

    @respx.mock
    @pytest.mark.asyncio
    async def test_download_with_resume(
        self,
        download_manager_with_auth,
        sample_product_large,
        test_file_content,
        mock_auth_responses,
    ):
        """Test download resume functionality."""
        manager = download_manager_with_auth

        # Mock authentication
        respx.post(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
        ).mock(return_value=httpx.Response(200, json=mock_auth_responses["token"]))

        # Create partial file (first half of content)
        partial_content = test_file_content[: len(test_file_content) // 2]
        destination = manager.file_handler.generate_file_path(sample_product_large)
        temp_file = destination.with_suffix(destination.suffix + ".tmp")

        destination.parent.mkdir(parents=True, exist_ok=True)
        with temp_file.open("wb") as f:
            f.write(partial_content)

        # Mock range request (resume)
        remaining_content = test_file_content[len(test_file_content) // 2 :]

        def handle_request(request):
            if "Range" in request.headers:
                return httpx.Response(
                    206,  # Partial content
                    content=remaining_content,
                    headers={
                        "content-length": str(len(remaining_content)),
                        "content-range": f"bytes {len(partial_content)}-{len(test_file_content) - 1}/{len(test_file_content)}",
                    },
                )
            return httpx.Response(
                200,
                content=test_file_content,
                headers={"content-length": str(len(test_file_content))},
            )

        respx.get(sample_product_large.download_url).mock(side_effect=handle_request)

        # Authenticate and download (should resume)
        await manager.auth.authenticate("testuser", "testpass")
        result_path = await manager.download_product(sample_product_large)

        # Verify complete download
        assert result_path.exists()
        assert result_path.stat().st_size == len(test_file_content)

        with result_path.open("rb") as f:
            downloaded_content = f.read()
        assert downloaded_content == test_file_content

    @respx.mock
    @pytest.mark.asyncio
    async def test_download_retry_on_failure(
        self,
        download_manager_with_auth,
        sample_product_large,
        test_file_content,
        mock_auth_responses,
    ):
        """Test download retry on network failures."""
        manager = download_manager_with_auth

        # Mock authentication
        respx.post(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
        ).mock(return_value=httpx.Response(200, json=mock_auth_responses["token"]))

        # Mock download with failures then success
        call_count = 0

        def handle_download(request):
            nonlocal call_count
            call_count += 1

            if call_count <= 2:  # First two calls fail
                raise httpx.ConnectError("Connection failed")
            # Third call succeeds
            return httpx.Response(
                200,
                content=test_file_content,
                headers={"content-length": str(len(test_file_content))},
            )

        respx.get(sample_product_large.download_url).mock(side_effect=handle_download)

        # Authenticate and download (should retry and succeed)
        await manager.auth.authenticate("testuser", "testpass")
        result_path = await manager.download_product(sample_product_large)

        # Verify successful download after retries
        assert result_path.exists()
        assert call_count == 3  # Two failures + one success

    @respx.mock
    @pytest.mark.asyncio
    async def test_batch_download_with_mixed_results(
        self,
        download_manager_with_auth,
        sample_product_large,
        test_file_content,
        mock_auth_responses,
    ):
        """Test batch download with some successes and failures."""
        manager = download_manager_with_auth

        # Create multiple products with unique properties to avoid filename collisions
        products = []
        for i in range(5):
            # Create unique sensing time for each product
            sensing_time = datetime(2023, 1, 1 + i, 10, 32, 51)
            product = CDSEProduct(
                id=f"product_{i}",
                collection="sentinel-2-l2a",
                title=f"S2A_MSIL2A_2023010{i + 1}T103251_N0500_R108_T32UPC_2023010{i + 1}T120000",
                description=f"Test product {i}",
                geometry={"type": "Point", "coordinates": [i, i]},  # Unique geometry
                properties={
                    "datetime": f"2023-01-0{i + 1}T10:32:51Z"
                },  # Unique datetime
                assets={},
                download_url=f"https://download.example.com/product_{i}.zip",
                file_size=len(test_file_content),
                checksum=None,  # Disable checksum verification for this test
                processing_level="L2A",
                platform="SENTINEL-2A",
                instrument="MSI",
                product_type="S2MSI2A",
                sensing_time=sensing_time,
            )
            products.append(product)

        # Mock authentication
        respx.post(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
        ).mock(return_value=httpx.Response(200, json=mock_auth_responses["token"]))

        # Mock downloads - some succeed, some fail
        def handle_download(request):
            url = str(request.url)
            if "product_1" in url or "product_3" in url:
                # Simulate failures for products 1 and 3
                raise httpx.ConnectError("Network error")
            # Success for others
            return httpx.Response(
                200,
                content=test_file_content,
                headers={"content-length": str(len(test_file_content))},
            )

        # Mock all product URLs
        for product in products:
            respx.get(product.download_url).mock(side_effect=handle_download)

        # Authenticate and download batch
        await manager.auth.authenticate("testuser", "testpass")
        stats = await manager.download_products(products)

        # Verify results
        assert stats.total_products == 5
        assert stats.completed_products == 3  # products 0, 2, 4
        assert stats.failed_products == 2  # products 1, 3
        assert stats.downloaded_bytes == 3 * len(test_file_content)

    @respx.mock
    @pytest.mark.asyncio
    async def test_concurrent_downloads(
        self,
        download_manager_with_auth,
        test_file_content,
        mock_auth_responses,
    ):
        """Test concurrent download functionality."""
        manager = download_manager_with_auth
        manager._download_config.max_concurrent = 3  # Allow 3 concurrent downloads

        # Create multiple products with unique properties to avoid filename collisions
        products = []
        for i in range(6):
            # Create unique sensing time for each product
            sensing_time = datetime(2023, 1, 1 + i, 10, 32, 51)
            product = CDSEProduct(
                id=f"concurrent_product_{i}",
                collection="sentinel-2-l2a",
                title=f"S2A_MSIL2A_2023010{i + 1}T103251_N0500_R108_T32UP{chr(67 + i)}_2023010{i + 1}T120000",
                description=f"Test concurrent product {i}",
                geometry={"type": "Point", "coordinates": [i, i]},  # Unique geometry
                properties={
                    "datetime": f"2023-01-0{i + 1}T10:32:51Z"
                },  # Unique datetime
                assets={},
                download_url=f"https://download.example.com/concurrent_{i}.zip",
                file_size=len(test_file_content),
                checksum=None,  # Disable checksum verification for this test
                processing_level="L2A",
                platform="SENTINEL-2A",
                instrument="MSI",
                product_type="S2MSI2A",
                sensing_time=sensing_time,
            )
            products.append(product)

        # Mock authentication
        respx.post(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
        ).mock(return_value=httpx.Response(200, json=mock_auth_responses["token"]))

        # Track concurrent requests
        active_requests = set()
        max_concurrent_seen = 0

        def handle_download(request):
            nonlocal max_concurrent_seen

            # Add this request to active set
            request_id = str(request.url)
            active_requests.add(request_id)

            # Track maximum concurrent requests
            max_concurrent_seen = max(max_concurrent_seen, len(active_requests))

            # Simulate some processing time
            import time

            time.sleep(0.1)

            # Remove this request from active set
            active_requests.discard(request_id)

            return httpx.Response(
                200,
                content=test_file_content,
                headers={"content-length": str(len(test_file_content))},
            )

        # Mock all product URLs
        for product in products:
            respx.get(product.download_url).mock(side_effect=handle_download)

        # Authenticate and download
        await manager.auth.authenticate("testuser", "testpass")
        stats = await manager.download_products(products)

        # Verify all downloads succeeded
        assert stats.total_products == 6
        assert stats.completed_products == 6
        assert stats.failed_products == 0

        # Verify concurrency was respected (this is tricky to test reliably)
        # In practice, the semaphore should limit concurrent requests
        assert max_concurrent_seen <= manager.max_concurrent

    @pytest.mark.asyncio
    async def test_session_persistence(
        self,
        download_manager_with_auth,
        sample_product_large,
        tmp_path,
    ):
        """Test download session persistence."""
        manager = download_manager_with_auth

        # Create session with products
        products = [sample_product_large]
        session = manager.create_session("persistent_session", products)

        # Add some download results
        session.add_completed_download(
            sample_product_large.id, tmp_path / "downloaded_file.zip"
        )

        # Save session
        session_file = tmp_path / "session.json"
        manager.save_session("persistent_session", session_file)

        assert session_file.exists()

        # Clear manager sessions
        manager.remove_session("persistent_session")
        assert manager.get_session("persistent_session") is None

        # Load session
        loaded_session = manager.load_session(session_file)

        # Verify session was restored
        assert loaded_session.session_id == "persistent_session"
        assert len(loaded_session.products) == 1
        assert len(loaded_session.completed_downloads) == 1
        assert sample_product_large.id in loaded_session.completed_downloads

        # Verify it's tracked in manager
        assert manager.get_session("persistent_session") == loaded_session

    @pytest.mark.asyncio
    async def test_progress_tracking_integration(
        self,
        download_manager_with_auth,
        sample_product_large,
    ):
        """Test integration with progress tracking."""
        manager = download_manager_with_auth

        # Track progress callbacks
        progress_updates = []

        def progress_callback(downloaded, total):
            progress_updates.append((downloaded, total))

        # Test progress tracking (without actual download)
        tracker = manager.progress_tracker

        # Start session
        session = tracker.start_session(
            "progress_test", 1, sample_product_large.file_size
        )
        assert session.session_id == "progress_test"

        # Start task
        task_id = tracker.start_task(
            sample_product_large.id, sample_product_large.file_size, "progress_test"
        )

        # Simulate progress updates
        tracker.update_task(task_id, 1000000)  # 1MB
        tracker.update_task(task_id, 3000000)  # 3MB
        tracker.complete_task(task_id)

        # Verify tracking
        task = tracker.get_task(task_id)
        assert task.status == "completed"
        assert task.downloaded_bytes == sample_product_large.file_size

        session = tracker.get_session("progress_test")
        assert session.completed_products == 1

    def test_storage_organization(
        self, download_manager_with_auth, sample_product_large
    ):
        """Test file storage organization."""
        manager = download_manager_with_auth

        # Test different organization strategies
        test_cases = [
            ("collection", lambda p: p.collection),
            ("platform", lambda p: p.platform),
            ("date", lambda p: p.sensing_time.strftime("%Y/%m/%d")),
        ]

        for organize_by, expected_path_func in test_cases:
            manager.storage_config.organize_by = organize_by

            file_path = manager.file_handler.generate_file_path(sample_product_large)
            expected_dir = expected_path_func(sample_product_large)

            # Verify path contains expected organization
            import os

            assert expected_dir.replace("/", os.sep) in str(file_path.parent)

    def test_file_naming_patterns(
        self, download_manager_with_auth, sample_product_large
    ):
        """Test custom filename patterns."""
        manager = download_manager_with_auth

        # Test custom filename pattern
        manager.storage_config.filename_pattern = (
            "{platform}_{sensing_date}_{product_type}"
        )

        file_path = manager.file_handler.generate_file_path(sample_product_large)

        f"{sample_product_large.platform}_{sample_product_large.sensing_time.strftime('%Y%m%d')}_{sample_product_large.product_type}"

        # Should contain the expected elements
        assert sample_product_large.platform in file_path.name
        assert sample_product_large.product_type in file_path.name
        assert "20230101" in file_path.name  # Date format


@pytest.mark.integration
class TestDownloadErrorHandling:
    """Integration tests for download error handling."""

    @respx.mock
    @pytest.mark.asyncio
    async def test_authentication_error_handling(
        self,
        download_manager_with_auth,
        sample_product_large,
    ):
        """Test handling of authentication errors during download."""
        manager = download_manager_with_auth

        # Mock failed authentication
        respx.post(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
        ).mock(return_value=httpx.Response(401, json={"error": "invalid_credentials"}))

        # Download should fail with authentication error
        with pytest.raises(CDSEDownloadError, match="Authentication failed"):
            await manager.download_product(sample_product_large)

    @respx.mock
    @pytest.mark.asyncio
    async def test_http_error_handling(
        self,
        download_manager_with_auth,
        sample_product_large,
        mock_auth_responses,
    ):
        """Test handling of various HTTP errors."""
        manager = download_manager_with_auth

        # Mock successful authentication
        respx.post(
            "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
        ).mock(return_value=httpx.Response(200, json=mock_auth_responses["token"]))

        # Test different HTTP error codes
        error_codes = [404, 500, 503]

        for status_code in error_codes:
            # Mock download failure
            respx.get(sample_product_large.download_url).mock(
                return_value=httpx.Response(status_code, text="Server error")
            )

            # Download should fail
            await manager.auth.authenticate("testuser", "testpass")
            with pytest.raises(CDSEDownloadError):
                await manager.download_product(sample_product_large)

    @pytest.mark.asyncio
    async def test_disk_space_handling(
        self,
        download_manager_with_auth,
        sample_product_large,
    ):
        """Test handling of insufficient disk space."""

        # This test would require mocking the filesystem
        # For now, just verify the method handles errors gracefully

        # Create a product with very large size
        large_product = sample_product_large
        large_product.file_size = 10**15  # 1 PB - should exceed available space

        # The actual disk space check would happen during download
        # This is a placeholder for more comprehensive disk space testing
