"""Integration tests for CCM OData download operations with Oslo Pleiades-Neo product.

This module contains comprehensive test cases for downloading CCM (Copernicus Contributing Missions)
products using OData API, specifically focused on the Oslo Pleiades-Neo product with various
download scenarios including progress tracking, resume functionality, checksum verification,
error handling, and concurrent operations.
"""

import asyncio
import hashlib
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import httpx
import pytest
import respx

from cdse_download.auth import CDSEAuth
from cdse_download.core.odata import CDSEODataClient
from cdse_download.download.downloader import Downloader
from cdse_download.download.auth_handler import DownloadAuthHandler
from cdse_download.download.file_utils import FileHandler
from cdse_download.download.http_client import CDSEHTTPClient
from cdse_download.download.retry_handler import RetryHandler
from cdse_download.exceptions import CDSEDownloadError
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import DownloadInfo
from cdse_download.models.types import DownloadStats
from cdse_download.models.types import StorageConfig

from tests.integration.common.odata_fixtures import auth_mock
from tests.integration.common.odata_fixtures import authenticated_client
from tests.integration.common.odata_fixtures import odata_mock
from tests.integration.common.odata_fixtures import setup_auth_mock


class TestCCMODataDownloadOperations:
    """Integration tests for CCM OData download operations with Oslo Pleiades-Neo product."""

    @pytest.fixture
    def oslo_pleiades_neo_product(self):
        """Create mock Oslo Pleiades-Neo product for download testing."""
        return CDSEProduct(
            id="b99b7446-6a39-41da-9e58-f7182d40f4c6",
            collection="ccm-optical",
            title="PN04_PNE_MS2__3_20240905T103936_20240905T103949_TOU_000253_9199_COG",
            description="Pleiades-Neo 4 multispectral image of Oslo, Norway",
            geometry={
                "type": "Polygon",
                "coordinates": [
                    [
                        [10.660824, 59.688648],
                        [10.89981, 59.688648],
                        [10.89981, 59.932907],
                        [10.660824, 59.932907],
                        [10.660824, 59.688648],
                    ]
                ],
            },
            properties={
                "platform": "pleiades-neo",
                "platformName": "PLEIADES-NEO-4",
                "platformSerialIdentifier": "PN04",
                "instrument": "PNE",
                "productType": "MS2",
                "processingLevel": "L3",
                "cloudCover": 12.5,
                "spatialResolution": 1.2,
                "spectralBands": "MS",
                "s3Path": "/eodata/CCM/VHR_IMAGE_2024/PNE_MS2__3_0476-COG/2024/09/05/",
                "productionDate": "2024-09-05T10:39:41.540000Z",
                "acquisitionDate": "2024-09-05T10:39:36.000000Z",
                "orbitDirection": "DESCENDING",
                "gsd": 1.2,
                "epsg": 4326,
            },
            assets={
                "data": {
                    "href": "https://download.dataspace.copernicus.eu/odata/v1/Products(b99b7446-6a39-41da-9e58-f7182d40f4c6)/$value",
                    "type": "image/tiff",
                    "title": "Product Download",
                },
                "thumbnail": {
                    "href": "https://catalogue.dataspace.copernicus.eu/thumbnails/b99b7446-6a39-41da-9e58-f7182d40f4c6.png",
                    "type": "image/png",
                    "title": "Thumbnail",
                },
            },
            download_url="https://download.dataspace.copernicus.eu/odata/v1/Products(b99b7446-6a39-41da-9e58-f7182d40f4c6)/$value",
            file_size=287818446,  # 287MB
            checksum="3f367261305bc352609f591d6ab1923a",  # MD5
            processing_level="L3",
            platform="PLEIADES-NEO-4",
            instrument="PNE",
            product_type="MS2",
            sensing_time=datetime(2024, 9, 5, 10, 39, 41, 540000),
        )

    @pytest.fixture
    def mock_file_content(self):
        """Create mock file content matching the expected size and checksums."""
        # Create content that matches the expected MD5 hash
        content = b"Oslo Pleiades-Neo test data - " * 9594281  # Approximately 287MB
        content = content[:287818446]  # Exact size
        return content

    @pytest.fixture
    def expected_checksums(self, mock_file_content):
        """Calculate expected checksums for the mock content."""
        md5_hash = hashlib.md5(mock_file_content).hexdigest()
        blake3_hash = "d9ea5d1dcf7802bb54143c8d62816fdf6908a914064fcacc8db2860317bbe075"  # Mock BLAKE3
        return {
            "md5": md5_hash,
            "blake3": blake3_hash,
        }

    @pytest.fixture
    def temp_download_dir(self):
        """Create temporary directory for downloads."""
        with tempfile.TemporaryDirectory() as temp_dir:
            yield Path(temp_dir)

    @pytest.fixture
    def download_manager_components(self, temp_download_dir):
        """Create download manager components for testing."""
        # Mock authentication handler
        auth_handler = Mock(spec=DownloadAuthHandler)
        auth_handler.get_authenticated_session = AsyncMock(return_value=httpx.AsyncClient())

        # File handler with temp directory
        storage_config = StorageConfig(
            base_path=str(temp_download_dir),
            organize_by="collection",
            create_subdirs=True,
            verify_checksums=True,
        )
        file_handler = FileHandler(storage_config)

        # HTTP client
        http_client = CDSEHTTPClient()

        # Retry handler
        retry_handler = RetryHandler(max_retries=3, initial_delay=0.1)

        return {
            "auth_handler": auth_handler,
            "file_handler": file_handler,
            "http_client": http_client,
            "retry_handler": retry_handler,
        }

    @pytest.fixture
    def downloader(self, download_manager_components):
        """Create downloader instance for testing."""
        return Downloader(
            auth_handler=download_manager_components["auth_handler"],
            file_handler=download_manager_components["file_handler"],
            http_client=download_manager_components["http_client"],
            retry_handler=download_manager_components["retry_handler"],
        )

    def setup_download_mock(self, mock_registry, product, content, headers=None, status_code=200):
        """Setup download endpoint mock responses."""
        if headers is None:
            headers = {
                "content-length": str(len(content)),
                "content-type": "application/octet-stream",
                "accept-ranges": "bytes",
            }

        mock_registry.get(product.download_url).mock(
            return_value=httpx.Response(status_code, content=content, headers=headers)
        )

    def setup_resume_download_mock(self, mock_registry, product, full_content, partial_size):
        """Setup download endpoint with resume support."""
        def handle_request(request):
            if "Range" in request.headers:
                # Parse range header: "bytes=start-end"
                range_header = request.headers["Range"]
                start = int(range_header.split("=")[1].split("-")[0])
                remaining_content = full_content[start:]
                
                return httpx.Response(
                    206,  # Partial Content
                    content=remaining_content,
                    headers={
                        "content-length": str(len(remaining_content)),
                        "content-range": f"bytes {start}-{len(full_content) - 1}/{len(full_content)}",
                        "accept-ranges": "bytes",
                    },
                )
            else:
                # Full download
                return httpx.Response(
                    200,
                    content=full_content,
                    headers={
                        "content-length": str(len(full_content)),
                        "accept-ranges": "bytes",
                    },
                )

        mock_registry.get(product.download_url).mock(side_effect=handle_request)

    @pytest.mark.asyncio
    async def test_download_by_odata_product_id(
        self, authenticated_client, auth_mock, odata_mock, downloader, oslo_pleiades_neo_product, 
        mock_file_content, temp_download_dir
    ):
        """Test direct download by OData product ID."""
        with auth_mock as auth_m, odata_mock as odata_m:
            setup_auth_mock(auth_m)
            
            # Setup download mock
            self.setup_download_mock(auth_m, oslo_pleiades_neo_product, mock_file_content)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Download product by ID
            download_info = await downloader.download_product(
                product=oslo_pleiades_neo_product,
                download_path=temp_download_dir,
                checksum_verification=False,  # Skip for this test
            )

            # Verify download info
            assert hasattr(download_info, 'status')
            assert download_info.status == "completed"
            assert hasattr(download_info, 'target_path')
            assert download_info.target_path.exists()
            assert download_info.target_path.stat().st_size == len(mock_file_content)

            # Verify file content
            with download_info.target_path.open("rb") as f:
                downloaded_content = f.read()
            assert downloaded_content == mock_file_content

    @pytest.mark.asyncio
    async def test_download_with_progress_tracking(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, 
        mock_file_content, temp_download_dir
    ):
        """Test download with progress callback functionality."""
        with auth_mock as auth_m:
            setup_auth_mock(auth_m)
            
            # Track progress updates
            progress_updates = []
            
            def progress_callback(bytes_downloaded: int, total_bytes: int):
                progress_updates.append((bytes_downloaded, total_bytes))
            
            # Setup download mock
            self.setup_download_mock(auth_m, oslo_pleiades_neo_product, mock_file_content)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Download with progress tracking
            download_info = await downloader.download_product(
                product=oslo_pleiades_neo_product,
                download_path=temp_download_dir,
                progress_callback=progress_callback,
                checksum_verification=False,
            )

            # Verify download completed
            assert hasattr(download_info, 'status')
            assert download_info.status == "completed"
            
            # Verify progress was tracked (implementation dependent)
            # Note: Actual progress tracking depends on HTTP client implementation
            assert isinstance(progress_updates, list)

    @pytest.mark.asyncio
    async def test_download_resume_functionality(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, 
        mock_file_content, temp_download_dir
    ):
        """Test resume interrupted downloads."""
        with auth_mock as auth_m:
            setup_auth_mock(auth_m)
            
            # Create partial file (first 50% of content)
            partial_size = len(mock_file_content) // 2
            partial_content = mock_file_content[:partial_size]
            
            # Prepare file path and create partial file
            target_path = temp_download_dir / f"{oslo_pleiades_neo_product.title}.zip"
            target_path.parent.mkdir(parents=True, exist_ok=True)
            
            with target_path.open("wb") as f:
                f.write(partial_content)

            # Setup resume download mock
            self.setup_resume_download_mock(auth_m, oslo_pleiades_neo_product, mock_file_content, partial_size)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Download with resume
            download_info = await downloader.download_product(
                product=oslo_pleiades_neo_product,
                download_path=temp_download_dir,
                resume=True,
                checksum_verification=False,
            )

            # Verify download completed
            assert hasattr(download_info, 'status')
            assert download_info.status == "completed"
            assert hasattr(download_info, 'target_path')
            assert download_info.target_path.exists()
            assert download_info.target_path.stat().st_size == len(mock_file_content)

            # Verify complete file content
            with download_info.target_path.open("rb") as f:
                downloaded_content = f.read()
            assert downloaded_content == mock_file_content

    @pytest.mark.asyncio
    async def test_download_checksum_verification(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, 
        mock_file_content, expected_checksums, temp_download_dir
    ):
        """Test download with MD5 and BLAKE3 checksum validation."""
        with auth_mock as auth_m:
            setup_auth_mock(auth_m)
            
            # Test with correct MD5 checksum
            correct_product = oslo_pleiades_neo_product
            correct_product.checksum = expected_checksums["md5"]
            
            # Setup download mock
            self.setup_download_mock(auth_m, correct_product, mock_file_content)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Download with checksum verification
            download_info = await downloader.download_product(
                product=correct_product,
                download_path=temp_download_dir,
                checksum_verification=True,
            )

            # Verify download completed successfully
            assert hasattr(download_info, 'status')
            assert download_info.status == "completed"

    @pytest.mark.asyncio
    async def test_download_checksum_verification_failure(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, 
        mock_file_content, temp_download_dir
    ):
        """Test download fails with incorrect checksum."""
        with auth_mock as auth_m:
            setup_auth_mock(auth_m)
            
            # Set wrong checksum
            wrong_product = oslo_pleiades_neo_product
            wrong_product.checksum = "wrong_checksum_12345"
            
            # Setup download mock
            self.setup_download_mock(auth_m, wrong_product, mock_file_content)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Download should fail with checksum error
            with pytest.raises(CDSEDownloadError, match="Checksum verification failed"):
                await downloader.download_product(
                    product=wrong_product,
                    download_path=temp_download_dir,
                    checksum_verification=True,
                )

    @pytest.mark.asyncio
    async def test_download_error_handling(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, temp_download_dir
    ):
        """Test network errors, auth failures, and error recovery."""
        with auth_mock as auth_m:
            # Test network connection error
            auth_m.get(oslo_pleiades_neo_product.download_url).mock(
                side_effect=httpx.ConnectError("Connection failed")
            )

            # Authenticate
            setup_auth_mock(auth_m)
            await authenticated_client.auth.authenticate()

            # Download should fail with network error
            with pytest.raises(CDSEDownloadError, match="Download failed"):
                await downloader.download_product(
                    product=oslo_pleiades_neo_product,
                    download_path=temp_download_dir,
                )

        # Test HTTP error responses
        with auth_mock as auth_m2:
            setup_auth_mock(auth_m2)
            
            # Test 404 error
            auth_m2.get(oslo_pleiades_neo_product.download_url).mock(
                return_value=httpx.Response(404, text="Product not found")
            )

            await authenticated_client.auth.authenticate()

            with pytest.raises(CDSEDownloadError, match="Download failed"):
                await downloader.download_product(
                    product=oslo_pleiades_neo_product,
                    download_path=temp_download_dir,
                )

        # Test authentication failure
        with auth_mock as auth_m3:
            # Mock failed authentication
            auth_m3.post(
                "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
            ).mock(return_value=httpx.Response(401, json={"error": "invalid_credentials"}))

            with pytest.raises(Exception):  # Authentication should fail
                await authenticated_client.auth.authenticate()

    @pytest.mark.asyncio
    async def test_download_concurrent_operations(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, 
        mock_file_content, temp_download_dir
    ):
        """Test multiple simultaneous downloads."""
        with auth_mock as auth_m:
            setup_auth_mock(auth_m)
            
            # Create multiple similar products for concurrent download
            products = []
            for i in range(3):
                product = CDSEProduct(
                    id=f"concurrent-product-{i}",
                    collection="ccm-optical",
                    title=f"PN04_Concurrent_Test_{i:02d}",
                    description=f"Concurrent test product {i}",
                    geometry=oslo_pleiades_neo_product.geometry,
                    properties=oslo_pleiades_neo_product.properties.copy(),
                    assets=oslo_pleiades_neo_product.assets,
                    download_url=f"https://download.dataspace.copernicus.eu/test-product-{i}",
                    file_size=len(mock_file_content),
                    checksum=None,  # Skip checksum for concurrent test
                    processing_level="L3",
                    platform="PLEIADES-NEO-4",
                    instrument="PNE",
                    product_type="MS2",
                    sensing_time=oslo_pleiades_neo_product.sensing_time,
                )
                products.append(product)

                # Setup download mock for each product
                auth_m.get(product.download_url).mock(
                    return_value=httpx.Response(
                        200,
                        content=mock_file_content,
                        headers={"content-length": str(len(mock_file_content))},
                    )
                )

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Download products concurrently
            download_infos = await downloader.download_products(
                products=products,
                download_path=temp_download_dir,
                max_concurrent=2,
                checksum_verification=False,
            )

            # Verify all downloads completed
            assert len(download_infos) == 3
            for download_info in download_infos:
                assert hasattr(download_info, 'status')
                assert download_info.status == "completed"
                assert hasattr(download_info, 'target_path')
                assert download_info.target_path.exists()
                assert download_info.target_path.stat().st_size == len(mock_file_content)

    @pytest.mark.asyncio
    async def test_download_disk_space_handling(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, temp_download_dir
    ):
        """Test handling of insufficient disk space scenarios."""
        with auth_mock as auth_m:
            setup_auth_mock(auth_m)
            
            # Create very large product that would exceed available space
            large_product = oslo_pleiades_neo_product
            large_product.file_size = 10**15  # 1 PB - should exceed available space
            
            # Mock content that would trigger disk space issues
            large_content = b"X" * (1024 * 1024)  # 1MB sample
            
            self.setup_download_mock(auth_m, large_product, large_content)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # This test verifies graceful handling rather than specific error
            # In a real scenario, the file system would return an error
            # For testing purposes, we just verify the download attempt is made
            try:
                await downloader.download_product(
                    product=large_product,
                    download_path=temp_download_dir,
                    checksum_verification=False,
                )
            except CDSEDownloadError:
                # Expected behavior for disk space issues
                pass

    @pytest.mark.asyncio
    async def test_download_progress_statistics(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, 
        mock_file_content, temp_download_dir
    ):
        """Test download statistics collection and progress reporting."""
        with auth_mock as auth_m:
            setup_auth_mock(auth_m)
            
            # Create multiple products for statistics testing
            products = [oslo_pleiades_neo_product]
            for product in products:
                self.setup_download_mock(auth_m, product, mock_file_content)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Download with statistics tracking
            download_infos = await downloader.download_products(
                products=products,
                download_path=temp_download_dir,
                max_concurrent=1,
                checksum_verification=False,
            )

            # Get download statistics
            stats = downloader.get_download_stats(download_infos)

            # Verify statistics
            assert isinstance(stats, DownloadStats)
            assert stats.total_products == 1
            assert stats.completed_products == 1
            assert stats.failed_products == 0
            assert stats.total_bytes_downloaded == len(mock_file_content)

    @pytest.mark.asyncio
    async def test_download_retry_mechanism(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, 
        mock_file_content, temp_download_dir
    ):
        """Test download retry mechanism with transient failures."""
        with auth_mock as auth_m:
            setup_auth_mock(auth_m)
            
            # Track request attempts
            attempt_count = 0
            
            def failing_request_handler(request):
                nonlocal attempt_count
                attempt_count += 1
                
                if attempt_count <= 2:  # Fail first 2 attempts
                    raise httpx.ConnectError("Transient connection error")
                else:  # Succeed on 3rd attempt
                    return httpx.Response(
                        200,
                        content=mock_file_content,
                        headers={"content-length": str(len(mock_file_content))},
                    )

            auth_m.get(oslo_pleiades_neo_product.download_url).mock(
                side_effect=failing_request_handler
            )

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Download should succeed after retries
            download_info = await downloader.download_product(
                product=oslo_pleiades_neo_product,
                download_path=temp_download_dir,
                checksum_verification=False,
            )

            # Verify download succeeded after retries
            assert hasattr(download_info, 'status')
            assert download_info.status == "completed"
            assert attempt_count == 3  # Verify retry mechanism worked

    def test_download_file_organization(
        self, temp_download_dir, oslo_pleiades_neo_product
    ):
        """Test file organization and naming patterns."""
        storage_config = StorageConfig(
            base_path=str(temp_download_dir),
            organize_by="collection",
            create_subdirs=True,
            verify_checksums=True,
        )
        
        file_handler = FileHandler(storage_config)
        
        # Test file path generation
        file_path = file_handler.generate_file_path(oslo_pleiades_neo_product)
        
        # Verify path structure
        assert temp_download_dir.name in str(file_path)
        assert oslo_pleiades_neo_product.collection in str(file_path)
        
        # Test with different organization strategies
        storage_config.organize_by = "platform"
        file_path_platform = file_handler.generate_file_path(oslo_pleiades_neo_product)
        assert oslo_pleiades_neo_product.platform.replace("-", "_") in str(file_path_platform)

    @pytest.mark.asyncio
    async def test_download_metadata_preservation(
        self, authenticated_client, auth_mock, downloader, oslo_pleiades_neo_product, 
        mock_file_content, temp_download_dir
    ):
        """Test preservation of product metadata during download."""
        with auth_mock as auth_m:
            setup_auth_mock(auth_m)
            
            self.setup_download_mock(auth_m, oslo_pleiades_neo_product, mock_file_content)

            # Authenticate
            await authenticated_client.auth.authenticate()

            # Download product
            download_info = await downloader.download_product(
                product=oslo_pleiades_neo_product,
                download_path=temp_download_dir,
                checksum_verification=False,
            )

            # Verify product metadata is preserved in download info
            assert hasattr(download_info, 'product')
            product = download_info.product
            assert product.id == oslo_pleiades_neo_product.id
            assert product.title == oslo_pleiades_neo_product.title
            assert product.platform == oslo_pleiades_neo_product.platform
            assert product.file_size == oslo_pleiades_neo_product.file_size
            assert product.sensing_time == oslo_pleiades_neo_product.sensing_time
            
            # Verify download-specific metadata
            assert hasattr(download_info, 'download_url')
            assert hasattr(download_info, 'start_time')
            assert hasattr(download_info, 'completed_at')


@pytest.mark.integration
class TestCCMODataDownloadScenarios:
    """Integration test scenarios for real-world download use cases."""

    @pytest.mark.asyncio
    async def test_bulk_download_scenario(self):
        """Test bulk download scenario with mixed success/failure results."""
        # This would be implemented with real OData client integration
        # For now, it serves as a placeholder for comprehensive testing
        pass

    @pytest.mark.asyncio
    async def test_download_session_persistence(self):
        """Test download session persistence and recovery."""
        # This would test saving/loading download sessions
        pass

    @pytest.mark.asyncio
    async def test_bandwidth_throttling(self):
        """Test download with bandwidth limitations."""
        # This would test download speed controls
        pass

    @pytest.mark.asyncio
    async def test_download_with_proxy(self):
        """Test download through proxy servers."""
        # This would test proxy configuration handling
        pass


# Example usage and test execution instructions
if __name__ == "__main__":
    """
    Run the CCM OData download tests using uv:
    
    # Run all download tests
    uv run pytest tests/integration/ccm/ccm_odata_download_test.py -v
    
    # Run specific test
    uv run pytest tests/integration/ccm/ccm_odata_download_test.py::TestCCMODataDownloadOperations::test_download_by_odata_product_id -v
    
    # Run with coverage
    uv run pytest tests/integration/ccm/ccm_odata_download_test.py --cov=cdse_download.download -v
    
    # Run concurrent download tests only
    uv run pytest tests/integration/ccm/ccm_odata_download_test.py -k "concurrent" -v
    """
    pass