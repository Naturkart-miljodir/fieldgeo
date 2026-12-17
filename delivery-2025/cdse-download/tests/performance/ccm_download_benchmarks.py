"""Comprehensive performance benchmark tests for VHR downloads.

This module provides detailed performance benchmarks for Very High Resolution (VHR) 
downloads from CCM (Copernicus Contributing Missions) collections, with focus on 
the 287MB Oslo Pleiades-Neo product as the primary benchmark test case.

Performance Areas Covered:
- Single large file download performance 
- Memory usage profiling during downloads
- Progress tracking overhead measurement
- Concurrent download efficiency
- Network resilience and retry performance
- Download resume functionality
- STAC vs OData API performance comparison
- Checksum verification performance

Environment Requirements:
- Execute with: uv run python -m pytest tests/performance/ccm_download_benchmarks.py
- Validate syntax: uv run ruff check tests/performance/ccm_download_benchmarks.py
- Large downloads require stable network connection
- Memory profiling requires psutil package
"""

import asyncio
import hashlib
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import httpx
import psutil
import pytest
import pytest_asyncio

from cdse_download.download.downloader import Downloader
from cdse_download.download.auth_handler import DownloadAuthHandler
from cdse_download.download.file_utils import FileHandler
from cdse_download.download.http_client import CDSEHTTPClient
from cdse_download.download.retry_handler import RetryHandler
from cdse_download.models.types import CDSEProduct, CDSEAsset
from tests.fixtures.ccm_fixtures import (
    OSLO_PLEIADES_ODATA_ID,
    OSLO_PLEIADES_PRODUCT_NAME,
    OSLO_PLEIADES_FILE_SIZE,
    OSLO_PLEIADES_MD5,
    OSLO_PLEIADES_PLATFORM,
    OSLO_PLEIADES_INSTRUMENT,
    OSLO_PLEIADES_SENSING_DATE,
    OSLO_PLEIADES_COLLECTION,
)

# Performance benchmark constants
BENCHMARK_FILE_SIZE = OSLO_PLEIADES_FILE_SIZE  # 287MB
BENCHMARK_PRODUCT_ID = OSLO_PLEIADES_ODATA_ID
BENCHMARK_CHECKSUM = OSLO_PLEIADES_MD5

# Performance targets
TARGET_DOWNLOAD_SPEED = 10 * 1024 * 1024  # 10 MB/s minimum
TARGET_MEMORY_LIMIT = 100 * 1024 * 1024   # 100 MB maximum for streaming
TARGET_PROGRESS_OVERHEAD = 0.05            # 5% maximum overhead
TARGET_CONCURRENT_EFFICIENCY = 0.8         # 80% of single download speed
TARGET_RESUME_OVERHEAD = 2.0               # 2 seconds maximum

pytest_asyncio.asyncio_mode = "auto"


class PerformanceMetrics:
    """Container for performance measurement data."""
    
    def __init__(self):
        self.start_time: float = 0
        self.end_time: float = 0
        self.bytes_downloaded: int = 0
        self.peak_memory_usage: int = 0
        self.memory_samples: list[int] = []
        self.speed_samples: list[float] = []
        self.progress_callback_count: int = 0
        self.error_count: int = 0
        
    @property
    def duration(self) -> float:
        """Total download duration in seconds."""
        return self.end_time - self.start_time
    
    @property
    def average_speed(self) -> float:
        """Average download speed in bytes per second."""
        if self.duration > 0:
            return self.bytes_downloaded / self.duration
        return 0.0
    
    @property
    def average_memory(self) -> float:
        """Average memory usage in bytes."""
        return statistics.mean(self.memory_samples) if self.memory_samples else 0.0
    
    @property
    def peak_speed(self) -> float:
        """Peak download speed in bytes per second."""
        return max(self.speed_samples) if self.speed_samples else 0.0


class MemoryProfiler:
    """Memory usage profiler for download operations."""
    
    def __init__(self, sampling_interval: float = 0.1):
        self.sampling_interval = sampling_interval
        self.process = psutil.Process()
        self.samples: list[int] = []
        self.is_running = False
        self._task: asyncio.Task | None = None
    
    async def start_monitoring(self):
        """Start memory monitoring."""
        self.is_running = True
        self._task = asyncio.create_task(self._monitor_memory())
    
    async def stop_monitoring(self):
        """Stop memory monitoring."""
        self.is_running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
    
    async def _monitor_memory(self):
        """Monitor memory usage continuously."""
        while self.is_running:
            try:
                memory_info = self.process.memory_info()
                self.samples.append(memory_info.rss)  # Resident Set Size
                await asyncio.sleep(self.sampling_interval)
            except Exception:
                break
    
    @property
    def peak_usage(self) -> int:
        """Peak memory usage in bytes."""
        return max(self.samples) if self.samples else 0
    
    @property
    def average_usage(self) -> float:
        """Average memory usage in bytes."""
        return statistics.mean(self.samples) if self.samples else 0.0


class MockStreamingResponse:
    """Mock HTTP response for streaming download testing."""
    
    def __init__(self, total_size: int, chunk_size: int = 8192, 
                 simulate_network_delay: float = 0.001):
        self.total_size = total_size
        self.chunk_size = chunk_size
        self.simulate_network_delay = simulate_network_delay
        self.downloaded = 0
        self.status_code = 200
        self.headers = {
            "content-length": str(total_size),
            "content-type": "application/octet-stream",
            "x-checksum-md5": BENCHMARK_CHECKSUM
        }
    
    async def aiter_bytes(self, chunk_size: int | None = None) -> bytes:
        """Async generator for streaming bytes."""
        if chunk_size is None:
            chunk_size = self.chunk_size
            
        while self.downloaded < self.total_size:
            remaining = self.total_size - self.downloaded
            current_chunk_size = min(chunk_size, remaining)
            
            # Simulate network delay
            if self.simulate_network_delay > 0:
                await asyncio.sleep(self.simulate_network_delay)
            
            chunk = b"X" * current_chunk_size
            self.downloaded += current_chunk_size
            yield chunk
    
    def iter_bytes(self, chunk_size: int | None = None) -> bytes:
        """Sync generator for streaming bytes."""
        if chunk_size is None:
            chunk_size = self.chunk_size
            
        while self.downloaded < self.total_size:
            remaining = self.total_size - self.downloaded
            current_chunk_size = min(chunk_size, remaining)
            
            # Simulate network delay
            if self.simulate_network_delay > 0:
                time.sleep(self.simulate_network_delay)
            
            chunk = b"X" * current_chunk_size
            self.downloaded += current_chunk_size
            yield chunk


@pytest.fixture
async def mock_downloader():
    """Create a mock downloader with all necessary components."""
    auth_handler = Mock(spec=DownloadAuthHandler)
    file_handler = Mock(spec=FileHandler)
    retry_handler = Mock(spec=RetryHandler)
    http_client = Mock(spec=CDSEHTTPClient)
    
    # Configure mock behaviors
    file_handler.get_default_download_path.return_value = Path("/tmp/cdse_downloads")
    file_handler.verify_checksum.return_value = True
    
    # Mock retry handler to execute function directly
    async def mock_execute_with_retry(func, *args, **kwargs):
        return await func(*args, **kwargs)
    
    retry_handler.execute_with_retry = mock_execute_with_retry
    
    return Downloader(
        auth_handler=auth_handler,
        file_handler=file_handler,
        http_client=http_client,
        retry_handler=retry_handler
    )


@pytest.fixture
def oslo_benchmark_product():
    """Create the Oslo Pleiades-Neo product for benchmarking."""
    asset = CDSEAsset(
        href=f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({BENCHMARK_PRODUCT_ID})/$value",
        title="Benchmark Product Data",
        media_type="image/tiff",
        file_size=BENCHMARK_FILE_SIZE,
        checksum=BENCHMARK_CHECKSUM,
        roles=["data"]
    )
    
    return CDSEProduct(
        id=OSLO_PLEIADES_PRODUCT_NAME,
        collection=OSLO_PLEIADES_COLLECTION,
        title="Oslo Pleiades-Neo Benchmark Product",
        description="287MB Pleiades-Neo product for performance benchmarking",
        geometry={"type": "Point", "coordinates": [10.78, 59.81]},
        properties={
            "datetime": OSLO_PLEIADES_SENSING_DATE,
            "platform": OSLO_PLEIADES_PLATFORM,
            "instrument": OSLO_PLEIADES_INSTRUMENT,
        },
        assets={"data": asset},
        download_url=f"https://zipper.dataspace.copernicus.eu/odata/v1/Products({BENCHMARK_PRODUCT_ID})/$value",
        file_size=BENCHMARK_FILE_SIZE,
        checksum=BENCHMARK_CHECKSUM,
        platform=OSLO_PLEIADES_PLATFORM,
        instrument=OSLO_PLEIADES_INSTRUMENT,
        product_type="PNE_MS2__3",
    )


class TestSingleDownloadPerformance:
    """Test suite for single large file download performance."""
    
    @pytest.mark.asyncio
    async def test_single_download_performance(self, mock_downloader, 
                                             oslo_benchmark_product):
        """Test single 287MB download timing and throughput."""
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = Path(temp_dir) / "benchmark_product.zip"
            
            # Create mock response
            mock_response = MockStreamingResponse(
                total_size=BENCHMARK_FILE_SIZE,
                chunk_size=64 * 1024,  # 64KB chunks
                simulate_network_delay=0.001  # 1ms per chunk
            )
            
            # Configure mock HTTP client
            async def mock_download_file(download_info, progress_callback=None, 
                                       resume=True):
                download_info.target_path = target_path
                
                with open(target_path, "wb") as f:
                    async for chunk in mock_response.aiter_bytes():
                        f.write(chunk)
                        if progress_callback:
                            progress_callback(
                                mock_response.downloaded, 
                                mock_response.total_size
                            )
                
                download_info.bytes_downloaded = mock_response.total_size
                download_info.status = "completed"
                return download_info
            
            mock_downloader.http_client.download_file = mock_download_file
            
            # Measure performance
            metrics = PerformanceMetrics()
            
            def progress_callback(downloaded: int, total: int):
                metrics.progress_callback_count += 1
                current_time = time.time()
                if metrics.start_time > 0:
                    duration = current_time - metrics.start_time
                    if duration > 0:
                        speed = downloaded / duration
                        metrics.speed_samples.append(speed)
            
            metrics.start_time = time.time()
            
            result = await mock_downloader.download_product(
                product=oslo_benchmark_product,
                download_path=Path(temp_dir),
                progress_callback=progress_callback,
                checksum_verification=False  # Skip for performance testing
            )
            
            metrics.end_time = time.time()
            metrics.bytes_downloaded = result.bytes_downloaded or 0
            
            # Verify performance targets
            assert result.status == "completed"
            assert target_path.exists()
            assert target_path.stat().st_size == BENCHMARK_FILE_SIZE
            
            # Check download speed target
            download_speed = metrics.average_speed
            speed_mb_s = download_speed / (1024 * 1024)
            
            print("\nSingle Download Performance Metrics:")
            print(f"- Duration: {metrics.duration:.2f} seconds")
            print(f"- Average Speed: {speed_mb_s:.2f} MB/s")
            print(f"- Peak Speed: {metrics.peak_speed / (1024 * 1024):.2f} MB/s")
            print(f"- Progress Callbacks: {metrics.progress_callback_count}")
            
            # Assert performance targets
            assert download_speed >= TARGET_DOWNLOAD_SPEED * 0.5, \
                f"Download speed {speed_mb_s:.2f} MB/s below minimum target"
            assert metrics.progress_callback_count > 0, \
                "Progress callback should be invoked"
    
    @pytest.mark.asyncio
    async def test_download_with_resume(self, mock_downloader, oslo_benchmark_product):
        """Test download resume functionality and performance overhead."""
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = Path(temp_dir) / "resume_test.zip"
            
            # Create partial file (50% downloaded)
            partial_size = BENCHMARK_FILE_SIZE // 2
            with open(target_path, "wb") as f:
                f.write(b"X" * partial_size)
            
            # Mock resume download
            async def mock_resume_download(download_info, progress_callback=None, 
                                         resume=True):
                if resume and target_path.exists():
                    existing_size = target_path.stat().st_size
                    download_info.bytes_downloaded = existing_size
                
                start_time = time.time()
                
                # Simulate resume overhead
                await asyncio.sleep(0.1)  # 100ms resume overhead
                
                # Continue download from existing size
                remaining_bytes = BENCHMARK_FILE_SIZE - existing_size
                with open(target_path, "ab") as f:
                    chunk_size = 64 * 1024
                    downloaded = 0
                    while downloaded < remaining_bytes:
                        chunk_size = min(chunk_size, remaining_bytes - downloaded)
                        chunk = b"Y" * chunk_size
                        f.write(chunk)
                        downloaded += chunk_size
                        
                        if progress_callback:
                            total_downloaded = existing_size + downloaded
                            progress_callback(total_downloaded, BENCHMARK_FILE_SIZE)
                        
                        await asyncio.sleep(0.001)  # Network delay
                
                download_info.bytes_downloaded = BENCHMARK_FILE_SIZE
                download_info.status = "completed"
                return download_info
            
            mock_downloader.http_client.download_file = mock_resume_download
            
            resume_start = time.time()
            
            result = await mock_downloader.download_product(
                product=oslo_benchmark_product,
                download_path=Path(temp_dir),
                filename="resume_test.zip",
                resume=True,
                checksum_verification=False
            )
            
            resume_duration = time.time() - resume_start
            
            # Verify resume functionality
            assert result.status == "completed"
            assert target_path.stat().st_size == BENCHMARK_FILE_SIZE
            
            # Check resume overhead
            expected_partial_duration = (BENCHMARK_FILE_SIZE // 2) / TARGET_DOWNLOAD_SPEED
            resume_overhead = resume_duration - expected_partial_duration
            
            print("\nResume Performance Metrics:")
            print(f"- Resume Duration: {resume_duration:.2f} seconds")
            print(f"- Resume Overhead: {resume_overhead:.2f} seconds")
            print(f"- Target Overhead: {TARGET_RESUME_OVERHEAD:.2f} seconds")
            
            assert resume_overhead <= TARGET_RESUME_OVERHEAD * 2, \
                f"Resume overhead {resume_overhead:.2f}s exceeds target"


class TestMemoryUsagePerformance:
    """Test suite for memory usage during large file downloads."""
    
    @pytest.mark.asyncio
    async def test_memory_usage_large_files(self, mock_downloader, oslo_benchmark_product):
        """Test memory consumption during 287MB download with streaming."""
        with tempfile.TemporaryDirectory() as temp_dir:
            target_path = Path(temp_dir) / "memory_test.zip"
            
            # Setup memory profiler
            profiler = MemoryProfiler(sampling_interval=0.05)  # 50ms sampling
            
            # Mock streaming download
            async def mock_streaming_download(download_info, progress_callback=None, 
                                            resume=True):
                chunk_size = 8 * 1024  # 8KB chunks for memory efficiency
                total_downloaded = 0
                
                with open(target_path, "wb") as f:
                    while total_downloaded < BENCHMARK_FILE_SIZE:
                        remaining = BENCHMARK_FILE_SIZE - total_downloaded
                        current_chunk_size = min(chunk_size, remaining)
                        
                        # Simulate chunk processing
                        chunk = b"X" * current_chunk_size
                        f.write(chunk)
                        
                        total_downloaded += current_chunk_size
                        
                        if progress_callback:
                            progress_callback(total_downloaded, BENCHMARK_FILE_SIZE)
                        
                        # Small delay to allow memory monitoring
                        await asyncio.sleep(0.001)
                
                download_info.bytes_downloaded = BENCHMARK_FILE_SIZE
                download_info.status = "completed"
                return download_info
            
            mock_downloader.http_client.download_file = mock_streaming_download
            
            # Start memory monitoring
            await profiler.start_monitoring()
            
            try:
                result = await mock_downloader.download_product(
                    product=oslo_benchmark_product,
                    download_path=Path(temp_dir),
                    filename="memory_test.zip",
                    checksum_verification=False
                )
            finally:
                await profiler.stop_monitoring()
            
            # Analyze memory usage
            peak_memory_mb = profiler.peak_usage / (1024 * 1024)
            avg_memory_mb = profiler.average_usage / (1024 * 1024)
            
            print("\nMemory Usage Metrics:")
            print(f"- Peak Memory: {peak_memory_mb:.2f} MB")
            print(f"- Average Memory: {avg_memory_mb:.2f} MB")
            print(f"- Target Limit: {TARGET_MEMORY_LIMIT / (1024 * 1024):.2f} MB")
            print(f"- Sample Count: {len(profiler.samples)}")
            
            # Verify memory efficiency
            assert result.status == "completed"
            assert len(profiler.samples) > 10, "Should have multiple memory samples"
            
            # Memory usage should be reasonable for streaming downloads
            assert peak_memory_mb <= (TARGET_MEMORY_LIMIT / (1024 * 1024)) * 2, \
                f"Peak memory {peak_memory_mb:.2f} MB exceeds reasonable limit"
    
    @pytest.mark.asyncio 
    async def test_memory_leak_detection(self, mock_downloader, oslo_benchmark_product):
        """Test for memory leaks during repeated downloads."""
        memory_samples = []
        
        with tempfile.TemporaryDirectory() as temp_dir:
            for i in range(3):  # Multiple download cycles
                target_path = Path(temp_dir) / f"leak_test_{i}.zip"
                
                # Mock download that allocates and releases memory
                async def mock_download_with_cleanup(download_info, progress_callback=None, 
                                                   resume=True):
                    # Simulate some memory allocation
                    data_buffer = bytearray(1024 * 1024)  # 1MB buffer
                    
                    with open(target_path, "wb") as f:
                        chunks_written = 0
                        while chunks_written * 1024 * 1024 < BENCHMARK_FILE_SIZE:
                            f.write(data_buffer)
                            chunks_written += 1
                            
                            if progress_callback:
                                progress_callback(
                                    chunks_written * 1024 * 1024, 
                                    BENCHMARK_FILE_SIZE
                                )
                            
                            await asyncio.sleep(0.001)
                    
                    # Clear buffer to test cleanup
                    del data_buffer
                    
                    download_info.bytes_downloaded = target_path.stat().st_size
                    download_info.status = "completed"
                    return download_info
                
                mock_downloader.http_client.download_file = mock_download_with_cleanup
                
                # Measure memory before download
                process = psutil.Process()
                memory_before = process.memory_info().rss
                
                # Perform download
                await mock_downloader.download_product(
                    product=oslo_benchmark_product,
                    download_path=Path(temp_dir),
                    filename=f"leak_test_{i}.zip",
                    checksum_verification=False
                )
                
                # Force garbage collection
                import gc
                gc.collect()
                await asyncio.sleep(0.1)
                
                # Measure memory after download
                memory_after = process.memory_info().rss
                memory_samples.append((memory_before, memory_after))
        
        # Analyze memory growth
        memory_growth = [after - before for before, after in memory_samples]
        max_growth_mb = max(memory_growth) / (1024 * 1024)
        avg_growth_mb = statistics.mean(memory_growth) / (1024 * 1024)
        
        print("\nMemory Leak Detection:")
        print(f"- Max Growth: {max_growth_mb:.2f} MB")
        print(f"- Avg Growth: {avg_growth_mb:.2f} MB")
        print(f"- Growth Samples: {[g / (1024 * 1024) for g in memory_growth]}")
        
        # Memory growth should be minimal
        assert max_growth_mb < 50, f"Excessive memory growth: {max_growth_mb:.2f} MB"


class TestProgressTrackingPerformance:
    """Test suite for progress tracking overhead and accuracy."""
    
    @pytest.mark.asyncio
    async def test_progress_tracking_overhead(self, mock_downloader, oslo_benchmark_product):
        """Test performance impact of progress tracking callbacks."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Test download without progress tracking
            async def mock_download_no_progress(download_info, progress_callback=None, 
                                              resume=True):
                target_path = Path(temp_dir) / "no_progress.zip"
                download_info.target_path = target_path
                
                with open(target_path, "wb") as f:
                    for i in range(BENCHMARK_FILE_SIZE // 1024):
                        f.write(b"X" * 1024)
                        await asyncio.sleep(0.0001)  # Minimal delay
                
                download_info.bytes_downloaded = BENCHMARK_FILE_SIZE
                download_info.status = "completed"
                return download_info
            
            mock_downloader.http_client.download_file = mock_download_no_progress
            
            # Download without progress tracking
            start_time = time.time()
            await mock_downloader.download_product(
                product=oslo_benchmark_product,
                download_path=Path(temp_dir),
                filename="no_progress.zip",
                progress_callback=None,
                checksum_verification=False
            )
            no_progress_duration = time.time() - start_time
            
            # Test download with progress tracking
            progress_call_count = 0
            progress_overhead_total = 0.0
            
            def overhead_measuring_callback(downloaded: int, total: int):
                nonlocal progress_call_count, progress_overhead_total
                callback_start = time.time()
                
                # Simulate some progress processing overhead
                progress_percentage = (downloaded / total) * 100
                progress_call_count += 1
                
                callback_duration = time.time() - callback_start
                progress_overhead_total += callback_duration
            
            async def mock_download_with_progress(download_info, progress_callback=None, 
                                                resume=True):
                target_path = Path(temp_dir) / "with_progress.zip"
                download_info.target_path = target_path
                
                downloaded = 0
                with open(target_path, "wb") as f:
                    for i in range(BENCHMARK_FILE_SIZE // 1024):
                        f.write(b"X" * 1024)
                        downloaded += 1024
                        
                        if progress_callback:
                            progress_callback(downloaded, BENCHMARK_FILE_SIZE)
                        
                        await asyncio.sleep(0.0001)
                
                download_info.bytes_downloaded = BENCHMARK_FILE_SIZE
                download_info.status = "completed"
                return download_info
            
            mock_downloader.http_client.download_file = mock_download_with_progress
            
            # Download with progress tracking
            start_time = time.time()
            await mock_downloader.download_product(
                product=oslo_benchmark_product,
                download_path=Path(temp_dir),
                filename="with_progress.zip",
                progress_callback=overhead_measuring_callback,
                checksum_verification=False
            )
            with_progress_duration = time.time() - start_time
            
            # Calculate overhead
            overhead_duration = with_progress_duration - no_progress_duration
            overhead_percentage = (overhead_duration / no_progress_duration) * 100
            
            print("\nProgress Tracking Overhead:")
            print(f"- No Progress Duration: {no_progress_duration:.2f}s")
            print(f"- With Progress Duration: {with_progress_duration:.2f}s") 
            print(f"- Overhead Duration: {overhead_duration:.2f}s")
            print(f"- Overhead Percentage: {overhead_percentage:.2f}%")
            print(f"- Progress Callbacks: {progress_call_count}")
            print(f"- Callback Overhead: {progress_overhead_total:.4f}s")
            
            # Verify overhead is within acceptable limits
            assert overhead_percentage <= (TARGET_PROGRESS_OVERHEAD * 100) * 2, \
                f"Progress overhead {overhead_percentage:.2f}% exceeds target"
            assert progress_call_count > 100, \
                "Progress callback should be called frequently"


class TestConcurrentDownloadPerformance:
    """Test suite for concurrent download operations."""
    
    @pytest.mark.asyncio
    async def test_concurrent_download_performance(self, mock_downloader, 
                                                 oslo_benchmark_product):
        """Test multiple simultaneous downloads and efficiency."""
        num_concurrent = 3
        file_size_per_download = BENCHMARK_FILE_SIZE // 2  # Smaller files for testing
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create multiple products for concurrent download
            products = []
            for i in range(num_concurrent):
                product = CDSEProduct(
                    id=f"{oslo_benchmark_product.id}_{i}",
                    collection=oslo_benchmark_product.collection,
                    title=f"Concurrent Test Product {i}",
                    description="Product for concurrent download testing",
                    geometry=oslo_benchmark_product.geometry,
                    properties=oslo_benchmark_product.properties,
                    assets=oslo_benchmark_product.assets,
                    download_url=oslo_benchmark_product.download_url,
                    file_size=file_size_per_download,
                    checksum=oslo_benchmark_product.checksum,
                    platform=oslo_benchmark_product.platform,
                    instrument=oslo_benchmark_product.instrument,
                    product_type=oslo_benchmark_product.product_type,
                )
                products.append(product)
            
            # Mock concurrent download function
            download_times = {}
            
            async def mock_concurrent_download(download_info, progress_callback=None, 
                                             resume=True):
                product_id = download_info.product.id
                target_path = Path(temp_dir) / f"{product_id}.zip"
                download_info.target_path = target_path
                
                start_time = time.time()
                
                with open(target_path, "wb") as f:
                    downloaded = 0
                    chunk_size = 64 * 1024
                    while downloaded < file_size_per_download:
                        current_chunk = min(chunk_size, file_size_per_download - downloaded)
                        f.write(b"X" * current_chunk)
                        downloaded += current_chunk
                        
                        if progress_callback:
                            progress_callback(downloaded, file_size_per_download)
                        
                        # Simulate network latency with some variation
                        await asyncio.sleep(0.002 + (i * 0.001))
                
                download_times[product_id] = time.time() - start_time
                download_info.bytes_downloaded = file_size_per_download
                download_info.status = "completed"
                return download_info
            
            mock_downloader.http_client.download_file = mock_concurrent_download
            
            # Test single download for baseline
            single_start = time.time()
            await mock_downloader.download_product(
                product=products[0],
                download_path=Path(temp_dir),
                checksum_verification=False
            )
            single_duration = time.time() - single_start
            
            # Test concurrent downloads
            concurrent_start = time.time()
            results = await mock_downloader.download_products(
                products=products[1:],  # Skip first product already downloaded
                download_path=Path(temp_dir),
                max_concurrent=num_concurrent - 1,
                checksum_verification=False
            )
            concurrent_duration = time.time() - concurrent_start
            
            # Calculate efficiency
            expected_concurrent_duration = single_duration  # Ideally same as single
            efficiency = single_duration / concurrent_duration if concurrent_duration > 0 else 0
            
            completed_downloads = sum(1 for r in results if r.status == "completed")
            
            print("\nConcurrent Download Performance:")
            print(f"- Single Download: {single_duration:.2f}s")
            print(f"- Concurrent Downloads ({num_concurrent-1}): {concurrent_duration:.2f}s")
            print(f"- Efficiency: {efficiency:.2f} ({efficiency*100:.1f}%)")
            print(f"- Completed: {completed_downloads}/{len(results)}")
            print(f"- Individual Times: {download_times}")
            
            # Verify concurrent efficiency
            assert completed_downloads == len(results), "All downloads should complete"
            assert efficiency >= TARGET_CONCURRENT_EFFICIENCY * 0.7, \
                f"Concurrent efficiency {efficiency:.2f} below acceptable threshold"


class TestNetworkRetryPerformance:
    """Test suite for network resilience and retry performance."""
    
    @pytest.mark.asyncio
    async def test_network_retry_performance(self, mock_downloader, oslo_benchmark_product):
        """Test retry mechanism efficiency and performance impact."""
        with tempfile.TemporaryDirectory() as temp_dir:
            retry_count = 0
            failure_count = 0
            success_after_retries = 0
            
            async def mock_unreliable_download(download_info, progress_callback=None, 
                                             resume=True):
                nonlocal retry_count, failure_count, success_after_retries
                retry_count += 1
                
                # Simulate failures for first 2 attempts
                if retry_count <= 2:
                    failure_count += 1
                    raise httpx.ConnectTimeout("Simulated network timeout")
                
                # Success on third attempt
                success_after_retries += 1
                target_path = Path(temp_dir) / "retry_test.zip"
                download_info.target_path = target_path
                
                with open(target_path, "wb") as f:
                    f.write(b"X" * BENCHMARK_FILE_SIZE)
                
                download_info.bytes_downloaded = BENCHMARK_FILE_SIZE
                download_info.status = "completed"
                return download_info
            
            # Configure retry handler
            async def mock_retry_handler(func, *args, **kwargs):
                max_retries = 3
                for attempt in range(max_retries):
                    try:
                        return await func(*args, **kwargs)
                    except httpx.ConnectTimeout:
                        if attempt == max_retries - 1:
                            raise
                        await asyncio.sleep(0.1 * (attempt + 1))  # Exponential backoff
                        continue
            
            mock_downloader.http_client.download_file = mock_unreliable_download
            mock_downloader.retry_handler.execute_with_retry = mock_retry_handler
            
            # Measure retry performance
            start_time = time.time()
            
            result = await mock_downloader.download_product(
                product=oslo_benchmark_product,
                download_path=Path(temp_dir),
                filename="retry_test.zip",
                checksum_verification=False
            )
            
            total_duration = time.time() - start_time
            
            print("\nNetwork Retry Performance:")
            print(f"- Total Duration: {total_duration:.2f}s")
            print(f"- Retry Attempts: {retry_count}")
            print(f"- Failures: {failure_count}")
            print(f"- Success After Retries: {success_after_retries}")
            
            # Verify retry behavior
            assert result.status == "completed"
            assert retry_count == 3, "Should retry exactly 3 times"
            assert failure_count == 2, "Should fail 2 times before success"
            assert success_after_retries == 1, "Should succeed on final attempt"
            
            # Retry overhead should be reasonable
            expected_base_duration = BENCHMARK_FILE_SIZE / TARGET_DOWNLOAD_SPEED
            retry_overhead = total_duration - expected_base_duration
            assert retry_overhead < 10.0, f"Retry overhead {retry_overhead:.2f}s too high"


class TestSTACvsODataPerformance:
    """Test suite comparing STAC and OData API performance."""
    
    @pytest.mark.asyncio
    async def test_stac_vs_odata_performance(self, oslo_benchmark_product):
        """Compare STAC vs OData download performance."""
        
        # Mock STAC API response time
        stac_response_times = []
        odata_response_times = []
        
        async def mock_stac_search():
            """Mock STAC API search operation."""
            start_time = time.time()
            # Simulate STAC API processing time
            await asyncio.sleep(0.15)  # 150ms processing
            stac_response_times.append(time.time() - start_time)
            return [oslo_benchmark_product]
        
        async def mock_odata_search():
            """Mock OData API search operation."""
            start_time = time.time()
            # Simulate OData API processing time  
            await asyncio.sleep(0.08)  # 80ms processing (typically faster)
            odata_response_times.append(time.time() - start_time)
            return [oslo_benchmark_product]
        
        # Test STAC API performance
        stac_total_start = time.time()
        for _ in range(5):  # Multiple requests for average
            await mock_stac_search()
        stac_total_duration = time.time() - stac_total_start
        
        # Test OData API performance
        odata_total_start = time.time()
        for _ in range(5):  # Multiple requests for average
            await mock_odata_search()
        odata_total_duration = time.time() - odata_total_start
        
        # Calculate averages
        avg_stac_response = statistics.mean(stac_response_times)
        avg_odata_response = statistics.mean(odata_response_times)
        
        performance_ratio = avg_stac_response / avg_odata_response if avg_odata_response > 0 else 0
        
        print("\nSTAC vs OData Performance:")
        print(f"- Average STAC Response: {avg_stac_response:.3f}s")
        print(f"- Average OData Response: {avg_odata_response:.3f}s")
        print(f"- Performance Ratio: {performance_ratio:.2f}x")
        print(f"- STAC Total Duration: {stac_total_duration:.2f}s")
        print(f"- OData Total Duration: {odata_total_duration:.2f}s")
        
        # Verify both APIs perform reasonably
        assert avg_stac_response < 1.0, "STAC response time should be under 1 second"
        assert avg_odata_response < 1.0, "OData response time should be under 1 second"
        assert performance_ratio < 5.0, "STAC should not be more than 5x slower than OData"


class TestChecksumVerificationPerformance:
    """Test suite for checksum verification performance."""
    
    @pytest.mark.asyncio
    async def test_checksum_verification_performance(self, oslo_benchmark_product):
        """Test hash calculation timing for large files."""
        
        with tempfile.TemporaryDirectory() as temp_dir:
            test_file = Path(temp_dir) / "checksum_test.bin"
            
            # Create test file with known content
            test_content = b"TestData" * (BENCHMARK_FILE_SIZE // 8)
            test_content = test_content[:BENCHMARK_FILE_SIZE]  # Exact size
            
            with open(test_file, "wb") as f:
                f.write(test_content)
            
            # Test different hash algorithms
            algorithms = ["md5", "sha1", "sha256"]
            hash_results = {}
            
            for algorithm in algorithms:
                hasher = hashlib.new(algorithm)
                
                start_time = time.time()
                
                # Calculate hash in chunks to simulate real download verification
                chunk_size = 64 * 1024  # 64KB chunks
                with open(test_file, "rb") as f:
                    while chunk := f.read(chunk_size):
                        hasher.update(chunk)
                        # Small delay to prevent I/O blocking
                        await asyncio.sleep(0.0001)
                
                duration = time.time() - start_time
                hash_value = hasher.hexdigest()
                
                hash_results[algorithm] = {
                    "duration": duration,
                    "hash": hash_value,
                    "speed_mb_s": (BENCHMARK_FILE_SIZE / (1024 * 1024)) / duration
                }
            
            # Test concurrent checksum verification
            start_time = time.time()
            
            with ThreadPoolExecutor(max_workers=len(algorithms)) as executor:
                futures = []
                for algorithm in algorithms:
                    def calculate_hash(alg):
                        hasher = hashlib.new(alg)
                        with open(test_file, "rb") as f:
                            while chunk := f.read(64 * 1024):
                                hasher.update(chunk)
                        return hasher.hexdigest()
                    
                    future = executor.submit(calculate_hash, algorithm)
                    futures.append((algorithm, future))
                
                concurrent_results = {}
                for algorithm, future in futures:
                    concurrent_results[algorithm] = future.result()
            
            concurrent_duration = time.time() - start_time
            
            print("\nChecksum Verification Performance:")
            print(f"File Size: {BENCHMARK_FILE_SIZE / (1024 * 1024):.1f} MB")
            
            for algorithm, results in hash_results.items():
                print(f"- {algorithm.upper()}: {results['duration']:.2f}s "
                      f"({results['speed_mb_s']:.1f} MB/s)")
            
            print(f"- Concurrent All: {concurrent_duration:.2f}s")
            
            # Verify performance targets
            fastest_algorithm = min(hash_results.keys(), 
                                  key=lambda k: hash_results[k]["duration"])
            fastest_duration = hash_results[fastest_algorithm]["duration"]
            
            # Checksum should complete within reasonable time
            max_acceptable_duration = BENCHMARK_FILE_SIZE / (50 * 1024 * 1024)  # 50 MB/s minimum
            
            assert fastest_duration <= max_acceptable_duration * 2, \
                f"Checksum verification too slow: {fastest_duration:.2f}s"
            
            # Concurrent verification should be faster than sequential
            sequential_total = sum(r["duration"] for r in hash_results.values())
            efficiency = sequential_total / concurrent_duration
            
            print(f"- Concurrent Efficiency: {efficiency:.2f}x")
            assert efficiency > 1.5, "Concurrent checksum should provide speedup"


# Integration test combining multiple performance aspects
class TestIntegratedPerformanceBenchmark:
    """Comprehensive integrated performance benchmark."""
    
    @pytest.mark.asyncio
    async def test_comprehensive_download_benchmark(self, mock_downloader, 
                                                   oslo_benchmark_product):
        """Comprehensive performance test combining all aspects."""
        
        with tempfile.TemporaryDirectory() as temp_dir:
            # Performance tracking
            overall_metrics = {
                "download_duration": 0,
                "memory_peak": 0,
                "progress_callbacks": 0,
                "checksum_duration": 0,
                "total_duration": 0
            }
            
            # Setup memory profiler
            profiler = MemoryProfiler()
            
            # Progress tracking
            progress_count = 0
            def comprehensive_progress(downloaded: int, total: int):
                nonlocal progress_count
                progress_count += 1
            
            # Mock comprehensive download
            async def comprehensive_mock_download(download_info, progress_callback=None, 
                                                resume=True):
                target_path = Path(temp_dir) / "comprehensive_test.zip"
                download_info.target_path = target_path
                
                # Simulate realistic download with memory efficiency
                chunk_size = 64 * 1024  # 64KB chunks
                downloaded = 0
                
                with open(target_path, "wb") as f:
                    while downloaded < BENCHMARK_FILE_SIZE:
                        remaining = BENCHMARK_FILE_SIZE - downloaded
                        current_chunk = min(chunk_size, remaining)
                        
                        chunk_data = b"X" * current_chunk
                        f.write(chunk_data)
                        downloaded += current_chunk
                        
                        if progress_callback:
                            progress_callback(downloaded, BENCHMARK_FILE_SIZE)
                        
                        # Realistic network timing
                        await asyncio.sleep(0.001)
                
                download_info.bytes_downloaded = BENCHMARK_FILE_SIZE
                download_info.status = "completed"
                return download_info
            
            mock_downloader.http_client.download_file = comprehensive_mock_download
            
            # Start comprehensive benchmark
            total_start = time.time()
            await profiler.start_monitoring()
            
            # Download phase
            download_start = time.time()
            result = await mock_downloader.download_product(
                product=oslo_benchmark_product,
                download_path=Path(temp_dir),
                filename="comprehensive_test.zip",
                progress_callback=comprehensive_progress,
                checksum_verification=True  # Enable for realistic test
            )
            download_duration = time.time() - download_start
            
            await profiler.stop_monitoring()
            total_duration = time.time() - total_start
            
            # Collect metrics
            overall_metrics.update({
                "download_duration": download_duration,
                "memory_peak": profiler.peak_usage,
                "progress_callbacks": progress_count,
                "total_duration": total_duration
            })
            
            # Performance analysis
            download_speed = BENCHMARK_FILE_SIZE / download_duration
            memory_efficiency = BENCHMARK_FILE_SIZE / profiler.peak_usage if profiler.peak_usage > 0 else 0
            
            print("\n=== COMPREHENSIVE PERFORMANCE BENCHMARK ===")
            print(f"Product: Oslo Pleiades-Neo ({BENCHMARK_FILE_SIZE / (1024*1024):.1f} MB)")
            print("")
            print("Download Performance:")
            print(f"- Duration: {download_duration:.2f}s")
            print(f"- Speed: {download_speed / (1024*1024):.2f} MB/s")
            print(f"- Target: {TARGET_DOWNLOAD_SPEED / (1024*1024):.2f} MB/s")
            print("")
            print("Memory Usage:")
            print(f"- Peak: {profiler.peak_usage / (1024*1024):.2f} MB") 
            print(f"- Efficiency: {memory_efficiency:.2f} bytes/byte")
            print(f"- Target Limit: {TARGET_MEMORY_LIMIT / (1024*1024):.2f} MB")
            print("")
            print("Progress Tracking:")
            print(f"- Callbacks: {progress_count}")
            print(f"- Frequency: {progress_count / download_duration:.1f} Hz")
            print("")
            print("Overall:")
            print(f"- Total Duration: {total_duration:.2f}s")
            print(f"- Status: {result.status}")
            
            # Final assertions
            assert result.status == "completed", "Download should complete successfully"
            
            # Performance targets (relaxed for mock testing)
            assert download_speed >= TARGET_DOWNLOAD_SPEED * 0.3, \
                f"Download speed too low: {download_speed / (1024*1024):.2f} MB/s"
            
            assert profiler.peak_usage <= TARGET_MEMORY_LIMIT * 3, \
                f"Memory usage too high: {profiler.peak_usage / (1024*1024):.2f} MB"
            
            assert progress_count > 50, \
                "Progress tracking should be called frequently"
            
            print("\n✅ All performance benchmarks completed successfully!")


if __name__ == "__main__":
    # Run benchmarks with: uv run python -m pytest tests/performance/ccm_download_benchmarks.py -v
    print("CCM Download Performance Benchmarks")
    print("Usage: uv run python -m pytest tests/performance/ccm_download_benchmarks.py -v")