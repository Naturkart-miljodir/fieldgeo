# Performance Benchmarks for CDSE Download System

This directory contains comprehensive performance benchmarks for Very High Resolution (VHR) downloads from CCM (Copernicus Contributing Missions) collections.

## Overview

The benchmarks test various performance aspects of the CDSE download system using the **287MB Oslo Pleiades-Neo product** as the primary test case:

- **OData ID**: `b99b7446-6a39-41da-9e58-f7182d40f4c6`
- **File Size**: 287,818,446 bytes (287MB)
- **Product Type**: Pleiades-Neo multispectral orthorectified imagery
- **Location**: Oslo, Norway

## Benchmark Categories

### 1. Single Download Performance (`TestSingleDownloadPerformance`)
- **test_single_download_performance()**: Measures download timing and throughput for 287MB file
- **test_download_with_resume()**: Tests resume functionality efficiency and overhead

**Performance Targets:**
- Download throughput: >10 MB/s on good connections
- Resume overhead: <2s resume delay

### 2. Memory Usage Performance (`TestMemoryUsagePerformance`)
- **test_memory_usage_large_files()**: Memory consumption during streaming downloads
- **test_memory_leak_detection()**: Detects memory leaks across multiple downloads

**Performance Targets:**
- Memory usage: <100MB for streaming downloads
- No significant memory leaks between downloads

### 3. Progress Tracking Performance (`TestProgressTrackingPerformance`)
- **test_progress_tracking_overhead()**: Measures performance impact of progress callbacks

**Performance Targets:**
- Progress overhead: <5% performance impact
- Frequent progress updates without degradation

### 4. Concurrent Download Performance (`TestConcurrentDownloadPerformance`)
- **test_concurrent_download_performance()**: Multiple simultaneous downloads

**Performance Targets:**
- Concurrent efficiency: 80%+ of single download speed per connection
- No degradation with multiple concurrent streams

### 5. Network Retry Performance (`TestNetworkRetryPerformance`)
- **test_network_retry_performance()**: Retry mechanism efficiency under network failures

**Performance Targets:**
- Efficient retry with exponential backoff
- Graceful handling of temporary network issues

### 6. STAC vs OData Performance (`TestSTACvsODataPerformance`)
- **test_stac_vs_odata_performance()**: API performance comparison

**Performance Targets:**
- Both APIs respond within 1 second
- Performance difference within acceptable range

### 7. Checksum Verification Performance (`TestChecksumVerificationPerformance`)
- **test_checksum_verification_performance()**: Hash calculation timing for large files

**Performance Targets:**
- Checksum verification: >50 MB/s processing speed
- Concurrent verification provides speedup

### 8. Integrated Performance Benchmark (`TestIntegratedPerformanceBenchmark`)
- **test_comprehensive_download_benchmark()**: Comprehensive test combining all aspects

## Usage

### Using the Benchmark Runner Script

The easiest way to run benchmarks is using the provided runner script:

```bash
# Run all benchmarks
uv run python run_performance_benchmarks.py

# Run specific category
uv run python run_performance_benchmarks.py --category single

# Run with verbose output
uv run python run_performance_benchmarks.py --category memory -v

# Generate performance report
uv run python run_performance_benchmarks.py --report

# List available tests
uv run python run_performance_benchmarks.py --list
```

### Using pytest Directly

```bash
# Run all performance tests
uv run python -m pytest tests/performance/ccm_download_benchmarks.py -v

# Run specific test category
uv run python -m pytest tests/performance/ccm_download_benchmarks.py::TestSingleDownloadPerformance -v

# Run specific test method
uv run python -m pytest tests/performance/ccm_download_benchmarks.py::TestSingleDownloadPerformance::test_single_download_performance -v

# Run with performance configuration
uv run python -m pytest -c pytest-performance.ini tests/performance/ -v
```

### Syntax Validation

```bash
# Check syntax
uv run ruff check tests/performance/ccm_download_benchmarks.py

# Auto-fix issues
uv run ruff check tests/performance/ccm_download_benchmarks.py --fix
```

## Performance Measurement Tools

### PerformanceMetrics Class
Comprehensive metrics collection including:
- Download duration and speed
- Memory usage samples
- Progress callback frequency
- Error counts

### MemoryProfiler Class
Real-time memory monitoring with:
- Continuous memory sampling
- Peak usage detection
- Average usage calculation
- Configurable sampling intervals

### MockStreamingResponse Class
Realistic download simulation with:
- Configurable file sizes
- Network delay simulation
- Progress tracking
- Streaming byte generation

## Environment Requirements

### Required Packages
- `psutil>=7.0.0` - Memory profiling
- `httpx>=0.25.0` - HTTP mocking
- `pytest>=8.4.1` - Test framework
- `pytest-asyncio>=0.21.0` - Async test support

### System Requirements
- **Memory**: Minimum 512MB available RAM
- **Storage**: 1GB temporary disk space for test files
- **Network**: Stable connection for realistic timing (optional)
- **Python**: 3.12+ with async support

## Configuration

### Performance Targets
All targets are configurable via constants in the benchmark file:

```python
TARGET_DOWNLOAD_SPEED = 10 * 1024 * 1024   # 10 MB/s minimum
TARGET_MEMORY_LIMIT = 100 * 1024 * 1024    # 100 MB maximum
TARGET_PROGRESS_OVERHEAD = 0.05            # 5% maximum overhead
TARGET_CONCURRENT_EFFICIENCY = 0.8         # 80% efficiency
TARGET_RESUME_OVERHEAD = 2.0               # 2 seconds maximum
```

### Test Environment Variables
- `CDSE_BENCHMARK_ITERATIONS`: Number of test iterations (default: 1)
- `CDSE_BENCHMARK_TIMEOUT`: Test timeout in seconds (default: 300)
- `CDSE_BENCHMARK_CHUNK_SIZE`: Download chunk size (default: 64KB)

## CI Integration

### GitHub Actions Example
```yaml
- name: Run Performance Benchmarks
  run: |
    uv run python run_performance_benchmarks.py --category integrated --report
    
- name: Upload Performance Report
  uses: actions/upload-artifact@v3
  with:
    name: performance-report
    path: benchmark_report.html
```

### Performance Regression Detection
Benchmarks can be integrated into CI/CD pipelines to detect performance regressions:

1. **Baseline Establishment**: Run benchmarks on main branch
2. **Regression Detection**: Compare PR performance against baseline
3. **Threshold Alerts**: Alert when performance drops below targets
4. **Trend Analysis**: Track performance over time

## Interpreting Results

### Sample Output
```
=== COMPREHENSIVE PERFORMANCE BENCHMARK ===
Product: Oslo Pleiades-Neo (287.0 MB)

Download Performance:
- Duration: 28.75s
- Speed: 10.15 MB/s
- Target: 10.00 MB/s

Memory Usage:
- Peak: 45.2 MB
- Efficiency: 6.35 bytes/byte  
- Target Limit: 100.0 MB

Progress Tracking:
- Callbacks: 2875
- Frequency: 100.0 Hz

Overall:
- Total Duration: 29.12s
- Status: completed

✅ All performance benchmarks completed successfully!
```

### Key Metrics to Monitor
1. **Download Speed**: Should consistently meet minimum targets
2. **Memory Efficiency**: Peak usage should remain reasonable
3. **Progress Frequency**: Regular callback invocation
4. **Error Rates**: Zero errors under normal conditions
5. **Concurrent Performance**: Minimal efficiency loss

## Troubleshooting

### Common Issues

#### Import Errors
```bash
# Fix module path issues
export PYTHONPATH=/path/to/cdse-download:$PYTHONPATH
```

#### Memory Issues  
```bash
# Increase available memory or reduce test file sizes
ulimit -v 2097152  # 2GB virtual memory limit
```

#### Network Timeouts
```bash
# Increase test timeouts for slow networks
CDSE_BENCHMARK_TIMEOUT=600 uv run python run_performance_benchmarks.py
```

#### Missing Dependencies
```bash
# Install performance test dependencies
uv add --dev psutil pytest-html pytest-benchmark
```

### Performance Debugging

1. **Enable Verbose Output**: Use `-v` flag for detailed logs
2. **Memory Profiling**: Check memory samples in test output
3. **Progress Tracking**: Verify callback frequency and overhead
4. **Network Simulation**: Adjust delay parameters in mock responses
5. **Concurrent Testing**: Monitor resource utilization during tests

## Contributing

When adding new performance tests:

1. **Follow Naming Convention**: `test_<functionality>_performance()`
2. **Add Performance Targets**: Define clear success criteria
3. **Mock External Dependencies**: Use realistic but controllable mocks
4. **Include Metrics**: Capture relevant performance measurements
5. **Document Results**: Add clear output formatting and interpretation

### Example Test Structure
```python
@pytest.mark.asyncio
async def test_new_feature_performance(self, mock_downloader, oslo_benchmark_product):
    """Test performance of new feature."""
    # Setup performance tracking
    metrics = PerformanceMetrics()
    
    # Run test with measurements
    metrics.start_time = time.time()
    result = await test_operation()
    metrics.end_time = time.time()
    
    # Assert performance targets
    assert metrics.average_speed >= TARGET_SPEED
    
    # Output results
    print(f"New Feature Performance: {metrics.duration:.2f}s")
```

## References

- [CDSE API Documentation](https://documentation.dataspace.copernicus.eu/)
- [pytest Documentation](https://docs.pytest.org/)
- [psutil Documentation](https://psutil.readthedocs.io/)
- [Performance Testing Best Practices](https://pytest-benchmark.readthedocs.io/)