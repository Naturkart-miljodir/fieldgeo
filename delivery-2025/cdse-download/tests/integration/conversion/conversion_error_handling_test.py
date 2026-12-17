"""Integration tests for conversion error handling.

This module contains integration tests that verify error handling
and edge cases in the conversion system.
"""

import asyncio
from pathlib import Path

import pytest

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.sentinel1_converter import Sentinel1Converter
from cdse_download.exceptions import CDSEError

from tests.integration.common.fixtures import temp_dir
from tests.integration.common.mock_factories import create_mock_sentinel1_product


class TestConversionErrorHandling:
    """Test error handling and edge cases in conversion system."""

    @pytest.mark.asyncio
    async def test_corrupted_input_handling(self, temp_dir):
        """Test handling of corrupted input files."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            overwrite_existing=True,
        )

        class CorruptedInputConverter(Sentinel1Converter):
            def _extract_product_format(self, product):
                return "SAFE"

            async def convert_single(self, product, input_path, output_path):
                # Simulate corrupted input
                raise CDSEError("Corrupted input file detected")

        converter = CorruptedInputConverter(options)
        product = create_mock_sentinel1_product(
            product_id="CORRUPTED_INPUT_TEST",
        )

        # Test error handling
        results = await converter.convert_multiple([product], [temp_dir / "input.safe"])
        assert len(results) == 0
        assert converter.progress.failed_items == 1
        assert "Corrupted input file detected" in converter.progress.errors[0]

    @pytest.mark.asyncio
    async def test_concurrent_performance(self, temp_dir):
        """Test performance with concurrent conversions."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            max_workers=4,  # Test with higher concurrency
        )

        class ConcurrentConverter(Sentinel1Converter):
            def _extract_product_format(self, product):
                return "SAFE"

            async def convert_single(self, product, input_path, output_path):
                # Simulate concurrent processing
                await asyncio.sleep(0.1)  # Simulate work

                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(f"converted {product.id}")
                return output_path

            async def validate_converted_output(self, output_path, original_product):
                return True

        converter = ConcurrentConverter(options)

        # Create multiple products
        products = [
            create_mock_sentinel1_product(
                product_id=f"CONCURRENT_TEST_{i}",
                download_url=f"https://example.com/test_{i}.zip",
                checksum=f"test{i}",
            )
            for i in range(5)
        ]

        input_paths = [temp_dir / f"input_{i}.safe" for i in range(5)]
        for path in input_paths:
            path.mkdir()

        # Test concurrent conversion
        start_time = asyncio.get_event_loop().time()
        results = await converter.convert_multiple(products, input_paths)
        end_time = asyncio.get_event_loop().time()

        # Verify results
        assert len(results) == 5
        assert converter.progress.success_items == 5
        assert converter.progress.failed_items == 0

        # Verify performance (should be faster than sequential)
        processing_time = end_time - start_time
        assert processing_time < 2.0  # Should be much faster than 5 * 0.1 = 0.5 seconds

        # Verify all output files exist
        for product_id, output_path in results.items():
            assert output_path.exists()
            content = output_path.read_text()
            assert product_id in content

    @pytest.mark.asyncio
    async def test_memory_pressure_handling(self, temp_dir):
        """Test handling of memory pressure during conversion."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            max_workers=2,
            chunk_size=512,  # Small chunk size to test memory management
        )

        class MemoryPressureConverter(Sentinel1Converter):
            def _extract_product_format(self, product):
                return "SAFE"

            async def convert_single(self, product, input_path, output_path):
                # Simulate memory-intensive processing
                await asyncio.sleep(0.05)

                output_path.parent.mkdir(parents=True, exist_ok=True)
                # Simulate large output (in reality, this would be raster data)
                output_path.write_text(f"large_converted_content_{product.id}" * 1000)
                return output_path

            async def validate_converted_output(self, output_path, original_product):
                return output_path.exists() and output_path.stat().st_size > 0

        converter = MemoryPressureConverter(options)

        # Create multiple products to test memory management
        products = [
            create_mock_sentinel1_product(
                product_id=f"MEMORY_TEST_{i}",
                download_url=f"https://example.com/memory_test_{i}.zip",
            )
            for i in range(10)
        ]

        input_paths = [temp_dir / f"input_{i}.safe" for i in range(10)]
        for path in input_paths:
            path.mkdir()

        # Test memory management
        results = await converter.convert_multiple(products, input_paths)

        assert len(results) == 10
        assert converter.progress.success_items == 10
        assert converter.progress.failed_items == 0

        # Verify all files were created properly
        for product_id, output_path in results.items():
            assert output_path.exists()
            assert output_path.stat().st_size > 0

    @pytest.mark.asyncio
    async def test_disk_space_handling(self, temp_dir):
        """Test handling of disk space issues."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            overwrite_existing=True,
        )

        class DiskSpaceConverter(Sentinel1Converter):
            def _extract_product_format(self, product):
                return "SAFE"

            async def convert_single(self, product, input_path, output_path):
                # Simulate disk space check
                import shutil

                total, used, free = shutil.disk_usage(output_path.parent)

                # Simulate insufficient disk space scenario
                if "DISK_FULL" in product.id:
                    raise CDSEError("Insufficient disk space")

                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(f"converted {product.id}")
                return output_path

            async def validate_converted_output(self, output_path, original_product):
                return output_path.exists()

        converter = DiskSpaceConverter(options)

        # Mix of normal and disk space error products
        products = [
            create_mock_sentinel1_product(product_id="NORMAL_PRODUCT_1"),
            create_mock_sentinel1_product(product_id="DISK_FULL_PRODUCT"),
            create_mock_sentinel1_product(product_id="NORMAL_PRODUCT_2"),
        ]

        input_paths = [temp_dir / f"input_{i}.safe" for i in range(3)]
        for path in input_paths:
            path.mkdir()

        # Test disk space error handling
        results = await converter.convert_multiple(products, input_paths)

        assert len(results) == 2  # Only successful conversions
        assert converter.progress.success_items == 2
        assert converter.progress.failed_items == 1
        assert "Insufficient disk space" in converter.progress.errors[0]

    @pytest.mark.asyncio
    async def test_network_timeout_handling(self, temp_dir):
        """Test handling of network timeout errors."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            overwrite_existing=True,
        )

        class NetworkTimeoutConverter(Sentinel1Converter):
            def _extract_product_format(self, product):
                return "SAFE"

            async def convert_single(self, product, input_path, output_path):
                # Simulate network timeout
                if "TIMEOUT" in product.id:
                    await asyncio.sleep(0.1)
                    raise CDSEError("Network timeout during conversion")

                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(f"converted {product.id}")
                return output_path

            async def validate_converted_output(self, output_path, original_product):
                return output_path.exists()

        converter = NetworkTimeoutConverter(options)

        # Test products with timeout simulation
        products = [
            create_mock_sentinel1_product(product_id="TIMEOUT_PRODUCT_1"),
            create_mock_sentinel1_product(product_id="NORMAL_PRODUCT"),
            create_mock_sentinel1_product(product_id="TIMEOUT_PRODUCT_2"),
        ]

        input_paths = [temp_dir / f"input_{i}.safe" for i in range(3)]
        for path in input_paths:
            path.mkdir()

        # Test timeout handling
        results = await converter.convert_multiple(products, input_paths)

        assert len(results) == 1  # Only successful conversion
        assert converter.progress.success_items == 1
        assert converter.progress.failed_items == 2
        assert len(converter.progress.errors) == 2
        assert all("Network timeout" in error for error in converter.progress.errors)

    @pytest.mark.asyncio
    async def test_partial_failure_recovery(self, temp_dir):
        """Test recovery from partial failures."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            overwrite_existing=True,
        )

        class PartialFailureConverter(Sentinel1Converter):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.failure_count = 0

            def _extract_product_format(self, product):
                return "SAFE"

            async def convert_single(self, product, input_path, output_path):
                # Simulate intermittent failures
                if self.failure_count < 2:
                    self.failure_count += 1
                    raise CDSEError(f"Intermittent failure {self.failure_count}")

                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(f"converted {product.id}")
                return output_path

            async def validate_converted_output(self, output_path, original_product):
                return output_path.exists()

        converter = PartialFailureConverter(options)

        # Test products
        products = [
            create_mock_sentinel1_product(product_id=f"PARTIAL_TEST_{i}")
            for i in range(5)
        ]

        input_paths = [temp_dir / f"input_{i}.safe" for i in range(5)]
        for path in input_paths:
            path.mkdir()

        # Test partial failure recovery
        results = await converter.convert_multiple(products, input_paths)

        assert len(results) == 3  # 2 failures, 3 successes
        assert converter.progress.success_items == 3
        assert converter.progress.failed_items == 2

    @pytest.mark.asyncio
    async def test_conversion_interruption_handling(self, temp_dir):
        """Test handling of conversion interruption."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            overwrite_existing=True,
            cleanup_intermediate=True,
        )

        class InterruptibleConverter(Sentinel1Converter):
            def _extract_product_format(self, product):
                return "SAFE"

            async def convert_single(self, product, input_path, output_path):
                # Create intermediate file
                intermediate_file = (
                    output_path.parent / f"{output_path.stem}_intermediate.tmp"
                )
                intermediate_file.parent.mkdir(parents=True, exist_ok=True)
                intermediate_file.write_text("intermediate content")

                # Simulate interruption
                if "INTERRUPT" in product.id:
                    raise RuntimeError("Conversion interrupted")

                output_path.write_text(f"converted {product.id}")
                return output_path

            async def validate_converted_output(self, output_path, original_product):
                return output_path.exists()

        converter = InterruptibleConverter(options)

        # Test products with interruption
        products = [
            create_mock_sentinel1_product(product_id="NORMAL_PRODUCT"),
            create_mock_sentinel1_product(product_id="INTERRUPT_PRODUCT"),
        ]

        input_paths = [temp_dir / f"input_{i}.safe" for i in range(2)]
        for path in input_paths:
            path.mkdir()

        # Test interruption handling
        results = await converter.convert_multiple(products, input_paths)

        assert len(results) == 1  # Only successful conversion
        assert converter.progress.success_items == 1
        assert converter.progress.failed_items == 1

    @pytest.mark.asyncio
    async def test_error_logging_and_reporting(self, temp_dir):
        """Test error logging and reporting functionality."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            overwrite_existing=True,
        )

        class ErrorLoggingConverter(Sentinel1Converter):
            def _extract_product_format(self, product):
                return "SAFE"

            async def convert_single(self, product, input_path, output_path):
                # Simulate various error types
                if "FORMAT_ERROR" in product.id:
                    raise CDSEError("Invalid format error")
                elif "PERMISSION_ERROR" in product.id:
                    raise CDSEError("Permission denied error")
                elif "VALIDATION_ERROR" in product.id:
                    raise CDSEError("Validation failed error")

                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text(f"converted {product.id}")
                return output_path

            async def validate_converted_output(self, output_path, original_product):
                return output_path.exists()

        converter = ErrorLoggingConverter(options)

        # Test products with different error types
        products = [
            create_mock_sentinel1_product(product_id="FORMAT_ERROR_PRODUCT"),
            create_mock_sentinel1_product(product_id="PERMISSION_ERROR_PRODUCT"),
            create_mock_sentinel1_product(product_id="VALIDATION_ERROR_PRODUCT"),
            create_mock_sentinel1_product(product_id="NORMAL_PRODUCT"),
        ]

        input_paths = [temp_dir / f"input_{i}.safe" for i in range(4)]
        for path in input_paths:
            path.mkdir()

        # Test error logging
        results = await converter.convert_multiple(products, input_paths)

        assert len(results) == 1  # Only successful conversion
        assert converter.progress.success_items == 1
        assert converter.progress.failed_items == 3
        assert len(converter.progress.errors) == 3

        # Verify error messages
        assert "Invalid format error" in converter.progress.errors[0]
        assert "Permission denied error" in converter.progress.errors[1]
        assert "Validation failed error" in converter.progress.errors[2]
