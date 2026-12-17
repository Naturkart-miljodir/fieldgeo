"""Integration tests for conversion framework components.

This module contains integration tests that verify the core conversion
framework functionality including progress tracking, options validation,
and base converter interface.
"""

import pytest

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.base_converter import ConversionProgress

from tests.integration.common.fixtures import (
    temp_dir,
    conversion_options,
    progress_callback,
)


def create_mock_converter(converter_class: type[BaseConverter]) -> type[BaseConverter]:
    """Create a mock converter class for testing."""

    class MockConverter(converter_class):
        async def convert_single(self, product, input_path, output_path):
            # Simulate conversion
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(f"mock converted content for {product.id}")
            return output_path

        async def validate_converted_output(self, output_path, original_product):
            # Mock validation always passes
            return True

    return MockConverter


class TestConversionIntegrationFramework:
    """Test the core conversion framework integration."""

    def test_conversion_progress_tracking(self):
        """Test progress tracking functionality."""
        progress = ConversionProgress(total_items=10)

        # Initial state
        assert progress.total_items == 10
        assert progress.completed_items == 0
        assert progress.failed_items == 0
        assert progress.success_items == 0
        assert progress.progress_percentage == 0.0

        # Add successes
        progress.add_success()
        progress.add_success()
        assert progress.completed_items == 2
        assert progress.success_items == 2
        assert progress.progress_percentage == 20.0

        # Add failure
        progress.add_failure("Test error")
        assert progress.completed_items == 3
        assert progress.failed_items == 1
        assert progress.success_items == 2
        assert progress.progress_percentage == 30.0
        assert len(progress.errors) == 1
        assert progress.errors[0] == "Test error"

    def test_conversion_options_initialization(self, temp_dir):
        """Test conversion options initialization and validation."""
        options = ConversionOptions(
            output_format="COG",
            output_directory=temp_dir / "output",
            overwrite_existing=False,
            preserve_metadata=True,
            compress_output=True,
            validate_output=True,
            cleanup_intermediate=False,
            max_workers=8,
            chunk_size=2048,
            custom_option="test_value",
        )

        assert options.output_format == "COG"
        assert options.output_directory.exists()
        assert options.overwrite_existing is False
        assert options.preserve_metadata is True
        assert options.compress_output is True
        assert options.validate_output is True
        assert options.cleanup_intermediate is False
        assert options.max_workers == 8
        assert options.chunk_size == 2048
        assert options.format_specific_options["custom_option"] == "test_value"

    def test_conversion_options_validation(self, temp_dir):
        """Test conversion options validation."""
        # Test valid options
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
        )
        assert options.output_format == "GeoTIFF"
        assert options.output_directory.exists()

        # Test default values
        assert options.overwrite_existing is False
        assert options.preserve_metadata is True
        assert options.compress_output is True
        assert options.validate_output is True
        assert options.cleanup_intermediate is True
        assert options.max_workers == 4
        assert options.chunk_size is None

    def test_conversion_options_directory_creation(self, temp_dir):
        """Test that output directory is created automatically."""
        output_dir = temp_dir / "nonexistent" / "output"
        assert not output_dir.exists()

        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=output_dir,
        )

        assert options.output_directory.exists()
        assert options.output_directory.is_dir()

    def test_conversion_options_format_specific_options(self, temp_dir):
        """Test format-specific options handling."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            tiled=True,
            blockxsize=512,
            blockysize=512,
            compress="lzw",
            predictor=2,
        )

        assert options.format_specific_options["tiled"] is True
        assert options.format_specific_options["blockxsize"] == 512
        assert options.format_specific_options["blockysize"] == 512
        assert options.format_specific_options["compress"] == "lzw"
        assert options.format_specific_options["predictor"] == 2

    def test_progress_callback_integration(self, progress_callback):
        """Test progress callback integration."""
        progress = ConversionProgress(total_items=5)

        # Mock callback function
        callback_calls = []

        def test_callback(progress_obj):
            callback_calls.append(progress_obj.progress_percentage)

        # Simulate progress updates
        progress.add_success()
        test_callback(progress)

        progress.add_success()
        test_callback(progress)

        progress.add_failure("Test error")
        test_callback(progress)

        assert len(callback_calls) == 3
        assert callback_calls[0] == 20.0
        assert callback_calls[1] == 40.0
        assert callback_calls[2] == 60.0

    def test_conversion_progress_error_handling(self):
        """Test progress error handling and reporting."""
        progress = ConversionProgress(total_items=3)

        # Add different types of errors
        progress.add_failure("File not found")
        progress.add_failure("Invalid format")
        progress.add_failure("Network timeout")

        assert progress.failed_items == 3
        assert progress.success_items == 0
        assert progress.completed_items == 3
        assert progress.progress_percentage == 100.0
        assert len(progress.errors) == 3
        assert "File not found" in progress.errors
        assert "Invalid format" in progress.errors
        assert "Network timeout" in progress.errors

    def test_conversion_progress_mixed_results(self):
        """Test progress tracking with mixed success/failure results."""
        progress = ConversionProgress(total_items=10)

        # Mix of successes and failures
        progress.add_success()
        progress.add_success()
        progress.add_failure("Error 1")
        progress.add_success()
        progress.add_failure("Error 2")
        progress.add_success()

        assert progress.completed_items == 6
        assert progress.success_items == 4
        assert progress.failed_items == 2
        assert progress.progress_percentage == 60.0
        assert len(progress.errors) == 2

    def test_conversion_progress_edge_cases(self):
        """Test progress tracking edge cases."""
        # Zero items
        progress = ConversionProgress(total_items=0)
        assert progress.progress_percentage == 0.0

        # Single item
        progress = ConversionProgress(total_items=1)
        progress.add_success()
        assert progress.progress_percentage == 100.0

        # Large number of items
        progress = ConversionProgress(total_items=10000)
        for _ in range(5000):
            progress.add_success()
        assert progress.progress_percentage == 50.0

    def test_conversion_options_thread_safety(self, temp_dir):
        """Test conversion options thread safety."""
        import threading
        import time

        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            max_workers=8,
        )

        # Test concurrent access to options
        results = []

        def access_options():
            time.sleep(0.01)  # Small delay to increase chance of race condition
            results.append(options.max_workers)

        threads = []
        for _ in range(10):
            thread = threading.Thread(target=access_options)
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()

        # All results should be the same
        assert all(result == 8 for result in results)
        assert len(results) == 10
