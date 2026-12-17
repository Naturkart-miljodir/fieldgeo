"""Integration tests for individual converters.

This module contains integration tests that verify individual converter
functionality with mock data and realistic scenarios.
"""

import asyncio
from datetime import datetime
from pathlib import Path

import pytest

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.clms_converter import CLMSConverter
from cdse_download.conversion.cop_dem_converter import COPDEMConverter
from cdse_download.conversion.global_mosaics_converter import GlobalMosaicsConverter
from cdse_download.conversion.s2glc_converter import S2GLCConverter
from cdse_download.conversion.sentinel1_converter import Sentinel1Converter
from cdse_download.conversion.sentinel3_converter import Sentinel3Converter
from cdse_download.conversion.sentinel5p_converter import Sentinel5PConverter
from cdse_download.conversion.sentinel6_converter import Sentinel6Converter
from cdse_download.exceptions import CDSEValidationError

from tests.integration.common.fixtures import temp_dir, conversion_options
from tests.integration.common.mock_factories import (
    create_mock_sentinel1_product,
    create_mock_cop_dem_product,
    create_mock_s2glc_product,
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


class TestConverterIntegration:
    """Integration tests for individual converters."""

    @pytest.fixture
    def mock_input_file(self, temp_dir):
        """Create mock input file."""
        input_path = temp_dir / "input.safe"
        input_path.mkdir()
        return input_path

    @pytest.mark.asyncio
    async def test_sentinel1_converter_integration(
        self, mock_input_file, conversion_options
    ):
        """Test Sentinel-1 converter integration."""
        sentinel1_product = create_mock_sentinel1_product()

        # Test format validation
        converter = Sentinel1Converter(conversion_options)
        assert converter.validate_input_format(sentinel1_product)
        assert converter.validate_output_format()

        # Test single conversion using mock converter
        MockSentinel1Converter = create_mock_converter(Sentinel1Converter)
        mock_converter = MockSentinel1Converter(conversion_options)
        output_path = conversion_options.output_directory / "test_output.tif"

        result = await mock_converter.convert_single(
            sentinel1_product, mock_input_file, output_path
        )

        assert result == output_path
        assert output_path.exists()

        # Test metadata generation
        metadata = converter.get_conversion_metadata(sentinel1_product)
        assert metadata["converter"] == "Sentinel1Converter"
        assert metadata["input_format"] == "SAFE"
        assert metadata["output_format"] == "GeoTIFF"

    @pytest.mark.asyncio
    async def test_cop_dem_converter_integration(
        self, mock_input_file, conversion_options
    ):
        """Test COP-DEM converter integration."""
        cop_dem_product = create_mock_cop_dem_product()

        # Test format validation
        converter = COPDEMConverter(conversion_options)
        assert converter.validate_input_format(cop_dem_product)
        assert converter.validate_output_format()

        # Test single conversion using mock converter
        MockCOPDEMConverter = create_mock_converter(COPDEMConverter)
        mock_converter = MockCOPDEMConverter(conversion_options)
        output_path = conversion_options.output_directory / "test_output.tif"

        result = await mock_converter.convert_single(
            cop_dem_product, mock_input_file, output_path
        )

        assert result == output_path
        assert output_path.exists()

        # Test metadata generation
        metadata = converter.get_conversion_metadata(cop_dem_product)
        assert metadata["converter"] == "COPDEMConverter"
        assert metadata["input_format"] == "DTED"
        assert metadata["output_format"] == "GeoTIFF"

    @pytest.mark.asyncio
    async def test_s2glc_converter_integration(
        self, mock_input_file, conversion_options
    ):
        """Test S2GLC converter integration."""
        s2glc_product = create_mock_s2glc_product()

        # Test format validation
        converter = S2GLCConverter(conversion_options)
        assert converter.validate_input_format(s2glc_product)
        assert converter.validate_output_format()

        # Test single conversion using mock converter
        MockS2GLCConverter = create_mock_converter(S2GLCConverter)
        mock_converter = MockS2GLCConverter(conversion_options)
        output_path = conversion_options.output_directory / "test_output.tif"

        result = await mock_converter.convert_single(
            s2glc_product, mock_input_file, output_path
        )

        assert result == output_path
        assert output_path.exists()

        # Test metadata generation
        metadata = converter.get_conversion_metadata(s2glc_product)
        assert metadata["converter"] == "S2GLCConverter"
        assert metadata["input_format"] == "GeoTIFF"
        assert metadata["output_format"] == "GeoTIFF"

    @pytest.mark.asyncio
    async def test_batch_conversion_integration(
        self, mock_input_file, conversion_options
    ):
        """Test batch conversion integration."""
        MockSentinel1Converter = create_mock_converter(Sentinel1Converter)
        converter = MockSentinel1Converter(conversion_options)

        # Create multiple products
        products = []
        for i in range(3):
            product = create_mock_sentinel1_product(
                product_id=f"S1A_TEST_{i}",
                download_url=f"https://example.com/test_{i}.zip",
            )
            products.append(product)

        input_paths = [mock_input_file] * 3

        results = await converter.convert_multiple(products, input_paths)

        assert len(results) == 3
        assert converter.progress.total_items == 3
        assert converter.progress.success_items == 3

        # Verify all output files exist
        for product_id, output_path in results.items():
            assert output_path.exists()
            content = output_path.read_text()
            assert product_id in content

    @pytest.mark.asyncio
    async def test_error_handling_integration(self, conversion_options):
        """Test error handling in conversion workflow."""
        # Test invalid product format
        invalid_product = create_mock_sentinel1_product(
            product_id="INVALID_PRODUCT",
            collection="INVALID",
            product_type="Invalid",
            platform="Invalid",
            instrument="Invalid",
        )

        converter = Sentinel1Converter(conversion_options)

        with pytest.raises(CDSEValidationError):
            converter.validate_input_format(invalid_product)

        # Test unsupported output format
        from cdse_download.conversion.base_converter import ConversionOptions

        invalid_options = ConversionOptions(
            output_format="INVALID_FORMAT",
            output_directory=conversion_options.output_directory,
        )
        invalid_converter = Sentinel1Converter(invalid_options)

        with pytest.raises(CDSEValidationError):
            invalid_converter.validate_output_format()

    @pytest.mark.asyncio
    async def test_concurrent_conversion_limits(self, conversion_options):
        """Test concurrent conversion limits."""
        from cdse_download.conversion.base_converter import ConversionOptions

        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=conversion_options.output_directory,
            max_workers=2,  # Limit concurrency
        )

        converter = Sentinel1Converter(options)
        assert converter.options.max_workers == 2

    @pytest.mark.asyncio
    async def test_converter_metadata_consistency(self, conversion_options):
        """Test that converter metadata is consistent across converters."""
        converters = [
            Sentinel1Converter(conversion_options),
            COPDEMConverter(conversion_options),
            S2GLCConverter(conversion_options),
        ]

        for converter in converters:
            # Test required properties
            assert hasattr(converter, "supported_input_formats")
            assert hasattr(converter, "supported_output_formats")
            assert hasattr(converter, "converter_name")

            # Test required methods
            assert callable(converter.validate_input_format)
            assert callable(converter.validate_output_format)
            assert callable(converter.get_conversion_metadata)
            assert callable(converter.convert_single)
            assert callable(converter.validate_converted_output)

            # Test supported formats
            assert isinstance(converter.supported_input_formats, list)
            assert isinstance(converter.supported_output_formats, list)
            assert len(converter.supported_input_formats) > 0
            assert len(converter.supported_output_formats) > 0

    @pytest.mark.asyncio
    async def test_converter_cleanup_integration(self, temp_dir, conversion_options):
        """Test converter cleanup functionality."""

        class TestConverter(Sentinel1Converter):
            async def convert_single(self, product, input_path, output_path):
                # Simulate conversion
                await asyncio.sleep(0.1)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text("converted content")
                return output_path

            async def validate_converted_output(self, output_path, original_product):
                return output_path.exists()

        converter = TestConverter(conversion_options)
        product = create_mock_sentinel1_product()

        # Test cleanup
        intermediate_files = [temp_dir / "intermediate.tmp"]
        intermediate_files[0].write_text("temporary content")

        await converter.cleanup_intermediate_files(intermediate_files)
        assert not intermediate_files[0].exists()

    @pytest.mark.asyncio
    async def test_conversion_workflow_integration(self, temp_dir):
        """Test complete conversion workflow integration."""
        from cdse_download.conversion.base_converter import ConversionOptions

        # Create conversion options
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir / "output",
            overwrite_existing=True,
            preserve_metadata=True,
            compress_output=True,
            validate_output=True,
            cleanup_intermediate=True,
            max_workers=1,
        )

        # Create test product
        product = create_mock_sentinel1_product(
            product_id="TEST_PRODUCT_INTEGRATION",
        )

        # Create mock converter
        class TestConverter(Sentinel1Converter):
            def _extract_product_format(self, product):
                return "SAFE"

            async def convert_single(self, product, input_path, output_path):
                # Simulate conversion
                await asyncio.sleep(0.1)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_text("converted content")
                return output_path

            async def validate_converted_output(self, output_path, original_product):
                return output_path.exists()

        converter = TestConverter(options)

        # Test single conversion
        input_path = temp_dir / "input.safe"
        input_path.mkdir()
        output_path = options.output_directory / "output.tif"

        result = await converter.convert_single(product, input_path, output_path)
        assert result == output_path
        assert output_path.exists()

        # Test metadata generation
        metadata = converter.get_conversion_metadata(product)
        assert metadata["converter"] == "Sentinel1Converter"
        assert metadata["original_product_id"] == "TEST_PRODUCT_INTEGRATION"
