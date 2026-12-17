"""Validation tests for Global Mosaics converter.

Tests for output validation and format validation.
"""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from cdse_download.conversion.global_mosaics_converter import GlobalMosaicsConverter
from cdse_download.exceptions import CDSEValidationError

from tests.unit.global_mosaics_converter_fixtures_test import (
    conversion_options,
    mock_s1_backscatter_file,
    mock_s2_cloudless_file,
    sample_s1_monthly_product,
    sample_s2_quarterly_product,
)


class TestGlobalMosaicsConverterValidation:
    """Test validation functionality of GlobalMosaicsConverter."""

    @pytest.mark.asyncio
    async def test_validate_converted_output_s1(
        self,
        conversion_options,
        sample_s1_monthly_product,
        mock_s1_backscatter_file,
    ):
        """Test output validation for Sentinel-1 data."""
        # Use GeoTIFF format for validation test since mock files aren't COG-compliant
        conversion_options.output_format = "GeoTIFF"
        converter = GlobalMosaicsConverter(conversion_options)

        # Test with valid file
        is_valid = await converter.validate_converted_output(
            mock_s1_backscatter_file, sample_s1_monthly_product
        )
        assert is_valid

        # Test with non-existent file
        non_existent = Path("/tmp/does_not_exist.tif")
        with pytest.raises(CDSEValidationError):
            await converter.validate_converted_output(
                non_existent, sample_s1_monthly_product
            )

    @pytest.mark.asyncio
    async def test_validate_converted_output_s2(
        self,
        conversion_options,
        sample_s2_quarterly_product,
        mock_s2_cloudless_file,
    ):
        """Test output validation for Sentinel-2 data."""
        # Use GeoTIFF format for validation test since mock files aren't COG-compliant
        conversion_options.output_format = "GeoTIFF"
        converter = GlobalMosaicsConverter(conversion_options)

        # Test with valid file
        is_valid = await converter.validate_converted_output(
            mock_s2_cloudless_file, sample_s2_quarterly_product
        )
        assert is_valid

    def test_input_format_validation(
        self, conversion_options, sample_s1_monthly_product
    ):
        """Test input format validation."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Should pass for valid Global Mosaics product
        assert converter.validate_input_format(sample_s1_monthly_product)

        # Test with invalid format
        invalid_product = Mock()
        invalid_product.title = "Invalid format"
        invalid_product.product_type = "UNKNOWN"
        invalid_product.id = "test"

        with patch.object(converter, "_extract_product_format", return_value="INVALID"):
            with pytest.raises(CDSEValidationError):
                converter.validate_input_format(invalid_product)

    def test_output_format_validation(self, conversion_options):
        """Test output format validation."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Should pass for valid output format
        assert converter.validate_output_format()

        # Test with invalid output format
        conversion_options.output_format = "INVALID_FORMAT"
        with pytest.raises(CDSEValidationError):
            converter.validate_output_format()

    @pytest.mark.asyncio
    async def test_cog_validation(self, conversion_options, mock_s1_backscatter_file):
        """Test COG validation check."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Mock file is not a COG initially
        is_cog = await converter._is_valid_cog(mock_s1_backscatter_file)
        assert not is_cog  # Basic GeoTIFF is not COG compliant

    @pytest.mark.asyncio
    async def test_validation_error_handling(self, conversion_options):
        """Test validation error handling."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Test with invalid file path
        invalid_path = Path("/invalid/path/file.tif")

        with pytest.raises(CDSEValidationError):
            await converter.validate_converted_output(invalid_path, Mock())

    def test_format_detection_edge_cases(self, conversion_options):
        """Test format detection with edge cases."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Test with minimal product info
        minimal_product = Mock()
        minimal_product.title = "Test"
        minimal_product.product_type = "UNKNOWN"
        minimal_product.id = "test"

        # Should default to COG format
        format_detected = converter._extract_product_format(minimal_product)
        assert format_detected == "COG"

    def test_validation_with_corrupted_metadata(self, conversion_options):
        """Test validation behavior with corrupted metadata."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Test with product missing required fields
        corrupted_product = Mock()
        corrupted_product.title = None
        corrupted_product.product_type = None
        corrupted_product.id = "test"

        # Should handle gracefully or raise appropriate exception
        with pytest.raises((CDSEValidationError, AttributeError)):
            converter.validate_input_format(corrupted_product)
