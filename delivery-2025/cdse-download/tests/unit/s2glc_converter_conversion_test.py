"""Conversion functionality tests for S2GLC converter.

Tests file conversion processes, COG validation, and conversion workflow.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import rasterio

from cdse_download.conversion.s2glc_converter import S2GLCConverter
from cdse_download.exceptions import CDSEValidationError

# Import shared fixtures
from tests.unit.s2glc_converter_fixtures_test import (
    conversion_options,
    mock_landcover_file_europe,
    sample_s2glc_product_europe,
)


class TestS2GLCConversion:
    """Test cases for S2GLC conversion functionality."""

    @pytest.mark.asyncio
    async def test_is_valid_cog(self, conversion_options, mock_landcover_file_europe):
        """Test COG validation check."""
        converter = S2GLCConverter(conversion_options)

        # Mock file is not a COG initially
        is_cog = await converter._is_valid_cog(mock_landcover_file_europe)
        assert not is_cog  # Basic GeoTIFF is not COG compliant

    @pytest.mark.asyncio
    async def test_convert_single_basic(
        self,
        conversion_options,
        sample_s2glc_product_europe,
        mock_landcover_file_europe,
    ):
        """Test basic single file conversion."""
        converter = S2GLCConverter(conversion_options)

        output_path = (
            conversion_options.output_directory / "converted" / "test_output.tif"
        )

        with patch.object(converter, "_is_valid_cog", return_value=False):
            result_path = await converter.convert_single(
                sample_s2glc_product_europe, mock_landcover_file_europe, output_path
            )

        assert result_path.exists()
        assert result_path.suffix == ".tif"

        # Verify the output is a valid GeoTIFF with categorical data
        with rasterio.open(result_path) as src:
            assert src.driver == "GTiff"
            assert src.count >= 1
            assert src.crs is not None
            assert src.width > 0
            assert src.height > 0

            # Check that land cover values are preserved
            data = src.read(1, masked=True)
            valid_data = data.compressed()
            if len(valid_data) > 0:
                assert valid_data.min() >= 1
                assert valid_data.max() <= 13

    @pytest.mark.asyncio
    async def test_convert_single_with_metadata(
        self,
        conversion_options,
        sample_s2glc_product_europe,
        mock_landcover_file_europe,
    ):
        """Test conversion with metadata preservation."""
        conversion_options.preserve_metadata = True
        converter = S2GLCConverter(conversion_options)

        output_path = (
            conversion_options.output_directory / "converted" / "test_output_meta.tif"
        )

        with patch.object(converter, "_is_valid_cog", return_value=False):
            result_path = await converter.convert_single(
                sample_s2glc_product_europe, mock_landcover_file_europe, output_path
            )

        # Check that metadata JSON was created
        metadata_path = result_path.with_suffix(".json")
        assert metadata_path.exists()

        # Validate metadata content
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        assert "conversion_info" in metadata
        assert "product_info" in metadata
        assert "s2glc_metadata" in metadata
        assert "spatial_info" in metadata
        assert "land_cover_info" in metadata
        assert "classification_scheme" in metadata
        assert metadata["product_info"]["id"] == sample_s2glc_product_europe.id
        assert metadata["classification_scheme"]["total_classes"] == 13

    @pytest.mark.asyncio
    async def test_validate_converted_output(
        self,
        conversion_options,
        sample_s2glc_product_europe,
        mock_landcover_file_europe,
    ):
        """Test output validation."""
        converter = S2GLCConverter(conversion_options)

        # Test with valid file
        is_valid = await converter.validate_converted_output(
            mock_landcover_file_europe, sample_s2glc_product_europe
        )
        assert is_valid

        # Test with non-existent file
        non_existent = Path("/tmp/does_not_exist.tif")
        with pytest.raises(CDSEValidationError):
            await converter.validate_converted_output(
                non_existent, sample_s2glc_product_europe
            )
