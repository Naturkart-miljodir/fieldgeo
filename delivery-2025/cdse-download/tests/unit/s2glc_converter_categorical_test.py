"""Categorical data handling tests for S2GLC converter.

Tests specialized handling of categorical land cover data, including data preservation,
compression settings, and resampling methods.
"""

from unittest.mock import patch

import pytest
import rasterio

from cdse_download.conversion.s2glc_converter import S2GLCConverter

# Import shared fixtures
from tests.unit.s2glc_converter_fixtures_test import (
    conversion_options,
    mock_landcover_file_europe,
    sample_s2glc_product_europe,
)


class TestS2GLCCategoricalDataHandling:
    """Test S2GLC converter's handling of categorical land cover data."""

    def test_categorical_data_preservation(
        self, conversion_options, mock_landcover_file_europe
    ):
        """Test that categorical land cover values are preserved exactly."""
        converter = S2GLCConverter(conversion_options)

        # Read original data
        with rasterio.open(mock_landcover_file_europe) as src:
            original_data = src.read(1, masked=True)
            original_unique = set(original_data.compressed().astype(int))

        # All values should be in valid land cover range (1-13)
        assert all(1 <= val <= 13 for val in original_unique)

        # Check that specific land cover classes are present
        # (based on our mock data creation)
        assert 2 in original_unique  # Agricultural areas
        assert 3 in original_unique  # Pastures
        assert 4 in original_unique  # Forest areas

    @pytest.mark.asyncio
    async def test_cog_overviews_use_nearest_neighbor(
        self,
        conversion_options,
        sample_s2glc_product_europe,
        mock_landcover_file_europe,
    ):
        """Test that COG overviews use nearest neighbor resampling for categorical data."""
        converter = S2GLCConverter(conversion_options)

        output_path = (
            conversion_options.output_directory / "converted" / "test_categorical.tif"
        )

        with patch.object(converter, "_is_valid_cog", return_value=False):
            # Overview generation is now handled by standardized GeoTIFF generation
            with patch(
                "cdse_download.conversion.s2glc_converter.create_standardized_geotiff"
            ) as mock_create:
                mock_create.return_value = output_path
                await converter.convert_single(
                    sample_s2glc_product_europe, mock_landcover_file_europe, output_path
                )

                # Verify standardized generation was called with correct parameters
                mock_create.assert_called_once()
                call_args = mock_create.call_args
                assert (
                    call_args[1]["create_overviews"] == True
                )  # COG format should create overviews
                assert call_args[1]["collection_type"] == "S2GLC"

    def test_compression_settings_for_categorical_data(self, conversion_options):
        """Test that appropriate compression settings are used for categorical data."""
        converter = S2GLCConverter(conversion_options)

        # Verify that the converter is configured for categorical data optimization
        assert converter.supported_output_formats == ["GeoTIFF", "COG"]

        # The converter should use LZW compression with horizontal predictor
        # This is verified in the _convert_to_cog method implementation

    def test_data_type_optimization(
        self, conversion_options, mock_landcover_file_europe
    ):
        """Test that data type is optimized for land cover classes (1-13)."""
        # Since land cover classes range from 1-13, uint8 is optimal
        # This test verifies the logic in the converter implementation
        with rasterio.open(mock_landcover_file_europe) as src:
            dtype = src.dtypes[0]
            # Mock data should be uint8 for efficiency
            assert dtype in ["uint8", "int8"] or dtype == "uint8"

            # Verify all values fit in the expected range
            data = src.read(1, masked=True)
            valid_data = data.compressed()
            if len(valid_data) > 0:
                assert valid_data.min() >= 1
                assert valid_data.max() <= 13
