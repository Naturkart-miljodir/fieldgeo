"""Core functionality tests for Global Mosaics converter.

Tests basic converter operations, initialization, and format detection.
"""

from unittest.mock import Mock, patch

import pytest

from cdse_download.conversion.global_mosaics_converter import GlobalMosaicsConverter
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.global_mosaics import (
    GlobalMosaicsCoordinateSystem,
    GlobalMosaicsDataFormat,
    GlobalMosaicsMission,
    GlobalMosaicsResolution,
    GlobalMosaicsTemporalFrequency,
)

from tests.unit.global_mosaics_converter_fixtures_test import (
    conversion_options,
    mock_s1_backscatter_file,
    mock_s2_cloudless_file,
    sample_s1_monthly_product,
    sample_s2_quarterly_product,
)


class TestGlobalMosaicsConverterCore:
    """Test core functionality of GlobalMosaicsConverter."""

    def test_initialization(self, conversion_options):
        """Test converter initialization."""
        converter = GlobalMosaicsConverter(conversion_options)

        assert converter.converter_name == "GlobalMosaicsConverter"
        assert "COG" in converter.supported_input_formats
        assert "GeoTIFF" in converter.supported_input_formats
        assert "TIFF" in converter.supported_input_formats
        assert "COG" in converter.supported_output_formats
        assert "GeoTIFF" in converter.supported_output_formats
        assert "sentinel-1" in converter.supported_missions
        assert "sentinel-2" in converter.supported_missions
        assert "monthly" in converter.supported_temporal_frequencies
        assert "quarterly" in converter.supported_temporal_frequencies

    def test_extract_product_format(
        self, conversion_options, sample_s1_monthly_product
    ):
        """Test product format extraction."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Test COG format detection (default for Global Mosaics)
        format_detected = converter._extract_product_format(sample_s1_monthly_product)
        assert format_detected == "COG"

        # Test GeoTIFF format detection
        sample_s1_monthly_product.product_type = "S1_BACKSCATTER_GEOTIFF"
        format_detected = converter._extract_product_format(sample_s1_monthly_product)
        assert format_detected == "GeoTIFF"

        # Test COG format detection from title (reset product type first)
        sample_s1_monthly_product.product_type = "S1_BACKSCATTER"
        sample_s1_monthly_product.title = "Sentinel-1 Monthly Backscatter COG"
        format_detected = converter._extract_product_format(sample_s1_monthly_product)
        assert format_detected == "COG"

    def test_extract_mission(self, conversion_options):
        """Test mission extraction from product information."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Test Sentinel-1 mission
        product_s1 = Mock()
        product_s1.title = "Sentinel-1 Monthly Backscatter"
        product_s1.product_type = "S1_BACKSCATTER"
        product_s1.platform = "SENTINEL-1"
        product_s1.collection = "GLOBAL-MOSAICS"
        assert converter._extract_mission(product_s1) == GlobalMosaicsMission.SENTINEL_1

        # Test Sentinel-2 mission
        product_s2 = Mock()
        product_s2.title = "Sentinel-2 Quarterly Cloudless"
        product_s2.product_type = "S2_CLOUDLESS"
        product_s2.platform = "SENTINEL-2"
        product_s2.collection = "GLOBAL-MOSAICS"
        assert converter._extract_mission(product_s2) == GlobalMosaicsMission.SENTINEL_2

        # Test multisensor mission
        product_multi = Mock()
        product_multi.title = "Multisensor Global Mosaic"
        product_multi.product_type = "MULTISENSOR"
        product_multi.platform = "MULTISENSOR"
        product_multi.collection = "GLOBAL-MOSAICS"
        assert (
            converter._extract_mission(product_multi)
            == GlobalMosaicsMission.MULTISENSOR
        )

    def test_extract_temporal_frequency(self, conversion_options):
        """Test temporal frequency extraction from product information."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Test monthly frequency
        product_monthly = Mock()
        product_monthly.title = "Monthly Backscatter Mosaic"
        product_monthly.product_type = "MONTHLY_MOSAICS"
        product_monthly.platform = "SENTINEL-1"
        product_monthly.collection = "GLOBAL-MOSAICS"
        assert (
            converter._extract_temporal_frequency(product_monthly)
            == GlobalMosaicsTemporalFrequency.MONTHLY
        )

        # Test quarterly frequency
        product_quarterly = Mock()
        product_quarterly.title = "Quarterly Cloudless Mosaic"
        product_quarterly.product_type = "QUARTERLY_MOSAICS"
        product_quarterly.platform = "SENTINEL-2"
        product_quarterly.collection = "GLOBAL-MOSAICS"
        assert (
            converter._extract_temporal_frequency(product_quarterly)
            == GlobalMosaicsTemporalFrequency.QUARTERLY
        )

        # Test seasonal frequency
        product_seasonal = Mock()
        product_seasonal.title = "Seasonal Mosaic Spring"
        product_seasonal.product_type = "SEASONAL_MOSAICS"
        product_seasonal.platform = "MULTISENSOR"
        product_seasonal.collection = "GLOBAL-MOSAICS"
        assert (
            converter._extract_temporal_frequency(product_seasonal)
            == GlobalMosaicsTemporalFrequency.SEASONAL
        )

    def test_extract_spatial_resolution(self, conversion_options):
        """Test spatial resolution extraction from product information."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Test 10m resolution
        product_10m = Mock()
        product_10m.title = "10M Resolution Mosaic"
        product_10m.product_type = "S2_CLOUDLESS"
        product_10m.platform = "SENTINEL-2"
        product_10m.collection = "GLOBAL-MOSAICS"
        assert (
            converter._extract_spatial_resolution(product_10m)
            == GlobalMosaicsResolution.RES_10M
        )

        # Test 20m resolution
        product_20m = Mock()
        product_20m.title = "20M Resolution Mosaic"
        product_20m.product_type = "S1_BACKSCATTER"
        product_20m.platform = "SENTINEL-1"
        product_20m.collection = "GLOBAL-MOSAICS"
        assert (
            converter._extract_spatial_resolution(product_20m)
            == GlobalMosaicsResolution.RES_20M
        )

        # Test 100m resolution
        product_100m = Mock()
        product_100m.title = "100M Resolution Mosaic"
        product_100m.product_type = "GLOBAL_MOSAICS"
        product_100m.platform = "MULTISENSOR"
        product_100m.collection = "GLOBAL-MOSAICS"
        assert (
            converter._extract_spatial_resolution(product_100m)
            == GlobalMosaicsResolution.RES_100M
        )

    def test_extract_coordinate_system(self, conversion_options):
        """Test coordinate system extraction from product information."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Test WGS84 coordinate system
        product_wgs84 = Mock()
        product_wgs84.title = "Global WGS84 Mosaic"
        product_wgs84.product_type = "GLOBAL_MOSAICS"
        product_wgs84.crs = None
        assert (
            converter._extract_coordinate_system(product_wgs84)
            == GlobalMosaicsCoordinateSystem.EPSG_4326
        )

        # Test Web Mercator coordinate system
        product_mercator = Mock()
        product_mercator.title = "Web Mercator Mosaic"
        product_mercator.product_type = "GLOBAL_MOSAICS"
        product_mercator.crs = None
        assert (
            converter._extract_coordinate_system(product_mercator)
            == GlobalMosaicsCoordinateSystem.EPSG_3857
        )

        # Test UTM coordinate system
        product_utm = Mock()
        product_utm.title = "UTM Projected Mosaic"
        product_utm.product_type = "GLOBAL_MOSAICS"
        product_utm.crs = None
        assert (
            converter._extract_coordinate_system(product_utm)
            == GlobalMosaicsCoordinateSystem.UTM
        )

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

    def test_extract_spatial_metadata(
        self, conversion_options, mock_s1_backscatter_file
    ):
        """Test spatial metadata extraction."""
        converter = GlobalMosaicsConverter(conversion_options)

        spatial_metadata = converter._extract_spatial_metadata(mock_s1_backscatter_file)

        assert "width" in spatial_metadata
        assert "height" in spatial_metadata
        assert "crs" in spatial_metadata
        assert "bounds" in spatial_metadata
        assert "center" in spatial_metadata
        assert "pixel_size" in spatial_metadata
        assert "count" in spatial_metadata

        # Verify CRS is correct for global data
        assert (
            "EPSG:4326" in spatial_metadata["crs"]
            or spatial_metadata["crs_epsg"] == 4326
        )

    @pytest.mark.asyncio
    async def test_is_valid_cog(self, conversion_options, mock_s1_backscatter_file):
        """Test COG validation check."""
        converter = GlobalMosaicsConverter(conversion_options)

        # Mock file is not a COG initially
        is_cog = await converter._is_valid_cog(mock_s1_backscatter_file)
        assert not is_cog  # Basic GeoTIFF is not COG compliant
