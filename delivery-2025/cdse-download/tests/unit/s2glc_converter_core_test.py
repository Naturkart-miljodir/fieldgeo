"""Core functionality tests for S2GLC converter.

Tests basic converter initialization, format detection, and core functionality.
"""

from unittest.mock import Mock

import pytest

from cdse_download.conversion.s2glc_converter import S2GLCConverter
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.s2glc import (
    S2GLCGeographicScope,
    S2GLCTemporalPeriod,
)

# Import shared fixtures
from tests.unit.s2glc_converter_fixtures_test import (
    conversion_options,
    sample_s2glc_product_europe,
    sample_s2glc_product_poland,
)


class TestS2GLCConverterCore:
    """Test cases for core S2GLCConverter functionality."""

    def test_initialization(self, conversion_options):
        """Test converter initialization."""
        converter = S2GLCConverter(conversion_options)

        assert converter.converter_name == "S2GLCConverter"
        assert "GeoTIFF" in converter.supported_input_formats
        assert "COG" in converter.supported_input_formats
        assert "NetCDF" in converter.supported_input_formats
        assert "JP2" in converter.supported_input_formats
        assert "COG" in converter.supported_output_formats
        assert converter.spatial_resolution == "10m"
        assert converter.classification_scheme == "S2GLC 13-class nomenclature"

    def test_extract_product_format(
        self, conversion_options, sample_s2glc_product_europe
    ):
        """Test product format extraction."""
        converter = S2GLCConverter(conversion_options)

        # Test GeoTIFF format detection (default)
        format_detected = converter._extract_product_format(sample_s2glc_product_europe)
        assert format_detected == "GeoTIFF"

        # Test JP2 format detection
        sample_s2glc_product_europe.product_type = "S2GLC_LC_JP2"
        format_detected = converter._extract_product_format(sample_s2glc_product_europe)
        assert format_detected == "JP2"

        # Test NetCDF format detection
        sample_s2glc_product_europe.product_type = "S2GLC_LC_NETCDF"
        format_detected = converter._extract_product_format(sample_s2glc_product_europe)
        assert format_detected == "NetCDF"

    def test_extract_geographic_scope(self, conversion_options):
        """Test geographic scope extraction from product information."""
        converter = S2GLCConverter(conversion_options)

        # Test Europe scope
        product_eur = Mock()
        product_eur.title = "S2GLC Land Cover Europe 2017"
        product_eur.product_type = "S2GLC_LC"
        assert (
            converter._extract_geographic_scope(product_eur)
            == S2GLCGeographicScope.EUROPE
        )

        # Test Poland scope
        product_pol = Mock()
        product_pol.title = "S2GLC Land Cover Poland 2019-2021"
        product_pol.product_type = "S2GLC_LC"
        assert (
            converter._extract_geographic_scope(product_pol)
            == S2GLCGeographicScope.POLAND
        )

        # Test Continental scope
        product_cont = Mock()
        product_cont.title = "S2GLC Land Cover Continental"
        product_cont.product_type = "S2GLC_LC"
        assert (
            converter._extract_geographic_scope(product_cont)
            == S2GLCGeographicScope.CONTINENTAL
        )

    def test_extract_temporal_period(self, conversion_options):
        """Test temporal period extraction from product information."""
        converter = S2GLCConverter(conversion_options)

        # Test 2017 period
        product_2017 = Mock()
        product_2017.title = "S2GLC Land Cover 2017"
        product_2017.product_type = "S2GLC_LC"
        assert (
            converter._extract_temporal_period(product_2017)
            == S2GLCTemporalPeriod.YEAR_2017
        )

        # Test 2019-2021 period
        product_multi = Mock()
        product_multi.title = "S2GLC Land Cover 2019-2021"
        product_multi.product_type = "S2GLC_LC"
        assert (
            converter._extract_temporal_period(product_multi)
            == S2GLCTemporalPeriod.PERIOD_2019_2021
        )

        # Test single year periods
        product_2020 = Mock()
        product_2020.title = "S2GLC Land Cover 2020"
        product_2020.product_type = "S2GLC_LC"
        assert (
            converter._extract_temporal_period(product_2020)
            == S2GLCTemporalPeriod.YEAR_2020
        )

    def test_input_format_validation(
        self, conversion_options, sample_s2glc_product_europe
    ):
        """Test input format validation."""
        converter = S2GLCConverter(conversion_options)

        # Should pass for valid S2GLC product
        assert converter.validate_input_format(sample_s2glc_product_europe)

        # Test with invalid format
        invalid_product = Mock()
        invalid_product.title = "Invalid format"
        invalid_product.product_type = "UNKNOWN"
        invalid_product.id = "test"

        from unittest.mock import patch

        with patch.object(converter, "_extract_product_format", return_value="INVALID"):
            with pytest.raises(CDSEValidationError):
                converter.validate_input_format(invalid_product)

    def test_output_format_validation(self, conversion_options):
        """Test output format validation."""
        converter = S2GLCConverter(conversion_options)

        # Should pass for valid output format
        assert converter.validate_output_format()

        # Test with invalid output format
        conversion_options.output_format = "INVALID_FORMAT"
        with pytest.raises(CDSEValidationError):
            converter.validate_output_format()
