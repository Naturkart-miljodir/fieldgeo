"""Metadata detection and extraction tests for S2GLC converter.

Tests S2GLC metadata detection, land cover data analysis, and spatial metadata extraction.
"""

from unittest.mock import Mock

import pytest

from cdse_download.conversion.s2glc_converter import S2GLCConverter
from cdse_download.models.s2glc import (
    S2GLCCoordinateSystem,
    S2GLCGeographicScope,
    S2GLCLandCoverClass,
    S2GLCTemporalPeriod,
)

# Import shared fixtures
from tests.unit.s2glc_converter_fixtures_test import (
    conversion_options,
    mock_landcover_file_europe,
    mock_landcover_file_poland,
    sample_s2glc_product_europe,
    sample_s2glc_product_poland,
)


class TestS2GLCMetadataDetection:
    """Test cases for S2GLC metadata detection and extraction."""

    def test_detect_s2glc_metadata_europe(
        self,
        conversion_options,
        sample_s2glc_product_europe,
        mock_landcover_file_europe,
    ):
        """Test S2GLC metadata detection for Europe product."""
        converter = S2GLCConverter(conversion_options)

        metadata = converter._detect_s2glc_metadata(
            mock_landcover_file_europe, sample_s2glc_product_europe
        )

        assert metadata.geographic_scope == S2GLCGeographicScope.EUROPE
        assert metadata.temporal_period == S2GLCTemporalPeriod.YEAR_2017
        assert metadata.product_type.value == "S2GLC_LC"
        assert metadata.spatial_resolution.value == "10m"
        assert metadata.data_format.value == "GeoTIFF"
        assert metadata.platform == "SENTINEL-2"
        assert metadata.instrument == "MSI"
        assert len(metadata.land_cover_classes) > 0

    def test_detect_s2glc_metadata_poland(
        self,
        conversion_options,
        sample_s2glc_product_poland,
        mock_landcover_file_poland,
    ):
        """Test S2GLC metadata detection for Poland product."""
        converter = S2GLCConverter(conversion_options)

        metadata = converter._detect_s2glc_metadata(
            mock_landcover_file_poland, sample_s2glc_product_poland
        )

        assert metadata.geographic_scope == S2GLCGeographicScope.POLAND
        assert metadata.temporal_period == S2GLCTemporalPeriod.PERIOD_2019_2021
        assert metadata.coordinate_system == S2GLCCoordinateSystem.EPSG_2180

    def test_extract_coordinate_system(self, conversion_options):
        """Test coordinate system extraction from product information."""
        converter = S2GLCConverter(conversion_options)

        # Test Europe coordinate system
        product_eur = Mock()
        product_eur.title = "S2GLC Europe"
        product_eur.product_type = "S2GLC_LC"
        product_eur.crs = None
        assert (
            converter._extract_coordinate_system(product_eur)
            == S2GLCCoordinateSystem.EPSG_3035
        )

        # Test Poland coordinate system
        product_pol = Mock()
        product_pol.title = "S2GLC Poland"
        product_pol.product_type = "S2GLC_LC"
        product_pol.crs = None
        assert (
            converter._extract_coordinate_system(product_pol)
            == S2GLCCoordinateSystem.EPSG_2180
        )

    def test_analyze_land_cover_data(
        self, conversion_options, mock_landcover_file_europe
    ):
        """Test land cover data analysis."""
        converter = S2GLCConverter(conversion_options)

        stats = converter._analyze_land_cover_data(mock_landcover_file_europe)

        assert "unique_classes" in stats
        assert "total_pixels" in stats
        assert "class_distribution" in stats
        assert "dtype" in stats

        # Check that detected classes are within valid range (1-13)
        unique_classes = stats["unique_classes"]
        assert all(1 <= cls <= 13 for cls in unique_classes)
        assert len(unique_classes) > 0

        # Check class distribution
        class_dist = stats["class_distribution"]
        assert isinstance(class_dist, dict)
        assert all(
            isinstance(k, str) and isinstance(v, int) for k, v in class_dist.items()
        )

    def test_detect_land_cover_classes(
        self, conversion_options, mock_landcover_file_europe
    ):
        """Test land cover class detection."""
        converter = S2GLCConverter(conversion_options)

        detected_classes = converter._detect_land_cover_classes(
            mock_landcover_file_europe
        )

        assert len(detected_classes) > 0
        assert all(isinstance(cls, S2GLCLandCoverClass) for cls in detected_classes)

        # Check that expected classes are detected (based on mock data)
        class_values = [cls.value for cls in detected_classes]
        assert "2" in class_values  # Agricultural areas
        assert "3" in class_values  # Pastures
        assert "4" in class_values  # Forest areas

    def test_extract_spatial_metadata(
        self, conversion_options, mock_landcover_file_europe
    ):
        """Test spatial metadata extraction."""
        converter = S2GLCConverter(conversion_options)

        spatial_metadata = converter._extract_spatial_metadata(
            mock_landcover_file_europe
        )

        assert "width" in spatial_metadata
        assert "height" in spatial_metadata
        assert "crs" in spatial_metadata
        assert "bounds" in spatial_metadata
        assert "center" in spatial_metadata
        assert "pixel_size" in spatial_metadata

        # Verify CRS is correct for Europe data
        assert (
            "EPSG:3035" in spatial_metadata["crs"]
            or spatial_metadata["crs_epsg"] == 3035
        )
