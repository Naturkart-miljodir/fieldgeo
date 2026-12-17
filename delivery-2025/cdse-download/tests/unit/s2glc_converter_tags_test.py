"""Tag and metadata generation tests for S2GLC converter.

Tests GeoTIFF tag creation, metadata generation, and classification scheme handling.
"""

import pytest

from cdse_download.conversion.s2glc_converter import S2GLCConverter
from cdse_download.models.s2glc import (
    S2GLCCoordinateSystem,
    S2GLCDataFormat,
    S2GLCGeographicScope,
    S2GLCLandCoverClass,
    S2GLCMetadata,
    S2GLCProcessingLevel,
    S2GLCProductType,
    S2GLCResolution,
    S2GLCTemporalPeriod,
)

# Import shared fixtures
from tests.unit.s2glc_converter_fixtures_test import (
    conversion_options,
    sample_s2glc_product_europe,
)


class TestS2GLCTagsAndMetadata:
    """Test cases for S2GLC tag and metadata generation."""

    def test_create_s2glc_geotiff_tags(
        self, conversion_options, sample_s2glc_product_europe
    ):
        """Test S2GLC GeoTIFF tags creation."""
        converter = S2GLCConverter(conversion_options)

        # Create mock metadata
        s2glc_metadata = S2GLCMetadata(
            geographic_scope=S2GLCGeographicScope.EUROPE,
            temporal_period=S2GLCTemporalPeriod.YEAR_2017,
            product_type=S2GLCProductType.S2GLC_LC,
            processing_level=S2GLCProcessingLevel.LEVEL3,
            spatial_resolution=S2GLCResolution.RES_10M,
            coordinate_system=S2GLCCoordinateSystem.EPSG_3035,
            data_format=S2GLCDataFormat.GEOTIFF,
            version="1.0",
            land_cover_classes=[
                S2GLCLandCoverClass.AGRICULTURAL_AREAS,
                S2GLCLandCoverClass.FOREST_AREAS,
                S2GLCLandCoverClass.WATER_BODIES,
            ],
        )

        tags = converter._create_s2glc_additional_tags(s2glc_metadata)

        # Product-level tags are now handled by standardized generation
        # Check S2GLC-specific additional tags
        assert "S2GLC_GEOGRAPHIC_SCOPE" in tags
        assert "S2GLC_TEMPORAL_PERIOD" in tags
        assert "S2GLC_RESOLUTION" in tags
        assert "CLASSIFICATION_SCHEME" in tags
        assert "DATA_TYPE" in tags
        assert tags["S2GLC_GEOGRAPHIC_SCOPE"] == "europe"
        assert tags["S2GLC_TEMPORAL_PERIOD"] == "2017"
        assert tags["S2GLC_RESOLUTION"] == "10m"
        # Check availability of classes in the available classes tag
        assert "AVAILABLE_CLASSES" in tags
        assert tags["DATA_TYPE"] == "Land Cover Classification"

    def test_generate_land_cover_metadata(self, conversion_options):
        """Test land cover metadata generation."""
        converter = S2GLCConverter(conversion_options)

        # Create mock metadata and statistics
        s2glc_metadata = S2GLCMetadata(
            geographic_scope=S2GLCGeographicScope.EUROPE,
            temporal_period=S2GLCTemporalPeriod.YEAR_2017,
            product_type=S2GLCProductType.S2GLC_LC,
            processing_level=S2GLCProcessingLevel.LEVEL3,
            spatial_resolution=S2GLCResolution.RES_10M,
            coordinate_system=S2GLCCoordinateSystem.EPSG_3035,
            data_format=S2GLCDataFormat.GEOTIFF,
            version="1.0",
            land_cover_classes=[
                S2GLCLandCoverClass.AGRICULTURAL_AREAS,
                S2GLCLandCoverClass.FOREST_AREAS,
            ],
        )

        land_cover_stats = {
            "class_distribution": {"2": 50000, "4": 30000},
            "total_pixels": 100000,
            "nodata_pixels": 5000,
            "nodata": 255,
        }

        land_cover_metadata = converter._generate_land_cover_metadata(
            s2glc_metadata, land_cover_stats
        )

        assert "classification_scheme" in land_cover_metadata
        assert "total_classes" in land_cover_metadata
        assert "spatial_resolution" in land_cover_metadata
        assert "data_type" in land_cover_metadata
        assert "value_range" in land_cover_metadata
        assert "available_classes" in land_cover_metadata
        assert "class_distribution" in land_cover_metadata
        assert land_cover_metadata["total_classes"] == 13
        assert land_cover_metadata["data_type"] == "Categorical"
        assert land_cover_metadata["value_range"] == [1, 13]

    def test_generate_classification_scheme_metadata(self, conversion_options):
        """Test classification scheme metadata generation."""
        converter = S2GLCConverter(conversion_options)

        classification_metadata = converter._generate_classification_scheme_metadata()

        assert "name" in classification_metadata
        assert "total_classes" in classification_metadata
        assert "class_definitions" in classification_metadata
        assert "methodology" in classification_metadata
        assert "reference_system" in classification_metadata

        # Check all 13 classes are defined
        class_definitions = classification_metadata["class_definitions"]
        assert len(class_definitions) == 13
        assert all(str(i) in class_definitions for i in range(1, 14))

        # Check specific class descriptions
        assert "Urban areas" in class_definitions["1"]
        assert "Agricultural" in class_definitions["2"]
        assert "Forest" in class_definitions["4"]
        assert "Water bodies" in class_definitions["8"]

    def test_get_land_cover_class_description(self, conversion_options):
        """Test land cover class description retrieval."""
        converter = S2GLCConverter(conversion_options)

        # Test known class descriptions
        desc_1 = converter._get_land_cover_class_description("1")
        assert "Artificial surfaces" in desc_1
        assert "Urban areas" in desc_1

        desc_4 = converter._get_land_cover_class_description("4")
        assert "Forest areas" in desc_4

        desc_8 = converter._get_land_cover_class_description("8")
        assert "Water bodies" in desc_8

    def test_generate_s2glc_quality_metadata(self, conversion_options):
        """Test S2GLC quality metadata generation."""
        converter = S2GLCConverter(conversion_options)

        # Test Europe metadata
        metadata_europe = S2GLCMetadata(
            geographic_scope=S2GLCGeographicScope.EUROPE,
            temporal_period=S2GLCTemporalPeriod.YEAR_2017,
            product_type=S2GLCProductType.S2GLC_LC,
            processing_level=S2GLCProcessingLevel.LEVEL3,
            spatial_resolution=S2GLCResolution.RES_10M,
            coordinate_system=S2GLCCoordinateSystem.EPSG_3035,
            data_format=S2GLCDataFormat.GEOTIFF,
            version="1.0",
        )

        quality_metadata = converter._generate_s2glc_quality_metadata(metadata_europe)

        assert "processing_level" in quality_metadata
        assert "data_source" in quality_metadata
        assert "spatial_resolution" in quality_metadata
        assert "temporal_coverage" in quality_metadata
        assert "geographic_scope" in quality_metadata
        assert "format_compliance" in quality_metadata
        assert "expected_accuracy" in quality_metadata

        # Check Europe-specific accuracy
        assert "85%" in quality_metadata["expected_accuracy"]

        # Test Poland metadata
        metadata_poland = S2GLCMetadata(
            geographic_scope=S2GLCGeographicScope.POLAND,
            temporal_period=S2GLCTemporalPeriod.PERIOD_2019_2021,
            product_type=S2GLCProductType.S2GLC_LC,
            processing_level=S2GLCProcessingLevel.LEVEL3,
            spatial_resolution=S2GLCResolution.RES_10M,
            coordinate_system=S2GLCCoordinateSystem.EPSG_2180,
            data_format=S2GLCDataFormat.GEOTIFF,
            version="1.0",
        )

        quality_metadata_poland = converter._generate_s2glc_quality_metadata(
            metadata_poland
        )

        # Check Poland-specific accuracy
        assert "90%" in quality_metadata_poland["expected_accuracy"]

        # Check format compliance
        format_compliance = quality_metadata["format_compliance"]
        assert format_compliance["cog_compliant"] is True
        assert format_compliance["tiled"] is True
        assert format_compliance["overviews"] is True
        assert format_compliance["categorical_data_preserved"] is True
        assert format_compliance["resampling_method"] == "nearest_neighbor"
