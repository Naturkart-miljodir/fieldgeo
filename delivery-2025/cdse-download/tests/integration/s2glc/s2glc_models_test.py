"""Test S2GLC data models integration."""

from datetime import datetime

import pytest

from cdse_download.models.s2glc import (
    S2GLCGeographicScope,
    S2GLCLandCoverClass,
    S2GLCTemporalPeriod,
    S2GLCProductType,
    S2GLCProcessingLevel,
    S2GLCResolution,
    S2GLCCoordinateSystem,
    S2GLCDataFormat,
    S2GLCMetadata,
    S2GLCProduct,
    S2GLCCollection,
    create_s2glc_europe_search,
    create_s2glc_poland_search,
    create_s2glc_classification_search,
)


class TestS2GLCModelsIntegration:
    """Test S2GLC data models integration."""

    def test_s2glc_search_parameters_creation(self):
        """Test creation and conversion of S2GLC search parameters."""
        # Test Europe search parameters
        europe_params = create_s2glc_europe_search(
            temporal_period=S2GLCTemporalPeriod.YEAR_2017,
            land_cover_classes=[
                S2GLCLandCoverClass.FOREST_AREAS,
                S2GLCLandCoverClass.WATER_BODIES,
            ],
        )

        assert europe_params.geographic_scopes == [S2GLCGeographicScope.EUROPE]
        assert europe_params.temporal_periods == [S2GLCTemporalPeriod.YEAR_2017]
        assert S2GLCLandCoverClass.FOREST_AREAS in europe_params.land_cover_classes
        assert S2GLCLandCoverClass.WATER_BODIES in europe_params.land_cover_classes

        # Test Poland search parameters
        poland_params = create_s2glc_poland_search(
            land_cover_classes=[S2GLCLandCoverClass.AGRICULTURAL_AREAS],
        )

        assert poland_params.geographic_scopes == [S2GLCGeographicScope.POLAND]
        assert poland_params.temporal_periods == [S2GLCTemporalPeriod.PERIOD_2019_2021]
        assert (
            S2GLCLandCoverClass.AGRICULTURAL_AREAS in poland_params.land_cover_classes
        )

        # Test classification search parameters
        classification_params = create_s2glc_classification_search(
            land_cover_classes=[
                S2GLCLandCoverClass.ARTIFICIAL_SURFACES,
                S2GLCLandCoverClass.FOREST_AREAS,
            ],
            geographic_scope=S2GLCGeographicScope.EUROPE,
        )

        assert (
            S2GLCLandCoverClass.ARTIFICIAL_SURFACES
            in classification_params.land_cover_classes
        )
        assert (
            S2GLCLandCoverClass.FOREST_AREAS in classification_params.land_cover_classes
        )
        assert classification_params.geographic_scopes == [S2GLCGeographicScope.EUROPE]

    def test_s2glc_product_model_functionality(self):
        """Test S2GLC product model functionality."""
        # Create S2GLC metadata
        metadata = S2GLCMetadata(
            geographic_scope=S2GLCGeographicScope.EUROPE,
            temporal_period=S2GLCTemporalPeriod.YEAR_2017,
            product_type=S2GLCProductType.S2GLC_LC,
            processing_level=S2GLCProcessingLevel.LEVEL3,
            spatial_resolution=S2GLCResolution.RES_10M,
            coordinate_system=S2GLCCoordinateSystem.EPSG_3035,
            data_format=S2GLCDataFormat.GEOTIFF,
            version="v1.0.0",
            land_cover_classes=[
                S2GLCLandCoverClass.ARTIFICIAL_SURFACES,
                S2GLCLandCoverClass.FOREST_AREAS,
                S2GLCLandCoverClass.WATER_BODIES,
            ],
            classification_accuracy=0.85,
        )

        # Create S2GLC product
        product = S2GLCProduct(
            id="S2GLC_LC_EUROPE_10m_2017_v1.0.0",
            collection="S2GLC",
            title="S2GLC Europe Land Cover 10m 2017",
            description="Test S2GLC product",
            geometry={"type": "Polygon", "coordinates": []},
            properties={},
            assets={},
            download_url="https://example.com/s2glc_test.tif",
            file_size=1234567890,
            checksum="test_checksum",
            processing_level="LEVEL3",
            platform="SENTINEL-2",
            instrument="MSI",
            product_type="S2GLC_LC",
            sensing_time=datetime(2017, 7, 1),
            s2glc_metadata=metadata,
        )

        # Test product methods
        assert product.is_europe_coverage() is True
        assert product.is_poland_coverage() is False
        assert product.get_land_cover_classes_count() == 3
        assert product.has_land_cover_class(S2GLCLandCoverClass.FOREST_AREAS) is True
        assert (
            product.has_land_cover_class(S2GLCLandCoverClass.AGRICULTURAL_AREAS)
            is False
        )

        # Test temporal year range
        year_range = product.get_temporal_year_range()
        assert year_range == (2017, 2017)

        # Test dataset identifier
        identifier = product.get_dataset_identifier()
        assert "S2GLC_LC" in identifier
        assert "europe" in identifier
        assert "2017" in identifier
        assert "10m" in identifier

    def test_s2glc_collection_model_functionality(self):
        """Test S2GLC collection model functionality."""
        # Create S2GLC collection
        collection = S2GLCCollection(
            id="s2glc-europe-2017",
            title="S2GLC Europe 2017",
            description="S2GLC European coverage for 2017",
            geographic_scope=S2GLCGeographicScope.EUROPE,
            temporal_period=S2GLCTemporalPeriod.YEAR_2017,
            product_types=[S2GLCProductType.S2GLC_LC],
            available_resolutions=[S2GLCResolution.RES_10M],
            available_land_cover_classes=[
                S2GLCLandCoverClass.ARTIFICIAL_SURFACES,
                S2GLCLandCoverClass.AGRICULTURAL_AREAS,
                S2GLCLandCoverClass.FOREST_AREAS,
                S2GLCLandCoverClass.WATER_BODIES,
            ],
            item_count=1,
            total_area_km2=10000000.0,
            classification_accuracy=0.85,
        )

        # Test collection methods
        assert collection.get_product_types_list() == ["S2GLC_LC"]
        assert collection.get_resolutions_list() == ["10m"]

        land_cover_classes = collection.get_land_cover_classes_list()
        assert "1" in land_cover_classes  # Artificial surfaces
        assert "2" in land_cover_classes  # Agricultural areas
        assert "4" in land_cover_classes  # Forest areas
        assert "8" in land_cover_classes  # Water bodies

        # Test land cover class descriptions
        descriptions = collection.get_land_cover_classes_descriptions()
        assert "Artificial surfaces" in descriptions["1"]
        assert "Agricultural areas" in descriptions["2"]
        assert "Forest areas" in descriptions["4"]
        assert "Water bodies" in descriptions["8"]

        # Test dictionary conversion
        collection_dict = collection.to_dict()
        assert collection_dict["id"] == "s2glc-europe-2017"
        assert collection_dict["geographic_scope"] == "europe"
        assert collection_dict["temporal_period"] == "2017"
        assert collection_dict["classification_accuracy"] == 0.85
