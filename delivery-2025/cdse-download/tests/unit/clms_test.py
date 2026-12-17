"""Tests for CLMS-specific data models and functionality."""

import pytest
from datetime import datetime

from cdse_download.models import (
    BoundingBox,
    CLMSCollection,
    CLMSCoverageType,
    CLMSDataCategory,
    CLMSFrequency,
    CLMSMetadata,
    CLMSProduct,
    CLMSProductType,
    CLMSResolution,
    CLMSSearchParameters,
    TemporalExtent,
    create_clms_filter,
    create_clms_land_cover_query,
    create_clms_land_cover_search,
    create_clms_snow_ice_search,
    create_clms_vegetation_search,
)


class TestCLMSMetadata:
    """Tests for CLMSMetadata class."""

    def test_clms_metadata_creation(self):
        """Test creating CLMS metadata."""
        metadata = CLMSMetadata(
            data_category=CLMSDataCategory.LAND_COVER_LAND_USE,
            coverage_type=CLMSCoverageType.GLOBAL,
            product_type=CLMSProductType.CORINE_LAND_COVER,
            spatial_resolution=CLMSResolution.RES_100M,
            frequency=CLMSFrequency.YEARLY,
            version="v1",
            keywords=["land cover", "corine"],
        )

        assert metadata.data_category == CLMSDataCategory.LAND_COVER_LAND_USE
        assert metadata.coverage_type == CLMSCoverageType.GLOBAL
        assert metadata.product_type == CLMSProductType.CORINE_LAND_COVER
        assert metadata.spatial_resolution == CLMSResolution.RES_100M
        assert metadata.frequency == CLMSFrequency.YEARLY
        assert metadata.version == "v1"
        assert metadata.keywords == ["land cover", "corine"]

    def test_clms_metadata_to_dict(self):
        """Test converting CLMS metadata to dictionary."""
        metadata = CLMSMetadata(
            data_category=CLMSDataCategory.BIO_GEOPHYSICAL,
            coverage_type=CLMSCoverageType.PAN_EUROPEAN,
            product_type=CLMSProductType.VEGETATION_INDICES,
            spatial_resolution=CLMSResolution.RES_300M,
            frequency=CLMSFrequency.MONTHLY,
            version="v2",
            s3_path="s3://clms-bucket/vegetation/",
            wms_endpoint="https://wms.example.com/vegetation",
            doi="10.1234/example.doi",
        )

        result = metadata.to_dict()

        assert result["data_category"] == "bio_geophysical"
        assert result["coverage_type"] == "pan_european"
        assert result["product_type"] == "vegetation_indices"
        assert result["spatial_resolution"] == "300m"
        assert result["frequency"] == "monthly"
        assert result["version"] == "v2"
        assert result["s3_path"] == "s3://clms-bucket/vegetation/"
        assert result["wms_endpoint"] == "https://wms.example.com/vegetation"
        assert result["doi"] == "10.1234/example.doi"


class TestCLMSProduct:
    """Tests for CLMSProduct class."""

    def test_clms_product_creation(self):
        """Test creating CLMS product."""
        metadata = CLMSMetadata(
            data_category=CLMSDataCategory.HIGH_RESOLUTION_SNOW_ICE,
            coverage_type=CLMSCoverageType.GLOBAL,
            product_type=CLMSProductType.FRACTIONAL_SNOW_COVER,
            spatial_resolution=CLMSResolution.RES_1KM,
            frequency=CLMSFrequency.DAILY,
            version="v1",
        )

        product = CLMSProduct(
            id="test-clms-product-1",
            collection="CLMS-FSC",
            title="Fractional Snow Cover",
            description="Daily fractional snow cover data",
            geometry={"type": "Polygon", "coordinates": []},
            properties={},
            assets={},
            download_url="https://example.com/download",
            file_size=1024,
            checksum="abc123",
            processing_level="L3",
            platform="MODIS",
            instrument="MODIS",
            product_type="FSC",
            sensing_time=datetime(2023, 1, 1),
            clms_metadata=metadata,
        )

        assert product.id == "test-clms-product-1"
        assert product.clms_metadata == metadata
        assert product.is_high_resolution_snow_ice() is True
        assert product.is_global_coverage() is True

    def test_get_dataset_identifier(self):
        """Test generating dataset identifier."""
        metadata = CLMSMetadata(
            data_category=CLMSDataCategory.LAND_COVER_LAND_USE,
            coverage_type=CLMSCoverageType.PAN_EUROPEAN,
            product_type=CLMSProductType.URBAN_ATLAS,
            spatial_resolution=CLMSResolution.RES_10M,
            frequency=CLMSFrequency.ON_DEMAND,
            version="v3",
        )

        product = CLMSProduct(
            id="test-product",
            collection="TEST",
            title="Test",
            description="Test",
            geometry={},
            properties={},
            assets={},
            download_url="",
            file_size=0,
            checksum="",
            processing_level="",
            platform="",
            instrument="",
            product_type="",
            sensing_time=datetime.now(),
            clms_metadata=metadata,
        )

        identifier = product.get_dataset_identifier()
        expected = "urban_atlas_pan_european_10m_on_demand_v3"
        assert identifier == expected


class TestCLMSSearchParameters:
    """Tests for CLMSSearchParameters class."""

    def test_clms_search_parameters_creation(self):
        """Test creating CLMS search parameters."""
        bbox = BoundingBox(west=0.0, south=40.0, east=10.0, north=50.0)
        temporal = TemporalExtent(
            start=datetime(2020, 1, 1), end=datetime(2023, 12, 31)
        )

        search_params = CLMSSearchParameters(
            data_categories=[CLMSDataCategory.LAND_COVER_LAND_USE],
            product_types=[CLMSProductType.CORINE_LAND_COVER],
            spatial_resolutions=[CLMSResolution.RES_100M],
            bbox=bbox,
            temporal_extent=temporal,
            has_doi=True,
        )

        assert search_params.data_categories == [CLMSDataCategory.LAND_COVER_LAND_USE]
        assert search_params.product_types == [CLMSProductType.CORINE_LAND_COVER]
        assert search_params.spatial_resolutions == [CLMSResolution.RES_100M]
        assert search_params.bbox == bbox
        assert search_params.temporal_extent == temporal
        assert search_params.has_doi is True

    def test_to_odata_filter_dict(self):
        """Test converting search parameters to OData filter dict."""
        search_params = CLMSSearchParameters(
            data_categories=[CLMSDataCategory.BIO_GEOPHYSICAL],
            product_types=[CLMSProductType.VEGETATION_INDICES],
            frequencies=[CLMSFrequency.MONTHLY],
            has_wms=True,
        )

        filter_dict = search_params.to_odata_filter_dict()

        assert filter_dict["data_category"] == ["bio_geophysical"]
        assert filter_dict["product_type"] == ["vegetation_indices"]
        assert filter_dict["frequency"] == ["monthly"]
        assert filter_dict["has_wms"] is True
        assert filter_dict["online"] is True


class TestCLMSCollection:
    """Tests for CLMSCollection class."""

    def test_clms_collection_creation(self):
        """Test creating CLMS collection."""
        spatial_extent = BoundingBox(west=-180, south=-90, east=180, north=90)
        temporal_extent = TemporalExtent(
            start=datetime(2015, 1, 1), end=datetime(2023, 12, 31)
        )

        collection = CLMSCollection(
            id="clms-land-cover",
            title="CLMS Land Cover Collection",
            description="Collection of CLMS land cover products",
            data_category=CLMSDataCategory.LAND_COVER_LAND_USE,
            coverage_type=CLMSCoverageType.GLOBAL,
            product_types=[
                CLMSProductType.CORINE_LAND_COVER,
                CLMSProductType.URBAN_ATLAS,
            ],
            spatial_extent=spatial_extent,
            temporal_extent=temporal_extent,
            available_resolutions=[CLMSResolution.RES_100M, CLMSResolution.RES_10M],
            keywords=["land cover", "urban", "corine"],
        )

        assert collection.id == "clms-land-cover"
        assert collection.data_category == CLMSDataCategory.LAND_COVER_LAND_USE
        assert len(collection.product_types) == 2
        assert CLMSProductType.CORINE_LAND_COVER in collection.product_types
        assert CLMSProductType.URBAN_ATLAS in collection.product_types

    def test_get_lists(self):
        """Test getting list representations."""
        collection = CLMSCollection(
            id="test",
            title="Test",
            description="Test",
            data_category=CLMSDataCategory.BIO_GEOPHYSICAL,
            coverage_type=CLMSCoverageType.LOCAL,
            product_types=[CLMSProductType.VEGETATION_INDICES],
            available_resolutions=[CLMSResolution.RES_300M],
            available_frequencies=[CLMSFrequency.MONTHLY, CLMSFrequency.YEARLY],
        )

        assert collection.get_product_types_list() == ["vegetation_indices"]
        assert collection.get_resolutions_list() == ["300m"]
        assert collection.get_frequencies_list() == ["monthly", "yearly"]


class TestCLMSConvenienceFunctions:
    """Tests for CLMS convenience functions."""

    def test_create_clms_land_cover_search(self):
        """Test creating land cover search parameters."""
        bbox = BoundingBox(west=0.0, south=40.0, east=10.0, north=50.0)
        temporal = TemporalExtent(
            start=datetime(2020, 1, 1), end=datetime(2023, 12, 31)
        )

        search_params = create_clms_land_cover_search(
            bbox=bbox, temporal_extent=temporal, resolution=CLMSResolution.RES_100M
        )

        assert search_params.data_categories == [CLMSDataCategory.LAND_COVER_LAND_USE]
        assert search_params.spatial_resolutions == [CLMSResolution.RES_100M]
        assert search_params.bbox == bbox
        assert search_params.temporal_extent == temporal

    def test_create_clms_vegetation_search(self):
        """Test creating vegetation search parameters."""
        search_params = create_clms_vegetation_search(frequency=CLMSFrequency.MONTHLY)

        assert search_params.data_categories == [CLMSDataCategory.BIO_GEOPHYSICAL]
        assert CLMSProductType.VEGETATION_INDICES in search_params.product_types
        assert CLMSProductType.PHENOLOGY in search_params.product_types
        assert search_params.frequencies == [CLMSFrequency.MONTHLY]

    def test_create_clms_snow_ice_search(self):
        """Test creating snow & ice search parameters."""
        search_params = create_clms_snow_ice_search(
            product_type=CLMSProductType.FRACTIONAL_SNOW_COVER
        )

        assert search_params.data_categories == [
            CLMSDataCategory.HIGH_RESOLUTION_SNOW_ICE
        ]
        assert search_params.product_types == [CLMSProductType.FRACTIONAL_SNOW_COVER]


class TestCLMSODataIntegration:
    """Tests for CLMS OData integration."""

    def test_create_clms_filter(self):
        """Test creating CLMS OData filter."""
        filter_obj = create_clms_filter(
            data_category="land_cover_land_use",
            product_type="corine_land_cover",
            spatial_resolution="100m",
            version="v1",
            online=True,
        )

        filter_str = str(filter_obj)
        assert "DataCategory eq 'land_cover_land_use'" in filter_str
        assert "ProductType eq 'corine_land_cover'" in filter_str
        assert "SpatialResolution eq '100m'" in filter_str
        assert "Version eq 'v1'" in filter_str
        assert "Online eq true" in filter_str

    def test_create_clms_land_cover_query(self):
        """Test creating CLMS land cover OData query."""
        bbox = BoundingBox(west=0.0, south=40.0, east=10.0, north=50.0)
        temporal = TemporalExtent(
            start=datetime(2020, 1, 1), end=datetime(2023, 12, 31)
        )

        query = create_clms_land_cover_query(
            bbox=bbox, temporal_extent=temporal, resolution="100m", top=10
        )

        assert query.filter is not None
        assert query.top == 10
        assert query.count is True
        filter_str = str(query.filter)
        assert "DataCategory eq 'land_cover_land_use'" in filter_str
        assert "SpatialResolution eq '100m'" in filter_str

    def test_create_clms_filter_with_temporal_and_spatial(self):
        """Test creating CLMS filter with temporal and spatial constraints."""
        bbox = BoundingBox(west=0.0, south=40.0, east=10.0, north=50.0)
        temporal = TemporalExtent(
            start=datetime(2020, 1, 1), end=datetime(2023, 12, 31)
        )

        filter_obj = create_clms_filter(
            data_category="bio_geophysical",
            temporal_extent=temporal,
            bbox=bbox,
            has_doi=True,
        )

        filter_str = str(filter_obj)
        assert "DataCategory eq 'bio_geophysical'" in filter_str
        assert "OriginDate ge 2020-01-01T00:00:00.000000Z" in filter_str
        assert "OriginDate le 2023-12-31T00:00:00.000000Z" in filter_str
        assert "geo.intersects(Footprint" in filter_str
        assert "DOI ne null" in filter_str
