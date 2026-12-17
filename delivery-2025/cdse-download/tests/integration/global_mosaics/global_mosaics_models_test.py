"""Test GLOBAL-MOSAICS data models integration."""

from datetime import datetime

from cdse_download.models.global_mosaics import GlobalMosaicsBand
from cdse_download.models.global_mosaics import GlobalMosaicsCollection
from cdse_download.models.global_mosaics import GlobalMosaicsCoordinateSystem
from cdse_download.models.global_mosaics import GlobalMosaicsDataFormat
from cdse_download.models.global_mosaics import GlobalMosaicsMetadata
from cdse_download.models.global_mosaics import GlobalMosaicsMission
from cdse_download.models.global_mosaics import GlobalMosaicsMosaicType
from cdse_download.models.global_mosaics import GlobalMosaicsProcessingLevel
from cdse_download.models.global_mosaics import GlobalMosaicsProduct
from cdse_download.models.global_mosaics import GlobalMosaicsProductType
from cdse_download.models.global_mosaics import GlobalMosaicsResolution
from cdse_download.models.global_mosaics import GlobalMosaicsTemporalFrequency


class TestGlobalMosaicsModelsIntegration:
    """Test GLOBAL-MOSAICS data models integration."""

    def test_global_mosaics_search_parameters_creation(self):
        """Test creation and conversion of GLOBAL-MOSAICS search parameters."""
        from cdse_download.models.global_mosaics import create_sentinel_1_monthly_search
        from cdse_download.models.global_mosaics import (
            create_sentinel_2_quarterly_search,
        )
        from cdse_download.models.global_mosaics import (
            create_backscatter_mosaics_search,
        )
        from cdse_download.models.global_mosaics import create_cloudless_mosaics_search

        # Test Sentinel-1 monthly search parameters
        s1_params = create_sentinel_1_monthly_search(
            mosaic_types=[GlobalMosaicsMosaicType.IW],
            bands=[GlobalMosaicsBand.VV, GlobalMosaicsBand.VH],
        )

        assert s1_params.missions == [GlobalMosaicsMission.SENTINEL_1]
        assert s1_params.temporal_frequencies == [
            GlobalMosaicsTemporalFrequency.MONTHLY
        ]
        assert GlobalMosaicsMosaicType.IW in s1_params.mosaic_types
        assert GlobalMosaicsBand.VV in s1_params.bands

        # Test Sentinel-2 quarterly search parameters
        s2_params = create_sentinel_2_quarterly_search(
            bands=[GlobalMosaicsBand.B02, GlobalMosaicsBand.B03, GlobalMosaicsBand.B04],
        )

        assert s2_params.missions == [GlobalMosaicsMission.SENTINEL_2]
        assert s2_params.temporal_frequencies == [
            GlobalMosaicsTemporalFrequency.QUARTERLY
        ]
        assert GlobalMosaicsMosaicType.CLOUDLESS in s2_params.mosaic_types
        assert GlobalMosaicsBand.B02 in s2_params.bands

        # Test backscatter search parameters
        backscatter_params = create_backscatter_mosaics_search(
            bands=[GlobalMosaicsBand.VV, GlobalMosaicsBand.VH],
        )

        assert backscatter_params.missions == [GlobalMosaicsMission.SENTINEL_1]
        assert (
            GlobalMosaicsProductType.BACKSCATTER_MOSAICS
            in backscatter_params.product_types
        )

        # Test cloudless search parameters
        cloudless_params = create_cloudless_mosaics_search(
            bands=[GlobalMosaicsBand.B04, GlobalMosaicsBand.B08],
        )

        assert cloudless_params.missions == [GlobalMosaicsMission.SENTINEL_2]
        assert (
            GlobalMosaicsProductType.CLOUDLESS_MOSAICS in cloudless_params.product_types
        )

    def test_global_mosaics_product_model_functionality(self):
        """Test GLOBAL-MOSAICS product model functionality."""
        # Create GLOBAL-MOSAICS metadata
        metadata = GlobalMosaicsMetadata(
            mission=GlobalMosaicsMission.SENTINEL_2,
            temporal_frequency=GlobalMosaicsTemporalFrequency.QUARTERLY,
            product_type=GlobalMosaicsProductType.S2_CLOUDLESS,
            processing_level=GlobalMosaicsProcessingLevel.LEVEL3,
            mosaic_type=GlobalMosaicsMosaicType.CLOUDLESS,
            spatial_resolution=GlobalMosaicsResolution.RES_10M,
            coordinate_system=GlobalMosaicsCoordinateSystem.EPSG_4326,
            data_format=GlobalMosaicsDataFormat.COG,
            version="v1.0",
            bands=[
                GlobalMosaicsBand.B02,
                GlobalMosaicsBand.B03,
                GlobalMosaicsBand.B04,
                GlobalMosaicsBand.B08,
            ],
            observation_count=1500000,
        )

        # Create GLOBAL-MOSAICS product
        product = GlobalMosaicsProduct(
            id="Sentinel-2_mosaic_2023_Q3_global_v1.0",
            collection="sentinel-2-global-mosaics",
            title="Sentinel-2 Q3 2023 Global Cloudless Mosaic",
            description="Test GLOBAL-MOSAICS product",
            geometry={"type": "Polygon", "coordinates": []},
            properties={},
            assets={},
            download_url="https://example.com/mosaic_test.tif",
            file_size=15678901234,
            checksum="test_checksum",
            processing_level="LEVEL3",
            platform="SENTINEL-2",
            instrument="MSI",
            product_type="S2_CLOUDLESS",
            sensing_time=datetime(2023, 9, 15),
            global_mosaics_metadata=metadata,
        )

        # Test product methods
        assert product.is_sentinel_2_product() is True
        assert product.is_sentinel_1_product() is False
        assert product.is_quarterly_mosaic() is True
        assert product.is_monthly_mosaic() is False
        assert product.is_cloudless_product() is True
        assert product.is_backscatter_product() is False
        assert product.get_bands_count() == 4
        assert product.has_band(GlobalMosaicsBand.B04) is True
        assert product.has_band(GlobalMosaicsBand.VV) is False

        # Test native resolution
        assert product.get_native_resolution_meters() == 10

        # Test dataset identifier
        identifier = product.get_dataset_identifier()
        assert "sentinel-2" in identifier
        assert "S2_CLOUDLESS" in identifier
        assert "quarterly" in identifier
        assert "10m" in identifier

    def test_global_mosaics_collection_model_functionality(self):
        """Test GLOBAL-MOSAICS collection model functionality."""
        # Create GLOBAL-MOSAICS collection
        collection = GlobalMosaicsCollection(
            id="sentinel-2-quarterly-mosaics",
            title="Sentinel-2 Quarterly Cloudless Mosaics",
            description="Quarterly cloudless optical mosaics from Sentinel-2",
            mission=GlobalMosaicsMission.SENTINEL_2,
            temporal_frequency=GlobalMosaicsTemporalFrequency.QUARTERLY,
            product_types=[GlobalMosaicsProductType.S2_CLOUDLESS],
            available_resolutions=[GlobalMosaicsResolution.RES_10M],
            available_bands=[
                GlobalMosaicsBand.B02,
                GlobalMosaicsBand.B03,
                GlobalMosaicsBand.B04,
                GlobalMosaicsBand.B08,
            ],
            available_mosaic_types=[GlobalMosaicsMosaicType.CLOUDLESS],
            item_count=4,
            total_size_gb=500.0,
            update_frequency="quarterly",
        )

        # Test collection methods
        assert collection.get_product_types_list() == ["S2_CLOUDLESS"]
        assert collection.get_resolutions_list() == ["10m"]

        bands = collection.get_bands_list()
        assert "B02" in bands
        assert "B03" in bands
        assert "B04" in bands
        assert "B08" in bands

        mosaic_types = collection.get_mosaic_types_list()
        assert "cloudless" in mosaic_types

        # Test band descriptions
        descriptions = collection.get_bands_description()
        assert "Blue band" in descriptions["B02"]
        assert "Green band" in descriptions["B03"]
        assert "Red band" in descriptions["B04"]
        assert "Near Infrared" in descriptions["B08"]

        # Test dictionary conversion
        collection_dict = collection.to_dict()
        assert collection_dict["id"] == "sentinel-2-quarterly-mosaics"
        assert collection_dict["mission"] == "sentinel-2"
        assert collection_dict["temporal_frequency"] == "quarterly"
        assert collection_dict["total_size_gb"] == 500.0
