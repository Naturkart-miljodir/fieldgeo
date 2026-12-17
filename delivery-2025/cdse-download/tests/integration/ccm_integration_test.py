"""Integration tests for CCM (Copernicus Contributing Missions) collection handlers.

This module contains integration tests that verify CCM handlers work correctly
with actual CDSE API endpoints (when available) or mock responses that simulate
real API behavior for Contributing Missions data products.
"""

from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from cdse_download.collections.ccm import CCMHandler
from cdse_download.collections.ccm import SARSeaIceHandler
from cdse_download.collections.ccm import UrbanAtlasHandler
from cdse_download.collections.ccm import VHRHandler
from cdse_download.collections.translator import get_translator
from cdse_download.collections.translator import translate_collection
from cdse_download.models.ccm import CCMDataCategory
from cdse_download.models.ccm import CCMMetadata
from cdse_download.models.ccm import CCMPlatform
from cdse_download.models.ccm import CCMProductType
from cdse_download.models.ccm import CCMSearchParams
from cdse_download.models.ccm import SARSeaIceProduct
from cdse_download.models.ccm import UrbanAtlasProduct
from cdse_download.models.ccm import VHRImageProduct
from cdse_download.models.stac import STACAsset
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent


class TestCCMHandlerIntegration:
    """Integration tests for CCM handler."""

    @pytest.fixture
    def ccm_handler(self):
        """Create CCM handler for testing."""
        return CCMHandler(collection_id="VHR_IMAGE_2024", use_stac=True)

    @pytest.fixture
    def vhr_handler(self):
        """Create VHR handler for testing."""
        return VHRHandler(year=2024, use_stac=True)

    @pytest.fixture
    def urban_atlas_handler(self):
        """Create Urban Atlas handler for testing."""
        return UrbanAtlasHandler(year=2012, use_stac=True)

    @pytest.fixture
    def sar_sea_ice_handler(self):
        """Create SAR Sea Ice handler for testing."""
        return SARSeaIceHandler(use_stac=True)

    @pytest.fixture
    def mock_ccm_stac_response(self):
        """Mock STAC response for CCM VHR products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="VHR_IMAGE_2024_T32UPU_20240615_RGB",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [10.0, 59.0],
                                [11.0, 59.0],
                                [11.0, 60.0],
                                [10.0, 60.0],
                                [10.0, 59.0],
                            ]
                        ],
                    },
                    bbox=[10.0, 59.0, 11.0, 60.0],
                    properties={
                        "datetime": "2024-06-15T10:30:00Z",
                        "platform": "WORLDVIEW-3",
                        "instruments": ["WV110"],
                        "product_type": "VHR_IMAGE",
                        "processing:level": "L2A",
                        "eo:cloud_cover": 5.2,
                        "gsd": 2.0,
                        "proj:epsg": 32632,
                        "ccm:coverage_type": "european",
                        "ccm:spatial_resolution": 2.0,
                    },
                    assets={
                        "data": STACAsset(
                            href="https://zipper.dataspace.copernicus.eu/odata/v1/Products(12345678-1234-1234-1234-123456789012)/$value",
                            type="application/zip",
                            title="Product Download",
                            file_size=2500000000,
                        ),
                        "thumbnail": STACAsset(
                            href="https://example.com/thumbnail.jpg",
                            type="image/jpeg",
                            title="Thumbnail",
                        ),
                    },
                    collection="VHR_IMAGE_2024",
                )
            ],
        )

    @pytest.fixture
    def mock_sar_sea_ice_stac_response(self):
        """Mock STAC response for SAR Sea Ice products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="SAR_SEA_ICE_ARCTIC_20240315_RADARSAT2",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [-120.0, 70.0],
                                [-110.0, 70.0],
                                [-110.0, 75.0],
                                [-120.0, 75.0],
                                [-120.0, 70.0],
                            ]
                        ],
                    },
                    bbox=[-120.0, 70.0, -110.0, 75.0],
                    properties={
                        "datetime": "2024-03-15T12:00:00Z",
                        "platform": "RADARSAT-2",
                        "instruments": ["SAR-C"],
                        "product_type": "SAR_SEA_ICE",
                        "processing:level": "L2",
                        "sar:frequency_band": "C",
                        "sar:polarizations": ["HH", "HV"],
                        "ccm:monitoring_region": "Arctic",
                        "ccm:ice_concentration": 85.5,
                    },
                    assets={
                        "data": STACAsset(
                            href="https://zipper.dataspace.copernicus.eu/odata/v1/Products(87654321-4321-4321-4321-210987654321)/$value",
                            type="application/zip",
                            title="Product Download",
                            file_size=1500000000,
                        ),
                    },
                    collection="SAR_SEA_ICE",
                )
            ],
        )

    @pytest.fixture
    def oslo_bbox(self):
        """Bounding box around Oslo, Norway."""
        return BoundingBox(
            west=10.0,
            south=59.5,
            east=11.0,
            north=60.5,
        )

    @pytest.fixture
    def temporal_extent_2024(self):
        """Temporal extent for 2024."""
        return TemporalExtent(
            start=datetime(2024, 1, 1),
            end=datetime(2024, 12, 31),
        )

    def test_ccm_collection_translation(self):
        """Test CCM collection name translation."""
        translator = get_translator()

        # Test VHR collections
        assert translate_collection("vhr-image-2024") == "VHR_IMAGE_2024"
        assert translate_collection("ccm-vhr-2021") == "VHR_IMAGE_2021"
        assert translate_collection("very-high-resolution") == "VHR_IMAGE_2024"

        # Test Urban Atlas collections
        assert translate_collection("urban-atlas-2012") == "VHR1-2_Urban_Atlas_2012"
        assert translate_collection("urban-atlas-2006") == "DAP_MG2b_01"

        # Test SAR Sea Ice collections
        assert translate_collection("sar-sea-ice") == "SAR_SEA_ICE"
        assert translate_collection("arctic-sea-ice") == "SAR_SEA_ICE"

        # Test generic CCM
        assert translate_collection("ccm") == "VHR_IMAGE_2024"
        assert translate_collection("contributing-missions") == "VHR_IMAGE_2024"

    def test_ccm_handler_properties(self, ccm_handler):
        """Test CCM handler basic properties."""
        assert ccm_handler.collection_id == "VHR_IMAGE_2024"
        assert "VHR_IMAGE" in ccm_handler.supported_product_types
        assert "MULTISPECTRAL" in ccm_handler.supported_product_types
        assert "L2A" in ccm_handler.supported_processing_levels
        assert "WORLDVIEW-2" in ccm_handler.platform_names
        assert "WV110" in ccm_handler.instrument_names

    def test_vhr_handler_properties(self, vhr_handler):
        """Test VHR handler specific properties."""
        assert vhr_handler.collection_id == "VHR_IMAGE_2024"
        assert "VHR_IMAGE" in vhr_handler.supported_product_types
        assert "RGB" in vhr_handler.supported_product_types
        assert "PAN" in vhr_handler.supported_product_types

    def test_urban_atlas_handler_properties(self, urban_atlas_handler):
        """Test Urban Atlas handler specific properties."""
        assert urban_atlas_handler.collection_id == "VHR1-2_Urban_Atlas_2012"
        assert "URBAN_ATLAS" in urban_atlas_handler.supported_product_types
        assert "VHR_IMAGE" in urban_atlas_handler.supported_product_types

    def test_sar_sea_ice_handler_properties(self, sar_sea_ice_handler):
        """Test SAR Sea Ice handler specific properties."""
        assert sar_sea_ice_handler.collection_id == "SAR_SEA_ICE"
        assert "SAR" in sar_sea_ice_handler.supported_product_types
        assert "SEA_ICE" in sar_sea_ice_handler.supported_product_types
        assert "RADARSAT-2" in sar_sea_ice_handler.platform_names
        assert "SAR-C" in sar_sea_ice_handler.instrument_names

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_ccm_search_products_stac(
        self,
        mock_search,
        ccm_handler,
        oslo_bbox,
        temporal_extent_2024,
        mock_ccm_stac_response,
    ):
        """Test CCM product search using STAC API."""
        mock_search.return_value = mock_ccm_stac_response

        products = await ccm_handler.search_products(
            bbox=oslo_bbox,
            temporal_extent=temporal_extent_2024,
            product_types=["VHR_IMAGE"],
            cloud_cover=(0, 10),
            limit=10,
        )

        assert len(products) == 1
        assert products[0].id == "VHR_IMAGE_2024_T32UPU_20240615_RGB"
        assert products[0].collection == "VHR_IMAGE_2024"
        assert products[0].platform == "WORLDVIEW-3"

        # Verify search was called with correct parameters
        mock_search.assert_called_once()
        call_args = mock_search.call_args[0][0]
        assert call_args.collections == ["VHR_IMAGE_2024"]
        assert call_args.bbox == [10.0, 59.5, 11.0, 60.5]

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_sar_sea_ice_search(
        self,
        mock_search,
        sar_sea_ice_handler,
        mock_sar_sea_ice_stac_response,
    ):
        """Test SAR Sea Ice product search."""
        mock_search.return_value = mock_sar_sea_ice_stac_response

        # Arctic region bounding box
        arctic_bbox = BoundingBox(west=-120.0, south=70.0, east=-110.0, north=75.0)

        products = await sar_sea_ice_handler.search_products(
            bbox=arctic_bbox,
            product_types=["SAR"],
            platforms=["RADARSAT-2"],
            monitoring_region="Arctic",
            limit=5,
        )

        assert len(products) == 1
        assert products[0].id == "SAR_SEA_ICE_ARCTIC_20240315_RADARSAT2"
        assert products[0].platform == "RADARSAT-2"

    def test_ccm_search_params(self, oslo_bbox, temporal_extent_2024):
        """Test CCM search parameters conversion."""
        search_params = CCMSearchParams(
            collection_id="VHR_IMAGE_2024",
            bbox=oslo_bbox,
            temporal_extent=temporal_extent_2024,
            data_category=CCMDataCategory.VHR_OPTICAL,
            product_types=[CCMProductType.VHR_IMAGE],
            platforms=[CCMPlatform.WORLDVIEW_3],
            max_cloud_cover=15.0,
            min_spatial_resolution=1.0,
            max_spatial_resolution=5.0,
            limit=20,
        )

        kwargs = search_params.to_search_kwargs()

        assert kwargs["bbox"] == oslo_bbox
        assert kwargs["temporal_extent"] == temporal_extent_2024
        assert kwargs["product_types"] == ["vhr_image"]
        assert kwargs["platforms"] == ["WORLDVIEW-3"]
        assert kwargs["cloud_cover"] == (0.0, 15.0)
        assert kwargs["resolution"] == 5.0
        assert kwargs["limit"] == 20

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.get_collection")
    @pytest.mark.asyncio
    async def test_ccm_get_collection_metadata(self, mock_get_collection, ccm_handler):
        """Test getting CCM collection metadata."""
        mock_collection = Mock()
        mock_collection.id = "VHR_IMAGE_2024"
        mock_collection.title = "VHR Europe 2024"
        mock_collection.description = "Very High Resolution imagery of Europe for 2024"
        mock_collection.license = "proprietary"
        mock_collection.providers = []
        mock_collection.summaries = {}
        mock_collection.item_count = 1000
        mock_collection.extent = Mock()
        mock_collection.extent.to_dict = Mock(return_value={})

        mock_get_collection.return_value = mock_collection

        metadata = await ccm_handler.get_collection_metadata()

        assert metadata["id"] == "VHR_IMAGE_2024"
        assert metadata["title"] == "VHR Europe 2024"
        assert "Very High Resolution" in metadata["description"]
        assert metadata["item_count"] == 1000

    def test_vhr_image_product_creation(self):
        """Test VHR image product creation."""
        from cdse_download.models.ccm import CCMCoverageType
        from cdse_download.models.ccm import CCMInstrument
        from cdse_download.models.ccm import CCMProcessingLevel

        ccm_metadata = CCMMetadata(
            data_category=CCMDataCategory.VHR_OPTICAL,
            coverage_type=CCMCoverageType.EUROPEAN,
            product_type=CCMProductType.VHR_IMAGE,
            processing_level=CCMProcessingLevel.L2A,
            platform=CCMPlatform.WORLDVIEW_3,
            instrument=CCMInstrument.WV110,
            spatial_resolution=2.0,
        )

        product = VHRImageProduct(
            id="test_vhr_product",
            collection="VHR_IMAGE_2024",
            title="Test VHR Product",
            description="Test VHR image product",
            geometry={},
            properties={},
            assets={},
            download_url="",
            file_size=0,
            checksum=None,
            processing_level="L2A",
            platform="WORLDVIEW-3",
            instrument="WV110",
            product_type="VHR_IMAGE",
            sensing_time=datetime.now(),
            ccm_metadata=ccm_metadata,
            spatial_resolution=2.0,
            cloud_cover_percentage=5.0,
        )

        assert product.id == "test_vhr_product"
        assert product.spatial_resolution == 2.0
        assert product.cloud_cover_percentage == 5.0
        assert product.ccm_metadata is not None

    def test_sar_sea_ice_product_creation(self):
        """Test SAR Sea Ice product creation."""
        product = SARSeaIceProduct(
            id="test_sar_ice_product",
            collection="SAR_SEA_ICE",
            title="Test SAR Sea Ice Product",
            description="Test SAR sea ice monitoring product",
            geometry={},
            properties={},
            assets={},
            download_url="",
            file_size=0,
            checksum=None,
            processing_level="L2",
            platform="RADARSAT-2",
            instrument="SAR-C",
            product_type="SAR_SEA_ICE",
            sensing_time=datetime.now(),
            monitoring_region="Arctic",
            ice_concentration=75.5,
            sar_band="C",
            polarization="HH",
        )

        assert product.id == "test_sar_ice_product"
        assert product.monitoring_region == "Arctic"
        assert product.ice_concentration == 75.5
        assert product.sar_band == "C"

    def test_urban_atlas_product_creation(self):
        """Test Urban Atlas product creation."""
        product = UrbanAtlasProduct(
            id="test_urban_atlas_product",
            collection="VHR1-2_Urban_Atlas_2012",
            title="Test Urban Atlas Product",
            description="Test Urban Atlas city planning product",
            geometry={},
            properties={},
            assets={},
            download_url="",
            file_size=0,
            checksum=None,
            processing_level="L3",
            platform="WORLDVIEW-2",
            instrument="WV110",
            product_type="URBAN_ATLAS",
            sensing_time=datetime.now(),
            urban_zones_count=318,
            cities_covered=["Oslo", "Stockholm", "Copenhagen"],
            spatial_resolution=2.0,
        )

        assert product.id == "test_urban_atlas_product"
        assert product.urban_zones_count == 318
        assert "Oslo" in product.cities_covered
        assert product.spatial_resolution == 2.0


class TestCCMValidation:
    """Test CCM collection validation and edge cases."""

    def test_invalid_vhr_year(self):
        """Test invalid VHR year handling."""
        # This should work as it defaults to the available years
        handler = VHRHandler(year=2019)  # Not officially supported
        assert handler.collection_id == "VHR_IMAGE_2019"

    def test_invalid_urban_atlas_year(self):
        """Test invalid Urban Atlas year handling."""
        with pytest.raises(ValueError, match="Unsupported Urban Atlas year"):
            UrbanAtlasHandler(year=2020)

    def test_ccm_product_type_validation(self):
        """Test product type validation for CCM collections."""
        handler = CCMHandler(collection_id="VHR_IMAGE_2024")

        # Valid product types
        assert handler.validate_product_type("VHR_IMAGE")
        assert handler.validate_product_type("RGB")
        assert handler.validate_product_type("MULTISPECTRAL")

        # Invalid product types
        assert not handler.validate_product_type("INVALID_TYPE")
        assert not handler.validate_product_type("SAR")  # Not valid for VHR

    def test_sar_sea_ice_platform_validation(self):
        """Test platform validation for SAR Sea Ice collection."""
        handler = SARSeaIceHandler()

        # Valid platforms
        assert handler.validate_platform("RADARSAT-2")
        assert handler.validate_platform("COSMO-SKYMED-1")
        assert handler.validate_platform("TERRASAR-X")

        # Invalid platforms
        assert not handler.validate_platform("SENTINEL-2A")  # Optical, not SAR
        assert not handler.validate_platform("INVALID_PLATFORM")
