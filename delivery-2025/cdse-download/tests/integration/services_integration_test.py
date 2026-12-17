"""Integration tests for Copernicus Services collection handlers.

This module contains integration tests that verify Services handlers work correctly
with actual CDSE API endpoints (when available) or mock responses that simulate
real API behavior for CEMS, CMEMS, and CAMS data products.
"""

from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from cdse_download.collections.services import CAMSHandler
from cdse_download.collections.services import CEMSHandler
from cdse_download.collections.services import CMEMSHandler
from cdse_download.collections.services import ServicesHandler
from cdse_download.collections.translator import translate_collection
from cdse_download.models.stac import STACAsset
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class TestServicesHandlerIntegration:
    """Integration tests for Services handlers."""

    @pytest.fixture
    def cems_handler(self):
        """Create CEMS handler for testing."""
        return CEMSHandler(use_stac=True)

    @pytest.fixture
    def cmems_handler(self):
        """Create CMEMS handler for testing."""
        return CMEMSHandler(use_stac=True)

    @pytest.fixture
    def cams_handler(self):
        """Create CAMS handler for testing."""
        return CAMSHandler(use_stac=True)

    @pytest.fixture
    def mock_cems_stac_response(self):
        """Mock STAC response for CEMS rapid mapping products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="CEMS_RAPID_MAPPING_FLOOD_20240615_EMSR999",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [10.0, 45.0],
                                [12.0, 45.0],
                                [12.0, 47.0],
                                [10.0, 47.0],
                                [10.0, 45.0],
                            ]
                        ],
                    },
                    bbox=[10.0, 45.0, 12.0, 47.0],
                    properties={
                        "datetime": "2024-06-15T08:00:00Z",
                        "platform": "SENTINEL-2A",
                        "instruments": ["MSI"],
                        "product_type": "RAPID_MAPPING",
                        "processing:level": "L3",
                        "cems:emergency_type": "flood",
                        "cems:activation_id": "EMSR999",
                        "cems:mapping_type": "delineation",
                    },
                    assets={
                        "data": STACAsset(
                            href="https://emergency.copernicus.eu/mapping/ems-product/EMSR999",
                            type="application/zip",
                            title="Emergency Mapping Product",
                        ),
                    },
                    collection="CEMS",
                )
            ],
        )

    @pytest.fixture
    def mock_cmems_stac_response(self):
        """Mock STAC response for CMEMS marine products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="CMEMS_GLOBAL_SST_L4_NRT_20240615",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [-180.0, -90.0],
                                [180.0, -90.0],
                                [180.0, 90.0],
                                [-180.0, 90.0],
                                [-180.0, -90.0],
                            ]
                        ],
                    },
                    bbox=[-180.0, -90.0, 180.0, 90.0],
                    properties={
                        "datetime": "2024-06-15T12:00:00Z",
                        "platform": "SENTINEL-3A",
                        "instruments": ["SLSTR"],
                        "product_type": "SST",
                        "processing:level": "L4",
                        "cmems:ocean_region": "global",
                        "cmems:data_mode": "NRT",
                        "cmems:product_type": "analysis",
                    },
                    assets={
                        "data": STACAsset(
                            href="https://marine.copernicus.eu/products/SST_GLO_L4_NRT",
                            type="application/netcdf",
                            title="Sea Surface Temperature",
                        ),
                    },
                    collection="CMEMS",
                )
            ],
        )

    @pytest.fixture
    def mock_cams_stac_response(self):
        """Mock STAC response for CAMS atmospheric products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="CAMS_GLOBAL_ATMOSPHERIC_COMPOSITION_20240615",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [-180.0, -90.0],
                                [180.0, -90.0],
                                [180.0, 90.0],
                                [-180.0, 90.0],
                                [-180.0, -90.0],
                            ]
                        ],
                    },
                    bbox=[-180.0, -90.0, 180.0, 90.0],
                    properties={
                        "datetime": "2024-06-15T00:00:00Z",
                        "platform": "SENTINEL-5P",
                        "instruments": ["TROPOMI"],
                        "product_type": "ATMOSPHERIC_COMPOSITION",
                        "processing:level": "L3",
                        "cams:forecast_type": "analysis",
                        "cams:species": "NO2",
                        "cams:vertical_level": "total_column",
                    },
                    assets={
                        "data": STACAsset(
                            href="https://atmosphere.copernicus.eu/data/cams-global-atmospheric-composition",
                            type="application/netcdf",
                            title="Atmospheric Composition",
                        ),
                    },
                    collection="CAMS",
                )
            ],
        )

    @pytest.fixture
    def italy_bbox(self):
        """Bounding box around Italy for emergency mapping."""
        return BoundingBox(
            west=6.0,
            south=36.0,
            east=19.0,
            north=47.5,
        )

    @pytest.fixture
    def temporal_extent_june_2024(self):
        """Temporal extent for June 2024."""
        return TemporalExtent(
            start=datetime(2024, 6, 1),
            end=datetime(2024, 6, 30),
        )

    def test_services_collection_translation(self):
        """Test Services collection name translation."""
        # Test CEMS collections
        assert translate_collection("cems") == "CEMS"
        assert translate_collection("emergency-management") == "CEMS"
        assert translate_collection("rapid-mapping") == "CEMS"
        assert translate_collection("flood-mapping") == "CEMS"

        # Test CMEMS collections
        assert translate_collection("cmems") == "CMEMS"
        assert translate_collection("marine-monitoring") == "CMEMS"
        assert translate_collection("ocean-monitoring") == "CMEMS"
        assert translate_collection("sea-surface-temperature") == "CMEMS"

        # Test CAMS collections
        assert translate_collection("cams") == "CAMS"
        assert translate_collection("atmosphere-monitoring") == "CAMS"
        assert translate_collection("air-quality") == "CAMS"
        assert translate_collection("greenhouse-gases") == "CAMS"

    def test_cems_handler_properties(self, cems_handler):
        """Test CEMS handler basic properties."""
        assert cems_handler.collection_id == "CEMS"
        assert "RAPID_MAPPING" in cems_handler.supported_product_types
        assert "FLOOD_MAPPING" in cems_handler.supported_product_types
        assert "FIRE_MAPPING" in cems_handler.supported_product_types
        assert "L3" in cems_handler.supported_processing_levels
        assert "SENTINEL-2A" in cems_handler.platform_names
        assert "MSI" in cems_handler.instrument_names

    def test_cmems_handler_properties(self, cmems_handler):
        """Test CMEMS handler basic properties."""
        assert cmems_handler.collection_id == "CMEMS"
        assert "OCEAN_PHYSICS" in cmems_handler.supported_product_types
        assert "SST" in cmems_handler.supported_product_types
        assert "CURRENTS" in cmems_handler.supported_product_types
        assert "L4" in cmems_handler.supported_processing_levels
        assert "SENTINEL-3A" in cmems_handler.platform_names
        assert "OLCI" in cmems_handler.instrument_names

    def test_cams_handler_properties(self, cams_handler):
        """Test CAMS handler basic properties."""
        assert cams_handler.collection_id == "CAMS"
        assert "ATMOSPHERIC_COMPOSITION" in cams_handler.supported_product_types
        assert "AIR_QUALITY" in cams_handler.supported_product_types
        assert "GREENHOUSE_GASES" in cams_handler.supported_product_types
        assert "FORECAST" in cams_handler.supported_processing_levels
        assert "SENTINEL-5P" in cams_handler.platform_names
        assert "TROPOMI" in cams_handler.instrument_names

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_cems_search_products_stac(
        self,
        mock_search,
        cems_handler,
        italy_bbox,
        temporal_extent_june_2024,
        mock_cems_stac_response,
    ):
        """Test CEMS emergency mapping search using STAC API."""
        mock_search.return_value = mock_cems_stac_response

        products = await cems_handler.search_products(
            bbox=italy_bbox,
            temporal_extent=temporal_extent_june_2024,
            product_types=["RAPID_MAPPING"],
            emergency_type="flood",
            limit=10,
        )

        assert len(products) == 1
        assert products[0].id == "CEMS_RAPID_MAPPING_FLOOD_20240615_EMSR999"
        assert products[0].collection == "CEMS"
        assert products[0].platform == "SENTINEL-2A"

        # Verify search was called with correct parameters
        mock_search.assert_called_once()
        call_args = mock_search.call_args[0][0]
        assert call_args.collections == ["CEMS"]
        assert call_args.bbox == [6.0, 36.0, 19.0, 47.5]

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_cmems_search_products_stac(
        self,
        mock_search,
        cmems_handler,
        temporal_extent_june_2024,
        mock_cmems_stac_response,
    ):
        """Test CMEMS marine data search using STAC API."""
        mock_search.return_value = mock_cmems_stac_response

        products = await cmems_handler.search_products(
            temporal_extent=temporal_extent_june_2024,
            product_types=["SST"],
            ocean_region="global",
            data_mode="NRT",
            limit=5,
        )

        assert len(products) == 1
        assert products[0].id == "CMEMS_GLOBAL_SST_L4_NRT_20240615"
        assert products[0].collection == "CMEMS"
        assert products[0].platform == "SENTINEL-3A"

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_cams_search_products_stac(
        self,
        mock_search,
        cams_handler,
        temporal_extent_june_2024,
        mock_cams_stac_response,
    ):
        """Test CAMS atmospheric data search using STAC API."""
        mock_search.return_value = mock_cams_stac_response

        products = await cams_handler.search_products(
            temporal_extent=temporal_extent_june_2024,
            product_types=["ATMOSPHERIC_COMPOSITION"],
            forecast_type="analysis",
            vertical_level="total_column",
            limit=5,
        )

        assert len(products) == 1
        assert products[0].id == "CAMS_GLOBAL_ATMOSPHERIC_COMPOSITION_20240615"
        assert products[0].collection == "CAMS"
        assert products[0].platform == "SENTINEL-5P"

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.get_collection")
    @pytest.mark.asyncio
    async def test_services_get_collection_metadata(
        self, mock_get_collection, cems_handler
    ):
        """Test getting Services collection metadata."""
        mock_collection = Mock()
        mock_collection.id = "CEMS"
        mock_collection.title = "Copernicus Emergency Management Service"
        mock_collection.description = "Rapid mapping products for emergency response"
        mock_collection.license = "proprietary"
        mock_collection.providers = []
        mock_collection.summaries = {}
        mock_collection.item_count = 500
        mock_collection.extent = Mock()
        mock_collection.extent.to_dict = Mock(return_value={})

        mock_get_collection.return_value = mock_collection

        metadata = await cems_handler.get_collection_metadata()

        assert metadata["id"] == "CEMS"
        assert metadata["title"] == "Copernicus Emergency Management Service"
        assert "emergency response" in metadata["description"]
        assert metadata["item_count"] == 500

    def test_services_product_type_validation(self):
        """Test product type validation for different services."""
        cems_handler = CEMSHandler()
        cmems_handler = CMEMSHandler()
        cams_handler = CAMSHandler()

        # Test CEMS validation
        assert cems_handler.validate_product_type("RAPID_MAPPING")
        assert cems_handler.validate_product_type("FLOOD_MAPPING")
        assert not cems_handler.validate_product_type("SST")  # CMEMS product

        # Test CMEMS validation
        assert cmems_handler.validate_product_type("SST")
        assert cmems_handler.validate_product_type("OCEAN_PHYSICS")
        assert not cmems_handler.validate_product_type("RAPID_MAPPING")  # CEMS product

        # Test CAMS validation
        assert cams_handler.validate_product_type("ATMOSPHERIC_COMPOSITION")
        assert cams_handler.validate_product_type("AIR_QUALITY")
        assert not cams_handler.validate_product_type("SST")  # CMEMS product

    def test_services_platform_validation(self):
        """Test platform validation for different services."""
        cems_handler = CEMSHandler()
        cmems_handler = CMEMSHandler()
        cams_handler = CAMSHandler()

        # Test CEMS platforms (emergency mapping uses various platforms)
        assert cems_handler.validate_platform("SENTINEL-2A")
        assert cems_handler.validate_platform("WORLDVIEW-3")
        assert cems_handler.validate_platform("PLEIADES-1A")

        # Test CMEMS platforms (marine monitoring)
        assert cmems_handler.validate_platform("SENTINEL-3A")
        assert cmems_handler.validate_platform("JASON-3")
        assert not cmems_handler.validate_platform("WORLDVIEW-3")  # Not for marine

        # Test CAMS platforms (atmospheric monitoring)
        assert cams_handler.validate_platform("SENTINEL-5P")
        assert cams_handler.validate_platform("METOP-A")
        assert not cams_handler.validate_platform("JASON-3")  # Not for atmosphere


class TestServicesValidation:
    """Test Services collection validation and edge cases."""

    def test_generic_services_handler(self):
        """Test generic Services handler with different service types."""
        cems_handler = ServicesHandler(service_type="CEMS")
        cmems_handler = ServicesHandler(service_type="CMEMS")
        cams_handler = ServicesHandler(service_type="CAMS")

        assert cems_handler.collection_id == "CEMS"
        assert cmems_handler.collection_id == "CMEMS"
        assert cams_handler.collection_id == "CAMS"

    def test_services_processing_level_validation(self):
        """Test processing level validation for services."""
        cems_handler = CEMSHandler()
        cmems_handler = CMEMSHandler()
        cams_handler = CAMSHandler()

        # CEMS processing levels
        assert cems_handler.validate_processing_level("L3")
        assert cems_handler.validate_processing_level("PROCESSED")
        assert cems_handler.validate_processing_level("VECTOR")

        # CMEMS processing levels
        assert cmems_handler.validate_processing_level("L4")
        assert cmems_handler.validate_processing_level("GRIDDED")
        assert cmems_handler.validate_processing_level("NRT")

        # CAMS processing levels
        assert cams_handler.validate_processing_level("FORECAST")
        assert cams_handler.validate_processing_level("REANALYSIS")
        assert cams_handler.validate_processing_level("ANALYSIS")

    def test_services_instrument_validation(self):
        """Test instrument validation for services."""
        cems_handler = CEMSHandler()
        cmems_handler = CMEMSHandler()
        cams_handler = CAMSHandler()

        # CEMS instruments (various for emergency mapping)
        assert cems_handler.validate_instrument("MSI")  # Sentinel-2
        assert cems_handler.validate_instrument("SAR-C")  # Sentinel-1
        assert cems_handler.validate_instrument("WV110")  # WorldView

        # CMEMS instruments (marine-specific)
        assert cmems_handler.validate_instrument("OLCI")  # Sentinel-3
        assert cmems_handler.validate_instrument("SRAL")  # Sentinel-3/6
        assert cmems_handler.validate_instrument("POSEIDON")  # Jason-3

        # CAMS instruments (atmospheric-specific)
        assert cams_handler.validate_instrument("TROPOMI")  # Sentinel-5P
        assert cams_handler.validate_instrument("IASI")  # METOP
        assert cams_handler.validate_instrument("GOME-2")  # METOP
