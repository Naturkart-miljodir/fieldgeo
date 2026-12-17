"""Integration tests for Historical Missions collection handlers.

This module contains integration tests that verify Historical mission handlers work correctly
with actual CDSE API endpoints (when available) or mock responses that simulate
real API behavior for ENVISAT, SMOS, TERRAAQUA, SUOMI-NPP, and historical Landsat data.
"""

from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from cdse_download.collections.historical import ENVISATHandler
from cdse_download.collections.historical import HistoricalHandler
from cdse_download.collections.historical import HistoricalLandsatHandler
from cdse_download.collections.historical import SMOSHandler
from cdse_download.collections.historical import SuomiNPPHandler
from cdse_download.collections.historical import TERRAAQUAHandler
from cdse_download.collections.translator import translate_collection
from cdse_download.models.stac import STACAsset
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class TestHistoricalHandlerIntegration:
    """Integration tests for Historical mission handlers."""

    @pytest.fixture
    def envisat_handler(self):
        """Create ENVISAT handler for testing."""
        return ENVISATHandler(use_stac=True)

    @pytest.fixture
    def smos_handler(self):
        """Create SMOS handler for testing."""
        return SMOSHandler(use_stac=True)

    @pytest.fixture
    def terraaqua_handler(self):
        """Create TERRAAQUA handler for testing."""
        return TERRAAQUAHandler(use_stac=True)

    @pytest.fixture
    def suomi_npp_handler(self):
        """Create SUOMI-NPP handler for testing."""
        return SuomiNPPHandler(use_stac=True)

    @pytest.fixture
    def landsat5_handler(self):
        """Create historical Landsat-5 handler for testing."""
        return HistoricalLandsatHandler(satellite="LANDSAT-5", use_stac=True)

    @pytest.fixture
    def landsat7_handler(self):
        """Create historical Landsat-7 handler for testing."""
        return HistoricalLandsatHandler(satellite="LANDSAT-7", use_stac=True)

    @pytest.fixture
    def landsat8_esa_handler(self):
        """Create historical Landsat-8-ESA handler for testing."""
        return HistoricalLandsatHandler(satellite="LANDSAT-8-ESA", use_stac=True)

    @pytest.fixture
    def mock_envisat_stac_response(self):
        """Mock STAC response for ENVISAT products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="ENVISAT_MERIS_FR_20080615_135000",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [10.0, 59.0],
                                [12.0, 59.0],
                                [12.0, 61.0],
                                [10.0, 61.0],
                                [10.0, 59.0],
                            ]
                        ],
                    },
                    bbox=[10.0, 59.0, 12.0, 61.0],
                    properties={
                        "datetime": "2008-06-15T13:50:00Z",
                        "platform": "ENVISAT",
                        "instruments": ["MERIS"],
                        "product_type": "MER_FR",
                        "processing:level": "L1B",
                        "eo:cloud_cover": 15.0,
                        "sat:orbit_state": "descending",
                    },
                    assets={
                        "data": STACAsset(
                            href="https://zipper.dataspace.copernicus.eu/odata/v1/Products(envisat-123)/$value",
                            type="application/zip",
                            title="ENVISAT MERIS Product",
                            file_size=800000000,
                        ),
                    },
                    collection="ENVISAT",
                )
            ],
        )

    @pytest.fixture
    def mock_smos_stac_response(self):
        """Mock STAC response for SMOS products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="SMOS_SM_REPR_L3_20180615",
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
                        "datetime": "2018-06-15T12:00:00Z",
                        "platform": "SMOS",
                        "instruments": ["MIRAS"],
                        "product_type": "SM_REPR",
                        "processing:level": "L3",
                        "smos:processing_mode": "REPR",
                    },
                    assets={
                        "data": STACAsset(
                            href="https://zipper.dataspace.copernicus.eu/odata/v1/Products(smos-456)/$value",
                            type="application/netcdf",
                            title="SMOS Soil Moisture Product",
                            file_size=500000000,
                        ),
                    },
                    collection="SMOS",
                )
            ],
        )

    @pytest.fixture
    def mock_terraaqua_stac_response(self):
        """Mock STAC response for TERRAAQUA products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="TERRA_MODIS_L1B_20150615_1200",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [10.0, 59.0],
                                [15.0, 59.0],
                                [15.0, 62.0],
                                [10.0, 62.0],
                                [10.0, 59.0],
                            ]
                        ],
                    },
                    bbox=[10.0, 59.0, 15.0, 62.0],
                    properties={
                        "datetime": "2015-06-15T12:00:00Z",
                        "platform": "TERRA",
                        "instruments": ["MODIS"],
                        "product_type": "MOD",
                        "processing:level": "L1B",
                        "eo:cloud_cover": 25.0,
                    },
                    assets={
                        "data": STACAsset(
                            href="https://zipper.dataspace.copernicus.eu/odata/v1/Products(terra-789)/$value",
                            type="application/hdf",
                            title="Terra MODIS Product",
                            file_size=300000000,
                        ),
                    },
                    collection="TERRAAQUA",
                )
            ],
        )

    @pytest.fixture
    def mock_landsat5_stac_response(self):
        """Mock STAC response for Landsat-5 products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="LANDSAT_5_TM_L1TP_199023_20080615",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [10.0, 59.0],
                                [11.5, 59.0],
                                [11.5, 60.5],
                                [10.0, 60.5],
                                [10.0, 59.0],
                            ]
                        ],
                    },
                    bbox=[10.0, 59.0, 11.5, 60.5],
                    properties={
                        "datetime": "2008-06-15T10:30:00Z",
                        "platform": "LANDSAT-5",
                        "instruments": ["TM"],
                        "product_type": "L1TP",
                        "processing:level": "L1TP",
                        "eo:cloud_cover": 5.0,
                        "landsat:wrs_path": 199,
                        "landsat:wrs_row": 23,
                        "landsat:collection_category": "T1",
                    },
                    assets={
                        "data": STACAsset(
                            href="https://zipper.dataspace.copernicus.eu/odata/v1/Products(landsat5-101112)/$value",
                            type="application/tar",
                            title="Landsat-5 TM Product",
                            file_size=200000000,
                        ),
                    },
                    collection="LANDSAT-5",
                )
            ],
        )

    @pytest.fixture
    def oslo_bbox(self):
        """Bounding box around Oslo, Norway."""
        return BoundingBox(
            west=10.0,
            south=59.5,
            east=11.5,
            north=60.5,
        )

    @pytest.fixture
    def temporal_extent_2008(self):
        """Temporal extent for 2008 (historical data)."""
        return TemporalExtent(
            start=datetime(2008, 6, 1),
            end=datetime(2008, 6, 30),
        )

    @pytest.fixture
    def temporal_extent_2015(self):
        """Temporal extent for 2015."""
        return TemporalExtent(
            start=datetime(2015, 6, 1),
            end=datetime(2015, 6, 30),
        )

    def test_historical_collection_translation(self):
        """Test Historical mission collection name translation."""
        # Test ENVISAT
        assert translate_collection("envisat") == "ENVISAT"
        assert translate_collection("meris") == "ENVISAT"
        assert translate_collection("asar") == "ENVISAT"

        # Test SMOS
        assert translate_collection("smos") == "SMOS"
        assert translate_collection("soil-moisture") == "SMOS"
        assert translate_collection("ocean-salinity") == "SMOS"

        # Test TERRAAQUA
        assert translate_collection("terraaqua") == "TERRAAQUA"
        assert translate_collection("terra") == "TERRAAQUA"
        assert translate_collection("aqua") == "TERRAAQUA"
        assert translate_collection("modis") == "TERRAAQUA"

        # Test SUOMI-NPP
        assert translate_collection("suomi-npp") == "SUOMI-NPP"
        assert translate_collection("suomi") == "SUOMI-NPP"
        assert translate_collection("viirs") == "SUOMI-NPP"

        # Test historical Landsat
        assert translate_collection("landsat-5") == "LANDSAT-5"
        assert translate_collection("landsat-7") == "LANDSAT-7"
        assert translate_collection("landsat-8-esa") == "LANDSAT-8-ESA"
        assert translate_collection("tm") == "LANDSAT-5"
        assert translate_collection("etm+") == "LANDSAT-7"

    def test_envisat_handler_properties(self, envisat_handler):
        """Test ENVISAT handler basic properties."""
        assert envisat_handler.collection_id == "ENVISAT"
        assert "MER_FR" in envisat_handler.supported_product_types
        assert "ASA_IM" in envisat_handler.supported_product_types
        assert "ATS_TOA" in envisat_handler.supported_product_types
        assert "L1B" in envisat_handler.supported_processing_levels
        assert "ENVISAT" in envisat_handler.platform_names
        assert "MERIS" in envisat_handler.instrument_names
        assert "ASAR" in envisat_handler.instrument_names
        assert "AATSR" in envisat_handler.instrument_names

    def test_smos_handler_properties(self, smos_handler):
        """Test SMOS handler basic properties."""
        assert smos_handler.collection_id == "SMOS"
        assert "SM_REPR" in smos_handler.supported_product_types
        assert "OS_OPER" in smos_handler.supported_product_types
        assert "L3" in smos_handler.supported_processing_levels
        assert "SMOS" in smos_handler.platform_names
        assert "MIRAS" in smos_handler.instrument_names

    def test_terraaqua_handler_properties(self, terraaqua_handler):
        """Test TERRAAQUA handler basic properties."""
        assert terraaqua_handler.collection_id == "TERRAAQUA"
        assert "MOD" in terraaqua_handler.supported_product_types
        assert "MYD" in terraaqua_handler.supported_product_types
        assert "AST" in terraaqua_handler.supported_product_types
        assert "L2" in terraaqua_handler.supported_processing_levels
        assert "TERRA" in terraaqua_handler.platform_names
        assert "AQUA" in terraaqua_handler.platform_names
        assert "MODIS" in terraaqua_handler.instrument_names
        assert "ASTER" in terraaqua_handler.instrument_names

    def test_landsat5_handler_properties(self, landsat5_handler):
        """Test Landsat-5 handler basic properties."""
        assert landsat5_handler.collection_id == "LANDSAT-5"
        assert "L1TP" in landsat5_handler.supported_product_types
        assert "TM" in landsat5_handler.supported_product_types
        assert "L1" in landsat5_handler.supported_processing_levels
        assert "LANDSAT-5" in landsat5_handler.platform_names
        assert "TM" in landsat5_handler.instrument_names

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_envisat_search_products_stac(
        self,
        mock_search,
        envisat_handler,
        oslo_bbox,
        temporal_extent_2008,
        mock_envisat_stac_response,
    ):
        """Test ENVISAT product search using STAC API."""
        mock_search.return_value = mock_envisat_stac_response

        products = await envisat_handler.search_products(
            bbox=oslo_bbox,
            temporal_extent=temporal_extent_2008,
            product_types=["MER_FR"],
            instruments=["MERIS"],
            cloud_cover=(0, 20),
            limit=10,
        )

        assert len(products) == 1
        assert products[0].id == "ENVISAT_MERIS_FR_20080615_135000"
        assert products[0].collection == "ENVISAT"
        assert products[0].platform == "ENVISAT"
        assert products[0].instrument == "MERIS"

        # Verify search was called with correct parameters
        mock_search.assert_called_once()
        call_args = mock_search.call_args[0][0]
        assert call_args.collections == ["ENVISAT"]
        assert call_args.bbox == [10.0, 59.5, 11.5, 60.5]

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_smos_search_products_stac(
        self,
        mock_search,
        smos_handler,
        mock_smos_stac_response,
    ):
        """Test SMOS product search using STAC API."""
        mock_search.return_value = mock_smos_stac_response

        temporal_extent = TemporalExtent(
            start=datetime(2018, 6, 1),
            end=datetime(2018, 6, 30),
        )

        products = await smos_handler.search_products(
            temporal_extent=temporal_extent,
            product_types=["SM_REPR"],
            processing_mode="REPR",
            limit=5,
        )

        assert len(products) == 1
        assert products[0].id == "SMOS_SM_REPR_L3_20180615"
        assert products[0].collection == "SMOS"
        assert products[0].platform == "SMOS"

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_landsat5_search_products_stac(
        self,
        mock_search,
        landsat5_handler,
        oslo_bbox,
        temporal_extent_2008,
        mock_landsat5_stac_response,
    ):
        """Test Landsat-5 product search using STAC API."""
        mock_search.return_value = mock_landsat5_stac_response

        products = await landsat5_handler.search_products(
            bbox=oslo_bbox,
            temporal_extent=temporal_extent_2008,
            product_types=["L1TP"],
            path=199,
            row=23,
            collection_category="T1",
            cloud_cover=(0, 10),
            limit=10,
        )

        assert len(products) == 1
        assert products[0].id == "LANDSAT_5_TM_L1TP_199023_20080615"
        assert products[0].collection == "LANDSAT-5"
        assert products[0].platform == "LANDSAT-5"

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.search_items")
    @pytest.mark.asyncio
    async def test_terraaqua_search_products_stac(
        self,
        mock_search,
        terraaqua_handler,
        oslo_bbox,
        temporal_extent_2015,
        mock_terraaqua_stac_response,
    ):
        """Test TERRAAQUA product search using STAC API."""
        mock_search.return_value = mock_terraaqua_stac_response

        products = await terraaqua_handler.search_products(
            bbox=oslo_bbox,
            temporal_extent=temporal_extent_2015,
            product_types=["MOD"],
            platforms=["TERRA"],
            instruments=["MODIS"],
            cloud_cover=(0, 30),
            limit=5,
        )

        assert len(products) == 1
        assert products[0].id == "TERRA_MODIS_L1B_20150615_1200"
        assert products[0].collection == "TERRAAQUA"
        assert products[0].platform == "TERRA"

    @patch("cdse_download.core.stac_translated.CDSESTACTranslatedClient.get_collection")
    @pytest.mark.asyncio
    async def test_historical_get_collection_metadata(
        self, mock_get_collection, envisat_handler
    ):
        """Test getting Historical mission collection metadata."""
        mock_collection = Mock()
        mock_collection.id = "ENVISAT"
        mock_collection.title = "ENVISAT Mission Data"
        mock_collection.description = "Historical ENVISAT Earth observation data"
        mock_collection.license = "proprietary"
        mock_collection.providers = []
        mock_collection.summaries = {}
        mock_collection.item_count = 10000
        mock_collection.extent = Mock()
        mock_collection.extent.to_dict = Mock(return_value={})

        mock_get_collection.return_value = mock_collection

        metadata = await envisat_handler.get_collection_metadata()

        assert metadata["id"] == "ENVISAT"
        assert metadata["title"] == "ENVISAT Mission Data"
        assert "ENVISAT" in metadata["description"]
        assert metadata["item_count"] == 10000

    def test_historical_optical_mission_detection(self):
        """Test optical mission detection for cloud cover filtering."""
        envisat_handler = ENVISATHandler()
        smos_handler = SMOSHandler()
        terraaqua_handler = TERRAAQUAHandler()
        landsat5_handler = HistoricalLandsatHandler(satellite="LANDSAT-5")

        # ENVISAT has optical instruments (MERIS, AATSR) but also SAR (ASAR)
        assert not envisat_handler._is_optical_mission()  # Mixed mission

        # SMOS is microwave radiometer, not optical
        assert not smos_handler._is_optical_mission()

        # TERRAAQUA has optical instruments
        assert terraaqua_handler._is_optical_mission()

        # Landsat missions are optical
        assert landsat5_handler._is_optical_mission()


class TestHistoricalValidation:
    """Test Historical mission collection validation and edge cases."""

    def test_invalid_landsat_satellite(self):
        """Test invalid Landsat satellite handling."""
        with pytest.raises(ValueError, match="Invalid Landsat satellite"):
            HistoricalLandsatHandler(satellite="LANDSAT-99")

    def test_historical_product_type_validation(self):
        """Test product type validation for historical missions."""
        envisat_handler = ENVISATHandler()
        smos_handler = SMOSHandler()
        landsat5_handler = HistoricalLandsatHandler(satellite="LANDSAT-5")

        # ENVISAT validation
        assert envisat_handler.validate_product_type("MER_FR")
        assert envisat_handler.validate_product_type("ASA_IM")
        assert not envisat_handler.validate_product_type("SM_REPR")  # SMOS product

        # SMOS validation
        assert smos_handler.validate_product_type("SM_REPR")
        assert smos_handler.validate_product_type("OS_OPER")
        assert not smos_handler.validate_product_type("MER_FR")  # ENVISAT product

        # Landsat-5 validation
        assert landsat5_handler.validate_product_type("L1TP")
        assert landsat5_handler.validate_product_type("TM")
        assert not landsat5_handler.validate_product_type(
            "ETM+"
        )  # Landsat-7 instrument

    def test_historical_processing_level_validation(self):
        """Test processing level validation for historical missions."""
        envisat_handler = ENVISATHandler()
        smos_handler = SMOSHandler()
        landsat7_handler = HistoricalLandsatHandler(satellite="LANDSAT-7")

        # ENVISAT processing levels
        assert envisat_handler.validate_processing_level("L1B")
        assert envisat_handler.validate_processing_level("L2")
        assert envisat_handler.validate_processing_level("PROCESSED")

        # SMOS processing levels
        assert smos_handler.validate_processing_level("L3")
        assert smos_handler.validate_processing_level("REPR")
        assert smos_handler.validate_processing_level("OPER")

        # Landsat-7 processing levels
        assert landsat7_handler.validate_processing_level("L1TP")
        assert landsat7_handler.validate_processing_level("L2SP")
        assert landsat7_handler.validate_processing_level("Collection_1")

    def test_historical_platform_validation(self):
        """Test platform validation for historical missions."""
        envisat_handler = ENVISATHandler()
        terraaqua_handler = TERRAAQUAHandler()
        suomi_npp_handler = SuomiNPPHandler()

        # ENVISAT platforms
        assert envisat_handler.validate_platform("ENVISAT")
        assert not envisat_handler.validate_platform("TERRA")  # TERRAAQUA platform

        # TERRAAQUA platforms
        assert terraaqua_handler.validate_platform("TERRA")
        assert terraaqua_handler.validate_platform("AQUA")
        assert not terraaqua_handler.validate_platform("ENVISAT")

        # SUOMI-NPP platforms
        assert suomi_npp_handler.validate_platform("SUOMI-NPP")
        assert suomi_npp_handler.validate_platform("NPP")
        assert not suomi_npp_handler.validate_platform("TERRA")

    def test_historical_instrument_validation(self):
        """Test instrument validation for historical missions."""
        envisat_handler = ENVISATHandler()
        smos_handler = SMOSHandler()
        landsat8_esa_handler = HistoricalLandsatHandler(satellite="LANDSAT-8-ESA")

        # ENVISAT instruments
        assert envisat_handler.validate_instrument("MERIS")
        assert envisat_handler.validate_instrument("ASAR")
        assert envisat_handler.validate_instrument("AATSR")
        assert not envisat_handler.validate_instrument("MIRAS")  # SMOS instrument

        # SMOS instruments
        assert smos_handler.validate_instrument("MIRAS")
        assert not smos_handler.validate_instrument("MERIS")  # ENVISAT instrument

        # Landsat-8-ESA instruments
        assert landsat8_esa_handler.validate_instrument("OLI")
        assert landsat8_esa_handler.validate_instrument("TIRS")
        assert not landsat8_esa_handler.validate_instrument(
            "TM"
        )  # Landsat-5 instrument

    def test_generic_historical_handler(self):
        """Test generic Historical handler with different missions."""
        envisat_handler = HistoricalHandler(mission="ENVISAT")
        smos_handler = HistoricalHandler(mission="SMOS")
        custom_handler = HistoricalHandler(mission="CUSTOM_MISSION")

        assert envisat_handler.collection_id == "ENVISAT"
        assert smos_handler.collection_id == "SMOS"
        assert custom_handler.collection_id == "CUSTOM_MISSION"
