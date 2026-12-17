"""Integration tests for collection handlers.

This module contains integration tests that verify collection handlers work
correctly with actual CDSE API endpoints (when available) or mock responses
that simulate real API behavior.
"""

from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from cdse_download.collections.landsat import LandsatHandler
from cdse_download.collections.sentinel import Sentinel1Handler
from cdse_download.collections.sentinel import Sentinel2Handler
from cdse_download.collections.sentinel import Sentinel3Handler
from cdse_download.collections.sentinel import Sentinel5PHandler
from cdse_download.collections.translator import get_translator
from cdse_download.collections.translator import translate_collection
from cdse_download.collections.translator import translate_collection_with_product_type
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent


class TestSentinel1Integration:
    """Integration tests for Sentinel-1 handler."""

    @pytest.fixture
    def sentinel1_handler(self):
        """Create Sentinel-1 handler for testing."""
        return Sentinel1Handler(use_stac=True)

    @pytest.fixture
    def mock_stac_response(self):
        """Mock STAC response for Sentinel-1 products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="S1A_IW_GRDH_1SDV_20231201T060000_20231201T060025_051234_062ABC_1234",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [[-10, 40], [5, 40], [5, 50], [-10, 50], [-10, 40]]
                        ],
                    },
                    bbox=[-10, 40, 5, 50],
                    properties={
                        "datetime": "2023-12-01T06:00:00Z",
                        "platform": "SENTINEL-1A",
                        "instruments": ["SAR"],
                        "product_type": "GRD",
                        "processing:level": "LEVEL1",
                        "sar:polarizations": ["VV", "VH"],
                        "sar:instrument_mode": "IW",
                        "sat:orbit_state": "ascending",
                    },
                    assets={
                        "data": Mock(
                            href="https://catalogue.dataspace.copernicus.eu/download/...",
                            type="application/zip",
                            title="Product Data",
                            file_size=1234567890,
                            roles=["data"],
                        )
                    },
                    collection="sentinel-1-grd",
                    links=[],
                )
            ],
            links=[],
            context={},
        )

    @pytest.mark.asyncio
    async def test_search_products_basic(self, sentinel1_handler, mock_stac_response):
        """Test basic product search for Sentinel-1."""
        with patch.object(
            sentinel1_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_stac_response

            bbox = BoundingBox(west=-10.0, south=40.0, east=5.0, north=50.0)
            start_date = datetime(2023, 12, 1)
            end_date = datetime(2023, 12, 2)
            temporal = TemporalExtent(start=start_date, end=end_date)

            products = await sentinel1_handler.search_products(
                bbox=bbox,
                temporal_extent=temporal,
                product_types=["GRD"],
                polarizations=["VV", "VH"],
                sensor_modes=["IW"],
                limit=10,
            )

            # Verify search was called
            mock_search.assert_called_once()
            call_args = mock_search.call_args[0][0]  # Get the query argument

            # Verify query parameters
            assert call_args.collections == ["sentinel-1-grd"]
            assert call_args.bbox == [-10.0, 40.0, 5.0, 50.0]
            # The datetime format includes timezone info
            assert (
                call_args.datetime
                == "2023-12-01T00:00:00+00:00/2023-12-02T00:00:00+00:00"
            )
            assert call_args.limit == 10
            # Product type filters are now handled by collection selection
            assert "product_type" not in call_args.query
            assert call_args.query["sar:polarizations"]["eq"] == "VV"
            assert call_args.query["sar:instrument_mode"]["eq"] == "IW"

            # Verify products were returned
            assert len(products) == 1
            assert isinstance(products[0], CDSEProduct)
            assert products[0].platform == "SENTINEL-1A"
            assert products[0].product_type == "GRD"

    @pytest.mark.asyncio
    async def test_search_products_with_orbit_direction(
        self, sentinel1_handler, mock_stac_response
    ):
        """Test Sentinel-1 search with orbit direction filter."""
        with patch.object(
            sentinel1_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_stac_response

            await sentinel1_handler.search_products(
                product_types=["SLC"],
                orbit_direction="DESCENDING",
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["sat:orbit_state"]["eq"] == "descending"

    def test_search_products_sync(self, sentinel1_handler, mock_stac_response):
        """Test synchronous wrapper for Sentinel-1 search."""
        with patch.object(
            sentinel1_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_stac_response

            products = sentinel1_handler.search_products_sync(
                product_types=["GRD"],
                limit=5,
            )

            assert len(products) == 1
            assert products[0].platform == "SENTINEL-1A"


class TestSentinel2Integration:
    """Integration tests for Sentinel-2 handler."""

    @pytest.fixture
    def sentinel2_handler(self):
        """Create Sentinel-2 handler for testing."""
        return Sentinel2Handler(use_stac=True)

    @pytest.fixture
    def mock_stac_response(self):
        """Mock STAC response for Sentinel-2 products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="S2A_MSIL2A_20231201T100000_N0509_R122_T31TCJ_20231201T120000",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [[[2, 48], [3, 48], [3, 49], [2, 49], [2, 48]]],
                    },
                    bbox=[2, 48, 3, 49],
                    properties={
                        "datetime": "2023-12-01T10:00:00Z",
                        "platform": "SENTINEL-2A",
                        "instruments": ["MSI"],
                        "product_type": "L2A",
                        "processing:level": "LEVEL2A",
                        "eo:cloud_cover": 15.5,
                        "mgrs:utm_zone": "31TCJ",
                    },
                    assets={
                        "data": Mock(
                            href="https://catalogue.dataspace.copernicus.eu/download/...",
                            type="application/zip",
                            title="Product Data",
                            file_size=987654321,
                            roles=["data"],
                        )
                    },
                    collection="sentinel-2-l2a",
                    links=[],
                )
            ],
            links=[],
            context={},
        )

    @pytest.mark.asyncio
    async def test_search_products_with_cloud_cover(
        self, sentinel2_handler, mock_stac_response
    ):
        """Test Sentinel-2 search with cloud cover filter."""
        with patch.object(
            sentinel2_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_stac_response

            products = await sentinel2_handler.search_products(
                product_types=["L2A"],
                cloud_cover=(0, 20),
                tile_ids=["31TCJ"],
            )

            call_args = mock_search.call_args[0][0]
            # Product type filters are now handled by collection selection
            assert "product_type" not in call_args.query
            assert call_args.query["eo:cloud_cover"]["gte"] == 0
            assert call_args.query["eo:cloud_cover"]["lte"] == 20
            assert call_args.query["mgrs:utm_zone"]["eq"] == "31TCJ"

            assert len(products) == 1
            assert products[0].platform == "SENTINEL-2A"

    @pytest.mark.asyncio
    async def test_search_products_validation_error(self, sentinel2_handler):
        """Test Sentinel-2 search with invalid product type."""
        with pytest.raises(ValueError, match="Invalid product types"):
            await sentinel2_handler.search_products(product_types=["INVALID_TYPE"])


class TestSentinel3Integration:
    """Integration tests for Sentinel-3 handler."""

    @pytest.fixture
    def sentinel3_handler(self):
        """Create Sentinel-3 handler for testing."""
        return Sentinel3Handler(use_stac=True)

    @pytest.mark.asyncio
    async def test_get_collection_metadata(self, sentinel3_handler):
        """Test getting Sentinel-3 collection metadata."""
        mock_collection = Mock()
        mock_collection.id = "SENTINEL-3"
        mock_collection.title = "Sentinel-3"
        mock_collection.description = "Sentinel-3 OLCI and SLSTR data"
        mock_collection.extent = Mock()
        mock_collection.extent.to_dict = Mock(
            return_value={"spatial": {}, "temporal": {}}
        )
        mock_collection.license = "proprietary"
        mock_collection.providers = []
        mock_collection.summaries = {}
        mock_collection.item_count = 1000000

        with patch.object(
            sentinel3_handler.stac_client, "get_collection", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_collection

            metadata = await sentinel3_handler.get_collection_metadata()

            assert metadata["id"] == "SENTINEL-3"
            assert metadata["title"] == "Sentinel-3"
            assert metadata["item_count"] == 1000000
            mock_get.assert_called_once_with("sentinel-3-olci-1-efr-nrt")


class TestSentinel5PIntegration:
    """Integration tests for Sentinel-5P handler."""

    @pytest.fixture
    def sentinel5p_handler(self):
        """Create Sentinel-5P handler for testing."""
        return Sentinel5PHandler(use_stac=True)

    @pytest.mark.asyncio
    async def test_search_with_atmospheric_parameters(self, sentinel5p_handler):
        """Test Sentinel-5P search with atmospheric parameters."""
        mock_response = STACItemCollection(
            type="FeatureCollection",
            features=[],
            links=[],
            context={},
        )

        with patch.object(
            sentinel5p_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_response

            await sentinel5p_handler.search_products(
                atmospheric_parameters=["NO2", "O3"],
            )

            call_args = mock_search.call_args[0][0]
            product_types = call_args.query["product_type"]["in"]

            # Should include product types for both NO2 and O3
            assert any("NO2" in pt for pt in product_types)
            assert any("O3" in pt for pt in product_types)


class TestLandsatIntegration:
    """Integration tests for Landsat handler."""

    @pytest.fixture
    def landsat_handler(self):
        """Create Landsat handler for testing."""
        return LandsatHandler(use_stac=True)

    @pytest.fixture
    def mock_stac_response(self):
        """Mock STAC response for Landsat products."""
        return STACItemCollection(
            type="FeatureCollection",
            features=[
                STACItem(
                    id="LC08_L2SP_181034_20231201_20231203_02_T1",
                    type="Feature",
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [[-122, 37], [-121, 37], [-121, 38], [-122, 38], [-122, 37]]
                        ],
                    },
                    bbox=[-122, 37, -121, 38],
                    properties={
                        "datetime": "2023-12-01T18:00:00Z",
                        "platform": "LANDSAT-8",
                        "instruments": ["OLI", "TIRS"],
                        "product_type": "L2SP",
                        "processing:level": "LEVEL2",
                        "eo:cloud_cover": 5.2,
                        "landsat:wrs_path": 181,
                        "landsat:wrs_row": 34,
                        "landsat:collection_tier": "T1",
                        "landsat:collection_category": "C02",
                    },
                    assets={
                        "data": Mock(
                            href="https://catalogue.dataspace.copernicus.eu/download/...",
                            type="application/zip",
                            title="Product Data",
                            file_size=2468013579,
                            roles=["data"],
                        )
                    },
                    collection="landsat-8-l1",
                    links=[],
                )
            ],
            links=[],
            context={},
        )

    @pytest.mark.asyncio
    async def test_search_by_wrs_tile_integration(
        self, landsat_handler, mock_stac_response
    ):
        """Test Landsat search by WRS tile integration."""
        with patch.object(
            landsat_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_stac_response

            products = await landsat_handler.search_by_wrs_tile(
                path=181,
                row=34,
                product_types=["L2SP"],
                cloud_cover=(0, 10),
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["landsat:wrs_path"]["eq"] == 181
            assert call_args.query["landsat:wrs_row"]["eq"] == 34
            assert call_args.query["product_type"]["in"] == ["L2SP"]
            assert call_args.query["eo:cloud_cover"]["gte"] == 0
            assert call_args.query["eo:cloud_cover"]["lte"] == 10

            assert len(products) == 1
            assert products[0].platform == "LANDSAT-8"

    @pytest.mark.asyncio
    async def test_search_by_collection_tier_integration(
        self, landsat_handler, mock_stac_response
    ):
        """Test Landsat search by collection tier integration."""
        with patch.object(
            landsat_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_stac_response

            products = await landsat_handler.search_by_collection_tier(
                tier="T1",
                product_types=["L1TP"],
                platforms=["LANDSAT-8"],
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["landsat:collection_tier"]["in"] == ["T1"]
            assert call_args.query["product_type"]["in"] == ["L1TP"]
            assert call_args.query["platform"]["in"] == ["LANDSAT-8"]

            assert len(products) == 1

    def test_wrs_tile_sync_wrapper(self, landsat_handler, mock_stac_response):
        """Test synchronous wrapper for WRS tile search."""
        with patch.object(
            landsat_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_stac_response

            products = landsat_handler.search_by_wrs_tile_sync(
                path=27,
                row=33,
                product_types=["L2SP"],
            )

            assert len(products) == 1
            assert products[0].platform == "LANDSAT-8"


class TestODataIntegration:
    """Integration tests for OData API usage."""

    @pytest.fixture
    def sentinel2_odata_handler(self):
        """Create Sentinel-2 handler using OData API."""
        return Sentinel2Handler(use_stac=False)

    @pytest.mark.asyncio
    async def test_odata_search_integration(self, sentinel2_odata_handler):
        """Test OData API search integration."""
        # Mock OData response
        mock_product = CDSEProduct(
            id="test-id",
            collection="SENTINEL-2",
            title="Test Product",
            description="Test Description",
            geometry={"type": "Polygon", "coordinates": []},
            properties={},
            assets={},
            download_url="https://test.url",
            file_size=123456,
            checksum="abc123",
            processing_level="LEVEL2A",
            platform="SENTINEL-2A",
            instrument="MSI",
            product_type="L2A",
            sensing_time=datetime.now(),
        )

        mock_response = Mock()
        mock_response.products = [mock_product]

        with patch.object(
            sentinel2_odata_handler.odata_client,
            "search_products",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = mock_response

            bbox = BoundingBox(west=2.0, south=48.0, east=3.0, north=49.0)
            products = await sentinel2_odata_handler.search_products(
                bbox=bbox,
                product_types=["L2A"],
                cloud_cover=(0, 20),
            )

            # Verify OData query was called
            mock_search.assert_called_once()
            call_args = mock_search.call_args[0][0]  # Get the query argument

            # Verify filter conditions
            filter_str = call_args.filter
            assert "Collection eq 'sentinel-2-l2a'" in filter_str
            assert "ProductType eq 'L2A'" in filter_str
            assert "CloudCoveragePercentage ge 0" in filter_str
            assert "CloudCoveragePercentage le 20" in filter_str
            assert "OData.CSC.Intersects" in filter_str

            assert len(products) == 1
            assert products[0].collection == "SENTINEL-2"


class TestErrorHandling:
    """Test error handling in collection handlers."""

    @pytest.mark.asyncio
    async def test_authentication_error_handling(self):
        """Test handling of authentication errors."""
        from cdse_download.exceptions import CDSEAuthenticationError

        # Create handler with invalid auth
        handler = Sentinel2Handler()

        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSEAuthenticationError("Auth failed"),
            ),
            pytest.raises(CDSEAuthenticationError),
        ):
            await handler.search_products(product_types=["L2A"])

    @pytest.mark.asyncio
    async def test_network_error_handling(self):
        """Test handling of network errors."""
        from cdse_download.exceptions import CDSESTACError

        handler = Sentinel1Handler()

        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSESTACError("Network error"),
            ),
            pytest.raises(CDSESTACError),
        ):
            await handler.search_products(product_types=["GRD"])

    @pytest.mark.asyncio
    async def test_service_unavailable_handling(self):
        """Test handling of service unavailable errors."""
        from cdse_download.exceptions import CDSEServiceUnavailableError

        handler = LandsatHandler()

        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSEServiceUnavailableError("Service down"),
            ),
            pytest.raises(CDSEServiceUnavailableError),
        ):
            await handler.search_products(product_types=["L2SP"])


class TestCollectionTranslationIntegration:
    """Integration tests for collection ID translation layer."""

    @pytest.mark.integration
    def test_collection_translation_basic(self):
        """Test basic collection name translation."""
        # Test user-friendly name to CDSE collection ID translation
        assert translate_collection("sentinel-1") == "sentinel-1-grd"
        assert translate_collection("sentinel-2") == "sentinel-2-l2a"
        assert translate_collection("sentinel-3") == "sentinel-3-olci-1-efr-nrt"
        assert translate_collection("landsat-8") == "landsat-8-l1"

        # Test short aliases
        assert translate_collection("s1") == "sentinel-1-grd"
        assert translate_collection("s2") == "sentinel-2-l2a"
        assert translate_collection("s3") == "sentinel-3-olci-1-efr-nrt"
        assert translate_collection("l8") == "landsat-8-l1"

    @pytest.mark.integration
    def test_collection_translation_with_product_type(self):
        """Test collection translation with product type context."""
        # Test specific product type combinations
        assert (
            translate_collection_with_product_type("sentinel-2", "L1C")
            == "sentinel-2-l1c"
        )
        assert (
            translate_collection_with_product_type("sentinel-2", "L2A")
            == "sentinel-2-l2a"
        )
        assert (
            translate_collection_with_product_type("landsat-8", "L2") == "landsat-8-l2"
        )

        # Test product type only translation
        assert translate_collection_with_product_type("", "L1C") == "sentinel-2-l1c"
        assert translate_collection_with_product_type("", "GRD") == "sentinel-1-grd"

    @pytest.mark.integration
    def test_collection_translation_with_handlers(self):
        """Test collection translation integration with collection handlers."""
        # Test that handlers work with translated collection IDs
        s1_handler = Sentinel1Handler(use_stac=True)
        s2_handler = Sentinel2Handler(use_stac=True)

        # Verify handlers use the correct translated collection IDs
        assert s1_handler.collection_id == "sentinel-1-grd"
        assert s2_handler.collection_id == "sentinel-2-l2a"

    @pytest.mark.integration
    def test_legacy_collection_id_mapping(self):
        """Test mapping of legacy OData collection IDs to new CDSE IDs."""
        translator = get_translator()

        # Test legacy mappings from OData
        assert translator.translate("SENTINEL-1") == "sentinel-1-grd"
        assert translator.translate("SENTINEL-2") == "sentinel-2-l2a"
        assert translator.translate("SENTINEL-3") == "sentinel-3-olci-1-efr-nrt"
        assert translator.translate("LANDSAT-8") == "landsat-8-l1"

    @pytest.mark.integration
    def test_collection_validation_integration(self):
        """Test collection validation against available collections."""
        translator = get_translator()

        # Set mock available collections for testing
        mock_collections = [
            "sentinel-1-grd",
            "sentinel-2-l1c",
            "sentinel-2-l2a",
            "sentinel-3-olci-1-efr-nrt",
            "landsat-8-l1",
            "landsat-8-l2",
        ]
        translator.set_available_collections(mock_collections)

        # Test validation
        assert translator.is_valid_collection_id("sentinel-1-grd") is True
        assert translator.is_valid_collection_id("sentinel-2-l2a") is True
        assert translator.is_valid_collection_id("non-existent-collection") is False

        # Test translation with validation
        assert translator.translate("sentinel-1") == "sentinel-1-grd"
        assert translator.validate_collection("sentinel-1-grd") is True

    @pytest.mark.integration
    def test_collection_mission_mappings(self):
        """Test mission-level collection mappings."""
        translator = get_translator()

        # Test getting collections for missions
        s1_collections = translator.get_collections_for_mission("sentinel-1")
        s2_collections = translator.get_collections_for_mission("sentinel-2")

        assert "sentinel-1-grd" in s1_collections
        assert "sentinel-2-l1c" in s2_collections
        assert "sentinel-2-l2a" in s2_collections

        # Test getting mission for collection
        assert translator.get_mission_for_collection("sentinel-1-grd") == "sentinel-1"
        assert translator.get_mission_for_collection("sentinel-2-l2a") == "sentinel-2"
        assert translator.get_mission_for_collection("landsat-8-l1") == "landsat-8"


if __name__ == "__main__":
    pytest.main([__file__])
