"""Consolidated unit tests for collection handlers using parameterization."""

from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from cdse_download.collections.base import CollectionHandler
from cdse_download.collections.landsat import LandsatHandler
from cdse_download.collections.sentinel import Sentinel1Handler
from cdse_download.collections.sentinel import Sentinel2Handler
from cdse_download.collections.sentinel import Sentinel3Handler
from cdse_download.collections.sentinel import Sentinel5PHandler
from cdse_download.models.stac import STACSearchQuery

# Test data for parameterized tests
HANDLER_TEST_DATA = [
    (Sentinel1Handler, "sentinel-1-grd", ["GRD", "SLC"], ["SENTINEL-1A"], ["SAR"]),
    (Sentinel2Handler, "sentinel-2-l2a", ["L1C", "L2A"], ["SENTINEL-2A"], ["MSI"]),
    (
        Sentinel3Handler,
        "sentinel-3-olci-1-efr-nrt",
        ["OL_1_EFR"],
        ["SENTINEL-3A"],
        ["OLCI"],
    ),
    (
        Sentinel5PHandler,
        "sentinel-5p-l2-no2-offl",
        ["L2__NO2___"],
        ["SENTINEL-5P"],
        ["TROPOMI"],
    ),
    (LandsatHandler, "landsat-8-l1", ["L1TP", "L2SP"], ["LANDSAT-8"], ["OLI"]),
]


class TestCollectionHandlerBase:
    """Test the base CollectionHandler functionality."""

    def test_init_with_stac(self):
        """Test handler initialization with STAC client."""
        with patch.multiple(
            CollectionHandler,
            collection_id=property(lambda self: "TEST"),
            supported_product_types=property(lambda self: ["TEST_TYPE"]),
            supported_processing_levels=property(lambda self: ["LEVEL1"]),
            platform_names=property(lambda self: ["TEST_PLATFORM"]),
            instrument_names=property(lambda self: ["TEST_INSTRUMENT"]),
            _add_stac_filters=Mock(),
            _build_odata_filters=Mock(),
            __abstractmethods__=set(),
        ):
            handler = CollectionHandler(use_stac=True)

            assert handler.use_stac is True
            assert handler.stac_client is not None
            assert handler.odata_client is None

    def test_init_with_odata(self):
        """Test handler initialization with OData client."""
        with patch.multiple(
            CollectionHandler,
            collection_id=property(lambda self: "TEST"),
            supported_product_types=property(lambda self: ["TEST_TYPE"]),
            supported_processing_levels=property(lambda self: ["LEVEL1"]),
            platform_names=property(lambda self: ["TEST_PLATFORM"]),
            instrument_names=property(lambda self: ["TEST_INSTRUMENT"]),
            _add_stac_filters=Mock(),
            _build_odata_filters=Mock(),
            __abstractmethods__=set(),
        ):
            handler = CollectionHandler(use_stac=False)

            assert handler.use_stac is False
            assert handler.stac_client is None
            assert handler.odata_client is not None


@pytest.mark.parametrize(
    "handler_class,expected_collection_id,product_types,platforms,instruments",
    HANDLER_TEST_DATA,
)
class TestSpecificHandlers:
    """Test specific collection handlers with parameterized data."""

    def test_handler_properties(
        self,
        handler_class,
        expected_collection_id,
        product_types,
        platforms,
        instruments,
    ):
        """Test that handlers have expected properties."""
        handler = handler_class()

        assert handler.collection_id == expected_collection_id
        for product_type in product_types:
            assert product_type in handler.supported_product_types
        for platform in platforms:
            assert platform in handler.platform_names
        for instrument in instruments:
            assert instrument in handler.instrument_names

    def test_validation_methods(
        self,
        handler_class,
        expected_collection_id,
        product_types,
        platforms,
        instruments,
    ):
        """Test validation methods work correctly."""
        handler = handler_class()

        # Test valid values
        assert handler.validate_product_type(product_types[0]) is True
        assert handler.validate_platform(platforms[0]) is True
        assert handler.validate_instrument(instruments[0]) is True

        # Test invalid values
        assert handler.validate_product_type("INVALID") is False
        assert handler.validate_platform("INVALID") is False
        assert handler.validate_instrument("INVALID") is False

    @pytest.mark.asyncio
    async def test_search_validation_errors(
        self,
        handler_class,
        expected_collection_id,
        product_types,
        platforms,
        instruments,
    ):
        """Test that search methods validate input properly."""
        handler = handler_class()

        # Test invalid product type raises error
        with pytest.raises(ValueError, match="Invalid product types"):
            await handler.search_products(product_types=["INVALID_TYPE"])

        # Test invalid platform raises error
        with pytest.raises(ValueError, match="Invalid platforms"):
            await handler.search_products(platforms=["INVALID_PLATFORM"])


class TestSentinel1SpecificFeatures:
    """Test Sentinel-1 specific functionality."""

    def test_polarizations_and_sensor_modes(self):
        """Test Sentinel-1 specific polarizations and sensor modes."""
        handler = Sentinel1Handler()

        assert "VV" in handler.supported_polarizations
        assert "IW" in handler.supported_sensor_modes

    def test_stac_filters_with_sar_params(self):
        """Test STAC filter construction with SAR-specific parameters."""
        handler = Sentinel1Handler()
        query = STACSearchQuery()

        updated_query = handler._add_stac_filters(
            query,
            product_types=["GRD"],
            polarizations=["VV", "VH"],
            sensor_modes=["IW"],
        )

        # Product type filters are now handled by collection selection, not query filters
        assert "product_type" not in updated_query.query
        # Should use 'eq' for the first polarization when multiple are provided
        assert updated_query.query["sar:polarizations"]["eq"] == "VV"
        assert updated_query.query["sar:instrument_mode"]["eq"] == "IW"


class TestSentinel2SpecificFeatures:
    """Test Sentinel-2 specific functionality."""

    def test_cloud_cover_filters(self):
        """Test Sentinel-2 cloud cover filtering."""
        handler = Sentinel2Handler()
        query = STACSearchQuery()

        updated_query = handler._add_stac_filters(query, cloud_cover=(0, 20))

        assert updated_query.query["eo:cloud_cover"]["gte"] == 0
        assert updated_query.query["eo:cloud_cover"]["lte"] == 20


class TestLandsatSpecificFeatures:
    """Test Landsat specific functionality."""

    def test_wrs_validation(self):
        """Test WRS path/row validation."""
        handler = LandsatHandler()

        # Valid WRS values
        assert handler.validate_wrs_path(1) is True
        assert handler.validate_wrs_path(233) is True
        assert handler.validate_wrs_row(1) is True
        assert handler.validate_wrs_row(248) is True

        # Invalid WRS values
        assert handler.validate_wrs_path(0) is False
        assert handler.validate_wrs_path(234) is False
        assert handler.validate_wrs_row(0) is False
        assert handler.validate_wrs_row(249) is False

    @pytest.mark.asyncio
    async def test_search_by_wrs_tile(self):
        """Test search by WRS tile functionality."""
        handler = LandsatHandler()

        with patch.object(
            handler, "search_products", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = []

            await handler.search_by_wrs_tile(path=181, row=34, product_types=["L2SP"])

            mock_search.assert_called_once_with(
                wrs_path=181,
                wrs_row=34,
                product_types=["L2SP"],
                processing_levels=None,
                platforms=None,
                cloud_cover=None,
            )


if __name__ == "__main__":
    pytest.main([__file__])
