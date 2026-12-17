"""Integration tests for GLOBAL-MOSAICS search operations.

This module contains integration tests specifically for search operations
including search by temporal frequency, mosaic type, bands, and collection
translation functionality.
"""

from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest

from cdse_download.collections.translator import get_translator
from cdse_download.collections.translator import translate_collection
from cdse_download.models.stac import STACItemCollection

from tests.integration.common.global_mosaics_fixtures import global_mosaics_handler
from tests.integration.common.global_mosaics_fixtures import (
    mock_sentinel_1_monthly_stac_response,
)
from tests.integration.common.global_mosaics_fixtures import (
    mock_sentinel_2_quarterly_stac_response,
)


class TestGlobalMosaicsSearchOperations:
    """Test GLOBAL-MOSAICS search operations."""

    @pytest.mark.asyncio
    async def test_search_by_temporal_frequency(
        self, global_mosaics_handler, mock_sentinel_2_quarterly_stac_response
    ):
        """Test GLOBAL-MOSAICS search by temporal frequency method."""
        with patch.object(
            global_mosaics_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_sentinel_2_quarterly_stac_response

            products = await global_mosaics_handler.search_by_temporal_frequency(
                frequency="quarterly",
                product_types=["S2_CLOUDLESS"],
                bands=["B02", "B03", "B04"],
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["mosaics:temporal_frequency"]["eq"] == "quarterly"
            assert call_args.query["product_type"]["eq"] == "S2_CLOUDLESS"
            assert call_args.query["eo:bands"]["eq"] == "B02"

            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_search_by_mosaic_type(
        self, global_mosaics_handler, mock_sentinel_1_monthly_stac_response
    ):
        """Test GLOBAL-MOSAICS search by mosaic type method."""
        with patch.object(
            global_mosaics_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_sentinel_1_monthly_stac_response

            products = await global_mosaics_handler.search_by_mosaic_type(
                mosaic_type="iw",
                temporal_frequencies=["monthly"],
                bands=["VV", "VH"],
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["mosaics:type"]["eq"] == "iw"
            assert call_args.query["mosaics:temporal_frequency"]["eq"] == "monthly"
            assert call_args.query["eo:bands"]["eq"] == "VV"

            assert len(products) == 2

    @pytest.mark.asyncio
    async def test_search_by_bands(
        self, global_mosaics_handler, mock_sentinel_2_quarterly_stac_response
    ):
        """Test GLOBAL-MOSAICS search by bands method."""
        with patch.object(
            global_mosaics_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_sentinel_2_quarterly_stac_response

            products = await global_mosaics_handler.search_by_bands(
                bands=["B04", "B08"],  # Red and NIR
                mission="sentinel-2",
                temporal_frequencies=["quarterly"],
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["eo:bands"]["eq"] == "B04"
            assert call_args.query["mosaics:temporal_frequency"]["eq"] == "quarterly"

            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_search_validation_errors(self, global_mosaics_handler):
        """Test search validation errors for invalid parameters."""
        # Test invalid temporal frequency
        with pytest.raises(ValueError, match="Invalid temporal frequency"):
            await global_mosaics_handler.search_by_temporal_frequency(
                "invalid_frequency"
            )

        # Test invalid mosaic type
        with pytest.raises(ValueError, match="Invalid mosaic type"):
            await global_mosaics_handler.search_by_mosaic_type("invalid_type")

        # Test invalid bands for mission
        with pytest.raises(ValueError, match="Invalid bands for sentinel-1"):
            await global_mosaics_handler.search_by_bands(["B02", "B03"], "sentinel-1")

    def test_synchronous_search_wrappers(
        self, global_mosaics_handler, mock_sentinel_2_quarterly_stac_response
    ):
        """Test synchronous wrapper methods for GLOBAL-MOSAICS searches."""
        with patch.object(
            global_mosaics_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_sentinel_2_quarterly_stac_response

            # Test search_by_temporal_frequency_sync
            products = global_mosaics_handler.search_by_temporal_frequency_sync(
                frequency="quarterly",
                product_types=["S2_CLOUDLESS"],
            )
            assert len(products) == 1

            # Test search_by_mosaic_type_sync
            products = global_mosaics_handler.search_by_mosaic_type_sync(
                mosaic_type="cloudless",
                temporal_frequencies=["quarterly"],
            )
            assert len(products) == 1

            # Test search_by_bands_sync
            products = global_mosaics_handler.search_by_bands_sync(
                bands=["B02", "B03"],
                mission="sentinel-2",
            )
            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_empty_search_results_handling(self, global_mosaics_handler):
        """Test handling of empty search results in GLOBAL-MOSAICS handler."""
        with patch.object(
            global_mosaics_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = STACItemCollection(
                type="FeatureCollection", features=[], links=[], context={}
            )

            products = await global_mosaics_handler.search_products(
                product_types=["S2_CLOUDLESS"]
            )

            assert products == []
            mock_search.assert_called_once()


class TestGlobalMosaicsCollectionTranslation:
    """Integration tests for GLOBAL-MOSAICS collection ID translation layer."""

    @pytest.mark.integration
    def test_global_mosaics_collection_translation_basic(self):
        """Test basic GLOBAL-MOSAICS collection name translation."""
        # Test GLOBAL-MOSAICS-specific collection translations
        assert translate_collection("global-mosaics") == "sentinel-2-global-mosaics"
        assert translate_collection("sentinel-1-mosaics") == "sentinel-1-global-mosaics"
        assert translate_collection("sentinel-2-mosaics") == "sentinel-2-global-mosaics"
        assert translate_collection("cloudless-mosaics") == "sentinel-2-global-mosaics"

    @pytest.mark.integration
    def test_global_mosaics_collection_validation_integration(self):
        """Test GLOBAL-MOSAICS collection validation against available collections."""
        translator = get_translator()

        # Set mock available GLOBAL-MOSAICS collections for testing
        mock_global_mosaics_collections = [
            "sentinel-1-global-mosaics",
            "sentinel-2-global-mosaics",
            "global-mosaics-sentinel-1-monthly",
            "global-mosaics-sentinel-2-quarterly",
        ]
        translator.set_available_collections(mock_global_mosaics_collections)

        # Test validation of GLOBAL-MOSAICS collections
        assert translator.is_valid_collection_id("sentinel-1-global-mosaics") is True
        assert translator.is_valid_collection_id("sentinel-2-global-mosaics") is True
        assert translator.is_valid_collection_id("global-mosaics-nonexistent") is False

    @pytest.mark.integration
    def test_global_mosaics_collection_with_handlers(self, global_mosaics_handler):
        """Test GLOBAL-MOSAICS collection translation integration with collection handlers."""
        # Verify handler uses the correct default collection ID
        assert global_mosaics_handler.collection_id == "sentinel-2-global-mosaics"

        # Test product type-specific collection ID determination
        assert (
            global_mosaics_handler.get_collection_id_for_product_type("S1_BACKSCATTER")
            == "sentinel-1-global-mosaics"
        )
        assert (
            global_mosaics_handler.get_collection_id_for_product_type("S2_CLOUDLESS")
            == "sentinel-2-global-mosaics"
        )
