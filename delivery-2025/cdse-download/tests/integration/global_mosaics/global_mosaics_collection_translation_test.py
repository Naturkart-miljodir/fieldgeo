"""Integration tests for GLOBAL-MOSAICS collection ID translation layer."""

import pytest

from cdse_download.collections.global_mosaics import GlobalMosaicsHandler
from cdse_download.collections.translator import get_translator
from cdse_download.collections.translator import translate_collection


class TestGlobalMosaicsCollectionTranslationIntegration:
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
    def test_global_mosaics_collection_with_handlers(self):
        """Test GLOBAL-MOSAICS collection translation integration with collection handlers."""
        # Test that GLOBAL-MOSAICS handler works with translated collection IDs
        global_mosaics_handler = GlobalMosaicsHandler(use_stac=True)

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
