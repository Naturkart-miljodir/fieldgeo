"""Integration tests for CLMS collection ID translation layer."""

import pytest

from cdse_download.collections.clms import CLMSHandler
from cdse_download.collections.translator import get_translator
from cdse_download.collections.translator import translate_collection


class TestCLMSCollectionTranslationIntegration:
    """Integration tests for CLMS collection ID translation layer."""

    @pytest.mark.integration
    def test_clms_collection_translation_basic(self):
        """Test basic CLMS collection name translation."""
        # Test CLMS-specific collection translations
        assert translate_collection("clms") == "clms-global-lc"
        # Note: These specific mappings may not exist in the translator yet
        # The translator currently maps 'clms-land-cover' to 'clms-global-lc'
        assert translate_collection("clms-land-cover") == "clms-global-lc"

    @pytest.mark.integration
    def test_clms_collection_validation_integration(self):
        """Test CLMS collection validation against available collections."""
        translator = get_translator()

        # Set mock available CLMS collections for testing
        mock_clms_collections = [
            "clms-global-lc",
            "clms-lc-global-100m-yearly-v3",
            "clms-lcm-global-10m-yearly-v1",
            "clms-ndvi-global-300m-10daily-v2",
            "clms-lai-global-300m-10daily-v2",
            "clms-fapar-global-300m-10daily-v2",
            "clms-sce-europe-500m-daily-v1",
            "clms-sce-northernhemisphere-1km-daily-v1",
            "clms-wb-global-300m-monthly-v2",
            "clms-lst-global-1km-10daily-v2",
        ]
        translator.set_available_collections(mock_clms_collections)

        # Test validation of CLMS collections
        assert translator.is_valid_collection_id("clms-global-lc") is True
        assert (
            translator.is_valid_collection_id("clms-lc-global-100m-yearly-v3") is True
        )
        assert (
            translator.is_valid_collection_id("clms-ndvi-global-300m-10daily-v2")
            is True
        )
        assert translator.is_valid_collection_id("clms-nonexistent-collection") is False

    @pytest.mark.integration
    def test_clms_collection_with_handlers(self):
        """Test CLMS collection translation integration with collection handlers."""
        # Test that CLMS handler works with translated collection IDs
        clms_handler = CLMSHandler(use_stac=True)

        # Verify handler uses the correct default collection ID
        assert clms_handler.collection_id == "clms-global-lc"

        # Test product type-specific collection ID determination
        assert (
            clms_handler.get_collection_id_for_product_type("LC_GLOBAL")
            == "clms-lc-global-100m-yearly-v3"
        )
        assert (
            clms_handler.get_collection_id_for_product_type("NDVI_GLOBAL")
            == "clms-ndvi-global-300m-10daily-v2"
        )
