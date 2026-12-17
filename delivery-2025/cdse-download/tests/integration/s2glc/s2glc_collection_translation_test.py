"""Integration tests for S2GLC collection ID translation layer."""

import pytest

from cdse_download.collections.s2glc import S2GLCHandler
from cdse_download.collections.translator import get_translator, translate_collection


class TestS2GLCCollectionTranslationIntegration:
    """Integration tests for S2GLC collection ID translation layer."""

    @pytest.mark.integration
    def test_s2glc_collection_translation_basic(self):
        """Test basic S2GLC collection name translation."""
        # Test S2GLC-specific collection translations
        assert translate_collection("s2glc") == "S2GLC"
        assert translate_collection("S2GLC") == "S2GLC"

    @pytest.mark.integration
    def test_s2glc_collection_validation_integration(self):
        """Test S2GLC collection validation against available collections."""
        translator = get_translator()

        # Set mock available S2GLC collections for testing
        mock_s2glc_collections = [
            "S2GLC",
            "s2glc-europe-10m-2017-v1",
            "s2glc-poland-10m-2019-2021-v1",
            "s2glc-poland-10m-2020-v1",
        ]
        translator.set_available_collections(mock_s2glc_collections)

        # Test validation of S2GLC collections
        assert translator.is_valid_collection_id("S2GLC") is True
        assert translator.is_valid_collection_id("s2glc-europe-10m-2017-v1") is True
        assert (
            translator.is_valid_collection_id("s2glc-poland-10m-2019-2021-v1") is True
        )
        assert (
            translator.is_valid_collection_id("s2glc-nonexistent-collection") is False
        )

    @pytest.mark.integration
    def test_s2glc_collection_with_handlers(self):
        """Test S2GLC collection translation integration with collection handlers."""
        # Test that S2GLC handler works with translated collection IDs
        s2glc_handler = S2GLCHandler(use_stac=True)

        # Verify handler uses the correct default collection ID
        assert s2glc_handler.collection_id == "S2GLC"

        # Test product type-specific collection ID determination
        assert s2glc_handler.get_collection_id_for_product_type("S2GLC_LC") == "S2GLC"
        assert s2glc_handler.get_collection_id_for_product_type("LAND_COVER") == "S2GLC"
