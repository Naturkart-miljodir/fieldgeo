"""Integration tests for COP-DEM collection ID translation layer."""

import pytest

from cdse_download.collections.translator import get_translator, translate_collection
from tests.integration.common.cop_dem_fixtures import cop_dem_handler


class TestCOPDEMCollectionTranslationIntegration:
    """Integration tests for COP-DEM collection ID translation layer."""

    @pytest.mark.integration
    def test_cop_dem_collection_translation_basic(self):
        """Test basic COP-DEM collection name translation."""
        # Test COP-DEM-specific collection translations
        assert translate_collection("cop-dem") == "cop-dem-glo-30-dged"
        # Test that specific configurations are preserved
        assert translate_collection("cop-dem-eea-10-dged") == "cop-dem-eea-10-dged"
        assert translate_collection("cop-dem-glo-30-dged") == "cop-dem-glo-30-dged"
        assert translate_collection("cop-dem-glo-90-dted") == "cop-dem-glo-90-dted"

    @pytest.mark.integration
    def test_cop_dem_collection_validation_integration(self):
        """Test COP-DEM collection validation against available collections."""
        translator = get_translator()

        # Set mock available COP-DEM collections for testing
        mock_cop_dem_collections = [
            "cop-dem-eea-10-dged",
            "cop-dem-eea-10-insp",
            "cop-dem-glo-30-dged",
            "cop-dem-glo-30-dted",
            "cop-dem-glo-30-dged-r",
            "cop-dem-glo-30-dted-r",
            "cop-dem-glo-90-dged",
            "cop-dem-glo-90-dted",
        ]
        translator.set_available_collections(mock_cop_dem_collections)

        # Test validation of COP-DEM collections
        assert translator.is_valid_collection_id("cop-dem-eea-10-dged") is True
        assert translator.is_valid_collection_id("cop-dem-glo-30-dged") is True
        assert translator.is_valid_collection_id("cop-dem-glo-30-dged-r") is True
        assert translator.is_valid_collection_id("cop-dem-glo-90-dted") is True
        assert translator.is_valid_collection_id("cop-dem-nonexistent") is False

    @pytest.mark.integration
    def test_cop_dem_collection_with_handlers(self, cop_dem_handler):
        """Test COP-DEM collection translation integration with collection handlers."""
        # Test that COP-DEM handler works with translated collection IDs

        # Verify handler uses the correct default collection ID
        assert cop_dem_handler.collection_id == "cop-dem-glo-30-dged"

        # Test configuration-specific collection ID determination
        assert (
            cop_dem_handler.get_collection_id_for_configuration(
                resolution="10m", coverage="europe", format_type="dged"
            )
            == "cop-dem-eea-10-dged"
        )
        assert (
            cop_dem_handler.get_collection_id_for_configuration(
                resolution="30m", coverage="global", format_type="dged"
            )
            == "cop-dem-glo-30-dged"
        )
