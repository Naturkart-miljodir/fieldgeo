"""Tests for collection ID translation functionality."""

import pytest

from cdse_download.collections.translator import CollectionTranslator
from cdse_download.collections.translator import get_collection_for_product_type
from cdse_download.collections.translator import translate_collection
from cdse_download.collections.translator import translate_collection_with_product_type
from cdse_download.collections.translator import translate_multiple_collections


class TestCollectionTranslator:
    """Test cases for CollectionTranslator class."""

    def test_basic_translation(self):
        """Test basic collection name translation."""
        translator = CollectionTranslator()

        # Test mission-level names
        assert translator.translate("sentinel-2") == "sentinel-2-l2a"
        assert translator.translate("s2") == "sentinel-2-l2a"
        assert translator.translate("SENTINEL-2") == "sentinel-2-l2a"
        assert translator.translate("sentinel-1") == "sentinel-1-grd"
        assert translator.translate("s1") == "sentinel-1-grd"

        # Test specific collection IDs
        assert translator.translate("sentinel-2-l2a") == "sentinel-2-l2a"
        assert translator.translate("sentinel-2-l1c") == "sentinel-2-l1c"
        assert translator.translate("sentinel-1-grd") == "sentinel-1-grd"

    def test_product_type_translation(self):
        """Test product type-based translation."""
        translator = CollectionTranslator()

        # Test Sentinel-2 product types
        assert (
            translator.translate_with_product_type("sentinel-2", "L2A")
            == "sentinel-2-l2a"
        )
        assert translator.translate_with_product_type("s2", "L1C") == "sentinel-2-l1c"

        # Test Sentinel-1 product types
        assert (
            translator.translate_with_product_type("sentinel-1", "GRD")
            == "sentinel-1-grd"
        )
        assert translator.translate_with_product_type("s1", "GRD") == "sentinel-1-grd"

        # Test direct product type mapping
        assert (
            translator.translate_with_product_type("unknown", "L2A") == "sentinel-2-l2a"
        )
        assert (
            translator.translate_with_product_type("unknown", "GRD") == "sentinel-1-grd"
        )

    def test_multiple_translation(self):
        """Test multiple collection translation."""
        translator = CollectionTranslator()

        input_names = ["sentinel-2", "s1", "landsat-8"]
        expected = ["sentinel-2-l2a", "sentinel-1-grd", "landsat-8-l1"]

        result = translator.translate_multiple(input_names)
        assert result == expected

    def test_case_insensitive_translation(self):
        """Test case-insensitive translation."""
        translator = CollectionTranslator()

        # Test various case combinations
        assert translator.translate("SENTINEL-2") == "sentinel-2-l2a"
        assert translator.translate("Sentinel-2") == "sentinel-2-l2a"
        assert translator.translate("sentinel-2") == "sentinel-2-l2a"
        assert translator.translate("S2") == "sentinel-2-l2a"
        assert translator.translate("s2") == "sentinel-2-l2a"

    def test_product_type_mapping(self):
        """Test product type to collection mapping."""
        translator = CollectionTranslator()

        # Test Sentinel-2 product types
        assert translator.get_collection_for_product_type("L2A") == "sentinel-2-l2a"
        assert translator.get_collection_for_product_type("L1C") == "sentinel-2-l1c"

        # Test Sentinel-1 product types
        assert translator.get_collection_for_product_type("GRD") == "sentinel-1-grd"
        assert translator.get_collection_for_product_type("SLC") == "sentinel-1-grd"

        # Test Sentinel-3 product types
        assert (
            translator.get_collection_for_product_type("OL_1_EFR")
            == "sentinel-3-olci-1-efr-nrt"
        )
        assert (
            translator.get_collection_for_product_type("SL_1_RBT")
            == "sentinel-3-sl-1-rbt-nrt"
        )

        # Test Sentinel-5P product types
        assert (
            translator.get_collection_for_product_type("L2__NO2___")
            == "sentinel-5p-l2-no2-offl"
        )
        assert (
            translator.get_collection_for_product_type("L2__O3____")
            == "sentinel-5p-l2-o3-offl"
        )

        # Test Landsat product types
        assert translator.get_collection_for_product_type("L1TP") == "landsat-8-l1"
        assert translator.get_collection_for_product_type("L2SP") == "landsat-8-l2"

    def test_invalid_collection_names(self):
        """Test handling of invalid collection names."""
        translator = CollectionTranslator()

        # Test invalid collection names
        with pytest.raises(ValueError):
            translator.translate("invalid-collection")

        with pytest.raises(ValueError):
            translator.translate("unknown-mission")

        with pytest.raises(ValueError):
            translator.translate("")

    def test_mission_collections(self):
        """Test getting collections for specific missions."""
        translator = CollectionTranslator()

        # Test Sentinel-2 collections
        s2_collections = translator.get_collections_for_mission("sentinel-2")
        assert "sentinel-2-l2a" in s2_collections
        assert "sentinel-2-l1c" in s2_collections

        # Test Sentinel-1 collections
        s1_collections = translator.get_collections_for_mission("sentinel-1")
        assert "sentinel-1-grd" in s1_collections

        # Test Landsat collections
        landsat_collections = translator.get_collections_for_mission("landsat-8")
        assert "landsat-8-l1" in landsat_collections
        assert "landsat-8-l2" in landsat_collections

    def test_odata_legacy_mappings(self):
        """Test OData legacy collection name mappings."""
        translator = CollectionTranslator()

        # Test OData legacy names
        assert translator.translate("SENTINEL-1") == "sentinel-1-grd"
        assert translator.translate("SENTINEL-2") == "sentinel-2-l2a"
        assert translator.translate("SENTINEL-3") == "sentinel-3-olci-1-efr-nrt"
        assert translator.translate("SENTINEL-5P") == "sentinel-5p-l2-no2-offl"
        assert translator.translate("LANDSAT-8") == "landsat-8-l1"
        assert translator.translate("LANDSAT_8") == "landsat-8-l1"

    def test_utility_methods(self):
        """Test utility methods."""
        translator = CollectionTranslator()

        # Test getting all supported names
        supported_names = translator.get_all_supported_names()
        assert isinstance(supported_names, list)
        assert len(supported_names) > 0
        assert "sentinel-2" in supported_names
        assert "s2" in supported_names

        # Test getting all collection IDs
        collection_ids = translator.get_all_collection_ids()
        assert isinstance(collection_ids, list)
        assert len(collection_ids) > 0
        assert "sentinel-2-l2a" in collection_ids
        assert "sentinel-1-grd" in collection_ids

        # Test mission detection
        assert translator.get_mission_for_collection("sentinel-2-l2a") == "sentinel-2"
        assert translator.get_mission_for_collection("sentinel-1-grd") == "sentinel-1"
        assert translator.get_mission_for_collection("landsat-8-l1") == "landsat-8"


class TestGlobalFunctions:
    """Test global translation functions."""

    def test_translate_collection_function(self):
        """Test translate_collection global function."""
        assert translate_collection("sentinel-2") == "sentinel-2-l2a"
        assert translate_collection("s1") == "sentinel-1-grd"
        assert translate_collection("landsat-8") == "landsat-8-l1"

    def test_translate_collection_with_product_type_function(self):
        """Test translate_collection_with_product_type global function."""
        assert (
            translate_collection_with_product_type("sentinel-2", "L1C")
            == "sentinel-2-l1c"
        )
        assert translate_collection_with_product_type("s1", "GRD") == "sentinel-1-grd"
        assert (
            translate_collection_with_product_type("unknown", "L2A") == "sentinel-2-l2a"
        )

    def test_translate_multiple_collections_function(self):
        """Test translate_multiple_collections global function."""
        input_names = ["sentinel-2", "s1", "landsat-8"]
        expected = ["sentinel-2-l2a", "sentinel-1-grd", "landsat-8-l1"]

        result = translate_multiple_collections(input_names)
        assert result == expected

    def test_get_collection_for_product_type_function(self):
        """Test get_collection_for_product_type global function."""
        assert get_collection_for_product_type("L2A") == "sentinel-2-l2a"
        assert get_collection_for_product_type("GRD") == "sentinel-1-grd"
        assert (
            get_collection_for_product_type("OL_1_EFR") == "sentinel-3-olci-1-efr-nrt"
        )
        assert (
            get_collection_for_product_type("L2__NO2___") == "sentinel-5p-l2-no2-offl"
        )
        assert get_collection_for_product_type("L1TP") == "landsat-8-l1"
        assert get_collection_for_product_type("UNKNOWN") is None


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_input(self):
        """Test handling of empty input."""
        translator = CollectionTranslator()

        with pytest.raises(ValueError):
            translator.translate("")

        with pytest.raises(ValueError):
            translator.translate("   ")

    def test_whitespace_handling(self):
        """Test handling of whitespace in collection names."""
        translator = CollectionTranslator()

        # Test leading/trailing whitespace
        assert translator.translate("  sentinel-2  ") == "sentinel-2-l2a"
        assert translator.translate("\tsentinel-2\t") == "sentinel-2-l2a"
        assert translator.translate("\nsentinel-2\n") == "sentinel-2-l2a"

    def test_already_valid_collection_ids(self):
        """Test that valid collection IDs are returned unchanged."""
        translator = CollectionTranslator()

        # Test that already valid collection IDs pass through unchanged
        assert translator.translate("sentinel-2-l2a") == "sentinel-2-l2a"
        assert translator.translate("sentinel-1-grd") == "sentinel-1-grd"
        assert translator.translate("landsat-8-l1") == "landsat-8-l1"

    def test_looks_like_collection_id(self):
        """Test detection of collection ID-like strings."""
        translator = CollectionTranslator()

        # Test strings that look like collection IDs but aren't in our mappings
        # These should be returned as-is
        assert translator.translate("sentinel-2-custom") == "sentinel-2-custom"
        assert translator.translate("landsat-10-l1") == "landsat-10-l1"
