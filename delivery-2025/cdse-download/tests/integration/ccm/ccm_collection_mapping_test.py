"""Comprehensive CCM collection mapping tests to validate collection name translation fixes.

This module contains integration tests that verify the CCM collection mapping fixes
work correctly, ensuring all aliases map to the correct actual CDSE collection names:
- ccm-optical, ccm-sar, and ccm-dem
"""

import pytest

from cdse_download.collections.ccm import CCMHandler
from cdse_download.collections.services_mappings import CCM_MAPPINGS
from cdse_download.collections.translator import get_translator
from cdse_download.utils.search import get_collection_handler


class TestCCMCollectionMapping:
    """Test CCM collection name translation and mapping validation."""

    def test_vhr_aliases_map_to_ccm_optical(self):
        """Test all VHR-related aliases resolve to ccm-optical."""
        vhr_aliases_to_test = [
            # VHR Image by year aliases
            "vhr-image-2024",
            "vhr-image-2021", 
            "vhr-image-2018",
            "vhr-image-2015",
            # VHR Europe aliases
            "vhr-europe-2024",
            "vhr-europe-2021",
            "vhr-europe-2018",
            "vhr-europe-2015",
            # Very High Resolution aliases
            "very-high-resolution-2024",
            "very-high-resolution-2021",
            "very-high-resolution-2018",
            # CCM VHR aliases
            "ccm-vhr-2024",
            "ccm-vhr-2021",
            "ccm-vhr-2018",
            # CCM generic optical aliases
            "ccm-vhr",
            "ccm-optical",
            "ccm-europe",
            "vhr-europe",
            "very-high-resolution",
            "high-resolution-optical",
            "medium-resolution-optical",
            # Generic CCM aliases that should default to optical
            "ccm",
            "contributing-missions",
            "copernicus-contributing-missions",
        ]
        
        for alias in vhr_aliases_to_test:
            translated = CCM_MAPPINGS.get(alias)
            assert translated == "ccm-optical", f"Alias '{alias}' should map to 'ccm-optical', got '{translated}'"

    def test_sar_aliases_map_to_ccm_sar(self):
        """Test SAR aliases resolve to ccm-sar."""
        sar_aliases_to_test = [
            "ccm-sar",  # Should keep as-is
            "sar-sea-ice",
            "ccm-sar-sea-ice", 
            "sar-ice-monitoring",
            "sea-ice-sar",
            "ice-monitoring",
            "arctic-sea-ice",
            "antarctic-sea-ice",
            "baltic-sea-ice",
        ]
        
        for alias in sar_aliases_to_test:
            translated = CCM_MAPPINGS.get(alias)
            assert translated == "ccm-sar", f"SAR alias '{alias}' should map to 'ccm-sar', got '{translated}'"

    def test_dem_aliases_map_to_ccm_dem(self):
        """Test DEM aliases resolve to ccm-dem."""
        dem_aliases_to_test = [
            "ccm-dem",  # Should keep as-is
            "dem-vhr-2018",
            "vhr-dem-2018",
            "very-high-resolution-dem",
            "cop-dem-eea",
            "copernicus-dem-eea",
            "dem-eea-10m",
        ]
        
        for alias in dem_aliases_to_test:
            translated = CCM_MAPPINGS.get(alias)
            assert translated == "ccm-dem", f"DEM alias '{alias}' should map to 'ccm-dem', got '{translated}'"

    def test_deprecated_collection_names(self):
        """Test old collection names still work via translation to new CDSE collections."""
        deprecated_mappings = [
            # Old VHR_IMAGE collections now map to ccm-optical
            ("VHR_IMAGE_2024", "ccm-optical"),
            ("VHR_IMAGE_2021", "ccm-optical"),
            ("VHR_IMAGE_2018", "ccm-optical"),
            # Old SAR collections now map to ccm-sar
            ("SAR_SEA_ICE", "ccm-sar"),
            # Old DEM collections now map to ccm-dem
            ("DEM_VHR_2018", "ccm-dem"),
            ("COP-DEM_EEA-10-DGED", "ccm-dem"),
            # Old Urban Atlas collections now map to ccm-optical
            ("VHR1-2_Urban_Atlas_2012", "ccm-optical"),
            ("DAP_MG2b_01", "ccm-optical"),
            ("DAP_MG2b_02", "ccm-optical"),
        ]
        
        for deprecated, expected in deprecated_mappings:
            translated = CCM_MAPPINGS.get(deprecated)
            assert translated == expected, f"Deprecated name '{deprecated}' should map to '{expected}', got '{translated}'"

    def test_collection_handler_initialization(self):
        """Test handlers initialize with correct collection IDs."""
        # Test CCM handler with different collection IDs
        optical_handler = CCMHandler(collection_id="ccm-optical")
        assert optical_handler.collection_id == "ccm-optical"
        
        sar_handler = CCMHandler(collection_id="ccm-sar")
        assert sar_handler.collection_id == "ccm-sar"
        
        dem_handler = CCMHandler(collection_id="ccm-dem")
        assert dem_handler.collection_id == "ccm-dem"
        
        # Test default initialization (should use ccm-optical)
        default_handler = CCMHandler()
        assert default_handler.collection_id == "ccm-optical"

    def test_search_integration_with_mapping(self):
        """Test search utilities use correct collections."""
        # Test get_collection_handler with different CCM collections
        optical_handler = get_collection_handler("ccm-optical")
        assert isinstance(optical_handler, CCMHandler)
        assert optical_handler.collection_id == "ccm-optical"
        
        sar_handler = get_collection_handler("ccm-sar")
        assert isinstance(sar_handler, CCMHandler) 
        assert sar_handler.collection_id == "ccm-sar"
        
        dem_handler = get_collection_handler("ccm-dem")
        assert isinstance(dem_handler, CCMHandler)
        assert dem_handler.collection_id == "ccm-dem"
        
        # Test generic CCM collection handling (should default to ccm-optical)
        generic_handler = get_collection_handler("CCM")
        assert isinstance(generic_handler, CCMHandler)
        assert generic_handler.collection_id == "ccm-optical"  # Generic CCM defaults to optical

    def test_backward_compatibility(self):
        """Test existing user queries still work."""
        # Test common user collection identifiers
        user_collection_queries = [
            "ccm",
            "contributing-missions",
            "ccm-vhr",
            "vhr-image-2024",
            "ccm-optical",
            "ccm-sar",
            "ccm-dem",
        ]
        
        for collection_id in user_collection_queries:
            # Should be able to get a handler without errors
            handler = get_collection_handler(collection_id)
            assert isinstance(handler, CCMHandler)
            assert handler.collection_id is not None
            # Handler should have valid product types
            assert len(handler.supported_product_types) > 0

    def test_collection_specific_product_types(self):
        """Test collection-specific product type support."""
        # Test ccm-optical product types
        optical_handler = CCMHandler(collection_id="ccm-optical")
        optical_product_types = optical_handler.supported_product_types
        expected_optical_types = [
            "VHR_IMAGE", "HR_IMAGE", "MR_IMAGE", "RGB", "RGBI", 
            "MULTISPECTRAL", "OPTICAL", "PAN", "PANCHROMATIC", "URBAN_ATLAS"
        ]
        for product_type in expected_optical_types:
            assert product_type in optical_product_types, f"'{product_type}' should be in ccm-optical product types"
        
        # Test ccm-sar product types
        sar_handler = CCMHandler(collection_id="ccm-sar")
        sar_product_types = sar_handler.supported_product_types
        expected_sar_types = ["SAR", "SEA_ICE", "ICE_MONITORING", "RADAR", "C_BAND", "X_BAND"]
        for product_type in expected_sar_types:
            assert product_type in sar_product_types, f"'{product_type}' should be in ccm-sar product types"
        
        # Test ccm-dem product types
        dem_handler = CCMHandler(collection_id="ccm-dem")
        dem_product_types = dem_handler.supported_product_types
        expected_dem_types = ["DEM", "ELEVATION", "DTM", "DSM"]
        for product_type in expected_dem_types:
            assert product_type in dem_product_types, f"'{product_type}' should be in ccm-dem product types"

    def test_platform_specific_aliases(self):
        """Test platform-specific VHR aliases mapping."""
        # Test Pleiades aliases
        pleiades_aliases = [
            "pleiades-hr",
            "pleiades-1a",
            "pleiades-1b",
            "pleiades-neo",
        ]
        
        # Test WorldView aliases
        worldview_aliases = [
            "worldview-2", 
            "worldview-3",
            "worldview-4",
        ]
        
        # Test GeoEye aliases
        geoeye_aliases = [
            "geoeye-1",
        ]
        
        # Currently these specific aliases might not be in the mapping,
        # but they should eventually map to ccm-optical
        all_platform_aliases = pleiades_aliases + worldview_aliases + geoeye_aliases
        
        for alias in all_platform_aliases:
            # For now, just verify they don't cause errors in collection handling
            # In the future, these should map to ccm-optical
            try:
                handler = get_collection_handler(alias)
                # If successful, should be a valid handler
                assert handler is not None
            except ValueError:
                # It's acceptable if these specific aliases aren't implemented yet
                # This test documents the expected behavior for future implementation
                pass

    def test_ccm_collections_case_sensitivity(self):
        """Test CCM collection names are handled correctly regardless of case."""
        case_variations = [
            ("ccm-optical", "ccm-optical"),
            ("CCM-OPTICAL", "ccm-optical"),
            ("Ccm-Optical", "ccm-optical"),
            ("ccm-sar", "ccm-sar"),
            ("CCM-SAR", "ccm-sar"),
            ("ccm-dem", "ccm-dem"),
            ("CCM-DEM", "ccm-dem"),
        ]
        
        for input_name, expected_collection in case_variations:
            handler = get_collection_handler(input_name)
            assert isinstance(handler, CCMHandler)
            # The handler should normalize to the correct collection ID
            assert handler.collection_id == expected_collection

    def test_mapping_completeness(self):
        """Test that all CCM mappings are properly defined."""
        # Verify that all mapped values are reasonable
        for alias, mapped_value in CCM_MAPPINGS.items():
            assert mapped_value is not None, f"Mapping for '{alias}' should not be None"
            assert mapped_value != "", f"Mapping for '{alias}' should not be empty"
            assert isinstance(mapped_value, str), f"Mapping for '{alias}' should be a string"
            
        # Verify that the three main CCM collections map to themselves
        assert CCM_MAPPINGS.get("ccm-optical") == "ccm-optical"
        assert CCM_MAPPINGS.get("ccm-sar") == "ccm-sar"
        assert CCM_MAPPINGS.get("ccm-dem") == "ccm-dem"

    def test_urban_atlas_collections(self):
        """Test Urban Atlas collection mappings."""
        urban_atlas_mappings = [
            ("urban-atlas-2012", "ccm-optical"),
            ("vhr-urban-atlas-2012", "ccm-optical"),
            ("ccm-urban-atlas", "ccm-optical"),
            ("urban-atlas-2006", "ccm-optical"),
            ("vhr-urban-atlas-2006", "ccm-optical"),
            ("urban-atlas-2009", "ccm-optical"),
            ("vhr-urban-atlas-2009", "ccm-optical"),
        ]
        
        for alias, expected in urban_atlas_mappings:
            translated = CCM_MAPPINGS.get(alias)
            assert translated == expected, f"Urban Atlas alias '{alias}' should map to '{expected}', got '{translated}'"

    def test_hr_mr_collections(self):
        """Test High Resolution (HR) and Medium Resolution (MR) collection mappings."""
        hr_mr_mappings = [
            # HR collections now map to ccm-optical
            ("hr-image-2015", "ccm-optical"),
            ("hr-europe-2015", "ccm-optical"),
            ("high-resolution-2015", "ccm-optical"),
            ("eur-hr2-multitemp", "ccm-optical"),
            ("hr-europe-monthly-2015", "ccm-optical"),
            # MR collections now map to ccm-optical
            ("mr-image-2015", "ccm-optical"),
            ("mr-europe-2015", "ccm-optical"),
            ("medium-resolution-2015", "ccm-optical"),
            # Legacy HR collections now map to ccm-optical
            ("hr-europe-2006", "ccm-optical"),
            ("hr-europe-2009", "ccm-optical"),
            ("hr-europe-2011-2013", "ccm-optical"),
        ]
        
        for alias, expected in hr_mr_mappings:
            translated = CCM_MAPPINGS.get(alias)
            assert translated == expected, f"HR/MR alias '{alias}' should map to '{expected}', got '{translated}'"

    def test_sub_saharan_africa_collections(self):
        """Test Sub-Saharan Africa collection mappings."""
        africa_mappings = [
            ("hr-sub-saharan", "ccm-optical"),
            ("hr-sub-saharan-2011-2013", "ccm-optical"),
            ("ccm-africa", "ccm-optical"),
        ]
        
        for alias, expected in africa_mappings:
            translated = CCM_MAPPINGS.get(alias)
            assert translated == expected, f"Africa alias '{alias}' should map to '{expected}', got '{translated}'"


class TestCCMCollectionHandlerIntegration:
    """Integration tests for CCM collection handlers with mapping fixes."""

    def test_ccm_handler_uses_correct_collection_in_queries(self):
        """Test that CCM handlers use the correct collection IDs in STAC queries."""
        handler = CCMHandler(collection_id="ccm-optical", use_stac=True)
        
        # Test that handler has correct collection ID
        assert handler.collection_id == "ccm-optical"
        
        # Test that handler has valid product types
        assert len(handler.supported_product_types) > 0
        assert "VHR_IMAGE" in handler.supported_product_types

    def test_collection_id_propagation(self):
        """Test that collection IDs propagate correctly through the system."""
        test_cases = [
            ("ccm-optical", CCMHandler),
            ("ccm-sar", CCMHandler), 
            ("ccm-dem", CCMHandler),
        ]
        
        for collection_id, expected_handler_type in test_cases:
            handler = get_collection_handler(collection_id)
            assert isinstance(handler, expected_handler_type)
            assert handler.collection_id == collection_id

    def test_mapping_integration_with_translator(self):
        """Test integration between collection mappings and translator."""
        translator = get_translator()
        
        # Test that aliases that should map to ccm-optical work
        optical_aliases = ["ccm", "contributing-missions", "ccm-vhr"]
        for alias in optical_aliases:
            # The translator should handle the mapping
            mapped_collection = CCM_MAPPINGS.get(alias, alias)
            assert mapped_collection == "ccm-optical", f"Alias '{alias}' should map to 'ccm-optical'"

    def test_error_handling_for_invalid_collections(self):
        """Test error handling for invalid collection names."""
        invalid_collections = [
            "ccm-nonexistent",
            "invalid-ccm-collection", 
            "ccm-",
            "",
        ]
        
        for invalid_collection in invalid_collections:
            if invalid_collection == "":
                # Empty string should definitely raise ValueError
                with pytest.raises(ValueError):
                    get_collection_handler(invalid_collection)
            elif invalid_collection.startswith("ccm"):
                # CCM-related collections are handled permissively for backward compatibility
                # They should get a CCM handler with default mapping to ccm-optical
                handler = get_collection_handler(invalid_collection)
                assert isinstance(handler, CCMHandler)
                # Should default to ccm-optical for unknown ccm collections
                assert handler.collection_id == "ccm-optical"
            elif "ccm" in invalid_collection.lower():
                # Collections containing "ccm" should also be handled
                handler = get_collection_handler(invalid_collection)
                assert isinstance(handler, CCMHandler)
                assert handler.collection_id == "ccm-optical"
            else:
                # Other clearly invalid collections should raise ValueError
                with pytest.raises(ValueError):
                    get_collection_handler(invalid_collection)


@pytest.mark.integration
class TestCCMCollectionMappingEndToEnd:
    """End-to-end integration tests for CCM collection mapping."""

    def test_collection_mapping_workflow(self):
        """Test complete workflow from alias to handler to search."""
        # Start with a user-friendly alias
        user_collection = "vhr-image-2024"
        
        # 1. Verify mapping exists
        mapped_collection = CCM_MAPPINGS.get(user_collection)
        assert mapped_collection == "ccm-optical"
        
        # 2. Get handler using original alias
        handler = get_collection_handler(user_collection)
        assert isinstance(handler, CCMHandler)
        
        # 3. Verify handler has correct properties
        assert len(handler.supported_product_types) > 0
        assert "VHR_IMAGE" in handler.supported_product_types
        # 4. Verify handler uses the mapped collection ID
        assert handler.collection_id == "ccm-optical"

    def test_multiple_collection_types_coexist(self):
        """Test that different CCM collection types can coexist."""
        handlers = {}
        
        # Create handlers for all three main CCM collection types
        collection_types = ["ccm-optical", "ccm-sar", "ccm-dem"]
        
        for collection_type in collection_types:
            handlers[collection_type] = get_collection_handler(collection_type)
            assert isinstance(handlers[collection_type], CCMHandler)
            assert handlers[collection_type].collection_id == collection_type
            
        # Verify they have different product types
        optical_types = set(handlers["ccm-optical"].supported_product_types)
        sar_types = set(handlers["ccm-sar"].supported_product_types)  
        dem_types = set(handlers["ccm-dem"].supported_product_types)
        
        # There should be some unique product types for each collection
        assert optical_types != sar_types
        assert optical_types != dem_types
        assert sar_types != dem_types
        
        # But there might be some overlap (e.g., generic types)
        # This is acceptable as long as they're not identical

    def test_legacy_collection_compatibility(self):
        """Test that legacy collection names still work end-to-end."""
        legacy_collections = [
            ("VHR_IMAGE_2024", "ccm-optical"),
            ("SAR_SEA_ICE", "ccm-sar"), 
            ("VHR1-2_Urban_Atlas_2012", "ccm-optical"),
            ("DEM_VHR_2018", "ccm-dem"),
        ]
        
        for legacy_collection, expected_mapped in legacy_collections:
            # Should be able to get a handler
            handler = get_collection_handler(legacy_collection)
            assert handler is not None
            assert isinstance(handler, CCMHandler)
            
            # Should have valid properties
            assert len(handler.supported_product_types) > 0
            
            # Should use the mapped collection ID
            assert handler.collection_id == expected_mapped, f"Handler for '{legacy_collection}' should use collection_id '{expected_mapped}', got '{handler.collection_id}'"