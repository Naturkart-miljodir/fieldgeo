"""Collection ID translation system for CDSE data products.

This module provides centralized translation between user-friendly collection names
and official CDSE collection IDs. It supports both mission-level names (e.g., "sentinel-2")
and specific collection names (e.g., "sentinel-2-l2a").

Features:
- Case-insensitive translation
- Mission-level and product-level mappings
- Validation against available CDSE collections
- Backward compatibility with existing collection IDs
- Auto-detection of collection IDs from product types

This refactored version uses modular mapping imports for better maintainability.
"""

from loguru import logger

# Import all mapping modules
from .copernicus_mappings import (
    CLMS_MAPPINGS,
    COP_DEM_MAPPINGS,
    GLOBAL_MOSAICS_MAPPINGS,
    S2GLC_MAPPINGS,
)
from .landsat_mappings import LANDSAT_MAPPINGS
from .legacy_mappings import (
    HISTORICAL_MAPPINGS,
    ODATA_LEGACY_MAPPINGS,
    PRODUCT_TYPE_MAPPINGS,
)
from .mission_mappings import MISSION_MAPPINGS
from .sentinel_mappings import (
    SENTINEL1_MAPPINGS,
    SENTINEL2_MAPPINGS,
    SENTINEL3_MAPPINGS,
    SENTINEL5P_MAPPINGS,
    SENTINEL6_MAPPINGS,
)
from .services_mappings import (
    CAMS_MAPPINGS,
    CCM_MAPPINGS,
    CEMS_MAPPINGS,
    CMEMS_MAPPINGS,
)
from .translator_utilities import (
    build_combined_mappings,
    get_all_collection_ids,
    get_all_supported_names,
    get_collections_for_mission,
    get_mission_for_collection,
    get_supported_names_sample,
    looks_like_collection_id,
    normalize_collection_name,
    validate_collection_id,
)


class CollectionTranslator:
    """Centralized collection ID translation system for CDSE collections."""

    def __init__(self, available_collections: list[str] | None = None):
        """Initialize collection translator.

        Args:
            available_collections: List of available collection IDs from CDSE
        """
        self.available_collections = available_collections

        # Build combined mappings from all modular mappings
        self._combined_mappings = build_combined_mappings(
            [
                MISSION_MAPPINGS,
                SENTINEL1_MAPPINGS,
                SENTINEL2_MAPPINGS,
                SENTINEL3_MAPPINGS,
                SENTINEL5P_MAPPINGS,
                SENTINEL6_MAPPINGS,
                LANDSAT_MAPPINGS,
                COP_DEM_MAPPINGS,
                CLMS_MAPPINGS,
                S2GLC_MAPPINGS,
                GLOBAL_MOSAICS_MAPPINGS,
                CCM_MAPPINGS,
                CEMS_MAPPINGS,
                CMEMS_MAPPINGS,
                CAMS_MAPPINGS,
                HISTORICAL_MAPPINGS,
                ODATA_LEGACY_MAPPINGS,
            ]
        )

    def translate(self, collection_name: str) -> str:
        """Translate user-friendly collection name to CDSE collection ID.

        Args:
            collection_name: User-provided collection name (case-insensitive)

        Returns:
            CDSE collection ID

        Raises:
            ValueError: If collection name cannot be translated
        """
        if not collection_name:
            raise ValueError("Collection name cannot be empty")

        original_name = collection_name
        # Normalize to lowercase for case-insensitive matching
        normalized_name = normalize_collection_name(collection_name)

        logger.debug(
            f"Translating collection name: '{original_name}' -> '{normalized_name}'"
        )

        # Check if it's already a valid CDSE collection ID
        if self._is_valid_collection_id(collection_name):
            logger.debug(
                f"Collection '{collection_name}' is already a valid CDSE collection ID"
            )
            return collection_name

        # Check combined mappings
        if normalized_name in self._combined_mappings:
            translated_id = self._combined_mappings[normalized_name]
            logger.debug(f"Found mapping: '{normalized_name}' -> '{translated_id}'")
            return translated_id

        # Check if it's a CDSE collection ID format but not in our mappings
        if looks_like_collection_id(collection_name):
            logger.debug(
                f"Collection '{collection_name}' looks like a CDSE collection ID, using as-is"
            )
            return collection_name

        # Failed to translate
        raise ValueError(
            f"Unknown collection name: '{original_name}'. "
            f"Supported names include: {get_supported_names_sample()}"
        )

    def translate_with_product_type(
        self, collection_name: str, product_type: str | None = None
    ) -> str:
        """Translate collection name with product type context.

        Args:
            collection_name: User-provided collection name
            product_type: Product type to help with translation

        Returns:
            CDSE collection ID

        Raises:
            ValueError: If collection name cannot be translated
        """
        # First try direct product type mapping
        if product_type:
            product_type_upper = product_type.upper()
            if product_type_upper in PRODUCT_TYPE_MAPPINGS:
                collection_id = PRODUCT_TYPE_MAPPINGS[product_type_upper]
                logger.debug(
                    f"Translated using product type: '{product_type}' -> '{collection_id}'"
                )
                return collection_id

        # Try adding product type context to collection name
        if product_type and collection_name:
            # For cases like collection="sentinel-2", product_type="L2A"
            enhanced_name = f"{collection_name}-{product_type.lower()}"
            try:
                return self.translate(enhanced_name)
            except ValueError:
                # If enhanced name fails, continue with original collection name
                pass

        # Fall back to regular translation
        return self.translate(collection_name)

    def translate_multiple(self, collection_names: list[str]) -> list[str]:
        """Translate multiple collection names.

        Args:
            collection_names: List of user-provided collection names

        Returns:
            List of CDSE collection IDs

        Raises:
            ValueError: If any collection name cannot be translated
        """
        return [self.translate(name) for name in collection_names]

    def get_collection_for_product_type(self, product_type: str) -> str | None:
        """Get collection ID for a specific product type.

        Args:
            product_type: Product type (e.g., 'L2A', 'GRD', 'OL_1_EFR')

        Returns:
            CDSE collection ID or None if not found
        """
        product_type_upper = product_type.upper()
        return PRODUCT_TYPE_MAPPINGS.get(product_type_upper)

    def is_valid_collection_id(self, collection_id: str) -> bool:
        """Check if a collection ID is valid.

        Args:
            collection_id: Collection ID to validate

        Returns:
            True if valid, False otherwise
        """
        return self._is_valid_collection_id(collection_id)

    def _is_valid_collection_id(self, collection_id: str) -> bool:
        """Internal method to check if collection ID is valid."""
        return validate_collection_id(
            collection_id, self.available_collections, self._combined_mappings
        )

    def get_all_supported_names(self) -> list[str]:
        """Get all supported collection names."""
        return get_all_supported_names(self._combined_mappings)

    def get_all_collection_ids(self) -> list[str]:
        """Get all known CDSE collection IDs."""
        return get_all_collection_ids(self._combined_mappings)

    def get_mission_for_collection(self, collection_id: str) -> str | None:
        """Get mission name for a collection ID.

        Args:
            collection_id: CDSE collection ID

        Returns:
            Mission name (e.g., 'sentinel-1', 'landsat-8', 'clms') or None
        """
        return get_mission_for_collection(collection_id)

    def get_collections_for_mission(self, mission: str) -> list[str]:
        """Get all collection IDs for a mission.

        Args:
            mission: Mission name (e.g., 'sentinel-1', 'landsat-8', 'clms')

        Returns:
            List of collection IDs for the mission
        """
        return get_collections_for_mission(mission, self._combined_mappings)

    def set_available_collections(self, collections: list[str]) -> None:
        """Set available collections for validation.

        Args:
            collections: List of available collection IDs from CDSE
        """
        self.available_collections = collections
        logger.info(f"Set {len(collections)} available collections for validation")

    def add_processing_mode_variants(
        self, base_collection: str, processing_modes: list[str]
    ) -> dict[str, str]:
        """Add processing mode variants for a collection.

        Args:
            base_collection: Base collection ID
            processing_modes: List of processing modes (e.g., ['nrt', 'stc', 'ntc'])

        Returns:
            Dictionary of new mappings added
        """
        new_mappings = {}
        for mode in processing_modes:
            variant_name = f"{base_collection}-{mode}"
            new_mappings[variant_name] = variant_name
            # Add short aliases
            if base_collection.startswith("sentinel-"):
                short_name = base_collection.replace("sentinel-", "s")
                new_mappings[f"{short_name}-{mode}"] = variant_name

        # Add to combined mappings
        self._combined_mappings.update(new_mappings)
        return new_mappings

    def add_product_type_variants(
        self, mission: str, product_types: list[str]
    ) -> dict[str, str]:
        """Add product type variants for a mission.

        Args:
            mission: Mission name (e.g., 'sentinel-3')
            product_types: List of product types

        Returns:
            Dictionary of new mappings added
        """
        new_mappings = {}
        for product_type in product_types:
            # Create collection ID from mission and product type
            collection_id = f"{mission}-{product_type.lower()}"
            new_mappings[collection_id] = collection_id

            # Add to product type mappings
            PRODUCT_TYPE_MAPPINGS[product_type.upper()] = collection_id

        # Add to combined mappings
        self._combined_mappings.update(new_mappings)
        return new_mappings

    def generate_sentinel3_sral_variants(
        self, base_products: list[str], processing_modes: list[str]
    ) -> dict[str, str]:
        """Generate Sentinel-3 SRAL variant mappings.

        Args:
            base_products: Base SRAL products (e.g., ['sra', 'lan', 'wat'])
            processing_modes: Processing modes (e.g., ['nrt', 'ntc'])

        Returns:
            Dictionary of new mappings added
        """
        new_mappings = {}
        for product in base_products:
            for mode in processing_modes:
                # Create collection ID
                collection_id = f"sentinel-3-sr-2-{product}-{mode}"
                new_mappings[collection_id] = collection_id

                # Add aliases
                short_name = f"s3-sr-{product}-{mode}"
                new_mappings[short_name] = collection_id

                # Add product type mapping
                product_type = f"SR_2_{product.upper()}_{mode.upper()}"
                PRODUCT_TYPE_MAPPINGS[product_type] = collection_id

        # Add to combined mappings
        self._combined_mappings.update(new_mappings)
        return new_mappings

    def generate_sentinel5p_processing_variants(
        self, base_products: list[str], processing_modes: list[str]
    ) -> dict[str, str]:
        """Generate Sentinel-5P processing variant mappings.

        Args:
            base_products: Base S5P products (e.g., ['no2', 'o3', 'so2'])
            processing_modes: Processing modes (e.g., ['offl', 'nrti', 'rpro'])

        Returns:
            Dictionary of new mappings added
        """
        new_mappings = {}
        for product in base_products:
            for mode in processing_modes:
                # Create collection ID
                collection_id = f"sentinel-5p-l2-{product}-{mode}"
                new_mappings[collection_id] = collection_id

                # Add aliases
                short_name = f"s5p-{product}-{mode}"
                new_mappings[short_name] = collection_id

                # Add product type mapping
                product_type = f"L2__{product.upper()}___"
                PRODUCT_TYPE_MAPPINGS[product_type] = collection_id

        # Add to combined mappings
        self._combined_mappings.update(new_mappings)
        return new_mappings

    def generate_global_mosaics_variants(
        self, missions: list[str], temporal_modes: list[str]
    ) -> dict[str, str]:
        """Generate global mosaics variant mappings.

        Args:
            missions: Missions (e.g., ['sentinel-1', 'sentinel-2'])
            temporal_modes: Temporal modes (e.g., ['monthly', 'quarterly'])

        Returns:
            Dictionary of new mappings added
        """
        new_mappings = {}
        for mission in missions:
            for mode in temporal_modes:
                # Create collection ID
                collection_id = f"{mission}-global-mosaics"

                # Add temporal variants
                variant_name = f"{mission}-{mode}-mosaics"
                new_mappings[variant_name] = collection_id

                # Add short aliases
                short_mission = mission.replace("sentinel-", "s")
                short_variant = f"{short_mission}-{mode}-mosaics"
                new_mappings[short_variant] = collection_id

        # Add to combined mappings
        self._combined_mappings.update(new_mappings)
        return new_mappings

    def add_missing_collections_bulk(self) -> None:
        """Add any missing collections identified through usage patterns."""
        # This method can be expanded to add collections discovered through
        # user feedback or CDSE updates
        missing_collections = self._identify_missing_collections()
        if missing_collections:
            self._combined_mappings.update(missing_collections)
            logger.info(f"Added {len(missing_collections)} missing collections")

    def _identify_missing_collections(self) -> dict[str, str]:
        """Identify missing collections based on patterns."""
        # Placeholder for dynamic collection discovery
        return {}

    def validate_new_collection_batch(
        self, collection_ids: list[str]
    ) -> dict[str, bool]:
        """Validate multiple collection IDs in bulk.

        Args:
            collection_ids: List of collection IDs to validate

        Returns:
            Dictionary mapping collection ID to validation result
        """
        results = {}
        for collection_id in collection_ids:
            results[collection_id] = self.is_valid_collection_id(collection_id)
        return results

    def create_collection_template(
        self, mission: str, collection_type: str = "default"
    ) -> dict[str, str]:
        """Create a template for adding new collections.

        Args:
            mission: Mission name
            collection_type: Type of collection template

        Returns:
            Template dictionary
        """
        from .translator_utilities import create_collection_template

        return create_collection_template(mission, collection_type)

    def create_processing_mode_matrix(
        self, base_collections: list[str], processing_modes: list[str]
    ) -> dict[str, str]:
        """Create a matrix of processing mode variants.

        Args:
            base_collections: Base collection IDs
            processing_modes: Processing modes

        Returns:
            Dictionary of new mappings
        """
        new_mappings = {}
        for base_collection in base_collections:
            for mode in processing_modes:
                variant_id = f"{base_collection}-{mode}"
                new_mappings[variant_id] = variant_id

                # Add normalized variant
                normalized = normalize_collection_name(variant_id)
                new_mappings[normalized] = variant_id

        return new_mappings

    def add_collection_family(
        self, family_name: str, collections: list[str], aliases: list[str] | None = None
    ) -> dict[str, str]:
        """Add a family of related collections.

        Args:
            family_name: Name of the collection family
            collections: List of collection IDs in the family
            aliases: Optional list of aliases for the family

        Returns:
            Dictionary of new mappings added
        """
        new_mappings = {}
        default_collection = collections[0] if collections else None

        # Add family name mapping to default collection
        if default_collection:
            new_mappings[family_name] = default_collection

        # Add aliases
        if aliases:
            for alias in aliases:
                new_mappings[alias] = default_collection

        # Add individual collections
        for collection in collections:
            new_mappings[collection] = collection

        # Add to combined mappings
        self._combined_mappings.update(new_mappings)
        return new_mappings

    def get_missing_collections_analysis(self) -> dict[str, any]:
        """Get analysis of missing collections.

        Returns:
            Dictionary with analysis results
        """
        analysis = {
            "total_supported_names": len(self._combined_mappings),
            "total_collection_ids": len(set(self._combined_mappings.values())),
            "available_collections": len(self.available_collections)
            if self.available_collections
            else 0,
            "missions": {},
        }

        # Analyze by mission
        for collection_id in set(self._combined_mappings.values()):
            mission = get_mission_for_collection(collection_id)
            if mission:
                if mission not in analysis["missions"]:
                    analysis["missions"][mission] = 0
                analysis["missions"][mission] += 1

        return analysis

    def validate_collection(self, collection_id: str) -> bool:
        """Validate a single collection ID.

        Args:
            collection_id: Collection ID to validate

        Returns:
            True if valid
        """
        return self.is_valid_collection_id(collection_id)


# Global translator instance
_translator = CollectionTranslator()


# Standalone utility functions for backward compatibility
def add_new_collection_family(
    family_name: str, collections: list[str], aliases: list[str] | None = None
) -> dict[str, str]:
    """Add a family of related collections to the global translator.

    Args:
        family_name: Name of the collection family
        collections: List of collection IDs in the family
        aliases: Optional list of aliases for the family

    Returns:
        Dictionary of new mappings added
    """
    return _translator.add_collection_family(family_name, collections, aliases)


def create_processing_mode_variants(
    base_collections: list[str], processing_modes: list[str]
) -> dict[str, str]:
    """Create processing mode variants for base collections.

    Args:
        base_collections: Base collection IDs
        processing_modes: Processing modes

    Returns:
        Dictionary of new mappings
    """
    return _translator.create_processing_mode_matrix(base_collections, processing_modes)


def get_collection_coverage_report() -> dict[str, any]:
    """Get a comprehensive report on collection coverage.

    Returns:
        Dictionary with coverage analysis
    """
    return _translator.get_missing_collections_analysis()


def bulk_validate_collections(collection_ids: list[str]) -> dict[str, bool]:
    """Validate multiple collection IDs in bulk.

    Args:
        collection_ids: List of collection IDs to validate

    Returns:
        Dictionary mapping collection ID to validation result
    """
    return _translator.validate_new_collection_batch(collection_ids)


def translate_collection(collection_name: str) -> str:
    """Translate user-friendly collection name to CDSE collection ID.

    Args:
        collection_name: User-provided collection name (case-insensitive)

    Returns:
        CDSE collection ID

    Raises:
        ValueError: If collection name cannot be translated
    """
    return _translator.translate(collection_name)


def translate_collection_with_product_type(
    collection_name: str, product_type: str | None = None
) -> str:
    """Translate collection name with product type context.

    Args:
        collection_name: User-provided collection name
        product_type: Product type to help with translation

    Returns:
        CDSE collection ID

    Raises:
        ValueError: If collection name cannot be translated
    """
    return _translator.translate_with_product_type(collection_name, product_type)


def translate_multiple_collections(collection_names: list[str]) -> list[str]:
    """Translate multiple collection names.

    Args:
        collection_names: List of user-provided collection names

    Returns:
        List of CDSE collection IDs

    Raises:
        ValueError: If any collection name cannot be translated
    """
    return _translator.translate_multiple(collection_names)


def is_valid_collection_id(collection_id: str) -> bool:
    """Check if a collection ID is valid.

    Args:
        collection_id: Collection ID to validate

    Returns:
        True if valid, False otherwise
    """
    return _translator.is_valid_collection_id(collection_id)


def get_collection_for_product_type(product_type: str) -> str | None:
    """Get collection ID for a specific product type.

    Args:
        product_type: Product type (e.g., 'L2A', 'GRD', 'OL_1_EFR')

    Returns:
        CDSE collection ID or None if not found
    """
    return _translator.get_collection_for_product_type(product_type)


def set_available_collections(collections: list[str]) -> None:
    """Set available collections for validation.

    Args:
        collections: List of available collection IDs from CDSE
    """
    _translator.set_available_collections(collections)


def get_translator() -> CollectionTranslator:
    """Get the global translator instance.

    Returns:
        CollectionTranslator instance
    """
    return _translator


def refresh_translator_with_missing_collections() -> None:
    """Refresh the translator by adding any newly identified missing collections.

    This function can be called after CDSE adds new collections to ensure
    the translator stays up to date.
    """
    try:
        _translator.add_missing_collections_bulk()
        logger.info("Translator refreshed with missing collections")
    except Exception as e:
        logger.error(f"Failed to refresh translator: {e}")
        raise
