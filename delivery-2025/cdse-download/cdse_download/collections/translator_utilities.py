"""Utility functions for collection translation system.

This module contains helper functions and validation methods used by the
CollectionTranslator class to support collection name normalization,
validation, and collection ID pattern matching.
"""

import re


def normalize_collection_name(name: str) -> str:
    """Normalize collection name for consistent matching.

    Args:
        name: Collection name to normalize

    Returns:
        Normalized collection name
    """
    # Convert to lowercase and strip whitespace
    normalized = name.lower().strip()

    # Replace common separators with hyphens
    # This handles cases like LANDSAT_8 -> landsat-8, LANDSAT.8 -> landsat-8, etc.
    normalized = re.sub(r"[_\.\s]+", "-", normalized)

    # Remove any trailing or leading hyphens
    return normalized.strip("-")


def looks_like_collection_id(name: str) -> bool:
    """Check if name looks like a CDSE collection ID.

    Args:
        name: Name to check

    Returns:
        True if name matches typical CDSE collection ID patterns
    """
    # CDSE collection IDs typically follow patterns like:
    # - sentinel-1-grd
    # - sentinel-2-l2a
    # - sentinel-3-olci-1-efr-nrt
    # - landsat-8-l1
    # - clms-global-lc
    # - clms-lst-global-1km-10daily-v2
    # - cop-dem-glo-30-dged
    pattern = (
        r"^(sentinel-[1-9]\w*|landsat-[0-9]\w*|s[1-9]\w*|l[0-9]\w*|clms-|cop-dem-)"
    )
    return bool(re.match(pattern, name.lower()))


def get_supported_names_sample() -> str:
    """Get a sample of supported collection names.

    Returns:
        Comma-separated string of sample collection names
    """
    sample_names = [
        "sentinel-1",
        "sentinel-2",
        "sentinel-3",
        "sentinel-5p",
        "landsat-8",
        "landsat-9",
        "clms",
        "land-monitoring",
        "cop-dem",
        "dem",
        "elevation",
        "s1",
        "s2",
        "s3",
        "s5p",
        "sentinel-2-l2a",
        "sentinel-1-grd",
        "clms-global-lc",
        "cop-dem-glo-30-dged",
        "S2GLC",
    ]
    return ", ".join(sample_names)


def get_mission_for_collection(collection_id: str) -> str | None:
    """Get mission name for a collection ID.

    Args:
        collection_id: CDSE collection ID

    Returns:
        Mission name (e.g., 'sentinel-1', 'landsat-8', 'clms') or None
    """
    if collection_id.startswith("sentinel-1"):
        return "sentinel-1"
    if collection_id.startswith("sentinel-2"):
        return "sentinel-2"
    if collection_id.startswith("sentinel-3"):
        return "sentinel-3"
    if collection_id.startswith("sentinel-5p"):
        return "sentinel-5p"
    if collection_id.startswith("sentinel-6"):
        return "sentinel-6"
    if collection_id.startswith("landsat-8"):
        return "landsat-8"
    if collection_id.startswith("landsat-9"):
        return "landsat-9"
    if collection_id.startswith("clms-"):
        return "clms"
    if collection_id.startswith("cop-dem-"):
        return "cop-dem"
    if collection_id == "S2GLC" or collection_id.startswith("s2glc-"):
        return "s2glc"
    return None


def get_collections_for_mission(
    mission: str, combined_mappings: dict[str, str]
) -> list[str]:
    """Get all collection IDs for a mission.

    Args:
        mission: Mission name (e.g., 'sentinel-1', 'landsat-8', 'clms')
        combined_mappings: Combined mappings dictionary

    Returns:
        List of collection IDs for the mission
    """
    mission_lower = mission.lower()
    collections = []

    for collection_id in set(combined_mappings.values()):
        collection_mission = get_mission_for_collection(collection_id)
        if collection_mission and collection_mission == mission_lower:
            collections.append(collection_id)

    return sorted(collections)


def build_combined_mappings(mapping_dicts: list[dict[str, str]]) -> dict[str, str]:
    """Build combined mappings from multiple mapping dictionaries.

    Args:
        mapping_dicts: List of mapping dictionaries to combine

    Returns:
        Combined mapping dictionary
    """
    combined = {}
    for mapping_dict in mapping_dicts:
        combined.update(mapping_dict)
    return combined


def validate_collection_id(
    collection_id: str,
    available_collections: list[str] | None = None,
    combined_mappings: dict[str, str] | None = None,
) -> bool:
    """Validate if a collection ID is valid.

    Args:
        collection_id: Collection ID to validate
        available_collections: List of available collections from CDSE
        combined_mappings: Combined mappings dictionary

    Returns:
        True if collection ID is valid
    """
    if not collection_id:
        return False

    # Check against available collections if provided
    if available_collections:
        return collection_id in available_collections

    # Check if it's in our known mappings
    if combined_mappings:
        return collection_id in combined_mappings.values()

    # If no validation sources provided, just check if it looks like a collection ID
    return looks_like_collection_id(collection_id)


def get_all_supported_names(combined_mappings: dict[str, str]) -> list[str]:
    """Get all supported collection names.

    Args:
        combined_mappings: Combined mappings dictionary

    Returns:
        List of all supported collection names
    """
    return list(combined_mappings.keys())


def get_all_collection_ids(combined_mappings: dict[str, str]) -> list[str]:
    """Get all known CDSE collection IDs.

    Args:
        combined_mappings: Combined mappings dictionary

    Returns:
        List of all known CDSE collection IDs
    """
    return list(set(combined_mappings.values()))


def create_collection_template(
    mission: str, collection_type: str = "default"
) -> dict[str, str]:
    """Create a template for adding new collections.

    Args:
        mission: Mission name (e.g., 'sentinel-1', 'landsat-9')
        collection_type: Type of collection template to create

    Returns:
        Template dictionary with placeholder mappings
    """
    template = {}

    if mission.startswith("sentinel-"):
        mission_num = mission.split("-")[1]
        template.update(
            {
                f"sentinel-{mission_num}": f"sentinel-{mission_num}-default",
                f"sentinel{mission_num}": f"sentinel-{mission_num}-default",
                f"s{mission_num}": f"sentinel-{mission_num}-default",
            }
        )
    elif mission.startswith("landsat-"):
        mission_num = mission.split("-")[1]
        template.update(
            {
                f"landsat-{mission_num}": f"landsat-{mission_num}-l1",
                f"landsat{mission_num}": f"landsat-{mission_num}-l1",
                f"l{mission_num}": f"landsat-{mission_num}-l1",
            }
        )
    else:
        # Generic template
        template.update(
            {
                mission: f"{mission}-default",
                mission.replace("-", ""): f"{mission}-default",
            }
        )

    return template
