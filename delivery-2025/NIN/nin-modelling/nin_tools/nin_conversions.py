"""
NiN version conversion utilities.

This module provides efficient lookup functions to convert between different
versions of the NiN (Norwegian Nature Types) classification system, specifically
between NiN 2.3 and NiN 3.0.

The functions support conversion of:
- Grunntyper (basic types) like "T4-1" -> ["TB01-01", "TB01-13"]
- Hovedtyper (main types) like "T4" -> ["TB01"]
- KLE codes (kartleggingsenheter) used in field data with all mapping unit scales (B, C, D, E)
  Examples: "T5-B-10", "V1-C-5", "T4-D-2", "M1-E-3"

All lookup operations use cached data structures for optimal performance.
"""

import csv
import json
from functools import lru_cache
from pathlib import Path

# Cache for loaded data - populated once on first use
_nin23_to_nin3_cache: dict | None = None
_nin3_to_nin23_cache: dict | None = None
_nin3_hierarchy_cache: dict | None = None
_nin3_codes_lookup: dict | None = None
_nin23_codes_lookup: dict | None = None


def _get_config_path() -> Path:
    """Get the path to the configs directory."""
    return Path(__file__).parent.parent / "configs"


@lru_cache(maxsize=1)
def _load_nin23_to_nin3_conversion() -> dict:
    """Load and cache the NiN 2.3 to NiN 3.0 conversion dictionary."""
    config_path = _get_config_path()
    conversion_file = (
        config_path / "nin_version_conversion" / "nin23_to_nin3_grunntype.json"
    )

    try:
        with open(conversion_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"NiN 2.3->3.0 conversion file not found: {conversion_file}"
        ) from None
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON in conversion file {conversion_file}: {e}"
        ) from None


@lru_cache(maxsize=1)
def _load_nin3_to_nin23_conversion() -> dict:
    """Load and cache the NiN 3.0 to NiN 2.3 conversion dictionary."""
    config_path = _get_config_path()
    conversion_file = (
        config_path / "nin_version_conversion" / "nin3_to_nin23_grunntype.json"
    )

    try:
        with open(conversion_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"NiN 3.0->2.3 conversion file not found: {conversion_file}"
        ) from None
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON in conversion file {conversion_file}: {e}"
        ) from None


@lru_cache(maxsize=1)
def _load_nin3_hierarchy() -> dict:
    """Load and cache the NiN 3.0 hierarchy data."""
    config_path = _get_config_path()
    hierarchy_file = config_path / "20250912_nin_natursystem_hierarchy.json"

    try:
        with open(hierarchy_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"NiN hierarchy file not found: {hierarchy_file}"
        ) from None
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON in hierarchy file {hierarchy_file}: {e}"
        ) from None


@lru_cache(maxsize=1)
def _load_kle_to_grunntype_mapping() -> dict:
    """
    Load and cache all NiN 2.3 KLE to grunntype mappings (B, C, D, E scales).

    Returns:
        Dictionary mapping KLE codes to lists of grunntype codes
    """
    config_path = _get_config_path()
    mapping_dir = config_path / "nin_mapping_unit_conversion"

    # Mapping files for all KLE patterns
    mapping_files = {
        'B': mapping_dir / "nin_2_3_b_code_to_grunntype_full.json",
        'C': mapping_dir / "nin_2_3_c_code_to_grunntype_full.json",
        'D': mapping_dir / "nin_2_3_d_code_to_grunntype_full.json",
        'E': mapping_dir / "nin_2_3_e_code_to_grunntype_full.json",
    }

    # Combine all mappings into a single dictionary
    combined_mapping = {}

    for scale, mapping_file in mapping_files.items():
        try:
            with open(mapping_file, "r", encoding="utf-8") as f:
                scale_mapping = json.load(f)
                combined_mapping.update(scale_mapping)
        except FileNotFoundError:
            # Not all mapping files may exist - skip missing ones
            pass
        except json.JSONDecodeError as e:
            raise ValueError(
                f"Invalid JSON in KLE mapping file {mapping_file}: {e}"
            ) from None

    if not combined_mapping:
        raise FileNotFoundError(
            f"No KLE mapping files found in: {mapping_dir}"
        )

    return combined_mapping


def _build_nin3_grunntype_to_hovedtype_map() -> dict[str, str]:
    """Build a mapping from NiN 3.0 grunntyper to their hovedtyper."""
    hierarchy = _load_nin3_hierarchy()
    grunntype_to_hovedtype = {}

    # Navigate: hovedtypegrupper -> hovedtyper -> grunntyper_and_kle -> grunntyper
    for hovedtypegruppe_code, hovedtypegruppe_data in hierarchy.items():
        if not isinstance(hovedtypegruppe_data, dict):
            continue

        hovedtyper = hovedtypegruppe_data.get("hovedtyper", {})
        for hovedtype_code, hovedtype_data in hovedtyper.items():
            if not isinstance(hovedtype_data, dict):
                continue

            grunntyper_and_kle = hovedtype_data.get("grunntyper_and_kle", {})
            grunntyper = grunntyper_and_kle.get("grunntyper", {})

            # Map each grunntype to this hovedtype
            for grunntype_code in grunntyper.keys():
                grunntype_to_hovedtype[grunntype_code] = hovedtype_code

    return grunntype_to_hovedtype


def _get_nin3_grunntype_to_hovedtype_map() -> dict[str, str]:
    """Get cached NiN 3.0 grunntype -> hovedtype mapping."""
    global _nin3_hierarchy_cache
    if _nin3_hierarchy_cache is None:
        _nin3_hierarchy_cache = _build_nin3_grunntype_to_hovedtype_map()
    return _nin3_hierarchy_cache




def _extract_hovedtype_from_grunntype(grunntype: str) -> str:
    """
    Extract hovedtype from a grunntype code.

    Examples:
        "T4-1" -> "T4"
        "TB01-01" -> "TB01" (via NiN 3.0 hierarchy lookup)
        "V1-C-5" -> "V1"
    """
    # For NiN 2.3 format (e.g., "T4-1"), extract prefix before first dash
    if "-" in grunntype:
        return grunntype.split("-")[0]

    # For codes without dashes, return as-is (might be hovedtype already)
    return grunntype


def get_hovedtype_of_grunntype_or_kle(
    grunntype_or_kle: str,
    from_version: str = "NiN2.3",
    to_version: str = "NiN3.0",
) -> str | list[str] | None:
    """
    Get the hovedtype(s) for a given grunntype or KLE code, with version conversion.

    This function converts between NiN classification versions and returns the
    hovedtyper (main types) associated with the input code.

    Args:
        grunntype_or_kle: The grunntype or KLE code to look up
                         (e.g., "T4-1", "V1-C-5", "T5-B-10", "TB01-01")
        from_version: Source NiN version ("NiN2.3" or "NiN3.0")
        to_version: Target NiN version ("NiN2.3" or "NiN3.0")

    Returns:
        - Single hovedtype code (str) if only one match
        - List of hovedtype codes (list[str]) if multiple matches
        - None if no matches found

    Raises:
        ValueError: If input parameters are invalid
        FileNotFoundError: If required configuration files are missing

    Examples:
        >>> get_hovedtype_of_grunntype_or_kle("T4-1", from_version="NiN2.3", to_version="NiN3.0")
        ['NA-TB01']

        >>> get_hovedtype_of_grunntype_or_kle("T4", from_version="NiN2.3", to_version="NiN3.0")
        ['NA-TB01']

        >>> get_hovedtype_of_grunntype_or_kle("T5-B-10", from_version="NiN2.3", to_version="NiN3.0")
        'NA-TC02'

        >>> get_hovedtype_of_grunntype_or_kle("TB01-01", from_version="NiN3.0", to_version="NiN3.0")
        'NA-TB01'
    """
    # Input validation
    if not grunntype_or_kle or not isinstance(grunntype_or_kle, str):
        raise ValueError("grunntype_or_kle must be a non-empty string")

    grunntype_or_kle = grunntype_or_kle.strip()
    if not grunntype_or_kle:
        raise ValueError("grunntype_or_kle cannot be empty or only whitespace")

    if from_version not in ["NiN2.3", "NiN3.0"]:
        raise ValueError("from_version must be 'NiN2.3' or 'NiN3.0'")

    if to_version not in ["NiN2.3", "NiN3.0"]:
        raise ValueError("to_version must be 'NiN2.3' or 'NiN3.0'")

    # If no conversion needed and working within NiN 3.0
    if from_version == to_version == "NiN3.0":
        return _handle_nin3_lookup(grunntype_or_kle)

    # If no conversion needed and working within NiN 2.3
    if from_version == to_version == "NiN2.3":
        return _handle_nin23_lookup(grunntype_or_kle)

    # Conversion cases
    if from_version == "NiN2.3" and to_version == "NiN3.0":
        return _convert_nin23_to_nin3(grunntype_or_kle)

    if from_version == "NiN3.0" and to_version == "NiN2.3":
        return _convert_nin3_to_nin23(grunntype_or_kle)

    return None


def _handle_nin3_lookup(code: str) -> str | None:
    """Handle lookup within NiN 3.0 system."""
    grunntype_to_hovedtype = _get_nin3_grunntype_to_hovedtype_map()

    # Direct grunntype lookup
    if code in grunntype_to_hovedtype:
        return grunntype_to_hovedtype[code]

    # If it might be a hovedtype already, check if it exists in the hierarchy
    hierarchy = _load_nin3_hierarchy()
    for hovedtypegruppe_data in hierarchy.values():
        if isinstance(hovedtypegruppe_data, dict):
            hovedtyper = hovedtypegruppe_data.get("hovedtyper", {})
            if code in hovedtyper:
                return code

    return None


def _handle_nin23_lookup(code: str) -> str | None:
    """Handle lookup within NiN 2.3 system."""
    # For NiN 2.3, we extract the hovedtype from the grunntype/KLE code
    # Example: "T4-1" -> "T4", "V1-C-5" -> "V1"
    return _extract_hovedtype_from_grunntype(code)


def _convert_nin23_to_nin3(code: str) -> str | list[str] | None:
    """Convert from NiN 2.3 to NiN 3.0."""
    conversion_map = _load_nin23_to_nin3_conversion()
    grunntype_to_hovedtype = _get_nin3_grunntype_to_hovedtype_map()

    # Clean the code: strip whitespace and keep only the first part (before any space)
    clean_code = code.strip().split()[0] if code.strip() else code

    # Check if this is a KLE code (contains any mapping unit pattern: -B-, -C-, -D-, -E-)
    kle_patterns = ['-B-', '-C-', '-D-', '-E-']
    is_kle = any(pattern in clean_code for pattern in kle_patterns)

    codes_to_convert = [clean_code]
    if is_kle:
        # Detect which pattern is used
        pattern_used = next((p for p in kle_patterns if p in clean_code), None)

        # Special case for I codes: just remove the pattern since they don't appear in mapping files
        if clean_code.startswith('I') and pattern_used:
            # Convert "I1-C-1" → "I1-1" by removing the pattern
            i_converted = clean_code.replace(pattern_used, '-')
            codes_to_convert = [i_converted]
        else:
            # Load all KLE mappings and look up the code
            kle_mapping = _load_kle_to_grunntype_mapping()
            grunntyper = kle_mapping.get(clean_code)
            if grunntyper:
                codes_to_convert = grunntyper
            else:
                # KLE code not found in any mapping file
                return None

    # Convert all grunntyper to NiN 3.0 and collect unique hovedtyper
    all_hovedtyper = set()

    for grunntype_code in codes_to_convert:
        nin3_grunntyper = conversion_map.get(grunntype_code)
        if nin3_grunntyper:
            # Get unique hovedtyper for the converted grunntyper
            for grunntype in nin3_grunntyper:
                hovedtype = grunntype_to_hovedtype.get(grunntype)
                if hovedtype:
                    all_hovedtyper.add(hovedtype)

    if all_hovedtyper:
        hovedtyper_list = sorted(list(all_hovedtyper))
        return hovedtyper_list[0] if len(hovedtyper_list) == 1 else hovedtyper_list

    # If direct lookup failed, try hovedtype-based lookup (fallback for hovedtyper like "T4")
    nin23_hovedtype = _extract_hovedtype_from_grunntype(clean_code)

    # Only use hovedtype fallback if the input was actually a hovedtype (no dash)
    if "-" not in clean_code and nin23_hovedtype == clean_code:
        # Find all grunntyper that start with this hovedtype
        matching_grunntyper = [
            grunntype
            for grunntype in conversion_map.keys()
            if grunntype.startswith(nin23_hovedtype + "-") or grunntype == nin23_hovedtype
        ]

        if matching_grunntyper:
            # Get all NiN 3.0 grunntyper for these matches
            all_nin3_grunntyper = set()
            for grunntype in matching_grunntyper:
                converted = conversion_map.get(grunntype, [])
                all_nin3_grunntyper.update(converted)

            # Get unique hovedtyper
            hovedtyper = set()
            for grunntype in all_nin3_grunntyper:
                hovedtype = grunntype_to_hovedtype.get(grunntype)
                if hovedtype:
                    hovedtyper.add(hovedtype)

            if hovedtyper:
                hovedtyper_list = sorted(list(hovedtyper))
                return hovedtyper_list[0] if len(hovedtyper_list) == 1 else hovedtyper_list

    return None


def _convert_nin3_to_nin23(code: str) -> str | list[str] | None:
    """Convert from NiN 3.0 to NiN 2.3."""
    conversion_map = _load_nin3_to_nin23_conversion()

    # Try direct grunntype lookup first
    nin23_grunntyper = conversion_map.get(code)
    if nin23_grunntyper:
        # Extract unique hovedtyper from the converted grunntyper
        hovedtyper = set()
        for grunntype in nin23_grunntyper:
            hovedtype = _extract_hovedtype_from_grunntype(grunntype)
            hovedtyper.add(hovedtype)

        if hovedtyper:
            hovedtyper_list = sorted(list(hovedtyper))
            return hovedtyper_list[0] if len(hovedtyper_list) == 1 else hovedtyper_list

    # If input might be a hovedtype, find all its grunntyper and convert those
    grunntype_to_hovedtype = _get_nin3_grunntype_to_hovedtype_map()

    # Find grunntyper belonging to this hovedtype
    matching_grunntyper = [
        grunntype
        for grunntype, hovedtype in grunntype_to_hovedtype.items()
        if hovedtype == code
    ]

    if matching_grunntyper:
        all_nin23_grunntyper = set()
        for grunntype in matching_grunntyper:
            converted = conversion_map.get(grunntype, [])
            all_nin23_grunntyper.update(converted)

        # Extract unique hovedtyper
        hovedtyper = set()
        for grunntype in all_nin23_grunntyper:
            hovedtype = _extract_hovedtype_from_grunntype(grunntype)
            hovedtyper.add(hovedtype)

        if hovedtyper:
            hovedtyper_list = sorted(list(hovedtyper))
            return hovedtyper_list[0] if len(hovedtyper_list) == 1 else hovedtyper_list

    return None


@lru_cache(maxsize=1)
def _load_nin3_codes_overview() -> dict[str, tuple[str, str]]:
    """
    Load and cache the NiN 3.0 codes overview CSV.

    Returns:
        Dictionary mapping NiN 3.0 short codes to (name, hierarchical_level) tuples
        Example: {"NA-TC08": ("Snøleie", "Hovedtype")}
    """
    data_path = Path(__file__).parent.parent / "data" / "misc"
    csv_file = data_path / "20250912_nin_codes_overview.csv"

    lookup = {}
    try:
        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter=';')
            for row in reader:
                short_code = row.get('Kortkode', '').strip()
                name = row.get('Navn', '').strip()
                hierarchical_level = row.get('Klasse', '').strip()

                if short_code and name and hierarchical_level:
                    lookup[short_code] = (name, hierarchical_level)

        return lookup
    except FileNotFoundError:
        raise FileNotFoundError(
            f"NiN 3.0 codes overview file not found: {csv_file}"
        ) from None


@lru_cache(maxsize=1)
def _load_nin23_all_codes() -> dict[str, tuple[str, str]]:
    """
    Load and cache the NiN 2.3 all codes JSON.

    Returns:
        Dictionary mapping NiN 2.3 code IDs to (name, hierarchical_level) tuples
        Example: {"NA T4": ("Fastmattemyr", "Hovedtype")}
    """
    config_path = _get_config_path()
    json_file = config_path / "nin_2_3_all_codes.json"

    lookup = {}
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        for entry in data:
            if isinstance(entry, dict):
                name = entry.get('Navn', '').strip()
                hierarchical_level = entry.get('Kategori', '').strip()
                kode = entry.get('Kode', {})

                if isinstance(kode, dict):
                    code_id = kode.get('Id', '').strip()

                    if code_id and name and hierarchical_level:
                        lookup[code_id] = (name, hierarchical_level)

        return lookup
    except FileNotFoundError:
        raise FileNotFoundError(
            f"NiN 2.3 all codes file not found: {json_file}"
        ) from None
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON in NiN 2.3 codes file {json_file}: {e}"
        ) from None


def get_long_name_from_nin_code(nin_code: str) -> tuple[str, str, str] | None:
    """
    Get the full name, hierarchical level, and version for a NiN code.

    This function works with all hierarchical levels (grunntype, hovedtype,
    hovedtypegruppe, etc.) for both NiN 2.3 and NiN 3.0 codes.

    Args:
        nin_code: A NiN code string (e.g., "NA-TC08", "NA T4", "T4-1")

    Returns:
        Tuple of (full_name, hierarchical_level, nin_version) or None if code not found

    Examples:
        >>> get_long_name_from_nin_code("NA-TC08")
        ("Snøleie", "Hovedtype", "NiN3")

        >>> get_long_name_from_nin_code("NA T4")
        ("Fastmattemyr", "Hovedtype", "NiN2.3")

        >>> get_long_name_from_nin_code("invalid")
        None
    """
    if not nin_code or not isinstance(nin_code, str):
        return None

    nin_code = nin_code.strip()
    if not nin_code:
        return None

    # Try NiN 3.0 first (uses dashes like "NA-TC08")
    nin3_lookup = _load_nin3_codes_overview()
    if nin_code in nin3_lookup:
        name, level = nin3_lookup[nin_code]
        return (name, level, "NiN3")

    # Try NiN 2.3 (uses spaces like "NA T4" or format like "T4-1")
    nin23_lookup = _load_nin23_all_codes()
    if nin_code in nin23_lookup:
        name, level = nin23_lookup[nin_code]
        return (name, level, "NiN2.3")

    # For codes with spaces, also try without the space prefix
    # E.g., "T4-1" might need to be looked up as "NA T4-1"
    if ' ' not in nin_code:
        # Try adding "NA " prefix for NiN 2.3
        prefixed_code = f"NA {nin_code}"
        if prefixed_code in nin23_lookup:
            name, level = nin23_lookup[prefixed_code]
            return (name, level, "NiN2.3")

    return None


def clear_cache() -> None:
    """
    Clear all cached data.

    Forces the next function call to reload all data from disk.
    Useful for testing or when configuration files have been updated.
    """
    global _nin23_to_nin3_cache, _nin3_to_nin23_cache, _nin3_hierarchy_cache
    global _nin3_codes_lookup, _nin23_codes_lookup

    _nin23_to_nin3_cache = None
    _nin3_to_nin23_cache = None
    _nin3_hierarchy_cache = None
    _nin3_codes_lookup = None
    _nin23_codes_lookup = None

    # Clear function-level caches
    _load_nin23_to_nin3_conversion.cache_clear()
    _load_nin3_to_nin23_conversion.cache_clear()
    _load_nin3_hierarchy.cache_clear()
    _load_kle_to_grunntype_mapping.cache_clear()
    _load_nin3_codes_overview.cache_clear()
    _load_nin23_all_codes.cache_clear()
