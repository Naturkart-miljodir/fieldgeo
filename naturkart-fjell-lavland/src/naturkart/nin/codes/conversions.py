"""NiN code lookups: NiN 2.3 -> 3.0 conversion and NiN 3.0 hierarchy levels.

Supported conversions:
- NiN 2.3 grunntyper ("T4-1" -> ["TB01-01", "TB01-13"]), hovedtyper ("T4") and
  kartleggingsenheter of every mapping scale ("T5-B-10", "V1-C-5", "T4-D-2",
  "M1-E-3") to NiN 3.0 grunntyper and hovedtyper.
- NiN 3.0 codes (hovedtypegruppe, hovedtype, KLE, grunntype) to their level
  and parent hovedtype.

All lookups use cached tables.
"""

from __future__ import annotations

import csv
import re
from functools import lru_cache

from naturkart.nin.codes import lookup_tables
from naturkart.nin.codes.lookup_tables import load_nin3_hierarchy, read_json


@lru_cache(maxsize=1)
def _load_nin23_to_nin3_conversion() -> dict:
    """NiN 2.3 grunntype -> NiN 3.0 grunntyper."""
    return read_json(lookup_tables.NIN23_TO_NIN3_GRUNNTYPE_FILE, "NiN 2.3->3.0 conversion")


@lru_cache(maxsize=1)
def _load_kle_to_grunntype_mapping() -> dict:
    """All NiN 2.3 KLE -> grunntype mappings (B, C, D and E scales) in one dict."""
    mapping_dir = lookup_tables.NIN_MAPPING_UNIT_CONVERSION_DIR
    combined_mapping = {}
    for scale in ("b", "c", "d", "e"):
        mapping_file = mapping_dir / f"nin_2_3_{scale}_code_to_grunntype_full.json"
        if mapping_file.exists():
            combined_mapping.update(read_json(mapping_file, "KLE mapping"))
    if not combined_mapping:
        raise FileNotFoundError(f"No KLE mapping files found in: {mapping_dir}")
    return combined_mapping


@lru_cache(maxsize=1)
def _get_nin3_grunntype_to_hovedtype_map() -> dict[str, str]:
    """NiN 3.0 grunntype -> its hovedtype."""
    grunntype_to_hovedtype = {}
    for hovedtypegruppe_data in load_nin3_hierarchy().values():
        if not isinstance(hovedtypegruppe_data, dict):
            continue
        for hovedtype_code, hovedtype_data in hovedtypegruppe_data.get("hovedtyper", {}).items():
            if not isinstance(hovedtype_data, dict):
                continue
            grunntyper = hovedtype_data.get("grunntyper_and_kle", {}).get("grunntyper", {})
            for grunntype_code in grunntyper:
                grunntype_to_hovedtype[grunntype_code] = hovedtype_code
    return grunntype_to_hovedtype


@lru_cache(maxsize=1)
def _build_nin3_code_levels() -> dict[str, tuple[str, str, str | None]]:
    """Map every NiN 3.0 code to (level, canonical_code, hovedtype).

    Levels are ``hovedtypegruppe``, ``hovedtype``, ``kle`` and ``grunntype``.
    Hovedtyper are registered both with and without the ``NA-`` prefix, since
    raw datasets use either ("TA03" and "NA-TA03" both resolve to "NA-TA03").
    ``hovedtype`` is None for hovedtypegruppe entries.
    """
    levels: dict[str, tuple[str, str, str | None]] = {}
    for htg_code, htg_data in load_nin3_hierarchy().items():
        if not isinstance(htg_data, dict):
            continue
        levels[htg_code] = ("hovedtypegruppe", htg_code, None)

        for ht_code, ht_data in htg_data.get("hovedtyper", {}).items():
            if not isinstance(ht_data, dict):
                continue
            levels[ht_code] = ("hovedtype", ht_code, ht_code)
            # Field data commonly drops the "NA-" prefix on hovedtyper.
            bare = ht_code.split("-", 1)[-1]
            levels.setdefault(bare, ("hovedtype", ht_code, ht_code))

            for scale, units in ht_data.get("grunntyper_and_kle", {}).items():
                if not isinstance(units, dict):
                    continue
                level = "grunntype" if scale == "grunntyper" else "kle"
                for unit_code in units:
                    levels[unit_code] = (level, unit_code, ht_code)

    return levels


def extract_mapping_scale(code: str, nin_version: str) -> str | None:
    """Pull the mapping-unit scale token out of a KLE code.

    The token is kept in its source notation rather than normalised to a
    denominator, because it only means anything alongside the version: NiN 2.3
    "C" and NiN 3.0 "M005" are both 1:5000. Works on truncated codes too
    ("TG01-M005").

    Examples:
        >>> extract_mapping_scale("TA03-M005-08", "NiN3.0")
        'M005'
        >>> extract_mapping_scale("T4-C-3", "NiN2.3")
        'C'
    """
    if not code:
        return None
    cleaned = str(code).strip().split()[0] if str(code).strip() else ""
    if not cleaned:
        return None

    if nin_version == "NiN3.0":
        match = re.search(r"-(M\d{3})(?:-|$)", cleaned.upper())
        return match.group(1) if match else None

    if nin_version == "NiN2.3":
        match = re.search(r"-([BCDE])-", cleaned.upper())
        return match.group(1) if match else None

    return None


def classify_nin3_code(code: str) -> tuple[str, str, str | None] | None:
    """Identify which hierarchy level a NiN 3.0 code sits at.

    Args:
        code: A NiN 3.0 code, with or without the ``NA-`` prefix on hovedtyper.
            Any trailing free text (``"VC04-X-03 Ekstremt ..."``) is ignored.

    Returns:
        ``(level, canonical_code, hovedtype)`` where level is one of
        ``hovedtypegruppe``/``hovedtype``/``kle``/``grunntype``, or None if the
        code is not in the pinned hierarchy.

    Examples:
        >>> classify_nin3_code("TA03")
        ('hovedtype', 'NA-TA03', 'NA-TA03')
        >>> classify_nin3_code("TA03-M005-08")
        ('kle', 'TA03-M005-08', 'NA-TA03')
    """
    if not code:
        return None
    cleaned = str(code).strip().split()[0] if str(code).strip() else ""
    if not cleaned:
        return None
    return _build_nin3_code_levels().get(cleaned)


def _extract_hovedtype_from_grunntype(grunntype: str) -> str:
    """NiN 2.3 hovedtype of a grunntype/KLE code: "T4-1" -> "T4", "V1-C-5" -> "V1"."""
    if "-" in grunntype:
        return grunntype.split("-")[0]
    return grunntype


def get_hovedtype_of_grunntype_or_kle(
    grunntype_or_kle: str,
    from_version: str = "NiN2.3",
    to_version: str = "NiN3.0",
) -> list[str] | None:
    """NiN 3.0 hovedtype(s) of a NiN 2.3 grunntype, hovedtype or KLE code.

    Only the NiN 2.3 -> NiN 3.0 direction is supported; the version arguments
    are kept so call sites state the direction explicitly.

    Returns:
        Sorted list of hovedtype codes, or None if no matches are found.

    Raises:
        ValueError: For an empty code or an unsupported direction.

    Examples:
        >>> get_hovedtype_of_grunntype_or_kle("T4-1")
        ['NA-TB01']
        >>> get_hovedtype_of_grunntype_or_kle("T5-B-10")
        ['NA-TC02']
    """
    if not grunntype_or_kle or not isinstance(grunntype_or_kle, str):
        raise ValueError("grunntype_or_kle must be a non-empty string")
    grunntype_or_kle = grunntype_or_kle.strip()
    if not grunntype_or_kle:
        raise ValueError("grunntype_or_kle cannot be empty or only whitespace")
    if (from_version, to_version) != ("NiN2.3", "NiN3.0"):
        raise ValueError(f"Unsupported conversion {from_version} -> {to_version} (supported: NiN2.3 -> NiN3.0)")

    nin3_grunntyper = convert_nin23_to_nin3_grunntyper(grunntype_or_kle)
    if not nin3_grunntyper:
        return None
    grunntype_to_hovedtype = _get_nin3_grunntype_to_hovedtype_map()
    hovedtyper = {
        grunntype_to_hovedtype[grunntype] for grunntype in nin3_grunntyper if grunntype in grunntype_to_hovedtype
    }
    return sorted(hovedtyper) if hovedtyper else None


def convert_nin23_to_nin3_grunntyper(code: str) -> list[str] | None:
    """Convert a NiN 2.3 code to the NiN 3.0 grunntyper it corresponds to.

    This is the level of detail the conversion actually resolves; the
    hovedtype-level answer is derived from it. Several grunntyper are returned
    when the source code is ambiguous: a KLE covering more than one grunntype,
    or a 2.3 grunntype that split in 3.0.

    Args:
        code: A NiN 2.3 grunntype, hovedtype or KLE code (any of the B/C/D/E
            mapping-unit scales). Trailing free text is ignored.

    Returns:
        Sorted NiN 3.0 grunntype codes, or None when the code cannot be
        resolved.

    Examples:
        >>> convert_nin23_to_nin3_grunntyper("T4-1")
        ['TB01-01', 'TB01-13']
    """
    conversion_map = _load_nin23_to_nin3_conversion()

    # Keep only the first part (before any space)
    clean_code = code.strip().split()[0] if code.strip() else code

    # A KLE code carries a mapping unit pattern (-B-, -C-, -D-, -E-); case-insensitive
    kle_patterns = ["-B-", "-C-", "-D-", "-E-"]
    is_kle = any(pattern in clean_code.upper() for pattern in kle_patterns)

    codes_to_convert = [clean_code]
    if is_kle:
        clean_code = clean_code.upper()
        pattern_used = next((p for p in kle_patterns if p in clean_code), None)

        # I-codes have no KLE mapping files: "I1-C-1" -> "I1-1"
        if clean_code.startswith("I") and pattern_used:
            codes_to_convert = [clean_code.replace(pattern_used, "-")]
        else:
            grunntyper = _load_kle_to_grunntype_mapping().get(clean_code)
            if not grunntyper:
                return None
            codes_to_convert = grunntyper

    all_nin3_grunntyper: set[str] = set()
    for grunntype_code in codes_to_convert:
        all_nin3_grunntyper.update(conversion_map.get(grunntype_code) or [])

    if all_nin3_grunntyper:
        return sorted(all_nin3_grunntyper)

    # Fallback for a bare hovedtype like "T4": every grunntype beneath it
    nin23_hovedtype = _extract_hovedtype_from_grunntype(clean_code)
    if "-" not in clean_code and nin23_hovedtype == clean_code:
        for grunntype in conversion_map:
            if grunntype.startswith(nin23_hovedtype + "-") or grunntype == nin23_hovedtype:
                all_nin3_grunntyper.update(conversion_map.get(grunntype) or [])
        if all_nin3_grunntyper:
            return sorted(all_nin3_grunntyper)

    return None


@lru_cache(maxsize=1)
def _load_nin3_codes_overview() -> dict[str, tuple[str, str]]:
    """NiN 3.0 short code -> (name, hierarchical level), e.g. {"NA-TC08": ("Snøleie", "Hovedtype")}."""
    csv_file = lookup_tables.NIN3_CODES_OVERVIEW_FILE
    lookup = {}
    try:
        with open(csv_file, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter=";"):
                short_code = row.get("Kortkode", "").strip()
                name = row.get("Navn", "").strip()
                hierarchical_level = row.get("Klasse", "").strip()
                if short_code and name and hierarchical_level:
                    lookup[short_code] = (name, hierarchical_level)
    except FileNotFoundError:
        raise FileNotFoundError(f"NiN 3.0 codes overview file not found: {csv_file}") from None
    return lookup


def get_long_name_from_nin_code(nin_code: str) -> tuple[str, str] | None:
    """Full name and hierarchical level of a NiN 3.0 code, or None if unknown.

    Examples:
        >>> get_long_name_from_nin_code("NA-TC08")
        ('Snøleie', 'Hovedtype')
    """
    if not nin_code or not isinstance(nin_code, str):
        return None
    return _load_nin3_codes_overview().get(nin_code.strip())
