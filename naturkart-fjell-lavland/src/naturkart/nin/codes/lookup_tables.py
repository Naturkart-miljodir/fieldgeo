"""The pinned NiN lookup tables shipped as package data.

Versions are pinned by explicit filename rather than resolved as "newest file on
disk", so dropping a new dump into ``resources/`` never silently changes
results.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

RESOURCES_DIR = Path(__file__).parents[1] / "resources"
LOOKUP_TABLES_DIR = RESOURCES_DIR / "lookup_tables"

# Built from the Artsdatabanken NiN 3.0 API dump of 2026-08-20
NIN3_HIERARCHY_FILE = LOOKUP_TABLES_DIR / "20260820_nin_natursystem_hierarchy.json"
NIN3_VARIABEL_DEFINITIONS_FILE = LOOKUP_TABLES_DIR / "20260820_nin_variabel_definitions.json"
# Code -> name table (Artsdatabanken NiN 3.0 code overview of 2025-09-12)
NIN3_CODES_OVERVIEW_FILE = RESOURCES_DIR / "source" / "20250912_nin_codes_overview.csv"

NIN_VERSION_CONVERSION_DIR = LOOKUP_TABLES_DIR / "nin_version_conversion"
NIN23_TO_NIN3_GRUNNTYPE_FILE = NIN_VERSION_CONVERSION_DIR / "nin23_to_nin3_grunntype.json"
NIN23_VARIABEL_CONVERSION_FILE = NIN_VERSION_CONVERSION_DIR / "nin23_variabel_conversion.json"
NIN_MAPPING_UNIT_CONVERSION_DIR = LOOKUP_TABLES_DIR / "nin_mapping_unit_conversion"


def read_json(path: Path, description: str) -> Any:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"NiN {description} file not found: {path}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in {description} file {path}: {e}") from None


@lru_cache(maxsize=1)
def _load_pinned_nin3_hierarchy() -> dict[str, Any]:
    return read_json(NIN3_HIERARCHY_FILE, "hierarchy")


def load_nin3_hierarchy(hierarchy_file: Path | None = None) -> dict[str, Any]:
    """Return the NiN 3.0 natursystem hierarchy.

    Args:
        hierarchy_file: Read this file instead of the pinned default. Only the
            pinned default is cached, so overrides always hit disk.

    Returns:
        The parsed hierarchy: hovedtypegruppe -> hovedtyper -> grunntyper/KLE.
        The cached default is shared by all callers; treat it as read-only.
    """
    if hierarchy_file is None:
        return _load_pinned_nin3_hierarchy()
    return read_json(Path(hierarchy_file), "hierarchy")


@lru_cache(maxsize=1)
def load_nin3_variabel_definitions() -> dict[str, Any]:
    """Return the NiN 3.0 variabel (LM/AD/RM/SA) definitions.

    variabel code -> {navn, kategori, maaleskala, trinn}, where ``trinn`` is
    the ordered list of every value the variabel can take. Shared by all
    callers; treat it as read-only.
    """
    return read_json(NIN3_VARIABEL_DEFINITIONS_FILE, "variabel definitions")


@lru_cache(maxsize=1)
def load_nin23_variabel_conversion() -> dict[str, Any]:
    """Return the NiN 2.3 -> 3.0 variabel trinn conversion table.

    Two maps:
      - ``hovedtype_trinn``: hovedtype-adapted trinn code -> NiN 2.3
        basistrinn, e.g. ``"T4-VM_1" -> ["VM-0", "VM-a"]``
      - ``basistrinn_to_nin3``: NiN 2.3 basistrinn -> NiN 3.0 trinn codes,
        e.g. ``"VM-b" -> ["LM-VM_b", "LM-VM_c"]``

    Shared by all callers; treat it as read-only.
    """
    return read_json(NIN23_VARIABEL_CONVERSION_FILE, "NiN 2.3 variabel conversion")
