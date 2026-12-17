"""Landsat collection mappings for CDSE translation.

This module contains mappings for Landsat missions (8, 9) with different
processing levels and user-friendly aliases.
"""

from typing import ClassVar

# Product-specific mappings for Landsat
LANDSAT_MAPPINGS: ClassVar[dict[str, str]] = {
    "landsat-8-l1": "landsat-8-l1",
    "landsat-8-l2": "landsat-8-l2",
    "landsat-9-l1": "landsat-9-l1",
    "landsat-9-l2": "landsat-9-l2",
    "l8-l1": "landsat-8-l1",
    "l8-l2": "landsat-8-l2",
    "l9-l1": "landsat-9-l1",
    "l9-l2": "landsat-9-l2",
    "landsat-8-level-1": "landsat-8-l1",
    "landsat-8-level-2": "landsat-8-l2",
    "landsat-9-level-1": "landsat-9-l1",
    "landsat-9-level-2": "landsat-9-l2",
}
