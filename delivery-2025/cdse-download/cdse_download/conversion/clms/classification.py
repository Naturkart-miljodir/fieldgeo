"""CLMS classification schemes and land cover definitions.

This module contains land cover classification schemes and vegetation indices definitions.
"""

from typing import Any


def load_land_cover_classes() -> dict[str, Any]:
    """Load land cover classification schemes."""
    return {
        "CORINE": {
            "description": "CORINE Land Cover nomenclature with 44 classes",
            "levels": 3,
            "minimum_mapping_unit": "25ha",
            "classes": {
                "1": "Artificial surfaces",
                "2": "Agricultural areas",
                "3": "Forest and semi natural areas",
                "4": "Wetlands",
                "5": "Water bodies",
            },
        },
        "Urban_Atlas": {
            "description": "Urban Atlas nomenclature for urban areas",
            "levels": 2,
            "minimum_mapping_unit": "0.25ha",
            "classes": {
                "1": "Artificial surfaces",
                "2": "Natural and semi-natural areas",
            },
        },
    }


def load_vegetation_indices() -> dict[str, Any]:
    """Load vegetation indices definitions."""
    return {
        "NDVI": {
            "description": "Normalized Difference Vegetation Index",
            "formula": "(NIR - Red) / (NIR + Red)",
            "range": [-1, 1],
            "units": "dimensionless",
        },
        "LAI": {
            "description": "Leaf Area Index",
            "definition": "One-sided leaf area per unit ground area",
            "units": "m²/m²",
            "range": [0, 15],
        },
        "FAPAR": {
            "description": "Fraction of Absorbed Photosynthetically Active Radiation",
            "definition": "Fraction of PAR absorbed by vegetation",
            "units": "fraction",
            "range": [0, 1],
        },
    }
