"""
nin-tools: Norwegian Nature Types (NiN) utilities package.

This package provides utilities for working with NiN nature type hierarchies,
version conversions, and analysis of nature type data.
"""

from pathlib import Path

import yaml

from .config_validator import ConfigValidator
from .dataset_harmonizer import DatasetHarmonizer
from .dataset_statistics import NiNDatasetAnalyzer
from .file_utils import copy_file_robust, save_geodataframe_robust
from .nin_conversions import get_hovedtype_of_grunntype_or_kle
from .spatial_filter import AOISpatialFilter

__version__ = "0.1.0"
__all__ = [
    "get_hovedtype_of_grunntype_or_kle",
    "DatasetHarmonizer",
    "AOISpatialFilter",
    "ConfigValidator",
    "NiNDatasetAnalyzer",
    "save_geodataframe_robust",
    "copy_file_robust",
    "get_metadata_columns"
]


def get_metadata_columns() -> set[str]:
    """
    Get metadata column names from merged schema configuration.

    Returns:
        Set of metadata column names that should not be treated as NiN code columns
    """
    schema_path = Path(__file__).parent.parent / "configs" / "merged_schema.yaml"

    with open(schema_path, 'r', encoding='utf-8') as f:
        schema = yaml.safe_load(f)

    # Get all column names from output_schema, plus source tracking columns added during merge
    metadata_cols = set(schema.get('output_schema', {}).keys())

    # Add columns that are added during merging process
    metadata_cols.add('source_dataset')
    metadata_cols.add('source_dataset_id')
    metadata_cols.add('nin_name')  # Added by harmonizer

    return metadata_cols
