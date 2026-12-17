"""
Configuration validation for individual dataset configs.

This module validates dataset configuration files against the merged schema
to ensure all required fields are properly mapped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ValidationResult:
    """Result of configuration validation."""
    is_valid: bool
    errors: list[str]
    warnings: list[str]


class ConfigValidator:
    """Validator for dataset configuration files."""

    def __init__(self, schema_path: Path | None = None):
        """
        Initialize validator with merged schema.

        Args:
            schema_path: Path to merged_schema.yaml. If None, uses default location.
        """
        if schema_path is None:
            schema_path = Path(__file__).parent.parent / "configs" / "merged_schema.yaml"

        self.schema_path = schema_path
        self.merged_schema = self._load_merged_schema()

    def _load_merged_schema(self) -> dict[str, Any]:
        """Load the merged schema configuration."""
        try:
            with open(self.schema_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to load merged schema from {self.schema_path}: {e}")

    def validate_config(self, config: dict[str, Any]) -> ValidationResult:
        """
        Validate a dataset configuration against the merged schema.

        Args:
            config: Dataset configuration dictionary

        Returns:
            ValidationResult with validation status and any errors/warnings
        """
        errors = []
        warnings = []

        # Check required top-level fields
        required_fields = [
            'dataset_name', 'spatial_type', 'nin_version', 'column_mappings',
            'raw_dataset_path', 'processed_save_path'
        ]
        for field in required_fields:
            if field not in config:
                errors.append(f"Missing required field: {field}")

        # Validate spatial_type
        if 'spatial_type' in config:
            valid_types = ['point', 'polygon']
            if config['spatial_type'] not in valid_types:
                errors.append(f"Invalid spatial_type '{config['spatial_type']}'. Must be one of: {valid_types}")

        # Validate nin_version
        if 'nin_version' in config:
            valid_versions = ['NiN2.3', 'NiN3.0']
            if config['nin_version'] not in valid_versions:
                warnings.append(f"NiN version '{config['nin_version']}' may not be supported. Valid versions: {valid_versions}")

        # Validate column mappings against merged schema
        if 'column_mappings' in config:
            errors.extend(self._validate_column_mappings(config['column_mappings']))

        # Validate quality filters
        if 'quality_filters' in config:
            errors.extend(self._validate_quality_filters(config['quality_filters']))

        # Validate preprocessing settings
        if 'preprocessing' in config:
            warnings.extend(self._validate_preprocessing(config['preprocessing']))

        # Validate postprocessing settings
        if 'postprocessing' in config:
            postprocessing_errors, postprocessing_warnings = self._validate_postprocessing(config['postprocessing'])
            errors.extend(postprocessing_errors)
            warnings.extend(postprocessing_warnings)

        # Validate path fields
        errors.extend(self._validate_paths(config))

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )

    def _validate_column_mappings(self, column_mappings: dict[str, str]) -> list[str]:
        """Validate column mappings against merged schema output fields."""
        errors = []
        output_schema = self.merged_schema.get('output_schema', {})

        # Check that all required output fields are mapped (except auto-generated ones)
        auto_generated_fields = {'dataset_id'}  # These are added automatically during processing
        required_output_fields = [
            field for field, props in output_schema.items()
            if props.get('required', False) and field not in auto_generated_fields
        ]

        mapped_output_fields = set(column_mappings.values())

        for required_field in required_output_fields:
            if required_field not in mapped_output_fields:
                errors.append(f"Required output field '{required_field}' is not mapped in column_mappings")

        # Check for valid output field names
        valid_output_fields = set(output_schema.keys())
        for source_col, target_col in column_mappings.items():
            if target_col not in valid_output_fields:
                errors.append(f"Invalid output field '{target_col}' in column mapping for '{source_col}'. Valid fields: {list(valid_output_fields)}")

        # Ensure geometry is always mapped
        if 'geometry' not in mapped_output_fields:
            errors.append("'geometry' field must be mapped in column_mappings")

        return errors

    def _validate_quality_filters(self, quality_filters: list[dict[str, Any]]) -> list[str]:
        """Validate quality filter configurations."""
        errors = []

        for i, filter_config in enumerate(quality_filters):
            filter_name = filter_config.get('name', f'filter_{i}')

            # Check required fields for filters
            if 'name' not in filter_config:
                errors.append(f"Quality filter {i} missing required 'name' field")

            if 'description' not in filter_config:
                errors.append(f"Quality filter '{filter_name}' missing 'description' field")

            # Validate filter method
            if 'method' in filter_config:
                # NOTE: These must match what DatasetHarmonizer._apply_quality_filters implements
                valid_methods = [
                    'drop_duplicates',                   # Remove duplicates based on subset columns
                    'exclude_hovedtypegruppe',           # Exclude specific Hovedtypegruppe values
                    'remove_multi_class',                # Remove entries with multi-class assignments (|)
                    'exclude_kartleggingsenhet_pattern', # Exclude codes matching patterns
                ]
                if filter_config['method'] not in valid_methods:
                    errors.append(f"Quality filter '{filter_name}' has invalid method '{filter_config['method']}'. Valid methods: {valid_methods}")

            # Check that either 'condition' or 'method' is specified
            if 'condition' not in filter_config and 'method' not in filter_config:
                errors.append(f"Quality filter '{filter_name}' must specify either 'condition' or 'method'")

        return errors

    def _validate_preprocessing(self, preprocessing: dict[str, Any]) -> list[str]:
        """Validate preprocessing configurations."""
        warnings = []

        # Check for known preprocessing options
        # NOTE: These must match what DatasetHarmonizer actually implements
        known_options = [
            'code_preprocessing',      # NiN code format preprocessing (remove_prefix, convert_kle_format)
            'spatial_deduplication',   # Remove duplicate geometries (enabled, strategy, sort_by)
            'fix_geometries',          # Fix invalid geometries using make_valid()
            'validate_nin_codes',      # Validate and fix NiN codes against hierarchy
            'point_to_polygon',        # Convert points to polygons (buffer_radius)
        ]

        for key in preprocessing.keys():
            if key not in known_options:
                warnings.append(f"Unknown preprocessing option '{key}'. Known options: {known_options}")

        # Validate code preprocessing
        if 'code_preprocessing' in preprocessing:
            code_prep = preprocessing['code_preprocessing']
            if not isinstance(code_prep, dict):
                warnings.append("'code_preprocessing' should be a dictionary")

        # Validate spatial deduplication
        if 'spatial_deduplication' in preprocessing:
            spatial_dedup = preprocessing['spatial_deduplication']
            if isinstance(spatial_dedup, dict):
                # Check for 'enabled' field
                if 'enabled' not in spatial_dedup:
                    warnings.append("'spatial_deduplication' should have 'enabled: true' to be applied")
                if 'strategy' in spatial_dedup:
                    # NOTE: These must match what DatasetHarmonizer._apply_spatial_deduplication implements
                    valid_strategies = ['single_class_only', 'keep_first_occurrence']
                    if spatial_dedup['strategy'] not in valid_strategies:
                        warnings.append(f"Unknown spatial deduplication strategy. Valid strategies: {valid_strategies}")

        return warnings

    def _validate_postprocessing(self, postprocessing: dict[str, Any]) -> tuple[list[str], list[str]]:
        """
        Validate postprocessing configurations.

        Returns:
            Tuple of (errors, warnings)
        """
        errors = []
        warnings = []

        # Check for known postprocessing options
        known_options = ['merge_classes']

        for key in postprocessing.keys():
            if key not in known_options:
                warnings.append(f"Unknown postprocessing option '{key}'. Known options: {known_options}")

        # Validate merge_classes configuration
        if 'merge_classes' in postprocessing:
            merge_classes = postprocessing['merge_classes']

            # Should be a list of lists
            if not isinstance(merge_classes, list):
                errors.append("'postprocessing.merge_classes' must be a list of lists")
            else:
                for i, merge_group in enumerate(merge_classes):
                    if not isinstance(merge_group, list):
                        errors.append(f"'postprocessing.merge_classes[{i}]' must be a list of NiN codes")
                    elif len(merge_group) < 2:
                        warnings.append(f"'postprocessing.merge_classes[{i}]' has fewer than 2 codes - merge requires at least 2 codes")
                    else:
                        # Check that all items are strings
                        for j, code in enumerate(merge_group):
                            if not isinstance(code, str):
                                errors.append(f"'postprocessing.merge_classes[{i}][{j}]' must be a string (NiN code)")

        return errors, warnings

    def _validate_paths(self, config: dict[str, Any]) -> list[str]:
        """Validate path configurations."""
        errors = []

        # Validate raw_dataset_path
        if 'raw_dataset_path' in config:
            raw_path = Path(config['raw_dataset_path'])
            if not raw_path.exists():
                errors.append(f"Raw dataset file not found: {config['raw_dataset_path']}")
            elif raw_path.suffix.lower() not in ['.gpkg', '.shp', '.geojson']:
                errors.append(f"Raw dataset path should be a geospatial file (.gpkg, .shp, .geojson): {config['raw_dataset_path']}")

        # Validate processed output path
        if 'processed_save_path' in config:
            if not isinstance(config['processed_save_path'], str):
                errors.append("'processed_save_path' must be a string")
            elif not config['processed_save_path'].endswith('.gpkg'):
                errors.append("'processed_save_path' should end with .gpkg extension")

        return errors