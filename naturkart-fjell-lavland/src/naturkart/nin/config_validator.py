"""
Configuration validation for individual dataset configs.

This module validates dataset configuration files against the merged schema
to ensure all required fields are properly mapped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from naturkart.nin.metadata import SCHEMA_FILE
from naturkart.nin.raw_sources import parse_raw_sources

# Written by the harmonizer itself; a column_mappings entry targeting one of
# these is silently overwritten, losing the source values.
AUTO_GENERATED_FIELDS = frozenset(
    {
        "dataset_id",
        "config_hash",
        "harmonize_date",
        "label_type",
        "geometry_type",
        "geometry_hash",
        "polygon_id",
        "nin3_hovedtype_name",
        "source_batch",
        "derived_from",
    }
)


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
            schema_path = SCHEMA_FILE

        self.schema_path = schema_path
        self.merged_schema = self._load_merged_schema()

    def _load_merged_schema(self) -> dict[str, Any]:
        """Load the merged schema configuration."""
        try:
            with open(self.schema_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except (OSError, yaml.YAMLError) as e:
            raise ValueError(f"Failed to load merged schema from {self.schema_path}: {e}") from e

    def validate_config(self, config: dict[str, Any], config_path: Path | None = None) -> ValidationResult:
        """
        Validate a dataset configuration against the merged schema.

        Args:
            config: Dataset configuration dictionary
            config_path: Path the config was loaded from; enables the check
                that filename, dataset_id and output filename agree

        Returns:
            ValidationResult with validation status and any errors/warnings
        """
        errors = []
        warnings = []

        required_fields = [
            "dataset_id",
            "spatial_type",
            "nin_version",
            "column_mappings",
            "processed_save_path",
        ]
        for field in required_fields:
            if field not in config:
                errors.append(f"Missing required field: {field}")

        if "raw_dataset_path" not in config and "raw_dataset_paths" not in config:
            errors.append(
                "Missing required field: must specify either "
                "'raw_dataset_path' (single file) or 'raw_dataset_paths' (list of files)"
            )

        errors.extend(self._validate_raw_sources(config))

        errors.extend(self._validate_naming_consistency(config, config_path))

        if "spatial_type" in config:
            valid_types = ["point", "polygon"]
            if config["spatial_type"] not in valid_types:
                errors.append(f"Invalid spatial_type '{config['spatial_type']}'. Must be one of: {valid_types}")

        if "nin_version" in config:
            valid_versions = ["NiN2.3", "NiN3.0"]
            if config["nin_version"] not in valid_versions:
                warnings.append(
                    f"NiN version '{config['nin_version']}' may not be supported. Valid versions: {valid_versions}"
                )

        if "column_mappings" in config:
            errors.extend(self._validate_column_mappings(config["column_mappings"]))

        if "quality_filters" in config:
            errors.extend(self._validate_quality_filters(config["quality_filters"], config.get("column_mappings")))

        if "preprocessing" in config:
            warnings.extend(self._validate_preprocessing(config["preprocessing"]))

        if "postprocessing" in config:
            postprocessing_errors, postprocessing_warnings = self._validate_postprocessing(config["postprocessing"])
            errors.extend(postprocessing_errors)
            warnings.extend(postprocessing_warnings)

        if "code_aliases" in config:
            if not isinstance(config["code_aliases"], dict):
                errors.append("'code_aliases' must be a dictionary mapping raw codes to canonical codes")
            else:
                for raw, canonical in config["code_aliases"].items():
                    if not isinstance(raw, str) or not isinstance(canonical, str):
                        errors.append(f"code_aliases entries must be string -> string, got: {raw!r} -> {canonical!r}")

        if "accepted_extra_codes" in config:
            if not isinstance(config["accepted_extra_codes"], list):
                errors.append("'accepted_extra_codes' must be a list of NiN code strings")
            else:
                for code in config["accepted_extra_codes"]:
                    if not isinstance(code, str):
                        errors.append(f"accepted_extra_codes entries must be strings, got: {code!r}")

        if "nin23_variabel_columns" in config:
            from naturkart.nin.codes.variabeltrinn import NIN23_FORMATS

            mapping = config["nin23_variabel_columns"]
            if not isinstance(mapping, dict):
                errors.append(
                    "'nin23_variabel_columns' must be a dictionary mapping source columns to a recording format"
                )
            else:
                for column, source_format in mapping.items():
                    if source_format not in NIN23_FORMATS:
                        errors.append(
                            f"nin23_variabel_columns[{column!r}]: unknown format "
                            f"{source_format!r} (supported: {', '.join(NIN23_FORMATS)})"
                        )

        errors.extend(self._validate_paths(config))

        return ValidationResult(is_valid=len(errors) == 0, errors=errors, warnings=warnings)

    def _validate_raw_sources(self, config: dict[str, Any]) -> list[str]:
        """Validate raw input entries: shape, duplicate files, batch keys.

        A file listed twice silently doubles its rows in the harmonized
        output, and two deliveries sharing a batch key make the resulting
        `source_batch` values impossible to tell apart downstream.
        """
        errors: list[str] = []
        try:
            sources = parse_raw_sources(config)
        except (KeyError, TypeError) as exc:
            return [f"Invalid raw input specification: {exc}"]

        seen_paths: dict[Path, int] = {}
        for source in sources:
            seen_paths[source.path] = seen_paths.get(source.path, 0) + 1
        for path, count in seen_paths.items():
            if count > 1:
                errors.append(
                    f"Raw input listed {count} times: {path} — every copy is loaded, duplicating its rows in the output"
                )

        for source in sources:
            if source.survey_date is not None and pd.isna(
                pd.to_datetime(source.survey_date, errors="coerce", utc=True)
            ):
                errors.append(f"Batch '{source.batch}' has an unparseable survey_date fallback: {source.survey_date!r}")

        for source in sources:
            if source.review_exempt_hovedtyper and not source.requires_review:
                errors.append(
                    f"Batch '{source.batch}' lists review_exempt_hovedtyper but is not flagged requires_review"
                )
            if source.expert_verified and source.requires_review:
                errors.append(f"Batch '{source.batch}' is flagged both expert_verified and requires_review")
            for correction in source.corrections:
                match = correction.get("match") if isinstance(correction, dict) else None
                expected = correction.get("expected_rows") if isinstance(correction, dict) else None
                if (
                    not isinstance(match, dict)
                    or not match
                    or (len(match) != 1 and expected is None)
                    or not all(isinstance(v, list) for v in match.values())
                    or not isinstance(correction.get("set"), dict)
                    or not correction["set"]
                    or (expected is not None and (not isinstance(expected, int) or expected < 1))
                ):
                    errors.append(
                        f"Batch '{source.batch}' has a malformed correction "
                        f"{correction!r}: expected match: {{column: [values]}} "
                        "(several columns only with expected_rows: <count>) and "
                        "set: {column: value}"
                    )

        seen_batches: dict[str, list[Path]] = {}
        for source in sources:
            seen_batches.setdefault(source.batch, []).append(source.path)
        for batch, paths in seen_batches.items():
            if len(paths) > 1 and len(set(paths)) > 1:
                errors.append(
                    f"Batch key '{batch}' is used by {len(paths)} different raw "
                    f"inputs ({', '.join(p.name for p in paths)}); give each "
                    f"delivery a distinct 'batch'"
                )

        return errors

    def _validate_naming_consistency(self, config: dict[str, Any], config_path: Path | None) -> list[str]:
        """Require config filename, dataset_id and output filename to agree.

        These three drift apart easily, and a mismatch means one dataset
        appears under two names: its files are named by the output filename
        while the data itself carries `dataset_id`.
        """
        errors: list[str] = []
        dataset_id = config.get("dataset_id")
        if not dataset_id:
            return errors

        save_path = config.get("processed_save_path")
        if save_path:
            output_stem = Path(save_path).stem
            if output_stem != dataset_id:
                errors.append(
                    f"processed_save_path filename '{output_stem}' does not match "
                    f"dataset_id '{dataset_id}'; they must agree"
                )

        if config_path is not None and config_path.stem != dataset_id:
            errors.append(
                f"Config filename '{config_path.stem}' does not match dataset_id "
                f"'{dataset_id}'; rename the file to '{dataset_id}.yaml'"
            )

        return errors

    def _validate_column_mappings(self, column_mappings: dict[str, str]) -> list[str]:
        """Validate column mappings against merged schema output fields."""
        errors = []
        output_schema = self.merged_schema.get("output_schema", {})

        # Check that all required output fields are mapped (except auto-generated ones)
        auto_generated_fields = AUTO_GENERATED_FIELDS
        required_output_fields = [
            field
            for field, props in output_schema.items()
            if props.get("required", False) and field not in auto_generated_fields
        ]

        mapped_output_fields = set(column_mappings.values())

        for required_field in required_output_fields:
            if required_field not in mapped_output_fields:
                errors.append(f"Required output field '{required_field}' is not mapped in column_mappings")

        valid_output_fields = set(output_schema.keys())
        for source_col, target_col in column_mappings.items():
            if target_col not in valid_output_fields:
                errors.append(
                    f"Invalid output field '{target_col}' in column mapping for '{source_col}'. Valid fields: {list(valid_output_fields)}"
                )
            elif target_col in auto_generated_fields:
                errors.append(
                    f"Column mapping '{source_col}' -> '{target_col}' targets an "
                    f"auto-generated field; harmonization overwrites it and the "
                    f"source values are lost. Use 'origin_columns' to record "
                    f"provenance columns such as '{source_col}' verbatim."
                )

        if "geometry" not in mapped_output_fields:
            errors.append("'geometry' field must be mapped in column_mappings")

        return errors

    def _validate_quality_filters(
        self,
        quality_filters: list[dict[str, Any]],
        column_mappings: dict[str, str] | None = None,
    ) -> list[str]:
        """Validate quality filter configurations."""
        errors = []
        mapped_targets = set((column_mappings or {}).values())

        for i, filter_config in enumerate(quality_filters):
            filter_name = filter_config.get("name", f"filter_{i}")

            # drop_duplicates names schema columns and reverse-maps them to source
            # columns; an unmapped name would make the filter silently do nothing.
            for column in filter_config.get("subset", []):
                if column not in mapped_targets:
                    errors.append(
                        f"Quality filter '{filter_name}' deduplicates on "
                        f"'{column}', which no column_mappings entry produces. "
                        "The filter would silently do nothing."
                    )

            if "name" not in filter_config:
                errors.append(f"Quality filter {i} missing required 'name' field")

            if "description" not in filter_config:
                errors.append(f"Quality filter '{filter_name}' missing 'description' field")

            if "method" in filter_config:
                # NOTE: These must match what DatasetHarmonizer._apply_quality_filters implements
                valid_methods = [
                    "drop_duplicates",  # Remove duplicates based on subset columns
                    "exclude_hovedtypegruppe",  # Exclude specific Hovedtypegruppe values
                    "exclude_kartleggingsenhet_pattern",  # Exclude codes matching patterns
                    "include_kartleggingsenhet_pattern",  # Keep only codes matching patterns
                ]
                if filter_config["method"] not in valid_methods:
                    errors.append(
                        f"Quality filter '{filter_name}' has invalid method '{filter_config['method']}'. Valid methods: {valid_methods}"
                    )

            if "condition" not in filter_config and "method" not in filter_config:
                errors.append(f"Quality filter '{filter_name}' must specify either 'condition' or 'method'")

        return errors

    def _validate_preprocessing(self, preprocessing: dict[str, Any]) -> list[str]:
        """Validate preprocessing configurations."""
        warnings = []

        # NOTE: These must match what DatasetHarmonizer actually implements
        known_options = [
            "code_preprocessing",  # NiN code format preprocessing (remove_prefix, convert_kle_format)
            "spatial_deduplication",  # Remove duplicate geometries (enabled, conflict_policy, sort_by)
            "fix_geometries",  # Fix invalid geometries using make_valid()
            "validate_nin_codes",  # Validate and fix NiN codes against hierarchy
            "point_to_polygon",  # Convert points to polygons (buffer_radius)
        ]

        for key in preprocessing:
            if key not in known_options:
                warnings.append(f"Unknown preprocessing option '{key}'. Known options: {known_options}")

        if "code_preprocessing" in preprocessing:
            code_prep = preprocessing["code_preprocessing"]
            if not isinstance(code_prep, dict):
                warnings.append("'code_preprocessing' should be a dictionary")

        if "spatial_deduplication" in preprocessing:
            spatial_dedup = preprocessing["spatial_deduplication"]
            if isinstance(spatial_dedup, dict):
                if "enabled" not in spatial_dedup:
                    warnings.append("'spatial_deduplication' should have 'enabled: true' to be applied")
                # NOTE: These must match what DatasetHarmonizer._apply_spatial_deduplication implements
                valid_policies = [
                    "keep_ranked",
                    "keep_distinct",
                    "drop_conflicts",
                    "drop_all",
                ]
                if spatial_dedup.get("conflict_policy") not in valid_policies:
                    warnings.append(f"'spatial_deduplication' requires 'conflict_policy', one of: {valid_policies}")

        return warnings

    def _validate_postprocessing(self, postprocessing: dict[str, Any]) -> tuple[list[str], list[str]]:
        """
        Validate postprocessing configurations.

        Returns:
            Tuple of (errors, warnings)
        """
        errors = []
        warnings = []

        known_options = ["merge_classes"]

        for key in postprocessing:
            if key not in known_options:
                warnings.append(f"Unknown postprocessing option '{key}'. Known options: {known_options}")

        if "merge_classes" in postprocessing:
            merge_classes = postprocessing["merge_classes"]

            if not isinstance(merge_classes, list):
                errors.append("'postprocessing.merge_classes' must be a list of lists")
            else:
                for i, merge_group in enumerate(merge_classes):
                    if not isinstance(merge_group, list):
                        errors.append(f"'postprocessing.merge_classes[{i}]' must be a list of NiN codes")
                    elif len(merge_group) < 2:
                        warnings.append(
                            f"'postprocessing.merge_classes[{i}]' has fewer than 2 codes - merge requires at least 2 codes"
                        )
                    else:
                        for j, code in enumerate(merge_group):
                            if not isinstance(code, str):
                                errors.append(f"'postprocessing.merge_classes[{i}][{j}]' must be a string (NiN code)")

        return errors, warnings

    def _validate_paths(self, config: dict[str, Any]) -> list[str]:
        """Validate path configurations."""
        errors = []

        valid_extensions = [".gpkg", ".shp", ".geojson", ".parquet"]
        if "raw_dataset_paths" in config and not isinstance(config["raw_dataset_paths"], list):
            errors.append("'raw_dataset_paths' must be a list of file paths")
        elif config.get("raw_dataset_paths") == []:
            errors.append("'raw_dataset_paths' must contain at least one file path")
        else:
            try:
                sources = parse_raw_sources(config)
            except (KeyError, TypeError):
                return errors  # already reported by _validate_raw_sources
            for source in sources:
                if not source.path.exists():
                    errors.append(f"Raw dataset file not found: {source.path}")
                elif source.path.suffix.lower() not in valid_extensions:
                    errors.append(
                        f"Raw dataset path should be a geospatial file ({', '.join(valid_extensions)}): {source.path}"
                    )

        if "processed_save_path" in config:
            if not isinstance(config["processed_save_path"], str):
                errors.append("'processed_save_path' must be a string")
            elif not config["processed_save_path"].endswith((".gpkg", ".parquet")):
                errors.append("'processed_save_path' should end with .gpkg or .parquet extension")

        return errors
