"""
Dataset harmonization utilities for NiN datasets.

This module provides tools to harmonize multiple spatial datasets containing
Norwegian Nature Types (NiN) classifications into a unified format. It handles:
- Column mapping and renaming
- Data type standardization
- Quality filtering
- NiN version conversion
- Coordinate reference system harmonization
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import yaml

from .nin_code_validator import NiNCodeValidator
from .nin_conversions import (get_hovedtype_of_grunntype_or_kle,
                              get_long_name_from_nin_code)

ROOT_PATH = Path(__file__).parents[1]

class DatasetHarmonizer:
    """
    Harmonize multiple NiN datasets into a unified schema.

    This class handles the standardization of heterogeneous spatial datasets
    containing NiN classifications, ensuring consistent column names, data types,
    and coordinate reference systems across all input datasets.
    """

    def __init__(self, config_dir: Path | None = None):
        """
        Initialize the harmonizer with configuration directory.

        Args:
            config_dir: Path to configuration directory. If None, uses default
                       location relative to the package.
        """
        if config_dir is None:
            config_dir = Path(__file__).parent.parent / "configs"

        self.config_dir = Path(config_dir)
        self.output_schema = self._load_output_schema()

    def _load_output_schema(self) -> dict[str, Any]:
        """Load output schema configuration."""
        schema_file = self.config_dir / "merged_schema.yaml"

        try:
            with open(schema_file, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Output schema file not found: {schema_file}"
            ) from None
        except yaml.YAMLError as e:
            raise ValueError(
                f"Invalid YAML in schema file {schema_file}: {e}"
            ) from None

    def _load_mapping_unit_conversions(self) -> dict[str, dict[str, Any]]:
        """Load NiN 2.3 mapping unit conversion files."""
        conversions = {}
        mapping_dir = ROOT_PATH / "configs" / "nin_mapping_unit_conversion"

        # Load each mapping pattern
        for pattern in ['B', 'C', 'D', 'E']:
            pattern_file = mapping_dir / f"nin_2_3_{pattern.lower()}_code_to_grunntype_full.json"
            if pattern_file.exists():
                with open(pattern_file, 'r', encoding='utf-8') as f:
                    conversions[pattern] = json.load(f)
                print(f"🔧 Loaded {len(conversions[pattern])} mappings for pattern {pattern} from {pattern_file}")
            else:
                print(f"⚠️ Mapping file not found: {pattern_file}")
                conversions[pattern] = {}

        return conversions


    def harmonize_dataset_from_config(
        self,
        gdf: gpd.GeoDataFrame,
        config: dict[str, Any],
        generate_report: bool = False,
        report_output_dir: str | Path = ROOT_PATH / "data" / "harmonization_reports",
        verbose: bool = False
    ) -> gpd.GeoDataFrame:
        """
        Harmonize a dataset using configuration settings.

        Args:
            gdf: Input GeoDataFrame
            config: Dataset configuration dictionary
            generate_report: Whether to generate harmonization report
            report_output_dir: Directory for reports
            verbose: Enable verbose output

        Returns:
            Harmonized GeoDataFrame
        """
        dataset_id = config['dataset_name']

        # Determine parameters from config
        convert_nin_version = config.get('nin_version') == 'NiN2.3'
        convert_points_to_polygons = config.get('spatial_type') == 'point'

        # Check quality filters for multi-class removal
        remove_multi_class = False
        quality_filters = config.get('quality_filters', [])
        for filter_config in quality_filters:
            if filter_config.get('method') == 'remove_multi_class':
                remove_multi_class = True
                break

        # Get buffer radius from preprocessing if specified
        buffer_radius = 8.92  # Default
        preprocessing = config.get('preprocessing', {})
        if 'point_to_polygon' in preprocessing:
            buffer_radius = preprocessing['point_to_polygon'].get('buffer_radius', buffer_radius)

        if verbose:
            print(f"Processing dataset: {dataset_id}")
            print(f"  Convert NiN version: {convert_nin_version}")
            print(f"  Convert points to polygons: {convert_points_to_polygons}")
            print(f"  Remove multi-class: {remove_multi_class}")
            if convert_points_to_polygons:
                print(f"  Buffer radius: {buffer_radius}m")

        # Use the config directly instead of the broken self.column_mappings approach
        return self._harmonize_with_config(
            gdf=gdf,
            config=config,
            convert_nin_version=convert_nin_version,
            convert_points_to_polygons=convert_points_to_polygons,
            buffer_radius=buffer_radius,
            remove_multi_class=remove_multi_class,
            generate_report=generate_report,
            report_output_dir=report_output_dir
        )

    def _harmonize_with_config(
        self,
        gdf: gpd.GeoDataFrame,
        config: dict[str, Any],
        convert_nin_version: bool = True,
        convert_points_to_polygons: bool = False,
        buffer_radius: float = 8.92,
        remove_multi_class: bool = False,
        generate_report: bool = True,
        report_output_dir: str | Path = ROOT_PATH / "data" / "harmonization_reports",
    ) -> gpd.GeoDataFrame:
        """
        Harmonize a dataset using the provided config directly.

        This is a fixed version that uses the config parameter instead of
        the broken self.column_mappings approach.
        """
        dataset_id = config['dataset_name']

        # Work with a copy to avoid modifying original data
        result_gdf = gdf.copy()

        # Initialize processing report
        from datetime import datetime
        report = {
            'dataset_id': dataset_id,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'initial_rows': len(gdf),
            'initial_columns': len(gdf.columns),
            'steps': [],
            'geometry_fixing': {
                'performed': False,
                'invalid_count': 0,
                'fixed_count': 0,
                'failed_to_fix': 0
            },
            'nin_conversion': {
                'performed': False,
                'from_version': None,
                'to_version': None,
                'conversion_failures': 0
            },
            'point_to_polygon': {
                'performed': False,
                'buffer_radius': None,
                'converted_count': 0
            },
            'multi_class_removal': {
                'performed': False,
                'removed_count': 0
            },
            'class_merging': {
                'performed': False,
                'merge_operations': {},
                'total_merged': 0,
                'merge_groups_count': 0
            },
            'final_rows': None,
            'final_columns': None
        }

        # Fix invalid geometries first if configured
        if "preprocessing" in config and config["preprocessing"].get("fix_geometries", False):
            rows_before = len(result_gdf)
            result_gdf = self._fix_invalid_geometries(result_gdf, report)
            rows_after = len(result_gdf)
            report['steps'].append({
                'step': 'geometry_fixing',
                'description': 'Fix invalid geometries using make_valid()',
                'rows_before': rows_before,
                'rows_after': rows_after,
                'rows_removed': rows_before - rows_after
            })

        # Apply quality filters first (before column mapping)
        if "quality_filters" in config:
            rows_before = len(result_gdf)
            result_gdf = self._apply_quality_filters(result_gdf, config)
            rows_after = len(result_gdf)
            report['steps'].append({
                'step': 'quality_filters',
                'description': 'Apply quality filters',
                'rows_before': rows_before,
                'rows_after': rows_after,
                'rows_removed': rows_before - rows_after
            })

        # Map columns to unified schema
        rows_before = len(result_gdf)
        result_gdf = self._map_columns(result_gdf, config)
        rows_after = len(result_gdf)
        report['steps'].append({
            'step': 'column_mapping',
            'description': 'Map columns to unified schema',
            'rows_before': rows_before,
            'rows_after': rows_after,
            'rows_removed': rows_before - rows_after
        })

        # Apply code preprocessing if configured
        has_preprocessing = (
            "code_preprocessing" in config or
            ("preprocessing" in config and "code_preprocessing" in config.get("preprocessing", {}))
        )
        if has_preprocessing:
            rows_before = len(result_gdf)
            result_gdf = self._preprocess_nin_codes(result_gdf, config)
            rows_after = len(result_gdf)
            report['steps'].append({
                'step': 'code_preprocessing',
                'description': 'Preprocess NiN codes to standard format',
                'rows_before': rows_before,
                'rows_after': rows_after,
                'rows_removed': rows_before - rows_after
            })

        # Apply spatial deduplication if configured
        # Support both top-level and nested under preprocessing
        spatial_dedup_config = config.get("preprocessing", {}).get("spatial_deduplication", {})
        if not spatial_dedup_config:
            spatial_dedup_config = config.get("spatial_deduplication", {})
        if spatial_dedup_config.get("enabled", False):
            rows_before = len(result_gdf)
            result_gdf = self._apply_spatial_deduplication(result_gdf, config)
            rows_after = len(result_gdf)
            report['steps'].append({
                'step': 'spatial_deduplication',
                'description': 'Remove duplicate geometries, keeping single classifications',
                'rows_before': rows_before,
                'rows_after': rows_after,
                'rows_removed': rows_before - rows_after
            })

        # Standardize NiN codes if requested
        if convert_nin_version:
            rows_before = len(result_gdf)
            result_gdf = self._standardize_nin_codes(result_gdf, config, report)
            rows_after = len(result_gdf)
            report['steps'].append({
                'step': 'nin_conversion',
                'description': 'Convert NiN codes between versions',
                'rows_before': rows_before,
                'rows_after': rows_after,
                'rows_removed': rows_before - rows_after
            })

        # Add dataset metadata
        result_gdf["dataset_id"] = dataset_id

        # Ensure polygon_id uniqueness across datasets
        if "polygon_id" in result_gdf.columns:
            result_gdf["polygon_id"] = result_gdf["polygon_id"].astype(str)
            result_gdf["polygon_id"] = dataset_id + "_" + result_gdf["polygon_id"]

        # Standardize CRS if needed
        result_gdf = self._standardize_crs(result_gdf)

        # Convert points to polygons if requested
        if convert_points_to_polygons:
            rows_before = len(result_gdf)
            result_gdf = self._convert_points_to_polygons(result_gdf, buffer_radius)
            rows_after = len(result_gdf)
            report['point_to_polygon']['performed'] = True
            report['point_to_polygon']['buffer_radius'] = buffer_radius
            report['point_to_polygon']['converted_count'] = result_gdf.geometry.geom_type.eq('Polygon').sum()

        # Remove multi-class assignments if requested
        if remove_multi_class:
            rows_before = len(result_gdf)
            result_gdf = self._remove_multi_class_assignments(result_gdf)
            rows_after = len(result_gdf)
            report['multi_class_removal']['performed'] = True
            report['multi_class_removal']['removed_count'] = rows_before - rows_after
            report['steps'].append({
                'step': 'multi_class_removal',
                'description': 'Remove entries with multi-class assignments',
                'rows_before': rows_before,
                'rows_after': rows_after,
                'rows_removed': rows_before - rows_after
            })

        # Validate and fix NiN codes if configured (AFTER NiN version conversion)
        validate_nin_codes = config.get("preprocessing", {}).get("validate_nin_codes", False)
        if validate_nin_codes and 'nin_code' in result_gdf.columns:
            rows_before = len(result_gdf)
            result_gdf, validation_report = self._validate_and_fix_nin_codes(result_gdf, config, report)
            rows_after = len(result_gdf)
            report['steps'].append({
                'step': 'nin_code_validation',
                'description': 'Validate and fix NiN codes to match hierarchy',
                'rows_before': rows_before,
                'rows_after': rows_after,
                'rows_removed': rows_before - rows_after
            })

        # Add nin_name column with full names from nin_code
        if 'nin_code' in result_gdf.columns:
            result_gdf = self._add_nin_name_column(result_gdf)
            report['steps'].append({
                'step': 'add_nin_name',
                'description': 'Add nin_name column with full NiN type names',
                'rows_before': len(result_gdf),
                'rows_after': len(result_gdf),
                'rows_removed': 0
            })

        # Merge classes if configured (post-processing step)
        if 'postprocessing' in config and 'merge_classes' in config['postprocessing']:
            rows_before = len(result_gdf)
            result_gdf = self._merge_classes(result_gdf, config, report)
            rows_after = len(result_gdf)
            report['steps'].append({
                'step': 'class_merging',
                'description': 'Merge ecologically similar classes into single labels',
                'rows_before': rows_before,
                'rows_after': rows_after,
                'rows_removed': rows_before - rows_after
            })

        # Finalize report
        report['final_rows'] = len(result_gdf)
        report['final_columns'] = len(result_gdf.columns)

        # Add KLE expansion data to report
        if hasattr(result_gdf, 'attrs') and 'kle_expansions' in result_gdf.attrs:
            report['kle_expansions'] = result_gdf.attrs['kle_expansions']

        # Add failed KLE mappings to report
        if hasattr(result_gdf, 'attrs') and 'failed_kle_mappings' in result_gdf.attrs:
            report['failed_kle_mappings'] = result_gdf.attrs['failed_kle_mappings']

        # Add detailed multi-class analysis to report
        if remove_multi_class:
            self._analyze_multi_class_impact(result_gdf, report)

        # Generate and save report if requested
        if generate_report:
            self._generate_harmonization_report(report, report_output_dir)

        return result_gdf

    def _apply_quality_filters(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any]
    ) -> gpd.GeoDataFrame:
        """Apply quality filters defined in dataset configuration."""
        result_gdf = gdf.copy()

        for filter_config in dataset_config.get("quality_filters", []):
            filter_name = filter_config.get("name", "unnamed_filter")

            if filter_config.get("method") == "drop_duplicates":
                # Handle drop_duplicates method
                subset = filter_config.get("subset", [])
                if subset:
                    # Map subset columns using column mappings
                    column_mappings = dataset_config.get("column_mappings", {})
                    mapped_subset = []
                    for col in subset:
                        # Look for the column in the mappings (reverse lookup)
                        original_col = None
                        for orig, mapped in column_mappings.items():
                            if mapped == col:
                                original_col = orig
                                break

                        if original_col and original_col in result_gdf.columns:
                            mapped_subset.append(original_col)

                    if mapped_subset:
                        before_count = len(result_gdf)
                        result_gdf = result_gdf.drop_duplicates(subset=mapped_subset, keep="first")
                        after_count = len(result_gdf)
                        print(f"Filter '{filter_name}': {before_count} -> {after_count} rows")

            elif "condition" in filter_config:
                # Handle condition-based filters
                condition = filter_config["condition"]
                before_count = len(result_gdf)

                # Simple condition parsing for common cases
                if ".notna()" in condition:
                    column = condition.replace(".notna()", "")
                    if column in result_gdf.columns:
                        # Filter out both null and empty string values
                        result_gdf = result_gdf[result_gdf[column].notna() & (result_gdf[column] != "")]

                elif " >= " in condition:
                    parts = condition.split(" >= ")
                    if len(parts) == 2:
                        column, threshold = parts[0].strip(), float(parts[1].strip())
                        if column in result_gdf.columns:
                            result_gdf = result_gdf[result_gdf[column] >= threshold]

                elif " != " in condition:
                    parts = condition.split(" != ")
                    if len(parts) == 2:
                        column, value = parts[0].strip(), parts[1].strip()
                        if column in result_gdf.columns:
                            # Handle string values (quoted)
                            if value.startswith("'") and value.endswith("'"):
                                string_value = value.strip("'")
                                result_gdf = result_gdf[result_gdf[column] != string_value]
                            # Handle numeric values
                            else:
                                try:
                                    numeric_value = float(value)
                                    result_gdf = result_gdf[result_gdf[column] != numeric_value]
                                except ValueError:
                                    # If not quoted and not numeric, treat as unquoted string
                                    result_gdf = result_gdf[result_gdf[column] != value]

                after_count = len(result_gdf)
                print(f"Filter '{filter_name}': {before_count} -> {after_count} rows")

            elif filter_config.get("method") == "exclude_hovedtypegruppe":
                # Handle Hovedtypegruppe exclusion
                exclude_values = filter_config.get("exclude_values", [])
                if exclude_values and "Hovedtypegruppe" in result_gdf.columns:
                    before_count = len(result_gdf)
                    result_gdf = result_gdf[~result_gdf["Hovedtypegruppe"].isin(exclude_values)]
                    after_count = len(result_gdf)
                    print(f"Filter '{filter_name}': {before_count} -> {after_count} rows")

            elif filter_config.get("method") == "exclude_kartleggingsenhet_pattern":
                # Handle kartleggingsenhet pattern exclusion
                exclude_patterns = filter_config.get("exclude_patterns", [])

                # Find the nin_code column (works before column mapping)
                nin_code_col = None
                column_mappings = dataset_config.get("column_mappings", {})
                for orig, mapped in column_mappings.items():
                    if mapped == "nin_code":
                        nin_code_col = orig
                        break

                if nin_code_col and nin_code_col in result_gdf.columns and exclude_patterns:
                    before_count = len(result_gdf)

                    # Create mask for rows to keep (not matching any pattern)
                    mask = pd.Series([True] * len(result_gdf), index=result_gdf.index)

                    for pattern in exclude_patterns:
                        # Exclude rows where nin_code contains the pattern
                        pattern_mask = result_gdf[nin_code_col].astype(str).str.contains(pattern, na=False, regex=False)
                        mask = mask & ~pattern_mask

                    result_gdf = result_gdf[mask]
                    after_count = len(result_gdf)
                    print(f"Filter '{filter_name}': {before_count} -> {after_count} rows (excluded patterns: {exclude_patterns})")

        return result_gdf

    def _map_columns(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any]
    ) -> gpd.GeoDataFrame:
        """Map dataset columns to unified schema."""
        column_mappings = dataset_config.get("column_mappings", {})

        # Select only columns that exist in the dataset and are mapped
        available_columns = {}
        for original_col, target_col in column_mappings.items():
            if original_col in gdf.columns:
                available_columns[original_col] = target_col

        # Select and rename columns
        result_gdf = gdf[list(available_columns.keys())].copy()
        result_gdf = result_gdf.rename(columns=available_columns)

        return result_gdf

    def _standardize_nin_codes(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any],
        report: dict | None = None
    ) -> gpd.GeoDataFrame:
        """Convert NiN codes to target version."""
        result_gdf = gdf.copy()

        # Get NiN version info from config
        source_version = dataset_config.get("nin_version", "NiN2.3")
        target_version = self.output_schema.get("nin_standardization", {}).get("target_version", "NiN3.0")

        # Update report with conversion info
        if report:
            report['nin_conversion']['performed'] = True
            report['nin_conversion']['from_version'] = source_version
            report['nin_conversion']['to_version'] = target_version

        if source_version == target_version:
            return result_gdf

        # Convert NiN codes in relevant columns
        nin_columns = ["nin_code"]

        for col in nin_columns:
            if col not in result_gdf.columns:
                continue

            print(f"Converting {col} from {source_version} to {target_version}...")

            # Create new column for converted codes
            converted_col = f"{col}_converted"
            result_gdf[converted_col] = None

            # Track rows with successful conversions
            successful_indices: list = []
            conversion_failures: list[tuple] = []
            multi_class_assignments: dict[str, dict] = {}  # Track codes that lead to multiple hovedtyper
            kle_expansion_chains: dict[str, dict] = {}  # Track full KLE → grunntyper → hovedtyper expansion

            for idx, nin_code in result_gdf[col].items():
                if pd.isna(nin_code) or nin_code == "":
                    continue

                try:
                    nin_code_str = str(nin_code).strip()

                    # Handle pipe-separated codes (from KLE expansion)
                    if "|" in nin_code_str:
                        # Split, convert each part, then recombine
                        individual_codes = nin_code_str.split("|")
                        converted_parts = []

                        for individual_code in individual_codes:
                            converted = get_hovedtype_of_grunntype_or_kle(
                                individual_code.strip(),
                                from_version=source_version,
                                to_version=target_version
                            )

                            if converted:
                                if isinstance(converted, list):
                                    converted_parts.extend(converted)
                                else:
                                    converted_parts.append(converted)

                        if converted_parts:
                            # Remove duplicates and sort
                            unique_converted = sorted(list(set(converted_parts)))
                            result_gdf.loc[idx, converted_col] = "|".join(unique_converted) if len(unique_converted) > 1 else unique_converted[0]
                            successful_indices.append(idx)
                        else:
                            conversion_failures.append((idx, nin_code, "No mappings found for any part"))

                    else:
                        # Handle single codes (existing logic)
                        converted = get_hovedtype_of_grunntype_or_kle(
                            nin_code_str,
                            from_version=source_version,
                            to_version=target_version
                        )

                        if converted:
                            # Clean the original code for tracking
                            clean_original = nin_code_str.strip().split()[0]

                            # Track KLE expansion chain if this is a KLE code
                            if '-C-' in clean_original:
                                from .nin_conversions import \
                                    _load_kle_to_grunntype_mapping
                                try:
                                    kle_mapping = _load_kle_to_grunntype_mapping()
                                    mapped_grunntyper = kle_mapping.get(clean_original, [])

                                    if mapped_grunntyper and isinstance(converted, list) and len(converted) > 1:
                                        # This KLE maps to grunntyper that lead to multiple hovedtyper
                                        kle_expansion_chains[clean_original] = {
                                            'grunntyper': mapped_grunntyper,
                                            'hovedtyper': converted,
                                            'count': kle_expansion_chains.get(clean_original, {}).get('count', 0) + 1
                                        }
                                except Exception:
                                    pass  # Skip tracking if there's an issue

                            # Handle both single strings and lists
                            if isinstance(converted, list):
                                # For multiple mappings, track as multi-class
                                if len(converted) > 1:
                                    multi_class_assignments[clean_original] = {
                                        'original_code': nin_code_str,
                                        'hovedtyper': converted,
                                        'count': multi_class_assignments.get(clean_original, {}).get('count', 0) + 1
                                    }
                                result_gdf.loc[idx, converted_col] = "|".join(converted) if len(converted) > 1 else converted[0]
                            else:
                                result_gdf.loc[idx, converted_col] = converted
                            successful_indices.append(idx)
                        else:
                            clean_original = nin_code_str.strip().split()[0]
                            conversion_failures.append((idx, clean_original, "No mapping found"))

                except Exception as e:
                    try:
                        clean_original = nin_code_str.strip().split()[0] if 'nin_code_str' in locals() and nin_code_str else str(nin_code).strip().split()[0]
                    except Exception:
                        clean_original = str(nin_code)
                    conversion_failures.append((idx, clean_original, str(e)))

            # Report conversion failures
            if conversion_failures:
                if report:
                    report['nin_conversion']['conversion_failures'] = len(conversion_failures)

                    # Store detailed failure information for the report
                    failure_details: dict[str, dict[str, int]] = {}
                    for idx, code, reason in conversion_failures:
                        if reason not in failure_details:
                            failure_details[reason] = {}
                        if code not in failure_details[reason]:
                            failure_details[reason][code] = 0
                        failure_details[reason][code] += 1

                    report['nin_conversion']['failure_details'] = failure_details
                    report['nin_conversion']['multi_class_assignments'] = multi_class_assignments
                    report['nin_conversion']['kle_expansion_chains'] = kle_expansion_chains

                print(f"Warning: {len(conversion_failures)} NiN codes could not be converted:")
                # Group failures by reason for cleaner output
                failure_groups: dict[str, list] = {}
                for idx, code, reason in conversion_failures:
                    if reason not in failure_groups:
                        failure_groups[reason] = []
                    failure_groups[reason].append(code)

                for reason, codes in failure_groups.items():
                    unique_codes = list(set(codes))
                    print(f"  {reason}: {len(codes)} entries ({len(unique_codes)} unique codes)")
                    for code in unique_codes[:5]:  # Show first 5 examples
                        count = codes.count(code)
                        print(f"    '{code}': {count} entries")
                    if len(unique_codes) > 5:
                        print(f"    ... and {len(unique_codes) - 5} more")
            else:
                if report:
                    report['nin_conversion']['conversion_failures'] = 0
                    report['nin_conversion']['failure_details'] = {}
                    report['nin_conversion']['multi_class_assignments'] = multi_class_assignments
                    report['nin_conversion']['kle_expansion_chains'] = kle_expansion_chains

            # Filter to only rows with successful conversions
            if successful_indices:
                result_gdf = result_gdf.loc[successful_indices]
                print(f"Filtered out {len(conversion_failures)} rows with unconvertible NiN codes")
            else:
                print("Warning: No successful NiN conversions found!")
                result_gdf = result_gdf.iloc[0:0]  # Empty dataframe

            # Replace original column with converted one
            result_gdf[col] = result_gdf[converted_col]
            result_gdf = result_gdf.drop(columns=[converted_col])

        return result_gdf

    def _standardize_crs(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Standardize coordinate reference system."""
        target_crs = self.output_schema.get("crs", {}).get("output_crs", "EPSG:25833")

        if gdf.crs is None:
            # Assume default CRS if not specified
            default_crs = self.output_schema.get("crs", {}).get("input_crs", "EPSG:25833")
            gdf = gdf.set_crs(default_crs)
            print(f"Warning: No CRS specified, assuming {default_crs}")

        if str(gdf.crs) != target_crs:
            gdf = gdf.to_crs(target_crs)
            print(f"Converted CRS to {target_crs}")

        return gdf

    def _convert_points_to_polygons(self, gdf: gpd.GeoDataFrame, buffer_radius: float = 8.92) -> gpd.GeoDataFrame:
        """
        Convert point geometries to circular polygons using buffer.

        Args:
            gdf: GeoDataFrame with point geometries
            buffer_radius: Radius in meters for the buffer (default 8.92m for ~250m²)

        Returns:
            GeoDataFrame with polygon geometries
        """
        result_gdf = gdf.copy()

        # Check if we have point geometries
        point_count = result_gdf.geometry.geom_type.eq('Point').sum()
        if point_count == 0:
            print("No point geometries found, skipping buffer conversion")
            return result_gdf

        # Ensure we're in a projected CRS for accurate buffering
        if result_gdf.crs is None or result_gdf.crs.is_geographic:
            print("Warning: Geographic CRS detected, buffering may not be accurate")

        # Apply buffer to convert points to polygons
        before_count = point_count
        result_gdf.geometry = result_gdf.geometry.buffer(buffer_radius)
        after_count = result_gdf.geometry.geom_type.eq('Polygon').sum()

        print(f"Converted {before_count} points to {after_count} polygons with {buffer_radius}m buffer")

        return result_gdf

    def _remove_multi_class_assignments(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Remove entries with multi-class assignments (containing '|').

        Args:
            gdf: GeoDataFrame to filter

        Returns:
            GeoDataFrame with only single-class assignments
        """
        result_gdf = gdf.copy()

        if 'nin_code' not in result_gdf.columns:
            print("Warning: No 'nin_code' column found, skipping multi-class removal")
            return result_gdf

        # Filter out rows with multi-class assignments (containing '|')
        before_count = len(result_gdf)
        single_class_mask = ~result_gdf['nin_code'].str.contains('\\|', na=False, regex=True)
        result_gdf = result_gdf[single_class_mask]
        after_count = len(result_gdf)

        removed_count = before_count - after_count
        print(f"Multi-class filter: {before_count} -> {after_count} rows ({removed_count} multi-class entries removed)")

        return result_gdf

    def _analyze_multi_class_impact(self, gdf: gpd.GeoDataFrame, report: dict) -> None:
        """Analyze the impact of multi-class assignment processing."""
        if 'nin_code' not in gdf.columns:
            return

        # Count different types of codes
        total_codes = len(gdf)
        valid_codes = gdf[gdf['nin_code'].notna()]
        pipe_separated = valid_codes[valid_codes['nin_code'].astype(str).str.contains('\\|', na=False, regex=True)]
        single_codes = valid_codes[~valid_codes['nin_code'].astype(str).str.contains('\\|', na=False, regex=True)]

        # Get examples of different code types
        examples = {
            'pipe_separated': pipe_separated['nin_code'].head(10).tolist() if len(pipe_separated) > 0 else [],
            'single_codes': single_codes['nin_code'].head(5).tolist() if len(single_codes) > 0 else []
        }

        report['multi_class_analysis'] = {
            'total_codes': total_codes,
            'valid_codes': len(valid_codes),
            'pipe_separated_count': len(pipe_separated),
            'single_codes_count': len(single_codes),
            'pipe_separated_percentage': len(pipe_separated) / len(valid_codes) * 100 if len(valid_codes) > 0 else 0,
            'examples': examples
        }

        print("\n📊 Multi-Class Analysis:")
        print(f"  Total codes: {total_codes:,}")
        print(f"  Valid codes: {len(valid_codes):,}")
        print(f"  Pipe-separated (multi-class): {len(pipe_separated):,} ({len(pipe_separated)/len(valid_codes)*100:.1f}%)")
        print(f"  Single codes: {len(single_codes):,} ({len(single_codes)/len(valid_codes)*100:.1f}%)")

        if examples['pipe_separated']:
            print(f"  Examples of pipe-separated codes: {examples['pipe_separated'][:3]}")

    def _generate_harmonization_report(self, report: dict, output_dir: str | Path) -> None:
        """
        Generate and save a comprehensive harmonization report.

        Args:
            report: Report dictionary with processing statistics
            output_dir: Directory to save the report
        """
        from pathlib import Path

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Create filename with timestamp
        timestamp = report['timestamp'].replace(' ', '_').replace(':', '-')
        report_filename = f"harmonization_report_{report['dataset_id']}_{timestamp}.md"
        report_path = output_path / report_filename

        # Generate markdown report
        report_content = self._format_harmonization_report(report)

        # Save report
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"Harmonization report saved to: {report_path}")

    def _format_harmonization_report(self, report: dict) -> str:
        """Format the harmonization report as markdown."""

        # Calculate overall statistics
        initial_rows = report['initial_rows']
        final_rows = report['final_rows']
        total_removed = initial_rows - final_rows
        removal_percentage = (total_removed / initial_rows * 100) if initial_rows > 0 else 0

        content = f"""# Dataset Harmonization Report

**Dataset ID:** {report['dataset_id']}
**Timestamp:** {report['timestamp']}
**Processing Pipeline:** NiN Dataset Harmonizer

---

## Summary

- **Initial Rows:** {initial_rows:,}
- **Final Rows:** {final_rows:,}
- **Total Removed:** {total_removed:,} ({removal_percentage:.1f}%)
- **Initial Columns:** {report['initial_columns']}
- **Final Columns:** {report['final_columns']}

---

## Processing Steps

"""

        # Add details for each processing step
        for step in report['steps']:
            step_name = step['step'].replace('_', ' ').title()
            removal_pct = (step['rows_removed'] / step['rows_before'] * 100) if step['rows_before'] > 0 else 0

            content += f"""### {step_name}

**Description:** {step['description']}
- **Before:** {step['rows_before']:,} rows
- **After:** {step['rows_after']:,} rows
- **Removed:** {step['rows_removed']:,} rows ({removal_pct:.1f}%)

"""

        # Add geometry fixing details
        if report['geometry_fixing']['performed']:
            content += f"""---

## Geometry Fixing

- **Performed:** Yes
- **Invalid Geometries Found:** {report['geometry_fixing']['invalid_count']}
- **Successfully Fixed:** {report['geometry_fixing']['fixed_count']}
- **Failed to Fix (removed):** {report['geometry_fixing']['failed_to_fix']}

This step uses Shapely's `make_valid()` function to repair invalid geometries,
similar to QGIS "Fix Geometries" functionality. Common issues fixed include:
- Self-intersections
- Duplicate vertices
- Invalid polygon structures
- Unclosed rings

"""

        # Add NiN code validation details
        if 'nin_code_validation' in report and report['nin_code_validation']:
            val_report = report['nin_code_validation']
            content += f"""---

## NiN Code Validation and Fixing

- **Total Codes Checked:** {val_report['total_codes']:,}
- **Valid Codes:** {val_report['valid_count']:,} ({val_report['valid_percentage']:.1f}%)
- **Fixed Codes:** {val_report['fixed_count']:,} ({val_report['fixed_percentage']:.1f}%)
- **Unfixable Codes (removed):** {val_report['unfixable_count']:,} ({val_report['unfixable_percentage']:.1f}%)

This step validates NiN codes against the official NiN 3.0 hierarchy and attempts
to fix common issues such as missing "NA-" prefixes (e.g., "TA01" → "NA-TA01").

"""
            if val_report['unfixable_codes']:
                content += "### Unfixable Codes\n\n"
                content += "| Code | Occurrences |\n"
                content += "|------|-------------|\n"
                sorted_unfixable = sorted(
                    val_report['unfixable_codes'].items(),
                    key=lambda x: x[1],
                    reverse=True
                )
                for code, count in sorted_unfixable[:20]:
                    content += f"| `{code}` | {count} |\n"
                if len(sorted_unfixable) > 20:
                    remaining = len(sorted_unfixable) - 20
                    content += f"\n*... and {remaining} more unique unfixable codes*\n"
                content += "\n"

        # Add NiN conversion details
        if report['nin_conversion']['performed']:
            content += f"""---

## NiN Version Conversion

- **Performed:** Yes
- **From Version:** {report['nin_conversion']['from_version']}
- **To Version:** {report['nin_conversion']['to_version']}
- **Conversion Failures:** {report['nin_conversion']['conversion_failures']}

"""
            # Add detailed failure breakdown if available
            if report['nin_conversion']['conversion_failures'] > 0 and 'failure_details' in report['nin_conversion']:
                failure_details = report['nin_conversion']['failure_details']
                content += "### Conversion Failure Details\n\n"

                for reason, codes in failure_details.items():
                    total_entries = sum(codes.values())
                    unique_codes = len(codes)
                    content += f"**{reason}:** {total_entries} entries ({unique_codes} unique codes)\n\n"

                    # Show all codes with counts
                    sorted_codes = sorted(codes.items(), key=lambda x: x[1], reverse=True)
                    for code, count in sorted_codes:
                        content += f"- `{code}`: {count} entries\n"
                    content += "\n"

            # Add multi-class assignment details if available
            if 'multi_class_assignments' in report['nin_conversion'] and report['nin_conversion']['multi_class_assignments']:
                multi_class_data = report['nin_conversion']['multi_class_assignments']
                content += "### Multi-Class Assignment Details\n\n"
                content += "Codes that converted to multiple hovedtyper:\n\n"

                # Sort by count (most frequent first)
                sorted_multi_class = sorted(
                    multi_class_data.items(),
                    key=lambda x: x[1]['count'],
                    reverse=True
                )

                for clean_code, data in sorted_multi_class:
                    content += f"- `{clean_code}` → {data['hovedtyper']} ({data['count']} entries)\n"
                content += "\n"

            # Add KLE expansion chain details if available
            if 'kle_expansion_chains' in report['nin_conversion'] and report['nin_conversion']['kle_expansion_chains']:
                kle_chain_data = report['nin_conversion']['kle_expansion_chains']
                content += "### KLE Expansion Chain Details\n\n"
                content += "NiN 2.3 KLE codes that map to multiple grunntyper leading to multiple NiN 3.0 hovedtyper:\n\n"

                # Sort by count (most frequent first)
                sorted_kle_chains = sorted(
                    kle_chain_data.items(),
                    key=lambda x: x[1]['count'],
                    reverse=True
                )

                for kle_code, data in sorted_kle_chains:
                    grunntyper_str = ", ".join(data['grunntyper'])
                    hovedtyper_str = ", ".join(data['hovedtyper'])
                    content += f"- `{kle_code}` → [{grunntyper_str}] → [{hovedtyper_str}] ({data['count']} entries)\n"
                content += "\n"

        # Add point-to-polygon conversion details
        if report['point_to_polygon']['performed']:
            content += f"""---

## Point-to-Polygon Conversion

- **Performed:** Yes
- **Buffer Radius:** {report['point_to_polygon']['buffer_radius']} meters
- **Polygons Created:** {report['point_to_polygon']['converted_count']}

"""

        # Add KLE expansion analysis
        if 'kle_expansions' in report and report['kle_expansions']['single_to_multiple'] > 0:
            kle_data = report['kle_expansions']
            content += f"""---

## Kartleggingsenhet (KLE) Expansion Analysis

- **KLE codes mapping to multiple grunntyper:** {kle_data['single_to_multiple']}
- **Cases leading to different NiN 3.0 hovedtyper:** {kle_data['different_hovedtyper']}
- **Unique expansion patterns:** {len(kle_data['all_expansions'])}

"""
            if kle_data['all_expansions']:
                content += "### Complete List of Multi-Hovedtype Expansions\n\n"
                content += "| KLE Code | KLE Name | NiN 2.3 Grunntyper | NiN 3.0 Hovedtyper | Hovedtype Names | Occurrences |\n"
                content += "|----------|----------|-------------------|-------------------|-----------------|-------------|\n"

                # Sort by count (descending) to show most frequent expansions first
                sorted_expansions = sorted(
                    kle_data['all_expansions'].items(),
                    key=lambda x: x[1]['count'],
                    reverse=True
                )

                for kle_code, expansion_data in sorted_expansions:
                    # Get KLE name
                    kle_name_info = get_long_name_from_nin_code(kle_code)
                    kle_name = kle_name_info[0] if kle_name_info else ""

                    grunntyper_str = ", ".join(expansion_data['nin23_grunntyper'])
                    hovedtyper_str = ", ".join(expansion_data['preview_nin3_hovedtyper'])

                    # Get hovedtype names
                    hovedtype_names = []
                    for ht_code in expansion_data['preview_nin3_hovedtyper']:
                        ht_name_info = get_long_name_from_nin_code(ht_code)
                        if ht_name_info:
                            hovedtype_names.append(ht_name_info[0])
                    hovedtype_names_str = ", ".join(hovedtype_names) if hovedtype_names else ""

                    count = expansion_data['count']
                    content += f"| `{kle_code}` | {kle_name} | `{grunntyper_str}` | `{hovedtyper_str}` | {hovedtype_names_str} | {count} |\n"
                content += "\n"

        # Add failed KLE mappings analysis
        if 'failed_kle_mappings' in report and report['failed_kle_mappings']:
            failed_mappings = report['failed_kle_mappings']
            total_failed = sum(failed_mappings.values())
            unique_failed = len(failed_mappings)

            content += f"""---

## Failed KLE Mappings

- **Total failed KLE lookups:** {total_failed}
- **Unique codes without mappings:** {unique_failed}

### Details of Failed KLE Mappings

| KLE Code | Occurrences | Note |
|----------|-------------|------|
"""
            # Sort by occurrence count (descending)
            sorted_failures = sorted(failed_mappings.items(), key=lambda x: x[1], reverse=True)

            for kle_code, count in sorted_failures:
                content += f"| `{kle_code}` | {count} | No mapping found in conversion files |\n"

            content += "\n"

        # Add multi-class removal details
        if report['multi_class_removal']['performed']:
            content += f"""---

## Multi-Class Assignment Removal

- **Performed:** Yes
- **Entries Removed:** {report['multi_class_removal']['removed_count']}

"""

        # Add class merging details
        if report['class_merging']['performed']:
            content += f"""---

## Class Merging (Post-processing)

- **Performed:** Yes
- **Merge Groups:** {report['class_merging']['merge_groups_count']}
- **Total Rows Affected:** {report['class_merging']['total_merged']}

This post-processing step merged ecologically similar or rare classes into single
labels using pipe-separated NiN codes for cross-hovedtype compatibility.

### Merge Operations

"""
            # Add detailed merge operations
            for merged_label, source_stats in report['class_merging']['merge_operations'].items():
                total_for_group = sum(source_stats.values())
                content += f"**Merged Label:** `{merged_label}` ({total_for_group} rows total)\n\n"
                content += "| Source Class | Rows Merged |\n"
                content += "|--------------|-------------|\n"
                for source_code, count in sorted(source_stats.items()):
                    content += f"| `{source_code}` | {count} |\n"
                content += "\n"

        content += f"""---

## Technical Details

- **Tool:** NiN Dataset Harmonizer
- **Report Generated:** {report['timestamp']}
- **Final Data Quality:** {final_rows:,} rows with validated NiN classifications

"""

        return content

    def _preprocess_nin_codes(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any]
    ) -> gpd.GeoDataFrame:
        """Preprocess NiN codes to standard format."""
        result_gdf = gdf.copy()
        # Handle both old and new config formats
        preprocessing_config = dataset_config.get("preprocessing", {}).get("code_preprocessing", {})
        if not preprocessing_config:
            preprocessing_config = dataset_config.get("code_preprocessing", {})

        if "nin_code" not in result_gdf.columns:
            return result_gdf

        # Remove prefix FIRST (do this BEFORE KLE conversion to ensure clean lookups)
        remove_prefix = preprocessing_config.get("remove_prefix")
        if remove_prefix:
            print(f"🔧 Removing prefix '{remove_prefix}' before KLE conversion...")
            result_gdf["nin_code"] = result_gdf["nin_code"].str.replace(f"^{remove_prefix}", "", regex=True)

        # Convert KLE format if specified (do this AFTER prefix removal)
        if preprocessing_config.get("convert_kle_format", False):
            print("🔧 Starting KLE format conversion...")
            # Load mapping unit conversion mappings
            mapping_conversions = self._load_mapping_unit_conversions()
            print(f"🔧 Loaded {sum(len(m) for m in mapping_conversions.values())} mapping conversions")

            # Track kartleggingsenhet expansions for reporting
            kle_expansions = {
                'single_to_multiple': 0,  # KLE codes that map to multiple grunntyper
                'different_hovedtyper': 0,  # Cases where multiple grunntyper have different NiN 3.0 hovedtyper
                'all_expansions': {}  # ALL unique expansion cases (KLE -> different hovedtyper)
            }

            # Track failed KLE mappings for reporting
            failed_kle_mappings = {}

            # Track I-class codes (ice/snow systems) that are skipped - only log once
            i_class_skipped = False

            def convert_kle_format(code):
                nonlocal i_class_skipped

                if pd.isna(code):
                    return code

                code_str = str(code)
                original_code = code_str

                # Skip KLE conversion for I-classes (ice/snow systems) - they don't have mapping files
                if code_str.startswith('I'):
                    if not i_class_skipped:
                        print("❄️ Skipping KLE conversion for ice/snow systems (I-classes)")
                        i_class_skipped = True
                    return code_str

                # Handle mapping unit codes (C, D, E, B patterns) conversion to grunntyper
                for pattern in ['C', 'D', 'E', 'B']:
                    if f'-{pattern}-' in code_str:
                        if pattern in mapping_conversions:
                            if code_str in mapping_conversions[pattern]:
                                # Get the mapped grunntyper
                                grunntyper = mapping_conversions[pattern][code_str]

                                if isinstance(grunntyper, list) and len(grunntyper) > 1:
                                    # Track expansion: one KLE maps to multiple grunntyper
                                    kle_expansions['single_to_multiple'] += 1

                                    # Preview what NiN 3.0 hovedtyper these will map to (for tracking)
                                    preview_nin3_hovedtyper = set()
                                    for nin23_grunntype in grunntyper:
                                        nin3_result = get_hovedtype_of_grunntype_or_kle(nin23_grunntype, "NiN2.3", "NiN3.0")
                                        if nin3_result:
                                            if isinstance(nin3_result, list):
                                                preview_nin3_hovedtyper.update(nin3_result)
                                            else:
                                                preview_nin3_hovedtyper.add(nin3_result)

                                    if len(preview_nin3_hovedtyper) > 1:
                                        kle_expansions['different_hovedtyper'] += 1

                                        # Store ALL unique expansion cases
                                        kle_expansions['all_expansions'][original_code] = {
                                            'nin23_grunntyper': grunntyper,
                                            'preview_nin3_hovedtyper': sorted(list(preview_nin3_hovedtyper)),
                                            'count': kle_expansions['all_expansions'].get(original_code, {}).get('count', 0) + 1
                                        }

                                    # Return ALL NiN 2.3 grunntyper as pipe-separated
                                    # Let the normal NiN conversion step handle the 2.3→3.0 conversion
                                    return "|".join(grunntyper)

                                elif isinstance(grunntyper, list) and grunntyper:
                                    return grunntyper[0]
                                elif isinstance(grunntyper, str):
                                    return grunntyper
                            else:
                                # Track failed mapping for report (no console output)
                                if code_str not in failed_kle_mappings:
                                    failed_kle_mappings[code_str] = 0
                                failed_kle_mappings[code_str] += 1
                                # Return original code since this pattern matched but no mapping found
                                return code_str
                        else:
                            # Pattern not in mapping conversions - return original code
                            return code_str

                return code_str

            # Sample some codes before conversion for debugging
            sample_codes = result_gdf["nin_code"].dropna().head(10).tolist()
            print(f"🔧 Sample codes before KLE conversion: {sample_codes}")

            result_gdf["nin_code"] = result_gdf["nin_code"].apply(convert_kle_format)

            # Sample some codes after conversion for debugging
            sample_codes_after = result_gdf["nin_code"].dropna().head(10).tolist()
            print(f"🔧 Sample codes after KLE conversion: {sample_codes_after}")

            # Report kartleggingsenhet expansion tracking
            if kle_expansions['single_to_multiple'] > 0:
                print("KLE Expansion Analysis:")
                print(f"  Kartleggingsenheter mapping to multiple grunntyper: {kle_expansions['single_to_multiple']}")
                print(f"  Cases leading to different NiN 3.0 hovedtyper: {kle_expansions['different_hovedtyper']}")
                print(f"  Unique expansion patterns: {len(kle_expansions['all_expansions'])}")

                if kle_expansions['all_expansions']:
                    print("  First 5 expansion patterns:")
                    for i, (kle_code, expansion_data) in enumerate(list(kle_expansions['all_expansions'].items())[:5]):
                        print(f"    {kle_code} → {expansion_data['nin23_grunntyper']} → {expansion_data['preview_nin3_hovedtyper']} (count: {expansion_data['count']})")

            # Store KLE expansion data in result for report
            result_gdf.attrs['kle_expansions'] = kle_expansions
            result_gdf.attrs['failed_kle_mappings'] = failed_kle_mappings

        print(f"Code preprocessing completed: {len(result_gdf)} records")
        return result_gdf

    def _apply_spatial_deduplication(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any]
    ) -> gpd.GeoDataFrame:
        """Remove duplicate geometries using configured strategy."""
        result_gdf = gdf.copy()

        # Get spatial deduplication config
        spatial_config = dataset_config.get("preprocessing", {}).get("spatial_deduplication", {})
        if not spatial_config:
            spatial_config = dataset_config.get("spatial_deduplication", {})

        strategy = spatial_config.get("strategy", "single_class_only")

        print(f"🔄 Applying spatial deduplication strategy: {strategy}")

        # Create geometry signature for duplicate detection
        result_gdf["geom_wkt"] = result_gdf.geometry.apply(lambda x: x.wkt)

        if strategy == "keep_first_occurrence":
            # Sort by specified columns to prioritize which records to keep
            sort_by = spatial_config.get("sort_by", [])
            ascending = spatial_config.get("ascending", True)

            if sort_by:
                # Ensure sort columns exist
                available_sort_cols = [col for col in sort_by if col in result_gdf.columns]
                if available_sort_cols:
                    print(f"🔄 Sorting by {available_sort_cols} (ascending={ascending}) before deduplication")
                    result_gdf = result_gdf.sort_values(available_sort_cols, ascending=ascending)

            # Group by geometry and keep first occurrence for each geometry
            rows_before = len(result_gdf)
            result_gdf = result_gdf.drop_duplicates(subset=["geom_wkt"], keep="first")
            rows_after = len(result_gdf)

            print(f"Spatial deduplication (keep_first): {rows_before} -> {rows_after} rows ({rows_before - rows_after} duplicates removed)")

        else:  # "single_class_only" (original behavior)
            # Group by geometry and filter out multi-class groups
            geometry_groups = result_gdf.groupby("geom_wkt")
            single_class_records = []

            for geom_wkt, group in geometry_groups:
                if len(group) == 1:
                    # Single record for this geometry - keep it
                    single_class_records.append(group)
                # Skip groups with multiple records (multi-class assignments)

            if single_class_records:
                result_gdf = pd.concat(single_class_records, ignore_index=True)
            else:
                # No single-class records found
                result_gdf = result_gdf.iloc[0:0]

            print(f"Spatial deduplication (single_class_only): {len(result_gdf)} single-class records remaining")

        # Remove the temporary geometry column
        result_gdf = result_gdf.drop(columns=["geom_wkt"])
        return result_gdf  # type: ignore[return-value]

    def _validate_and_fix_nin_codes(
        self,
        gdf: gpd.GeoDataFrame,
        config: dict[str, Any],
        report: dict | None = None
    ) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
        """
        Validate and fix NiN codes to ensure they match the hierarchy.

        This handles common issues like missing NA- prefixes (e.g., "TA01" → "NA-TA01").

        Args:
            gdf: GeoDataFrame to validate
            config: Dataset configuration
            report: Optional report dictionary to update

        Returns:
            Tuple of (fixed GeoDataFrame, validation report)
        """
        result_gdf = gdf.copy()

        if 'nin_code' not in result_gdf.columns:
            return result_gdf, {}

        print("🔍 Validating and fixing NiN codes against hierarchy...")

        # Initialize validator
        validator = NiNCodeValidator()

        # Validate and fix codes
        fixed_series, validation_report = validator.validate_and_fix_series(
            result_gdf['nin_code'],
            fix=True,
            verbose=False
        )

        # Update the dataframe
        result_gdf['nin_code'] = fixed_series

        # Print report
        validator.print_validation_report(validation_report)

        # Remove rows with unfixable codes
        if validation_report['unfixable_count'] > 0:
            # Remove rows with codes that couldn't be fixed (invalid or missing)
            valid_mask = result_gdf['nin_code'].apply(lambda x: validator.is_valid_code(x))
            before_count = len(result_gdf)
            result_gdf = result_gdf[valid_mask].copy()
            after_count = len(result_gdf)
            removed_count = before_count - after_count

            if removed_count > 0:
                print(f"\n⚠️  Removed {removed_count} rows with unfixable NiN codes")

        # Store validation report in main report
        if report:
            report['nin_code_validation'] = validation_report

        return result_gdf, validation_report

    def _fix_invalid_geometries(
        self,
        gdf: gpd.GeoDataFrame,
        report: dict | None = None
    ) -> gpd.GeoDataFrame:
        """
        Fix invalid geometries using Shapely's make_valid() function.

        This is similar to QGIS "Fix Geometries" functionality and attempts to
        repair common geometry issues like self-intersections, duplicate vertices, etc.

        Args:
            gdf: GeoDataFrame to fix
            report: Optional report dictionary to update with fixing statistics

        Returns:
            GeoDataFrame with fixed geometries
        """
        from shapely import make_valid

        result_gdf = gdf.copy()

        # Check for invalid geometries
        invalid_mask = ~result_gdf.geometry.is_valid
        invalid_count = invalid_mask.sum()

        if invalid_count == 0:
            print("✓ All geometries are valid, no fixing needed")
            if report:
                report['geometry_fixing']['performed'] = True
                report['geometry_fixing']['invalid_count'] = 0
                report['geometry_fixing']['fixed_count'] = 0
                report['geometry_fixing']['failed_to_fix'] = 0
            return result_gdf

        print(f"⚠️  Found {invalid_count} invalid geometries, attempting to fix...")

        # Track fixing results
        fixed_count = 0
        failed_to_fix = 0

        # Apply make_valid to invalid geometries
        for idx in result_gdf[invalid_mask].index:
            try:
                original_geom = result_gdf.at[idx, 'geometry']
                if original_geom is not None and hasattr(original_geom, 'is_valid'):
                    fixed_geom = make_valid(original_geom)  # type: ignore[arg-type]
                    result_gdf.at[idx, 'geometry'] = fixed_geom

                    # Verify the fix worked
                    if fixed_geom.is_valid:
                        fixed_count += 1
                    else:
                        failed_to_fix += 1
                else:
                    failed_to_fix += 1
            except Exception as e:
                print(f"  Warning: Could not fix geometry at index {idx}: {e}")
                failed_to_fix += 1

        # Remove geometries that couldn't be fixed
        if failed_to_fix > 0:
            print(f"⚠️  Removing {failed_to_fix} geometries that could not be fixed")
            result_gdf = result_gdf[result_gdf.geometry.is_valid].copy()

        print(f"✓ Fixed {fixed_count} invalid geometries")

        # Update report
        if report:
            report['geometry_fixing']['performed'] = True
            report['geometry_fixing']['invalid_count'] = invalid_count
            report['geometry_fixing']['fixed_count'] = fixed_count
            report['geometry_fixing']['failed_to_fix'] = failed_to_fix

        return result_gdf

    def _add_nin_name_column(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Add nin_name column with full NiN type names from nin_code.

        Args:
            gdf: GeoDataFrame with nin_code column

        Returns:
            GeoDataFrame with added nin_name column
        """
        result_gdf = gdf.copy()

        def get_name_for_code(code):
            """Helper to extract name from nin_code."""
            if pd.isna(code) or not code:
                return None

            # Handle multi-class codes (separated by |)
            if '|' in str(code):
                codes = [c.strip() for c in str(code).split('|')]
                names = []
                for c in codes:
                    name_info = get_long_name_from_nin_code(c)
                    if name_info:
                        names.append(name_info[0])  # Extract just the name
                return ' | '.join(names) if names else None

            # Single code
            name_info = get_long_name_from_nin_code(str(code))
            if name_info:
                return name_info[0]  # Extract just the name
            return None

        # Apply the function to create nin_name column
        result_gdf['nin_name'] = result_gdf['nin_code'].apply(get_name_for_code)

        print(f"✓ Added nin_name column: {result_gdf['nin_name'].notna().sum()} names populated")

        return result_gdf

    def _merge_classes(
        self,
        gdf: gpd.GeoDataFrame,
        config: dict[str, Any],
        report: dict | None = None
    ) -> gpd.GeoDataFrame:
        """
        Merge multiple ecologically similar classes into single labels.

        This post-processing step combines rare or ecologically similar classes
        by replacing their nin_code values with a pipe-separated merged label.

        Args:
            gdf: GeoDataFrame with nin_code column
            config: Dataset configuration containing postprocessing.merge_classes
            report: Optional report dictionary to update with merge statistics

        Returns:
            GeoDataFrame with merged nin_code values
        """
        result_gdf = gdf.copy()

        # Check if merge_classes config exists
        merge_config = config.get('postprocessing', {}).get('merge_classes', [])
        if not merge_config:
            return result_gdf

        if 'nin_code' not in result_gdf.columns:
            print("Warning: No 'nin_code' column found, skipping class merging")
            return result_gdf

        print(f"\n🔀 Merging {len(merge_config)} class groups...")

        # Track merge operations for reporting
        merge_operations = {}
        total_merged = 0

        # Process each merge group
        for merge_group in merge_config:
            if not isinstance(merge_group, list) or len(merge_group) < 2:
                print(f"  ⚠️  Skipping invalid merge group: {merge_group} (must be list with ≥2 codes)")
                continue

            # Sort codes alphabetically for consistency
            source_codes = sorted([str(code).strip() for code in merge_group])
            merged_label = '|'.join(source_codes)

            # Track statistics for this merge operation
            merge_stats = {}

            # Replace each source code with the merged label
            for source_code in source_codes:
                # Count occurrences before replacement
                mask = result_gdf['nin_code'] == source_code
                count = mask.sum()

                if count > 0:
                    result_gdf.loc[mask, 'nin_code'] = merged_label
                    merge_stats[source_code] = count
                    total_merged += count

            if merge_stats:
                merge_operations[merged_label] = merge_stats
                total_count = sum(merge_stats.values())
                print(f"  ✓ Merged {len(source_codes)} classes → {merged_label} ({total_count} rows)")
                for source_code, count in merge_stats.items():
                    print(f"    - {source_code}: {count} rows")
            else:
                print(f"  ℹ️  No occurrences found for merge group: {source_codes}")

        # Update nin_name column to reflect merged codes
        if 'nin_name' in result_gdf.columns:
            result_gdf = self._add_nin_name_column(result_gdf)
            print("  ✓ Updated nin_name column for merged classes")

        # Update report
        if report is not None:
            report['class_merging'] = {
                'performed': True,
                'merge_operations': merge_operations,
                'total_merged': total_merged,
                'merge_groups_count': len(merge_config)
            }

        print(f"✓ Class merging complete: {total_merged} rows affected\n")

        return result_gdf
