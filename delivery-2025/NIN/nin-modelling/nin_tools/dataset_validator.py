"""
Dataset validation utilities for merged NiN datasets.

This module provides validation functions for merged NiN datasets to ensure:
- Geometry validity
- Correct NiN 3.0 codes in one-hot encoded columns
- No missing observations (rows with all zeros in one-hot encoding)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd

from .nin_conversions import get_long_name_from_nin_code


@dataclass
class ValidationResult:
    """Results of dataset validation."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    geometry_validation: dict[str, Any] = field(default_factory=dict)
    code_validation: dict[str, Any] = field(default_factory=dict)
    observation_validation: dict[str, Any] = field(default_factory=dict)
    overlap_validation: dict[str, Any] = field(default_factory=dict)
    fixed_gdf: gpd.GeoDataFrame | None = None


class NiNDatasetValidator:
    """
    Validator for merged NiN datasets.

    Performs comprehensive validation of merged datasets including:
    - Geometry validity checks and automatic fixing
    - NiN 3.0 code validation for one-hot encoded columns
    - Missing observation detection (all-zero rows)
    - Overlapping geometry detection
    """

    def __init__(self):
        """Initialize the validator."""
        pass

    def validate_dataset(
        self,
        gdf: gpd.GeoDataFrame,
        fix_geometries: bool = True,
        min_overlap_area: float = 0.01,
        verbose: bool = False
    ) -> ValidationResult:
        """
        Validate a merged NiN dataset.

        Args:
            gdf: GeoDataFrame to validate
            fix_geometries: Whether to attempt fixing invalid geometries
            min_overlap_area: Minimum overlap area in m² to consider (default: 0.01)
            verbose: Enable verbose output

        Returns:
            ValidationResult with validation status and details
        """
        result = ValidationResult(is_valid=True)
        fixed_gdf = gdf.copy() if fix_geometries else None

        if verbose:
            print(f"Validating dataset with {len(gdf)} rows and {len(gdf.columns)} columns")

        # 1. Validate geometries
        if verbose:
            print("  → Validating geometries...")
        geometry_result = self._validate_geometries(gdf, fix_geometries)
        result.geometry_validation = geometry_result

        if geometry_result['invalid_count'] > 0:
            if fix_geometries and geometry_result.get('fixed_count', 0) > 0:
                result.warnings.append(
                    f"Found {geometry_result['invalid_count']} invalid geometries, "
                    f"fixed {geometry_result['fixed_count']}"
                )
                fixed_gdf = geometry_result['fixed_gdf']
            else:
                result.is_valid = False
                result.errors.append(
                    f"Found {geometry_result['invalid_count']} invalid geometries"
                )

        # 2. Validate NiN 3.0 codes (if one-hot encoded columns exist)
        # One-hot encoded columns should be valid NiN 3.0 Hovedtype codes
        # Use get_long_name_from_nin_code to detect which columns are NiN codes
        from . import get_metadata_columns

        nin_code_columns = []
        metadata_columns = get_metadata_columns()

        for col in gdf.columns:
            if col in metadata_columns:
                continue

            # Check if this column name is a valid NiN code
            name_info = get_long_name_from_nin_code(col)
            if name_info:
                # Accept NiN 3.0 Hovedtype codes
                name, level, version = name_info
                if version == "NiN3" and level == "Hovedtype":
                    nin_code_columns.append(col)
                # Special case: Accept NA-F (Hovedtypegruppe for water systems)
                # This is used when specific water type is unknown
                elif col == "NA-F" and version == "NiN3":
                    nin_code_columns.append(col)

        if nin_code_columns:
            if verbose:
                print(f"  → Validating {len(nin_code_columns)} one-hot encoded NiN code columns...")
            code_result = self._validate_nin_codes(nin_code_columns)
            result.code_validation = code_result

            if code_result['invalid_codes']:
                result.is_valid = False
                result.errors.append(
                    f"Found {len(code_result['invalid_codes'])} invalid NiN 3.0 codes in column names"
                )

            # 3. Validate no missing observations (all-zero rows in one-hot encoding)
            if verbose:
                print("  → Checking for missing observations (all-zero rows)...")
            obs_result = self._validate_observations(gdf, nin_code_columns)
            result.observation_validation = obs_result

            if obs_result['missing_observation_count'] > 0:
                result.is_valid = False
                result.errors.append(
                    f"Found {obs_result['missing_observation_count']} rows with missing observations (all zeros)"
                )
        else:
            if verbose:
                print("  → No one-hot encoded columns found (dataset not encoded yet)")
            result.warnings.append(
                "Dataset does not have one-hot encoded columns. "
                "This validation is intended for merged datasets with encoding='one_hot'. "
                "Use create-ml-dataset with --encoding one_hot to create an encoded dataset."
            )

        # 4. Check for overlapping geometries
        if verbose:
            print(f"  → Checking for overlapping geometries (min area: {min_overlap_area} m²)...")
        overlap_result = self._validate_no_overlaps(
            fixed_gdf if fixed_gdf is not None else gdf,
            min_overlap_area=min_overlap_area
        )
        result.overlap_validation = overlap_result

        if overlap_result['has_overlaps']:
            result.is_valid = False
            result.errors.append(
                f"Found {overlap_result['overlap_count']} overlapping geometry pairs"
            )

        # Store fixed GeoDataFrame if geometries were fixed
        if fix_geometries and fixed_gdf is not None and not fixed_gdf.equals(gdf):
            result.fixed_gdf = fixed_gdf

        if verbose:
            status = "✓ PASSED" if result.is_valid else "✗ FAILED"
            print(f"\nValidation result: {status}")

        return result

    def _validate_geometries(
        self,
        gdf: gpd.GeoDataFrame,
        fix_geometries: bool
    ) -> dict[str, Any]:
        """
        Validate geometries and optionally fix them.

        Args:
            gdf: GeoDataFrame to validate
            fix_geometries: Whether to attempt fixing invalid geometries

        Returns:
            Dictionary with validation results
        """
        result = {
            'total_count': len(gdf),
            'invalid_count': 0,
            'invalid_indices': [],
            'fixed_count': 0,
            'fixed_gdf': None
        }

        if 'geometry' not in gdf.columns or gdf.geometry is None:
            return result

        # Check for invalid geometries
        invalid_mask = ~gdf.geometry.is_valid
        invalid_indices = gdf[invalid_mask].index.tolist()

        result['invalid_count'] = len(invalid_indices)
        result['invalid_indices'] = invalid_indices

        if fix_geometries and result['invalid_count'] > 0:
            # Attempt to fix geometries using buffer(0) trick
            fixed_gdf = gdf.copy()
            fixed_geometries = fixed_gdf.loc[invalid_mask, 'geometry'].buffer(0)
            fixed_gdf.loc[invalid_mask, 'geometry'] = fixed_geometries

            # Verify fixes
            still_invalid = ~fixed_gdf.geometry.is_valid
            fixed_count = result['invalid_count'] - still_invalid.sum()

            result['fixed_count'] = fixed_count
            result['fixed_gdf'] = fixed_gdf

        return result

    def _validate_nin_codes(self, nin_code_columns: list[str]) -> dict[str, Any]:
        """
        Validate that one-hot encoded column names are valid NiN 3.0 Hovedtype codes.

        Args:
            nin_code_columns: List of column names that should be NiN codes

        Returns:
            Dictionary with validation results
        """
        invalid_codes = []

        for col in nin_code_columns:
            # Validate using get_long_name_from_nin_code
            name_info = get_long_name_from_nin_code(col)

            if not name_info:
                invalid_codes.append({
                    'column': col,
                    'reason': 'Not a valid NiN code'
                })
            else:
                name, level, version = name_info
                if version != "NiN3":
                    invalid_codes.append({
                        'column': col,
                        'reason': f'Wrong version: {version} (expected NiN3)'
                    })
                elif level != "Hovedtype":
                    # Special case: Allow NA-F (Hovedtypegruppe for water systems)
                    if col != "NA-F":
                        invalid_codes.append({
                            'column': col,
                            'reason': f'Wrong level: {level} (expected Hovedtype)'
                        })

        return {
            'total_columns': len(nin_code_columns),
            'valid_count': len(nin_code_columns) - len(invalid_codes),
            'invalid_count': len(invalid_codes),
            'invalid_codes': invalid_codes
        }

    def _validate_observations(
        self,
        gdf: gpd.GeoDataFrame,
        nin_code_columns: list[str]
    ) -> dict[str, Any]:
        """
        Validate that no row has all zeros in one-hot encoded columns.

        Args:
            gdf: GeoDataFrame to validate
            nin_code_columns: List of one-hot encoded column names

        Returns:
            Dictionary with validation results
        """
        # Check if all one-hot columns are zero for each row
        one_hot_data = gdf[nin_code_columns]

        # Sum across columns for each row
        row_sums = one_hot_data.sum(axis=1)

        # Find rows with all zeros
        missing_obs_mask = row_sums == 0
        missing_obs_indices = gdf[missing_obs_mask].index.tolist()

        return {
            'total_rows': len(gdf),
            'missing_observation_count': len(missing_obs_indices),
            'missing_observation_indices': missing_obs_indices[:100],  # Limit to first 100
            'missing_observation_percentage': (len(missing_obs_indices) / len(gdf) * 100) if len(gdf) > 0 else 0
        }

    def _validate_no_overlaps(
        self,
        gdf: gpd.GeoDataFrame,
        min_overlap_area: float = 0.01
    ) -> dict[str, Any]:
        """
        Validate that no geometries in the dataset overlap with each other.

        Args:
            gdf: GeoDataFrame to validate
            min_overlap_area: Minimum overlap area in m² to consider (default: 0.01)

        Returns:
            Dictionary with validation results including overlap information
        """
        result = {
            'total_count': len(gdf),
            'has_overlaps': False,
            'overlap_count': 0,
            'overlapping_pairs': [],
            'total_overlap_area': 0.0,
            'overlap_area_percentage': 0.0,
            'same_code_overlaps': 0,
            'different_code_overlaps': 0,
            'dataset_overlap_matrix': {},
            'nin_code_conflicts': [],
            'min_overlap_area': min_overlap_area,
            'filtered_out_count': 0
        }

        if 'geometry' not in gdf.columns or gdf.geometry is None or len(gdf) == 0:
            return result

        # Use spatial index for efficient overlap detection
        # Check each geometry against others using sjoin
        overlaps = gdf.sjoin(gdf, predicate='overlaps', how='inner')

        # Filter to avoid self-overlaps and duplicates (i <-> j is same as j <-> i)
        overlaps = overlaps[overlaps.index < overlaps['index_right']]

        if len(overlaps) > 0:
            # Identify NiN code columns (one-hot encoded or regular nin_code)
            from . import get_metadata_columns
            metadata_columns = get_metadata_columns()
            nin_code_columns = [col for col in gdf.columns if col not in metadata_columns]

            # Calculate detailed overlap statistics
            total_overlap_area = 0.0
            same_code_count = 0
            different_code_count = 0
            dataset_pairs = {}
            nin_code_conflicts = {}
            filtered_out_count = 0

            # Store sample of overlapping pairs with details
            overlap_pairs: list[dict] = []
            for idx, row in overlaps.iterrows():
                left_idx = idx
                right_idx = int(row['index_right'])

                left_geom = gdf.loc[left_idx, 'geometry']
                right_geom = gdf.loc[right_idx, 'geometry']

                # Calculate overlap area
                overlap_geom = left_geom.intersection(right_geom)
                overlap_area = overlap_geom.area

                # Filter out tiny overlaps (likely precision artifacts)
                if overlap_area < min_overlap_area:
                    filtered_out_count += 1
                    continue

                total_overlap_area += overlap_area

                # Get NiN codes - support both one-hot and regular nin_code column
                left_codes = None
                right_codes = None

                if nin_code_columns:
                    # One-hot encoded - get active codes
                    # Need to access right row from original gdf, not from sjoin result
                    left_codes = set([col for col in nin_code_columns if gdf.loc[left_idx, col] == 1])
                    right_codes = set([col for col in nin_code_columns if gdf.loc[right_idx, col] == 1])
                elif 'nin_code' in gdf.columns:
                    # Regular nin_code column
                    left_code = gdf.loc[left_idx, 'nin_code']
                    right_code = gdf.loc[right_idx, 'nin_code']
                    if left_code:
                        left_codes = {str(left_code)}
                    if right_code:
                        right_codes = {str(right_code)}

                # Count same vs different code overlaps
                if left_codes and right_codes:
                    if left_codes == right_codes:
                        same_code_count += 1
                    else:
                        different_code_count += 1

                        # Track NiN code conflicts
                        # For one-hot, compare all active codes
                        left_codes_str = ','.join(sorted(left_codes))
                        right_codes_str = ','.join(sorted(right_codes))
                        conflict_key = tuple(sorted([left_codes_str, right_codes_str]))

                        if conflict_key not in nin_code_conflicts:
                            nin_code_conflicts[conflict_key] = {
                                'codes': conflict_key,
                                'count': 0,
                                'total_area': 0.0
                            }
                        nin_code_conflicts[conflict_key]['count'] += 1
                        nin_code_conflicts[conflict_key]['total_area'] += overlap_area

                # Get source datasets if available
                # Access from original gdf, not from sjoin result to avoid suffix issues
                left_dataset = gdf.loc[left_idx, 'source_dataset'] if 'source_dataset' in gdf.columns else 'unknown'
                right_dataset = gdf.loc[right_idx, 'source_dataset'] if 'source_dataset' in gdf.columns else 'unknown'

                # Track dataset overlap matrix
                dataset_pair = tuple(sorted([str(left_dataset), str(right_dataset)]))
                if dataset_pair not in dataset_pairs:
                    dataset_pairs[dataset_pair] = {
                        'datasets': dataset_pair,
                        'count': 0,
                        'total_area': 0.0
                    }
                dataset_pairs[dataset_pair]['count'] += 1
                dataset_pairs[dataset_pair]['total_area'] += overlap_area

                # Store sample pairs (up to 100)
                if len(overlap_pairs) < 100:
                    # Format codes for display
                    left_codes_str = ','.join(sorted(left_codes)) if left_codes else None
                    right_codes_str = ','.join(sorted(right_codes)) if right_codes else None
                    codes_match = (left_codes == right_codes) if (left_codes and right_codes) else None

                    overlap_pairs.append({
                        'index_left': left_idx,
                        'index_right': right_idx,
                        'overlap_area': float(overlap_area),
                        'left_nin_code': left_codes_str,
                        'right_nin_code': right_codes_str,
                        'left_dataset': str(left_dataset),
                        'right_dataset': str(right_dataset),
                        'codes_match': codes_match
                    })

            # Calculate total dataset area for percentage
            total_dataset_area = gdf.geometry.area.sum()
            overlap_percentage = (total_overlap_area / total_dataset_area * 100) if total_dataset_area > 0 else 0

            # Calculate actual overlap count after filtering
            actual_overlap_count = len(overlaps) - filtered_out_count

            # Store results
            result['has_overlaps'] = actual_overlap_count > 0
            result['overlap_count'] = actual_overlap_count
            result['overlapping_pairs'] = overlap_pairs
            result['total_overlap_area'] = float(total_overlap_area)
            result['overlap_area_percentage'] = float(overlap_percentage)
            result['same_code_overlaps'] = same_code_count
            result['different_code_overlaps'] = different_code_count
            result['filtered_out_count'] = filtered_out_count

            # Convert dataset overlap matrix to list for JSON serialization
            result['dataset_overlap_matrix'] = list(dataset_pairs.values())

            # Convert NiN code conflicts to list and sort by count
            nin_conflicts_list = sorted(
                nin_code_conflicts.values(),
                key=lambda x: x['count'],
                reverse=True
            )
            result['nin_code_conflicts'] = nin_conflicts_list  # Store all conflicts

        return result

    def generate_validation_report(
        self,
        result: ValidationResult,
        dataset_name: str,
        output_dir: Path | None = None
    ) -> Path:
        """
        Generate a markdown report summarizing validation results.

        Args:
            result: ValidationResult object
            dataset_name: Name of the dataset being validated
            output_dir: Directory to save the report (default: <repo_root>/data/validation_reports)

        Returns:
            Path to the generated report file
        """
        if output_dir is None:
            # Use repository root's data/validation_reports directory
            repo_root = Path(__file__).parent.parent
            output_dir = repo_root / "data" / "validation_reports"

        output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        report_path = output_dir / f"validation_report_{dataset_name}_{timestamp}.md"

        with open(report_path, 'w', encoding='utf-8') as f:
            # Header
            f.write(f"# Validation Report: {dataset_name}\n\n")
            f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Status**: {'✓ PASSED' if result.is_valid else '✗ FAILED'}\n\n")

            # Summary
            f.write("## Summary\n\n")
            if result.errors:
                f.write(f"- **Errors**: {len(result.errors)}\n")
                for error in result.errors:
                    f.write(f"  - {error}\n")
                f.write("\n")
            else:
                f.write("- No errors found\n\n")

            if result.warnings:
                f.write(f"- **Warnings**: {len(result.warnings)}\n")
                for warning in result.warnings:
                    f.write(f"  - {warning}\n")
                f.write("\n")

            # Geometry Validation
            if result.geometry_validation:
                geom = result.geometry_validation
                f.write("## Geometry Validation\n\n")
                f.write(f"- Total geometries: {geom['total_count']:,}\n")
                f.write(f"- Invalid geometries: {geom['invalid_count']:,}\n")
                if geom.get('fixed_count', 0) > 0:
                    f.write(f"- Fixed geometries: {geom['fixed_count']:,}\n")
                f.write("\n")

            # NiN Code Validation
            if result.code_validation:
                code = result.code_validation
                f.write("## NiN Code Validation\n\n")
                f.write(f"- Total one-hot columns: {code['total_columns']:,}\n")
                f.write(f"- Valid NiN 3.0 codes: {code['valid_count']:,}\n")
                f.write(f"- Invalid codes: {code['invalid_count']:,}\n")

                if code['invalid_codes']:
                    f.write("\n### Invalid Codes\n\n")
                    f.write("| Column | Reason |\n")
                    f.write("|--------|--------|\n")
                    for item in code['invalid_codes'][:20]:
                        f.write(f"| {item['column']} | {item.get('reason', 'Invalid')} |\n")
                    if len(code['invalid_codes']) > 20:
                        f.write(f"\n*... and {len(code['invalid_codes']) - 20} more*\n")
                f.write("\n")

            # Observation Validation
            if result.observation_validation:
                obs = result.observation_validation
                f.write("## Observation Validation\n\n")
                f.write(f"- Total rows: {obs['total_rows']:,}\n")
                f.write(f"- Missing observations: {obs['missing_observation_count']:,} ")
                f.write(f"({obs['missing_observation_percentage']:.2f}%)\n\n")

            # Overlap Validation - The detailed part
            if result.overlap_validation:
                overlap = result.overlap_validation
                f.write("## Overlap Analysis\n\n")
                f.write(f"- Total geometries: {overlap['total_count']:,}\n")
                f.write(f"- Overlapping pairs: {overlap['overlap_count']:,}\n")
                if overlap.get('filtered_out_count', 0) > 0:
                    f.write(f"- Filtered out (< {overlap.get('min_overlap_area', 0.01)} m²): {overlap['filtered_out_count']:,}\n")
                f.write(f"- Total overlap area: {overlap['total_overlap_area']:,.2f} m²\n")
                f.write(f"- Overlap percentage: {overlap['overlap_area_percentage']:.2f}%\n")
                f.write(f"- Same NiN code overlaps: {overlap['same_code_overlaps']:,} ")
                f.write(f"({overlap['same_code_overlaps'] / overlap['overlap_count'] * 100:.1f}%)\n" if overlap['overlap_count'] > 0 else "\n")
                f.write(f"- Different NiN code overlaps: {overlap['different_code_overlaps']:,} ")
                f.write(f"({overlap['different_code_overlaps'] / overlap['overlap_count'] * 100:.1f}%)\n" if overlap['overlap_count'] > 0 else "\n")
                f.write("\n")

                # Dataset overlap matrix
                if overlap['dataset_overlap_matrix']:
                    f.write("### Overlaps by Dataset Pair\n\n")
                    f.write("| Dataset 1 | Dataset 2 | Count | Total Area (m²) |\n")
                    f.write("|-----------|-----------|-------|-----------------|\n")
                    for entry in overlap['dataset_overlap_matrix']:
                        ds1, ds2 = entry['datasets']
                        f.write(f"| {ds1} | {ds2} | {entry['count']:,} | {entry['total_area']:,.2f} |\n")
                    f.write("\n")

                # NiN code conflicts - full list
                if overlap['nin_code_conflicts']:
                    f.write("### NiN Code Conflicts (All)\n\n")
                    f.write("*Overlapping geometries with different NiN classifications*\n\n")
                    f.write("| NiN Code 1 | Name 1 | NiN Code 2 | Name 2 | Overlap Count | Total Area (m²) | Avg Area per Overlap |\n")
                    f.write("|------------|--------|------------|--------|---------------|-----------------|----------------------|\n")
                    for conflict in overlap['nin_code_conflicts']:
                        code1, code2 = conflict['codes']
                        avg_area = conflict['total_area'] / conflict['count'] if conflict['count'] > 0 else 0

                        # Get long names for the codes
                        name1 = "Unknown"
                        name2 = "Unknown"

                        # Handle multi-code strings (e.g., "NA-TA03,NA-TB01")
                        codes1 = code1.split(',')
                        codes2 = code2.split(',')

                        # Get name for first code (or first in list)
                        if codes1:
                            name_info1 = get_long_name_from_nin_code(codes1[0])
                            if name_info1:
                                name1 = name_info1[0]  # Get the long name
                                if len(codes1) > 1:
                                    name1 += f" +{len(codes1)-1}"  # Indicate multiple codes

                        # Get name for second code (or first in list)
                        if codes2:
                            name_info2 = get_long_name_from_nin_code(codes2[0])
                            if name_info2:
                                name2 = name_info2[0]  # Get the long name
                                if len(codes2) > 1:
                                    name2 += f" +{len(codes2)-1}"  # Indicate multiple codes

                        f.write(f"| {code1} | {name1} | {code2} | {name2} | {conflict['count']:,} | ")
                        f.write(f"{conflict['total_area']:,.2f} | {avg_area:.2f} |\n")
                    f.write("\n")

                    # Impact assessment
                    f.write("### Impact Assessment\n\n")
                    if overlap['different_code_overlaps'] > 0:
                        conflict_pct = overlap['different_code_overlaps'] / overlap['overlap_count'] * 100
                        f.write(f"⚠️ **{conflict_pct:.1f}% of overlaps have conflicting NiN codes**\n\n")
                        f.write("**Implications for ML Training:**\n")
                        f.write("- Label ambiguity: Same locations have different classifications\n")
                        f.write("- Risk of data leakage in spatial train/test splits\n")
                        f.write("- Model may learn conflicting patterns\n\n")
                        f.write("**Recommended Actions:**\n")
                        f.write("1. Implement priority-based deduplication (e.g., by survey date)\n")
                        f.write("2. Dissolve same-code overlaps\n")
                        f.write("3. Flag or remove conflicting overlaps\n\n")
                    else:
                        f.write("✓ All overlaps have matching NiN codes (safe to dissolve)\n\n")

            # Technical details
            f.write("---\n\n")
            f.write("*Generated by nin-tools validate-dataset*\n")

        return report_path