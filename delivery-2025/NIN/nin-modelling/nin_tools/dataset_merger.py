"""
Dataset merging utilities for NiN datasets.

This module provides functionality to combine multiple harmonized NiN datasets
into a comprehensive dataset suitable for machine learning pipelines. It handles:
- Merging multiple harmonized datasets with source tracking
- Encoding options (one-hot encoding for nin_codes)
- Generation of summary statistics and counts tables
- NiN 3.0 hovedtyper reference table creation
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import geopandas as gpd
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from .file_utils import save_geodataframe_robust

# Project root directory
ROOT_PATH = Path(__file__).parents[1]


class NiNDatasetMerger:
    """
    Merge multiple harmonized NiN datasets into a comprehensive dataset.

    This class combines multiple harmonized datasets while tracking their source,
    optionally applying encoding transformations, and generating summary reports.
    """

    def __init__(self, config_dir: Path | None = None):
        """
        Initialize the dataset merger.

        Args:
            config_dir: Path to configuration directory containing NiN hierarchy data
        """
        if config_dir is None:
            config_dir = Path(__file__).parent.parent / "configs"

        self.config_dir = Path(config_dir)
        self._nin3_hierarchy = None

    def _load_nin3_hierarchy(self) -> dict[str, Any]:
        """Load NiN 3.0 hierarchy data."""
        if self._nin3_hierarchy is None:
            hierarchy_file = self.config_dir / "20250912_nin_natursystem_hierarchy.json"
            with open(hierarchy_file, 'r', encoding='utf-8') as f:
                self._nin3_hierarchy = json.load(f)
        return self._nin3_hierarchy  # type: ignore[return-value]

    def get_all_nin3_hovedtyper(self) -> list[str]:
        """
        Get all NiN 3.0 hovedtyper (T, V, I types only) in a nicely ordered list.

        Returns:
            Sorted list of T, V, and I type hovedtyper codes only
        """
        hierarchy = self._load_nin3_hierarchy()
        hovedtyper = []

        # Extract all hovedtyper from the hierarchy
        for system_key, system_data in hierarchy.items():
            if isinstance(system_data, dict) and 'hovedtyper' in system_data:
                for hovedtype_key in system_data['hovedtyper'].keys():
                    if hovedtype_key not in hovedtyper:
                        # Only include T, V, and I types
                        if '-' in hovedtype_key:
                            _, rest = hovedtype_key.split('-', 1)
                            if len(rest) >= 1 and rest[0] in ['T', 'V', 'I']:
                                hovedtyper.append(hovedtype_key)

        # Sort them nicely: first by prefix (NA, NI, etc.), then by type (T, V, I), then numerically
        def sort_key(code: str) -> tuple:
            # Split into prefix and rest (e.g., "NA-TB01" -> ("NA", "TB01"))
            if '-' in code:
                prefix, rest = code.split('-', 1)
                # Extract type letter and number (e.g., "TB01" -> ("T", "B", 1))
                if len(rest) >= 2:
                    type_letter = rest[0]  # T, V, or I
                    subtype = rest[1] if len(rest) > 1 else ''
                    # Extract number if present
                    number_part = ''.join(filter(str.isdigit, rest))
                    number = int(number_part) if number_part else 0
                    return (prefix, type_letter, subtype, number)
            return (code, '', '', 0)

        hovedtyper.sort(key=sort_key)
        return hovedtyper

    def merge_datasets(
        self,
        dataset_paths: list[Path | str],
        dataset_names: list[str] | None = None,
        output_path: Path | str | None = None,
        encoding: Literal["none", "one_hot"] = "none",
        include_geometry: bool = True,
        min_class_count: int | None = None,
        resolve_overlaps: bool = False,
        overlap_resolution: Literal["keep_larger", "keep_first", "dataset_priority"] = "dataset_priority",
        dissolve_adjacent: bool = False,
        verbose: bool = False
    ) -> gpd.GeoDataFrame:
        """
        Merge multiple harmonized NiN datasets into a single comprehensive dataset.

        Args:
            dataset_paths: List of paths to harmonized dataset files (.gpkg)
            dataset_names: Optional list of names for datasets (defaults to filenames)
            output_path: Optional path to save the merged dataset
            encoding: Encoding method for nin_codes ("none" or "one_hot")
            include_geometry: Whether to include geometry column in output
            min_class_count: Minimum number of observations required for a class to be included
                           in one-hot encoding. Classes with fewer observations will be excluded.
                           Only applies when encoding="one_hot". Default: None (include all classes)
            resolve_overlaps: Whether to resolve overlapping geometries (default: False)
                            Note: Requires projected CRS (e.g., UTM).
            overlap_resolution: Strategy for resolving overlaps:
                              - "keep_larger": keeps the larger polygon
                              - "keep_first": keeps the first one encountered
                              - "dataset_priority": keeps polygon from dataset with higher priority
                                                  (first dataset in list has highest priority, default)
            dissolve_adjacent: Whether to dissolve adjacent polygons with same NiN code (default: False)
                             This merges neighboring polygons that have identical classifications,
                             reducing dataset complexity. Applied after overlap resolution.
            verbose: Enable verbose output

        Returns:
            Merged GeoDataFrame with source tracking and optional encoding
        """
        if dataset_names is None:
            dataset_names = [Path(p).stem for p in dataset_paths]

        if len(dataset_paths) != len(dataset_names):
            raise ValueError("Number of dataset paths must match number of dataset names")

        merged_datasets = []

        for i, (path, name) in enumerate(zip(dataset_paths, dataset_names)):
            if verbose:
                print(f"Loading dataset {i+1}/{len(dataset_paths)}: {name}")

            # Load dataset
            gdf = gpd.read_file(path)

            # Add source dataset information
            gdf['source_dataset'] = name
            gdf['source_dataset_id'] = i

            merged_datasets.append(gdf)

            if verbose:
                print(f"  - Loaded {len(gdf)} features with columns: {list(gdf.columns)}")

        # Concatenate all datasets
        if verbose:
            print("Merging datasets...")

        # Use concat with sort=False to avoid type inference issues
        # This prevents pandas from trying to convert columns to incompatible types
        try:
            merged_gdf = pd.concat(merged_datasets, ignore_index=True, sort=False)
        except Exception as e:
            # If concat fails due to dtype issues, try with dtype=object for all columns
            print(f"Warning: Standard concat failed ({e}), retrying with object dtype...")
            # Ensure all dataframes have the same columns with object dtype
            all_columns = set()
            for gdf in merged_datasets:
                all_columns.update(gdf.columns)

            # Convert each dataframe to have all columns as object dtype
            standardized_datasets = []
            for gdf in merged_datasets:
                gdf_copy = gdf.copy()
                for col in all_columns:
                    if col not in gdf_copy.columns:
                        gdf_copy[col] = None
                    elif col != 'geometry':
                        gdf_copy[col] = gdf_copy[col].astype('object')
                standardized_datasets.append(gdf_copy)

            merged_gdf = pd.concat(standardized_datasets, ignore_index=True, sort=False)

        # Ensure it remains a GeoDataFrame
        if include_geometry and 'geometry' in merged_gdf.columns:
            merged_gdf = gpd.GeoDataFrame(merged_gdf, geometry='geometry')

        if verbose:
            print(f"Merged dataset has {len(merged_gdf)} total features")
            print(f"Columns: {list(merged_gdf.columns)}")

        # Track merging statistics
        merge_stats = {
            'input_datasets': [{'name': name, 'path': str(path), 'feature_count': None}
                              for name, path in zip(dataset_names, dataset_paths)],
            'initial_feature_count': len(merged_gdf),
            'overlap_resolution': None,
            'dissolve_stats': None,
            'encoding_stats': None,
            'final_feature_count': None
        }

        # Store initial feature counts
        for i, gdf_part in enumerate(merged_datasets):
            merge_stats['input_datasets'][i]['feature_count'] = len(gdf_part)

        # Resolve overlaps if requested
        if resolve_overlaps and include_geometry and 'geometry' in merged_gdf.columns:
            if verbose:
                print(f"\nResolving overlapping geometries (strategy: {overlap_resolution})...")
            before_count = len(merged_gdf)
            merged_gdf, overlap_stats = self._resolve_overlaps_with_stats(
                merged_gdf,
                strategy=overlap_resolution,
                verbose=verbose
            )
            after_count = len(merged_gdf)
            merge_stats['overlap_resolution'] = {
                **overlap_stats,
                'features_before': before_count,
                'features_after': after_count,
                'features_removed': before_count - after_count
            }

        # Dissolve adjacent polygons with same NiN code if requested
        if dissolve_adjacent and include_geometry and 'geometry' in merged_gdf.columns:
            if verbose:
                print("\nDissolving adjacent polygons with same NiN code...")
            before_count = len(merged_gdf)
            merged_gdf = self._dissolve_by_nin_code(merged_gdf, verbose=verbose)
            after_count = len(merged_gdf)
            merge_stats['dissolve_stats'] = {
                'features_before': before_count,
                'features_after': after_count,
                'features_merged': before_count - after_count,
                'reduction_percentage': ((before_count - after_count) / before_count * 100) if before_count > 0 else 0
            }

        # Apply encoding if requested
        if encoding == "one_hot":
            nin_codes_before = merged_gdf['nin_code'].nunique() if 'nin_code' in merged_gdf.columns else None
            merged_gdf = self._apply_one_hot_encoding(
                merged_gdf,
                min_class_count=min_class_count,
                verbose=verbose
            )
            # Count one-hot columns
            from . import get_metadata_columns
            metadata_cols = get_metadata_columns()
            one_hot_cols = [c for c in merged_gdf.columns if c not in metadata_cols]
            merge_stats['encoding_stats'] = {
                'encoding_type': 'one_hot',
                'nin_codes_before': nin_codes_before,
                'one_hot_columns': len(one_hot_cols),
                'min_class_count': min_class_count
            }

        # Remove geometry if not requested
        if not include_geometry and 'geometry' in merged_gdf.columns:
            merged_gdf = merged_gdf.drop(columns=['geometry'])
            # Convert back to regular DataFrame if no geometry
            if isinstance(merged_gdf, gpd.GeoDataFrame):
                merged_gdf = pd.DataFrame(merged_gdf)

        # Finalize stats
        merge_stats['final_feature_count'] = len(merged_gdf)
        merge_stats['final_column_count'] = len(merged_gdf.columns)

        # Store merge stats for potential report generation
        self._last_merge_stats = merge_stats

        # Save if output path provided
        if output_path:
            output_path = Path(output_path)
            if verbose:
                print(f"Saving merged dataset to: {output_path}")

            if include_geometry and isinstance(merged_gdf, gpd.GeoDataFrame):
                save_geodataframe_robust(merged_gdf, output_path, driver="GPKG")
            else:
                # Save as CSV for non-geospatial data
                if output_path.suffix.lower() == '.gpkg':
                    output_path = output_path.with_suffix('.csv')
                merged_gdf.to_csv(output_path, index=False, encoding='utf-8')

        return merged_gdf

    def _resolve_overlaps(
        self,
        gdf: gpd.GeoDataFrame,
        strategy: Literal["keep_larger", "keep_first", "dataset_priority"] = "dataset_priority",
        verbose: bool = False,
        max_iterations: int = 10,
        min_area_m2: float = 1.0
    ) -> gpd.GeoDataFrame:
        """
        Resolve overlapping geometries using priority-based difference operations.

        Uses geometry.difference() with robust cleanup to handle overlaps while
        filtering out invalid geometries (lines, points) and tiny slivers.

        Only works with projected CRS (e.g., UTM).

        Args:
            gdf: GeoDataFrame with potentially overlapping geometries (must have projected CRS)
            strategy: Resolution strategy:
                     - "keep_larger": keeps the larger polygon
                     - "keep_first": keeps the first polygon encountered
                     - "dataset_priority": keeps polygon from dataset with higher priority
                                         (lower source_dataset_id = higher priority).
                                         For same dataset (intra-dataset overlaps), uses survey_date
                                         (keeps latest) or index (keeps first) if no date available.
            verbose: Enable verbose output
            max_iterations: Maximum number of resolution passes (default: 10)
            min_area_m2: Minimum area in m² to keep (removes slivers, default: 1.0 m²)

        Returns:
            GeoDataFrame with resolved overlaps
        """
        if len(gdf) == 0:
            return gdf

        # Check CRS is projected
        if gdf.crs is None:
            raise ValueError("GeoDataFrame must have a CRS defined for overlap resolution")
        if not gdf.crs.is_projected:
            raise ValueError(
                f"GeoDataFrame must have a projected CRS (e.g., UTM) for overlap resolution. "
                f"Current CRS is {gdf.crs}, which is geographic. "
                f"Area calculations in square meters require projected coordinates."
            )

        # Work with a copy
        result_gdf = gdf.copy()
        result_gdf = result_gdf.reset_index(drop=True)

        # Iterative resolution - keep resolving until no more overlaps or max iterations reached
        iteration = 0

        for iteration in range(max_iterations):
            # Find all overlapping pairs
            overlaps = result_gdf.sjoin(result_gdf, predicate='overlaps', how='inner')
            overlaps = overlaps[overlaps.index < overlaps['index_right']]

            if len(overlaps) == 0:
                if verbose:
                    if iteration == 0:
                        print("  No overlaps found")
                    else:
                        print(f"  All overlaps resolved after {iteration} iteration(s)")
                break

            if verbose:
                if iteration == 0:
                    print(f"  Found {len(overlaps)} overlapping pairs, resolving iteratively...")
                print(f"  Iteration {iteration + 1}: Processing {len(overlaps)} overlaps")

            # Calculate priority for all geometries
            geometry_priorities = self._calculate_geometry_priorities(result_gdf, strategy)

            # Track which geometries need to be modified
            geometries_to_modify = {}

            # Process each overlap
            for idx, row in overlaps.iterrows():
                left_idx = idx
                right_idx = int(row['index_right'])

                left_priority = geometry_priorities[left_idx]
                right_priority = geometry_priorities[right_idx]

                # Lower priority value = higher priority = keep this one
                if left_priority < right_priority:
                    # Keep left, subtract from right
                    if right_idx not in geometries_to_modify:
                        geometries_to_modify[right_idx] = result_gdf.loc[right_idx, 'geometry']

                    geometries_to_modify[right_idx] = geometries_to_modify[right_idx].difference(
                        result_gdf.loc[left_idx, 'geometry']
                    )
                else:
                    # Keep right, subtract from left
                    if left_idx not in geometries_to_modify:
                        geometries_to_modify[left_idx] = result_gdf.loc[left_idx, 'geometry']

                    geometries_to_modify[left_idx] = geometries_to_modify[left_idx].difference(
                        result_gdf.loc[right_idx, 'geometry']
                    )

            # Apply modifications and clean up invalid geometries
            for idx, new_geom in geometries_to_modify.items():
                result_gdf.loc[idx, 'geometry'] = self._clean_geometry(new_geom)

            # Filter out invalid geometries, empty geometries, and tiny slivers
            valid_mask = (
                result_gdf.geometry.notna() &
                result_gdf.geometry.is_valid &
                ~result_gdf.geometry.is_empty &
                (result_gdf.geometry.area >= min_area_m2)
            )

            removed_count = (~valid_mask).sum()
            if removed_count > 0 and verbose:
                print(f"    Removed {removed_count} invalid/tiny geometries (< {min_area_m2} m²)")

            result_gdf = result_gdf[valid_mask].reset_index(drop=True)

            if verbose:
                print(f"    Modified {len(geometries_to_modify)} geometries")

        if verbose and iteration == max_iterations - 1:
            print(f"  Warning: Reached maximum iterations ({max_iterations}), some overlaps may remain")

        return result_gdf

    def _clean_geometry(self, geom):
        """
        Clean geometry to extract only valid Polygon/MultiPolygon components.

        Handles GeometryCollections by extracting only Polygon components,
        filters out LineStrings and Points.

        Args:
            geom: Shapely geometry object

        Returns:
            Cleaned Polygon or MultiPolygon, or None if no valid polygons remain
        """
        from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

        if geom is None or geom.is_empty:
            return None

        # If already a valid Polygon/MultiPolygon, return as-is
        if isinstance(geom, (Polygon, MultiPolygon)):
            if geom.is_valid and not geom.is_empty:
                return geom
            return None

        # Handle GeometryCollection - extract only Polygon components
        if isinstance(geom, GeometryCollection):
            polygons = []
            for sub_geom in geom.geoms:
                if isinstance(sub_geom, Polygon) and sub_geom.is_valid and not sub_geom.is_empty:
                    polygons.append(sub_geom)
                elif isinstance(sub_geom, MultiPolygon):
                    for poly in sub_geom.geoms:
                        if poly.is_valid and not poly.is_empty:
                            polygons.append(poly)

            if len(polygons) == 0:
                return None
            elif len(polygons) == 1:
                return polygons[0]
            else:
                return MultiPolygon(polygons)

        # For any other geometry type (LineString, Point, etc.), return None
        return None

    def _calculate_geometry_priorities(
        self,
        gdf: gpd.GeoDataFrame,
        strategy: Literal["keep_larger", "keep_first", "dataset_priority"]
    ) -> dict[int, float]:
        """
        Calculate priority values for all geometries based on strategy.
        Lower priority value = higher priority (will be kept in overlaps).

        Args:
            gdf: GeoDataFrame with geometries
            strategy: Resolution strategy

        Returns:
            Dictionary mapping geometry index to priority value
        """
        priorities = {}

        if strategy == "dataset_priority":
            # Priority based on dataset (lower source_dataset_id = higher priority)
            if 'source_dataset_id' not in gdf.columns:
                raise ValueError(
                    "dataset_priority strategy requires 'source_dataset_id' column. "
                    "This column is added automatically during merge_datasets()."
                )

            for idx in gdf.index:
                dataset_id = gdf.loc[idx, 'source_dataset_id']

                # Base priority on dataset_id (multiply by large number to ensure dataset takes precedence)
                priority = dataset_id * 1000000

                # For same dataset, use survey_date as secondary priority (older = higher priority value)
                if 'survey_date' in gdf.columns:
                    import pandas as pd
                    survey_date = gdf.loc[idx, 'survey_date']
                    # Try to get timestamp, fallback to index if any issue
                    try:
                        if survey_date is not None and not pd.isna(survey_date):
                            # Convert to datetime if string
                            if isinstance(survey_date, str):
                                survey_date = pd.to_datetime(survey_date)
                            # Try to get timestamp - newer dates get lower priority (higher prio to be kept)
                            if hasattr(survey_date, 'timestamp'):
                                priority -= survey_date.timestamp()
                            else:
                                priority += idx
                        else:
                            priority += idx
                    except (TypeError, AttributeError, ValueError):
                        # Any error with timestamp conversion, use index
                        priority += idx
                else:
                    # No survey_date column - use index as tiebreaker
                    priority += idx

                priorities[idx] = priority

        elif strategy == "keep_larger":
            # Priority based on area (larger = lower priority value = higher priority)
            for idx in gdf.index:
                geom = gdf.loc[idx, 'geometry']
                # Negative area so larger areas have lower (better) priority values
                priorities[idx] = -geom.area

        elif strategy == "keep_first":
            # Priority based on index (lower index = higher priority)
            for idx in gdf.index:
                priorities[idx] = idx

        return priorities

    def _resolve_overlaps_with_stats(
        self,
        gdf: gpd.GeoDataFrame,
        strategy: Literal["keep_larger", "keep_first", "dataset_priority"] = "dataset_priority",
        verbose: bool = False
    ) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
        """
        Wrapper for _resolve_overlaps that also returns statistics including conflict details.

        Returns:
            Tuple of (resolved GeoDataFrame, statistics dictionary)
        """
        # Track stats before resolution including NiN code conflicts
        initial_overlap_count = 0
        nin_code_conflicts: dict[tuple, dict[str, Any]] = {}
        dataset_overlap_matrix: dict[tuple, dict[str, Any]] = {}

        if len(gdf) > 0:
            overlaps = gdf.sjoin(gdf, predicate='overlaps', how='inner')
            overlaps = overlaps[overlaps.index < overlaps['index_right']]
            initial_overlap_count = len(overlaps)

            # Analyze overlaps before resolution
            if initial_overlap_count > 0:
                # Check if we have nin_code column or one-hot encoded columns
                nin_code_columns = []
                if 'nin_code' not in gdf.columns:
                    # Look for one-hot encoded NiN columns (pattern: NA-*, NI-*, etc.)
                    from . import get_metadata_columns
                    metadata_cols = get_metadata_columns()
                    nin_code_columns = [col for col in gdf.columns
                                       if col not in metadata_cols and '-' in str(col)]

                for idx, row in overlaps.iterrows():
                    left_idx = idx
                    right_idx = int(row['index_right'])

                    left_geom = gdf.loc[left_idx, 'geometry']
                    right_geom = gdf.loc[right_idx, 'geometry']

                    overlap_geom = left_geom.intersection(right_geom)
                    overlap_area = overlap_geom.area

                    # Get NiN codes
                    left_codes = None
                    right_codes = None

                    if nin_code_columns:
                        # One-hot encoded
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

                    # Track conflicts only if codes differ
                    if left_codes and right_codes and left_codes != right_codes:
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

                    # Track dataset overlaps
                    if 'source_dataset' in gdf.columns:
                        left_dataset = gdf.loc[left_idx, 'source_dataset']
                        right_dataset = gdf.loc[right_idx, 'source_dataset']
                        dataset_pair = tuple(sorted([str(left_dataset), str(right_dataset)]))

                        if dataset_pair not in dataset_overlap_matrix:
                            dataset_overlap_matrix[dataset_pair] = {
                                'datasets': dataset_pair,
                                'count': 0,
                                'total_area': 0.0
                            }
                        dataset_overlap_matrix[dataset_pair]['count'] += 1
                        dataset_overlap_matrix[dataset_pair]['total_area'] += overlap_area

        # Resolve overlaps
        resolved_gdf = self._resolve_overlaps(gdf, strategy, verbose)

        # Track stats after resolution
        final_overlap_count = 0
        if len(resolved_gdf) > 0:
            overlaps = resolved_gdf.sjoin(resolved_gdf, predicate='overlaps', how='inner')
            overlaps = overlaps[overlaps.index < overlaps['index_right']]
            final_overlap_count = len(overlaps)

        stats = {
            'strategy': strategy,
            'initial_overlap_count': initial_overlap_count,
            'final_overlap_count': final_overlap_count,
            'overlaps_resolved': initial_overlap_count - final_overlap_count,
            'nin_code_conflicts': list(nin_code_conflicts.values()),
            'dataset_overlap_matrix': list(dataset_overlap_matrix.values())
        }

        return resolved_gdf, stats

    def _dissolve_by_nin_code(
        self,
        gdf: gpd.GeoDataFrame,
        verbose: bool = False
    ) -> gpd.GeoDataFrame:
        """
        Dissolve adjacent polygons that have the same NiN code.

        This merges neighboring polygons with identical classifications, reducing
        dataset complexity and eliminating artificial boundaries.

        Args:
            gdf: GeoDataFrame to dissolve
            verbose: Enable verbose output

        Returns:
            GeoDataFrame with dissolved polygons
        """
        if len(gdf) == 0:
            return gdf

        if 'nin_code' not in gdf.columns:
            if verbose:
                print("  Warning: No 'nin_code' column found, skipping dissolve")
            return gdf

        original_count = len(gdf)

        # Dissolve by nin_code, aggregating other columns
        # For non-geometry columns, we'll use 'first' as aggregation function
        agg_dict = {}
        for col in gdf.columns:
            if col not in ['geometry', 'nin_code']:
                agg_dict[col] = 'first'

        dissolved_gdf = gdf.dissolve(by='nin_code', aggfunc=agg_dict, as_index=False)

        # Explode multipolygons back to separate polygons if desired
        # (some dissolved features might not be adjacent, creating MultiPolygons)
        dissolved_gdf = dissolved_gdf.explode(index_parts=False).reset_index(drop=True)

        new_count = len(dissolved_gdf)
        reduction = original_count - new_count
        reduction_pct = (reduction / original_count * 100) if original_count > 0 else 0

        if verbose:
            print(f"  Dissolved {original_count:,} → {new_count:,} features (-{reduction:,}, -{reduction_pct:.1f}%)")

        return dissolved_gdf

    def _apply_one_hot_encoding(
        self,
        gdf: gpd.GeoDataFrame,
        min_class_count: int | None = None,
        verbose: bool = False
    ) -> gpd.GeoDataFrame:
        """
        Apply one-hot encoding to the nin_code column.

        Args:
            gdf: Input GeoDataFrame with nin_code column
            min_class_count: Minimum number of observations required to include a class
            verbose: Enable verbose output

        Returns:
            GeoDataFrame with one-hot encoded nin_code columns
        """
        if 'nin_code' not in gdf.columns:
            raise ValueError("DataFrame must have 'nin_code' column for one-hot encoding")

        if verbose:
            print("Applying one-hot encoding to nin_code column...")

        # Get unique NiN codes with their counts
        code_counts = gdf['nin_code'].dropna().value_counts()

        if verbose:
            print(f"Found {len(code_counts)} unique NiN codes")

        # Filter by minimum count if specified
        if min_class_count is not None:
            codes_below_threshold = code_counts[code_counts < min_class_count]
            valid_codes = code_counts[code_counts >= min_class_count].index.tolist()

            if verbose:
                print(f"Filtering classes with min_class_count={min_class_count}")
                print(f"  Classes meeting threshold: {len(valid_codes)}")
                print(f"  Classes excluded: {len(codes_below_threshold)}")
                if len(codes_below_threshold) > 0:
                    print(f"  Excluded classes: {list(codes_below_threshold.index)}")

            # Remove rows with codes below threshold
            rows_before = len(gdf)
            gdf = gdf[gdf['nin_code'].isin(valid_codes) | gdf['nin_code'].isna()].copy()
            rows_after = len(gdf)
            rows_removed = rows_before - rows_after

            if verbose:
                print(f"  Removed {rows_removed:,} rows with excluded classes")
                print(f"  Remaining rows: {rows_after:,}")
        else:
            valid_codes = code_counts.index.tolist()

        if len(valid_codes) == 0:
            raise ValueError("No classes meet the minimum count threshold")

        # Create one-hot encoder with only valid codes
        encoder = OneHotEncoder(
            sparse_output=False,
            handle_unknown='ignore',
            categories=[valid_codes]
        )

        # Prepare data for encoding
        # Convert nin_code to string, but keep NaN as a special value
        nin_codes_series = gdf['nin_code'].copy()
        # Only convert non-null values to string
        mask = nin_codes_series.notna()
        nin_codes_series.loc[mask] = nin_codes_series.loc[mask].astype(str)
        # Fill NaN with special marker
        nin_codes_for_encoding = nin_codes_series.fillna('MISSING').values.reshape(-1, 1)

        # Fit and transform
        encoded_array = encoder.fit_transform(nin_codes_for_encoding)

        # Get feature names
        feature_names = encoder.get_feature_names_out(['nin_code'])

        # Remove 'nin_code_' prefix
        feature_names = [name.replace('nin_code_', '') for name in feature_names]

        # Create DataFrame with encoded features
        encoded_df = pd.DataFrame(encoded_array, columns=feature_names, index=gdf.index)

        # Handle the MISSING category if it exists
        if 'MISSING' in encoded_df.columns:
            # Remove the MISSING column as it represents NaN values
            encoded_df = encoded_df.drop(columns=['MISSING'])
            if verbose:
                missing_count = (gdf['nin_code'].isna()).sum()
                print(f"Found {missing_count:,} rows with NaN nin_code")

        # Combine with original data (excluding original nin_code)
        result_gdf = pd.concat([gdf.drop(columns=['nin_code']), encoded_df], axis=1)

        # Maintain GeoDataFrame structure if geometry is present
        if 'geometry' in result_gdf.columns:
            result_gdf = gpd.GeoDataFrame(result_gdf, geometry='geometry')

        if verbose:
            print(f"Added {len(encoded_df.columns)} one-hot encoded columns")

        return result_gdf

    def create_hovedtyper_summary_table_from_gdf(
        self,
        merged_gdf: gpd.GeoDataFrame | pd.DataFrame,
        output_path: Path | str | None = None,
        verbose: bool = False
    ) -> pd.DataFrame:
        """
        Create a summary table from an already-merged GeoDataFrame.

        This method creates a summary based on the actual merged data,
        accounting for any filtering that may have been applied.

        Args:
            merged_gdf: Already-merged GeoDataFrame with source_dataset tracking
            output_path: Optional path to save the summary table (.csv)
            verbose: Enable verbose output

        Returns:
            DataFrame with hovedtyper as rows and dataset counts as columns
        """
        if 'source_dataset' not in merged_gdf.columns:
            raise ValueError("merged_gdf must have 'source_dataset' column for summary creation")

        # Get ALL possible hovedtyper from NiN hierarchy (for T, V, I groups)
        # This ensures we show all hovedtyper with 0 counts if not present
        from .nin_code_validator import NiNCodeValidator
        validator = NiNCodeValidator(target_level='all')

        # Get all hovedtyper from T, V, I groups
        all_possible_hovedtyper = []
        for code in validator.valid_codes:
            # Include codes that start with NA-T, NA-V, or NA-I and are at hovedtype level
            # Hovedtype pattern: NA-XX## (e.g., NA-TA01, NA-VC02, NA-IA01)
            if (code.startswith('NA-T') or code.startswith('NA-V') or code.startswith('NA-I')):
                # Check if it's a hovedtype (has 2 letters + 2 digits after NA-)
                parts = code.split('-')
                if len(parts) == 2 and len(parts[1]) >= 4:
                    type_part = parts[1]  # e.g., "TA01"
                    # Hovedtype pattern: 2 letters + 2 digits (no dash in between)
                    if (type_part[0].isalpha() and type_part[1].isalpha() and
                        type_part[2:4].isdigit() and '-' not in type_part):
                        all_possible_hovedtyper.append(code)

        all_possible_hovedtyper = sorted(all_possible_hovedtyper)

        # Get hovedtyper actually present in the dataset
        if 'nin_code' not in merged_gdf.columns:
            # Data is one-hot encoded - filter columns to only valid NiN codes
            # Exclude non-NiN metadata columns
            observed_hovedtyper = []
            for col in merged_gdf.columns:
                if col in all_possible_hovedtyper:
                    observed_hovedtyper.append(col)

            if verbose:
                print("Dataset is one-hot encoded")
                print(f"Found {len(observed_hovedtyper)} T/V/I hovedtyper in dataset (out of {len(all_possible_hovedtyper)} possible)")
        else:
            # Get from nin_code values
            observed_hovedtyper = [ht for ht in merged_gdf['nin_code'].dropna().unique()
                                  if ht in all_possible_hovedtyper]
            if verbose:
                print(f"Found {len(observed_hovedtyper)} T/V/I hovedtyper in dataset (out of {len(all_possible_hovedtyper)} possible)")

        # Use all possible hovedtyper (will show 0 for those not present)
        all_hovedtyper = all_possible_hovedtyper

        # Get dataset names
        dataset_names = sorted(merged_gdf['source_dataset'].unique())

        # Initialize summary data
        summary_data = {
            'nin_hovedtype': all_hovedtyper,
            'hovedtype_name': []
        }

        # Add hovedtype names
        from .nin_conversions import get_long_name_from_nin_code
        for hovedtype in all_hovedtyper:
            name_info = get_long_name_from_nin_code(hovedtype)
            name = name_info[0] if name_info else "Unknown"
            summary_data['hovedtype_name'].append(name)

        # Count per dataset
        for dataset_name in dataset_names:
            dataset_data = merged_gdf[merged_gdf['source_dataset'] == dataset_name]

            if 'nin_code' in merged_gdf.columns:
                # Count from nin_code column
                code_counts = dataset_data['nin_code'].value_counts()
                counts = [int(code_counts.get(ht, 0)) for ht in all_hovedtyper]
            else:
                # Count from one-hot encoded columns (sum of 1s)
                # Use pd.to_numeric to handle any non-numeric values
                counts = []
                for ht in all_hovedtyper:
                    if ht in dataset_data.columns:
                        # Convert to numeric, coercing errors to NaN, then fill NaN with 0
                        col_sum = pd.to_numeric(dataset_data[ht], errors='coerce').fillna(0).sum()
                        counts.append(int(col_sum))
                    else:
                        counts.append(0)

            summary_data[dataset_name] = counts

        # Calculate total column
        total_counts = []
        for i in range(len(all_hovedtyper)):
            total = sum(summary_data[name][i] for name in dataset_names)
            total_counts.append(total)
        summary_data['total'] = total_counts

        # Create DataFrame
        summary_df = pd.DataFrame(summary_data)

        if verbose:
            print(f"Created summary table with {len(summary_df)} hovedtyper")
            total_observations = summary_df['total'].sum()
            print(f"Total observations: {total_observations:,}")

        # Save if output path provided
        if output_path:
            summary_df.to_csv(output_path, index=False)
            if verbose:
                print(f"Saved summary table to: {output_path}")

        return summary_df

    def create_hovedtyper_summary_table(
        self,
        dataset_paths: list[Path | str],
        dataset_names: list[str] | None = None,
        output_path: Path | str | None = None,
        verbose: bool = False
    ) -> pd.DataFrame:
        """
        Create a summary table of all NiN 3.0 hovedtyper with counts per dataset.

        Args:
            dataset_paths: List of paths to harmonized dataset files (.gpkg)
            dataset_names: Optional list of names for datasets (defaults to filenames)
            output_path: Optional path to save the summary table (.csv)
            verbose: Enable verbose output

        Returns:
            DataFrame with hovedtyper as rows and dataset counts as columns
        """
        if dataset_names is None:
            dataset_names = [Path(p).stem for p in dataset_paths]

        if len(dataset_paths) != len(dataset_names):
            raise ValueError("Number of dataset paths must match number of dataset names")

        # Get all possible hovedtyper
        all_hovedtyper = self.get_all_nin3_hovedtyper()

        if verbose:
            print(f"Found {len(all_hovedtyper)} total NiN 3.0 hovedtyper")

        # Initialize summary table
        summary_data = {
            'nin_hovedtype': all_hovedtyper,
            'hovedtype_name': []
        }

        # Add hovedtype names from hierarchy
        hierarchy = self._load_nin3_hierarchy()
        for hovedtype in all_hovedtyper:
            name = "Unknown"
            # Find the hovedtype in hierarchy
            for system_data in hierarchy.values():
                if isinstance(system_data, dict) and 'hovedtyper' in system_data:
                    if hovedtype in system_data['hovedtyper']:
                        name = system_data['hovedtyper'][hovedtype].get('long_name', 'Unknown')
                        break
            summary_data['hovedtype_name'].append(name)

        # Add columns for each dataset
        dataset_counts = {}

        for dataset_path, dataset_name in zip(dataset_paths, dataset_names):
            if verbose:
                print(f"Processing {dataset_name}...")

            # Load dataset
            gdf = gpd.read_file(dataset_path)

            # Count nin_codes and convert to hovedtyper
            nin_code_counts = gdf['nin_code'].value_counts()

            # Initialize counts for this dataset
            hovedtype_counts = {ht: 0 for ht in all_hovedtyper}

            # Count occurrences - nin_codes are already hovedtyper in processed datasets
            for nin_code, count in nin_code_counts.items():
                if pd.notna(nin_code):
                    # nin_code is already a hovedtype in processed datasets (e.g., "NA-TB01")
                    if nin_code in hovedtype_counts:
                        hovedtype_counts[nin_code] += count
                    elif verbose:
                        print(f"  Warning: Unknown hovedtype '{nin_code}' not in reference list")

            # Add to summary data
            dataset_counts[dataset_name] = [hovedtype_counts[ht] for ht in all_hovedtyper]

            if verbose:
                total_count = sum(hovedtype_counts.values())
                print(f"  - Total observations: {total_count}")

        # Add dataset columns to summary data
        for dataset_name, counts in dataset_counts.items():
            summary_data[dataset_name] = counts

        # Calculate total column
        total_counts = []
        for i, _ in enumerate(all_hovedtyper):
            total = sum(dataset_counts[name][i] for name in dataset_names)
            total_counts.append(total)
        summary_data['total'] = total_counts

        # Create DataFrame
        summary_df = pd.DataFrame(summary_data)

        if verbose:
            print(f"Created summary table with {len(summary_df)} hovedtyper")
            print(f"Columns: {list(summary_df.columns)}")
            total_observations = summary_df['total'].sum()
            print(f"Total observations across all datasets: {total_observations}")

        # Save if output path provided
        if output_path:
            output_path = Path(output_path)
            if verbose:
                print(f"Saving summary table to: {output_path}")
            summary_df.to_csv(output_path, index=False, encoding='utf-8')

        return summary_df

    def generate_merge_report(
        self,
        output_dir: Path | None = None,
        output_name: str | None = None
    ) -> Path:
        """
        Generate a markdown report for the last merge operation.

        Args:
            output_dir: Directory to save the report (default: ROOT_PATH/data/merging_reports)
            output_name: Optional custom name for the report

        Returns:
            Path to the generated report file
        """
        if not hasattr(self, "_last_merge_stats") or self._last_merge_stats is None:
            raise ValueError("No merge statistics available. Run merge_datasets first.")

        stats = self._last_merge_stats

        # Use absolute path relative to project root if not specified
        if output_dir is None:
            output_dir = ROOT_PATH / "data" / "merging_reports"

        output_dir.mkdir(parents=True, exist_ok=True)

        if output_name is None:
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            output_name = f"merge_report_{timestamp}.md"

        report_path = output_dir / output_name

        with open(report_path, "w", encoding="utf-8") as f:
            # Header
            f.write("# Dataset Merge Report\n\n")
            f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # Input datasets
            f.write("## Input Datasets\n\n")
            f.write("| Dataset | Path | Feature Count |\n")
            f.write("|---------|------|---------------|\n")
            for ds in stats['input_datasets']:
                f.write(f"| {ds['name']} | {ds['path']} | {ds['feature_count']:,} |\n")
            f.write(f"\n**Total features before merge**: {stats['initial_feature_count']:,}\n\n")

            # Overlap resolution
            if stats['overlap_resolution']:
                overlap = stats['overlap_resolution']
                f.write("## Overlap Resolution\n\n")
                f.write(f"- **Strategy**: {overlap['strategy']}\n")
                f.write(f"- **Features before**: {overlap['features_before']:,}\n")
                f.write(f"- **Features after**: {overlap['features_after']:,}\n")
                f.write(f"- **Features removed**: {overlap['features_removed']:,}\n")
                f.write(f"- **Initial overlaps detected**: {overlap['initial_overlap_count']:,}\n")
                f.write(f"- **Final overlaps remaining**: {overlap['final_overlap_count']:,}\n")
                f.write(f"- **Overlaps resolved**: {overlap['overlaps_resolved']:,}\n\n")

                # Dataset overlap matrix
                if overlap.get('dataset_overlap_matrix'):
                    f.write("### Dataset Overlap Matrix\n\n")
                    f.write("| Dataset 1 | Dataset 2 | Overlap Count | Total Area (m²) |\n")
                    f.write("|-----------|-----------|---------------|------------------|\n")
                    for ds_overlap in sorted(overlap['dataset_overlap_matrix'],
                                            key=lambda x: x['total_area'], reverse=True):
                        ds1, ds2 = ds_overlap['datasets']
                        f.write(f"| {ds1} | {ds2} | {ds_overlap['count']:,} | "
                               f"{ds_overlap['total_area']:.2f} |\n")
                    f.write("\n")

                # NiN code conflicts
                if overlap.get('nin_code_conflicts'):
                    from .nin_conversions import get_long_name_from_nin_code

                    f.write("### NiN Code Conflicts\n\n")
                    f.write("Overlaps between polygons with different NiN classifications:\n\n")
                    f.write("| NiN Code 1 | Name 1 | NiN Code 2 | Name 2 | Count | Total Area (m²) | Avg Area (m²) |\n")
                    f.write("|------------|--------|------------|--------|-------|-----------------|---------------|\n")

                    for conflict in sorted(overlap['nin_code_conflicts'],
                                         key=lambda x: x['total_area'], reverse=True):
                        code1, code2 = conflict['codes']
                        count = conflict['count']
                        total_area = conflict['total_area']
                        avg_area = total_area / count if count > 0 else 0

                        # Get long names
                        name1_info = get_long_name_from_nin_code(code1)
                        name2_info = get_long_name_from_nin_code(code2)
                        name1 = name1_info[0] if name1_info else "Unknown"
                        name2 = name2_info[0] if name2_info else "Unknown"

                        f.write(f"| {code1} | {name1} | {code2} | {name2} | {count:,} | "
                               f"{total_area:.2f} | {avg_area:.2f} |\n")
                    f.write("\n")

            # Dissolve stats
            if stats['dissolve_stats']:
                dissolve = stats['dissolve_stats']
                f.write("## Adjacent Polygon Dissolve\n\n")
                f.write(f"- **Features before**: {dissolve['features_before']:,}\n")
                f.write(f"- **Features after**: {dissolve['features_after']:,}\n")
                f.write(f"- **Features merged**: {dissolve['features_merged']:,}\n")
                f.write(f"- **Reduction**: {dissolve['reduction_percentage']:.1f}%\n\n")

            # Encoding stats
            if stats['encoding_stats']:
                enc = stats['encoding_stats']
                f.write("## Encoding\n\n")
                f.write(f"- **Encoding type**: {enc['encoding_type']}\n")
                if enc.get('nin_codes_before'):
                    f.write(f"- **Unique NiN codes**: {enc['nin_codes_before']:,}\n")
                f.write(f"- **One-hot columns created**: {enc['one_hot_columns']:,}\n")
                if enc.get('min_class_count'):
                    f.write(f"- **Min class count filter**: {enc['min_class_count']}\n")
                f.write("\n")

            # Final summary
            f.write("## Summary\n\n")
            f.write(f"- **Initial feature count**: {stats['initial_feature_count']:,}\n")
            f.write(f"- **Final feature count**: {stats['final_feature_count']:,}\n")

            reduction = stats['initial_feature_count'] - stats['final_feature_count']
            reduction_pct = (reduction / stats['initial_feature_count'] * 100) if stats['initial_feature_count'] > 0 else 0
            
            if reduction > 0:
                f.write(f"- **Total reduction**: {reduction:,} features ({reduction_pct:.1f}%)\n")
            elif reduction < 0:
                increase = abs(reduction)
                f.write(f"- **Total increase**: {increase:,} features\n")

            f.write(f"- **Final column count**: {stats['final_column_count']:,}\n\n")

            # Footer
            f.write("---\n\n")
            f.write("*Generated by nin-tools create-ml-dataset*\n")

        return report_path
