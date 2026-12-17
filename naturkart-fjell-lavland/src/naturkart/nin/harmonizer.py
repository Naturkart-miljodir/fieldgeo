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
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from loguru import logger

from naturkart.nin.codes.code_validator import NiNCodeValidator
from naturkart.nin.codes.conversions import (
    _load_kle_to_grunntype_mapping,
    classify_nin3_code,
    convert_nin23_to_nin3_grunntyper,
    extract_mapping_scale,
    get_hovedtype_of_grunntype_or_kle,
    get_long_name_from_nin_code,
)
from naturkart.nin.codes.variabeltrinn import (
    VARIABEL_SEPARATOR,
    convert_nin23_recording,
    encode,
    known_variabler,
)
from naturkart.nin.metadata import conform_to_output_schema, load_schema
from naturkart.nin.raw_sources import (
    CORRECTION_COLUMN,
    DERIVED_FROM_COLUMN,
    EXPERT_VERIFIED_COLUMN,
    REQUIRES_REVIEW_COLUMN,
    SOURCE_BATCH_COLUMN,
    parse_raw_sources,
)
from naturkart.nin.utils import (
    SURVEY_DATE_DTYPE,
    config_hash,
    geometry_hash_column,
    parse_survey_dates,
)

# Joins the codes a single observation was registered with. ";" reads as "all of
# these were recorded", in contrast to "|", which means "one of these applies".
SOURCE_CODE_SEPARATOR = ";"


def _code_comparison_key(codes: Any) -> Any:
    """``original_nin_codes`` without spelling-only differences, for telling
    duplicate registrations apart: per recorded code (';'- and '|'-separated)
    case, padding and the NiN 3 'NA-' prefix are ignored, so 'VB01' and
    'NA-VB01' agree while 'VB01' and 'VB01-1' still differ."""
    if pd.isna(codes):
        return codes

    def norm(code: str) -> str:
        code = code.strip().upper()
        return code.removeprefix("NA-")

    return SOURCE_CODE_SEPARATOR.join(
        "|".join(norm(c) for c in part.split("|")) for part in str(codes).split(SOURCE_CODE_SEPARATOR)
    )


def _log_steps(report: dict[str, Any]) -> None:
    """Log the row count of a harmonization run and of each step that removed rows."""
    logger.info(f"{report['dataset_id']}: {report['initial_rows']:,} -> {report['final_rows']:,} rows")
    for step in report["steps"]:
        if step["rows_removed"]:
            logger.info(f"  {step['step']}: {step['rows_before']:,} -> {step['rows_after']:,}")


def save_report(report: dict[str, Any], path: Path) -> None:
    """Write a harmonization run's report (DatasetHarmonizer.report) as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )


class DatasetHarmonizer:
    """
    Harmonize multiple NiN datasets into a unified schema.

    This class handles the standardization of heterogeneous spatial datasets
    containing NiN classifications, ensuring consistent column names, data types,
    and coordinate reference systems across all input datasets.
    """

    def __init__(self):
        self.output_schema = load_schema()

    @staticmethod
    def _record_step(
        report: dict[str, Any],
        step: str,
        description: str,
        rows_before: int,
        rows_after: int,
    ) -> dict[str, Any]:
        """Append a processing-step entry to the report and return it."""
        entry: dict[str, Any] = {
            "step": step,
            "description": description,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "rows_removed": rows_before - rows_after,
        }
        report["steps"].append(entry)
        return entry

    def harmonize_dataset_from_config(
        self,
        gdf: gpd.GeoDataFrame,
        config: dict[str, Any],
        verbose: bool = False,
    ) -> gpd.GeoDataFrame:
        """
        Harmonize a dataset using configuration settings.

        Args:
            gdf: Input GeoDataFrame
            config: Dataset configuration dictionary
            verbose: Log the step-by-step row counts at the end

        Returns:
            Harmonized GeoDataFrame
        """
        dataset_id = config["dataset_id"]

        convert_nin_version = config.get("nin_version") == "NiN2.3"
        convert_points_to_polygons = config.get("spatial_type") == "point"
        buffer_radius = config.get("preprocessing", {}).get("point_to_polygon", {}).get("buffer_radius", 8.92)

        if verbose:
            logger.info(f"Processing dataset: {dataset_id}")
            logger.info(f"  Convert NiN version: {convert_nin_version}")
            logger.info(f"  Convert points to polygons: {convert_points_to_polygons}")
            if convert_points_to_polygons:
                logger.info(f"  Buffer radius: {buffer_radius}m")

        result_gdf = gdf.copy()

        report: dict[str, Any] = {
            "dataset_id": dataset_id,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "initial_rows": len(gdf),
            "initial_columns": len(gdf.columns),
            "steps": [],
            "geometry_fixing": {
                "performed": False,
                "invalid_count": 0,
                "fixed_count": 0,
                "failed_to_fix": 0,
            },
            "nin_conversion": {
                "performed": False,
                "from_version": None,
                "to_version": None,
                "conversion_failures": 0,
            },
            "point_to_polygon": {
                "performed": False,
                "buffer_radius": None,
                "converted_count": 0,
            },
            "class_merging": {
                "performed": False,
                "merge_operations": {},
                "total_merged": 0,
                "merge_groups_count": 0,
            },
            "final_rows": None,
            "final_columns": None,
        }

        if config.get("preprocessing", {}).get("fix_geometries", False):
            rows_before = len(result_gdf)
            result_gdf = self._fix_invalid_geometries(result_gdf, report)
            self._record_step(
                report,
                "geometry_fixing",
                "Fix invalid geometries using make_valid()",
                rows_before,
                len(result_gdf),
            )

        # Apply quality filters first (before column mapping); each filter
        # records its own processing step
        if "quality_filters" in config:
            result_gdf = self._apply_quality_filters(result_gdf, config, report)

        rows_before = len(result_gdf)
        result_gdf = self._map_columns(result_gdf, config)
        self._record_step(
            report,
            "column_mapping",
            "Map columns to unified schema",
            rows_before,
            len(result_gdf),
        )

        # One row per registered code (mosaic registrations), before capture
        if config.get("preprocessing", {}).get("explode_multi_codes", False):
            rows_before = len(result_gdf)
            result_gdf = self._explode_multi_code_rows(result_gdf, config)
            self._record_step(
                report,
                "explode_multi_codes",
                "Explode ','-separated code cells into one row per code",
                rows_before,
                len(result_gdf),
            )

        # Record the code as it was registered, before preprocessing rewrites it
        result_gdf = self._capture_source_nin_codes(result_gdf, config)
        self._record_step(
            report,
            "capture_source_codes",
            "Record verbatim NiN code, version and mapping scale",
            len(result_gdf),
            len(result_gdf),
        )

        result_gdf = self._capture_source_uncertainty(result_gdf, config)
        self._record_step(
            report,
            "capture_source_uncertainty",
            "Record source uncertainty columns verbatim",
            len(result_gdf),
            len(result_gdf),
        )

        result_gdf = self._capture_source_origin(result_gdf, config)
        self._record_step(
            report,
            "capture_source_origin",
            "Record source provenance columns verbatim",
            len(result_gdf),
            len(result_gdf),
        )

        result_gdf = self._capture_source_comments(result_gdf, config)
        self._record_step(
            report,
            "capture_source_comments",
            "Record source free-text comment columns verbatim",
            len(result_gdf),
            len(result_gdf),
        )

        result_gdf = self._normalize_coverage(result_gdf, config)

        has_preprocessing = "code_preprocessing" in config or (
            "preprocessing" in config and "code_preprocessing" in config.get("preprocessing", {})
        )
        if has_preprocessing:
            rows_before = len(result_gdf)
            result_gdf = self._preprocess_nin_codes(result_gdf, config)
            self._record_step(
                report,
                "code_preprocessing",
                "Preprocess NiN codes to standard format",
                rows_before,
                len(result_gdf),
            )

        # Support both top-level and nested under preprocessing
        spatial_dedup_config = config.get("preprocessing", {}).get("spatial_deduplication", {}) or config.get(
            "spatial_deduplication", {}
        )
        if spatial_dedup_config.get("enabled", False):
            rows_before = len(result_gdf)
            result_gdf = self._apply_spatial_deduplication(result_gdf, config, report)
            self._record_step(
                report,
                "spatial_deduplication",
                "Remove byte-identical duplicate geometries "
                f"(conflict_policy: {spatial_dedup_config.get('conflict_policy')})",
                rows_before,
                len(result_gdf),
            )

        if convert_nin_version:
            rows_before = len(result_gdf)
            result_gdf = self._standardize_nin_codes(result_gdf, config, report)
            self._record_step(
                report,
                "nin_conversion",
                "Convert NiN codes between versions",
                rows_before,
                len(result_gdf),
            )
        else:
            # Already NiN 3.0, but the working column holds the most detailed
            # recorded code, possibly a KLE or grunntype: resolve its hovedtype.
            result_gdf = self._reduce_nin3_codes_to_hovedtype(result_gdf, config, report)
            self._record_step(
                report,
                "nin_hovedtype_resolution",
                "Resolve NiN 3.0 codes to their parent hovedtype",
                len(result_gdf),
                len(result_gdf),
            )

        # Add dataset metadata and lineage tracking
        result_gdf["dataset_id"] = dataset_id
        result_gdf["config_hash"] = config_hash(config)
        result_gdf["harmonize_date"] = pd.Timestamp.now().isoformat(timespec="seconds")
        result_gdf["label_type"] = "positive"
        result_gdf["geometry_type"] = result_gdf.geometry.geom_type.map(
            lambda g: "point" if g in ("Point", "MultiPoint") else "polygon"
        )

        # registration_id is the source's own id, prefixed with dataset_id. It is
        # provenance, not a key: neither unique nor always present.
        if "registration_id" in result_gdf.columns:
            source_ids = result_gdf["registration_id"]
            # Float ids (e.g. 2757.0) would carry a ".0" suffix into the string id
            if pd.api.types.is_float_dtype(source_ids):
                source_ids = source_ids.astype("Int64")
            # Blank source ids stay absent: a prefixed 'None' would read as a
            # real registration.
            result_gdf["registration_id"] = (dataset_id + "_" + source_ids.astype(str)).where(source_ids.notna())

        result_gdf = self._standardize_crs(result_gdf)

        if convert_points_to_polygons:
            result_gdf = self._convert_points_to_polygons(result_gdf, buffer_radius)
            report["point_to_polygon"]["performed"] = True
            report["point_to_polygon"]["buffer_radius"] = buffer_radius
            report["point_to_polygon"]["converted_count"] = result_gdf.geometry.geom_type.eq("Polygon").sum()

        # Validate and fix NiN codes if configured (AFTER NiN version conversion)
        validate_nin_codes = config.get("preprocessing", {}).get("validate_nin_codes", False)
        if validate_nin_codes and "nin3_hovedtype" in result_gdf.columns:
            rows_before = len(result_gdf)
            result_gdf, _ = self._validate_and_fix_nin_codes(result_gdf, config, report)
            self._record_step(
                report,
                "nin_code_validation",
                "Validate and fix NiN codes to match hierarchy",
                rows_before,
                len(result_gdf),
            )

        # Split into explicit hierarchy levels (after aliases are canonicalised)
        if "nin3_hovedtype" in result_gdf.columns:
            result_gdf = self._assign_nin_levels(result_gdf, config, report)
            self._record_step(
                report,
                "nin_level_assignment",
                "Assign nin3_hovedtype / nin3_kle / nin3_grunntype",
                len(result_gdf),
                len(result_gdf),
            )

            result_gdf = self._encode_variabeltrinn(result_gdf, config, report)
            self._record_step(
                report,
                "variabeltrinn_encoding",
                "Collect registered variabel trinn",
                len(result_gdf),
                len(result_gdf),
            )

            result_gdf = self._convert_nin23_variabeltrinn(result_gdf, config, report)
            self._record_step(
                report,
                "nin23_variabeltrinn_conversion",
                "Convert NiN 2.3 variabel recordings to NiN 3.0 trinn",
                len(result_gdf),
                len(result_gdf),
            )

            result_gdf = self._add_nin_name_column(result_gdf)
            self._record_step(
                report,
                "add_nin_name",
                "Add full-name columns for each assigned NiN level",
                len(result_gdf),
                len(result_gdf),
            )

        if "merge_classes" in config.get("postprocessing", {}):
            rows_before = len(result_gdf)
            result_gdf = self._merge_classes(result_gdf, config, report)
            self._record_step(
                report,
                "class_merging",
                "Merge ecologically similar classes into single labels",
                rows_before,
                len(result_gdf),
            )

        # Hash the geometry last, after every geometry-mutating step. polygon_id is
        # derived from it: one id per distinct polygon.
        result_gdf["geometry_hash"] = geometry_hash_column(result_gdf.geometry)
        result_gdf["polygon_id"] = dataset_id + "_" + result_gdf["geometry_hash"]

        # Parse dates to one dtype, so harmonized datasets concatenate without
        # an object column.
        if "survey_date" in result_gdf.columns:
            result_gdf["survey_date"] = parse_survey_dates(result_gdf["survey_date"])
        result_gdf = self._apply_survey_date_defaults(result_gdf, config)
        result_gdf = self._apply_review_exemptions(result_gdf, config)

        # Every harmonized dataset exposes the identical column set
        result_gdf = conform_to_output_schema(result_gdf)
        self._record_step(
            report,
            "schema_conformance",
            "Add missing output-schema columns as null, order columns",
            len(result_gdf),
            len(result_gdf),
        )

        report["final_rows"] = len(result_gdf)
        report["final_columns"] = len(result_gdf.columns)

        if "kle_expansions" in result_gdf.attrs:
            report["kle_expansions"] = result_gdf.attrs["kle_expansions"]

        if "failed_kle_mappings" in result_gdf.attrs:
            report["failed_kle_mappings"] = result_gdf.attrs["failed_kle_mappings"]

        # The full record of this run, for save_report
        self.report = report
        _log_steps(report)

        return result_gdf

    def _apply_quality_filters(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any],
        report: dict[str, Any] | None = None,
    ) -> gpd.GeoDataFrame:
        """Apply quality filters defined in dataset configuration."""
        result_gdf = gdf.copy()

        for filter_config in dataset_config.get("quality_filters", []):
            filter_name = filter_config.get("name", "unnamed_filter")
            method = filter_config.get("method")
            rows_before = len(result_gdf)

            if method == "drop_duplicates":
                result_gdf = self._filter_drop_duplicates(result_gdf, filter_config, dataset_config, filter_name)
            elif "condition" in filter_config:
                result_gdf = self._filter_condition(result_gdf, filter_config, filter_name)
            elif method == "exclude_hovedtypegruppe":
                result_gdf = self._filter_exclude_hovedtypegruppe(result_gdf, filter_config, filter_name)
            elif method == "exclude_kartleggingsenhet_pattern":
                result_gdf = self._filter_exclude_kle_pattern(result_gdf, filter_config, dataset_config, filter_name)
            elif method == "include_kartleggingsenhet_pattern":
                result_gdf = self._filter_include_kle_pattern(result_gdf, filter_config, dataset_config, filter_name)

            if report is not None:
                self._record_step(
                    report,
                    f"filter: {filter_name}",
                    filter_config.get("description") or filter_config.get("condition") or str(method),
                    rows_before,
                    len(result_gdf),
                )

        return result_gdf

    def _filter_drop_duplicates(
        self,
        result_gdf: gpd.GeoDataFrame,
        filter_config: dict[str, Any],
        dataset_config: dict[str, Any],
        filter_name: str,
    ) -> gpd.GeoDataFrame:
        """Drop duplicate rows over a subset of (schema-named) columns.

        `keep_latest_by` names a SOURCE column holding a date (this filter runs
        before column mapping): duplicates then resolve to the most recently
        dated row instead of the first one in the file. Rows with no date sort
        last.
        """
        subset = filter_config.get("subset", [])
        if not subset:
            return result_gdf

        # Map subset columns using column mappings (reverse lookup: the filter
        # names schema columns, but it runs before column mapping)
        column_mappings = dataset_config.get("column_mappings", {})
        mapped_subset = []
        for col in subset:
            original_col = None
            for orig, mapped in column_mappings.items():
                if mapped == col:
                    original_col = orig
                    break

            if original_col and original_col in result_gdf.columns:
                mapped_subset.append(original_col)
            else:
                # Silently skipping would keep every duplicate the config meant
                # to drop, with nothing in the log to say so.
                logger.warning(
                    f"Filter '{filter_name}': subset column {col!r} does not "
                    "resolve to a source column via column_mappings — not "
                    "deduplicating on it"
                )

        if not mapped_subset:
            return result_gdf

        before_count = len(result_gdf)
        keep_latest_by = filter_config.get("keep_latest_by")
        if keep_latest_by:
            if keep_latest_by not in result_gdf.columns:
                raise ValueError(
                    f"Filter '{filter_name}': keep_latest_by column {keep_latest_by!r} is not in the source data"
                )
            # Sort a copy so the surviving rows keep their original file order.
            ranked = result_gdf.assign(_recency=parse_survey_dates(result_gdf[keep_latest_by])).sort_values(
                "_recency", ascending=False, na_position="last", kind="stable"
            )
            keep_index = ranked.drop_duplicates(subset=mapped_subset, keep="first").index
            result_gdf = result_gdf[result_gdf.index.isin(keep_index)]
        else:
            result_gdf = result_gdf.drop_duplicates(subset=mapped_subset, keep="first")

        logger.info(f"Filter '{filter_name}': {before_count} -> {len(result_gdf)} rows")

        return result_gdf

    def _filter_condition(
        self,
        result_gdf: gpd.GeoDataFrame,
        filter_config: dict[str, Any],
        filter_name: str,
    ) -> gpd.GeoDataFrame:
        """Filter rows with a pandas query expression."""
        condition = filter_config["condition"]
        before_count = len(result_gdf)

        try:
            result_gdf = result_gdf.query(condition, engine="python")
        except Exception as e:  # noqa: BLE001 - any failing condition is skipped with a warning
            logger.warning(f"Filter '{filter_name}': failed to evaluate condition '{condition}': {e}")
            return result_gdf

        logger.info(f"Filter '{filter_name}': {before_count} -> {len(result_gdf)} rows")
        return result_gdf

    def _filter_exclude_hovedtypegruppe(
        self,
        result_gdf: gpd.GeoDataFrame,
        filter_config: dict[str, Any],
        filter_name: str,
    ) -> gpd.GeoDataFrame:
        """Drop rows whose Hovedtypegruppe is in the exclusion list."""
        exclude_values = filter_config.get("exclude_values", [])
        if exclude_values and "Hovedtypegruppe" in result_gdf.columns:
            before_count = len(result_gdf)
            result_gdf = result_gdf[~result_gdf["Hovedtypegruppe"].isin(exclude_values)]
            logger.info(f"Filter '{filter_name}': {before_count} -> {len(result_gdf)} rows")
        return result_gdf

    def _filter_exclude_kle_pattern(
        self,
        result_gdf: gpd.GeoDataFrame,
        filter_config: dict[str, Any],
        dataset_config: dict[str, Any],
        filter_name: str,
    ) -> gpd.GeoDataFrame:
        """Drop rows whose NiN code contains any of the exclude patterns."""
        exclude_patterns = filter_config.get("exclude_patterns", [])

        nin_code_col = self._primary_source_code_column(dataset_config)

        if not (nin_code_col and nin_code_col in result_gdf.columns and exclude_patterns):
            return result_gdf

        before_count = len(result_gdf)

        mask = pd.Series([True] * len(result_gdf), index=result_gdf.index)

        for pattern in exclude_patterns:
            pattern_mask = result_gdf[nin_code_col].astype(str).str.contains(pattern, na=False, regex=False)
            mask = mask & ~pattern_mask

        result_gdf = result_gdf[mask]
        logger.info(
            f"Filter '{filter_name}': {before_count} -> {len(result_gdf)} rows (excluded patterns: {exclude_patterns})"
        )
        return result_gdf

    def _filter_include_kle_pattern(
        self,
        result_gdf: gpd.GeoDataFrame,
        filter_config: dict[str, Any],
        dataset_config: dict[str, Any],
        filter_name: str,
    ) -> gpd.GeoDataFrame:
        """Keep only rows where ALL codes match at least one include pattern.

        A mixed entry like "T27-C-2,T7-E-2" is dropped because "T7-E-2" does
        not match any include pattern.
        """
        include_patterns = filter_config.get("include_patterns", [])

        nin_code_col = self._primary_source_code_column(dataset_config)

        if not (nin_code_col and nin_code_col in result_gdf.columns and include_patterns):
            return result_gdf

        before_count = len(result_gdf)

        def _all_parts_match(code_val) -> bool:
            if pd.isna(code_val):
                return False
            code_str = str(code_val)
            parts = [p.strip() for p in code_str.replace("|", ",").split(",") if p.strip()]
            return all(any(pat in part for pat in include_patterns) for part in parts)

        mask = result_gdf[nin_code_col].apply(_all_parts_match)
        result_gdf = result_gdf[mask]
        logger.info(
            f"Filter '{filter_name}': {before_count} -> {len(result_gdf)} rows (included patterns: {include_patterns})"
        )
        return result_gdf

    def _map_columns(self, gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Map dataset columns to unified schema."""
        column_mappings = dataset_config.get("column_mappings", {})

        available_columns = {}
        for original_col, target_col in column_mappings.items():
            if original_col in gdf.columns:
                available_columns[original_col] = target_col

        result_gdf = gdf[list(available_columns.keys())].copy()
        result_gdf = result_gdf.rename(columns=available_columns)

        # Raw columns named in the config lists below need no `column_mappings`
        # entry and are dropped once recorded. The per-file stamps carry through
        # to the output; `source_correction` is folded into original_origin.
        retained = (
            list(self._nin_code_columns(dataset_config))
            + list(dataset_config.get("variabeltrinn_columns", {}))
            + list(dataset_config.get("nin23_variabel_columns", {}))
            + list(dataset_config.get("uncertainty_columns", []))
            + list(dataset_config.get("origin_columns", []))
            + list(dataset_config.get("comment_columns", []))
            + [
                SOURCE_BATCH_COLUMN,
                DERIVED_FROM_COLUMN,
                REQUIRES_REVIEW_COLUMN,
                EXPERT_VERIFIED_COLUMN,
                CORRECTION_COLUMN,
            ]
        )
        if dataset_config.get("mapping_scale_column"):
            retained.append(dataset_config["mapping_scale_column"])
        for col in retained:
            if col in gdf.columns and col not in result_gdf.columns:
                result_gdf[col] = gdf[col]

        return result_gdf

    @staticmethod
    def _split_recorded_codes(recorded: object, dataset_config: dict[str, Any]) -> list[str]:
        """Split `original_nin_codes` into individual codes ready for lookup.

        Strips the source prefix (e.g. "NA_T4-C-18") and name suffix (e.g.
        "TA03_Arktisk-alpin hei") that the verbatim column still carries. A unit
        written as "TA03-M005-04&14" (one of two sibling units) is expanded to
        both.
        """
        preprocessing = dataset_config.get("preprocessing", {}).get("code_preprocessing", {}) or dataset_config.get(
            "code_preprocessing", {}
        )
        prefix = preprocessing.get("remove_prefix")
        suffix_pattern = preprocessing.get("remove_suffix_pattern")

        # Strip the name suffix per ";" segment before splitting on "|" / ",":
        # a comma in the name would otherwise read as a second code.
        segments = [seg.strip() for seg in str(recorded).split(";")]
        if suffix_pattern:
            segments = [re.sub(suffix_pattern, "", seg).strip() for seg in segments]
        parts = [p.strip() for seg in segments for p in re.split(r"[|,]", seg) if p.strip()]
        if prefix:
            parts = [p.removeprefix(prefix) for p in parts]

        expanded: list[str] = []
        for part in parts:
            match = re.fullmatch(r"(.+-)(\d+)&(\d+)", part)
            if match:
                stem, first, second = match.groups()
                expanded.extend([stem + first, stem + second])
            else:
                expanded.append(part)
        return expanded

    @classmethod
    def _primary_source_code_column(cls, dataset_config: dict[str, Any]) -> str | None:
        """Raw column holding the coarsest NiN code, for pre-mapping filters.

        Quality filters run before `_map_columns`, so they need the source name.
        The coarsest column is used because it is the one populated for every
        row; more detailed columns are frequently blank.
        """
        columns = cls._nin_code_columns(dataset_config)
        return columns[-1] if columns else None

    @staticmethod
    def _nin_code_columns(dataset_config: dict[str, Any]) -> list[str]:
        """NiN code columns to read, most detailed first.

        Datasets that record more than the hovedtype (e.g. a kartleggingsenhet
        alongside it) list every code column here. The list says where NiN codes
        are found, not which level a column holds.
        """
        columns = dataset_config.get("nin_code_columns") or ["nin3_hovedtype"]
        return [str(col) for col in columns]

    def _capture_source_nin_codes(self, gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Record every NiN code as registered, plus the mapping scale.

        Must run directly after column mapping: later steps rewrite the working
        code column in place, and the mapping scale lives on the detailed code
        that KLE expansion replaces.

        All configured code columns are joined into `original_nin_codes` with
        ";" ("all of these were recorded", as opposed to "|" for "one of
        these"). The most detailed populated code seeds `nin3_hovedtype`, the
        working column of the later steps.
        """
        result_gdf = gdf.copy()
        source_version = dataset_config.get("nin_version", "NiN2.3")
        columns = [col for col in self._nin_code_columns(dataset_config) if col in result_gdf.columns]

        result_gdf["nin_version"] = source_version
        if not columns or result_gdf.empty:
            result_gdf["original_nin_codes"] = None
            result_gdf["nin_mapping_scale"] = None
            result_gdf = self._apply_mapping_scale_fallbacks(result_gdf, dataset_config)
            if "nin3_hovedtype" not in result_gdf.columns:
                result_gdf["nin3_hovedtype"] = None
            return result_gdf

        cleaned = []
        for col in columns:
            values = result_gdf[col].astype("string").str.strip()
            cleaned.append(values.mask(values.eq("")))

        # Seed the working column with the most detailed code that was recorded.
        working = cleaned[0]
        for values in cleaned[1:]:
            working = working.fillna(values)
        result_gdf["nin3_hovedtype"] = working.astype("object")

        cleaned = [values.fillna("") for values in cleaned]
        joined = cleaned[0]
        for values in cleaned[1:]:
            joined = joined + SOURCE_CODE_SEPARATOR + values
        joined = (
            joined.str.replace(f"{SOURCE_CODE_SEPARATOR}+", SOURCE_CODE_SEPARATOR, regex=True)
            .str.strip(SOURCE_CODE_SEPARATOR)
            .replace("", pd.NA)
        )

        result_gdf["original_nin_codes"] = joined.astype("object")

        # The scale lives on whichever recorded code carries a scale token.
        scales: dict[str, str | None] = {}
        for codes in joined.dropna().unique():
            found = None
            for part in self._split_recorded_codes(codes, dataset_config):
                found = extract_mapping_scale(part, source_version)
                if found:
                    break
            scales[codes] = found
        result_gdf["nin_mapping_scale"] = joined.map(scales).astype("object")
        result_gdf = self._apply_mapping_scale_fallbacks(result_gdf, dataset_config)

        n_scaled = int(result_gdf["nin_mapping_scale"].notna().sum())
        if n_scaled:
            counts = result_gdf["nin_mapping_scale"].value_counts().to_dict()
            logger.info(f"Recorded mapping scale for {n_scaled:,} rows: {counts}")

        return result_gdf

    def _explode_multi_code_rows(self, gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Turn a ','-separated code cell into one row per code.

        A cell like "NA_T1-C-8,NA_T2-C-8" registers several types for one
        polygon (a mosaic). Sibling rows describe one polygon, so they share
        `geometry_hash`, `polygon_id` and `registration_id`.

        Any `include_kartleggingsenhet_pattern` quality filter is also applied
        per code, so parts that do not match (e.g. E-scale units in a C-scale
        dataset) are dropped.
        """
        columns = self._nin_code_columns(dataset_config)
        if len(columns) != 1:
            raise ValueError(f"explode_multi_codes requires exactly one nin_code_columns entry (got {columns})")
        code_column = columns[0]
        if code_column not in gdf.columns:
            return gdf

        result_gdf = gdf.copy()
        n_multi = int(result_gdf[code_column].astype("string").str.contains(",", na=False).sum())
        if not n_multi:
            return result_gdf

        result_gdf[code_column] = result_gdf[code_column].astype("string").str.split(",")
        result_gdf = result_gdf.explode(code_column)
        result_gdf[code_column] = result_gdf[code_column].str.strip()
        result_gdf = result_gdf[result_gdf[code_column].notna() & result_gdf[code_column].ne("")]

        include_patterns = [
            pattern
            for filter_config in dataset_config.get("quality_filters", [])
            if filter_config.get("method") == "include_kartleggingsenhet_pattern"
            for pattern in filter_config.get("include_patterns", [])
        ]
        if include_patterns:
            keep = result_gdf[code_column].str.contains("|".join(re.escape(p) for p in include_patterns), na=False)
            n_pattern_dropped = int((~keep).sum())
            if n_pattern_dropped:
                dropped_counts = result_gdf.loc[~keep, code_column].value_counts().head(10).to_dict()
                logger.info(
                    f"Dropped {n_pattern_dropped:,} exploded codes not matching {include_patterns}: {dropped_counts}"
                )
            result_gdf = result_gdf[keep]

        result_gdf = result_gdf.reset_index(drop=True)
        logger.info(f"Exploded {n_multi:,} multi-code cells: {len(gdf):,} -> {len(result_gdf):,} rows")
        return result_gdf

    @staticmethod
    def _apply_mapping_scale_fallbacks(gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Fill `nin_mapping_scale` where no recorded code carries a scale token.

        Precedence: in-code token (already extracted) → `mapping_scale_column`
        (a raw source column, values kept verbatim) → `mapping_scale_default`
        (a constant, for datasets mapped in a single known campaign scale).
        """
        result_gdf = gdf.copy()
        scale = result_gdf["nin_mapping_scale"]

        column = dataset_config.get("mapping_scale_column")
        if column and column in result_gdf.columns:
            values = result_gdf[column].astype("string").str.strip()
            values = values.mask(values.eq("")).astype("object")
            filled = scale.fillna(values)
            n_from_column = int(filled.notna().sum() - scale.notna().sum())
            if n_from_column:
                logger.info(f"Mapping scale for {n_from_column:,} rows taken from column '{column}'")
            scale = filled
            result_gdf = result_gdf.drop(columns=[column])

        default = dataset_config.get("mapping_scale_default")
        if default is not None:
            n_from_default = int(scale.isna().sum())
            if n_from_default:
                logger.info(f"Mapping scale for {n_from_default:,} rows set to default '{default}'")
            scale = scale.fillna(str(default))

        result_gdf["nin_mapping_scale"] = scale.astype("object")
        return result_gdf

    def _pack_source_columns(
        self,
        gdf: gpd.GeoDataFrame,
        source_columns: list[str],
        target_column: str,
    ) -> gpd.GeoDataFrame:
        """Pack source columns into one "column=value" record.

        Each named column is packed as "column=value" into `target_column`,
        ";"-separated, nulls and blanks skipped. Values are kept as recorded,
        and the raw columns are dropped once captured.
        """
        result_gdf = gdf.copy()
        columns = [col for col in source_columns if col in result_gdf.columns]
        if not columns or result_gdf.empty:
            result_gdf[target_column] = None
            return result_gdf

        pairs = []
        for col in columns:
            values = result_gdf[col].astype("string").str.strip()
            values = values.mask(values.eq("")).radd(f"{col}=")
            pairs.append(values.fillna(""))

        joined = pairs[0]
        for values in pairs[1:]:
            joined = joined + SOURCE_CODE_SEPARATOR + values
        joined = (
            joined.str.replace(f"{SOURCE_CODE_SEPARATOR}+", SOURCE_CODE_SEPARATOR, regex=True)
            .str.strip(SOURCE_CODE_SEPARATOR)
            .replace("", pd.NA)
        )

        result_gdf[target_column] = joined.astype("object")
        result_gdf = result_gdf.drop(columns=columns)

        n_captured = int(result_gdf[target_column].notna().sum())
        logger.info(f"Captured {target_column} for {n_captured:,} rows from {len(columns)} column(s): {columns}")
        return result_gdf

    def _capture_source_uncertainty(self, gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Record source uncertainty/accuracy columns verbatim.

        `uncertainty_columns` lists source columns whose values should stay
        traceable downstream (classification uncertainty, delineation
        accuracy, ...).
        """
        return self._pack_source_columns(
            gdf,
            list(dataset_config.get("uncertainty_columns", [])),
            "original_uncertainty",
        )

    def _capture_source_origin(self, gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Record source provenance columns verbatim.

        `origin_columns` lists source columns describing where a registration
        came from (producing organisation, acquisition method, mapper). Values
        a batch's `corrections` overwrote are appended as
        `corrected:<column>=<old>-><new>`.
        """
        result_gdf = self._pack_source_columns(
            gdf,
            list(dataset_config.get("origin_columns", [])),
            "original_origin",
        )
        if CORRECTION_COLUMN not in result_gdf.columns:
            return result_gdf
        notes = result_gdf.pop(CORRECTION_COLUMN).astype("string")
        fixed = notes.notna()
        if fixed.any():
            if "original_origin" not in result_gdf.columns:
                result_gdf["original_origin"] = None
            existing = result_gdf.loc[fixed, "original_origin"].astype("string")
            marker = "corrected:" + notes[fixed]
            result_gdf.loc[fixed, "original_origin"] = marker.where(
                existing.isna(), existing + SOURCE_CODE_SEPARATOR + marker
            )
        return result_gdf

    @staticmethod
    def _apply_review_exemptions(gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Clear `requires_review` for a batch's `review_exempt_hovedtyper`.

        Runs once `nin3_hovedtype` is final: an expert vouching for whole
        classes of an otherwise unverified delivery is a class-level judgment,
        so it is expressed per hovedtype rather than as per-polygon verdicts.
        """
        if "raw_dataset_paths" not in dataset_config:
            return gdf
        exempt = {
            source.batch: set(source.review_exempt_hovedtyper)
            for source in parse_raw_sources(dataset_config)
            if source.review_exempt_hovedtyper
        }
        if not exempt or SOURCE_BATCH_COLUMN not in gdf.columns:
            return gdf
        result_gdf = gdf.copy()
        for batch, codes in exempt.items():
            lift = (result_gdf[SOURCE_BATCH_COLUMN] == batch) & result_gdf["nin3_hovedtype"].isin(codes)
            result_gdf.loc[lift, REQUIRES_REVIEW_COLUMN] = False
            logger.info(f"Batch '{batch}': review requirement lifted for {int(lift.sum()):,} rows of {sorted(codes)}")
        return result_gdf

    def _apply_survey_date_defaults(self, gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Fill undated rows with the batch's `survey_date` fallback.

        Only rows whose source date is missing are filled, and every filled row
        gets `survey_date=batch_default:<date>` appended to `original_origin`.
        """
        if "raw_dataset_paths" not in dataset_config:
            return gdf
        defaults = {
            source.batch: source.survey_date for source in parse_raw_sources(dataset_config) if source.survey_date
        }
        if not defaults or SOURCE_BATCH_COLUMN not in gdf.columns:
            return gdf
        result_gdf = gdf.copy()
        if "survey_date" not in result_gdf.columns:
            result_gdf["survey_date"] = pd.Series(pd.NaT, index=result_gdf.index, dtype=SURVEY_DATE_DTYPE)
        batch_default = result_gdf[SOURCE_BATCH_COLUMN].map(defaults)
        fill = result_gdf["survey_date"].isna() & batch_default.notna()
        if not fill.any():
            return result_gdf
        result_gdf.loc[fill, "survey_date"] = parse_survey_dates(batch_default[fill])
        marker = "survey_date=batch_default:" + batch_default[fill]
        if "original_origin" not in result_gdf.columns:
            result_gdf["original_origin"] = None
        existing = result_gdf.loc[fill, "original_origin"]
        result_gdf.loc[fill, "original_origin"] = (
            existing.where(existing.isna(), existing.astype("string") + SOURCE_CODE_SEPARATOR)
            .fillna("")
            .astype("string")
            + marker
        )
        logger.info(
            f"survey_date fallback applied to {int(fill.sum())} undated rows "
            f"({', '.join(f'{b}={d}' for b, d in defaults.items())})"
        )
        return result_gdf

    def _capture_source_comments(self, gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Record source free-text columns verbatim.

        `comment_columns` lists source columns holding the surveyor's own
        words (remarks, notes, reasons for doubt).
        """
        return self._pack_source_columns(
            gdf,
            list(dataset_config.get("comment_columns", [])),
            "original_comment",
        )

    def _normalize_coverage(self, gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Normalize `nin_coverage_pct` to a float percentage (0-100).

        `coverage_scale` is the source value that means full cover (default
        100, i.e. the source already records percent; natur_i_vern records
        tenths, so it sets 10). Non-numeric values are nulled with a warning.
        """
        result_gdf = gdf.copy()
        if "nin_coverage_pct" not in result_gdf.columns:
            return result_gdf

        raw = result_gdf["nin_coverage_pct"]
        numeric = pd.to_numeric(raw, errors="coerce")
        n_nulled = int((numeric.isna() & raw.notna()).sum())
        if n_nulled:
            logger.warning(f"Nulled {n_nulled:,} non-numeric nin_coverage_pct values")

        scale = float(dataset_config.get("coverage_scale", 100))
        numeric = numeric.astype(float) * (100.0 / scale)
        n_out_of_range = int(((numeric < 0) | (numeric > 100)).sum())
        if n_out_of_range:
            logger.warning(
                f"{n_out_of_range:,} nin_coverage_pct values fall outside 0-100 "
                f"after scaling with coverage_scale={scale:g}"
            )

        result_gdf["nin_coverage_pct"] = numeric
        return result_gdf

    def _reduce_nin3_codes_to_hovedtype(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any],
        report: dict | None = None,
    ) -> gpd.GeoDataFrame:
        """Replace NiN 3.0 KLE/grunntype codes with their parent hovedtype.

        The working column holds the most detailed recorded code, which may be a
        kartleggingsenhet or grunntype; labels are assigned at hovedtype level.
        Codes that do not resolve (truncated units, project-local aggregations)
        are left for `_validate_and_fix_nin_codes`.
        """
        result_gdf = gdf.copy()
        if "original_nin_codes" not in result_gdf.columns or result_gdf.empty:
            return result_gdf

        recorded = result_gdf["original_nin_codes"]
        reduced: dict[str, str] = {}
        unresolved_values: dict[str, str] = {}
        row_counts = recorded.value_counts()
        for codes in recorded.dropna().unique():
            parts = self._split_recorded_codes(codes, dataset_config)
            parents: set[str] = set()
            for part in parts:
                classified = classify_nin3_code(part)
                if classified and classified[2]:
                    parents.add(classified[2])
            if parents:
                reduced[codes] = "|".join(sorted(parents))
            else:
                # Nothing resolved: fall back to the coarsest recorded code, so
                # the row keeps a label.
                unresolved_values[codes] = parts[-1]
                reduced[codes] = parts[-1]

        result_gdf["nin3_hovedtype"] = recorded.map(reduced).fillna(result_gdf["nin3_hovedtype"])

        unresolved: Counter[str] = Counter()
        for codes, fallback in unresolved_values.items():
            unresolved[fallback] += int(row_counts.get(codes, 0))

        n_resolved = int(recorded.notna().sum()) - sum(unresolved.values())
        logger.info(f"Resolved {n_resolved:,} NiN 3.0 codes to their parent hovedtype")
        if unresolved:
            logger.warning(
                f"{sum(unresolved.values()):,} rows carry a code outside the "
                f"hierarchy; the coarsest recorded value is passed on to "
                f"code_aliases and validation: {dict(unresolved.most_common(10))}"
            )
        if report is not None:
            report["nin_conversion"]["resolved_to_hovedtype"] = n_resolved
            report["nin_conversion"]["unresolved_fallbacks"] = dict(unresolved.most_common())

        return result_gdf

    def _encode_variabeltrinn(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any],
        report: dict | None = None,
    ) -> gpd.GeoDataFrame:
        """Collect registered variabel trinn into `nin3_variabeltrinn`.

        `variabeltrinn_columns` maps a source column to the NiN variabel it
        records, e.g. {"uf": "LM-UF"}. Values are validated against the pinned
        variabel definitions; characters outside a variabel's trinn domain are
        dropped and reported rather than stored.

        Only *registered* trinn are stored; values implied by the registered
        kartleggingsenhet or grunntype are not filled in.
        """
        result_gdf = gdf.copy()
        mapping = dataset_config.get("variabeltrinn_columns", {})
        columns = {col: variabel for col, variabel in mapping.items() if col in gdf.columns}

        if not columns or result_gdf.empty:
            result_gdf["nin3_variabeltrinn"] = None
            return result_gdf

        unknown = sorted(set(columns.values()) - known_variabler())
        if unknown:
            raise ValueError(f"variabeltrinn_columns references unknown NiN variabler: {unknown}")

        # Encode each distinct combination of raw values once and map it back.
        # NaN is normalised to None so identical rows share a hashable key
        # (encode() treats both as "nothing recorded").
        raw = result_gdf[list(columns)].astype(object)
        raw = raw.where(pd.notna(raw), None)
        keys = pd.Series(list(raw.itertuples(index=False, name=None)), index=result_gdf.index)

        encoded_by_key: dict[tuple, str | None] = {}
        dropped_total: Counter[str] = Counter()
        for key, n_rows in keys.value_counts().items():
            value, dropped = encode(dict(zip(columns.values(), key)))
            encoded_by_key[key] = value
            for variabel, chars in dropped.items():
                for char in chars:
                    dropped_total[f"{variabel}:{char}"] += int(n_rows)

        result_gdf["nin3_variabeltrinn"] = keys.map(encoded_by_key)
        result_gdf = result_gdf.drop(columns=list(columns))

        n_encoded = int(result_gdf["nin3_variabeltrinn"].notna().sum())
        logger.info(
            f"Encoded registered variabeltrinn for {n_encoded:,} rows "
            f"from {len(columns)} column(s): {sorted(columns.values())}"
        )
        if dropped_total:
            logger.warning(
                f"Dropped {sum(dropped_total.values()):,} trinn values outside "
                f"their variabel's domain: {dict(dropped_total.most_common(10))}"
            )
        if report is not None:
            report["variabeltrinn"] = {
                "columns": columns,
                "rows_with_values": n_encoded,
                "dropped_out_of_domain": dict(dropped_total.most_common()),
            }

        return result_gdf

    def _convert_nin23_variabeltrinn(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any],
        report: dict | None = None,
    ) -> gpd.GeoDataFrame:
        """Convert NiN 2.3 variabel recordings into `nin3_variabeltrinn`.

        `nin23_variabel_columns` maps a source column to the format its NiN 2.3
        recordings use, e.g. {"ULKM": "hovedtype_trinn"}. Recordings are decoded
        to 2.3 basistrinn and converted to NiN 3.0 trinn codes via the pinned
        conversion table; a recording that cannot be carried over losslessly
        (no 3.0 equivalent, unknown code) is dropped and reported rather than
        approximated. One-to-many conversions widen the stored `|` candidate
        set, so conversion uncertainty stays visible downstream.
        """
        result_gdf = gdf.copy()
        mapping = dataset_config.get("nin23_variabel_columns", {})
        columns = {col: source_format for col, source_format in mapping.items() if col in result_gdf.columns}
        if not columns or result_gdf.empty:
            return result_gdf

        n_before = int(result_gdf["nin3_variabeltrinn"].notna().sum())
        unconverted_total: Counter[str] = Counter()
        for col, source_format in columns.items():
            # Convert each distinct raw value once and map it back.
            converted_by_raw: dict[object, str | None] = {}
            for raw, n_rows in result_gdf[col].value_counts(dropna=True).items():
                encoded, unconverted = convert_nin23_recording(raw, source_format)
                converted_by_raw[raw] = encoded
                for token in unconverted:
                    unconverted_total[token] += int(n_rows)

            converted = result_gdf[col].map(converted_by_raw)
            existing = result_gdf["nin3_variabeltrinn"]
            both = existing.notna() & converted.notna()
            result_gdf["nin3_variabeltrinn"] = existing.where(converted.isna(), converted)
            if both.any():
                # Same row recorded trinn both natively and as NiN 2.3 —
                # keep both variables' recordings.
                result_gdf.loc[both, "nin3_variabeltrinn"] = existing[both] + VARIABEL_SEPARATOR + converted[both]

        result_gdf = result_gdf.drop(columns=list(columns))

        n_after = int(result_gdf["nin3_variabeltrinn"].notna().sum())
        logger.info(
            f"Converted NiN 2.3 variabel recordings for {n_after - n_before:,} rows "
            f"from {len(columns)} column(s): {sorted(columns)}"
        )
        if unconverted_total:
            logger.warning(
                f"{sum(unconverted_total.values()):,} NiN 2.3 recordings could not "
                f"be converted to 3.0: {dict(unconverted_total.most_common(10))}"
            )
        if report is not None:
            report["nin23_variabeltrinn"] = {
                "columns": columns,
                "rows_with_values": n_after - n_before,
                "unconverted_recordings": dict(unconverted_total.most_common()),
            }
        return result_gdf

    def _assign_nin_levels(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any],
        report: dict | None = None,
    ) -> gpd.GeoDataFrame:
        """Split the standardized code into explicit NiN 3.0 hierarchy levels.

        Runs after `_validate_and_fix_nin_codes` so that `code_aliases` have
        already canonicalised bare codes ("F" -> "NA-F").

        Adds `nin3_kle` and `nin3_grunntype` from the recorded codes. Nothing is
        inferred downwards: a code that only named a hovedtype leaves the finer
        columns null.
        """
        result_gdf = gdf.copy()
        if "nin3_hovedtype" not in result_gdf.columns:
            return result_gdf

        if "original_nin_codes" not in result_gdf.columns or result_gdf.empty:
            result_gdf["nin3_kle"] = None
            result_gdf["nin3_grunntype"] = None
            return result_gdf

        source_version = dataset_config.get("nin_version", "NiN2.3")
        sources = result_gdf["original_nin_codes"]

        kle_by_source: dict[str, str | None] = {}
        grunntype_by_source: dict[str, str | None] = {}
        parent_by_source: dict[str, set[str]] = {}
        unclassified: Counter[str] = Counter()
        unresolvable: Counter[str] = Counter()

        row_counts = sources.value_counts()
        for source in sources.dropna().unique():
            parts = self._split_recorded_codes(source, dataset_config)
            kle_parts: list[str] = []
            grunntype_parts: list[str] = []
            parents: set[str] = set()

            for part in parts:
                if source_version == "NiN3.0":
                    classified = classify_nin3_code(part)
                    if classified is None:
                        unclassified[part] += int(row_counts.get(source, 0))
                        continue
                    level, canonical, parent = classified
                    if level == "kle":
                        kle_parts.append(canonical)
                    elif level == "grunntype":
                        grunntype_parts.append(canonical)
                    if parent:
                        parents.add(parent)
                else:
                    converted = convert_nin23_to_nin3_grunntyper(part)
                    if not converted:
                        unclassified[part] += int(row_counts.get(source, 0))
                        continue
                    # A bare NiN 2.3 hovedtype resolves to every grunntype beneath
                    # it: skip it, unless it maps to a single NiN 3.0 grunntype.
                    if "-" not in part and len(converted) > 1:
                        continue
                    for grunntype in converted:
                        # Converted codes that are absent from the NiN 3.0
                        # hierarchy are dropped; the hovedtype is kept.
                        if classify_nin3_code(grunntype) is None:
                            unresolvable[grunntype] += int(row_counts.get(source, 0))
                            continue
                        grunntype_parts.append(grunntype)

            kle_by_source[source] = "|".join(sorted(set(kle_parts))) or None
            grunntype_by_source[source] = "|".join(sorted(set(grunntype_parts))) or None
            parent_by_source[source] = parents

        result_gdf["nin3_kle"] = sources.map(kle_by_source).astype("object")
        result_gdf["nin3_grunntype"] = sources.map(grunntype_by_source).astype("object")

        self._report_nin_level_assignment(result_gdf, unclassified, unresolvable, parent_by_source, report)

        # The raw auxiliary code columns are now fully represented by
        # original_nin_codes / nin3_kle / nin3_grunntype. Dropping them keeps every
        # harmonized dataset on the same schema for the combine step.
        auxiliary = [
            col
            for col in self._nin_code_columns(dataset_config)
            if col != "nin3_hovedtype" and col in result_gdf.columns
        ]
        if auxiliary:
            result_gdf = result_gdf.drop(columns=auxiliary)

        return result_gdf

    def _report_nin_level_assignment(
        self,
        gdf: gpd.GeoDataFrame,
        unclassified: Counter[str],
        unresolvable: Counter[str],
        parent_by_source: dict[str, set[str]],
        report: dict | None,
    ) -> None:
        """Log level assignment outcomes to console and the on-disk report."""
        # A recorded detailed code whose parent contradicts the recorded
        # hovedtype is a data-entry problem. Flag it; never silently override.
        disagreements: Counter[tuple[str, str, str]] = Counter()
        for source, recorded in zip(gdf["original_nin_codes"], gdf["nin3_hovedtype"]):
            parents = parent_by_source.get(source)
            if not parents or pd.isna(recorded):
                continue
            recorded_set = {c.strip() for c in str(recorded).split("|") if c.strip()}
            if not parents & recorded_set:
                disagreements[(str(source), "|".join(sorted(parents)), str(recorded))] += 1

        summary = {
            "kle_assigned": int(gdf["nin3_kle"].notna().sum()),
            "grunntype_assigned": int(gdf["nin3_grunntype"].notna().sum()),
            "unclassified_codes": dict(unclassified.most_common()),
            "unresolvable_grunntyper": dict(unresolvable.most_common()),
            "hovedtype_disagreements": {
                f"{source} -> {parents} (recorded {recorded})": count
                for (source, parents, recorded), count in disagreements.most_common()
            },
        }

        logger.info(
            f"Level assignment: {summary['kle_assigned']:,} rows with a KLE, "
            f"{summary['grunntype_assigned']:,} with a grunntype"
        )
        if unclassified:
            logger.warning(
                f"{len(unclassified)} source codes could not be placed in the hierarchy (hovedtype retained):"
            )
            for code, count in unclassified.most_common(10):
                logger.warning(f"  '{code}': {count:,} rows")
        if unresolvable:
            logger.warning(
                f"{len(unresolvable)} converted grunntyper are absent from the NiN "
                f"3.0 hierarchy and were dropped (hovedtype retained): "
                f"{dict(unresolvable.most_common(10))}"
            )
        if disagreements:
            total = sum(disagreements.values())
            logger.warning(
                f"{total:,} rows where the detailed code's hovedtype contradicts "
                f"the recorded hovedtype (recorded value kept):"
            )
            for (source, parents, recorded), count in disagreements.most_common(10):
                logger.warning(f"  '{source}' -> {parents}, recorded {recorded}: {count}")

        if report is not None:
            report["nin_level_assignment"] = summary

    def _standardize_nin_codes(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any],
        report: dict | None = None,
    ) -> gpd.GeoDataFrame:
        """Convert NiN codes to target version."""
        result_gdf = gdf.copy()

        source_version = dataset_config.get("nin_version", "NiN2.3")
        target_version = self.output_schema.get("nin_standardization", {}).get("target_version", "NiN3.0")

        if report:
            report["nin_conversion"]["performed"] = True
            report["nin_conversion"]["from_version"] = source_version
            report["nin_conversion"]["to_version"] = target_version

        if source_version == target_version:
            return self._reduce_nin3_codes_to_hovedtype(result_gdf, dataset_config, report)

        # Convert NiN codes in relevant columns. Conversion is computed once
        # per unique value and mapped back — datasets have few unique codes.
        nin_columns = ["nin3_hovedtype"]

        for col in nin_columns:
            if col not in result_gdf.columns:
                continue

            logger.info(f"Converting {col} from {source_version} to {target_version}...")

            values = result_gdf[col]
            row_counts = values.value_counts(dropna=True)

            conversion_by_value: dict[Any, str] = {}
            # value -> (clean code for reporting, failure reason)
            failure_by_value: dict[Any, tuple[str, str]] = {}
            multi_class_assignments: dict[str, dict] = {}  # Track codes that lead to multiple hovedtyper
            kle_expansion_chains: dict[str, dict] = {}  # Track full KLE → grunntyper → hovedtyper expansion

            for value, n_rows in row_counts.items():
                if value == "":
                    continue
                n_rows = int(n_rows)
                nin_code_str = str(value).strip()

                try:
                    if "|" in nin_code_str:
                        converted_parts: list[str] = []
                        for individual_code in nin_code_str.split("|"):
                            converted = get_hovedtype_of_grunntype_or_kle(
                                individual_code.strip(),
                                from_version=source_version,
                                to_version=target_version,
                            )
                            if converted:
                                converted_parts.extend(converted)

                        if converted_parts:
                            unique_converted = sorted(set(converted_parts))
                            conversion_by_value[value] = (
                                "|".join(unique_converted) if len(unique_converted) > 1 else unique_converted[0]
                            )
                        else:
                            failure_by_value[value] = (
                                str(value),
                                "No mappings found for any part",
                            )
                        continue

                    converted = get_hovedtype_of_grunntype_or_kle(
                        nin_code_str,
                        from_version=source_version,
                        to_version=target_version,
                    )
                    # Clean the original code for tracking (drop trailing text)
                    clean_original = nin_code_str.split()[0]

                    if not converted:
                        failure_by_value[value] = (clean_original, "No mapping found")
                        continue

                    # Track KLE expansion chain if this is a KLE code
                    if "-C-" in clean_original and len(converted) > 1:
                        try:
                            mapped_grunntyper = _load_kle_to_grunntype_mapping().get(clean_original, [])
                            if mapped_grunntyper:
                                chain = kle_expansion_chains.setdefault(
                                    clean_original,
                                    {
                                        "grunntyper": mapped_grunntyper,
                                        "hovedtyper": converted,
                                        "count": 0,
                                    },
                                )
                                chain["count"] += n_rows
                        except Exception:  # noqa: BLE001, S110
                            pass  # Skip tracking if there's an issue

                    if len(converted) > 1:
                        assignment = multi_class_assignments.setdefault(
                            clean_original,
                            {
                                "original_code": nin_code_str,
                                "hovedtyper": converted,
                                "count": 0,
                            },
                        )
                        assignment["count"] += n_rows

                    conversion_by_value[value] = "|".join(converted) if len(converted) > 1 else converted[0]

                except Exception as e:  # noqa: BLE001 - reported as a conversion failure
                    try:
                        clean_original = nin_code_str.split()[0] if nin_code_str else str(value).strip().split()[0]
                    except Exception:  # noqa: BLE001
                        clean_original = str(value)
                    failure_by_value[value] = (clean_original, str(e))

            n_failure_rows = sum(int(row_counts[v]) for v in failure_by_value)

            if failure_by_value:
                # reason -> code -> affected row count
                failure_details: dict[str, dict[str, int]] = {}
                for value, (code, reason) in failure_by_value.items():
                    codes = failure_details.setdefault(reason, {})
                    codes[code] = codes.get(code, 0) + int(row_counts[value])

                if report:
                    report["nin_conversion"]["conversion_failures"] = n_failure_rows
                    report["nin_conversion"]["failure_details"] = failure_details
                    report["nin_conversion"]["multi_class_assignments"] = multi_class_assignments
                    report["nin_conversion"]["kle_expansion_chains"] = kle_expansion_chains

                logger.warning(f"{n_failure_rows} NiN codes could not be converted:")
                for reason, codes in failure_details.items():
                    logger.info(f"  {reason}: {sum(codes.values())} entries ({len(codes)} unique codes)")
                    for code in sorted(codes):
                        logger.info(f"    '{code}': {codes[code]} entries")
            else:
                if report:
                    report["nin_conversion"]["conversion_failures"] = 0
                    report["nin_conversion"]["failure_details"] = {}
                    report["nin_conversion"]["multi_class_assignments"] = multi_class_assignments
                    report["nin_conversion"]["kle_expansion_chains"] = kle_expansion_chains

            # Keep only rows with successful conversions and map in the results
            success_mask = values.isin(conversion_by_value.keys())
            if success_mask.any():
                result_gdf = result_gdf[success_mask].copy()
                result_gdf[col] = values[success_mask].map(conversion_by_value)
                logger.info(f"Filtered out {n_failure_rows} rows with unconvertible NiN codes")
            else:
                logger.warning("No successful NiN conversions found!")
                result_gdf = result_gdf.iloc[0:0]  # Empty dataframe

        return result_gdf

    def _standardize_crs(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Standardize coordinate reference system."""
        target_crs = self.output_schema.get("crs", {}).get("output_crs", "EPSG:25833")

        if gdf.crs is None:
            default_crs = self.output_schema.get("crs", {}).get("input_crs", "EPSG:25833")
            gdf = gdf.set_crs(default_crs)
            logger.warning(f"No CRS specified, assuming {default_crs}")

        if str(gdf.crs) != target_crs:
            gdf = gdf.to_crs(target_crs)
            logger.info(f"Converted CRS to {target_crs}")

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

        point_count = result_gdf.geometry.geom_type.eq("Point").sum()
        if point_count == 0:
            logger.info("No point geometries found, skipping buffer conversion")
            return result_gdf

        if result_gdf.crs is None or result_gdf.crs.is_geographic:
            logger.warning("Warning: Geographic CRS detected, buffering may not be accurate")

        before_count = point_count
        result_gdf.geometry = result_gdf.geometry.buffer(buffer_radius)
        after_count = result_gdf.geometry.geom_type.eq("Polygon").sum()

        logger.info(f"Converted {before_count} points to {after_count} polygons with {buffer_radius}m buffer")

        return result_gdf

    def _preprocess_nin_codes(self, gdf: gpd.GeoDataFrame, dataset_config: dict[str, Any]) -> gpd.GeoDataFrame:
        """Preprocess NiN codes to standard format."""
        result_gdf = gdf.copy()
        # code_preprocessing: nested under preprocessing, or top-level
        preprocessing_config = dataset_config.get("preprocessing", {}).get("code_preprocessing", {})
        if not preprocessing_config:
            preprocessing_config = dataset_config.get("code_preprocessing", {})

        if "nin3_hovedtype" not in result_gdf.columns:
            return result_gdf

        # Normalize comma separators to pipes (standard multi-class separator)
        has_commas = result_gdf["nin3_hovedtype"].str.contains(",", na=False)
        if has_commas.any():
            n_commas = int(has_commas.sum())
            result_gdf["nin3_hovedtype"] = result_gdf["nin3_hovedtype"].str.replace(",", "|", regex=False)
            logger.info(f"Normalized {n_commas} comma-separated codes to pipe notation")

        # Remove prefix from each individual code in pipe-separated entries
        remove_prefix = preprocessing_config.get("remove_prefix")
        if remove_prefix:
            logger.debug(f"Removing prefix '{remove_prefix}' before KLE conversion...")

            def _remove_prefix_each(code):
                if pd.isna(code):
                    return code
                parts = str(code).split("|")
                cleaned = [p.lstrip().removeprefix(remove_prefix) for p in parts]
                return "|".join(cleaned)

            result_gdf["nin3_hovedtype"] = result_gdf["nin3_hovedtype"].apply(_remove_prefix_each)

        # Convert KLE format if specified (do this AFTER prefix removal)
        if preprocessing_config.get("convert_kle_format", False):
            logger.debug("Starting KLE format conversion...")
            kle_mapping = _load_kle_to_grunntype_mapping()
            logger.debug(f"Loaded {len(kle_mapping)} mapping conversions")

            kle_expansions = {
                "single_to_multiple": 0,  # KLE codes that map to multiple grunntyper
                "different_hovedtyper": 0,  # Cases where multiple grunntyper have different NiN 3.0 hovedtyper
                "all_expansions": {},  # ALL unique expansion cases (KLE -> different hovedtyper)
            }

            failed_kle_mappings: dict[str, int] = {}

            def _convert_single_kle(code_str: str) -> str:
                """Convert a single KLE code (no pipes) to grunntype(s)."""
                if not any(f"-{p}-" in code_str for p in ("B", "C", "D", "E")):
                    return code_str

                grunntyper = kle_mapping.get(code_str)
                if grunntyper is None:
                    failed_kle_mappings[code_str] = failed_kle_mappings.get(code_str, 0) + 1
                    return code_str

                if isinstance(grunntyper, list) and len(grunntyper) > 1:
                    kle_expansions["single_to_multiple"] += 1

                    preview_nin3_hovedtyper = set()
                    for nin23_grunntype in grunntyper:
                        nin3_result = get_hovedtype_of_grunntype_or_kle(nin23_grunntype, "NiN2.3", "NiN3.0")
                        if nin3_result:
                            preview_nin3_hovedtyper.update(nin3_result)

                    if len(preview_nin3_hovedtyper) > 1:
                        kle_expansions["different_hovedtyper"] += 1

                        kle_expansions["all_expansions"][code_str] = {
                            "nin23_grunntyper": grunntyper,
                            "preview_nin3_hovedtyper": sorted(preview_nin3_hovedtyper),
                            "count": kle_expansions["all_expansions"].get(code_str, {}).get("count", 0) + 1,
                        }

                    return "|".join(grunntyper)

                elif isinstance(grunntyper, list) and grunntyper:
                    return grunntyper[0]
                elif isinstance(grunntyper, str):
                    return grunntyper

                return code_str

            def convert_kle_format(code):
                if pd.isna(code):
                    return code

                code_str = str(code)

                if "|" in code_str:
                    parts = [_convert_single_kle(p.strip()) for p in code_str.split("|")]
                    return "|".join(parts)

                return _convert_single_kle(code_str)

            sample_codes = result_gdf["nin3_hovedtype"].dropna().head(10).tolist()
            logger.debug(f"Sample codes before KLE conversion: {sample_codes}")

            result_gdf["nin3_hovedtype"] = result_gdf["nin3_hovedtype"].apply(convert_kle_format)

            sample_codes_after = result_gdf["nin3_hovedtype"].dropna().head(10).tolist()
            logger.debug(f"Sample codes after KLE conversion: {sample_codes_after}")

            if kle_expansions["single_to_multiple"] > 0:
                logger.info("KLE Expansion Analysis:")
                logger.info(
                    f"  Kartleggingsenheter mapping to multiple grunntyper: {kle_expansions['single_to_multiple']}"
                )
                logger.info(
                    f"  Cases leading to different NiN 3.0 hovedtyper: {kle_expansions['different_hovedtyper']}"
                )
                logger.info(f"  Unique expansion patterns: {len(kle_expansions['all_expansions'])}")

                if kle_expansions["all_expansions"]:
                    logger.info("  First 5 expansion patterns:")
                    for i, (kle_code, expansion_data) in enumerate(list(kle_expansions["all_expansions"].items())[:5]):
                        logger.info(
                            f"    {kle_code} → {expansion_data['nin23_grunntyper']} → {expansion_data['preview_nin3_hovedtyper']} (count: {expansion_data['count']})"
                        )

            # Store KLE expansion data in result for report
            result_gdf.attrs["kle_expansions"] = kle_expansions
            result_gdf.attrs["failed_kle_mappings"] = failed_kle_mappings

        logger.info(f"Code preprocessing completed: {len(result_gdf)} records")
        return result_gdf

    def _apply_spatial_deduplication(
        self,
        gdf: gpd.GeoDataFrame,
        dataset_config: dict[str, Any],
        report: dict[str, Any] | None = None,
    ) -> gpd.GeoDataFrame:
        """Remove byte-identical duplicate geometries.

        `conflict_policy` decides what a duplicate registration means:

        - "keep_ranked": duplicates are competing claims — sort by `sort_by`
          (`ascending`) and keep the winner, even when the codes disagree.
        - "keep_distinct": different codes on the same geometry are distinct
          observations (mosaic registrations) and all survive; only rows
          agreeing on every recorded code are duplicates — those sort by
          `sort_by` and keep the winner.
        - "drop_conflicts": agreement decides — keep one row when every
          recorded code matches, drop the whole group when they conflict.
          Conflicts are logged and listed in the report.
        - "drop_all": duplication itself is suspect — drop every duplicated
          geometry, even when the codes agree.

        Codes are compared on `original_nin_codes`, i.e. every recorded code,
        so a subtype disagreement counts as a conflict even when the
        hovedtype matches. Spelling alone (case, padding, the NiN 3 'NA-'
        prefix) is not a disagreement: 'VB01' and 'NA-VB01' agree.

        Before any policy applies, a registration from a `requires_review`
        batch yields to a trusted registration of the same geometry: a curated
        redelivery supersedes the unverified original instead of competing
        with it (where the two would otherwise cancel out as a conflict).
        """
        spatial_config = dataset_config.get("preprocessing", {}).get("spatial_deduplication", {}) or dataset_config.get(
            "spatial_deduplication", {}
        )
        policy = spatial_config.get("conflict_policy")
        valid_policies = ("keep_ranked", "keep_distinct", "drop_conflicts", "drop_all")
        if policy not in valid_policies:
            raise ValueError(
                f"spatial_deduplication requires conflict_policy, one of {valid_policies} (got {policy!r})"
            )

        result_gdf = gdf.copy()
        rows_before = len(result_gdf)
        geom_wkt = result_gdf.geometry.to_wkt(rounding_precision=-1)

        if REQUIRES_REVIEW_COLUMN in result_gdf.columns:
            unverified = result_gdf[REQUIRES_REVIEW_COLUMN].fillna(False).astype(bool)
            superseded = unverified & geom_wkt.isin(geom_wkt[~unverified])
            if superseded.any():
                logger.info(
                    f"{int(superseded.sum()):,} registrations awaiting review are "
                    "superseded by a trusted registration of the same geometry"
                )
                result_gdf = result_gdf[~superseded]
                geom_wkt = geom_wkt[~superseded]

        if policy in ("keep_ranked", "keep_distinct"):
            subset = ["_geom_wkt"]
            if policy == "keep_distinct":
                result_gdf["_codes_key"] = result_gdf["original_nin_codes"].map(_code_comparison_key)
                subset.append("_codes_key")
            sort_by = spatial_config.get("sort_by", [])
            ascending = spatial_config.get("ascending", True)
            available_sort_cols = [c for c in sort_by if c in result_gdf.columns]
            result_gdf["_geom_wkt"] = geom_wkt
            if available_sort_cols:
                result_gdf = result_gdf.sort_values(available_sort_cols, ascending=ascending)
            result_gdf = result_gdf.drop_duplicates(subset=subset, keep="first").drop(
                columns=["_geom_wkt", "_codes_key"], errors="ignore"
            )

        elif policy == "drop_all":
            result_gdf = result_gdf[~geom_wkt.duplicated(keep=False)]

        else:  # "drop_conflicts"
            dupe_mask = geom_wkt.duplicated(keep=False)
            drop_indices = []
            conflicts = []
            for _, group in result_gdf[dupe_mask].groupby(geom_wkt[dupe_mask]):
                codes = group["original_nin_codes"].dropna().unique()
                if group["original_nin_codes"].dropna().map(_code_comparison_key).nunique() > 1:
                    # Conflicting registrations: drop the whole group
                    drop_indices.extend(group.index)
                    ids = group["polygon_id"].tolist() if "polygon_id" in group.columns else group.index.tolist()
                    conflicts.append({"ids": ids, "codes": codes.tolist(), "rows": len(group)})
                    logger.warning(
                        f"Conflicting codes {codes.tolist()} at same geometry (IDs: {ids}) — dropping {len(group)} rows"
                    )
                else:
                    # Redundant registrations: keep the first
                    drop_indices.extend(group.index[1:])
            result_gdf = result_gdf.drop(index=drop_indices)
            if report is not None and conflicts:
                report["geometry_conflicts"] = conflicts

        logger.info(
            f"Spatial deduplication ({policy}): {rows_before} -> "
            f"{len(result_gdf)} rows ({rows_before - len(result_gdf)} removed)"
        )
        return result_gdf  # type: ignore[return-value]

    def _validate_and_fix_nin_codes(
        self, gdf: gpd.GeoDataFrame, config: dict[str, Any], report: dict | None = None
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

        if "nin3_hovedtype" not in result_gdf.columns:
            return result_gdf, {}

        logger.debug("Validating and fixing NiN codes against hierarchy...")

        code_aliases = config.get("code_aliases", {})
        accepted_extra_codes = config.get("accepted_extra_codes", [])

        validator = NiNCodeValidator(
            code_aliases=code_aliases,
            accepted_extra_codes=accepted_extra_codes,
        )

        fixed_series, validation_report = validator.validate_and_fix_series(
            result_gdf["nin3_hovedtype"],
            fix=True,
        )

        result_gdf["nin3_hovedtype"] = fixed_series

        validator.log_validation_report(validation_report)

        # Remove rows with unfixable codes
        if validation_report["unfixable_count"] > 0:
            valid_mask = result_gdf["nin3_hovedtype"].apply(lambda x: validator.is_valid_code(x))
            before_count = len(result_gdf)
            result_gdf = result_gdf[valid_mask].copy()
            after_count = len(result_gdf)
            removed_count = before_count - after_count

            if removed_count > 0:
                logger.warning(f"\n Removed {removed_count} rows with unfixable NiN codes")

        if report:
            report["nin_code_validation"] = validation_report

        return result_gdf, validation_report

    def _fix_invalid_geometries(self, gdf: gpd.GeoDataFrame, report: dict | None = None) -> gpd.GeoDataFrame:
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

        invalid_mask = ~result_gdf.geometry.is_valid
        invalid_count = int(invalid_mask.sum())

        if invalid_count == 0:
            logger.info("All geometries are valid, no fixing needed")
            if report:
                report["geometry_fixing"]["performed"] = True
                report["geometry_fixing"]["invalid_count"] = 0
                report["geometry_fixing"]["fixed_count"] = 0
                report["geometry_fixing"]["failed_to_fix"] = 0
            return result_gdf

        logger.warning(f" Found {invalid_count} invalid geometries, attempting to fix...")

        def _try_fix(geom):
            if geom is None:
                return None
            try:
                return make_valid(geom)
            except Exception as e:  # noqa: BLE001 - the geometry stays invalid and is removed below
                logger.warning(f"  Warning: Could not fix geometry: {e}")
                return geom  # left invalid; removed below

        result_gdf.loc[invalid_mask, "geometry"] = result_gdf.loc[invalid_mask, "geometry"].apply(_try_fix)

        failed_to_fix = int((~result_gdf.geometry.is_valid).sum())
        fixed_count = invalid_count - failed_to_fix
        if failed_to_fix > 0:
            logger.warning(f" Removing {failed_to_fix} geometries that could not be fixed")
            result_gdf = result_gdf[result_gdf.geometry.is_valid].copy()

        logger.info(f"Fixed {fixed_count} invalid geometries")

        if report:
            report["geometry_fixing"]["performed"] = True
            report["geometry_fixing"]["invalid_count"] = invalid_count
            report["geometry_fixing"]["fixed_count"] = fixed_count
            report["geometry_fixing"]["failed_to_fix"] = failed_to_fix

        return result_gdf

    def _add_nin_name_column(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Add a `_name` column for each populated NiN level column.

        Args:
            gdf: GeoDataFrame with nin3_hovedtype (and optionally nin3_kle /
                nin3_grunntype) columns

        Returns:
            GeoDataFrame with added nin3_*_name columns
        """
        result_gdf = gdf.copy()

        def get_name_for_code(code):
            """Helper to extract name from nin_code."""
            if pd.isna(code) or not code:
                return None

            if "|" in str(code):
                codes = [c.strip() for c in str(code).split("|")]
                names = []
                for c in codes:
                    name_info = get_long_name_from_nin_code(c)
                    if name_info:
                        names.append(name_info[0])  # Extract just the name
                return " | ".join(names) if names else None

            name_info = get_long_name_from_nin_code(str(code))
            if name_info:
                return name_info[0]  # Extract just the name
            return None

        for level in ("nin3_hovedtype", "nin3_kle", "nin3_grunntype"):
            name_column = f"{level}_name"
            if level not in result_gdf.columns:
                result_gdf[name_column] = None
                continue
            result_gdf[name_column] = result_gdf[level].apply(get_name_for_code)
            logger.info(f"Added {name_column}: {result_gdf[name_column].notna().sum():,} names populated")

        return result_gdf

    def _merge_classes(
        self, gdf: gpd.GeoDataFrame, config: dict[str, Any], report: dict | None = None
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

        merge_config = config.get("postprocessing", {}).get("merge_classes", [])
        if not merge_config:
            return result_gdf

        if "nin3_hovedtype" not in result_gdf.columns:
            logger.warning("Warning: No 'nin3_hovedtype' column found, skipping class merging")
            return result_gdf

        logger.debug(f"\nMerging {len(merge_config)} class groups...")

        merge_operations = {}
        total_merged = 0

        for merge_group in merge_config:
            if not isinstance(merge_group, list) or len(merge_group) < 2:
                logger.warning(f"   Skipping invalid merge group: {merge_group} (must be list with ≥2 codes)")
                continue

            # Sort codes alphabetically for consistency
            source_codes = sorted([str(code).strip() for code in merge_group])
            merged_label = "|".join(source_codes)

            merge_stats = {}

            for source_code in source_codes:
                mask = result_gdf["nin3_hovedtype"] == source_code
                count = mask.sum()

                if count > 0:
                    result_gdf.loc[mask, "nin3_hovedtype"] = merged_label
                    merge_stats[source_code] = count
                    total_merged += count

            if merge_stats:
                merge_operations[merged_label] = merge_stats
                total_count = sum(merge_stats.values())
                logger.info(f"  Merged {len(source_codes)} classes → {merged_label} ({total_count} rows)")
                for source_code, count in merge_stats.items():
                    logger.info(f"    - {source_code}: {count} rows")
            else:
                logger.info(f"  No occurrences found for merge group: {source_codes}")

        if "nin3_hovedtype_name" in result_gdf.columns:
            result_gdf = self._add_nin_name_column(result_gdf)
            logger.info("  Updated nin_name column for merged classes")

        if report is not None:
            report["class_merging"] = {
                "performed": True,
                "merge_operations": merge_operations,
                "total_merged": total_merged,
                "merge_groups_count": len(merge_config),
            }

        logger.info(f"Class merging complete: {total_merged} rows affected\n")

        return result_gdf
