"""Create an ML-ready label dataset from the combined NiN dataset (the
`nin ml-dataset` step).

A recipe YAML subsets the combined dataset by source dataset and batch,
encodes the labels its ``target`` block names (hovedtype one-hot or LM ordinal
levels), resolves overlapping polygons by dataset priority, and writes the
labels with a provenance-enriched recipe copy and a JSON target report next to
them.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click
import geopandas as gpd
import pandas as pd
import yaml
from loguru import logger

from naturkart.nin import spatial_processing
from naturkart.nin.file_utils import gdal_metadata_entries, load_geodataframe, save_geodataframe
from naturkart.nin.label_encoding import (
    GEOMETRY_RANK_COLUMN,
    encode_hovedtype_onehot,
    encode_lm_ordinal,
    lm_companion_columns,
    lm_level_column,
    lm_level_metadata,
)
from naturkart.nin.review import KEPT_BY_REVIEW_COLUMN
from naturkart.nin.utils import config_hash, git_commit_hash, parse_survey_dates

TARGET_ENCODERS = {"hovedtype_onehot": encode_hovedtype_onehot, "lm_ordinal": encode_lm_ordinal}


def assign_priority_ranks(
    gdf: gpd.GeoDataFrame, recipe: dict[str, Any]
) -> tuple[gpd.GeoDataFrame, dict[str, int], pd.Series | None]:
    """Rank every row by the recipe's ``dataset_priority`` (and
    ``batch_priority``), as overlap resolution and the per-geometry hygiene of
    the one-hot target use it: ``source_dataset_id`` (lower = more trusted)
    and ``source_batch_rank`` columns. Polygons an expert review kept move up
    to the ``kept_by_review`` entry unless their dataset ranks higher.

    Returns the frame, the dataset ranks and the promoted-row mask (None
    without a ``kept_by_review`` entry)."""
    promoted = None
    dataset_priority = recipe.get("dataset_priority") or []
    kept_rank = dataset_priority.index(KEPT_BY_REVIEW_COLUMN) if KEPT_BY_REVIEW_COLUMN in dataset_priority else None
    if kept_rank is not None and KEPT_BY_REVIEW_COLUMN not in gdf.columns:
        raise click.ClickException(
            f"dataset_priority ranks '{KEPT_BY_REVIEW_COLUMN}', but the source "
            "has no such column: re-combine with the current code"
        )
    dataset_priority = [d for d in dataset_priority if d != KEPT_BY_REVIEW_COLUMN]
    present = set(gdf["dataset_id"].unique())
    unranked = sorted(present - set(dataset_priority))
    if unranked:
        raise click.ClickException(f"dataset_priority does not rank these dataset_ids present in the data: {unranked}")
    unknown = [d for d in dataset_priority if d not in present]
    if unknown:
        logger.warning(f"dataset_priority names unknown dataset_ids: {unknown}")
    # Ranks keep the list's positions (kept_by_review takes one too)
    full = recipe["dataset_priority"]
    rank = {did: full.index(did) for did in dataset_priority}
    gdf["source_dataset_id"] = gdf["dataset_id"].map(rank)
    if batch_priority := recipe.get("batch_priority"):
        gdf["source_batch_rank"] = _batch_ranks(gdf, batch_priority)
    if kept_rank is not None:
        promoted = gdf[KEPT_BY_REVIEW_COLUMN].fillna(False).astype(bool) & (gdf["source_dataset_id"] > kept_rank)
        # among promoted polygons the dataset order decides
        gdf.loc[promoted, "source_batch_rank"] = gdf.loc[promoted, "source_dataset_id"]
        gdf["source_batch_rank"] = gdf["source_batch_rank"].fillna(0)
        gdf.loc[promoted, "source_dataset_id"] = kept_rank
    return gdf, rank, promoted


def rank_and_resolve_overlaps(
    gdf: gpd.GeoDataFrame,
    recipe: dict[str, Any],
    class_cols: list[str],
    verbose: bool = False,
    report: dict[str, Any] | None = None,
) -> gpd.GeoDataFrame:
    """Overlap resolution exactly as the recipe specifies it. With the
    dataset_priority strategy the recipe's list ranks the datasets; the
    resolver keeps the polygon from the lower-ranked (= more trusted) dataset.

    A ``kept_by_review`` entry in the list ranks every polygon an expert
    review kept (or relabelled) at that position, unless its own dataset
    ranks higher; promoted polygons that disagree fall back to their
    datasets' order. Such polygons also never lose as the older survey of a
    nature change - the review confirmed them on recent imagery."""
    strategy = recipe.get("overlap_strategy", "dataset_priority")
    promoted = None
    if strategy == "dataset_priority":
        gdf, rank, promoted = assign_priority_ranks(gdf, recipe)

    gdf = spatial_processing.resolve_overlaps(
        gdf,
        strategy=strategy,
        verbose=verbose,
        label_cols=class_cols,
        conflict_policy=recipe.get("overlap_conflict_policy", "drop_area"),
        conflict_change_years=recipe.get("conflict_change_years", 5.0),
        report=report,
        change_exempt_col=KEPT_BY_REVIEW_COLUMN if promoted is not None else None,
    )
    if promoted is not None and report is not None:
        # A ranking win only the promotion explains is a review win
        for record in report.get("overlap_log", []):
            if (
                record["reason"] == "ranking"
                and pd.notna(won_kept := record.get("winner_kept_by_review"))
                and bool(won_kept)
                and rank[record["winner_dataset_id"]] > rank[record["loser_dataset_id"]]
            ):
                record["reason"] = KEPT_BY_REVIEW_COLUMN
        report["overlap_conflicts"]["n_won_by_review"] = sum(
            r["reason"] == KEPT_BY_REVIEW_COLUMN for r in report.get("overlap_log", [])
        )
    return gdf.drop(columns=["source_dataset_id", "source_batch_rank"], errors="ignore")


def _batch_ranks(gdf: gpd.GeoDataFrame, batch_priority: dict[str, list[str]]) -> pd.Series:
    """Rank of each row's source_batch within its dataset, from the recipe's
    ``batch_priority`` ({dataset_id: [batch, ...]}, most trusted first).
    Batches a dataset's list leaves out rank after the listed ones."""
    ranks = pd.Series(0, index=gdf.index, dtype="int64")
    for dataset_id, batches in batch_priority.items():
        rows = gdf["dataset_id"] == dataset_id
        present = set(gdf.loc[rows, "source_batch"])
        if unknown := [b for b in batches if b not in present]:
            logger.warning(f"batch_priority names batches not in {dataset_id}: {unknown}")
        rank = {b: i for i, b in enumerate(batches)}
        ranks[rows] = gdf.loc[rows, "source_batch"].map(rank).fillna(len(batches))
    return ranks


def _lm_field_descriptions(levels: dict[str, Any], columns: set[str]) -> dict[str, dict[str, str]]:
    """Field names and comments (shown by QGIS) that spell out the trinn of
    each LM level column, from :func:`lm_level_metadata`."""
    descriptions: dict[str, dict[str, str]] = {}
    for variabel, spec in levels.items():
        if variabel not in columns:
            continue
        mapping = " ".join(f"{level}={','.join(trinn)}" for level, trinn in spec["levels"].items())
        descriptions[variabel] = {
            "alternative_name": f"{variabel} ({mapping})",
            "comment": f"Ordinal level; trinn lumping: {mapping}",
        }
        for level, trinn in spec["levels"].items():
            if (column := lm_level_column(variabel, level)) in columns:
                descriptions[column] = {
                    "alternative_name": f"{variabel} L{level} ({','.join(trinn)})",
                    "comment": f"One-hot indicator for {variabel} ordinal level {level} (trinn {','.join(trinn)})",
                }
    return descriptions


def _apply_membership_filter(
    gdf: gpd.GeoDataFrame,
    column: str,
    include: list[str] | None,
    exclude: list[str] | None,
    label: str,
) -> gpd.GeoDataFrame:
    """Subset rows by an include or exclude list of `column` values.

    A name the data does not contain is an error: a stale exclude list would
    silently readmit the rows the recipe meant to hold out.
    """
    if include and exclude:
        raise click.ClickException(f"cannot specify both include_{label} and exclude_{label}")
    if not include and not exclude:
        return gdf

    available = set(gdf[column].dropna().unique())
    requested = list(include or exclude)
    unknown = sorted(set(requested) - available)
    if unknown:
        raise click.ClickException(
            f"{label} named in the recipe are absent from the source data: {unknown}; available {label}: "
            f"{sorted(available)}"
        )

    n_before = len(gdf)
    if include:
        gdf = gdf[gdf[column].isin(include)].copy()
        verb = "include"
    else:
        gdf = gdf[~gdf[column].isin(exclude)].copy()
        verb = "exclude"
    logger.info(f"Filtered by {verb}_{label}: {n_before:,} -> {len(gdf):,} rows")
    for value in requested:
        count = int((gdf[column] == value).sum())
        marker = "+" if include else "-"
        logger.info(f"  {marker} {value}: {count:,}")
    return gdf


def create_ml_dataset(
    config_path: Path,
    dry_run: bool = False,
    verbose: bool = False,
    override_source: Path | None = None,
    override_output_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Build an ML dataset from a recipe YAML.

    Writes ``<output_dir>/<name>_<version>.parquet`` with the enriched recipe
    copy (``.yaml``), the target report (``_target_report.json``) and, when
    overlaps were resolved, one row per disagreeing overlap
    (``_overlap_log.csv``). Returns a summary dict of the written artifacts
    (None on dry runs). Overrides are applied to the loaded recipe before
    anything else, so the enriched recipe copy and its hash record what was
    actually used.
    """
    with open(config_path, encoding="utf-8") as f:
        recipe = yaml.safe_load(f)

    if override_source is not None:
        recipe["source"] = str(override_source)
    if override_output_dir is not None:
        recipe["output_dir"] = str(override_output_dir)

    missing = [f for f in ("name", "version", "source") if f not in recipe]
    if missing:
        raise click.ClickException(f"Recipe {config_path} misses required fields: {missing}")

    name = recipe["name"]
    version = recipe["version"]
    description = recipe.get("description", "")
    source_path = Path(recipe["source"])
    output_dir = Path(recipe.get("output_dir", "outputs/nin/ml_datasets"))
    target: dict[str, Any] = recipe.get("target") or {}
    target_type = target.get("type")
    if target_type not in TARGET_ENCODERS:
        raise click.ClickException(
            f"recipe must declare a supported target, e.g. 'target: {{type: hovedtype_onehot}}' "
            f"(got: {target_type!r}, supported: {sorted(TARGET_ENCODERS)})"
        )
    include_datasets: list[str] | None = recipe.get("include_datasets")
    exclude_datasets: list[str] | None = recipe.get("exclude_datasets")
    include_batches: list[str] | None = recipe.get("include_batches")
    exclude_batches: list[str] | None = recipe.get("exclude_batches")
    include_nin_types: list[str] | None = recipe.get("include_nin_types")
    exclude_nin_types: list[str] | None = recipe.get("exclude_nin_types")
    drop_empty_classes: bool = recipe.get("drop_empty_classes", True)
    resolve_overlaps: bool = recipe.get("resolve_overlaps", True)
    overlap_strategy: str = recipe.get("overlap_strategy", "dataset_priority")
    dataset_priority: list[str] | None = recipe.get("dataset_priority")
    if recipe.get("dissolve_adjacent", False):
        raise click.ClickException("dissolve_adjacent is not supported by this package; set it to false")

    if resolve_overlaps and overlap_strategy == "dataset_priority" and not dataset_priority:
        raise click.ClickException(
            "overlap resolution (on by default) with strategy 'dataset_priority' requires a "
            "'dataset_priority' list of dataset_ids (highest priority first) to decide which dataset "
            "wins overlapping polygons. Add the list, choose another overlap_strategy, or set "
            "'resolve_overlaps: false'."
        )

    output_path = output_dir / f"{name}_{version}.parquet"

    logger.info(f"ML dataset recipe: {name} ({version})")
    if description:
        logger.info(f"  {description}")
    logger.info(f"  Source: {source_path}")
    logger.info(f"  Output: {output_path}")

    gdf = load_geodataframe(source_path)
    source_total_rows = len(gdf)
    logger.info(f"Loaded combined dataset: {source_total_rows:,} rows")
    for did in sorted(gdf["dataset_id"].unique()):
        logger.info(f"  {did}: {int((gdf['dataset_id'] == did).sum()):,} rows")

    # --- Filter by dataset_id, then by source_batch ---
    gdf = _apply_membership_filter(gdf, "dataset_id", include_datasets, exclude_datasets, "datasets")
    gdf = _apply_membership_filter(gdf, "source_batch", include_batches, exclude_batches, "batches")

    target_report: dict[str, Any] = {}

    # --- Filter out observations older than min_survey_date ---
    # Rows with a known date before the cutoff are dropped; rows without a
    # date pass.
    min_survey_date = recipe.get("min_survey_date")
    if min_survey_date is not None:
        cutoff = pd.to_datetime(str(min_survey_date), utc=True)
        dates = parse_survey_dates(gdf["survey_date"])
        too_old = dates.notna() & (dates < cutoff)
        n_before = len(gdf)
        gdf = gdf[~too_old].copy()
        logger.info(
            f"Filtered by min_survey_date {cutoff.date()}: {n_before:,} -> {len(gdf):,} rows (rows without a date pass)"
        )

    # --- Encode labels per the recipe's target ---
    # The one-hot target resolves rows sharing one geometry by the same
    # ranking as overlap resolution, not by their order in the file
    is_lm = target_type == "lm_ordinal"
    if not is_lm and resolve_overlaps and overlap_strategy == "dataset_priority":
        ranked, _, _ = assign_priority_ranks(gdf.copy(), recipe)
        batch_rank = ranked.get("source_batch_rank", pd.Series(0, index=ranked.index))
        gdf[GEOMETRY_RANK_COLUMN] = ranked["source_dataset_id"] * 1000 + batch_rank
    n_before = len(gdf)
    gdf, class_cols = TARGET_ENCODERS[target_type](gdf, target, target_report)
    logger.info(f"Target '{target_type}': {len(class_cols)} label columns, {n_before:,} -> {len(gdf):,} rows")

    def with_companions(cols: list[str]) -> list[str]:
        """An LM label column with its _source and _L<n> columns."""
        if not is_lm:
            return cols
        return cols + [c for col in cols for c in lm_companion_columns(col, target) if c in gdf.columns]

    # --- Filter class columns by NiN type ---
    if include_nin_types and exclude_nin_types:
        raise click.ClickException("cannot specify both include_nin_types and exclude_nin_types")
    if include_nin_types or exclude_nin_types:
        if include_nin_types:
            drop = [c for c in class_cols if c not in include_nin_types]
        else:
            drop = [c for c in class_cols if c in exclude_nin_types]
        if drop:
            gdf = gdf.drop(columns=with_companions(drop))
            logger.info(f"Dropped {len(drop)} NiN type columns: {drop}")
        class_cols = [c for c in class_cols if c not in drop]

    # --- Drop empty class columns ---
    if drop_empty_classes and class_cols:
        nonempty_mask = gdf[class_cols].notna().any() if is_lm else (gdf[class_cols] != 0).any()
        empty_cols = nonempty_mask[~nonempty_mask].index.tolist()
        if empty_cols:
            gdf = gdf.drop(columns=with_companions(empty_cols))
            class_cols = [c for c in class_cols if c not in empty_cols]
            logger.info(f"Dropped {len(empty_cols)} empty class columns: {empty_cols}")

    # --- Overlap resolution ---
    if resolve_overlaps:
        n_before = len(gdf)
        gdf = rank_and_resolve_overlaps(gdf, recipe, class_cols, verbose=verbose, report=target_report)
        logger.info(f"Overlap resolution ({overlap_strategy}): {n_before:,} -> {len(gdf):,} rows")

    # --- Summary ---
    logger.info(f"ML dataset {name} {version}: {len(gdf):,} rows, {len(class_cols)} classes")
    for col in sorted(class_cols):
        if is_lm:
            counts = ", ".join(f"L{int(lv)}: {n:,}" for lv, n in gdf[col].value_counts().sort_index().items())
            logger.info(f"  {col}: {counts} (NaN: {int(gdf[col].isna().sum()):,})")
        else:
            logger.info(f"  {col}: {int((gdf[col] == 1).sum()):,} positive")
    for did, count in gdf["dataset_id"].value_counts().items():
        logger.info(f"  source {did}: {count:,} ({count / len(gdf) * 100:.1f}%)")

    if dry_run:
        logger.info("Dry run: no files written")
        return None

    # --- Overlap analysis on the final rows ---
    # After resolve_overlaps this should be (near) zero; otherwise it
    # quantifies how much exported area carries more than one label.
    overlap = spatial_processing.overlap_summary(gdf, class_cols)
    target_report["overlap_analysis"] = overlap
    logger.info(
        f"Overlap analysis: {overlap['n_overlap_pairs']:,} overlapping pairs, "
        f"{overlap['overlap_area_km2']} km² ({overlap['n_label_disagree_pairs']:,} pairs with differing labels)"
    )

    # --- Save ---
    # The target type and the meaning of LM levels travel inside the file
    # (plain keys for programmatic readers, GDAL's own conventions so QGIS
    # surfaces them too).
    file_metadata = {"nin_target_type": target_type}
    field_descriptions: dict[str, dict[str, str]] = {}
    if is_lm:
        levels = lm_level_metadata(target)
        file_metadata["nin_lm_levels"] = json.dumps(levels, ensure_ascii=False)
        field_descriptions = _lm_field_descriptions(levels, set(gdf.columns))
    file_metadata.update(gdal_metadata_entries(dict(file_metadata), field_descriptions))
    output_dir.mkdir(parents=True, exist_ok=True)
    save_geodataframe(gdf, output_path, file_metadata=file_metadata)

    # Target report: ambiguity/conflict/drop details from the encoder, and
    # one row per disagreeing overlap: which polygon lost to which, and why
    stem = f"{name}_{version}"
    report_path = output_dir / f"{stem}_target_report.json"
    overlap_log = target_report.pop("overlap_log", None)
    overlap_log_path = None
    if overlap_log is not None:
        overlap_log_path = output_dir / f"{stem}_overlap_log.csv"
        pd.DataFrame(overlap_log).to_csv(overlap_log_path, index=False)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {"name": name, "version": version, "target": target, **target_report}, f, indent=2, ensure_ascii=False
        )

    # Enriched recipe copy alongside the output, for reproducibility
    recipe_copy_path = output_dir / f"{stem}.yaml"
    enriched_recipe = dict(recipe)
    enriched_recipe["provenance"] = {
        "created_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "recipe_hash": config_hash(recipe),
        "git_commit": git_commit_hash(),
        "source_rows": source_total_rows,
        "output_rows": len(gdf),
        "output_classes": len(class_cols),
        "label_columns": sorted(class_cols),
    }
    with open(recipe_copy_path, "w", encoding="utf-8") as f:
        yaml.dump(enriched_recipe, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

    logger.info(f"Output: {output_path}")
    logger.info(f"Recipe: {recipe_copy_path}")
    logger.info(f"Report: {report_path}")
    if overlap_log_path is not None:
        logger.info(f"        {overlap_log_path} ({len(overlap_log):,} overlaps)")

    return {
        "name": name,
        "version": version,
        "recipe_hash": enriched_recipe["provenance"]["recipe_hash"],
        "output_path": output_path,
        "recipe_copy_path": recipe_copy_path,
        "report_path": report_path,
        "overlap_log_path": overlap_log_path,
        "rows": len(gdf),
        "n_label_columns": len(class_cols),
    }
