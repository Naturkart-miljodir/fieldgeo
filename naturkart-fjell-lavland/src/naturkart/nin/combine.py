"""Combine harmonized datasets into one dataset (the `nin combine` step)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from loguru import logger

from naturkart.nin.file_utils import load_geodataframe, save_geodataframe
from naturkart.nin.review import apply_review_verdicts


def combine_datasets(harmonized_dir: Path, output_path: Path, reviews_dir: Path | None = None) -> gpd.GeoDataFrame:
    """Concatenate every harmonized ``*.parquet`` under ``harmonized_dir``.

    Files are read in sorted path order. Expert review verdicts in
    ``reviews_dir`` are applied (see :mod:`naturkart.nin.review`);
    without them only batches flagged ``requires_review`` are left out.
    Independent registrations that disagree on one geometry are written to
    ``<output stem>_registration_conflicts.json`` for QC; they stay in the
    data.
    """
    parquet_files = sorted(harmonized_dir.rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {harmonized_dir}")

    logger.info(f"Combining {len(parquet_files)} harmonized datasets:")
    gdfs = []
    for f in parquet_files:
        gdf = load_geodataframe(f)
        logger.info(f"  {f.relative_to(harmonized_dir)}: {len(gdf):,} rows")
        gdfs.append(gdf)

    combined = pd.concat(gdfs, ignore_index=True)
    if "geometry" in combined.columns:
        combined = gpd.GeoDataFrame(combined, geometry="geometry")

    combined, review_summary = apply_review_verdicts(combined, reviews_dir)
    if not review_summary.empty:
        logger.info(f"Review effect per batch:\n{review_summary.to_string()}")

    # QC: independent registrations disagreeing on hovedtype where coverage
    # shares cannot explain the disagreement (likely double mappings)
    conflicts = find_registration_conflicts(combined)
    if conflicts:
        conflict_path = output_path.with_name(f"{output_path.stem}_registration_conflicts.json")
        conflict_path.parent.mkdir(parents=True, exist_ok=True)
        with open(conflict_path, "w", encoding="utf-8") as f:
            json.dump(conflicts, f, indent=2, ensure_ascii=False)
        logger.warning(
            f"{len(conflicts)} geometries carry conflicting independent "
            f"registrations (likely double mappings) — details: {conflict_path}"
        )

    save_geodataframe(combined, output_path)
    return combined


def find_registration_conflicts(gdf: gpd.GeoDataFrame, coverage_tolerance: float = 5.0) -> list[dict[str, Any]]:
    """Same-geometry hovedtype disagreements that coverage cannot explain.

    A geometry registered with several hovedtyper is legitimate when it is one
    mosaic registration (rows share a registration_id) or when every row
    records a coverage share and the shares stay within ~100%. What remains —
    independent registrations claiming different types without shares, or
    shares overclaiming the polygon — is a likely double mapping worth QC.
    """
    required = {"geometry_hash", "registration_id", "nin3_hovedtype"}
    if not required <= set(gdf.columns):
        logger.warning(f"Cannot check registration conflicts: missing {sorted(required - set(gdf.columns))}")
        return []

    positives = gdf[gdf["nin3_hovedtype"].notna()]
    if "nin_coverage_pct" not in positives.columns:
        positives = positives.assign(nin_coverage_pct=float("nan"))

    stats = positives.groupby("geometry_hash").agg(
        n_types=("nin3_hovedtype", "nunique"),
        n_registrations=("registration_id", "nunique"),
        n_missing_coverage=("nin_coverage_pct", lambda s: int(s.isna().sum())),
        coverage_sum=("nin_coverage_pct", "sum"),
    )
    suspects = stats[
        (stats["n_types"] > 1)
        & (stats["n_registrations"] > 1)
        & ((stats["n_missing_coverage"] > 0) | (stats["coverage_sum"] > 100 + coverage_tolerance))
    ]

    conflicts = []
    flagged = positives[positives["geometry_hash"].isin(suspects.index)]
    if "survey_date" not in flagged.columns:
        flagged = flagged.assign(survey_date=None)
    for geometry_hash, rows in flagged.groupby("geometry_hash"):
        conflicts.append(
            {
                "geometry_hash": geometry_hash,
                "datasets": sorted(rows["dataset_id"].unique()),
                "polygon_ids": rows["polygon_id"].tolist(),
                "hovedtyper": rows["nin3_hovedtype"].tolist(),
                "coverages_pct": [None if pd.isna(v) else float(v) for v in rows["nin_coverage_pct"]],
                "survey_dates": [None if pd.isna(v) else str(v) for v in rows["survey_date"]],
            }
        )
    return conflicts
