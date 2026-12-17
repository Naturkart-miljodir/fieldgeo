"""Resolution of a dataset's raw inputs into per-delivery sources.

A dataset is often delivered as several files (a fieldwork season, a redraw
from an existing map product, a separate campaign). Each file is resolved to a
`RawSource` carrying a batch key and, where the registrations are not direct
observations, what they were produced from.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from loguru import logger

from naturkart.nin.file_utils import load_geodataframe

SOURCE_BATCH_COLUMN = "source_batch"
DERIVED_FROM_COLUMN = "derived_from"
BATCH_NIN_CODE_COLUMN = "batch_nin_code"
REQUIRES_REVIEW_COLUMN = "requires_review"
EXPERT_VERIFIED_COLUMN = "expert_verified"
# Per-row provenance of `corrections`, appended to original_origin at harmonization
CORRECTION_COLUMN = "source_correction"

# Config keys that may hold raw inputs, in resolution order.
_LIST_KEYS = ("raw_dataset_paths", "input_files")
_SINGLE_KEY = "raw_dataset_path"


@dataclass(frozen=True)
class RawSource:
    """One raw input file and the provenance recorded against it."""

    path: Path
    batch: str
    derived_from: str | None
    survey_date: str | None = None
    nin_code: str | None = None
    rename_columns: dict[str, str] | None = None
    requires_review: bool = False
    review_exempt_hovedtyper: tuple[str, ...] = ()
    expert_verified: bool = False
    corrections: tuple[dict[str, Any], ...] = ()


def _entry_to_source(entry: Any, dataset_derived_from: str | None) -> RawSource:
    """Build a RawSource from one `raw_dataset_paths` entry.

    Entries are either a plain path (batch defaults to the file stem) or a
    mapping with `path` and optional `batch` / `derived_from` overrides, a
    `survey_date` fallback for rows the source leaves undated, and a
    `nin_code` constant for deliveries that carry no code column at all
    (use ``|`` for one-of-these registrations, e.g. "NA-MB01|NA-LB01"), and
    `rename_columns` (source name -> name the dataset config expects) for a
    delivery whose columns are named differently from the others.
    `requires_review: true` marks a delivery no NiN expert has verified: its
    polygons only enter the combined dataset with a `keep` verdict from an
    expert review, except registrations of the hovedtyper listed under
    `review_exempt_hovedtyper`, which an expert vouched for as a whole.
    `expert_verified: true` marks a delivery a NiN expert drew or curated
    polygon by polygon: combine counts its rows as kept by review.
    `corrections` fixes individual source values on load, each entry a
    ``match`` ({column: [values]}) and a ``set`` ({column: value}); with
    ``expected_rows`` the match may name several columns and hit many rows.
    """
    if isinstance(entry, str):
        path = Path(entry)
        return RawSource(path, path.stem, dataset_derived_from)

    if not isinstance(entry, dict):
        raise TypeError(f"Raw input entry must be a path string or a mapping, got {type(entry).__name__}: {entry!r}")
    if "path" not in entry:
        raise KeyError(f"Raw input mapping is missing required 'path' key: {entry!r}")

    path = Path(entry["path"])
    return RawSource(
        path=path,
        batch=str(entry.get("batch") or path.stem),
        derived_from=entry.get("derived_from", dataset_derived_from),
        survey_date=(None if entry.get("survey_date") is None else str(entry["survey_date"])),
        nin_code=(None if entry.get("nin_code") is None else str(entry["nin_code"])),
        rename_columns=(
            None if not entry.get("rename_columns") else {str(k): str(v) for k, v in entry["rename_columns"].items()}
        ),
        requires_review=bool(entry.get("requires_review", False)),
        review_exempt_hovedtyper=tuple(str(code) for code in entry.get("review_exempt_hovedtyper") or ()),
        expert_verified=bool(entry.get("expert_verified", False)),
        corrections=tuple(entry.get("corrections") or ()),
    )


def parse_raw_sources(config: dict[str, Any]) -> list[RawSource]:
    """Resolve a dataset config's raw inputs into RawSource entries."""
    dataset_derived_from = config.get(DERIVED_FROM_COLUMN)

    entries: list[Any] | None = None
    for key in _LIST_KEYS:
        if key in config:
            entries = list(config[key])
            break
    if entries is None:
        if _SINGLE_KEY not in config:
            raise KeyError(f"Config defines no raw inputs: expected one of {', '.join((*_LIST_KEYS, _SINGLE_KEY))}")
        entries = [config[_SINGLE_KEY]]

    return [_entry_to_source(entry, dataset_derived_from) for entry in entries]


def stamp_source(gdf: gpd.GeoDataFrame, source: RawSource) -> gpd.GeoDataFrame:
    """Record which delivery a file's rows came from, renaming its columns first.

    A missing rename source is an error: the delivery would otherwise silently
    lose that field. `corrections` apply after the rename, so they use the
    names the dataset config expects.
    """
    if source.rename_columns:
        missing = sorted(set(source.rename_columns) - set(gdf.columns))
        if missing:
            raise KeyError(f"Batch '{source.batch}': rename_columns names columns not in {source.path.name}: {missing}")
        gdf = gdf.rename(columns=source.rename_columns)
    if source.corrections:
        gdf = _apply_corrections(gdf, source)
    gdf[SOURCE_BATCH_COLUMN] = source.batch
    gdf[DERIVED_FROM_COLUMN] = source.derived_from
    gdf[REQUIRES_REVIEW_COLUMN] = source.requires_review
    gdf[EXPERT_VERIFIED_COLUMN] = source.expert_verified
    if source.nin_code is not None:
        gdf[BATCH_NIN_CODE_COLUMN] = source.nin_code
    return gdf


def _apply_corrections(gdf: gpd.GeoDataFrame, source: RawSource) -> gpd.GeoDataFrame:
    """Overwrite source values the delivery got wrong, one entry at a time.

    Without ``expected_rows``, every listed match value must hit exactly one
    row. With it, a row is corrected where every match column holds one of
    its listed values, and the number of such rows must equal
    ``expected_rows``. Either way a correction that no longer fits the file
    (a new delivery, renumbered ids) fails loudly instead of silently not
    applying. Each corrected row records ``<column>=<old>-><new>`` in
    `source_correction`.
    """
    gdf = gdf.copy()
    notes = pd.Series(pd.NA, index=gdf.index, dtype="string")
    for correction in source.corrections:
        match = correction["match"]
        for column in [*match, *correction["set"]]:
            if column not in gdf.columns:
                raise KeyError(f"Batch '{source.batch}': correction names column {column!r} not in {source.path.name}")
        if "expected_rows" in correction:
            hit = pd.Series(True, index=gdf.index)
            for column, values in match.items():
                hit &= gdf[column].isin(values)
            expected = int(correction["expected_rows"])
            if int(hit.sum()) != expected:
                raise ValueError(
                    f"Batch '{source.batch}': correction match {match!r} hits "
                    f"{int(hit.sum())} rows in {source.path.name}, expected {expected}"
                )
            hits = [hit]
        else:
            ((match_column, values),) = match.items()
            hits = []
            for value in values:
                hit = gdf[match_column] == value
                if int(hit.sum()) != 1:
                    raise ValueError(
                        f"Batch '{source.batch}': correction match {match_column}={value!r} "
                        f"hits {int(hit.sum())} rows in {source.path.name}, expected 1"
                    )
                hits.append(hit)
        for hit in hits:
            for column, new in correction["set"].items():
                note = gdf.loc[hit, column].astype(str).radd(f"{column}=") + f"->{new}"
                gdf[column] = gdf[column].astype("object")
                gdf.loc[hit, column] = str(new)
                prev = notes[hit]
                notes[hit] = note.where(prev.isna(), prev + ";" + note)
        logger.info(
            f"Batch '{source.batch}': corrected {correction['set']} for "
            f"{match!r} ({int(sum(h.sum() for h in hits))} rows)"
        )
    gdf[CORRECTION_COLUMN] = notes
    return gdf


def load_raw_sources(sources: list[RawSource], verbose: bool = False) -> gpd.GeoDataFrame:
    """Load and concatenate raw inputs, stamping each row's delivery.

    Files are reprojected to the first file's CRS before concatenation.
    """
    if not sources:
        raise ValueError("No raw sources to load")

    gdfs = []
    for source in sources:
        gdf = stamp_source(load_geodataframe(source.path), source)
        if verbose:
            logger.info(f"  Loaded {len(gdf):,} features from {source.path.name} (batch: {source.batch})")
        gdfs.append(gdf)

    if len(gdfs) == 1:
        return gdfs[0]

    target_crs = gdfs[0].crs
    aligned = [gdf if gdf.crs == target_crs else gdf.to_crs(target_crs) for gdf in gdfs]
    return gpd.GeoDataFrame(pd.concat(aligned, ignore_index=True), crs=target_crs)
