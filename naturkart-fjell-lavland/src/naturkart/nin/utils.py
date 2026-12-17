"""Shared helpers: config hashing, survey dates, geometry hashes and the one-hot class vocabulary."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import shapely
from loguru import logger

from naturkart.nin.codes.lookup_tables import load_nin3_hierarchy


def config_hash(config: dict[str, Any]) -> str:
    """Return a short SHA-256 hash of the config dict for lineage tracking.

    Harmonization stamps this hash into every output row, so a harmonized row
    can be matched back to the config that produced it.
    """
    config_str = json.dumps(_null_keys_as_text(config), sort_keys=True, default=str)
    return hashlib.sha256(config_str.encode()).hexdigest()[:12]


def _null_keys_as_text(value: Any) -> Any:
    """YAML ``null:`` keys as the "null" json.dumps writes for them anyway -
    sort_keys cannot order None among strings. Other configs hash unchanged."""
    if isinstance(value, dict):
        return {("null" if k is None else k): _null_keys_as_text(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_null_keys_as_text(v) for v in value]
    return value


def git_output(*args: str, cwd: Path | None = None) -> str | None:
    """Stripped stdout of ``git <args>``; None when git is missing or fails."""
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=cwd).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_commit_hash() -> str | None:
    """Current git commit hash, '+dirty' suffixed if the tree has uncommitted
    changes; None when not in a git repository."""
    commit = git_output("rev-parse", "HEAD")
    if commit is None:
        return None
    return f"{commit}+dirty" if git_output("status", "--porcelain") else commit


SURVEY_DATE_DTYPE = "datetime64[ms, UTC]"


def parse_survey_dates(series: pd.Series) -> pd.Series:
    """survey_date values -> tz-aware UTC datetimes (NaT where unparseable).

    Sources mix formats ('20180531000000', '2025-04-11',
    '2024-11-01T15:47:34.861', '2020-06-09 10:00:00+00:00') and timezone
    awareness; utc=True gives one comparable dtype. Naive values are read as
    UTC. Millisecond resolution, which GDAL/QGIS read more reliably than 'ns'.
    """
    parsed = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
    return parsed.astype(SURVEY_DATE_DTYPE)


def geometry_hash_column(geometry: gpd.GeoSeries) -> pd.Series:
    """16-hex SHA-256 of each geometry's canonical WKB bytes.

    The shape is hashed, not how a file stores it: a one-part MultiPolygon
    hashes as its Polygon, and ``shapely.normalize`` fixes ring orientation
    and start vertex. Equal shapes share the hash, so rows on the same polygon
    (row-per-type mosaic registrations, cross-dataset duplicates) are found
    with a groupby on this column.
    """
    shapes = geometry.to_numpy().copy()
    one_part = (shapely.get_type_id(shapes) == shapely.GeometryType.MULTIPOLYGON) & (
        shapely.get_num_geometries(shapes) == 1
    )
    shapes[one_part] = shapely.get_geometry(shapes[one_part], 0)
    return pd.Series(
        [
            hashlib.sha256(wkb).hexdigest()[:16] if wkb is not None else None
            for wkb in shapely.to_wkb(shapely.normalize(shapes))
        ],
        index=geometry.index,
    )


def resolve_class_config(
    target_config: dict[str, Any] | None = None,
) -> tuple[list[str], list[str], dict[str, list[str]], list[str]]:
    """Resolve the class vocabulary from a recipe's ``target.classes`` block.

    A recipe that declares no ``classes`` block gets every hovedtypegruppe in
    the hierarchy, one class per hovedtype.

    Two further keys carve out exceptions to the gruppe selections, and both
    are exempt from ``ambiguous_policy`` because each resolves to exactly one
    column:

    - ``merge`` takes lists of *hovedtyper* that share one class column, named
      by joining the members with '|'. A '|'-code whose parts are all in the
      same merge lands there too, so merging NA-LB01 and NA-MB01 also captures
      the rows literally labelled ``NA-LB01|NA-MB01``.
    - ``keep_codes`` takes literal ``nin3_hovedtype`` values, each kept as its
      own class column without touching how its parts are otherwise encoded.

    Returns (per_hovedtype, per_hovedtypegruppe, merges, keep_codes), where
    merges maps the resulting column name to its members.
    """
    classes = (target_config or {}).get("classes", {}) or {}

    per_hovedtype = classes.get("per_hovedtype")
    if per_hovedtype is None:
        per_hovedtype = sorted(load_nin3_hierarchy())
    per_hovedtypegruppe = classes.get("per_hovedtypegruppe", []) or []
    merges = {"|".join(members): list(members) for members in classes.get("merge", []) or []}
    keep_codes = classes.get("keep_codes", []) or []
    _validate_class_exceptions(merges, keep_codes)
    return per_hovedtype, per_hovedtypegruppe, merges, keep_codes


def _validate_class_exceptions(merges: dict[str, list[str]], keep_codes: list[str]) -> None:
    """Raise if a merge or kept code names a hovedtype outside the hierarchy.

    A typo here would silently drop the rows it was meant to rescue, so it is
    an error rather than a warning.
    """
    hierarchy = load_nin3_hierarchy()
    known = {hovedtype for group in hierarchy.values() for hovedtype in group.get("hovedtyper", {})}
    claimed: dict[str, str] = {}
    for name, members in merges.items():
        if len(members) < 2:
            raise ValueError(
                f"Class merge '{name}' needs at least two hovedtyper — use "
                "keep_codes to keep a single code as its own class"
            )
        for hovedtype in members:
            if hovedtype not in known:
                raise ValueError(
                    f"Class merge '{name}' names unknown hovedtype '{hovedtype}' (not in the NiN 3.0 hierarchy)"
                )
            if hovedtype in claimed:
                raise ValueError(
                    f"Hovedtype '{hovedtype}' is claimed by both class merges '{claimed[hovedtype]}' and '{name}'"
                )
            claimed[hovedtype] = name

    for code in keep_codes:
        for part in str(code).split("|"):
            if part.strip() not in known:
                raise ValueError(
                    f"keep_codes entry '{code}' names unknown hovedtype '{part.strip()}' (not in the NiN 3.0 hierarchy)"
                )


def get_canonical_one_hot_columns(
    *,
    per_hovedtype: list[str] | None = None,
    per_hovedtypegruppe: list[str] | None = None,
    merges: dict[str, list[str]] | None = None,
    keep_codes: list[str] | None = None,
) -> list[str]:
    """Return the full sorted list of one-hot class column names.

    Args:
        per_hovedtype: Hovedtypegrupper contributing one column per hovedtype.
            If None, every hovedtypegruppe in the hierarchy.
        per_hovedtypegruppe: Hovedtypegrupper contributing a single column named
            after the gruppe, collapsing every hovedtype beneath it (e.g.
            "NA-F"). If None, none.
        merges: Column name → the hovedtyper sharing it. Members lose their own
            column; the merged column is emitted even when its members'
            hovedtypegrupper are not selected. If None, none.
        keep_codes: Literal ``nin3_hovedtype`` values kept as their own class
            column, exempt from both the outside-target-grupper drop and
            ``ambiguous_policy``. If None, none.

    Returns:
        Alphabetically sorted list of column names.
    """
    defaults = resolve_class_config()
    if per_hovedtype is None:
        per_hovedtype = defaults[0]
    if per_hovedtypegruppe is None:
        per_hovedtypegruppe = defaults[1]
    if merges is None:
        merges = defaults[2]
    if keep_codes is None:
        keep_codes = defaults[3]
    _validate_class_exceptions(merges, keep_codes)

    hierarchy = load_nin3_hierarchy()
    columns: list[str] = []

    for group in per_hovedtype:
        if group not in hierarchy:
            logger.warning(f"One-hot config: hovedtypegruppe '{group}' not found in hierarchy, skipping")
            continue
        columns.extend(hierarchy[group].get("hovedtyper", {}).keys())

    for group in per_hovedtypegruppe:
        if group not in hierarchy:
            logger.warning(f"One-hot config: hovedtypegruppe '{group}' not found in hierarchy, skipping")
            continue
        columns.append(group)

    if merges:
        members = {ht for hts in merges.values() for ht in hts}
        columns = [c for c in columns if c not in members]
        columns.extend(merges)

    columns.extend(c for c in keep_codes if c not in columns)

    columns.sort()
    return columns


def get_aggregated_group_lookup(
    *,
    per_hovedtypegruppe: list[str] | None = None,
    merges: dict[str, list[str]] | None = None,
) -> dict[str, str]:
    """Map each hovedtype that shares a class column to that column.

    A gruppe in ``per_hovedtypegruppe`` is represented by a single one-hot
    column named after the gruppe, so every hovedtype beneath it resolves there.
    ``merges`` does the same for named hovedtyper that may span grupper, and
    takes precedence.

    Args:
        per_hovedtypegruppe: Grupper collapsed into a single column. If None,
            none are collapsed.
        merges: Column name → the hovedtyper sharing it. If None, none.
    """
    defaults = resolve_class_config()
    if per_hovedtypegruppe is None:
        per_hovedtypegruppe = defaults[1]
    if merges is None:
        merges = defaults[2]

    hierarchy = load_nin3_hierarchy()
    lookup = {
        hovedtype: group
        for group in per_hovedtypegruppe
        if group in hierarchy
        for hovedtype in hierarchy[group].get("hovedtyper", {})
    }
    for name, members in merges.items():
        for hovedtype in members:
            lookup[hovedtype] = name
    return lookup
