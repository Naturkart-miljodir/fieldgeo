"""The label encoders of ml-dataset recipes: turn the observational columns of
the combined dataset into label columns. ``hovedtype_onehot`` gives one int8
column per hovedtype class, ``lm_ordinal`` one ordinal level column per LM
variabel (lokal miljøvariabel)."""

from __future__ import annotations

from fnmatch import fnmatchcase
from functools import lru_cache
from typing import Any, NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger

from naturkart.nin.codes.lookup_tables import load_nin3_hierarchy, load_nin3_variabel_definitions
from naturkart.nin.codes.variabeltrinn import decode as decode_variabeltrinn
from naturkart.nin.utils import (
    get_aggregated_group_lookup,
    get_canonical_one_hot_columns,
    parse_survey_dates,
    resolve_class_config,
)

# Optional row rank (lower = more trusted) the one-hot encoder uses to resolve
# rows sharing one geometry; set by ml-dataset, dropped from the output
GEOMETRY_RANK_COLUMN = "_geometry_rank"


def _validate_temporal_policy(target_config: dict[str, Any] | None) -> str | None:
    policy = (target_config or {}).get("temporal_policy")
    if policy not in (None, "latest"):
        raise ValueError(f"Unsupported temporal_policy {policy!r} (supported: 'latest')")
    return policy


def _filter_min_coverage(
    gdf: gpd.GeoDataFrame,
    target_config: dict[str, Any] | None,
    report: dict[str, Any] | None = None,
) -> gpd.GeoDataFrame:
    """Drop positive rows whose *known* coverage falls below the target's
    ``min_coverage_pct``; rows without a recorded coverage pass."""
    min_coverage = (target_config or {}).get("min_coverage_pct")
    if min_coverage is None or "nin_coverage_pct" not in gdf.columns:
        return gdf
    low_coverage = (
        gdf["nin3_hovedtype"].notna()
        & gdf["nin_coverage_pct"].notna()
        & (gdf["nin_coverage_pct"] < float(min_coverage))
    )
    if report is not None:
        report["min_coverage_dropped_rows"] = int(low_coverage.sum())
    if low_coverage.any():
        logger.info(
            f"Dropped {int(low_coverage.sum()):,} positive rows with known "
            f"coverage < {min_coverage}% (rows without recorded coverage pass)"
        )
        gdf = gdf[~low_coverage]
    return gdf


def _latest_winner(dates: pd.Series, values: pd.Series) -> tuple[Any, Any] | None:
    """Resolve a same-geometry conflict as a class change over time.

    If every date is known, the dates differ, and the most recent date carries
    exactly one distinct value, return ``(winning value, latest date)``;
    otherwise None (the conflict stays unresolved).
    """
    if dates.isna().any() or dates.nunique() <= 1:
        return None
    latest = dates.max()
    winners = values[dates == latest]
    if winners.nunique() > 1:
        return None
    return winners.iloc[0], latest


def encode_hovedtype_onehot(
    gdf: gpd.GeoDataFrame,
    target_config: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    """One-hot encode hovedtype labels into binary class columns.

    Rows get 1 in the column of their ``nin3_hovedtype``; everything else is 0.

    '|'-ambiguous values (e.g. ``NA-TB01|NA-TE01`` — the registration is ONE
    of the alternatives) are governed by the ``ambiguous_policy`` target
    option: ``drop`` (default) removes those rows and reports them;
    ``multi_hot`` activates every alternative column with 1; ``own_column``
    gives each such value its own class column, named by the value.

    Uses the canonical column list from the NiN hierarchy so that every ML
    dataset has the same set of columns regardless of which codes appear in
    the data. Aggregated groups (e.g. ``NA-F``) are handled by collapsing any
    matching hovedtype into the group column.

    This encoder produces hard labels, so it enforces two policies:

    - ``min_coverage_pct`` (target option): positive rows whose *known*
      ``nin_coverage_pct`` falls below the threshold are dropped; rows
      without a recorded coverage pass.
    - Geometries (via ``geometry_hash``) that still carry more than one
      positive activation pattern after thresholding — mosaic registrations
      without a dominant share — are dropped and logged.
    - ``temporal_policy: latest`` (target option): before dropping such a
      geometry, if every conflicting row carries a known survey date and the
      dates differ, the conflict is treated as a class change over time and
      the most recent registration wins. Same-date or date-less conflicts
      still drop.
    - With a row rank in ``GEOMETRY_RANK_COLUMN`` (ml-dataset sets it
      from ``dataset_priority``), a remaining conflict goes to the label
      whose best row outranks all others (equal ranks still drop), and of
      rows repeating one label on one geometry the best-ranked is kept.
      Without it, the first row in file order is kept.

    Rows whose hovedtype falls outside the target hovedtypegrupper are
    dropped and logged.

    Returns:
        Tuple of (encoded GeoDataFrame, list of label column names).
    """
    if "nin3_hovedtype" not in gdf.columns:
        raise ValueError("DataFrame must have 'nin3_hovedtype' column for one-hot encoding")

    temporal_policy = _validate_temporal_policy(target_config)
    ambiguous_policy = (target_config or {}).get("ambiguous_policy", "drop")
    if ambiguous_policy not in ("drop", "multi_hot", "own_column"):
        raise ValueError(
            f"Unsupported ambiguous_policy {ambiguous_policy!r} (supported: 'drop', 'multi_hot', 'own_column')"
        )
    gdf = _filter_min_coverage(gdf, target_config, report)
    gdf, canonical_columns, columns_by_value = _classify_hovedtype_values(gdf, report, target_config)

    # '|'-ambiguous values resolve to more than one distinct column and
    # cannot be hard examples under the default 'drop' policy
    if ambiguous_policy == "drop":
        gdf = _drop_pipe_ambiguous(
            gdf,
            columns_by_value,
            report,
            "ambiguous_dropped",
            "ambiguous_policy 'drop'",
        )
    elif ambiguous_policy == "own_column":
        canonical_columns = _pipe_values_to_own_columns(canonical_columns, columns_by_value, report)

    return _encode_onehot_matrix(gdf, canonical_columns, columns_by_value, temporal_policy, report)


def _classify_hovedtype_values(
    gdf: gpd.GeoDataFrame,
    report: dict[str, Any] | None = None,
    target_config: dict[str, Any] | None = None,
) -> tuple[gpd.GeoDataFrame, list[str], dict[Any, list[str]]]:
    """Hovedtype → class-column resolution.

    Maps every unique ``nin3_hovedtype`` value ('|' parts resolved
    individually) to canonical one-hot columns, dropping rows whose codes fall
    outside the target hovedtypegrupper.

    The class vocabulary comes from the recipe's ``target.classes`` block —
    which hovedtypegrupper contribute classes, plus two exceptions to that:
    ``merge`` (hovedtyper sharing one class column) and ``keep_codes``
    (literal ``nin3_hovedtype`` values kept as their own class column even
    when their hovedtypegruppe is excluded or the code is '|'-ambiguous).

    Returns (filtered gdf, canonical columns, value → columns).
    """
    per_hovedtype, per_hovedtypegruppe, merges, keep_codes = resolve_class_config(target_config)

    canonical_columns = get_canonical_one_hot_columns(
        per_hovedtype=per_hovedtype,
        per_hovedtypegruppe=per_hovedtypegruppe,
        merges=merges,
        keep_codes=keep_codes,
    )
    if not canonical_columns:
        raise ValueError("No canonical one-hot columns found in hierarchy config")

    logger.info(
        f"Encoding with {len(canonical_columns)} canonical columns "
        f"(codes present in data: {gdf['nin3_hovedtype'].nunique()})..."
    )

    # A collapsed hovedtypegruppe folds its hovedtyper into a single column;
    # a merge does the same for named hovedtyper that may span grupper
    aggregated_groups = set(per_hovedtypegruppe)
    aggregated_lookup = get_aggregated_group_lookup(per_hovedtypegruppe=per_hovedtypegruppe, merges=merges)
    canonical_set = set(canonical_columns)
    keep_code_set = set(keep_codes)

    # Build the set of all representable codes (canonical + aggregated hovedtyper)
    representable_codes = canonical_set | set(aggregated_lookup.keys()) | aggregated_groups

    def _resolve(code: str) -> str | None:
        """Map a single code to its one-hot column, or None if unrepresentable."""
        if code in aggregated_lookup:
            return aggregated_lookup[code]
        if code in aggregated_groups or code in canonical_set:
            return code
        return None

    # Classify each unique positive value once: the columns it activates, or the
    # code outside the target groups that drops it. A kept code is its own column.
    columns_by_value: dict[Any, list[str]] = {}
    drop_code_by_value: dict[Any, str] = {}
    for value in gdf["nin3_hovedtype"].dropna().unique():
        if value in keep_code_set:
            columns_by_value[value] = [value]
            continue
        active_columns: list[str] = []
        for c in str(value).split("|"):
            c = c.strip()
            if c not in representable_codes:
                drop_code_by_value[value] = c
                break
            active_columns.append(_resolve(c))
        else:
            columns_by_value[value] = active_columns

    if drop_code_by_value:
        drop_mask = gdf["nin3_hovedtype"].isin(drop_code_by_value.keys())

        dropped_code_counts: dict[str, int] = {}
        for value, count in gdf.loc[drop_mask, "nin3_hovedtype"].value_counts().items():
            code = drop_code_by_value.get(value, value)
            dropped_code_counts[code] = dropped_code_counts.get(code, 0) + int(count)
        n_dropped = int(drop_mask.sum())

        gdf = gdf[~drop_mask].copy()
        logger.warning(
            f"Dropped {n_dropped} rows with codes outside target groups "
            f"(not in {', '.join(sorted(set(per_hovedtype) | aggregated_groups | keep_code_set))})"
        )
        for code, count in sorted(dropped_code_counts.items(), key=lambda x: -x[1]):
            logger.warning(f"  {code}: {count} rows dropped")
        if report is not None:
            report["dropped_outside_target_groups"] = dropped_code_counts

    return gdf, canonical_columns, columns_by_value


def _pipe_values_to_own_columns(
    canonical_columns: list[str],
    columns_by_value: dict[Any, list[str]],
    report: dict[str, Any] | None,
) -> list[str]:
    """Give each '|'-ambiguous value its own class column named by the value.

    The one-of registration stays intact for the training config to group
    (e.g. merging ``NA-TI01``, ``NA-TM06`` and ``NA-TI01|NA-TM06``), instead
    of activating several columns that a summing merge would count twice.
    """
    own = sorted(v for v, cols in columns_by_value.items() if len(set(cols)) > 1)
    for value in own:
        columns_by_value[value] = [value]
    if own:
        logger.info(f"ambiguous_policy 'own_column': {len(own)} '|'-values kept as columns")
        if report is not None:
            report["own_column_values"] = own
    return list(canonical_columns) + [v for v in own if v not in canonical_columns]


def _drop_pipe_ambiguous(
    gdf: gpd.GeoDataFrame,
    columns_by_value: dict[Any, list[str]],
    report: dict[str, Any] | None,
    report_key: str,
    policy_name: str,
) -> gpd.GeoDataFrame:
    """Drop rows whose value resolves to more than one distinct class column."""
    ambiguous_values = {v for v, cols in columns_by_value.items() if len(set(cols)) > 1}
    if not ambiguous_values:
        return gdf
    ambiguous_mask = gdf["nin3_hovedtype"].isin(ambiguous_values)
    counts = gdf.loc[ambiguous_mask, "nin3_hovedtype"].value_counts()
    if report is not None:
        report[f"{report_key}_rows"] = int(ambiguous_mask.sum())
        report[f"{report_key}_values"] = {str(v): int(n) for v, n in counts.items()}
    logger.warning(
        f"Dropped {int(ambiguous_mask.sum()):,} rows with '|'-ambiguous "
        f"hovedtype ({len(ambiguous_values)} distinct values) — {policy_name}"
    )
    gdf = gdf[~ambiguous_mask].copy()
    for value in ambiguous_values:
        del columns_by_value[value]
    return gdf


def _encode_onehot_matrix(
    gdf: gpd.GeoDataFrame,
    canonical_columns: list[str],
    columns_by_value: dict[Any, list[str]],
    temporal_policy: str | None,
    report: dict[str, Any] | None,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    """Build the int8 one-hot matrix and apply per-geometry hard-label hygiene."""
    # Build the one-hot block in one go and append it
    col_positions = {c: i for i, c in enumerate(canonical_columns)}
    matrix = np.zeros((len(gdf), len(canonical_columns)), dtype="int8")
    row_positions = pd.Series(range(len(gdf)), index=gdf.index)
    for value, active_columns in columns_by_value.items():
        rows = row_positions[gdf["nin3_hovedtype"] == value].to_numpy()
        for c in active_columns:
            matrix[rows, col_positions[c]] = 1

    # Per geometry (geometry_hash): more than one positive pattern cannot be a
    # hard example and is dropped; rows repeating one pattern are one example
    # recorded twice, of which one is kept.
    ranks = gdf[GEOMETRY_RANK_COLUMN].to_numpy() if GEOMETRY_RANK_COLUMN in gdf.columns else None
    positive_rows = np.flatnonzero((matrix == 1).any(axis=1))
    if len(positive_rows):
        if "geometry_hash" not in gdf.columns:
            logger.warning("No geometry_hash column — skipping the multi-type-geometry check")
        else:
            hashes = gdf["geometry_hash"].to_numpy()
            groups = pd.DataFrame(
                {
                    "hash": hashes[positive_rows],
                    "pattern": [tuple(np.flatnonzero(matrix[i] == 1)) for i in positive_rows],
                },
                index=positive_rows,
            )
            patterns_per_hash = groups.groupby("hash")["pattern"].nunique()
            ambiguous_hashes = set(patterns_per_hash[patterns_per_hash > 1].index)
            keep = np.ones(len(gdf), dtype=bool)
            n_temporal_resolved = 0

            # temporal_policy 'latest': a conflict whose rows all carry known,
            # differing survey dates goes to the most recent registration.
            if ambiguous_hashes and temporal_policy == "latest":
                if "survey_date" not in gdf.columns:
                    logger.warning(
                        "temporal_policy 'latest' set but no survey_date column "
                        "— conflicts cannot be resolved temporally"
                    )
                else:
                    dates = parse_survey_dates(gdf["survey_date"])
                    groups["date"] = dates.to_numpy()[positive_rows]
                    resolved_hashes = set()
                    superseded: list[int] = []
                    candidates = groups[groups["hash"].isin(ambiguous_hashes)]
                    for geom_hash, sub in candidates.groupby("hash"):
                        resolved = _latest_winner(sub["date"], sub["pattern"])
                        if resolved is None:
                            continue
                        _, latest = resolved
                        resolved_hashes.add(geom_hash)
                        superseded.extend(sub.index[sub["date"] != latest])
                    if resolved_hashes:
                        keep[superseded] = False
                        ambiguous_hashes -= resolved_hashes
                        n_temporal_resolved = len(resolved_hashes)
                        logger.info(
                            f"temporal_policy 'latest': resolved "
                            f"{len(resolved_hashes):,} conflicting geometries by "
                            f"keeping the most recent registration "
                            f"({len(superseded):,} superseded rows dropped)"
                        )

            # A conflict the recipe's ranking decides: the label whose best row
            # outranks every row of the other labels wins (equal ranks drop)
            n_rank_resolved = 0
            if ambiguous_hashes and ranks is not None:
                groups["rank"] = ranks[positive_rows]
                candidates = groups[groups["hash"].isin(ambiguous_hashes) & keep[groups.index]]
                rank_resolved = set()
                outranked: list[int] = []
                for geom_hash, sub in candidates.groupby("hash"):
                    best = sub.groupby("pattern")["rank"].min().sort_values()
                    if len(best) > 1 and best.iloc[0] < best.iloc[1]:
                        rank_resolved.add(geom_hash)
                        outranked.extend(sub.index[sub["pattern"] != best.index[0]])
                if rank_resolved:
                    keep[outranked] = False
                    ambiguous_hashes -= rank_resolved
                    n_rank_resolved = len(rank_resolved)
                    logger.info(
                        f"dataset_priority: resolved {n_rank_resolved:,} conflicting "
                        f"geometries by keeping the higher-ranked registration "
                        f"({len(outranked):,} outranked rows dropped)"
                    )

            conflicting = groups["hash"].isin(ambiguous_hashes)
            if conflicting.any():
                keep[groups.index[conflicting]] = False
                logger.warning(
                    f"Dropped {int(conflicting.sum()):,} positive rows on "
                    f"{len(ambiguous_hashes):,} geometries carrying more than one "
                    "positive type — not hard-labelable"
                )

            # Only rows still kept take part, so a temporally superseded row
            # cannot make the winner look like its duplicate.
            # With a ranking, the best-ranked row of a duplicate set is kept.
            kept = groups[keep[groups.index]]
            if ranks is not None:
                kept = kept.assign(rank=ranks[kept.index]).sort_values("rank", kind="stable")
            duplicated = ~conflicting & kept.duplicated(["hash", "pattern"]).reindex(groups.index, fill_value=False)
            if duplicated.any():
                keep[groups.index[duplicated]] = False
                logger.info(
                    f"Dropped {int(duplicated.sum()):,} duplicate positive rows "
                    "(same geometry, same label) — one kept per geometry"
                )

            if report is not None:
                report["geometry_conflicts"] = {
                    "n_conflicting_geometries": len(ambiguous_hashes),
                    "n_resolved_temporally": n_temporal_resolved,
                    "n_resolved_by_rank": n_rank_resolved,
                    "n_dropped_conflict_rows": int(conflicting.sum()),
                    "n_dropped_duplicate_rows": int(duplicated.sum()),
                    "conflicting_geometry_hashes": sorted(ambiguous_hashes),
                }

            if not keep.all():
                gdf = gdf[keep]
                matrix = matrix[keep]

    gdf = gdf.drop(columns=GEOMETRY_RANK_COLUMN, errors="ignore")
    gdf = gdf.join(pd.DataFrame(matrix, columns=canonical_columns, index=gdf.index))

    logger.info(f"Added {len(canonical_columns)} one-hot encoded label columns")
    return gdf, canonical_columns


# --- lm_ordinal target ---

# Sources of an LM value, strongest first, and the column each reads
LM_SOURCES = {
    "recorded": "nin3_variabeltrinn",
    "grunntype": "nin3_grunntype",
    "kle": "nin3_kle",
    "hovedtype": "nin3_hovedtype",
}


class LmVariable(NamedTuple):
    """One variabel of an lm_ordinal target, as the recipe declares it."""

    level_by_verdi: dict[str, int]
    not_realized: frozenset[str]
    implied: dict[str, tuple[str, ...]]  # '|'-joined trinn -> hovedtype patterns
    not_applicable: tuple[str, ...]  # hovedtype patterns


def lm_source_column(variabel: str) -> str:
    return f"{variabel}_source"


def lm_level_column(variabel: str, level: int | str) -> str:
    return f"{variabel}_L{level}"


@lru_cache(maxsize=1)
def _registered_trinn() -> tuple[dict[str, dict[str, frozenset[str]]], dict[str, dict[str, frozenset[str]]]]:
    """(grunntype -> variabel -> registered trinn, KLE -> the same), keyed by the
    short codes of ``nin3_grunntype`` / ``nin3_kle`` (``TB01-01``, ``TB01-M005-01``)."""
    grunntyper: dict[str, dict[str, frozenset[str]]] = {}
    kle: dict[str, dict[str, frozenset[str]]] = {}
    for htg in load_nin3_hierarchy().values():
        for ht in htg.get("hovedtyper", {}).values():
            for section, entries in ht.get("grunntyper_and_kle", {}).items():
                out = grunntyper if section == "grunntyper" else kle
                for code, entry in entries.items():
                    out[code] = {
                        variabel: frozenset(t.rsplit("_", 1)[1] for t in vt.get("registered_trinn", []))
                        for variabel, vt in entry.get("variabeltrinn", {}).items()
                    }
    return grunntyper, kle


def _hovedtype_patterns(patterns: Any, where: str) -> tuple[str, ...]:
    if not isinstance(patterns, list) or not patterns or not all(isinstance(p, str) and p for p in patterns):
        raise ValueError(f"{where} needs a non-empty list of hovedtype patterns")
    return tuple(patterns)


def parse_lm_variables(target_config: dict[str, Any] | None) -> dict[str, LmVariable]:
    """The target's ``variables`` block, checked against the NiN variabel definitions.

    Per variabel: ``levels`` lumps trinn into ordinal levels (level = list
    position); ``not_realized`` trinn do not occur in the model's area and are
    struck from registrations ("a|b" counts as b); ``implied_by_hovedtype`` maps
    a trinn (or '|'-joined trinn, "one of") to hovedtype patterns (fnmatch,
    e.g. ``NA-V*``) whose rows carry it when no trinn source says anything;
    ``not_applicable_to`` lists hovedtype patterns whose rows get no value.
    """
    variables_config = (target_config or {}).get("variables")
    if not variables_config:
        raise ValueError("lm_ordinal target needs a 'variables' block: {<variabel>: {levels: [[trinn, ...], ...]}}")
    definitions = load_nin3_variabel_definitions()
    parsed: dict[str, LmVariable] = {}
    for variabel, spec in variables_config.items():
        spec = spec or {}
        if variabel not in definitions:
            raise ValueError(f"Unknown variabel {variabel!r} in lm_ordinal target")
        domain = [t["verdi"] for t in definitions[variabel]["trinn"]]
        levels = spec.get("levels")
        if not levels or not all(isinstance(group, list) and group for group in levels):
            raise ValueError(f"{variabel}: 'levels' must be a non-empty list of non-empty lists")
        level_by_verdi: dict[str, int] = {}
        for level, group in enumerate(levels):
            for verdi in map(str, group):
                if verdi not in domain:
                    raise ValueError(f"{variabel}: trinn {verdi!r} is not in the domain {domain}")
                if verdi in level_by_verdi:
                    raise ValueError(f"{variabel}: trinn {verdi!r} appears in more than one level")
                level_by_verdi[verdi] = level
        if list(level_by_verdi) != sorted(level_by_verdi, key=domain.index):
            logger.warning(
                f"{variabel}: levels do not follow the scale order (config {list(level_by_verdi)}, {domain})"
            )

        not_realized = frozenset(map(str, spec.get("not_realized") or []))
        for verdi in sorted(not_realized):
            if verdi not in domain:
                raise ValueError(f"{variabel}: not_realized trinn {verdi!r} is not in the domain {domain}")
            if verdi in level_by_verdi:
                raise ValueError(f"{variabel}: trinn {verdi!r} is both in levels and not_realized")

        implied: dict[str, tuple[str, ...]] = {}
        for verdier, patterns in (spec.get("implied_by_hovedtype") or {}).items():
            verdier = str(verdier)
            if missing := [v for v in verdier.split("|") if v not in level_by_verdi]:
                raise ValueError(f"{variabel}: implied_by_hovedtype trinn {missing} are not covered by levels")
            implied[verdier] = _hovedtype_patterns(patterns, f"{variabel}: implied_by_hovedtype {verdier!r}")
        not_applicable: tuple[str, ...] = ()
        if spec.get("not_applicable_to") is not None:
            not_applicable = _hovedtype_patterns(spec["not_applicable_to"], f"{variabel}: not_applicable_to")
        parsed[variabel] = LmVariable(level_by_verdi, not_realized, implied, not_applicable)
    return parsed


def _parse_lm_constraints(
    target_config: dict[str, Any] | None, variables: dict[str, LmVariable]
) -> list[tuple[str, dict[str, frozenset[int]], dict[str, list[str]]]]:
    """The target's ``constraints``: combinations that cannot co-occur, each
    dropping one variabel's value where they do, e.g.
    ``{drop: LM-UF, where: {LM-SV: [a, b, c, d, e, f, g, y]}}``. ``where`` ANDs
    its variabler, each listing trinn that make up whole levels. Returns
    (drop, variabel -> levels, the ``where`` as written) per constraint."""
    parsed = []
    for i, spec in enumerate((target_config or {}).get("constraints") or []):
        if not isinstance(spec, dict) or set(spec) != {"drop", "where"}:
            raise ValueError(f"constraints[{i}]: needs exactly 'drop' and 'where'")
        drop, where = spec["drop"], spec["where"]
        if drop not in variables:
            raise ValueError(f"constraints[{i}]: drop {drop!r} is not a declared variabel")
        if not isinstance(where, dict) or not where:
            raise ValueError(f"constraints[{i}]: 'where' must map variabler to trinn")
        condition: dict[str, frozenset[int]] = {}
        written: dict[str, list[str]] = {}
        for variabel, trinn in where.items():
            if variabel not in variables:
                raise ValueError(f"constraints[{i}]: {variabel!r} is not a declared variabel")
            if not isinstance(trinn, list) or not trinn:
                raise ValueError(f"constraints[{i}]: {variabel} needs a list of trinn, e.g. [d, e, y]")
            level_by_verdi = variables[variabel].level_by_verdi
            named = {str(t) for t in trinn}
            if unknown := sorted(named - set(level_by_verdi)):
                raise ValueError(f"constraints[{i}]: {variabel} trinn {unknown} are not in its levels")
            matched = {level_by_verdi[t] for t in named}
            for level in sorted(matched):
                whole = sorted(t for t, lv in level_by_verdi.items() if lv == level)
                if not set(whole) <= named:
                    raise ValueError(f"constraints[{i}]: {variabel} names part of a level, list all of {whole}")
            condition[variabel] = frozenset(matched)
            written[variabel] = [str(t) for t in trinn]
        parsed.append((drop, condition, written))
    return parsed


def _apply_lm_constraints(
    levels: pd.DataFrame,
    sources: pd.DataFrame,
    constraints: list[tuple[str, dict[str, frozenset[int]], dict[str, list[str]]]],
    report: dict[str, Any] | None = None,
) -> None:
    """Blank (in place) each constraint's variabel where its condition holds."""
    for drop, condition, written in constraints:
        mask = levels[drop].notna()
        for variabel, wanted in condition.items():
            mask &= levels[variabel].isin(wanted)
        logger.info(f"constraint: {drop} dropped where {written} ({int(mask.sum()):,} rows)")
        if report is not None:
            report.setdefault("constraints", []).append({"drop": drop, "where": written, "rows": int(mask.sum())})
        levels.loc[mask, drop] = np.nan
        sources.loc[mask, drop] = None


def lm_level_metadata(target_config: dict[str, Any] | None) -> dict[str, Any]:
    """What each ordinal level means, keyed by the exported level number: the
    lumping is a recipe decision, so a bare "LM-UF = 2" cannot be read without it."""
    variables = parse_lm_variables(target_config)
    dropped_where: dict[str, list[dict[str, list[str]]]] = {}
    for drop, _, written in _parse_lm_constraints(target_config, variables):
        dropped_where.setdefault(drop, []).append(written)
    metadata: dict[str, Any] = {}
    for variabel, spec in variables.items():
        levels: dict[str, list[str]] = {}
        for verdi, level in spec.level_by_verdi.items():
            levels.setdefault(str(level), []).append(verdi)
        entry: dict[str, Any] = {"levels": {key: sorted(levels[key]) for key in sorted(levels)}}
        if spec.not_realized:
            entry["not_realized"] = sorted(spec.not_realized)
        if spec.implied:
            entry["implied_by_hovedtype"] = {v: list(p) for v, p in spec.implied.items()}
        if spec.not_applicable:
            entry["not_applicable_to"] = list(spec.not_applicable)
        if variabel in dropped_where:
            entry["dropped_where"] = dropped_where[variabel]
        metadata[variabel] = entry
    return metadata


def lm_companion_columns(variabel: str, target_config: dict[str, Any] | None) -> list[str]:
    """The columns encode_lm_ordinal writes next to ``variabel``'s ordinal column."""
    columns = [lm_source_column(variabel)]
    if (target_config or {}).get("onehot"):
        n_levels = max(parse_lm_variables(target_config)[variabel].level_by_verdi.values()) + 1
        columns += [lm_level_column(variabel, level) for level in range(n_levels)]
    return columns


def _parts(code: str) -> list[str]:
    return [p.strip() for p in code.split("|") if p.strip()]


def _matches(hovedtype: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatchcase(hovedtype, pattern) for pattern in patterns)


def _not_applicable(gdf: pd.DataFrame, patterns: tuple[str, ...]) -> pd.Series:
    """Rows whose hovedtype (every '|'-alternative) the variabel does not apply to."""
    if not patterns or "nin3_hovedtype" not in gdf.columns:
        return pd.Series(False, index=gdf.index)
    return gdf["nin3_hovedtype"].map(
        lambda h: isinstance(h, str) and all(_matches(part, patterns) for part in _parts(h))
    )


def _drop_mosaics(gdf: gpd.GeoDataFrame, report: dict[str, Any] | None = None) -> gpd.GeoDataFrame:
    """Drop every row of a geometry whose rows carry more than one hovedtype: one
    output row can only name one of them, while its values may come from
    another. A single '|'-hovedtype row is a conversion ambiguity and stays."""
    if "geometry_hash" not in gdf.columns:
        logger.warning("No geometry_hash column, drop_mosaics skipped")
        return gdf
    mosaic = gdf.groupby("geometry_hash")["nin3_hovedtype"].transform("nunique") > 1
    if report is not None:
        report["mosaic_dropped_rows"] = int(mosaic.sum())
    if mosaic.any():
        logger.info(
            f"Dropped {int(mosaic.sum()):,} rows of {gdf.loc[mosaic, 'geometry_hash'].nunique():,} mosaic geometries "
            "(more than one hovedtype, drop_mosaics)"
        )
        gdf = gdf[~mosaic]
    return gdf


def _resolve_lm_values(
    gdf: gpd.GeoDataFrame, variables: dict[str, LmVariable], report: dict[str, Any] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each row's ordinal level per variabel, from the strongest source that says
    anything (``LM_SOURCES``): recorded trinn, the grunntype's registered trinn,
    the KLE's, then the hovedtype's implied trinn (every '|'-alternative must
    imply something). Candidates spanning more than one level give NaN, with no
    fall-through to a weaker source. Observed trinn neither in the levels nor
    not_realized raise. Returns (levels, sources), one column per variabel."""
    grunntyper, kle = _registered_trinn()

    def verdier_of(source: str, value: Any, variabel: str) -> set[str]:
        if source == "recorded":
            return {code.rsplit("_", 1)[1] for code in decode_variabeltrinn(value).get(variabel, [])}
        if source in ("grunntype", "kle"):
            lookup = grunntyper if source == "grunntype" else kle
            return set().union(*(lookup.get(part.strip(), {}).get(variabel, ()) for part in str(value).split("|")))
        implied: set[str] = set()
        for part in _parts(str(value)):
            hit = {
                v
                for key, patterns in variables[variabel].implied.items()
                if _matches(part, patterns)
                for v in key.split("|")
            }
            if not hit:
                return set()
            implied |= hit
        return implied

    levels = pd.DataFrame(index=gdf.index)
    sources = pd.DataFrame(index=gdf.index)
    uncovered: dict[tuple[str, str, str], int] = {}
    for variabel, spec in variables.items():
        level = pd.Series(np.nan, index=gdf.index, dtype="float32")
        source = pd.Series(None, index=gdf.index, dtype="object")
        ambiguous_by_source: dict[str, dict[Any, str]] = {}
        # Weakest source first, so stronger ones overwrite where they say anything
        for name, column in reversed(LM_SOURCES.items()):
            if column not in gdf.columns:
                continue
            counts = gdf[column].value_counts()
            level_map: dict[Any, float] = {}
            ambiguous: dict[Any, str] = {}
            for value in gdf[column].dropna().unique():
                covered: set[str] = set()
                for verdi in verdier_of(name, value, variabel):
                    if verdi in spec.not_realized:
                        continue
                    if verdi in spec.level_by_verdi:
                        covered.add(verdi)
                    else:
                        key = (variabel, column, verdi)
                        uncovered[key] = uncovered.get(key, 0) + int(counts[value])
                found = {spec.level_by_verdi[v] for v in covered}
                if len(found) == 1:
                    level_map[value] = float(found.pop())
                elif found:
                    level_map[value] = np.nan
                    ambiguous[value] = "".join(sorted(covered))
            has_info = gdf[column].isin(list(level_map))
            level[has_info] = gdf[column].map(level_map)[has_info].astype("float32")
            source[has_info] = name
            ambiguous_by_source[name] = ambiguous

        excluded = _not_applicable(gdf, spec.not_applicable)
        level[excluded] = np.nan
        source[excluded] = None
        levels[variabel] = level
        sources[variabel] = source

        by_source = source.value_counts().to_dict()
        n_ambiguous = int((source.notna() & level.isna()).sum())
        logger.info(
            f"{variabel}: {int(source.notna().sum()):,} rows with information "
            f"({', '.join(f'{s}: {by_source.get(s, 0):,}' for s in LM_SOURCES)}), "
            f"{n_ambiguous:,} ambiguous across levels -> NaN"
        )
        if report is not None:
            ambiguous_sets = {}
            for name, column in LM_SOURCES.items():
                mask = source.eq(name) & level.isna()
                if ambiguous_by_source.get(name) and mask.any():
                    set_counts = gdf.loc[mask, column].map(ambiguous_by_source[name]).value_counts()
                    ambiguous_sets[name] = {s: int(n) for s, n in set_counts.items()}
            report.setdefault("variables", {})[variabel] = {
                "rows_with_info": int(source.notna().sum()),
                "by_source": {s: int(by_source.get(s, 0)) for s in LM_SOURCES},
                "ambiguous_rows": n_ambiguous,
                "ambiguous_candidate_sets": ambiguous_sets,
            }

    if uncovered:
        lines = [
            f"  {variabel}: trinn {verdi!r} from {column} ({count:,} rows)"
            for (variabel, column, verdi), count in sorted(uncovered.items())
        ]
        raise ValueError(
            "Observed trinn not covered by the recipe's levels: extend 'levels' or list them under "
            "'not_realized':\n" + "\n".join(lines)
        )
    return levels, sources


def _reconcile_lm_by_geometry(
    gdf: gpd.GeoDataFrame,
    levels: pd.DataFrame,
    sources: pd.DataFrame,
    variables: dict[str, LmVariable],
    temporal_policy: str | None,
    report: dict[str, Any] | None = None,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, pd.DataFrame]:
    """Collapse rows on one geometry (``geometry_hash``) to one row per geometry.

    Per variabel: rows without a value are outvoted by rows with one, agreeing
    rows collapse, disagreeing rows go to the latest survey under
    ``temporal_policy: latest`` and are NaN otherwise. A row whose hovedtype the
    variabel does not apply to makes the variabel NaN for the whole geometry.
    The source is the strongest one backing the kept level.
    """
    if "geometry_hash" not in gdf.columns:
        logger.warning("No geometry_hash column, rows on one geometry are not reconciled")
        return gdf, levels, sources
    hashes = gdf["geometry_hash"]
    keep = ~hashes.duplicated()
    if keep.all():
        return gdf, levels, sources

    dates = None
    if temporal_policy == "latest":
        if "survey_date" in gdf.columns:
            dates = parse_survey_dates(gdf["survey_date"])
        else:
            logger.warning("temporal_policy 'latest' set but no survey_date column: conflicts stay unresolved")

    source_rank = {name: rank for rank, name in enumerate(LM_SOURCES)}
    kept_hashes = hashes[keep]
    out_levels = pd.DataFrame(index=gdf.index[keep])
    out_sources = pd.DataFrame(index=gdf.index[keep])
    for variabel in levels.columns:
        known = pd.DataFrame(
            {"hash": hashes, "level": levels[variabel], "rank": sources[variabel].map(source_rank)}
        ).dropna(subset=["level"])
        grouped = known.groupby("hash")["level"]
        resolved = grouped.first()
        n_levels = grouped.nunique()
        conflict_hashes = n_levels[n_levels > 1].index
        n_temporal = 0
        conflicts: list[dict[str, Any]] = []
        for geom_hash, sub in known[known["hash"].isin(conflict_hashes)].groupby("hash"):
            winner = _latest_winner(dates.loc[sub.index], sub["level"]) if dates is not None else None
            resolved.loc[geom_hash] = np.nan if winner is None else winner[0]
            n_temporal += winner is not None
            if report is not None:
                record: dict[str, Any] = {
                    "geometry_hash": geom_hash,
                    "levels": sorted(float(x) for x in sub["level"].unique()),
                    "resolution": "nan" if winner is None else f"latest_wins:{winner[0]:g}",
                }
                for key, column in [("datasets", "dataset_id"), ("registration_ids", "registration_id")]:
                    if column in gdf.columns:
                        record[key] = sorted(str(v) for v in gdf.loc[sub.index, column].dropna().unique())
                if dates is not None:
                    record["survey_dates"] = sorted(str(d.date()) for d in dates.loc[sub.index].dropna().unique())
                conflicts.append(record)
        if len(conflict_hashes):
            logger.info(
                f"{variabel}: {len(conflict_hashes):,} geometries with conflicting levels, {n_temporal:,} resolved "
                f"by the latest survey date, {len(conflict_hashes) - n_temporal:,} set to NaN"
            )

        not_applicable = hashes[_not_applicable(gdf, variables[variabel].not_applicable)].unique()
        blanked = resolved.index.intersection(not_applicable)
        resolved.loc[blanked] = np.nan
        if len(blanked):
            logger.info(f"{variabel}: {len(blanked):,} geometries set to NaN, a sibling's hovedtype is not applicable")
        if report is not None:
            report.setdefault("variables", {}).setdefault(variabel, {})["geometry_conflicts"] = {
                "n_conflicting_geometries": len(conflict_hashes),
                "n_resolved_temporally": n_temporal,
                "conflicts": conflicts,
                "n_not_applicable_geometries": len(blanked),
            }

        known["resolved"] = known["hash"].map(resolved)
        rank_by_hash = known[known["level"] == known["resolved"]].groupby("hash")["rank"].min()
        out_levels[variabel] = kept_hashes.map(resolved).astype("float32")
        out_sources[variabel] = kept_hashes.map(rank_by_hash).map({r: name for name, r in source_rank.items()})

    n_collapsed = int((~keep).sum())
    if report is not None:
        report["collapsed_duplicate_geometry_rows"] = n_collapsed
    logger.info(f"Collapsed {n_collapsed:,} rows on identical geometries ({int(keep.sum()):,} rows remain)")
    return gdf[keep], out_levels, out_sources


def encode_lm_ordinal(
    gdf: gpd.GeoDataFrame,
    target_config: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
) -> tuple[gpd.GeoDataFrame, list[str]]:
    """Encode LM variabler as ordinal levels (target type ``lm_ordinal``).

    The target's ``variables`` block declares the variabler and how their trinn
    lump into levels (see :func:`parse_lm_variables`). Each row's level comes
    from the strongest source that says anything (:func:`_resolve_lm_values`),
    named in a ``<variabel>_source`` column; ``constraints`` blank combinations
    that cannot co-occur. ``onehot: true`` adds one ``<variabel>_L<level>``
    column per level (1.0/0.0; all 0.0 where the variabel has no value).

    Row policies: ``min_coverage_pct`` drops positives with a known lower
    coverage; ``drop_mosaics: true`` drops geometries carrying more than one
    hovedtype; rows on one geometry collapse to one with reconciled values
    (``temporal_policy: latest`` resolves dated conflicts); rows without a
    value for any variabel, negative rows among them, are dropped.

    Returns:
        Tuple of (encoded GeoDataFrame, list of ordinal label column names).
    """
    temporal_policy = _validate_temporal_policy(target_config)
    variables = parse_lm_variables(target_config)
    constraints = _parse_lm_constraints(target_config, variables)
    for column in LM_SOURCES.values():
        if column not in gdf.columns:
            logger.warning(f"Column {column} missing: that source contributes nothing")

    gdf = _filter_min_coverage(gdf, target_config, report)
    if (target_config or {}).get("drop_mosaics"):
        gdf = _drop_mosaics(gdf, report)
    levels, sources = _resolve_lm_values(gdf, variables, report)
    gdf, levels, sources = _reconcile_lm_by_geometry(gdf, levels, sources, variables, temporal_policy, report)
    _apply_lm_constraints(levels, sources, constraints, report)

    informative = levels.notna().any(axis=1)
    if report is not None:
        report["rows_dropped_no_info"] = int((~informative).sum())
    if not informative.all():
        logger.info(f"Dropped {int((~informative).sum()):,} rows without a value for any variabel (negatives included)")
        gdf, levels, sources = gdf[informative], levels[informative], sources[informative]

    gdf = gdf.copy()
    for variabel in variables:
        gdf[variabel] = levels[variabel]
        gdf[lm_source_column(variabel)] = sources[variabel]
    if (target_config or {}).get("onehot"):
        for variabel, spec in variables.items():
            for level in range(max(spec.level_by_verdi.values()) + 1):
                gdf[lm_level_column(variabel, level)] = (levels[variabel] == level).astype("float64")
    logger.info(f"Added {len(variables)} ordinal label columns with their _source columns")
    return gdf, list(variables)
