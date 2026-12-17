"""Overlap resolution between the polygons of an ML dataset (ml-dataset command)."""

from __future__ import annotations

from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger

from naturkart.nin.utils import geometry_hash_column, parse_survey_dates


def overlap_summary(gdf: gpd.GeoDataFrame, label_cols: list[str], top_n: int = 10) -> dict:
    """Quantify partial polygon overlaps and label disagreement.

    Byte-identical geometries and zero-area touching are excluded — only
    genuine partial overlaps count. Runs on the final export rows, so after
    resolve_overlaps it should report (near) zero; without it, it measures
    how much area carries more than one label.
    """
    label_cols = [c for c in label_cols if c in gdf.columns]
    empty = {
        "n_overlap_pairs": 0,
        "overlap_area_km2": 0.0,
        "pct_of_total_area": 0.0,
        "n_label_disagree_pairs": 0,
        "disagree_area_km2": 0.0,
        "by_dataset_pair": [],
    }
    if len(gdf) < 2:
        return empty

    g = gdf.reset_index(drop=True)
    geoms = g.geometry.values
    pairs = gpd.sjoin(g[[g.geometry.name]], g[[g.geometry.name]], predicate="intersects")
    pairs = pairs[pairs.index < pairs["index_right"]]
    if pairs.empty:
        return empty
    left = pairs.index.to_numpy()
    right = pairs["index_right"].to_numpy()
    distinct = ~shapely.equals(geoms[left], geoms[right])
    areas = shapely.area(shapely.intersection(geoms[left], geoms[right]))
    keep = distinct & (areas > 1e-6)
    if not keep.any():
        return empty
    left, right, areas = left[keep], right[keep], areas[keep]

    if label_cols:
        labels = g[label_cols].to_numpy(dtype="float64")
        disagree = (~np.isclose(labels[left], labels[right], equal_nan=True)).any(axis=1)
    else:
        disagree = np.zeros(len(left), dtype=bool)

    total_area = float(shapely.area(geoms).sum())
    ds = g["dataset_id"].astype(str).to_numpy()
    per_pair = pd.DataFrame(
        {
            "pair": [";".join(sorted((a, b))) for a, b in zip(ds[left], ds[right])],
            "area": areas,
            "disagree": disagree,
        }
    )
    by_pair = (
        per_pair.groupby("pair")
        .agg(
            n_pairs=("area", "size"),
            area_km2=("area", "sum"),
            n_disagree=("disagree", "sum"),
        )
        .sort_values("area_km2", ascending=False)
    )
    by_pair["area_km2"] = (by_pair["area_km2"] / 1e6).round(3)
    return {
        "n_overlap_pairs": len(left),
        "overlap_area_km2": round(float(areas.sum()) / 1e6, 3),
        "pct_of_total_area": round(float(areas.sum()) / total_area * 100, 2) if total_area else 0.0,
        "n_label_disagree_pairs": int(disagree.sum()),
        "disagree_area_km2": round(float(areas[disagree].sum()) / 1e6, 3),
        "by_dataset_pair": [
            {
                "pair": pair,
                "n_pairs": int(row["n_pairs"]),
                "area_km2": float(row["area_km2"]),
                "n_disagree": int(row["n_disagree"]),
            }
            for pair, row in by_pair.head(top_n).iterrows()
        ],
    }


DROP_LOSER_MIN_FRACTION = 0.10
DROP_LOSER_MIN_M2 = 100.0
# Columns of both polygons recorded per disagreeing overlap (when present)
OVERLAP_LOG_COLUMNS = (
    "polygon_id",
    "dataset_id",
    "source_batch",
    "nin3_hovedtype",
    "kept_by_review",
    "survey_date",
)


def resolve_overlaps(
    gdf: gpd.GeoDataFrame,
    strategy: Literal["keep_larger", "keep_first", "dataset_priority"] = "dataset_priority",
    verbose: bool = False,
    max_iterations: int = 10,
    min_area_m2: float = 1.0,
    label_cols: list[str] | None = None,
    conflict_policy: Literal["drop_area", "priority", "drop_polygons", "drop_loser"] = "drop_area",
    conflict_change_years: float | None = 5.0,
    report: dict | None = None,
    change_exempt_col: str | None = None,
) -> gpd.GeoDataFrame:
    """
    Resolve overlapping geometries using priority-based difference operations.

    Uses geometry.difference() with robust cleanup to handle overlaps while
    filtering out invalid geometries (lines, points) and tiny slivers.

    Only works with projected CRS (e.g., UTM).

    Overlaps whose ``label_cols`` values DISAGREE are contradictions rather
    than mere boundary redundancy, and follow ``conflict_policy``:

    - ``drop_area`` (default): the contested intersection is removed from
      both polygons — no training signal from ground the surveys dispute.
    - ``priority``: the priority winner takes the area.
    - ``drop_polygons``: both polygons are discarded entirely.
    - ``drop_loser``: the lower-priority polygon is discarded entirely and
      the winner stays intact. Two exceptions trim the loser instead: both
      polygons come from the same dataset (e.g. two segmentations of one
      survey), or the overlap is a sliver (below ``DROP_LOSER_MIN_FRACTION``
      of the loser's area and below ``DROP_LOSER_MIN_M2``). Drops are applied
      in priority order, so a dropped polygon cannot drop others.

    ``conflict_change_years``: when both surveys carry known dates at least
    this many years apart, the disagreement is treated as real nature change
    instead of a contradiction and the most recent survey wins (under
    ``drop_loser`` the older polygon is then the loser). Set to None to
    disable the exception.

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
        label_cols: Encoded label columns used to detect disagreement
        conflict_policy: How to treat disagreeing overlaps
        conflict_change_years: Date gap above which disagreement counts as change
        report: Optional dict; receives conflict counts and the transition
            table (``overlap_conflicts``) and one record per disagreeing
            overlap - loser, winner, reason, action (``overlap_log``)
        change_exempt_col: Boolean column; a row with True never loses as the
            older survey of a nature change (e.g. polygons an expert review
            confirmed on recent imagery) - such pairs follow the priority

    Returns:
        GeoDataFrame with resolved overlaps
    """
    if len(gdf) == 0:
        return gdf

    if gdf.crs is None:
        raise ValueError("GeoDataFrame must have a CRS defined for overlap resolution")
    if not gdf.crs.is_projected:
        raise ValueError(
            f"GeoDataFrame must have a projected CRS (e.g., UTM) for overlap resolution. "
            f"Current CRS is {gdf.crs}, which is geographic. "
            f"Area calculations in square meters require projected coordinates."
        )

    if conflict_policy not in ("drop_area", "priority", "drop_polygons", "drop_loser"):
        raise ValueError(
            f"Unsupported overlap_conflict_policy {conflict_policy!r} "
            "(supported: 'drop_area', 'priority', 'drop_polygons', 'drop_loser')"
        )

    result_gdf = gdf.copy()
    result_gdf = result_gdf.reset_index(drop=True)

    label_cols = [c for c in (label_cols or []) if c in result_gdf.columns]
    conflict_stats = {
        "policy": conflict_policy,
        "change_years": conflict_change_years,
        "n_conflict_pairs": 0,
        "n_resolved_as_change": 0,
        "n_polygons_dropped": 0,
        "conflict_area_km2": 0.0,
        "change_area_km2": 0.0,
        "n_change_exempt": 0,
        "transitions": {},
    }
    log_columns = [c for c in OVERLAP_LOG_COLUMNS if c in result_gdf.columns]
    overlap_log: list[dict] = []

    # Iterative resolution - keep resolving until no more overlaps or max iterations reached
    iteration = 0

    for iteration in range(max_iterations):
        # Find all overlapping pairs. 'intersects' + area filter instead of
        # the 'overlaps' predicate, which misses containment (a polygon fully
        # inside another never registers as 'overlaps').
        overlaps = result_gdf.sjoin(result_gdf, predicate="intersects", how="inner")
        overlaps = overlaps[overlaps.index < overlaps["index_right"]]
        if len(overlaps) > 0:
            geoms = result_gdf.geometry.values
            left = overlaps.index.to_numpy()
            right = overlaps["index_right"].to_numpy()
            # Identical geometries are reconciled at encoding time (geometry_hash)
            # and must not trim each other; touching neighbours are not overlaps.
            distinct = ~shapely.equals(geoms[left], geoms[right])
            inter_area = shapely.area(shapely.intersection(geoms[left], geoms[right]))
            overlaps = overlaps[distinct & (inter_area > 1e-6)]

        if len(overlaps) == 0:
            if verbose:
                if iteration == 0:
                    logger.info("  No overlaps found")
                else:
                    logger.info(f"  All overlaps resolved after {iteration} iteration(s)")
            break

        if verbose:
            if iteration == 0:
                logger.info(f"  Found {len(overlaps)} overlapping pairs, resolving iteratively...")
            logger.info(f"  Iteration {iteration + 1}: Processing {len(overlaps)} overlaps")

        geometry_priorities = _calculate_geometry_priorities(result_gdf, strategy)

        # Disagreeing overlaps are contradictions, not boundary redundancy
        labels = result_gdf[label_cols].to_numpy(dtype="float64") if label_cols else None
        dates = parse_survey_dates(result_gdf["survey_date"]) if "survey_date" in result_gdf.columns else None
        describe = (
            result_gdf["nin3_hovedtype"].astype(str).to_numpy() if "nin3_hovedtype" in result_gdf.columns else None
        )

        dataset_ids = result_gdf["dataset_id"].to_numpy() if "dataset_id" in result_gdf.columns else None
        exempt = (
            result_gdf[change_exempt_col].fillna(False).astype(bool).to_numpy()
            if change_exempt_col and change_exempt_col in result_gdf.columns
            else None
        )
        # (winner, loser, contested m², reason, action) per disagreeing overlap
        pending: list[tuple[int, int, float, str, str]] = []

        # (row to trim, row whose geometry is cut out of it)
        trims: list[tuple[int, int]] = []
        rows_to_drop: set[int] = set()
        # (winner priority, winner, loser) for drop_loser
        drop_candidates: list[tuple[float, int, int]] = []

        for idx, row in overlaps.iterrows():
            left_idx = idx
            right_idx = int(row["index_right"])

            left_priority = geometry_priorities[left_idx]
            right_priority = geometry_priorities[right_idx]

            conflict = labels is not None and not np.allclose(labels[left_idx], labels[right_idx], equal_nan=True)
            if conflict:
                left_geom = result_gdf.loc[left_idx, "geometry"]
                right_geom = result_gdf.loc[right_idx, "geometry"]
                contested = left_geom.intersection(right_geom)
                gap_years = None
                if dates is not None:
                    d_left, d_right = dates.iloc[left_idx], dates.iloc[right_idx]
                    if pd.notna(d_left) and pd.notna(d_right):
                        gap_years = abs((d_left - d_right).days) / 365.25

                is_change = (
                    conflict_change_years is not None and gap_years is not None and gap_years >= conflict_change_years
                )
                if is_change and exempt is not None:
                    older_idx = left_idx if dates.iloc[left_idx] <= dates.iloc[right_idx] else right_idx
                    if exempt[older_idx]:
                        is_change = False
                        conflict_stats["n_change_exempt"] += 1
                conflict_stats["n_conflict_pairs"] += 1
                if describe is not None:
                    older, newer = left_idx, right_idx
                    if dates is not None and gap_years is not None:
                        older, newer = (
                            (left_idx, right_idx)
                            if dates.iloc[left_idx] <= dates.iloc[right_idx]
                            else (right_idx, left_idx)
                        )
                    key = f"{describe[older]} -> {describe[newer]}"
                    entry = conflict_stats["transitions"].setdefault(
                        key,
                        {
                            "n_pairs": 0,
                            "area_km2": 0.0,
                            "n_as_change": 0,
                            "median_gap_years": [],
                        },
                    )
                    entry["n_pairs"] += 1
                    entry["area_km2"] += contested.area / 1e6
                    entry["n_as_change"] += int(is_change)
                    if gap_years is not None:
                        entry["median_gap_years"].append(gap_years)

                if is_change:
                    # A gap of at least `conflict_change_years` counts as nature change,
                    # not a contradiction: the most recent survey wins.
                    conflict_stats["n_resolved_as_change"] += 1
                    conflict_stats["change_area_km2"] += contested.area / 1e6
                    keep_idx, lose_idx = (
                        (left_idx, right_idx)
                        if dates.iloc[left_idx] >= dates.iloc[right_idx]
                        else (right_idx, left_idx)
                    )
                else:
                    conflict_stats["conflict_area_km2"] += contested.area / 1e6
                    keep_idx, lose_idx = (
                        (left_idx, right_idx) if left_priority < right_priority else (right_idx, left_idx)
                    )
                if conflict_policy == "drop_loser":
                    loser_area = result_gdf.loc[lose_idx, "geometry"].area
                    same_dataset = dataset_ids is not None and dataset_ids[left_idx] == dataset_ids[right_idx]
                    sliver = (
                        contested.area < DROP_LOSER_MIN_FRACTION * loser_area and contested.area < DROP_LOSER_MIN_M2
                    )
                    reason = "change" if is_change else "ranking"
                    if same_dataset or sliver:
                        trims.append((lose_idx, keep_idx))
                        action = "trimmed (same dataset)" if same_dataset else "trimmed (sliver)"
                    else:
                        drop_candidates.append((geometry_priorities[keep_idx], keep_idx, lose_idx))
                        action = "drop"
                    pending.append((keep_idx, lose_idx, contested.area, reason, action))
                    continue
                if is_change:
                    trims.append((lose_idx, keep_idx))
                    pending.append((keep_idx, lose_idx, contested.area, "change", "trimmed"))
                    continue
                if conflict_policy == "drop_polygons":
                    rows_to_drop.update((left_idx, right_idx))
                    pending.append((keep_idx, lose_idx, contested.area, "ranking", "both dropped"))
                    continue
                if conflict_policy == "drop_area":
                    # Neither survey can claim the contested ground
                    trims += [(left_idx, right_idx), (right_idx, left_idx)]
                    pending.append((keep_idx, lose_idx, contested.area, "ranking", "both trimmed"))
                    continue
                pending.append((keep_idx, lose_idx, contested.area, "ranking", "trimmed"))
                # conflict_policy == 'priority' falls through to the normal trim

            # Lower priority value = higher priority = keep this one
            if left_priority < right_priority:
                trims.append((right_idx, left_idx))
            else:
                trims.append((left_idx, right_idx))

        # Most trusted winners first: a polygon dropped by a better one no
        # longer drops anything itself
        dropped_losers: set[int] = set()
        for _, keep_idx, lose_idx in sorted(drop_candidates):
            if keep_idx not in dropped_losers:
                dropped_losers.add(lose_idx)
        conflict_stats["n_polygons_dropped"] += len(dropped_losers)
        rows_to_drop |= dropped_losers

        for keep_idx, lose_idx, area, reason, action in pending:
            if action == "drop":
                action = "dropped" if lose_idx in dropped_losers else "spared (winner dropped)"
            record = {
                "iteration": iteration + 1,
                "reason": reason,
                "action": action,
                "contested_m2": round(float(area), 1),
            }
            for col in log_columns:
                record[f"loser_{col}"] = result_gdf.at[lose_idx, col]
                record[f"winner_{col}"] = result_gdf.at[keep_idx, col]
            overlap_log.append(record)

        geometries_to_modify = {}
        for target, other in trims:
            if target in rows_to_drop or other in rows_to_drop:
                continue
            geometries_to_modify[target] = geometries_to_modify.get(
                target, result_gdf.loc[target, "geometry"]
            ).difference(result_gdf.loc[other, "geometry"])

        for idx, new_geom in geometries_to_modify.items():
            result_gdf.loc[idx, "geometry"] = _clean_geometry(new_geom)

        valid_mask = (
            result_gdf.geometry.notna()
            & result_gdf.geometry.is_valid
            & ~result_gdf.geometry.is_empty
            & (result_gdf.geometry.area >= min_area_m2)
        )
        if rows_to_drop:
            valid_mask &= ~result_gdf.index.isin(rows_to_drop)

        removed_count = (~valid_mask).sum()
        if removed_count > 0 and verbose:
            logger.info(f"    Removed {removed_count} invalid/tiny geometries (< {min_area_m2} m²)")

        result_gdf = result_gdf[valid_mask].reset_index(drop=True)

        if verbose:
            logger.info(f"    Modified {len(geometries_to_modify)} geometries")

    if verbose and iteration == max_iterations - 1:
        logger.warning(f"  Warning: Reached maximum iterations ({max_iterations}), some overlaps may remain")

    # Trimming changed geometries — hashes must follow, or downstream
    # geometry_hash grouping silently refers to pre-trim shapes
    if "geometry_hash" in result_gdf.columns:
        result_gdf["geometry_hash"] = geometry_hash_column(result_gdf.geometry)

    conflict_stats["conflict_area_km2"] = round(conflict_stats["conflict_area_km2"], 3)
    conflict_stats["change_area_km2"] = round(conflict_stats["change_area_km2"], 3)
    conflict_stats["transitions"] = [
        {
            "transition": key,
            "n_pairs": entry["n_pairs"],
            "area_km2": round(entry["area_km2"], 3),
            "n_as_change": entry["n_as_change"],
            "n_contradiction": entry["n_pairs"] - entry["n_as_change"],
            "median_gap_years": round(float(np.median(entry["median_gap_years"])), 1)
            if entry["median_gap_years"]
            else None,
        }
        for key, entry in sorted(
            conflict_stats["transitions"].items(),
            key=lambda kv: -kv[1]["area_km2"],
        )
    ]
    if conflict_stats["n_conflict_pairs"]:
        logger.warning(
            f"  {conflict_stats['n_conflict_pairs']:,} overlapping pairs disagreed "
            f"on labels: {conflict_stats['n_resolved_as_change']:,} treated as "
            f"nature change (latest wins), the rest handled by "
            f"'{conflict_policy}' ({conflict_stats['conflict_area_km2']} km²); "
            f"{conflict_stats['n_polygons_dropped']:,} polygons dropped whole"
        )
    if report is not None:
        report["overlap_conflicts"] = conflict_stats
        report["overlap_log"] = overlap_log

    return result_gdf


def _clean_geometry(geom):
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

    if isinstance(geom, (Polygon, MultiPolygon)):
        if geom.is_valid and not geom.is_empty:
            return geom
        return None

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

    return None


def _calculate_geometry_priorities(
    gdf: gpd.GeoDataFrame,
    strategy: Literal["keep_larger", "keep_first", "dataset_priority"],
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
        if "source_dataset_id" not in gdf.columns:
            raise ValueError("dataset_priority strategy requires 'source_dataset_id' column")

        # Dataset rank must dominate: epoch seconds are ~2e9, so the rank step
        # has to be far larger than that for survey_date to stay a tiebreaker
        # within a dataset (newer = kept; undated rows fall back to index).
        rank_step = 1e12
        priority = gdf["source_dataset_id"].to_numpy(dtype="float64") * rank_step
        if "source_batch_rank" in gdf.columns:
            # between dataset rank and survey date; allows 100 ranked batches
            priority += gdf["source_batch_rank"].to_numpy(dtype="float64") * 1e10
        tiebreak = pd.Series(gdf.index, index=gdf.index, dtype="float64")
        if "survey_date" in gdf.columns:
            dates = parse_survey_dates(gdf["survey_date"])
            seconds = dates.astype("int64") / 1e9
            tiebreak = tiebreak.where(dates.isna(), -seconds)
        priorities = dict(zip(gdf.index, priority + tiebreak.to_numpy()))

    elif strategy == "keep_larger":
        # Priority based on area (larger = lower priority value = higher priority)
        for idx in gdf.index:
            geom = gdf.loc[idx, "geometry"]
            priorities[idx] = -geom.area

    elif strategy == "keep_first":
        # Priority based on index (lower index = higher priority)
        for idx in gdf.index:
            priorities[idx] = idx

    return priorities
