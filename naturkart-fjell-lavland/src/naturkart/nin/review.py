"""Optional expert review verdicts, applied when harmonized datasets are combined.

A reviews directory holds one sub-directory per review with a
``verdicts.parquet``: one row per reviewed polygon with ``polygon_id`` (as in
the harmonized data), ``qa_verdict`` (``keep``, ``discard`` or ``unsure``)
and optionally ``qa_suggested_hovedtype``. An optional ``review.yaml`` next
to it may set ``on_suggestion: relabel`` (a discard that suggests a hovedtype
relabels the polygon instead of dropping it) and
``select: {from_reviews: [{review: <name>, verdicts: [unsure]}]}`` (this
review settles the unsure verdicts of another one). A question review (a
``question`` block, see :func:`review_question`) also carries
``qa_variabeltrinn``: the answered trinn of one LM variabel, along which a
kept polygon's KLE and grunntype move.

Without reviews nothing is applied, except that batches flagged
``requires_review`` stay out of the combined dataset: they enter only with a
``keep`` verdict.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import click
import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import yaml
from loguru import logger

from naturkart.nin.codes.lookup_tables import load_nin3_hierarchy, load_nin3_variabel_definitions
from naturkart.nin.codes.variabel_moves import move_along_variabel, type_name
from naturkart.nin.codes.variabeltrinn import decode as decode_variabeltrinn
from naturkart.nin.raw_sources import (
    EXPERT_VERIFIED_COLUMN,
    REQUIRES_REVIEW_COLUMN,
)

VERDICTS = ("keep", "discard", "unsure")
# what load_verdicts carries per verdict
VERDICT_FIELDS = ("qa_verdict", "qa_suggested_hovedtype", "qa_variabeltrinn")
# What a suggested hovedtype does at combine: drop the polygon, or keep it
# under the suggested type.
ON_SUGGESTION = ("discard", "relabel")

KEPT_BY_REVIEW_COLUMN = "kept_by_review"
RELABELLED_COLUMN = "relabelled_by_review"
KLE_CHANGED_COLUMN = "kle_changed_by_review"
REGISTERED_BEFORE_COLUMN = "registered_before_review"

# Water masses are registered as whole hovedtypegrupper, so a reviewer's
# "this is water" names the group
RELABEL_GROUPS = ("NA-F", "NA-S")


def suggestion_policy(config: dict[str, Any]) -> str:
    """``on_suggestion``: discard (default) or relabel."""
    policy = config.get("on_suggestion", "discard")
    if policy not in ON_SUGGESTION:
        raise click.ClickException(f"on_suggestion must be one of {ON_SUGGESTION}, not {policy!r}")
    return policy


def review_question(config: dict[str, Any]) -> dict[str, Any] | None:
    """The optional ``question`` block of a review config: the LM variabel the slides ask about and the answers,
    each a list of its trinn or ``discard``::

        question:
          variabel: LM-SV
          answers:
            moderat snøleie (ab): [a, b]
            seint snøleie (cd): [c, d]
            ikke snøleie: discard

    Returns ``{"variabel", "answers": {label: frozenset(verdier)}, "discard_answers": [label, ...], "buttons":
    [label, ...]}``, or None for a review of the class. Answers may not share a trinn, and at least one is a trinn
    list; a ``discard`` answer turns the slide into a discard."""
    question = config.get("question")
    if question is None:
        return None
    if not isinstance(question, dict) or set(question) != {"variabel", "answers"}:
        raise click.ClickException("question: needs exactly 'variabel' and 'answers'")
    variabel = question["variabel"]
    definitions = load_nin3_variabel_definitions()
    if variabel not in definitions:
        raise click.ClickException(f"question: unknown variabel {variabel!r}")
    domain = [t["verdi"] for t in definitions[variabel]["trinn"]]
    answers = question["answers"]
    if not isinstance(answers, dict) or not answers:
        raise click.ClickException("question.answers: needs at least one answer")
    parsed: dict[str, frozenset[str]] = {}
    discard: list[str] = []
    seen: dict[str, str] = {}
    for label, verdier in answers.items():
        label = str(label)
        if ";" in label or label in ("other", "unsure", "discard"):
            raise click.ClickException(f"question.answers: {label!r} may not contain ';' or be other/unsure/discard")
        if verdier == "discard":
            discard.append(label)
            continue
        if not isinstance(verdier, list) or not verdier:
            raise click.ClickException(f"question.answers: {label!r} needs a non-empty list of trinn or 'discard'")
        verdier = [str(v) for v in verdier]  # YAML reads trinn 0 as a number
        if unknown := [v for v in verdier if v not in domain]:
            raise click.ClickException(f"question.answers: {label!r} has trinn {unknown} outside {domain}")
        for v in verdier:
            if v in seen:
                raise click.ClickException(f"question.answers: trinn {v!r} is in both {seen[v]!r} and {label!r}")
            seen[v] = label
        parsed[label] = frozenset(verdier)
    if not parsed:
        raise click.ClickException("question.answers: needs at least one answer with a list of trinn")
    return {"variabel": variabel, "answers": parsed, "discard_answers": discard, "buttons": [str(a) for a in answers]}


def load_verdicts(reviews_dir: Path | None) -> pd.DataFrame:
    """Every verdict, one row per (review, polygon) with a verdict, with its
    suggested hovedtype, answered trinn (question reviews) and the review's
    ``on_suggestion`` policy.

    A review created to settle another review's unsure verdicts
    (``select.from_reviews`` with ``verdicts: [unsure]``) replaces those
    unsure verdicts for every polygon it answered; keep and discard verdicts
    are never replaced."""
    paths = sorted(reviews_dir.glob("*/verdicts.parquet")) if reviews_dir is not None and reviews_dir.is_dir() else []
    if not paths:
        return pd.DataFrame(columns=["polygon_id", *VERDICT_FIELDS, "review"])
    frames, resolves = [], []
    for path in paths:
        name = path.parent.name
        available = pq.read_schema(path).names
        frame = pd.read_parquet(path, columns=["polygon_id", *(c for c in VERDICT_FIELDS if c in available)])
        config_path = path.parent / "review.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {} if config_path.exists() else {}
        frames.append(
            frame.reindex(columns=["polygon_id", *VERDICT_FIELDS]).assign(
                review=name, on_suggestion=suggestion_policy(config)
            )
        )
        select = config.get("select") or {}
        for spec in select.get("from_reviews") or []:
            if "unsure" in (spec.get("verdicts") or []):
                resolves.append((name, spec["review"]))
    verdicts = pd.concat(frames, ignore_index=True).dropna(subset=["qa_verdict"])
    for resolver, target in resolves:
        answered = set(verdicts.loc[verdicts["review"] == resolver, "polygon_id"])
        settled = (
            (verdicts["review"] == target)
            & (verdicts["qa_verdict"] == "unsure")
            & verdicts["polygon_id"].isin(answered)
        )
        if settled.any():
            logger.info(f"{resolver}: settles {int(settled.sum()):,} unsure verdicts of {target}")
        verdicts = verdicts[~settled]
    return verdicts.reset_index(drop=True)


def _relabel_targets(verdicts: pd.DataFrame, gdf: pd.DataFrame) -> dict[str, str]:
    """polygon_id -> suggested hovedtype for polygons a review relabels.

    Only unambiguous cases: every discard of the polygon comes from reviews
    with ``on_suggestion: relabel`` and suggests one and the same hovedtype
    of the hierarchy, no review is unsure, and the polygon is a single
    registration (a mosaic has no single type to replace). Anything else
    stays a plain discard."""
    hovedtyper = {ht for htg in load_nin3_hierarchy().values() for ht in htg["hovedtyper"]} | set(RELABEL_GROUPS)
    discards = verdicts[verdicts["qa_verdict"] == "discard"]
    unsure = set(verdicts.loc[verdicts["qa_verdict"] == "unsure", "polygon_id"])
    rows = gdf["polygon_id"].value_counts()
    targets = {}
    not_applicable = []
    for pid, group in discards.groupby("polygon_id"):
        suggested = group["qa_suggested_hovedtype"].fillna("").str.strip()
        if (
            (group["on_suggestion"] == "relabel").all()
            and suggested.nunique() == 1
            and suggested.iloc[0] in hovedtyper
            and pid not in unsure
            and rows.get(pid, 0) == 1
        ):
            targets[pid] = suggested.iloc[0]
        elif (group["on_suggestion"] == "relabel").any() and (~suggested.isin(["", "other"])).any():
            # a plain discard (no class, or 'other' without one) is meant as one
            not_applicable.append(pid)
    if not_applicable:
        logger.warning(
            f"{len(not_applicable):,} suggested relabels not applicable (reviews "
            "disagree, one is unsure, or a mosaic) - discarded instead, e.g. "
            f"{not_applicable[:3]}"
        )
    return targets


def _apply_relabels(out: gpd.GeoDataFrame, relabel: dict[str, str]) -> gpd.GeoDataFrame:
    """Relabel to the suggested hovedtyper; the replaced values go to
    ``registered_before_review``, KLE and grunntype are cleared."""
    out[RELABELLED_COLUMN] = out["polygon_id"].isin(relabel)
    out[REGISTERED_BEFORE_COLUMN] = None
    hierarchy = load_nin3_hierarchy()
    names = {code: ht["long_name"] for htg in hierarchy.values() for code, ht in htg["hovedtyper"].items()} | {
        code: hierarchy[code]["long_name"] for code in RELABEL_GROUPS
    }
    type_columns = ("nin3_hovedtype", "nin3_kle", "nin3_grunntype")
    for idx in out.index[out[RELABELLED_COLUMN]]:
        before = [f"{c}={out.at[idx, c]}" for c in type_columns if c in out.columns and pd.notna(out.at[idx, c])]
        new = relabel[out.at[idx, "polygon_id"]]
        out.at[idx, "nin3_hovedtype"] = new
        out.at[idx, "nin3_hovedtype_name"] = names.get(new)
        for c in ("nin3_kle", "nin3_grunntype"):
            for col in (c, f"{c}_name"):
                if col in out.columns:
                    out.at[idx, col] = None
        out.at[idx, REGISTERED_BEFORE_COLUMN] = ";".join(dict.fromkeys(before))
    return out


def _drop_contradicted_trinn(out: gpd.GeoDataFrame, idx: Any, allowed: dict[str, frozenset[str]]) -> str | None:
    """Drop the recorded trinn of each variabel in ``allowed`` that do not lie within it: a recorded trinn outranks
    the type in the LM labels, so it would overrule the review. Returns the old ``nin3_variabeltrinn`` if changed."""
    old = out.at[idx, "nin3_variabeltrinn"] if "nin3_variabeltrinn" in out.columns else None
    if not isinstance(old, str):
        return None
    recorded = decode_variabeltrinn(old)
    kept = {
        var: codes
        for var, codes in recorded.items()
        if var not in allowed or {c.rsplit("_", 1)[1] for c in codes} <= allowed[var]
    }
    if kept == recorded:
        return None
    out.at[idx, "nin3_variabeltrinn"] = ";".join("|".join(codes) for codes in kept.values()) or None
    return old


def _apply_answers(out: gpd.GeoDataFrame, verdicts: pd.DataFrame) -> tuple[gpd.GeoDataFrame, int]:
    """Move the KLE and grunntype of polygons a question review kept along the answered LM axis (see
    :func:`naturkart.nin.codes.variabel_moves.move_along_variabel`) and drop recorded trinn the answer contradicts;
    the replaced values go to ``registered_before_review``. Relabelled rows are left alone. Returns the frame and
    the number of codes no type of their family fits (left as registered)."""
    out[KLE_CHANGED_COLUMN] = False
    answered: dict[str, dict[str, set[str]]] = {}
    keeps = verdicts[(verdicts["qa_verdict"] == "keep") & verdicts["qa_variabeltrinn"].notna()]
    for pid, encoded in zip(keeps["polygon_id"], keeps["qa_variabeltrinn"], strict=True):
        for variabel, codes in decode_variabeltrinn(encoded).items():
            answered.setdefault(pid, {}).setdefault(variabel, set()).update(c.rsplit("_", 1)[1] for c in codes)
    unmovable = 0
    for idx in out.index[out["polygon_id"].isin(answered) & ~out[RELABELLED_COLUMN]]:
        changes = []
        for variabel, verdier in answered[out.at[idx, "polygon_id"]].items():
            reviewed = frozenset(verdier)
            for c in ("nin3_grunntype", "nin3_kle"):
                code = out.at[idx, c] if c in out.columns else None
                if not isinstance(code, str) or not code:
                    continue
                moved = move_along_variabel(code, variabel, reviewed)
                if moved is None:
                    unmovable += 1
                elif moved != code:
                    changes.append(f"{c}={code}")
                    out.at[idx, c] = moved
                    out.at[idx, f"{c}_name"] = type_name(moved)
            if (dropped := _drop_contradicted_trinn(out, idx, {variabel: reviewed})) is not None:
                changes.append(f"nin3_variabeltrinn={dropped}")
        if changes:
            out.at[idx, KLE_CHANGED_COLUMN] = True
            out.at[idx, REGISTERED_BEFORE_COLUMN] = ";".join(dict.fromkeys(changes))
    return out, unmovable


def _hold_out(gdf: pd.DataFrame, verdicts: pd.DataFrame, relabel: dict[str, str]) -> pd.Series:
    """Per row, why it stays out of the combined dataset: ``discarded`` (a
    review discarded it and none relabels it), ``unsure`` (a requires_review
    row a review was unsure about), ``awaiting`` (a requires_review row
    without any verdict); None for rows that stay."""
    by_verdict = {v: set(verdicts.loc[verdicts["qa_verdict"] == v, "polygon_id"]) for v in VERDICTS}
    discards = by_verdict["discard"] - set(relabel)
    flagged = gdf[REQUIRES_REVIEW_COLUMN].fillna(False).astype(bool)
    pid = gdf["polygon_id"]
    unsure = pid.isin(by_verdict["unsure"]) & ~pid.isin(discards)
    status = pd.Series(None, index=gdf.index, dtype=object)
    status[pid.isin(discards)] = "discarded"
    status[flagged & unsure] = "unsure"
    status[flagged & ~pid.isin(set().union(*by_verdict.values()))] = "awaiting"
    return status


def apply_review_verdicts(gdf: gpd.GeoDataFrame, reviews_dir: Path | None) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Apply expert reviews: drop what they reject and what unreviewed flagged
    batches hold, and relabel where they ask for it.

    A polygon with a ``discard`` verdict in any review is dropped - unless
    its reviews relabel it (``on_suggestion: relabel``, see
    :func:`_relabel_targets`): then it is kept under the suggested hovedtype,
    its KLE and grunntype cleared. A polygon whose batch has
    ``requires_review`` set is kept only with a ``keep`` (or relabel) verdict
    and no ``discard``/``unsure`` in any review. ``unsure`` on a trusted
    (unflagged) polygon drops nothing - "can't tell from imagery" does not
    overrule a registration that needs no review - and is counted as
    ``unsure_ignored``. A ``keep`` from a question review moves the KLE and
    grunntype along the answered LM axis (see :func:`_apply_answers`).

    Returns the filtered frame - with ``kept_by_review`` (keep or relabel
    verdict, no discard/unsure; or an ``expert_verified`` delivery),
    ``relabelled_by_review``, ``kle_changed_by_review`` and
    ``registered_before_review`` (the replaced values, ``column=value;...``) -
    and a per-batch summary (rows, discarded, awaiting_review, kept_by_review,
    unsure_ignored, relabelled, kle_changed).
    """
    if REQUIRES_REVIEW_COLUMN not in gdf.columns:
        raise click.ClickException(
            f"Column '{REQUIRES_REVIEW_COLUMN}' missing: re-harmonize with the current code before combining"
        )
    verdicts = load_verdicts(reviews_dir)
    if "on_suggestion" not in verdicts.columns:
        verdicts["on_suggestion"] = "discard"
    relabel = _relabel_targets(verdicts, gdf)
    by_verdict = {v: set(verdicts.loc[verdicts["qa_verdict"] == v, "polygon_id"]) for v in VERDICTS}
    discards = by_verdict["discard"] - set(relabel)
    kept = (by_verdict["keep"] | set(relabel)) - discards - by_verdict["unsure"]
    flagged = gdf[REQUIRES_REVIEW_COLUMN].fillna(False).astype(bool)
    verified = (
        gdf[EXPERT_VERIFIED_COLUMN].fillna(False).astype(bool)
        if EXPERT_VERIFIED_COLUMN in gdf.columns
        else pd.Series(False, index=gdf.index)
    )
    pid = gdf["polygon_id"]

    unsure = pid.isin(by_verdict["unsure"]) & ~pid.isin(discards)
    status = _hold_out(gdf, verdicts, relabel)
    discarded = status.isin(["discarded", "unsure"])
    awaiting = status == "awaiting"
    out = gdf[~(discarded | awaiting)].copy()
    out[KEPT_BY_REVIEW_COLUMN] = out["polygon_id"].isin(kept) | verified[out.index]
    out = _apply_relabels(out, relabel)
    out, unmovable = _apply_answers(out, verdicts)

    keys = ["dataset_id", "batch"]
    summary = (
        pd.DataFrame(
            {
                "dataset_id": gdf["dataset_id"],
                "batch": gdf["source_batch"],
                "rows": 1,
                "discarded": discarded.astype(int),
                "awaiting_review": awaiting.astype(int),
                KEPT_BY_REVIEW_COLUMN: ((pid.isin(kept) | verified) & ~discarded).astype(int),
                "unsure_ignored": (unsure & ~flagged).astype(int),
            }
        )
        .groupby(keys, dropna=False)
        .sum()
    )
    changed = (
        pd.DataFrame(
            {
                "dataset_id": out["dataset_id"],
                "batch": out["source_batch"],
                "relabelled": out[RELABELLED_COLUMN].astype(int),
                "kle_changed": out[KLE_CHANGED_COLUMN].astype(int),
            }
        )
        .groupby(keys, dropna=False)
        .sum()
    )
    summary = summary.join(changed).fillna(0).astype(int)
    counted = [c for c in summary.columns if c != "rows"]
    summary = summary[(summary[counted] > 0).any(axis=1)]
    logger.info(
        f"Expert reviews: dropped {int(discarded.sum()):,} discarded rows and "
        f"{int(awaiting.sum()):,} rows awaiting review in flagged batches; "
        f"{int((unsure & ~flagged).sum()):,} unsure verdicts on trusted rows ignored; "
        f"relabelled {int(out[RELABELLED_COLUMN].sum()):,}, moved the KLE/grunntype of "
        f"{int(out[KLE_CHANGED_COLUMN].sum()):,} rows along an answered LM axis"
    )
    if unmovable:
        logger.warning(
            f"{unmovable:,} answered LM values fit no type of the registration's family and were left as registered"
        )
    return out, summary.reset_index(level="batch")
