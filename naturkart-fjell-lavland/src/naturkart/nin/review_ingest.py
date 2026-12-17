"""Ingest a returned review: validate the deck's CSV exports against ``sent.gpkg`` and write ``verdicts.parquet``.

Exports are collected in ``<review>/returned/``, so partial returns can be ingested as they arrive; every export
there counts. Per reviewer the latest choice of a slide wins, across reviewers the stricter verdict (discard over
unsure over keep). ``verdicts.parquet`` holds one row per polygon sent, with the verdict of its slide (null where
none was given), in the columns :mod:`naturkart.nin.review` reads during ``nin combine``. A question review adds
``qa_choice`` (the answers) and ``qa_variabeltrinn``: the trinn of every answer a kept slide received (several
reviewers may answer differently), encoded as in ``nin3_variabeltrinn`` (``LM-SV_c|LM-SV_d``).
"""

from __future__ import annotations

import filecmp
import io
import shutil
from pathlib import Path
from typing import Any

import click
import geopandas as gpd
import pandas as pd
import yaml

from naturkart.nin.codes.lookup_tables import load_nin3_hierarchy, load_nin3_variabel_definitions
from naturkart.nin.review import RELABEL_GROUPS, VERDICTS, review_question
from naturkart.nin.review_deck import EXPORT_COLUMNS

STRICTNESS = {"keep": 0, "unsure": 1, "discard": 2}
VERDICT_COLUMNS = (
    "polygon_id",
    "dataset_id",
    "review_unit",
    "deck",
    "qa_verdict",
    "qa_suggested_hovedtype",
    "qa_comment",
    "reviewer",
    "review_name",
)
QUESTION_COLUMNS = ("qa_choice", "qa_variabeltrinn")


def read_export(path: Path) -> pd.DataFrame:
    """One CSV export of a deck; also read when a spreadsheet saved it with ';' as the separator."""
    text = path.read_text(encoding="utf-8-sig")
    for sep in (",", ";"):
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
        if {"polygon_ids", "qa_verdict"} <= set(df.columns):
            break
    else:
        raise click.ClickException(f"{path.name} is not a deck export (no polygon_ids and qa_verdict columns)")
    missing = [c for c in EXPORT_COLUMNS if c not in df.columns]
    if missing:
        raise click.ClickException(f"{path.name} is not a deck export (lacks {missing})")
    return df.assign(_file=path.name)


def _id_set(ids: str) -> str:
    return ";".join(sorted(i.strip() for i in ids.split(";")))


def _join(values: pd.Series) -> str | None:
    return "; ".join(sorted({v.strip() for v in values if isinstance(v, str) and v.strip()})) or None


def unit_verdicts(sent: gpd.GeoDataFrame, back: pd.DataFrame, question: dict[str, Any] | None = None) -> pd.DataFrame:
    """Validate export rows against ``sent`` and reduce them to one verdict per review unit; with a ``question``
    also its answers (``qa_choice``)."""
    units = sent.groupby("review_unit").agg(
        deck=("deck", "first"), polygon_ids=("polygon_id", lambda s: ";".join(sorted(s)))
    )
    unit = pd.to_numeric(back["review_unit"], errors="coerce")
    unknown = back.loc[~unit.isin(units.index), ["_file", "deck", "review_unit"]]
    if not unknown.empty:
        raise click.ClickException(f"Slides never sent in this review:\n{unknown.head().to_string(index=False)}")
    back = back.assign(review_unit=unit.astype(int))
    expected = units.reindex(back["review_unit"])
    wrong = (back["deck"].to_numpy() != expected["deck"].to_numpy()) | (
        back["polygon_ids"].map(_id_set).to_numpy() != expected["polygon_ids"].to_numpy()
    )
    if wrong.any():
        rows = back.loc[wrong, ["_file", "deck", "review_unit"]].head().to_string(index=False)
        raise click.ClickException(
            f"Rows whose deck or polygon_ids differ from what was sent (another review?):\n{rows}"
        )
    if question:
        choice = back["qa_choice"].str.strip()
        back.loc[choice.isin(question["discard_answers"]), "qa_verdict"] = "discard"
        odd = back.loc[(back["qa_verdict"] == "keep") & ~choice.isin(question["answers"])]
        if not odd.empty:
            rows = odd[["_file", "review_unit", "qa_choice"]].head().to_string(index=False)
            raise click.ClickException(
                f"Kept slides without an answer of the question ({question['buttons']}):\n{rows}"
            )
    bad = back.loc[~back["qa_verdict"].isin(VERDICTS), ["_file", "review_unit", "qa_verdict"]]
    if not bad.empty:
        raise click.ClickException(f"Rows without a verdict of {VERDICTS}:\n{bad.head().to_string(index=False)}")
    known = {code for group in load_nin3_hierarchy().values() for code in group["hovedtyper"]} | set(RELABEL_GROUPS)
    suggested = back["qa_suggested_hovedtype"].str.strip()
    odd = back.loc[(suggested != "") & ((back["qa_verdict"] != "discard") | ~suggested.isin(known))]
    if not odd.empty:
        rows = odd[["_file", "review_unit", "qa_verdict", "qa_suggested_hovedtype"]].head().to_string(index=False)
        raise click.ClickException(f"Suggested hovedtyper that are not a NiN 3 code or not on a discard:\n{rows}")

    latest = back.sort_values("reviewed_at", kind="stable").drop_duplicates(["review_unit", "reviewer"], keep="last")
    strict = latest["qa_verdict"].map(STRICTNESS)
    winners = latest[strict == strict.groupby(latest["review_unit"]).transform("max")]
    choice = {"qa_choice": ("qa_choice", _join)} if question else {}
    return winners.groupby("review_unit").agg(
        qa_verdict=("qa_verdict", "first"),
        qa_suggested_hovedtype=("qa_suggested_hovedtype", _join),
        qa_comment=("qa_comment", _join),
        reviewer=("reviewer", _join),
        **choice,
    )


def answered_trinn(verdicts: pd.DataFrame, question: dict[str, Any]) -> pd.Series:
    """Per kept polygon the union of the trinn of its answers, encoded as ``LM-SV_c|LM-SV_d``; null otherwise."""
    variabel, answers = question["variabel"], question["answers"]
    domain = [t["verdi"] for t in load_nin3_variabel_definitions()[variabel]["trinn"]]

    def encode(verdict: Any, choice: Any) -> str | None:
        if verdict != "keep" or not isinstance(choice, str):
            return None
        verdier = set().union(*(answers.get(c.strip(), frozenset()) for c in choice.split(";")))
        return "|".join(f"{variabel}_{v}" for v in domain if v in verdier) or None

    return pd.Series(
        [encode(v, c) for v, c in zip(verdicts["qa_verdict"], verdicts["qa_choice"], strict=True)],
        index=verdicts.index,
        dtype=object,
    )


def ingest_review(review_dir: Path, returned: Path) -> Path:
    """Validate the export(s) ``returned`` (a CSV or a folder of them) against the review in ``review_dir``, keep
    them in ``returned/`` and write ``verdicts.parquet``; returns its path."""
    for required in ("sent.gpkg", "review.yaml"):
        if not (review_dir / required).exists():
            raise click.ClickException(f"No {required} in {review_dir}: not a review made by 'nin review create'")
    config = yaml.safe_load((review_dir / "review.yaml").read_text(encoding="utf-8")) or {}
    question = review_question(config)
    sent = gpd.read_file(review_dir / "sent.gpkg", layer="review")
    store = review_dir / "returned"
    new = sorted(returned.glob("*.csv")) if returned.is_dir() else [returned]
    if not new:
        raise click.ClickException(f"No .csv files in {returned}")
    for f in new:
        kept = store / f.name
        if kept.exists() and kept.resolve() != f.resolve() and not filecmp.cmp(kept, f, shallow=False):
            raise click.ClickException(f"returned/{f.name} exists with other content: rename the new file")
    # validate everything before copying, so a rejected file never lands in returned/
    files = {f.name: f for f in sorted(store.glob("*.csv"))} | {f.name: f for f in new}
    back = pd.concat([read_export(f) for f in files.values()], ignore_index=True)
    verdicts_by_unit = unit_verdicts(sent, back, question)
    store.mkdir(exist_ok=True)
    for f in new:
        if f.resolve() != (store / f.name).resolve():
            shutil.copyfile(f, store / f.name)

    verdicts = sent[["polygon_id", "dataset_id", "review_unit", "deck"]].merge(
        verdicts_by_unit, left_on="review_unit", right_index=True, how="left"
    )
    unnamed = verdicts["qa_verdict"].notna() & verdicts["reviewer"].isna()
    verdicts.loc[unnamed, "reviewer"] = str(config.get("reviewer", ""))
    verdicts["review_name"] = str(config.get("name", review_dir.name))
    if question:
        verdicts["qa_variabeltrinn"] = answered_trinn(verdicts, question)
    out = review_dir / "verdicts.parquet"
    columns = [*VERDICT_COLUMNS, *(QUESTION_COLUMNS if question else ())]
    verdicts[columns].sort_values("polygon_id").to_parquet(out, index=False)
    click.echo(
        f"Ingested {len(files)} export(s): {len(verdicts_by_unit):,} of {sent['review_unit'].nunique():,} slides "
        f"with a verdict -> {out}"
    )
    for verdict, count in verdicts["qa_verdict"].fillna("not reviewed").value_counts().items():
        click.echo(f"  {verdict}: {count:,} polygons")
    return out
