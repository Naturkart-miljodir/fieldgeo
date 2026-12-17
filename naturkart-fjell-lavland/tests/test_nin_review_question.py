"""Question reviews on synthetic data: the answers about one LM variabel from the config through the deck, ingest
and combine, where they move the registered KLE / grunntype along that axis (or discard the polygon)."""

from __future__ import annotations

import csv
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import yaml
from rasterio.transform import from_origin
from shapely.geometry import box

from naturkart.nin.codes.variabel_moves import move_along_variabel, type_name, type_trinn
from naturkart.nin.review import apply_review_verdicts, review_question
from naturkart.nin.review_create import create_review
from naturkart.nin.review_deck import EXPORT_COLUMNS
from naturkart.nin.review_ingest import VERDICT_COLUMNS, ingest_review

X0, Y0, SIZE = 500000.0, 7000000.0, 300
QUESTION = {
    "variabel": "LM-SV",
    "answers": {"moderat (ab)": ["a", "b"], "seint (cd)": ["c", "d"], "ekstrem (ef)": ["e", "f"], "ikke": "discard"},
}


def _square(i: int) -> box:
    return box(X0 + 100 + 30 * i, Y0 - 120, X0 + 120 + 30 * i, Y0 - 100)


def _raster(path: Path, count: int, dtype: str) -> str:
    profile = {"driver": "GTiff", "width": SIZE, "height": SIZE, "count": count, "dtype": dtype}
    with rasterio.open(path, "w", **profile, crs="EPSG:25833", transform=from_origin(X0, Y0, 1.0, 1.0)) as dst:
        dst.write(np.random.default_rng(0).integers(0, 200, (count, SIZE, SIZE)).astype(dtype))
    return str(path)


@pytest.fixture
def harmonized(tmp_path) -> Path:
    """Snow beds: a late one, a moderate one, one without KLE (registers no LM-SV) and a rule candidate that needs
    a review."""
    rows = [
        ("late", "b", "TC08-M005-04", False),
        ("moderate", "b", "TC08-M005-01", False),
        ("bare", "b", None, False),
        ("rule", "rule", "TC08-M005-07", True),
    ]
    gdf = gpd.GeoDataFrame(
        {
            "polygon_id": [r[0] for r in rows],
            "dataset_id": "ds",
            "source_batch": [r[1] for r in rows],
            "registration_id": [f"reg_{r[0]}" for r in rows],
            "label_type": "positive",
            "nin3_hovedtype": "NA-TC08",
            "nin3_hovedtype_name": "Snøleie",
            "nin3_kle": [r[2] for r in rows],
            "nin3_kle_name": [type_name(r[2]) if r[2] else None for r in rows],
            "nin3_grunntype": None,
            "nin3_grunntype_name": None,
            "nin3_variabeltrinn": None,
            "requires_review": [r[3] for r in rows],
        },
        geometry=[_square(i) for i in range(len(rows))],
        crs="EPSG:25833",
    )
    (tmp_path / "harmonized").mkdir()
    gdf.to_parquet(tmp_path / "harmonized" / "ds.parquet", index=False)
    return tmp_path / "harmonized"


def _config(tmp_path: Path, name: str = "sv", question: dict | None = QUESTION) -> Path:
    deck = {"rgb": _raster(tmp_path / "rgb.tif", 3, "uint8"), "dtm": _raster(tmp_path / "dtm.tif", 1, "float32")}
    config = {"name": name, "reviewer": "Reviewer A", "select": {"datasets": ["ds"]}, "deck": {**deck, "panel_px": 32}}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump({**config, **({"question": question} if question else {})}), encoding="utf-8")
    return path


def _export(sent: gpd.GeoDataFrame, choices: dict[str, tuple[str, str]], reviewer: str, path: Path) -> Path:
    """A deck export as the browser writes it: choices maps a polygon_id to (qa_choice, qa_verdict)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(EXPORT_COLUMNS)
        for pid, (choice, verdict) in choices.items():
            row = sent.set_index("polygon_id").loc[pid]
            ts = f"2025-01-01T10:00:{int(row['review_unit']):02d}.000Z"
            writer.writerow(
                [row["review_unit"], "NA-TC08", pid, choice, verdict, "", "", reviewer, ts, row["deck"], row["slide"]]
            )
    return path


def test_move_along_variabel():
    assert move_along_variabel("TC08-M005-07", "LM-SV", frozenset("cd")) == "TC08-M005-04|TC08-M005-05"
    assert move_along_variabel("TC08-M005-04", "LM-SV", frozenset("ab")) == "TC08-M005-01"
    assert move_along_variabel("TC08-M005-01", "LM-SV", frozenset("ab")) == "TC08-M005-01"  # confirmed
    assert move_along_variabel("VC04-M005-03", "LM-SV", frozenset("g")) is None  # no VC04 KLE without vegetation
    assert move_along_variabel("XX-01", "LM-SV", frozenset("a")) is None
    assert type_trinn("TC08-M005-01|TC08-M005-04")["LM-SV"] == frozenset("abcd")
    assert type_name("TC08-M005-01|TC08-M005-04") == "Kalkfattig moderat snøleie | Kalkfattig seint snøleie"


def test_review_question_is_validated():
    q = review_question({"question": {"variabel": "LM-KI", "answers": {"ikke kilde": "discard", "kilde": ["d", 0]}}})
    assert q["answers"] == {"kilde": frozenset({"d", "0"})} and q["discard_answers"] == ["ikke kilde"]
    assert q["buttons"] == ["ikke kilde", "kilde"]
    assert review_question({}) is None
    bad = [
        {"variabel": "LM-XX", "answers": {"a": ["a"]}},
        {"variabel": "LM-SV", "answers": {"a": ["a", "b"], "b": ["b"]}},  # shared trinn
        {"variabel": "LM-SV", "answers": {"a": ["q"]}},  # outside the domain
        {"variabel": "LM-SV", "answers": {"unsure": ["a"]}},  # a deck button of its own
        {"variabel": "LM-SV", "answers": {"no": "discard"}},  # no trinn answer
        {"variabel": "LM-SV"},
    ]
    for question in bad:
        with pytest.raises(click.ClickException):
            review_question({"question": question})


def test_question_round_trip(tmp_path, harmonized):
    reviews = tmp_path / "reviews"
    review = create_review(_config(tmp_path), harmonized, reviews)
    sent = gpd.read_file(review / "sent.gpkg", layer="review")
    assert sorted(sent["polygon_id"]) == ["late", "moderate", "rule"]  # 'bare' registers no LM-SV
    assert sent.set_index("polygon_id").loc["late", "registered"] == "TC08-M005-04 (LM-SV cd)"
    deck = (review / "sv.html").read_text(encoding="utf-8")
    assert 'data-val="seint (cd)"' in deck and "ikke (discard)" in deck and "const QUESTION=true" in deck
    assert 'data-val="NA-TC08"' not in deck  # answers replace the class buttons

    choices = {
        "late": ("moderat (ab)", "keep"),
        "moderate": ("moderat (ab)", "keep"),
        "rule": ("ikke", "keep"),  # a discard answer discards, whatever the export says
    }
    verdicts = pd.read_parquet(ingest_review(review, _export(sent, choices, "Reviewer A", tmp_path / "a.csv")))
    verdicts = verdicts.set_index("polygon_id")
    assert list(verdicts.reset_index().columns) == [*VERDICT_COLUMNS, "qa_choice", "qa_variabeltrinn"]
    assert verdicts["qa_verdict"].to_dict() == {"late": "keep", "moderate": "keep", "rule": "discard"}
    assert verdicts.loc["late", "qa_variabeltrinn"] == "LM-SV_a|LM-SV_b"
    assert pd.isna(verdicts.loc["rule", "qa_variabeltrinn"])

    gdf = gpd.read_parquet(harmonized / "ds.parquet")
    out = apply_review_verdicts(gdf, reviews)[0].set_index("polygon_id")
    assert "rule" not in out.index
    assert out.loc["late", "nin3_kle"] == "TC08-M005-01"
    assert out.loc["late", "nin3_kle_name"] == type_name("TC08-M005-01")
    assert out.loc["late", "kle_changed_by_review"] and out.loc["late", "kept_by_review"]
    assert out.loc["late", "registered_before_review"] == "nin3_kle=TC08-M005-04"
    assert out.loc["moderate", "nin3_kle"] == "TC08-M005-01" and not out.loc["moderate", "kle_changed_by_review"]


def test_answers_of_several_reviewers_are_united(tmp_path, harmonized):
    review = create_review(_config(tmp_path), harmonized, tmp_path / "reviews")
    sent = gpd.read_file(review / "sent.gpkg", layer="review")
    exports = tmp_path / "exports"
    exports.mkdir()
    _export(sent, {"late": ("moderat (ab)", "keep")}, "Reviewer A", exports / "a.csv")
    _export(sent, {"late": ("seint (cd)", "keep")}, "Reviewer B", exports / "b.csv")
    verdicts = pd.read_parquet(ingest_review(review, exports)).set_index("polygon_id")
    assert verdicts.loc["late", "qa_variabeltrinn"] == "LM-SV_a|LM-SV_b|LM-SV_c|LM-SV_d"


def test_ingest_rejects_a_keep_without_an_answer(tmp_path, harmonized):
    review = create_review(_config(tmp_path), harmonized, tmp_path / "reviews")
    sent = gpd.read_file(review / "sent.gpkg", layer="review")
    returned = _export(sent, {"late": ("NA-TC08", "keep")}, "Reviewer A", tmp_path / "class.csv")
    with pytest.raises(click.ClickException, match="without an answer"):
        ingest_review(review, returned)
    assert not (review / "returned").exists() and not (review / "verdicts.parquet").exists()


def test_class_reviews_keep_their_verdict_columns(tmp_path, harmonized):
    review = create_review(_config(tmp_path, "cls", question=None), harmonized, tmp_path / "reviews")
    sent = gpd.read_file(review / "sent.gpkg", layer="review")
    assert "registered" not in sent.columns and "bare" in set(sent["polygon_id"])
    verdicts = pd.read_parquet(
        ingest_review(review, _export(sent, {"late": ("NA-TC08", "keep")}, "A", tmp_path / "c.csv"))
    )
    assert list(verdicts.columns) == list(VERDICT_COLUMNS)
    out = apply_review_verdicts(gpd.read_parquet(harmonized / "ds.parquet"), tmp_path / "reviews")[0]
    assert not out["kle_changed_by_review"].any() and out["registered_before_review"].isna().all()


def test_answers_drop_contradicted_recorded_trinn_and_spare_relabels(tmp_path):
    gdf = gpd.GeoDataFrame(
        {
            "polygon_id": ["tc", "rec", "fixed", "gt"],
            "dataset_id": "ds",
            "source_batch": "b",
            "requires_review": False,
            "nin3_hovedtype": "NA-TC08",
            "nin3_hovedtype_name": "Snøleie",
            "nin3_kle": ["TC08-M005-07", "TC08-M005-01", "TC08-M005-07", None],
            "nin3_kle_name": None,
            "nin3_grunntype": [None, None, None, "TC08-01"],
            "nin3_grunntype_name": None,
            "nin3_variabeltrinn": [None, "LM-KI_0;LM-SV_a", None, None],
        },
        geometry=[_square(i) for i in range(4)],
        crs="EPSG:25833",
    )
    for name, rows in {
        "sv": [("tc", "keep", "LM-SV_c|LM-SV_d"), ("rec", "keep", "LM-SV_c|LM-SV_d"), ("gt", "keep", "LM-SV_g")],
        "sv2": [("fixed", "keep", "LM-SV_c|LM-SV_d")],
        "cls": [("fixed", "discard", None)],
    }.items():
        d = tmp_path / "reviews" / name
        d.mkdir(parents=True)
        verdicts = pd.DataFrame(rows, columns=["polygon_id", "qa_verdict", "qa_variabeltrinn"])
        verdicts.assign(qa_suggested_hovedtype=verdicts["qa_verdict"].map({"discard": "NA-TA03"})).to_parquet(
            d / "verdicts.parquet"
        )
        (d / "review.yaml").write_text(yaml.safe_dump({"name": name, "on_suggestion": "relabel"}), encoding="utf-8")
    out, summary = apply_review_verdicts(gdf, tmp_path / "reviews")
    out = out.set_index("polygon_id")
    assert out.loc["tc", "nin3_kle"] == "TC08-M005-04|TC08-M005-05"
    # the recorded LM-SV a would outrank the moved KLE in the LM labels: it goes, LM-KI stays
    assert out.loc["rec", "nin3_kle"] == "TC08-M005-04" and out.loc["rec", "nin3_variabeltrinn"] == "LM-KI_0"
    assert out.loc["rec", "registered_before_review"] == "nin3_kle=TC08-M005-01;nin3_variabeltrinn=LM-KI_0;LM-SV_a"
    # relabelled by one review: another review's answer does not move it
    assert out.loc["fixed", "nin3_hovedtype"] == "NA-TA03" and not out.loc["fixed", "kle_changed_by_review"]
    assert out.loc["fixed", "registered_before_review"] == "nin3_hovedtype=NA-TC08;nin3_kle=TC08-M005-07"
    assert out.loc["gt", "nin3_grunntype"] == "TC08-09"
    assert out.loc["gt", "nin3_grunntype_name"] == type_name("TC08-09")
    assert summary["kle_changed"].sum() == 3
