"""Tests for applying expert review verdicts at combine (naturkart.nin.review)."""

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import yaml
from shapely.geometry import box

from naturkart.nin.review import apply_review_verdicts, suggestion_policy


def _square(i: int, j: int, size: float = 10.0) -> box:
    return box(i * size, j * size, i * size + size - 1, j * size + size - 1)


@pytest.fixture
def combined(tmp_path):
    """Four polygons; the last is a 70/30 mosaic (two rows, one polygon_id)."""
    gdf = gpd.GeoDataFrame(
        {
            "polygon_id": ["ds_a1", "ds_a2", "ds_b1", "ds_m", "ds_m"],
            "dataset_id": ["ds", "ds", "ds", "ds", "ds"],
            "source_batch": ["b1", "b1", "b2", "b2", "b2"],
            "requires_review": [False, False, False, False, False],
            "registration_id": ["ds_1", "ds_2", "ds_3", "ds_4", "ds_4"],
            "label_type": ["positive"] * 5,
            "nin3_hovedtype": ["NA-T4", "NA-V1", "NA-T4", "NA-T4", "NA-V1"],
            "nin_coverage_pct": [np.nan, np.nan, 100.0, 70.0, 30.0],
            "survey_date": pd.to_datetime(["2025-06-01"] * 5, utc=True),
            "original_uncertainty": [None] * 5,
            "original_comment": [None, None, "bratt", None, None],
            "geometry": [
                _square(0, 0),
                _square(1, 0),
                _square(0, 1),
                _square(1, 1),
                _square(1, 1),
            ],
        },
        crs="EPSG:25833",
    )
    path = tmp_path / "combined.parquet"
    gdf.to_parquet(path, index=False)
    return path


class TestApplyReviewVerdicts:
    @staticmethod
    def _verdicts(path, verdicts: dict[str, str | None]):
        path.mkdir(parents=True)
        pd.DataFrame({"polygon_id": list(verdicts), "qa_verdict": list(verdicts.values())}).to_parquet(
            path / "verdicts.parquet", index=False
        )

    def test_flagged_batch_needs_keep_and_unsure_only_counts_there(self, tmp_path, combined):
        gdf = gpd.read_parquet(combined)
        gdf.loc[gdf["source_batch"] == "b2", "requires_review"] = True
        self._verdicts(
            tmp_path / "reviews" / "r1",
            {"ds_b1": "keep", "ds_a1": "unsure", "ds_a2": "discard", "ds_m": "unsure"},
        )
        kept, summary = apply_review_verdicts(gdf, tmp_path / "reviews")
        # trusted b1: ds_a1 unsure -> stays (ignored), ds_a2 discard -> dropped;
        # flagged b2: ds_b1 keep -> stays, ds_m unsure -> dropped (2 rows)
        assert set(kept["polygon_id"]) == {"ds_a1", "ds_b1"}
        assert kept.set_index("polygon_id")["kept_by_review"].to_dict() == {
            "ds_a1": False,
            "ds_b1": True,
        }
        by_batch = summary.set_index("batch")
        assert by_batch.loc["b1", "discarded"] == 1
        assert by_batch.loc["b1", "unsure_ignored"] == 1
        assert by_batch.loc["b2", "discarded"] == 2
        assert by_batch.loc["b2", "kept_by_review"] == 1
        assert by_batch.loc["b2", "awaiting_review"] == 0

    def test_discard_beats_keep_across_reviews(self, tmp_path, combined):
        gdf = gpd.read_parquet(combined)
        self._verdicts(tmp_path / "reviews" / "r1", {"ds_a1": "keep"})
        self._verdicts(tmp_path / "reviews" / "r2", {"ds_a1": "discard"})
        kept, _ = apply_review_verdicts(gdf, tmp_path / "reviews")
        assert "ds_a1" not in set(kept["polygon_id"])

    def test_no_reviews_still_drops_flagged_batches(self, tmp_path, combined):
        gdf = gpd.read_parquet(combined)
        gdf.loc[gdf["source_batch"] == "b2", "requires_review"] = True
        kept, summary = apply_review_verdicts(gdf, tmp_path / "reviews")
        assert set(kept["polygon_id"]) == {"ds_a1", "ds_a2"}
        assert summary.index.tolist() == ["ds"]

    def test_expert_verified_batch_counts_as_kept_unless_discarded(self, tmp_path, combined):
        gdf = gpd.read_parquet(combined)
        gdf["expert_verified"] = gdf["source_batch"] == "b1"
        self._verdicts(tmp_path / "reviews" / "r1", {"ds_a2": "discard"})
        kept, summary = apply_review_verdicts(gdf, tmp_path / "reviews")
        flags = kept.groupby("polygon_id")["kept_by_review"].first().to_dict()
        assert flags == {"ds_a1": True, "ds_b1": False, "ds_m": False}
        assert summary.set_index("batch").loc["b1", "kept_by_review"] == 1

    def test_missing_flag_column_aborts(self, tmp_path, combined):
        gdf = gpd.read_parquet(combined).drop(columns=["requires_review"])
        with pytest.raises(click.ClickException):
            apply_review_verdicts(gdf, tmp_path / "reviews")


def test_suggestion_policy_defaults_to_discard():
    assert suggestion_policy({}) == "discard"
    assert suggestion_policy({"on_suggestion": "relabel"}) == "relabel"
    with pytest.raises(click.ClickException, match="on_suggestion"):
        suggestion_policy({"on_suggestion": "rename"})


def _review_dir(reviews, name, rows, **config):
    """A review with verdicts: rows of (polygon_id, verdict, suggestion)."""
    d = reviews / name
    d.mkdir(parents=True)
    columns = ["polygon_id", "qa_verdict", "qa_suggested_hovedtype"]
    pd.DataFrame(rows, columns=columns).to_parquet(d / "verdicts.parquet")
    (d / "review.yaml").write_text(yaml.dump({"name": name, "reviewer": "X", **config}), encoding="utf-8")


def _corrections_source():
    gdf = gpd.GeoDataFrame(
        {
            "polygon_id": ["ta", "tc", "ok", "rec", "mos", "mos"],
            "dataset_id": ["ds"] * 6,
            "source_batch": ["b"] * 6,
            "requires_review": [False] * 6,
            "nin3_hovedtype": ["NA-TA01", "NA-TC08", "NA-TC08", "NA-TC08"] + ["NA-TA01", "NA-TC08"],
            "nin3_hovedtype_name": ["Nakent berg"] + ["Snøleie"] * 3 + [None, None],
            "nin3_kle": ["TA01-M005-01", "TC08-M005-07", "TC08-M005-07"] + ["TC08-M005-01", None, None],
            "nin3_kle_name": ["x"] * 4 + [None, None],
            "nin3_grunntype": [None] * 6,
            "nin3_grunntype_name": [None] * 6,
            "nin3_variabeltrinn": [None, None, None, "LM-KI_0;LM-SV_a", None, None],
            "geometry": [_square(i, 0) for i in range(6)],
        },
        crs="EPSG:25833",
    )
    return gdf


class TestReviewCorrections:
    def test_relabel_is_opt_in(self, tmp_path):
        gdf = _corrections_source()
        reviews = tmp_path / "reviews"
        _review_dir(reviews, "plain", [("ta", "discard", "NA-TC08")])
        out, _ = apply_review_verdicts(gdf, reviews)
        assert "ta" not in set(out["polygon_id"])

        reviews = tmp_path / "reviews_relabel"
        _review_dir(
            reviews,
            "relabel",
            [
                ("ta", "discard", "NA-TC08"),
                ("mos", "discard", "NA-TC08"),  # a mosaic: no single type
                ("ok", "discard", "other"),  # not a hovedtype
            ],
            on_suggestion="relabel",
        )
        out, summary = apply_review_verdicts(gdf, reviews)
        row = out.set_index("polygon_id").loc["ta"]
        assert row["nin3_hovedtype"] == "NA-TC08" and pd.isna(row["nin3_kle"])
        assert row["nin3_hovedtype_name"] == "Snøleie"
        assert row["relabelled_by_review"] and row["kept_by_review"]
        assert row["registered_before_review"] == "nin3_hovedtype=NA-TA01;nin3_kle=TA01-M005-01"
        assert {"mos", "ok"}.isdisjoint(out["polygon_id"])
        assert summary["relabelled"].sum() == 1

    def test_relabel_to_a_water_group(self, tmp_path):
        reviews = tmp_path / "reviews"
        _review_dir(reviews, "a", [("ta", "discard", "NA-F")], on_suggestion="relabel")
        out, _ = apply_review_verdicts(_corrections_source(), reviews)
        row = out.set_index("polygon_id").loc["ta"]
        assert row["nin3_hovedtype"] == "NA-F"
        assert row["nin3_hovedtype_name"] == "Limniske vannmassesystemer"

    def test_conflicting_suggestions_discard(self, tmp_path):
        reviews = tmp_path / "reviews"
        _review_dir(reviews, "a", [("ta", "discard", "NA-TC08")], on_suggestion="relabel")
        _review_dir(reviews, "b", [("ta", "discard", "NA-TB01")], on_suggestion="relabel")
        out, _ = apply_review_verdicts(_corrections_source(), reviews)
        assert "ta" not in set(out["polygon_id"])

    def test_reviews_without_corrections_change_nothing(self, tmp_path):
        reviews = tmp_path / "reviews"
        _review_dir(reviews, "k", [("tc", "keep", None)])
        gdf = _corrections_source()
        out, _ = apply_review_verdicts(gdf, reviews)
        cols = ["polygon_id", "nin3_hovedtype", "nin3_kle", "nin3_variabeltrinn"]
        pd.testing.assert_frame_equal(out[cols].reset_index(drop=True), gdf[cols].reset_index(drop=True))
        assert not out["relabelled_by_review"].any()
        assert out["registered_before_review"].isna().all()


def test_follow_up_review_settles_unsure(tmp_path, combined):
    """A review that answers another review's unsure verdicts replaces them."""
    reviews = tmp_path / "reviews"
    _review_dir(reviews, "first", [("ds_a1", "unsure", None), ("ds_a2", "keep", None)])
    gdf = gpd.read_parquet(combined)
    gdf["requires_review"] = True
    kept, _ = apply_review_verdicts(gdf, reviews)
    assert "ds_a1" not in set(kept["polygon_id"])  # only unsure so far

    _review_dir(
        reviews,
        "second",
        [("ds_a1", "keep", None)],
        select={"from_reviews": [{"review": "first", "verdicts": ["unsure"]}]},
    )
    kept, _ = apply_review_verdicts(gdf, reviews)
    assert {"ds_a1", "ds_a2"} <= set(kept["polygon_id"])  # second opinion settles it


def test_no_reviews_dir_applies_nothing(combined):
    gdf = gpd.read_parquet(combined)
    kept, summary = apply_review_verdicts(gdf, None)
    assert len(kept) == len(gdf)
    assert not kept["kept_by_review"].any() and not kept["relabelled_by_review"].any()
    assert summary.empty
