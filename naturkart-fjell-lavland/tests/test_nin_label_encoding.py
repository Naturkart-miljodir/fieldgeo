"""
Tests for label encoding in the ml-dataset step.

Tests the hovedtype_onehot target encoder: labels (1) from nin3_hovedtype,
dropping of codes outside the target groups (NA-T, NA-I, NA-V, NA-F), and
canonical column consistency.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Point

from naturkart.nin.label_encoding import encode_hovedtype_onehot
from naturkart.nin.utils import get_canonical_one_hot_columns

# The vocabulary these tests assume: T/I/V/M/L per hovedtype, F/S collapsed
CLASSES = {
    "per_hovedtype": ["NA-T", "NA-I", "NA-V", "NA-M", "NA-L"],
    "per_hovedtypegruppe": ["NA-F", "NA-S"],
}


def _gdf(**columns) -> gpd.GeoDataFrame:
    n = len(next(iter(columns.values())))
    return gpd.GeoDataFrame(
        {**columns, "geometry": [Point(i, i) for i in range(n)]},
        crs="EPSG:25833",
    )


class TestPositiveEncoding:
    def test_codes_outside_target_groups_are_dropped(self):
        """Codes like NA-OC01 (elvebunn) should be dropped — not in target groups."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-OA01", "NA-TB01", "NA-OC01"],
            polygon_id=["p1", "p2", "p3", "p4"],
        )

        result, _ = encode_hovedtype_onehot(gdf, {"classes": CLASSES})

        assert len(result) == 2
        assert result.iloc[0]["NA-TA01"] == 1
        assert result.iloc[1]["NA-TB01"] == 1

    def test_all_target_group_codes_are_kept(self):
        """Codes from NA-T, NA-I, NA-V, and NA-F should all be kept."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-IA01", "NA-VA01", "NA-F"],
            polygon_id=["p1", "p2", "p3", "p4"],
        )

        result, _ = encode_hovedtype_onehot(gdf, {"classes": CLASSES})

        assert len(result) == 4
        assert result.iloc[0]["NA-TA01"] == 1
        assert result.iloc[1]["NA-IA01"] == 1
        assert result.iloc[2]["NA-VA01"] == 1
        assert result.iloc[3]["NA-F"] == 1

    def test_aggregated_hovedtyper_are_kept(self):
        """Hovedtyper under aggregated groups (e.g. NA-FA01 -> NA-F) should be kept."""
        gdf = _gdf(
            nin3_hovedtype=["NA-FA01", "NA-TA01"],
            polygon_id=["p1", "p2"],
        )

        result, _ = encode_hovedtype_onehot(gdf, {"classes": CLASSES})

        assert len(result) == 2
        assert result.iloc[0]["NA-F"] == 1

    def test_marine_groups_are_encodable(self):
        """Bare NA-S (aggregated, like NA-F) and the individual M/L hovedtyper
        carrying the helofytt one-of code must all get columns."""
        gdf = _gdf(
            nin3_hovedtype=["NA-S", "NA-MB01", "NA-LB01"],
            polygon_id=["p1", "p2", "p3"],
        )

        result, _ = encode_hovedtype_onehot(gdf, {"classes": CLASSES})

        assert len(result) == 3
        assert result.iloc[0]["NA-S"] == 1
        assert result.iloc[1]["NA-MB01"] == 1
        assert result.iloc[2]["NA-LB01"] == 1

    def test_helofytt_one_of_multi_hot(self):
        """NA-MB01|NA-LB01 under multi_hot activates both columns."""
        gdf = _gdf(nin3_hovedtype=["NA-MB01|NA-LB01"], polygon_id=["p1"])

        result, _ = encode_hovedtype_onehot(gdf, {"ambiguous_policy": "multi_hot"})

        assert result.iloc[0]["NA-MB01"] == 1
        assert result.iloc[0]["NA-LB01"] == 1

    def test_pipe_ambiguous_rows_dropped_by_default(self):
        """'NA-TE05|NA-VE01' is ONE of the two — not hard-labelable, dropped."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TE05|NA-VE01", "NA-TA01"],
            polygon_id=["p1", "p2"],
        )
        report = {}

        result, _ = encode_hovedtype_onehot(gdf, report=report)

        assert len(result) == 1
        assert result.iloc[0]["NA-TA01"] == 1
        assert report["ambiguous_dropped_rows"] == 1
        assert report["ambiguous_dropped_values"] == {"NA-TE05|NA-VE01": 1}

    def test_pipe_multi_hot_policy_activates_all_columns(self):
        """ambiguous_policy 'multi_hot' keeps the row with 1 in every part."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TE05|NA-VE01"],
            polygon_id=["p1"],
        )

        result, _ = encode_hovedtype_onehot(gdf, target_config={"ambiguous_policy": "multi_hot"})

        assert result.iloc[0]["NA-TE05"] == 1
        assert result.iloc[0]["NA-VE01"] == 1

    def test_pipe_own_column_policy_keeps_value_as_column(self):
        """ambiguous_policy 'own_column' gives the '|'-value its own column and
        activates none of its parts."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TI01|NA-TM06", "NA-TI01"],
            polygon_id=["p1", "p2"],
        )
        report = {}

        result, label_cols = encode_hovedtype_onehot(
            gdf, target_config={"ambiguous_policy": "own_column"}, report=report
        )

        assert "NA-TI01|NA-TM06" in label_cols
        pipe_row = result[result["nin3_hovedtype"] == "NA-TI01|NA-TM06"].iloc[0]
        assert pipe_row["NA-TI01|NA-TM06"] == 1
        assert pipe_row["NA-TI01"] == 0
        assert pipe_row["NA-TM06"] == 0
        single_row = result[result["nin3_hovedtype"] == "NA-TI01"].iloc[0]
        assert single_row["NA-TI01"] == 1
        assert single_row["NA-TI01|NA-TM06"] == 0
        assert report["own_column_values"] == ["NA-TI01|NA-TM06"]

    def test_pipe_own_column_leaves_merged_pipes_in_their_merge(self):
        """A '|'-value whose parts share a recipe merge is not ambiguous."""
        gdf = _gdf(nin3_hovedtype=["NA-LB01|NA-MB01"], polygon_id=["p1"])
        config = {
            "ambiguous_policy": "own_column",
            "classes": {
                "per_hovedtype": ["NA-L", "NA-M"],
                "merge": [["NA-LB01", "NA-MB01"]],
            },
        }

        result, label_cols = encode_hovedtype_onehot(gdf, target_config=config)

        assert label_cols.count("NA-LB01|NA-MB01") == 1
        assert result.iloc[0]["NA-LB01|NA-MB01"] == 1

    def test_unknown_ambiguous_policy_raises(self):
        gdf = _gdf(nin3_hovedtype=["NA-TA01"], polygon_id=["p1"])

        with pytest.raises(ValueError, match="ambiguous_policy"):
            encode_hovedtype_onehot(gdf, target_config={"ambiguous_policy": "wat"})

    def test_all_canonical_columns_present(self):
        """All canonical columns are present and returned as label columns."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-LB01"],
            polygon_id=["p1", "p2"],
        )

        result, label_cols = encode_hovedtype_onehot(gdf)

        canonical = get_canonical_one_hot_columns()
        assert label_cols == canonical
        for col in canonical:
            assert col in result.columns

    def test_nan_codes_not_counted_as_drops(self):
        """NaN nin3_hovedtype values should be kept as all-zero rows."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", None, "NA-TB01"],
            polygon_id=["p1", "p2", "p3"],
        )

        result, label_cols = encode_hovedtype_onehot(gdf)

        assert len(result) == 3
        assert (result.loc[result["polygon_id"] == "p2", label_cols] == 0).all(axis=None)


class TestHardLabelPolicies:
    """min_coverage_pct and the multi-type-geometry drop."""

    def test_low_known_coverage_positives_are_dropped(self):
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01", "NA-TC01"],
            nin_coverage_pct=[40.0, 80.0, None],
            polygon_id=["p1", "p2", "p3"],
        )
        result, _ = encode_hovedtype_onehot(gdf, {"min_coverage_pct": 50})
        assert result["polygon_id"].tolist() == ["p2", "p3"]

    def test_no_threshold_keeps_low_coverage_rows(self):
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01"],
            nin_coverage_pct=[10.0, 80.0],
            polygon_id=["p1", "p2"],
        )
        result, _ = encode_hovedtype_onehot(gdf)
        assert len(result) == 2

    def test_multi_type_geometries_are_dropped(self):
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01", "NA-TC01"],
            geometry_hash=["g1", "g1", "g2"],
            polygon_id=["p1", "p2", "p3"],
        )
        result, _ = encode_hovedtype_onehot(gdf)
        assert result["polygon_id"].tolist() == ["p3"]

    def test_same_type_duplicate_geometry_keeps_one_row(self):
        """Same geometry + same label twice = one example, not double weight."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TA01", "NA-TB01"],
            geometry_hash=["g1", "g1", "g2"],
            polygon_id=["p1", "p2", "p3"],
        )
        result, _ = encode_hovedtype_onehot(gdf)
        assert result["polygon_id"].tolist() == ["p1", "p3"]

    def test_aggregated_codes_on_same_geometry_are_not_a_conflict(self):
        """NA-FA01 and NA-F both activate the NA-F column — same label, deduped."""
        gdf = _gdf(
            nin3_hovedtype=["NA-FA01", "NA-F"],
            geometry_hash=["g1", "g1"],
            polygon_id=["p1", "p2"],
        )
        result, _ = encode_hovedtype_onehot(gdf, {"classes": CLASSES})
        assert len(result) == 1
        assert result["NA-F"].tolist() == [1]

    def test_threshold_can_disambiguate_a_mosaic(self):
        """70/30 mosaic: thresholding leaves one type -> hard-labelable."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01"],
            nin_coverage_pct=[70.0, 30.0],
            geometry_hash=["g1", "g1"],
            polygon_id=["p1", "p2"],
        )
        result, _ = encode_hovedtype_onehot(gdf, {"min_coverage_pct": 50})
        assert result["polygon_id"].tolist() == ["p1"]
        assert result["NA-TA01"].tolist() == [1]


class TestTemporalPolicy:
    """'latest' resolves dated conflicts as class change over time."""

    def test_latest_registration_wins(self):
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01"],
            geometry_hash=["g1", "g1"],
            survey_date=["2019-05-01", "2021-06-01"],
            polygon_id=["p1", "p2"],
        )
        result, _ = encode_hovedtype_onehot(gdf, {"temporal_policy": "latest"})
        assert result["polygon_id"].tolist() == ["p2"]
        assert result["NA-TB01"].tolist() == [1]

    def test_winner_is_not_deduplicated_against_superseded_row(self):
        # A -> B -> A: the latest A wins; the earlier superseded A must not
        # make it look like a duplicate and drop the geometry entirely.
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01", "NA-TA01"],
            geometry_hash=["g1", "g1", "g1"],
            survey_date=["2010-06-01", "2012-06-01", "2015-06-01"],
            polygon_id=["p1", "p2", "p3"],
        )
        result, _ = encode_hovedtype_onehot(gdf, {"temporal_policy": "latest"})
        assert result["polygon_id"].tolist() == ["p3"]

    def test_same_date_conflict_still_drops(self):
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01"],
            geometry_hash=["g1", "g1"],
            survey_date=["2021-06-01", "2021-06-01"],
            polygon_id=["p1", "p2"],
        )
        result, _ = encode_hovedtype_onehot(gdf, {"temporal_policy": "latest"})
        assert len(result) == 0

    def test_missing_date_prevents_resolution(self):
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01"],
            geometry_hash=["g1", "g1"],
            survey_date=[None, "2021-06-01"],
            polygon_id=["p1", "p2"],
        )
        result, _ = encode_hovedtype_onehot(gdf, {"temporal_policy": "latest"})
        assert len(result) == 0

    def test_ambiguous_latest_state_still_drops(self):
        """The newest survey is itself a shareless mosaic -> unresolvable."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01", "NA-TC01"],
            geometry_hash=["g1", "g1", "g1"],
            survey_date=["2019-05-01", "2021-06-01", "2021-06-01"],
            polygon_id=["p1", "p2", "p3"],
        )
        result, _ = encode_hovedtype_onehot(gdf, {"temporal_policy": "latest"})
        assert len(result) == 0

    def test_without_policy_dated_conflicts_drop(self):
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-TB01"],
            geometry_hash=["g1", "g1"],
            survey_date=["2019-05-01", "2021-06-01"],
            polygon_id=["p1", "p2"],
        )
        result, _ = encode_hovedtype_onehot(gdf)
        assert len(result) == 0

    def test_unknown_policy_raises(self):
        gdf = _gdf(nin3_hovedtype=["NA-TA01"], polygon_id=["p1"])
        import pytest

        with pytest.raises(ValueError, match="temporal_policy"):
            encode_hovedtype_onehot(gdf, {"temporal_policy": "newest"})


class TestRecipeClassVocabulary:
    """A recipe's target.classes block defines the class vocabulary."""

    def test_excluded_grupper_drop_their_rows(self):
        """Grupper left out of per_hovedtype become unrepresentable."""
        gdf = _gdf(
            nin3_hovedtype=["NA-TA01", "NA-LB01", "NA-MC03"],
            polygon_id=["p1", "p2", "p3"],
        )

        result, cols = encode_hovedtype_onehot(gdf, {"classes": {"per_hovedtype": ["NA-T", "NA-I", "NA-V"]}})

        assert len(result) == 1
        assert result.iloc[0]["NA-TA01"] == 1
        assert "NA-LB01" not in cols and "NA-MC03" not in cols

    def test_keep_code_survives_excluded_gruppe(self):
        """A kept code stays even when its hovedtypegruppe is excluded."""
        gdf = _gdf(
            nin3_hovedtype=["NA-LB01|NA-MB01", "NA-MC03"],
            polygon_id=["p1", "p2"],
        )

        result, cols = encode_hovedtype_onehot(
            gdf,
            {
                "classes": {
                    "per_hovedtype": ["NA-T", "NA-I", "NA-V"],
                    "keep_codes": ["NA-LB01|NA-MB01"],
                }
            },
        )

        assert len(result) == 1
        assert result.iloc[0]["NA-LB01|NA-MB01"] == 1
        assert "NA-LB01|NA-MB01" in cols

    def test_keep_code_survives_ambiguous_policy_drop(self):
        """The kept pipe code is one class, so it is not '|'-ambiguous."""
        gdf = _gdf(
            nin3_hovedtype=["NA-LB01|NA-MB01", "NA-TA01|NA-TB01"],
            polygon_id=["p1", "p2"],
        )

        result, _ = encode_hovedtype_onehot(
            gdf,
            {
                "ambiguous_policy": "drop",
                "classes": {**CLASSES, "keep_codes": ["NA-LB01|NA-MB01"]},
            },
        )

        assert len(result) == 1
        assert result.iloc[0]["NA-LB01|NA-MB01"] == 1

    def test_keep_code_is_distinct_from_its_parts(self):
        """Standalone NA-LB01 rows do not fall into the kept pipe class."""
        gdf = _gdf(
            nin3_hovedtype=["NA-LB01|NA-MB01", "NA-LB01"],
            polygon_id=["p1", "p2"],
        )

        result, _ = encode_hovedtype_onehot(gdf, {"classes": {**CLASSES, "keep_codes": ["NA-LB01|NA-MB01"]}})

        assert result.iloc[0]["NA-LB01|NA-MB01"] == 1
        assert result.iloc[0]["NA-LB01"] == 0
        assert result.iloc[1]["NA-LB01"] == 1
        assert result.iloc[1]["NA-LB01|NA-MB01"] == 0

    def test_unknown_keep_code_raises(self):
        gdf = _gdf(nin3_hovedtype=["NA-TA01"], polygon_id=["p1"])

        with pytest.raises(ValueError, match="unknown hovedtype"):
            encode_hovedtype_onehot(gdf, {"classes": {"keep_codes": ["NA-XX99"]}})

    def test_default_vocabulary_is_every_gruppe(self):
        """A recipe with no classes block gets one class per hovedtype."""
        gdf = _gdf(nin3_hovedtype=["NA-FA01", "NA-MB01"], polygon_id=["p1", "p2"])

        result, cols = encode_hovedtype_onehot(gdf)

        assert len(result) == 2
        assert result.iloc[0]["NA-FA01"] == 1
        assert result.iloc[1]["NA-MB01"] == 1
        assert "NA-F" not in cols

    def test_merge_makes_hovedtyper_one_class(self):
        """Merged members share a column named by joining them with '|'."""
        gdf = _gdf(
            nin3_hovedtype=["NA-LB01", "NA-MB01"],
            polygon_id=["p1", "p2"],
        )

        result, cols = encode_hovedtype_onehot(gdf, {"classes": {**CLASSES, "merge": [["NA-LB01", "NA-MB01"]]}})

        assert (result["NA-LB01|NA-MB01"] == 1).all()
        assert "NA-LB01" not in cols and "NA-MB01" not in cols

    def test_merge_captures_the_pipe_code_too(self):
        """A '|'-code whose parts share a merge is no longer ambiguous."""
        gdf = _gdf(
            nin3_hovedtype=["NA-LB01", "NA-MB01", "NA-LB01|NA-MB01"],
            polygon_id=["p1", "p2", "p3"],
        )

        result, _ = encode_hovedtype_onehot(
            gdf,
            {
                "ambiguous_policy": "drop",
                "classes": {**CLASSES, "merge": [["NA-LB01", "NA-MB01"]]},
            },
        )

        assert len(result) == 3
        assert (result["NA-LB01|NA-MB01"] == 1).all()

    def test_merge_survives_excluded_gruppe(self):
        """Merged members stay even when their hovedtypegrupper are excluded."""
        gdf = _gdf(
            nin3_hovedtype=["NA-LB01|NA-MB01", "NA-MC03"],
            polygon_id=["p1", "p2"],
        )

        result, cols = encode_hovedtype_onehot(
            gdf,
            {
                "classes": {
                    "per_hovedtype": ["NA-T", "NA-I", "NA-V"],
                    "merge": [["NA-LB01", "NA-MB01"]],
                }
            },
        )

        assert len(result) == 1
        assert result.iloc[0]["NA-LB01|NA-MB01"] == 1
        assert "NA-MC03" not in cols

    def test_single_member_merge_raises(self):
        gdf = _gdf(nin3_hovedtype=["NA-TA01"], polygon_id=["p1"])

        with pytest.raises(ValueError, match="at least two hovedtyper"):
            encode_hovedtype_onehot(gdf, {"classes": {"merge": [["NA-LB01"]]}})

    def test_hovedtype_in_two_merges_raises(self):
        gdf = _gdf(nin3_hovedtype=["NA-TA01"], polygon_id=["p1"])

        with pytest.raises(ValueError, match="claimed by both"):
            encode_hovedtype_onehot(
                gdf,
                {"classes": {"merge": [["NA-LB01", "NA-MB01"], ["NA-LB01", "NA-MC03"]]}},
            )
