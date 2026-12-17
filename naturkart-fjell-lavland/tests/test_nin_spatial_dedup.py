"""Tests for spatial deduplication conflict policies."""

import geopandas as gpd
import pytest
from shapely.geometry import Point

from naturkart.nin.harmonizer import DatasetHarmonizer


@pytest.fixture
def harmonizer():
    return DatasetHarmonizer()


def _gdf(codes, xs, **extra):
    """One row per code; equal `xs` values give byte-identical geometries."""
    return gpd.GeoDataFrame(
        {
            "original_nin_codes": codes,
            "polygon_id": [f"p{i}" for i in range(len(codes))],
            **extra,
            "geometry": [Point(x, 0) for x in xs],
        },
        crs="EPSG:25833",
    )


def _config(policy, **extra):
    return {
        "preprocessing": {
            "spatial_deduplication": {
                "enabled": True,
                "conflict_policy": policy,
                **extra,
            }
        }
    }


class TestDropConflicts:
    def test_agreeing_duplicates_keep_one(self, harmonizer):
        gdf = _gdf(["TA03", "TA03", "TB01"], xs=[0, 0, 1])
        out = harmonizer._apply_spatial_deduplication(gdf, _config("drop_conflicts"))
        assert sorted(out["original_nin_codes"]) == ["TA03", "TB01"]

    def test_conflicting_duplicates_drop_the_whole_group(self, harmonizer):
        gdf = _gdf(["TA03", "TB01", "TC01"], xs=[0, 0, 1])
        report: dict = {}
        out = harmonizer._apply_spatial_deduplication(gdf, _config("drop_conflicts"), report)
        assert out["original_nin_codes"].tolist() == ["TC01"]
        assert report["geometry_conflicts"] == [{"ids": ["p0", "p1"], "codes": ["TA03", "TB01"], "rows": 2}]

    def test_spelling_variants_of_one_code_agree(self, harmonizer):
        # same code with/without the NiN 3 'NA-' prefix, other case, padding
        gdf = _gdf(["VB01", "NA-VB01", " na-vb01 "], xs=[0, 0, 0])
        report: dict = {}
        out = harmonizer._apply_spatial_deduplication(gdf, _config("drop_conflicts"), report)
        assert out["original_nin_codes"].tolist() == ["VB01"]
        assert "geometry_conflicts" not in report

    def test_subtype_difference_still_conflicts(self, harmonizer):
        gdf = _gdf(["NA-VB01", "VB01-1", "TF02;VF02", "TF02;VB01"], xs=[0, 0, 1, 1])
        out = harmonizer._apply_spatial_deduplication(gdf, _config("drop_conflicts"))
        assert out.empty


class TestKeepRanked:
    def test_sort_key_decides_the_winner_even_on_conflict(self, harmonizer):
        gdf = _gdf(["TA03", "TB01"], xs=[0, 0], nin_coverage_pct=[60.0, 90.0])
        out = harmonizer._apply_spatial_deduplication(
            gdf,
            _config("keep_ranked", sort_by=["nin_coverage_pct"], ascending=False),
        )
        assert out["original_nin_codes"].tolist() == ["TB01"]


class TestDropAll:
    def test_every_duplicated_geometry_is_dropped_even_on_agreement(self, harmonizer):
        gdf = _gdf(["TA03", "TA03", "TB01"], xs=[0, 0, 1])
        out = harmonizer._apply_spatial_deduplication(gdf, _config("drop_all"))
        assert out["original_nin_codes"].tolist() == ["TB01"]


def test_missing_conflict_policy_is_rejected(harmonizer):
    with pytest.raises(ValueError, match="conflict_policy"):
        harmonizer._apply_spatial_deduplication(_gdf(["TA03"], xs=[0]), _config(None))


class TestKeepDistinct:
    def test_different_codes_on_same_geometry_all_survive(self, harmonizer):
        gdf = _gdf(["TA03", "TB01"], xs=[0, 0])
        out = harmonizer._apply_spatial_deduplication(gdf, _config("keep_distinct"))
        assert sorted(out["original_nin_codes"]) == ["TA03", "TB01"]

    def test_identical_code_and_geometry_keeps_the_ranked_winner(self, harmonizer):
        gdf = _gdf(["TA03", "TA03"], xs=[0, 0], nin_coverage_pct=[60.0, 90.0])
        out = harmonizer._apply_spatial_deduplication(
            gdf,
            _config("keep_distinct", sort_by=["nin_coverage_pct"], ascending=False),
        )
        assert len(out) == 1
        assert out["nin_coverage_pct"].iloc[0] == 90.0

    def test_spelling_variants_are_one_code(self, harmonizer):
        gdf = _gdf(["VB01", "NA-VB01", "TB01"], xs=[0, 0, 0])
        out = harmonizer._apply_spatial_deduplication(gdf, _config("keep_distinct"))
        assert sorted(out["original_nin_codes"]) == ["TB01", "VB01"]
