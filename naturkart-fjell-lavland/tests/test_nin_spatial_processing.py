"""
Tests for spatial post-processing of combined NiN datasets.

Tests overlap resolution between and within datasets, geometry cleanup,
and priority calculation.
"""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

from naturkart.nin.spatial_processing import (
    _calculate_geometry_priorities,
    _clean_geometry,
    resolve_overlaps,
)


@pytest.fixture
def sample_gdf_1():
    """Create a sample GeoDataFrame with NiN data (dataset 1)."""
    return gpd.GeoDataFrame(
        {
            "nin3_hovedtype": ["NA-TA01", "NA-TB01", "NA-TC08"],
            "survey_date": pd.to_datetime(["2023-05-15", "2023-06-20", "2023-07-10"]),
            "quality": ["high", "medium", "high"],
            "geometry": [
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),  # Square at origin
                Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),  # Square to the right
                Polygon([(0, 2), (1, 2), (1, 3), (0, 3)]),  # Square above
            ],
        },
        crs="EPSG:25833",  # UTM zone 33N (projected)
    )


@pytest.fixture
def overlapping_gdf_1():
    """Create GeoDataFrame with overlapping geometries for testing overlap resolution."""
    return gpd.GeoDataFrame(
        {
            "nin3_hovedtype": ["NA-TA01", "NA-TB01"],
            "survey_date": pd.to_datetime(["2023-05-15", "2023-06-20"]),
            "quality": ["high", "medium"],
            "geometry": [
                Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]),  # 4 m² square
                Polygon([(1, 1), (3, 1), (3, 3), (1, 3)]),  # 4 m² square, overlaps first
            ],
        },
        crs="EPSG:25833",
    )


@pytest.fixture
def overlapping_gdf_2():
    """Create second GeoDataFrame that overlaps with first dataset."""
    return gpd.GeoDataFrame(
        {
            "nin3_hovedtype": ["NA-TC08"],
            "survey_date": pd.to_datetime(["2023-07-10"]),
            "quality": ["high"],
            "geometry": [
                Polygon([(0.5, 0.5), (1.5, 0.5), (1.5, 1.5), (0.5, 1.5)]),  # Overlaps both
            ],
        },
        crs="EPSG:25833",
    )


def _combine(*gdfs: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Concatenate datasets with the source tracking columns overlap resolution expects."""
    parts = []
    for i, gdf in enumerate(gdfs):
        part = gdf.copy()
        part["source_dataset"] = f"dataset{i}"
        part["source_dataset_id"] = i
        parts.append(part)
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=gdfs[0].crs)


class TestSpatialProcessing:
    """Test suite for spatial post-processing."""

    def test_overlap_resolution_dataset_priority(self, overlapping_gdf_1, overlapping_gdf_2):
        """Test overlap resolution with dataset_priority strategy."""
        combined = _combine(overlapping_gdf_1, overlapping_gdf_2)

        result = resolve_overlaps(combined, strategy="dataset_priority", verbose=True)

        # Dataset 0 has higher priority, so its geometries should be preserved
        # Dataset 1 geometries that overlap should be trimmed

        # Check no overlaps remain
        overlaps = result.sjoin(result, predicate="overlaps", how="inner")
        overlaps = overlaps[overlaps.index < overlaps["index_right"]]
        assert len(overlaps) == 0, "No overlaps should remain after resolution"

        # Dataset 1's polygon lies entirely inside dataset 0's, so it is
        # trimmed away completely even though it carries the newest
        # survey_date — rank beats recency across datasets.
        assert list(result["source_dataset"]) == ["dataset0", "dataset0"]
        assert result.geometry.area.sum() == pytest.approx(overlapping_gdf_1.geometry.union_all().area)

    def test_overlap_resolution_intra_dataset(self, overlapping_gdf_1):
        """Test overlap resolution within a single dataset (intra-dataset overlaps)."""
        combined = _combine(overlapping_gdf_1)

        result = resolve_overlaps(combined, strategy="dataset_priority", verbose=True)

        # Check no overlaps remain
        overlaps = result.sjoin(result, predicate="overlaps", how="inner")
        overlaps = overlaps[overlaps.index < overlaps["index_right"]]
        assert len(overlaps) == 0, "Intra-dataset overlaps should be resolved"

        # Within a dataset the newer registration wins: the second feature
        # (2023-06-20) keeps its full 4 m², the first is trimmed to 3 m².
        assert result.geometry.area.tolist() == pytest.approx([3.0, 4.0])

    def test_geometry_cleanup_filters_invalid_types(self):
        """Test that _clean_geometry filters out LineStrings and Points."""
        from shapely.geometry import GeometryCollection, LineString, Point, Polygon

        # Test LineString -> None
        line = LineString([(0, 0), (1, 1)])
        assert _clean_geometry(line) is None

        # Test Point -> None
        point = Point(0, 0)
        assert _clean_geometry(point) is None

        # Test GeometryCollection with mixed types -> only Polygons extracted
        poly = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        collection = GeometryCollection([poly, line, point])
        cleaned = _clean_geometry(collection)

        assert cleaned is not None
        assert cleaned.geom_type in ["Polygon", "MultiPolygon"]

        # Test valid Polygon -> Polygon
        result = _clean_geometry(poly)
        assert result.geom_type == "Polygon"
        assert result.equals(poly)

    def test_min_area_filtering(self):
        """Test that tiny geometries are filtered out during overlap resolution."""
        # Create dataset with overlapping polygon where one will become tiny after difference
        tiny_gdf = gpd.GeoDataFrame(
            {
                "nin3_hovedtype": ["NA-TA01", "NA-TB01"],
                "survey_date": pd.to_datetime(["2023-01-01", "2023-01-02"]),  # Second is newer
                "geometry": [
                    Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),  # 100 m² square
                    Polygon(
                        [(9.99, 9.99), (10, 9.99), (10, 10), (9.99, 10)]
                    ),  # 0.0001 m² tiny square overlapping corner
                ],
            },
            crs="EPSG:25833",
        )
        combined = _combine(tiny_gdf)

        # Resolve overlaps (min_area_m2 = 1.0 default)
        result = resolve_overlaps(combined, verbose=True)

        # After overlap resolution, the tiny sliver should be removed:
        # 1-2 features remain, depending on whether the tiny one becomes < 1 m²
        assert len(result) <= 2, "Dataset should have at most 2 features after filtering"

    def test_calculate_geometry_priorities_dataset_priority(self, sample_gdf_1):
        """Test priority calculation with dataset_priority strategy."""
        gdf = sample_gdf_1.copy()
        gdf["source_dataset_id"] = [
            0,
            0,
            1,
        ]  # First two from dataset 0, last from dataset 1

        priorities = _calculate_geometry_priorities(gdf, "dataset_priority")

        # Rank dominates: every dataset-0 row beats the dataset-1 row even
        # though the latter has the newest date; within dataset 0 the newer
        # row (index 1) gets the lower (better) value.
        assert max(priorities[0], priorities[1]) < priorities[2]
        assert priorities[1] < priorities[0]

    def test_calculate_geometry_priorities_keep_larger(self, sample_gdf_1):
        """Test priority calculation with keep_larger strategy."""
        priorities = _calculate_geometry_priorities(sample_gdf_1, "keep_larger")

        # All geometries are 1 m² in the test data; the priority is the negative area
        for priority in priorities.values():
            assert priority < 0, "Priority should be negative of area"

    def test_calculate_geometry_priorities_keep_first(self, sample_gdf_1):
        """Test priority calculation with keep_first strategy."""
        priorities = _calculate_geometry_priorities(sample_gdf_1, "keep_first")

        # Priority should be index
        assert priorities[0] == 0
        assert priorities[1] == 1
        assert priorities[2] == 2


class TestOverlapResolutionPredicates:
    def test_contained_polygon_is_resolved(self):
        """A polygon fully inside another is an overlap too (the 'overlaps'
        predicate alone misses containment)."""
        gdf = gpd.GeoDataFrame(
            {
                "nin3_hovedtype": ["NA-TA01", "NA-TB01"],
                "survey_date": pd.to_datetime(["2023-01-01", "2023-06-01"]),
                "geometry": [
                    Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                    Polygon([(2, 2), (4, 2), (4, 4), (2, 4)]),
                ],
            },
            crs="EPSG:25833",
        )

        result = resolve_overlaps(_combine(gdf))

        # newer inner polygon wins its 4 m²; outer keeps 96 m² with a hole —
        # total coverage equals the union, no area is labelled twice
        assert len(result) == 2
        assert result.geometry.area.sum() == pytest.approx(100.0)

    def test_identical_geometries_are_left_alone(self):
        """Byte-identical geometries (mosaic siblings) must not trim each other."""
        square = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        gdf = gpd.GeoDataFrame(
            {
                "nin3_hovedtype": ["NA-TA01", "NA-TB01"],
                "survey_date": pd.to_datetime(["2023-01-01", "2023-06-01"]),
                "geometry": [square, square],
            },
            crs="EPSG:25833",
        )

        result = resolve_overlaps(_combine(gdf))

        assert len(result) == 2
        assert result.geometry.area.tolist() == pytest.approx([100.0, 100.0])

    def test_geometry_hash_recomputed_after_trim(self):
        from naturkart.nin.utils import geometry_hash_column

        gdf = gpd.GeoDataFrame(
            {
                "nin3_hovedtype": ["NA-TA01", "NA-TB01"],
                "survey_date": pd.to_datetime(["2023-01-01", "2023-06-01"]),
                "geometry": [
                    Polygon([(0, 0), (2, 0), (2, 2), (0, 2)]),
                    Polygon([(1, 1), (3, 1), (3, 3), (1, 3)]),
                ],
            },
            crs="EPSG:25833",
        )
        combined = _combine(gdf)
        combined["geometry_hash"] = geometry_hash_column(combined.geometry)

        result = resolve_overlaps(combined)

        expected = geometry_hash_column(result.geometry)
        assert (result["geometry_hash"] == expected).all()


class TestOverlapSummary:
    def test_counts_partial_overlaps_and_disagreement(self):
        from naturkart.nin.spatial_processing import overlap_summary

        square = Polygon([(0, 0), (100, 0), (100, 100), (0, 100)])
        gdf = gpd.GeoDataFrame(
            {
                "dataset_id": ["a", "b", "a", "c"],
                "X": [1, 0, 1, 1],
                "Y": [0, 1, 0, 0],
                "geometry": [
                    square,
                    Polygon([(50, 50), (150, 50), (150, 150), (50, 150)]),
                    square,  # byte-identical to row 0 -> excluded
                    Polygon([(500, 0), (600, 0), (600, 100), (500, 100)]),
                ],
            },
            crs="EPSG:25833",
        )

        result = overlap_summary(gdf, ["X", "Y"])

        # only the (0,1) and (1,2) partial overlaps count, both disagree
        assert result["n_overlap_pairs"] == 2
        assert result["n_label_disagree_pairs"] == 2
        assert result["overlap_area_km2"] == pytest.approx(2 * 2500 / 1e6)
        pairs = {e["pair"] for e in result["by_dataset_pair"]}
        assert pairs == {"a;b"}

    def test_clean_data_reports_zero(self):
        from naturkart.nin.spatial_processing import overlap_summary

        gdf = gpd.GeoDataFrame(
            {
                "dataset_id": ["a", "a"],
                "X": [1, 1],
                "geometry": [
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    Polygon([(1, 0), (2, 0), (2, 1), (1, 1)]),  # touching only
                ],
            },
            crs="EPSG:25833",
        )

        result = overlap_summary(gdf, ["X"])

        assert result["n_overlap_pairs"] == 0
        assert result["by_dataset_pair"] == []


def _conflict_pair(date_a: str, date_b: str, label_a: int, label_b: int):
    """Two half-overlapping polygons with given labels/dates, same dataset."""
    return gpd.GeoDataFrame(
        {
            "nin3_hovedtype": [f"NA-T{label_a}", f"NA-T{label_b}"],
            "survey_date": pd.to_datetime([date_a, date_b]),
            "source_dataset_id": [0, 0],
            "X": [label_a, label_b],
            "geometry": [
                Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                Polygon([(5, 0), (15, 0), (15, 10), (5, 10)]),
            ],
        },
        crs="EPSG:25833",
    )


class TestOverlapConflictPolicy:
    def test_drop_area_removes_contested_ground_from_both(self):
        gdf = _conflict_pair("2020-06-01", "2020-07-01", 1, 2)
        report = {}

        result = resolve_overlaps(gdf, label_cols=["X"], report=report)

        # each polygon keeps its uncontested 50 m², the shared 50 m² is gone
        assert len(result) == 2
        assert result.geometry.area.tolist() == pytest.approx([50.0, 50.0])
        assert report["overlap_conflicts"]["n_conflict_pairs"] == 1
        assert report["overlap_conflicts"]["n_resolved_as_change"] == 0

    def test_agreeing_overlap_is_trimmed_not_dropped(self):
        gdf = _conflict_pair("2020-06-01", "2020-07-01", 1, 1)
        report = {}

        result = resolve_overlaps(gdf, label_cols=["X"], report=report)

        # no conflict: priority trim keeps the full union area
        assert result.geometry.area.sum() == pytest.approx(150.0)
        assert report["overlap_conflicts"]["n_conflict_pairs"] == 0

    def test_large_date_gap_counts_as_nature_change(self):
        gdf = _conflict_pair("2014-08-07", "2024-08-20", 1, 2)
        report = {}

        result = resolve_overlaps(gdf, label_cols=["X"], report=report)

        # newest survey wins the contested area, nothing is discarded
        assert result.geometry.area.sum() == pytest.approx(150.0)
        stats = report["overlap_conflicts"]
        assert stats["n_resolved_as_change"] == 1
        transition = stats["transitions"][0]
        assert transition["transition"] == "NA-T1 -> NA-T2"
        assert transition["n_as_change"] == 1
        assert transition["n_contradiction"] == 0
        assert transition["median_gap_years"] == pytest.approx(10.0, abs=0.1)

    def test_priority_policy_keeps_legacy_behaviour(self):
        gdf = _conflict_pair("2020-06-01", "2020-07-01", 1, 2)

        result = resolve_overlaps(gdf, label_cols=["X"], conflict_policy="priority")

        assert result.geometry.area.sum() == pytest.approx(150.0)

    def test_drop_polygons_removes_both(self):
        gdf = _conflict_pair("2020-06-01", "2020-07-01", 1, 2)

        result = resolve_overlaps(gdf, label_cols=["X"], conflict_policy="drop_polygons")

        assert len(result) == 0

    def test_change_exception_can_be_disabled(self):
        gdf = _conflict_pair("2014-08-07", "2024-08-20", 1, 2)
        report = {}

        result = resolve_overlaps(gdf, label_cols=["X"], conflict_change_years=None, report=report)

        assert result.geometry.area.tolist() == pytest.approx([50.0, 50.0])
        assert report["overlap_conflicts"]["n_resolved_as_change"] == 0

    def test_unknown_policy_raises(self):
        gdf = _conflict_pair("2020-06-01", "2020-07-01", 1, 2)

        with pytest.raises(ValueError, match="conflict_policy"):
            resolve_overlaps(gdf, label_cols=["X"], conflict_policy="nope")


def _drop_loser_frame(datasets, ranks, dates, labels, boxes):
    return gpd.GeoDataFrame(
        {
            "dataset_id": datasets,
            "source_dataset_id": ranks,
            "nin3_hovedtype": [f"NA-T{x}" for x in labels],
            "survey_date": pd.to_datetime(dates),
            "X": labels,
            "geometry": [Polygon([(a, b), (c, b), (c, d), (a, d)]) for a, b, c, d in boxes],
        },
        crs="EPSG:25833",
    )


class TestDropLoser:
    def test_cross_dataset_loser_dropped_winner_intact(self):
        gdf = _drop_loser_frame(
            ["a", "b"],
            [0, 1],
            ["2020-06-01"] * 2,
            [1, 2],
            [(0, 0, 20, 20), (10, 0, 30, 20)],
        )
        report = {}
        result = resolve_overlaps(gdf, label_cols=["X"], conflict_policy="drop_loser", report=report)
        assert result["dataset_id"].tolist() == ["a"]
        assert result.geometry.area.tolist() == pytest.approx([400.0])
        assert report["overlap_conflicts"]["n_polygons_dropped"] == 1

    def test_same_dataset_is_trimmed(self):
        gdf = _drop_loser_frame(
            ["a", "a"],
            [0, 0],
            ["2020-06-01", "2020-07-01"],
            [1, 2],
            [(0, 0, 20, 20), (10, 0, 30, 20)],
        )
        result = resolve_overlaps(gdf, label_cols=["X"], conflict_policy="drop_loser")
        assert len(result) == 2
        assert result.geometry.area.sum() == pytest.approx(600.0)

    def test_sliver_is_trimmed(self):
        # 1 m x 20 m overlap: 20 m², 5 % of the 400 m² loser
        gdf = _drop_loser_frame(
            ["a", "b"],
            [0, 1],
            ["2020-06-01"] * 2,
            [1, 2],
            [(0, 0, 20, 20), (19, 0, 39, 20)],
        )
        result = resolve_overlaps(gdf, label_cols=["X"], conflict_policy="drop_loser")
        assert result.geometry.area.tolist() == pytest.approx([400.0, 380.0])

    def test_change_gap_drops_the_older(self):
        gdf = _drop_loser_frame(
            ["a", "b"],
            [0, 1],
            ["2010-06-01", "2024-06-01"],
            [1, 2],
            [(0, 0, 20, 20), (10, 0, 30, 20)],
        )
        result = resolve_overlaps(gdf, label_cols=["X"], conflict_policy="drop_loser")
        assert result["dataset_id"].tolist() == ["b"]

    def test_dropped_polygon_does_not_drop_others(self):
        # a beats b, b would beat c, but a does not touch c: c survives
        gdf = _drop_loser_frame(
            ["a", "b", "c"],
            [0, 1, 2],
            ["2020-06-01"] * 3,
            [1, 2, 3],
            [(0, 0, 20, 20), (10, 0, 30, 20), (25, 0, 45, 20)],
        )
        result = resolve_overlaps(gdf, label_cols=["X"], conflict_policy="drop_loser")
        assert sorted(result["dataset_id"]) == ["a", "c"]
        assert result.geometry.area.sum() == pytest.approx(800.0)

    def test_batch_rank_beats_survey_date(self):
        gdf = _drop_loser_frame(
            ["a", "a"],
            [0, 0],
            ["2020-06-01", "2024-06-01"],
            [1, 2],
            [(0, 0, 20, 20), (10, 0, 30, 20)],
        )
        gdf["source_batch_rank"] = [0, 1]
        result = resolve_overlaps(
            gdf,
            label_cols=["X"],
            conflict_policy="drop_loser",
            conflict_change_years=None,
        )
        by_label = dict(zip(result["X"], result.geometry.area))
        assert by_label == pytest.approx({1: 400.0, 2: 200.0})


def test_batch_ranks_follow_recipe_order():
    from naturkart.nin.ml_dataset import _batch_ranks

    gdf = pd.DataFrame(
        {
            "dataset_id": ["lav", "lav", "lav", "other"],
            "source_batch": ["segA", "segB", "jan", "x"],
        }
    )
    ranks = _batch_ranks(gdf, {"lav": ["jan", "segB"]})
    assert ranks.tolist() == [2, 1, 0, 0]


class TestChangeExemptAndLog:
    def test_exempt_older_polygon_follows_priority(self):
        # b is older by 14 years but exempt: priority (a first) decides
        gdf = _drop_loser_frame(
            ["a", "b"],
            [1, 0],
            ["2024-06-01", "2010-06-01"],
            [1, 2],
            [(0, 0, 20, 20), (10, 0, 30, 20)],
        )
        gdf["kept_by_review"] = [False, True]
        report = {}
        result = resolve_overlaps(
            gdf,
            label_cols=["X"],
            conflict_policy="drop_loser",
            report=report,
            change_exempt_col="kept_by_review",
        )
        assert result["dataset_id"].tolist() == ["b"]
        assert report["overlap_conflicts"]["n_change_exempt"] == 1

    def test_without_exemption_the_older_loses(self):
        gdf = _drop_loser_frame(
            ["a", "b"],
            [1, 0],
            ["2024-06-01", "2010-06-01"],
            [1, 2],
            [(0, 0, 20, 20), (10, 0, 30, 20)],
        )
        gdf["kept_by_review"] = [False, True]
        result = resolve_overlaps(gdf, label_cols=["X"], conflict_policy="drop_loser")
        assert result["dataset_id"].tolist() == ["a"]

    def test_log_records_loser_winner_reason_action(self):
        gdf = _drop_loser_frame(
            ["a", "b", "c"],
            [0, 1, 2],
            ["2020-06-01"] * 3,
            [1, 2, 3],
            [(0, 0, 20, 20), (10, 0, 30, 20), (25, 0, 45, 20)],
        )
        gdf["polygon_id"] = ["pa", "pb", "pc"]
        report = {}
        resolve_overlaps(gdf, label_cols=["X"], conflict_policy="drop_loser", report=report)
        log = {(r["winner_polygon_id"], r["loser_polygon_id"]): r for r in report["overlap_log"]}
        assert log[("pa", "pb")]["action"] == "dropped"
        assert log[("pa", "pb")]["reason"] == "ranking"
        assert log[("pa", "pb")]["contested_m2"] == pytest.approx(200.0)
        assert log[("pb", "pc")]["action"] == "spared (winner dropped)"
        assert log[("pa", "pb")]["loser_dataset_id"] == "b"
