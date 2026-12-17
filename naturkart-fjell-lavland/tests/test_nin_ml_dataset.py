"""
Tests for the ml-dataset recipe pipeline.

Covers the dataset_priority overlap resolution: the recipe must rank the
datasets, and the higher-ranked dataset's polygons win overlapping areas.
"""

import click
import geopandas as gpd
import pandas as pd
import pytest
import yaml
from shapely.geometry import Polygon, box

from naturkart.nin.ml_dataset import (
    create_ml_dataset,
    rank_and_resolve_overlaps,
)


@pytest.fixture
def combined_parquet(tmp_path):
    """A minimal combined dataset: two sources with one overlapping polygon each."""
    gdf = gpd.GeoDataFrame(
        {
            "dataset_id": ["field", "digital"],
            "nin3_hovedtype": ["NA-TA01", "NA-TB01"],
            "geometry": [
                Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]),
                Polygon([(5, 5), (15, 5), (15, 15), (5, 15)]),  # overlaps first
            ],
        },
        crs="EPSG:25833",
    )
    path = tmp_path / "combined.parquet"
    gdf.to_parquet(path, index=False)
    return path


def _write_recipe(tmp_path, **extra):
    recipe = {
        "name": "test_ds",
        "version": "v1",
        "source": str(tmp_path / "combined.parquet"),
        "output_dir": str(tmp_path / "out"),
        "target": {"type": "hovedtype_onehot"},
        "resolve_overlaps": False,
        **extra,
    }
    path = tmp_path / "recipe.yaml"
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(recipe, f)
    return path


class TestTargetBlock:
    def test_missing_target_aborts(self, tmp_path, combined_parquet):
        """A recipe without a target block must abort."""
        recipe_path = _write_recipe(tmp_path, target=None)

        with pytest.raises(click.ClickException):
            create_ml_dataset(recipe_path, dry_run=True, verbose=False)

    def test_unknown_target_type_aborts(self, tmp_path, combined_parquet):
        recipe_path = _write_recipe(tmp_path, target={"type": "does_not_exist"})

        with pytest.raises(click.ClickException):
            create_ml_dataset(recipe_path, dry_run=True, verbose=False)

    def test_labels_encoded_from_observational_columns(self, tmp_path, combined_parquet):
        """The hovedtype_onehot target builds the -1/0/1 matrix at recipe time."""
        recipe_path = _write_recipe(tmp_path, drop_empty_classes=True)

        create_ml_dataset(recipe_path, dry_run=False, verbose=False)

        result = gpd.read_parquet(tmp_path / "out" / "test_ds_v1.parquet")
        assert set(result["nin3_hovedtype"]) == {"NA-TA01", "NA-TB01"}
        assert result.loc[result["nin3_hovedtype"] == "NA-TA01", "NA-TA01"].iloc[0] == 1
        assert result.loc[result["nin3_hovedtype"] == "NA-TA01", "NA-TB01"].iloc[0] == 0
        assert str(result["NA-TA01"].dtype) == "int8"

    def test_provenance_records_labels_and_lineage(self, tmp_path, combined_parquet):
        recipe_path = _write_recipe(tmp_path)

        create_ml_dataset(recipe_path, dry_run=False, verbose=False)

        with open(tmp_path / "out" / "test_ds_v1.yaml", encoding="utf-8") as f:
            enriched = yaml.safe_load(f)
        provenance = enriched["provenance"]
        assert enriched["target"] == {"type": "hovedtype_onehot"}
        assert set(provenance["label_columns"]) >= {"NA-TA01", "NA-TB01"}
        assert "recipe_hash" in provenance
        assert "git_commit" in provenance


class TestDatasetPriorityOverlapResolution:
    def test_requires_priority_list(self, tmp_path, combined_parquet):
        """dataset_priority strategy without a ranking list must abort."""
        recipe_path = _write_recipe(tmp_path, resolve_overlaps=True)

        with pytest.raises(click.ClickException):
            create_ml_dataset(recipe_path, dry_run=True, verbose=False)

    def test_unranked_dataset_aborts(self, tmp_path, combined_parquet):
        """Every dataset_id in the data must appear in the ranking."""
        recipe_path = _write_recipe(tmp_path, resolve_overlaps=True, dataset_priority=["field"])

        with pytest.raises(click.ClickException):
            create_ml_dataset(recipe_path, dry_run=True, verbose=False)

    def test_higher_priority_dataset_wins_overlap(self, tmp_path, combined_parquet):
        """The top-ranked dataset keeps its polygon; the other is trimmed."""
        recipe_path = _write_recipe(
            tmp_path,
            resolve_overlaps=True,
            dataset_priority=["field", "digital"],
            overlap_conflict_policy="priority",
        )

        create_ml_dataset(recipe_path, dry_run=False, verbose=False)

        result = gpd.read_parquet(tmp_path / "out" / "test_ds_v1.parquet")
        assert len(result) == 2

        # No overlaps remain
        overlaps = result.sjoin(result, predicate="overlaps", how="inner")
        overlaps = overlaps[overlaps.index < overlaps["index_right"]]
        assert len(overlaps) == 0

        # field (rank 0) keeps its full 100 m²; digital lost the 25 m² overlap
        field_area = result.loc[result["dataset_id"] == "field"].geometry.area.sum()
        digital_area = result.loc[result["dataset_id"] == "digital"].geometry.area.sum()
        assert field_area == pytest.approx(100.0)
        assert digital_area == pytest.approx(75.0)

        # The internal ranking column does not leak into the output
        assert "source_dataset_id" not in result.columns

    def test_conflicting_overlap_area_dropped_by_default(self, tmp_path, combined_parquet):
        """Default drop_area: neither dataset keeps ground they label differently."""
        recipe_path = _write_recipe(
            tmp_path,
            resolve_overlaps=True,
            dataset_priority=["field", "digital"],
        )

        create_ml_dataset(recipe_path, dry_run=False, verbose=False)

        result = gpd.read_parquet(tmp_path / "out" / "test_ds_v1.parquet")
        # both polygons lose the contested 25 m² (100 -> 75, 100 -> 75)
        assert result.geometry.area.sum() == pytest.approx(150.0)


class TestSummaryAndOverrides:
    def test_returns_summary_dict(self, tmp_path, combined_parquet):
        recipe_path = _write_recipe(tmp_path)

        summary = create_ml_dataset(recipe_path, dry_run=False, verbose=False)

        assert summary["name"] == "test_ds"
        assert summary["version"] == "v1"
        assert summary["rows"] == 2
        assert summary["output_path"].exists()
        assert summary["recipe_copy_path"].exists()
        assert summary["report_path"].exists()
        assert summary["n_label_columns"] == 2

    def test_dry_run_returns_none(self, tmp_path, combined_parquet):
        recipe_path = _write_recipe(tmp_path)

        assert create_ml_dataset(recipe_path, dry_run=True, verbose=False) is None

    def test_overrides_applied_and_recorded(self, tmp_path, combined_parquet):
        """Overrides redirect the run and are recorded in the enriched recipe."""
        recipe_path = _write_recipe(tmp_path, source="/nonexistent/stale.parquet", output_dir="/nonexistent")
        out_dir = tmp_path / "export_out"

        summary = create_ml_dataset(
            recipe_path,
            dry_run=False,
            verbose=False,
            override_source=combined_parquet,
            override_output_dir=out_dir,
        )

        assert summary["output_path"] == out_dir / "test_ds_v1.parquet"
        assert summary["output_path"].exists()
        with open(out_dir / "test_ds_v1.yaml", encoding="utf-8") as f:
            enriched = yaml.safe_load(f)
        assert enriched["source"] == str(combined_parquet)
        assert enriched["output_dir"] == str(out_dir)


class TestBatchFiltering:
    """Recipes select sub-deliveries of a dataset via source_batch."""

    @pytest.fixture
    def batched_gdf(self):
        return gpd.GeoDataFrame(
            {
                "dataset_id": ["fgeo_desktop"] * 3,
                "source_batch": ["tc03_202603", "forest_202606", "forest_202606"],
                "geometry": [
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
                    Polygon([(4, 4), (5, 4), (5, 5), (4, 5)]),
                ],
            },
            crs="EPSG:25833",
        )

    def test_exclude_batches_drops_only_that_delivery(self, batched_gdf):
        from naturkart.nin.ml_dataset import _apply_membership_filter

        result = _apply_membership_filter(batched_gdf, "source_batch", None, ["forest_202606"], "batches")

        assert len(result) == 1
        assert result["source_batch"].tolist() == ["tc03_202603"]

    def test_include_batches_keeps_only_that_delivery(self, batched_gdf):
        from naturkart.nin.ml_dataset import _apply_membership_filter

        result = _apply_membership_filter(batched_gdf, "source_batch", ["forest_202606"], None, "batches")

        assert len(result) == 2

    def test_unknown_batch_name_aborts(self, batched_gdf):
        from naturkart.nin.ml_dataset import _apply_membership_filter

        with pytest.raises(click.ClickException):
            _apply_membership_filter(batched_gdf, "source_batch", None, ["typo_batch"], "batches")

    def test_unknown_dataset_name_aborts(self, batched_gdf):
        """A stale exclude list must fail loudly, not silently readmit rows."""
        from naturkart.nin.ml_dataset import _apply_membership_filter

        with pytest.raises(click.ClickException):
            _apply_membership_filter(batched_gdf, "dataset_id", None, ["old_name"], "datasets")

    def test_no_filter_is_a_passthrough(self, batched_gdf):
        from naturkart.nin.ml_dataset import _apply_membership_filter

        result = _apply_membership_filter(batched_gdf, "source_batch", None, None, "batches")

        assert len(result) == 3


def _review_frame(datasets, kept, labels, boxes, dates=None):
    return gpd.GeoDataFrame(
        {
            "polygon_id": [f"p{i}" for i in range(len(datasets))],
            "dataset_id": datasets,
            "nin3_hovedtype": [f"NA-T{x}" for x in labels],
            "survey_date": pd.to_datetime(dates or ["2020-06-01"] * len(datasets)),
            "kept_by_review": kept,
            "X": labels,
            "geometry": [box(*b) for b in boxes],
        },
        crs="EPSG:25833",
    )


_KEPT_RECIPE = {
    "dataset_priority": ["field", "kept_by_review", "fkb", "desk", "md"],
    "overlap_conflict_policy": "drop_loser",
}


class TestKeptByReviewRanking:
    def test_kept_polygon_beats_higher_ranked_dataset(self):
        gdf = _review_frame(["fkb", "desk"], [False, True], [1, 2], [(0, 0, 20, 20), (10, 0, 30, 20)])
        report = {}
        out = rank_and_resolve_overlaps(gdf, _KEPT_RECIPE, ["X"], report=report)
        assert out["dataset_id"].tolist() == ["desk"]
        assert report["overlap_log"][0]["reason"] == "kept_by_review"
        assert report["overlap_conflicts"]["n_won_by_review"] == 1

    def test_fieldwork_stays_above_kept(self):
        gdf = _review_frame(["field", "desk"], [False, True], [1, 2], [(0, 0, 20, 20), (10, 0, 30, 20)])
        out = rank_and_resolve_overlaps(gdf, _KEPT_RECIPE, ["X"])
        assert out["dataset_id"].tolist() == ["field"]

    def test_two_kept_polygons_follow_dataset_order(self):
        gdf = _review_frame(["md", "desk"], [True, True], [1, 2], [(0, 0, 20, 20), (10, 0, 30, 20)])
        report = {}
        out = rank_and_resolve_overlaps(gdf, _KEPT_RECIPE, ["X"], report=report)
        assert out["dataset_id"].tolist() == ["desk"]
        assert report["overlap_log"][0]["reason"] == "ranking"

    def test_kept_older_survey_is_not_lost_as_change(self):
        gdf = _review_frame(
            ["fkb", "md"],
            [False, True],
            [1, 2],
            [(0, 0, 20, 20), (10, 0, 30, 20)],
            dates=["2024-06-01", "2012-06-01"],
        )
        out = rank_and_resolve_overlaps(gdf, _KEPT_RECIPE, ["X"])
        assert out["dataset_id"].tolist() == ["md"]

    def test_without_the_entry_ranking_is_unchanged(self):
        recipe = {
            "dataset_priority": ["field", "fkb", "desk", "md"],
            "overlap_conflict_policy": "drop_loser",
        }
        gdf = _review_frame(["fkb", "desk"], [False, True], [1, 2], [(0, 0, 20, 20), (10, 0, 30, 20)])
        out = rank_and_resolve_overlaps(gdf, recipe, ["X"])
        assert out["dataset_id"].tolist() == ["fkb"]

    def test_entry_without_column_raises(self):
        gdf = _review_frame(["fkb", "desk"], [False, True], [1, 2], [(0, 0, 20, 20), (10, 0, 30, 20)]).drop(
            columns="kept_by_review"
        )
        with pytest.raises(click.ClickException, match="kept_by_review"):
            rank_and_resolve_overlaps(gdf, _KEPT_RECIPE, ["X"])


def _identical_geometry_source(tmp_path, datasets, labels, kept=None):
    """Rows sharing one byte-identical geometry, in the given file order."""
    n = len(datasets)
    gdf = gpd.GeoDataFrame(
        {
            "dataset_id": datasets,
            "polygon_id": [f"{d}_h" for d in datasets],
            "geometry_hash": ["h"] * n,
            "nin3_hovedtype": labels,
            "kept_by_review": kept or [False] * n,
            "geometry": [box(0, 0, 20, 20)] * n,
        },
        crs="EPSG:25833",
    )
    gdf.to_parquet(tmp_path / "combined.parquet", index=False)


class TestIdenticalGeometryRanking:
    """Rows on one geometry are resolved by dataset_priority, not file order."""

    def _run(self, tmp_path, priority):
        recipe_path = _write_recipe(
            tmp_path,
            resolve_overlaps=True,
            dataset_priority=priority,
            overlap_conflict_policy="drop_loser",
        )
        create_ml_dataset(recipe_path, dry_run=False, verbose=False)
        return gpd.read_parquet(tmp_path / "out" / "test_ds_v1.parquet")

    def test_same_label_duplicate_keeps_higher_ranked_row(self, tmp_path):
        _identical_geometry_source(tmp_path, ["md", "screened"], ["NA-TG01"] * 2)
        out = self._run(tmp_path, ["screened", "md"])
        assert out["dataset_id"].tolist() == ["screened"]

    def test_same_label_duplicate_keeps_kept_by_review_row(self, tmp_path):
        _identical_geometry_source(tmp_path, ["md", "desk"], ["NA-TE01"] * 2, kept=[False, True])
        out = self._run(tmp_path, ["kept_by_review", "md", "desk"])
        assert out["dataset_id"].tolist() == ["desk"]

    def test_conflict_keeps_higher_ranked_label(self, tmp_path):
        _identical_geometry_source(tmp_path, ["md", "screened"], ["NA-TC08", "NA-TG01"])
        out = self._run(tmp_path, ["screened", "md"])
        assert out["dataset_id"].tolist() == ["screened"]
        assert out["NA-TG01"].tolist() == [1]

    def test_conflict_with_equal_rank_still_drops(self, tmp_path):
        gdf_path = tmp_path / "combined.parquet"
        _identical_geometry_source(tmp_path, ["md", "md2"], ["NA-TC08", "NA-TG01"])
        gdf = gpd.read_parquet(gdf_path)
        gdf["dataset_id"] = "md"
        gdf["polygon_id"] = ["md_h1", "md_h2"]
        gdf.to_parquet(gdf_path, index=False)
        recipe_path = _write_recipe(
            tmp_path,
            resolve_overlaps=True,
            dataset_priority=["md"],
            overlap_conflict_policy="drop_loser",
            drop_empty_classes=False,
        )
        create_ml_dataset(recipe_path, dry_run=False, verbose=False)
        out = gpd.read_parquet(tmp_path / "out" / "test_ds_v1.parquet")
        assert len(out) == 0
