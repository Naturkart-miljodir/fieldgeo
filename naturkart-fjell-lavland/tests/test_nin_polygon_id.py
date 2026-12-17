"""polygon_id identifies a polygon; registration_id identifies a source record.

polygon_id is derived from the geometry, so it is unique per distinct polygon
and stable across reruns and re-deliveries. registration_id carries the
source's own numbering and is explicitly allowed to repeat or be absent.
"""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient

from naturkart.nin.config_validator import ConfigValidator
from naturkart.nin.harmonizer import DatasetHarmonizer
from naturkart.nin.utils import geometry_hash_column


@pytest.fixture
def harmonizer():
    return DatasetHarmonizer()


def _gdf(codes, ids, points):
    return gpd.GeoDataFrame(
        {
            "kode": codes,
            "id": ids,
            "geometry": [Point(x, y) for x, y in points],
        },
        crs="EPSG:25833",
    )


def _config(dataset_id="test_ds"):
    return {
        "dataset_id": dataset_id,
        "nin_version": "NiN3.0",
        "column_mappings": {
            "geometry": "geometry",
            "id": "registration_id",
            "kode": "nin3_hovedtype",
        },
    }


def _harmonize(harmonizer, gdf, config=None):
    return harmonizer.harmonize_dataset_from_config(gdf=gdf, config=config or _config(), verbose=False)


class TestPolygonId:
    def test_derived_from_geometry_hash(self, harmonizer):
        out = _harmonize(harmonizer, _gdf(["NA-TE05"], ["a"], [(0, 0)]))
        assert out["polygon_id"].iloc[0] == "test_ds_" + out["geometry_hash"].iloc[0]

    def test_distinct_geometries_get_distinct_ids(self, harmonizer):
        out = _harmonize(harmonizer, _gdf(["NA-TE05"] * 3, ["a", "b", "c"], [(0, 0), (1, 1), (2, 2)]))
        assert out["polygon_id"].nunique() == 3

    def test_rows_on_one_polygon_share_the_id(self, harmonizer):
        """Mosaic registrations describe one polygon, so they share polygon_id."""
        out = _harmonize(harmonizer, _gdf(["NA-TE05", "NA-VE01"], ["a", "b"], [(0, 0), (0, 0)]))
        assert out["polygon_id"].nunique() == 1
        assert out["registration_id"].tolist() == ["test_ds_a", "test_ds_b"]

    def test_stable_when_new_polygons_are_added(self, harmonizer):
        """The whole point: a re-delivery must not renumber existing polygons."""
        first = _harmonize(harmonizer, _gdf(["NA-TE05"] * 2, ["a", "b"], [(0, 0), (1, 1)]))
        second = _harmonize(
            harmonizer,
            _gdf(["NA-TE05"] * 3, ["a", "b", "c"], [(0, 0), (1, 1), (2, 2)]),
        )
        assert second["polygon_id"].tolist()[:2] == first["polygon_id"].tolist()

    def test_stable_under_row_order(self, harmonizer):
        forward = _harmonize(harmonizer, _gdf(["NA-TE05"] * 2, ["a", "b"], [(0, 0), (1, 1)]))
        reversed_ = _harmonize(harmonizer, _gdf(["NA-TE05"] * 2, ["b", "a"], [(1, 1), (0, 0)]))
        assert set(forward["polygon_id"]) == set(reversed_["polygon_id"])

    def test_prefixed_with_dataset_id(self, harmonizer):
        out = _harmonize(harmonizer, _gdf(["NA-TE05"], ["a"], [(0, 0)]), _config("other_ds"))
        assert out["polygon_id"].iloc[0].startswith("other_ds_")


class TestCanonicalGeometryHash:
    """The hash follows the shape, not how a delivery happens to store it."""

    square = Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])

    def _hash(self, *geoms):
        return geometry_hash_column(gpd.GeoSeries(list(geoms))).tolist()

    def test_one_part_multipolygon_hashes_as_its_polygon(self):
        a, b = self._hash(self.square, MultiPolygon([self.square]))
        assert a == b

    def test_ring_start_and_orientation_do_not_matter(self):
        rotated = Polygon([(1, 1), (1, 0), (0, 0), (0, 1)])
        a, b, c = self._hash(self.square, rotated, orient(self.square, sign=1.0))
        assert a == b == c

    def test_two_part_multipolygon_differs_from_either_part(self):
        other = Polygon([(5, 5), (5, 6), (6, 6), (6, 5)])
        whole, part = self._hash(MultiPolygon([self.square, other]), self.square)
        assert whole != part

    def test_missing_geometry_has_no_hash(self):
        assert self._hash(None) == [None]


class TestRegistrationId:
    def test_carries_the_source_id_prefixed(self, harmonizer):
        out = _harmonize(harmonizer, _gdf(["NA-TE05"], ["4711"], [(0, 0)]))
        assert out["registration_id"].iloc[0] == "test_ds_4711"

    def test_may_repeat_across_distinct_polygons(self, harmonizer):
        """Sources restart numbering per delivery — that must not break output."""
        out = _harmonize(harmonizer, _gdf(["NA-TE05"] * 2, ["1", "1"], [(0, 0), (1, 1)]))
        assert out["registration_id"].nunique() == 1
        assert out["polygon_id"].nunique() == 2

    def test_integer_ids_do_not_gain_a_float_suffix(self, harmonizer):
        gdf = _gdf(["NA-TE05", "NA-TE05"], [2757, None], [(0, 0), (1, 1)])
        out = _harmonize(harmonizer, gdf)
        assert out["registration_id"].iloc[0] == "test_ds_2757"


class TestValidation:
    def test_mapping_onto_polygon_id_is_rejected(self, tmp_path):
        """polygon_id is auto-generated; a mapping would be silently overwritten."""
        config = _config()
        config["column_mappings"]["id"] = "polygon_id"
        config["raw_dataset_path"] = "raw.gpkg"
        config["processed_save_path"] = "harmonized/test_ds.parquet"
        result = ConfigValidator().validate_config(config, tmp_path / "test_ds.yaml")
        assert not result.is_valid
        assert any("polygon_id" in error for error in result.errors)


class TestDedupSubsetValidation:
    """A subset naming an unmapped column would make the filter a silent no-op."""

    def _config_with_subset(self, subset):
        config = _config()
        config["raw_dataset_path"] = "raw.gpkg"
        config["processed_save_path"] = "harmonized/test_ds.parquet"
        config["quality_filters"] = [
            {
                "name": "remove_duplicates",
                "description": "Remove duplicate ids",
                "method": "drop_duplicates",
                "subset": subset,
            }
        ]
        return config

    def test_unmapped_subset_column_is_rejected(self, tmp_path):
        result = ConfigValidator().validate_config(self._config_with_subset(["polygon_id"]), tmp_path / "test_ds.yaml")
        assert not result.is_valid
        assert any("silently do nothing" in error for error in result.errors)

    def test_mapped_subset_column_passes(self, tmp_path):
        result = ConfigValidator().validate_config(
            self._config_with_subset(["registration_id"]), tmp_path / "test_ds.yaml"
        )
        assert not any("silently do nothing" in error for error in result.errors)


class TestDropDuplicatesKeepLatest:
    """Duplicates that are revisions of one record must resolve to the last."""

    def _harmonizer_filter(self, harmonizer, gdf, keep_latest_by=None):
        filter_config = {
            "name": "remove_reedits",
            "method": "drop_duplicates",
            "subset": ["registration_id"],
        }
        if keep_latest_by:
            filter_config["keep_latest_by"] = keep_latest_by
        return harmonizer._filter_drop_duplicates(gdf, filter_config, _config(), "remove_reedits")

    def _dupes(self):
        return gpd.GeoDataFrame(
            {
                "id": ["p1", "p1", "p2"],
                "kode": ["old", "new", "only"],
                "edited": ["2020-08-11 09:39", "2020-08-11 09:41", "2020-08-11 09:00"],
                "geometry": [Point(0, 0), Point(0, 0), Point(1, 1)],
            },
            crs="EPSG:25833",
        )

    def test_latest_edit_wins(self, harmonizer):
        out = self._harmonizer_filter(harmonizer, self._dupes(), "edited")
        assert out["kode"].tolist() == ["new", "only"]

    def test_without_tiebreaker_the_first_row_wins(self, harmonizer):
        out = self._harmonizer_filter(harmonizer, self._dupes())
        assert out["kode"].tolist() == ["old", "only"]

    def test_undated_rows_lose_to_dated_ones(self, harmonizer):
        gdf = self._dupes()
        gdf.loc[1, "edited"] = None
        out = self._harmonizer_filter(harmonizer, gdf, "edited")
        assert out["kode"].tolist() == ["old", "only"]

    def test_missing_tiebreaker_column_raises(self, harmonizer):
        with pytest.raises(ValueError, match="not in the source data"):
            self._harmonizer_filter(harmonizer, self._dupes(), "no_such_column")

    def test_absent_source_id_stays_absent(self, harmonizer):
        """A prefixed 'None' would read as a real registration."""
        out = _harmonize(harmonizer, _gdf(["NA-TE05", "NA-TE05"], ["a", None], [(0, 0), (1, 1)]))
        assert out["registration_id"].tolist()[0] == "test_ds_a"
        assert pd.isna(out["registration_id"].iloc[1])
