"""Tests for per-delivery raw source resolution and provenance capture."""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Point

from naturkart.nin.config_validator import ConfigValidator
from naturkart.nin.harmonizer import DatasetHarmonizer
from naturkart.nin.raw_sources import (
    DERIVED_FROM_COLUMN,
    SOURCE_BATCH_COLUMN,
    load_raw_sources,
    parse_raw_sources,
)


@pytest.fixture
def gdf_factory(tmp_path):
    """Write a small GeoPackage and return its path."""

    def _make(name: str, n: int = 2, crs: str = "EPSG:25833") -> str:
        gdf = gpd.GeoDataFrame(
            {
                "id": [f"{name}_{i}" for i in range(n)],
                "nin_kode": ["NA-TA01"] * n,
                "kilde": ["Sallir"] * n,
                "innsamlingstype": ["felt"] * n,
                "geometry": [Point(i, i) for i in range(n)],
            },
            crs=crs,
        )
        path = tmp_path / f"{name}.gpkg"
        gdf.to_file(path, driver="GPKG")
        return str(path)

    return _make


class TestParseRawSources:
    def test_string_entry_defaults_batch_to_file_stem(self, gdf_factory):
        path = gdf_factory("fieldwork_2025")
        sources = parse_raw_sources({"raw_dataset_paths": [path]})

        assert len(sources) == 1
        assert sources[0].batch == "fieldwork_2025"
        assert sources[0].derived_from is None

    def test_single_raw_dataset_path_is_supported(self, gdf_factory):
        path = gdf_factory("single")
        sources = parse_raw_sources({"raw_dataset_path": path})

        assert [s.batch for s in sources] == ["single"]

    def test_mapping_entry_overrides_batch_and_derived_from(self, gdf_factory):
        path = gdf_factory("raw")
        sources = parse_raw_sources(
            {"raw_dataset_paths": [{"path": path, "batch": "tc03_202603", "derived_from": "ar5"}]}
        )

        assert sources[0].batch == "tc03_202603"
        assert sources[0].derived_from == "ar5"

    def test_survey_date_fallback_is_read_per_batch(self, gdf_factory):
        path = gdf_factory("raw")
        sources = parse_raw_sources({"raw_dataset_paths": [{"path": path, "survey_date": "2025-07-01"}, path]})
        assert sources[0].survey_date == "2025-07-01"
        assert sources[1].survey_date is None

    def test_batch_nin_code_constant_is_stamped(self, gdf_factory):
        path = gdf_factory("raw")
        sources = parse_raw_sources({"raw_dataset_paths": [{"path": path, "nin_code": "NA-MB01|NA-LB01"}]})
        assert sources[0].nin_code == "NA-MB01|NA-LB01"
        gdf = load_raw_sources(sources)
        assert (gdf["batch_nin_code"] == "NA-MB01|NA-LB01").all()

    def test_rename_columns_is_applied_on_load(self, gdf_factory):
        path = gdf_factory("renamed")
        sources = parse_raw_sources(
            {"raw_dataset_paths": [{"path": path, "rename_columns": {"nin_kode": "hovedtype_kode"}}]}
        )
        gdf = load_raw_sources(sources)
        assert "hovedtype_kode" in gdf.columns
        assert "nin_kode" not in gdf.columns

    def test_rename_columns_naming_a_missing_column_raises(self, gdf_factory):
        path = gdf_factory("renamed")
        sources = parse_raw_sources({"raw_dataset_paths": [{"path": path, "rename_columns": {"nope": "id"}}]})
        with pytest.raises(KeyError, match="nope"):
            load_raw_sources(sources)

    def test_requires_review_is_stamped_per_batch(self, gdf_factory):
        trusted, flagged = gdf_factory("a"), gdf_factory("b")
        sources = parse_raw_sources(
            {
                "raw_dataset_paths": [
                    {"path": trusted},
                    {"path": flagged, "requires_review": True},
                ]
            }
        )
        gdf = load_raw_sources(sources)
        assert gdf.groupby("source_batch")["requires_review"].first().to_dict() == {
            "a": False,
            "b": True,
        }

    def test_review_exempt_hovedtyper_are_read_per_batch(self, gdf_factory):
        path = gdf_factory("a")
        entry = {
            "path": path,
            "requires_review": True,
            "review_exempt_hovedtyper": ["NA-TA01"],
        }
        assert parse_raw_sources({"raw_dataset_paths": [entry]})[0].review_exempt_hovedtyper == ("NA-TA01",)
        validator = ConfigValidator()
        errors = validator._validate_raw_sources({"raw_dataset_paths": [{**entry, "requires_review": False}]})
        assert any("review_exempt_hovedtyper" in e for e in errors)

    def test_review_exemption_lifts_flag_for_listed_classes_only(self, gdf_factory):
        path = gdf_factory("a")
        config = {
            "raw_dataset_paths": [
                {
                    "path": path,
                    "batch": "a",
                    "requires_review": True,
                    "review_exempt_hovedtyper": ["NA-TA01"],
                }
            ]
        }
        gdf = gpd.GeoDataFrame(
            {
                "source_batch": ["a", "a", "b"],
                "nin3_hovedtype": ["NA-TA01", "NA-TB01", "NA-TA01"],
                "requires_review": [True, True, True],
                "geometry": [Point(0, 0), Point(1, 1), Point(2, 2)],
            },
            crs="EPSG:25833",
        )
        result = DatasetHarmonizer._apply_review_exemptions(gdf, config)
        assert result["requires_review"].tolist() == [False, True, True]

    def test_expert_verified_is_stamped_and_excludes_requires_review(self, gdf_factory):
        path = gdf_factory("a")
        entry = {"path": path, "expert_verified": True}
        gdf = load_raw_sources(parse_raw_sources({"raw_dataset_paths": [entry]}))
        assert gdf["expert_verified"].all()
        errors = ConfigValidator()._validate_raw_sources({"raw_dataset_paths": [{**entry, "requires_review": True}]})
        assert any("expert_verified" in e for e in errors)

    def test_corrections_overwrite_matched_rows_after_rename(self, gdf_factory):
        path = gdf_factory("a", n=3)
        entry = {
            "path": path,
            "rename_columns": {"kilde": "producer"},
            "corrections": [{"match": {"id": ["a_1"]}, "set": {"producer": "MFU"}}],
        }
        gdf = load_raw_sources(parse_raw_sources({"raw_dataset_paths": [entry]}))
        assert gdf["producer"].tolist() == ["Sallir", "MFU", "Sallir"]
        assert gdf["source_correction"].isna().tolist() == [True, False, True]
        assert gdf["source_correction"].iloc[1] == "producer=Sallir->MFU"

    def test_correction_is_recorded_in_original_origin(self):
        gdf = gpd.GeoDataFrame(
            {
                "kilde": ["Biota", "Biota"],
                "source_correction": [None, "dato=2026-08-07->2025-08-07"],
                "geometry": [Point(0, 0), Point(1, 1)],
            },
            crs="EPSG:25833",
        )
        result = DatasetHarmonizer()._capture_source_origin(gdf, {"origin_columns": ["kilde"]})
        assert "source_correction" not in result.columns
        assert result["original_origin"].tolist() == [
            "kilde=Biota",
            "kilde=Biota;corrected:dato=2026-08-07->2025-08-07",
        ]

    @pytest.mark.parametrize("value", ["a_9", "nope"])
    def test_correction_that_matches_no_single_row_raises(self, gdf_factory, value):
        path = gdf_factory("a")
        entry = {
            "path": path,
            "corrections": [{"match": {"id": [value]}, "set": {"kilde": "MFU"}}],
        }
        with pytest.raises(ValueError, match="expected 1"):
            load_raw_sources(parse_raw_sources({"raw_dataset_paths": [entry]}))

    def test_correction_with_expected_rows_matches_on_all_columns(self, gdf_factory):
        path = gdf_factory("a", n=3)
        correction = {
            "match": {"id": ["a_0", "a_2"], "kilde": ["Sallir"]},
            "set": {"kilde": "MFU"},
            "expected_rows": 2,
        }
        entry = {"path": path, "corrections": [correction]}
        gdf = load_raw_sources(parse_raw_sources({"raw_dataset_paths": [entry]}))
        assert gdf["kilde"].tolist() == ["MFU", "Sallir", "MFU"]
        assert gdf["source_correction"].tolist()[::2] == ["kilde=Sallir->MFU"] * 2
        assert gdf["source_correction"].isna().tolist() == [False, True, False]
        assert not ConfigValidator()._validate_raw_sources({"raw_dataset_paths": [entry]})

    def test_correction_with_wrong_expected_rows_raises(self, gdf_factory):
        entry = {
            "path": gdf_factory("a", n=3),
            "corrections": [
                {
                    "match": {"kilde": ["Sallir"]},
                    "set": {"kilde": "MFU"},
                    "expected_rows": 2,
                }
            ],
        }
        with pytest.raises(ValueError, match="hits 3 rows .* expected 2"):
            load_raw_sources(parse_raw_sources({"raw_dataset_paths": [entry]}))

    def test_multi_column_correction_needs_expected_rows(self, gdf_factory):
        entry = {
            "path": gdf_factory("a"),
            "corrections": [{"match": {"id": ["a_1"], "kilde": ["Sallir"]}, "set": {"kilde": "MFU"}}],
        }
        errors = ConfigValidator()._validate_raw_sources({"raw_dataset_paths": [entry]})
        assert any("malformed correction" in e for e in errors)

    def test_malformed_correction_is_a_validation_error(self, gdf_factory):
        entry = {
            "path": gdf_factory("a"),
            "corrections": [{"match": {"id": "a_1"}, "set": {"kilde": "MFU"}}],
        }
        errors = ConfigValidator()._validate_raw_sources({"raw_dataset_paths": [entry]})
        assert any("malformed correction" in e for e in errors)

    def test_trusted_registration_supersedes_unverified_duplicate(self):
        square, other = Point(0, 0).buffer(1), Point(5, 5).buffer(1)
        gdf = gpd.GeoDataFrame(
            {
                "original_nin_codes": ["TA01", "NA-TA01", "TA01", "NA-TG01", "TB01"],
                "requires_review": [True, False, True, False, True],
                "source_batch": ["old", "v2", "old", "v2", "old"],
                "geometry": [square, square, other, other, Point(9, 9).buffer(1)],
            },
            crs="EPSG:25833",
        )
        config = {"preprocessing": {"spatial_deduplication": {"conflict_policy": "drop_conflicts"}}}
        result = DatasetHarmonizer()._apply_spatial_deduplication(gdf, config)
        assert sorted(result["source_batch"]) == ["old", "v2", "v2"]
        assert set(result.loc[result["source_batch"] == "v2", "original_nin_codes"]) == {"NA-TA01", "NA-TG01"}

    def test_mapping_without_batch_falls_back_to_stem(self, gdf_factory):
        path = gdf_factory("some_delivery")
        sources = parse_raw_sources({"raw_dataset_paths": [{"path": path}]})

        assert sources[0].batch == "some_delivery"

    def test_dataset_level_derived_from_applies_to_every_batch(self, gdf_factory):
        sources = parse_raw_sources(
            {
                "raw_dataset_paths": [gdf_factory("a"), gdf_factory("b")],
                "derived_from": "manual digitization",
            }
        )

        assert [s.derived_from for s in sources] == ["manual digitization"] * 2

    def test_batch_level_derived_from_wins_over_dataset_level(self, gdf_factory):
        sources = parse_raw_sources(
            {
                "raw_dataset_paths": [
                    {"path": gdf_factory("a"), "derived_from": "ar5"},
                    gdf_factory("b"),
                ],
                "derived_from": "manual digitization",
            }
        )

        assert sources[0].derived_from == "ar5"
        assert sources[1].derived_from == "manual digitization"

    def test_missing_raw_inputs_raises(self):
        with pytest.raises(KeyError, match="no raw inputs"):
            parse_raw_sources({"dataset_id": "x"})

    def test_mapping_without_path_raises(self):
        with pytest.raises(KeyError, match="'path'"):
            parse_raw_sources({"raw_dataset_paths": [{"batch": "b"}]})

    def test_non_string_non_mapping_entry_raises(self):
        with pytest.raises(TypeError, match="path string or a mapping"):
            parse_raw_sources({"raw_dataset_paths": [42]})


class TestLoadRawSources:
    def test_each_row_carries_its_batch(self, gdf_factory):
        sources = parse_raw_sources(
            {
                "raw_dataset_paths": [
                    {"path": gdf_factory("first", n=2), "batch": "batch_one"},
                    {"path": gdf_factory("second", n=3), "batch": "batch_two"},
                ]
            }
        )

        gdf = load_raw_sources(sources)

        assert len(gdf) == 5
        assert gdf[SOURCE_BATCH_COLUMN].tolist() == ["batch_one"] * 2 + ["batch_two"] * 3

    def test_derived_from_is_stamped_per_batch(self, gdf_factory):
        sources = parse_raw_sources(
            {
                "raw_dataset_paths": [
                    {"path": gdf_factory("obs", n=1)},
                    {"path": gdf_factory("drawn", n=1), "derived_from": "ar5"},
                ]
            }
        )

        gdf = load_raw_sources(sources)

        assert gdf[DERIVED_FROM_COLUMN].tolist() == [None, "ar5"]

    def test_files_are_reprojected_to_the_first_crs(self, gdf_factory):
        sources = parse_raw_sources(
            {
                "raw_dataset_paths": [
                    gdf_factory("utm", crs="EPSG:25833"),
                    gdf_factory("wgs", crs="EPSG:4326"),
                ]
            }
        )

        gdf = load_raw_sources(sources)

        assert gdf.crs.to_epsg() == 25833
        assert len(gdf) == 4


class TestOriginCapture:
    def test_origin_columns_are_packed_into_original_origin(self):
        harmonizer = DatasetHarmonizer()
        gdf = gpd.GeoDataFrame(
            {
                "kilde": ["Sallir", "MFU"],
                "innsamlingstype": ["felt", "felt"],
                "geometry": [Point(0, 0), Point(1, 1)],
            },
            crs="EPSG:25833",
        )

        result = harmonizer._capture_source_origin(gdf, {"origin_columns": ["kilde", "innsamlingstype"]})

        assert result["original_origin"].tolist() == [
            "kilde=Sallir;innsamlingstype=felt",
            "kilde=MFU;innsamlingstype=felt",
        ]
        assert "kilde" not in result.columns

    def test_blank_values_are_skipped(self):
        harmonizer = DatasetHarmonizer()
        gdf = gpd.GeoDataFrame(
            {
                "kilde": ["Sallir", ""],
                "kartlegger": [None, "hildur"],
                "geometry": [Point(0, 0), Point(1, 1)],
            },
            crs="EPSG:25833",
        )

        result = harmonizer._capture_source_origin(gdf, {"origin_columns": ["kilde", "kartlegger"]})

        assert result["original_origin"].tolist() == [
            "kilde=Sallir",
            "kartlegger=hildur",
        ]

    def test_no_origin_columns_yields_null_column(self):
        harmonizer = DatasetHarmonizer()
        gdf = gpd.GeoDataFrame({"geometry": [Point(0, 0)]}, crs="EPSG:25833")

        result = harmonizer._capture_source_origin(gdf, {})

        assert result["original_origin"].isna().all()

    def test_batch_columns_survive_column_mapping(self):
        harmonizer = DatasetHarmonizer()
        gdf = gpd.GeoDataFrame(
            {
                "id": ["a"],
                "nin_kode": ["NA-TA01"],
                SOURCE_BATCH_COLUMN: ["batch_one"],
                DERIVED_FROM_COLUMN: ["ar5"],
                "geometry": [Point(0, 0)],
            },
            crs="EPSG:25833",
        )

        result = harmonizer._map_columns(
            gdf,
            {
                "column_mappings": {"geometry": "geometry", "id": "registration_id"},
                "nin_code_columns": ["nin_kode"],
            },
        )

        assert result[SOURCE_BATCH_COLUMN].tolist() == ["batch_one"]
        assert result[DERIVED_FROM_COLUMN].tolist() == ["ar5"]


class TestConfigValidation:
    @pytest.fixture
    def validator(self):
        return ConfigValidator()

    def _config(self, tmp_path, **overrides):
        config = {
            "dataset_id": "ds",
            "spatial_type": "polygon",
            "nin_version": "NiN3.0",
            "column_mappings": {"geometry": "geometry", "id": "registration_id"},
            "processed_save_path": str(tmp_path / "ds.parquet"),
        }
        config.update(overrides)
        return config

    def test_duplicate_raw_path_is_an_error(self, validator, tmp_path, gdf_factory):
        path = gdf_factory("dup")
        result = validator.validate_config(self._config(tmp_path, raw_dataset_paths=[path, path]))

        assert not result.is_valid
        assert any("listed 2 times" in e for e in result.errors)

    def test_duplicate_batch_key_across_files_is_an_error(self, validator, tmp_path, gdf_factory):
        result = validator.validate_config(
            self._config(
                tmp_path,
                raw_dataset_paths=[
                    {"path": gdf_factory("a"), "batch": "same"},
                    {"path": gdf_factory("b"), "batch": "same"},
                ],
            )
        )

        assert not result.is_valid
        assert any("Batch key 'same'" in e for e in result.errors)

    def test_mapping_onto_auto_generated_field_is_an_error(self, validator, tmp_path, gdf_factory):
        result = validator.validate_config(
            self._config(
                tmp_path,
                raw_dataset_path=gdf_factory("a"),
                column_mappings={
                    "geometry": "geometry",
                    "id": "registration_id",
                    "kartlegger": "dataset_id",
                },
            )
        )

        assert not result.is_valid
        assert any("auto-generated field" in e for e in result.errors)

    def test_output_filename_must_match_dataset_id(self, validator, tmp_path, gdf_factory):
        result = validator.validate_config(
            self._config(
                tmp_path,
                raw_dataset_path=gdf_factory("a"),
                processed_save_path=str(tmp_path / "something_else.parquet"),
            )
        )

        assert not result.is_valid
        assert any("does not match dataset_id" in e for e in result.errors)

    def test_config_filename_must_match_dataset_id(self, validator, tmp_path, gdf_factory):
        config = self._config(tmp_path, raw_dataset_path=gdf_factory("a"))
        result = validator.validate_config(config, tmp_path / "wrong_name.yaml")

        assert not result.is_valid
        assert any("Config filename" in e for e in result.errors)

    def test_consistent_config_passes(self, validator, tmp_path, gdf_factory):
        config = self._config(
            tmp_path,
            raw_dataset_paths=[
                {"path": gdf_factory("a"), "batch": "a_202601"},
                {"path": gdf_factory("b"), "batch": "b_202602"},
            ],
            origin_columns=["kilde", "innsamlingstype"],
        )
        result = validator.validate_config(config, tmp_path / "ds.yaml")

        assert result.is_valid, f"Errors: {result.errors}"
