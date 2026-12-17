"""Tests for the lm_ordinal target of the ml-dataset step.

Hierarchy facts the tests rely on (pinned NiN 3.0 dump): grunntype TB01-01
registers LM-VM {0, a} and LM-UF {a, b}; TB01-13 registers LM-VM {b, c}; KLE
TB01-M005-01 registers LM-VM {0, a}.
"""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml
from shapely.geometry import box

from naturkart.nin.label_encoding import encode_lm_ordinal, lm_level_metadata
from naturkart.nin.ml_dataset import create_ml_dataset

VM = {"levels": [["0", "a"], ["b", "c"], ["z"]], "implied_by_hovedtype": {"z": ["NA-V*"]}}
UF = {"levels": [["b", "c"], ["d", "e"]], "not_realized": ["a"]}


def _gdf(**columns) -> gpd.GeoDataFrame:
    n = len(next(iter(columns.values())))
    defaults = {
        "nin3_hovedtype": ["NA-TB01"] * n,
        "nin3_variabeltrinn": [None] * n,
        "nin3_grunntype": [None] * n,
        "nin3_kle": [None] * n,
        "geometry_hash": [f"h{i}" for i in range(n)],
    }
    return gpd.GeoDataFrame(
        {**defaults, **columns, "geometry": [box(i * 10, 0, i * 10 + 5, 5) for i in range(n)]}, crs="EPSG:25833"
    )


def _target(**extra) -> dict:
    return {"type": "lm_ordinal", "variables": {"LM-VM": VM, "LM-UF": UF}, **extra}


class TestRecipeValidation:
    @pytest.mark.parametrize(
        "variables, message",
        [
            ({}, "variables"),
            ({"LM-XX": VM}, "LM-XX"),
            ({"LM-VM": {"levels": [["0", "q"]]}}, "'q'"),
            ({"LM-VM": {"levels": [["0", "a"], ["a", "b"]]}}, "more than one level"),
            ({"LM-VM": {"levels": [["0", "a"]], "not_realized": ["a"]}}, "both in levels and not_realized"),
            ({"LM-VM": {"levels": [["0", "a"]], "implied_by_hovedtype": {"z": ["NA-V*"]}}}, "not covered"),
        ],
    )
    def test_invalid_variables_raise(self, variables, message):
        with pytest.raises(ValueError, match=message):
            encode_lm_ordinal(_gdf(polygon_id=["p1"]), {"type": "lm_ordinal", "variables": variables})

    def test_constraint_naming_part_of_a_level_raises(self):
        target = _target(constraints=[{"drop": "LM-UF", "where": {"LM-VM": ["b"]}}])
        with pytest.raises(ValueError, match="part of a level"):
            encode_lm_ordinal(_gdf(polygon_id=["p1"]), target)

    def test_observed_trinn_outside_the_levels_raises(self):
        target = {"type": "lm_ordinal", "variables": {"LM-VM": {"levels": [["0", "a"]]}}}
        with pytest.raises(ValueError, match="not covered by the recipe's levels"):
            encode_lm_ordinal(_gdf(nin3_variabeltrinn=["LM-VM_b"]), target)


class TestSources:
    def test_recorded_grunntype_and_kle(self):
        gdf = _gdf(
            nin3_variabeltrinn=["LM-VM_b", None, None],
            nin3_grunntype=["TB01-01", "TB01-13", None],
            nin3_kle=[None, None, "TB01-M005-01"],
        )
        result, cols = encode_lm_ordinal(gdf, _target())

        assert cols == ["LM-VM", "LM-UF"]
        assert result["LM-VM"].tolist() == [1.0, 1.0, 0.0]
        assert result["LM-VM_source"].tolist() == ["recorded", "grunntype", "kle"]

    def test_variabler_take_their_sources_independently(self):
        result, _ = encode_lm_ordinal(_gdf(nin3_variabeltrinn=["LM-UF_d"], nin3_grunntype=["TB01-13"]), _target())

        assert result["LM-VM_source"].tolist() == ["grunntype"]
        assert result["LM-UF_source"].tolist() == ["recorded"]
        assert result["LM-UF"].tolist() == [1.0]

    def test_ambiguous_value_is_nan_without_fall_through(self):
        # TB01-01 would say LM-VM level 0; the recorded a|b spans two levels
        gdf = _gdf(nin3_variabeltrinn=["LM-VM_a|LM-VM_b;LM-UF_c"], nin3_grunntype=["TB01-01"])
        result, _ = encode_lm_ordinal(gdf, _target())

        assert np.isnan(result["LM-VM"].iloc[0])
        assert result["LM-UF"].tolist() == [0.0]

    def test_not_realized_trinn_is_struck(self):
        # TB01-01 registers LM-UF a|b: a is not realized, so it counts as b
        result, _ = encode_lm_ordinal(_gdf(nin3_grunntype=["TB01-01"]), _target())

        assert result["LM-UF"].tolist() == [0.0]

    def test_hovedtype_implies_a_trinn_only_when_nothing_else_does(self):
        gdf = _gdf(
            nin3_hovedtype=["NA-VC03", "NA-VC03|NA-TB01", "NA-VC03"],
            nin3_variabeltrinn=[None, None, "LM-VM_b"],
        )
        result, _ = encode_lm_ordinal(gdf, _target())

        # the second row's NA-TB01 alternative implies nothing: no value, dropped
        assert result["LM-VM"].tolist() == [2.0, 1.0]
        assert result["LM-VM_source"].tolist() == ["hovedtype", "recorded"]

    def test_not_applicable_hovedtype_gets_no_value(self):
        target = _target()
        target["variables"]["LM-UF"] = {**UF, "not_applicable_to": ["NA-TA01"]}
        gdf = _gdf(nin3_hovedtype=["NA-TA01"], nin3_variabeltrinn=["LM-UF_d;LM-VM_0"])
        result, _ = encode_lm_ordinal(gdf, target)

        assert np.isnan(result["LM-UF"].iloc[0])
        assert result["LM-UF_source"].isna().all()

    def test_rows_without_any_value_are_dropped(self):
        result, _ = encode_lm_ordinal(_gdf(polygon_id=["p1", "p2"], nin3_grunntype=["TB01-01", None]), _target())

        assert result["polygon_id"].tolist() == ["p1"]


class TestGeometryReconciliation:
    def test_rows_on_one_geometry_collapse(self):
        # each row says something about one variabel only: no conflict
        gdf = _gdf(polygon_id=["p1", "p2"], nin3_variabeltrinn=["LM-VM_0", "LM-UF_e"], geometry_hash=["h", "h"])
        result, _ = encode_lm_ordinal(gdf, _target())

        assert len(result) == 1
        assert result["LM-VM"].tolist() == [0.0]
        assert result["LM-UF"].tolist() == [1.0]

    def test_latest_survey_wins_a_dated_conflict(self):
        gdf = _gdf(
            nin3_variabeltrinn=["LM-VM_0", "LM-VM_b"],
            geometry_hash=["h", "h"],
            survey_date=pd.to_datetime(["2015-06-01", "2022-06-01"], utc=True),
        )
        assert encode_lm_ordinal(gdf, _target(temporal_policy="latest"))[0]["LM-VM"].tolist() == [1.0]

    def test_undated_conflict_is_nan(self):
        gdf = _gdf(
            nin3_variabeltrinn=["LM-VM_0;LM-UF_b", "LM-VM_b;LM-UF_b"],
            geometry_hash=["h", "h"],
            survey_date=[pd.NaT, pd.NaT],
        )
        result, _ = encode_lm_ordinal(gdf, _target(temporal_policy="latest"))

        assert np.isnan(result["LM-VM"].iloc[0])
        assert result["LM-UF"].tolist() == [0.0]

    def test_drop_mosaics_drops_geometries_with_two_hovedtyper(self):
        gdf = _gdf(
            nin3_hovedtype=["NA-TB01", "NA-TA01", "NA-TB01"],
            nin3_grunntype=["TB01-01", None, "TB01-13"],
            geometry_hash=["h", "h", "g"],
        )
        result, _ = encode_lm_ordinal(gdf, _target(drop_mosaics=True))

        assert result["geometry_hash"].tolist() == ["g"]


class TestOutputColumns:
    def test_constraint_blanks_the_dropped_variabel(self):
        target = _target(constraints=[{"drop": "LM-UF", "where": {"LM-VM": ["b", "c"]}}])
        gdf = _gdf(nin3_variabeltrinn=["LM-VM_b;LM-UF_d", "LM-VM_0;LM-UF_d"])
        result, _ = encode_lm_ordinal(gdf, target)

        assert np.isnan(result["LM-UF"].iloc[0])
        assert result["LM-UF"].iloc[1] == 1.0

    def test_onehot_level_columns_mirror_the_ordinal_value(self):
        gdf = _gdf(nin3_variabeltrinn=["LM-VM_b", "LM-UF_d"])
        result, _ = encode_lm_ordinal(gdf, _target(onehot=True))

        vm = ["LM-VM_L0", "LM-VM_L1", "LM-VM_L2"]
        assert result[vm].to_numpy().tolist() == [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]
        assert result[["LM-UF_L0", "LM-UF_L1"]].sum(axis=1).tolist() == [0.0, 1.0]

    def test_level_metadata_is_keyed_by_the_exported_number(self):
        metadata = lm_level_metadata(_target())

        assert metadata["LM-VM"]["levels"] == {"0": ["0", "a"], "1": ["b", "c"], "2": ["z"]}
        assert metadata["LM-UF"]["not_realized"] == ["a"]


class TestMlDataset:
    def _recipe(self, tmp_path, gdf, **target_extra):
        gdf.assign(dataset_id="field").to_parquet(tmp_path / "combined.parquet")
        recipe = {
            "name": "lm",
            "version": "v1",
            "source": str(tmp_path / "combined.parquet"),
            "output_dir": str(tmp_path / "out"),
            "target": _target(onehot=True, **target_extra),
            "dataset_priority": ["field"],
        }
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.dump(recipe), encoding="utf-8")
        return path

    def test_writes_levels_and_their_meaning(self, tmp_path):
        create_ml_dataset(self._recipe(tmp_path, _gdf(nin3_variabeltrinn=["LM-VM_b;LM-UF_d", "LM-VM_z"])))

        path = tmp_path / "out" / "lm_v1.parquet"
        result = gpd.read_parquet(path)
        assert result["LM-VM"].tolist() == [1.0, 2.0]
        assert "_geometry_rank" not in result.columns
        metadata = pq.read_schema(path).metadata
        assert metadata[b"nin_target_type"] == b"lm_ordinal"
        assert json.loads(metadata[b"nin_lm_levels"])["LM-UF"]["levels"] == {"0": ["b", "c"], "1": ["d", "e"]}

    def test_empty_variabel_drops_with_its_companions(self, tmp_path):
        create_ml_dataset(self._recipe(tmp_path, _gdf(nin3_variabeltrinn=["LM-VM_b"])))

        result = gpd.read_parquet(tmp_path / "out" / "lm_v1.parquet")
        assert "LM-VM_L1" in result.columns
        assert not [c for c in result.columns if c.startswith("LM-UF")]
