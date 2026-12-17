"""Tests for the level-explicit NiN columns produced during harmonization."""

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point

from naturkart.nin.harmonizer import DatasetHarmonizer


@pytest.fixture
def harmonizer():
    return DatasetHarmonizer()


def _gdf(**columns):
    n = len(next(iter(columns.values())))
    return gpd.GeoDataFrame(
        {**columns, "geometry": [Point(i, i) for i in range(n)]},
        crs="EPSG:25833",
    )


class TestCaptureSourceCodes:
    """`original_nin_codes` keeps every registered code verbatim."""

    def test_multiple_columns_are_joined_most_detailed_first(self, harmonizer):
        gdf = _gdf(subtype_kode=["TA03-M005-08"], hovedtype_kode=["TA03"])
        config = {
            "nin_version": "NiN3.0",
            "nin_code_columns": ["subtype_kode", "hovedtype_kode"],
        }
        out = harmonizer._capture_source_nin_codes(gdf, config)
        assert out["original_nin_codes"].iloc[0] == "TA03-M005-08;TA03"
        assert out["nin_mapping_scale"].iloc[0] == "M005"

    def test_blank_detailed_column_is_skipped(self, harmonizer):
        gdf = _gdf(subtype_kode=[""], hovedtype_kode=["TA03"])
        config = {
            "nin_version": "NiN3.0",
            "nin_code_columns": ["subtype_kode", "hovedtype_kode"],
        }
        out = harmonizer._capture_source_nin_codes(gdf, config)
        assert out["original_nin_codes"].iloc[0] == "TA03"
        assert out["nin_mapping_scale"].iloc[0] is None

    def test_scale_survives_a_truncated_unit(self, harmonizer):
        """ "TG01-M005" names no unit, but the mapping scale is still known."""
        gdf = _gdf(subtype_kode=["TG01-M005"], hovedtype_kode=["TG01"])
        config = {
            "nin_version": "NiN3.0",
            "nin_code_columns": ["subtype_kode", "hovedtype_kode"],
        }
        out = harmonizer._capture_source_nin_codes(gdf, config)
        assert out["nin_mapping_scale"].iloc[0] == "M005"


class TestCaptureSourceUncertainty:
    """`original_uncertainty` keeps source uncertainty columns verbatim."""

    def test_columns_are_packed_as_name_value_pairs(self, harmonizer):
        gdf = _gdf(usikkerhet=["Ja"], noyaktighet=["God (<10m)"])
        config = {"uncertainty_columns": ["usikkerhet", "noyaktighet"]}
        out = harmonizer._capture_source_uncertainty(gdf, config)
        assert out["original_uncertainty"].iloc[0] == "usikkerhet=Ja;noyaktighet=God (<10m)"
        assert "usikkerhet" not in out.columns
        assert "noyaktighet" not in out.columns

    def test_blank_and_null_values_are_skipped(self, harmonizer):
        gdf = _gdf(usikkerhet=["", None], noyaktighet=["God", None])
        config = {"uncertainty_columns": ["usikkerhet", "noyaktighet"]}
        out = harmonizer._capture_source_uncertainty(gdf, config)
        assert out["original_uncertainty"].iloc[0] == "noyaktighet=God"
        assert pd.isna(out["original_uncertainty"].iloc[1])

    def test_dataset_without_uncertainty_columns_still_gets_the_column(self, harmonizer):
        out = harmonizer._capture_source_uncertainty(_gdf(nin3_hovedtype=["NA-TA03"]), {})
        assert out["original_uncertainty"].iloc[0] is None


class TestCaptureSourceComments:
    """`original_comment` keeps source free-text columns verbatim."""

    def test_columns_are_packed_and_dropped(self, harmonizer):
        gdf = _gdf(kommentar=["Usikker mot T3", None], notat=[None, "bratt"])
        config = {"comment_columns": ["kommentar", "notat"]}
        out = harmonizer._capture_source_comments(gdf, config)
        assert out["original_comment"].tolist() == [
            "kommentar=Usikker mot T3",
            "notat=bratt",
        ]
        assert "kommentar" not in out.columns

    def test_dataset_without_comment_columns_still_gets_the_column(self, harmonizer):
        out = harmonizer._capture_source_comments(_gdf(nin3_hovedtype=["NA-TA03"]), {})
        assert out["original_comment"].iloc[0] is None


class TestSurveyDateDefaults:
    """Undated rows take the batch fallback and say so in original_origin."""

    def test_only_undated_rows_are_filled_and_marked(self, harmonizer):
        gdf = _gdf(
            survey_date=pd.to_datetime(["2024-05-05", None, None], utc=True),
            source_batch=["a", "a", "b"],
            original_origin=["kilde=x", "kilde=y", None],
        )
        config = {
            "raw_dataset_paths": [
                {"path": "a.gpkg", "batch": "a", "survey_date": "2025-07-01"},
                {"path": "b.gpkg", "batch": "b"},
            ]
        }
        out = harmonizer._apply_survey_date_defaults(gdf, config)
        assert out["survey_date"].dt.strftime("%Y-%m-%d").tolist()[:2] == [
            "2024-05-05",
            "2025-07-01",
        ]
        assert pd.isna(out["survey_date"].iloc[2])
        assert out["original_origin"].tolist() == [
            "kilde=x",
            "kilde=y;survey_date=batch_default:2025-07-01",
            None,
        ]

    def test_missing_survey_date_column_is_created(self, harmonizer):
        gdf = _gdf(source_batch=["a"], original_origin=[None])
        config = {"raw_dataset_paths": [{"path": "a.gpkg", "batch": "a", "survey_date": "2026-07-01"}]}
        out = harmonizer._apply_survey_date_defaults(gdf, config)
        assert out["survey_date"].iloc[0] == pd.Timestamp("2026-07-01", tz="UTC")
        assert out["original_origin"].iloc[0] == "survey_date=batch_default:2026-07-01"


class TestNormalizeCoverage:
    """`nin_coverage_pct` is a float percentage on a 0-100 scale."""

    def test_coverage_scale_converts_to_percent(self, harmonizer):
        gdf = _gdf(nin_coverage_pct=[5, 10])
        out = harmonizer._normalize_coverage(gdf, {"coverage_scale": 10})
        assert out["nin_coverage_pct"].tolist() == [50.0, 100.0]

    def test_percent_scale_is_the_default(self, harmonizer):
        gdf = _gdf(nin_coverage_pct=["75"])
        out = harmonizer._normalize_coverage(gdf, {})
        assert out["nin_coverage_pct"].iloc[0] == 75.0

    def test_non_numeric_values_are_nulled(self, harmonizer):
        gdf = _gdf(nin_coverage_pct=["mostly", 80])
        out = harmonizer._normalize_coverage(gdf, {})
        assert pd.isna(out["nin_coverage_pct"].iloc[0])
        assert out["nin_coverage_pct"].iloc[1] == 80.0


class TestReduceToHovedtype:
    """NiN 3.0 data is labelled at hovedtype level."""

    def test_kle_resolves_to_its_parent(self, harmonizer):
        gdf = _gdf(original_nin_codes=["TA03-M005-08;TA03"], nin3_hovedtype=["TA03-M005-08"])
        out = harmonizer._reduce_nin3_codes_to_hovedtype(gdf, {"nin_version": "NiN3.0"})
        assert out["nin3_hovedtype"].iloc[0] == "NA-TA03"

    def test_truncated_unit_resolves_via_the_coarser_recorded_code(self, harmonizer):
        """A truncated unit resolves through the coarser code recorded with it.

        "TG01-M005" names no unit and does not resolve, but the hovedtype
        recorded alongside it does, so the row keeps a canonical label.
        """
        gdf = _gdf(original_nin_codes=["TG01-M005;TG01"], nin3_hovedtype=["TG01-M005"])
        out = harmonizer._reduce_nin3_codes_to_hovedtype(gdf, {"nin_version": "NiN3.0"})
        assert out["nin3_hovedtype"].iloc[0] == "NA-TG01"

    def test_wholly_unresolvable_code_is_kept_rather_than_dropped(self, harmonizer):
        """ "TX01" is in no hierarchy; keep it for the validator to judge."""
        gdf = _gdf(original_nin_codes=["TX01"], nin3_hovedtype=["TX01"])
        report: dict = {"nin_conversion": {}}
        out = harmonizer._reduce_nin3_codes_to_hovedtype(gdf, {"nin_version": "NiN3.0"}, report)
        assert out["nin3_hovedtype"].iloc[0] == "TX01"
        assert report["nin_conversion"]["unresolved_fallbacks"] == {"TX01": 1}


class TestAssignLevels:
    """Only the level that was registered gets populated."""

    def _levels(self, harmonizer, codes, hovedtype, version="NiN3.0"):
        gdf = _gdf(original_nin_codes=[codes], nin3_hovedtype=[hovedtype])
        out = harmonizer._assign_nin_levels(gdf, {"nin_version": version})
        return out["nin3_kle"].iloc[0], out["nin3_grunntype"].iloc[0]

    def test_registered_kle_populates_only_the_kle_column(self, harmonizer):
        kle, grunntype = self._levels(harmonizer, "TA03-M005-08;TA03", "NA-TA03")
        assert kle == "TA03-M005-08"
        assert grunntype is None

    def test_registered_grunntype_populates_only_the_grunntype_column(self, harmonizer):
        kle, grunntype = self._levels(harmonizer, "TC08-01", "NA-TC08")
        assert kle is None
        assert grunntype == "TC08-01"

    def test_hovedtype_only_leaves_both_finer_columns_null(self, harmonizer):
        assert self._levels(harmonizer, "TA03", "NA-TA03") == (None, None)

    def test_nin23_kle_translates_sideways_into_grunntyper(self, harmonizer):
        kle, grunntype = self._levels(harmonizer, "T4-C-3", "NA-TB01", "NiN2.3")
        assert kle is None, "a NiN 2.3 KLE has no NiN 3.0 counterpart"
        assert grunntype == "TB01-02|TB01-03"

    def test_bare_nin23_hovedtype_does_not_invent_grunntyper(self, harmonizer):
        """T1 spans 81 grunntyper — storing them would fabricate detail."""
        _, grunntype = self._levels(harmonizer, "T1", "NA-TA01", "NiN2.3")
        assert grunntype is None

    def test_bare_nin23_hovedtype_pinning_one_grunntype_is_kept(self, harmonizer):
        """T43 collapses onto exactly one NiN 3.0 grunntype, so it is certain."""
        _, grunntype = self._levels(harmonizer, "T43", "NA-TN03", "NiN2.3")
        assert grunntype == "TN03-01"

    def test_source_prefix_is_stripped_before_lookup(self, harmonizer):
        """`original_nin_codes` stays verbatim; the prefix is stripped to classify."""
        gdf = _gdf(original_nin_codes=["NA_T4-C-3"], nin3_hovedtype=["NA-TB01"])
        config = {
            "nin_version": "NiN2.3",
            "preprocessing": {"code_preprocessing": {"remove_prefix": "NA_"}},
        }
        out = harmonizer._assign_nin_levels(gdf, config)
        assert out["nin3_grunntype"].iloc[0] == "TB01-02|TB01-03"
        assert out["original_nin_codes"].iloc[0] == "NA_T4-C-3"

    def test_name_suffix_is_stripped_before_lookup(self, harmonizer):
        """Sources that write "CODE_Name" still resolve; the record stays verbatim."""
        recorded = "TA03-M005-01_Kalkfattig leside;TA03_Arktisk-alpin hei og leside"
        gdf = _gdf(original_nin_codes=[recorded], nin3_hovedtype=["NA-TA03"])
        config = {
            "nin_version": "NiN3.0",
            "preprocessing": {"code_preprocessing": {"remove_suffix_pattern": "_.*"}},
        }
        out = harmonizer._assign_nin_levels(gdf, config)
        assert out["nin3_kle"].iloc[0] == "TA03-M005-01"
        assert out["original_nin_codes"].iloc[0] == recorded

    def test_comma_inside_a_name_suffix_is_not_a_second_code(self, harmonizer):
        recorded = "TG01-M020-07 - Rabbe-, leside- eller grasmarkspregede;TG01_Nakne"
        gdf = _gdf(original_nin_codes=[recorded], nin3_hovedtype=["NA-TG01"])
        config = {
            "nin_version": "NiN3.0",
            "preprocessing": {"code_preprocessing": {"remove_suffix_pattern": "[_ ].*"}},
        }
        report: dict = {}
        out = harmonizer._assign_nin_levels(gdf, config, report)
        assert out["nin3_kle"].iloc[0] == "TG01-M020-07"
        assert report["nin_level_assignment"]["unclassified_codes"] == {}

    def test_ampersand_unit_becomes_two_alternatives(self, harmonizer):
        """ "04&14" registers one of two siblings, undecided — both are kept."""
        kle, _ = self._levels(harmonizer, "TA03-M005-04&14;TA03", "NA-TA03")
        assert kle == "TA03-M005-04|TA03-M005-14"


class TestVariabeltrinn:
    """Registered LM values are stored; implied ones are not."""

    def test_columns_are_encoded_into_one_value(self, harmonizer):
        gdf = _gdf(uf=["ab"], ki=["0"])
        config = {"variabeltrinn_columns": {"uf": "LM-UF", "ki": "LM-KI"}}
        out = harmonizer._encode_variabeltrinn(gdf, config)
        assert out["nin3_variabeltrinn"].iloc[0] == "LM-KI_0;LM-UF_a|LM-UF_b"
        assert "uf" not in out.columns

    def test_out_of_domain_values_are_dropped_and_reported(self, harmonizer):
        gdf = _gdf(uf=["hi"])
        report: dict = {}
        out = harmonizer._encode_variabeltrinn(gdf, {"variabeltrinn_columns": {"uf": "LM-UF"}}, report)
        assert out["nin3_variabeltrinn"].iloc[0] == "LM-UF_h"
        assert report["variabeltrinn"]["dropped_out_of_domain"] == {"LM-UF:i": 1}

    def test_dataset_without_lm_columns_still_gets_the_column(self, harmonizer):
        out = harmonizer._encode_variabeltrinn(_gdf(nin3_hovedtype=["NA-TA03"]), {})
        assert out["nin3_variabeltrinn"].iloc[0] is None

    def test_unknown_variabel_is_rejected(self, harmonizer):
        with pytest.raises(ValueError, match="unknown NiN variabler"):
            harmonizer._encode_variabeltrinn(_gdf(uf=["ab"]), {"variabeltrinn_columns": {"uf": "LM-NOPE"}})


class TestMappingScaleFallbacks:
    """`nin_mapping_scale` falls back to a source column, then a config default."""

    def test_in_code_scale_wins_over_column_and_default(self, harmonizer):
        gdf = _gdf(subtype_kode=["TA03-M005-08"], malestokk=["M020"])
        config = {
            "nin_version": "NiN3.0",
            "nin_code_columns": ["subtype_kode"],
            "mapping_scale_column": "malestokk",
            "mapping_scale_default": "M050",
        }
        out = harmonizer._capture_source_nin_codes(gdf, config)
        assert out["nin_mapping_scale"].iloc[0] == "M005"

    def test_column_fills_rows_without_in_code_scale(self, harmonizer):
        gdf = _gdf(subtype_kode=["TA03", "TA03-M005-08"], malestokk=["M020", "M020"])
        config = {
            "nin_version": "NiN3.0",
            "nin_code_columns": ["subtype_kode"],
            "mapping_scale_column": "malestokk",
        }
        out = harmonizer._capture_source_nin_codes(gdf, config)
        assert out["nin_mapping_scale"].tolist() == ["M020", "M005"]
        assert "malestokk" not in out.columns

    def test_default_fills_remaining_nulls(self, harmonizer):
        gdf = _gdf(subtype_kode=["TA03"])
        config = {
            "nin_version": "NiN3.0",
            "nin_code_columns": ["subtype_kode"],
            "mapping_scale_default": "M005",
        }
        out = harmonizer._capture_source_nin_codes(gdf, config)
        assert out["nin_mapping_scale"].iloc[0] == "M005"

    def test_blank_column_values_fall_through_to_default(self, harmonizer):
        gdf = _gdf(subtype_kode=["TA03"], malestokk=[""])
        config = {
            "nin_version": "NiN3.0",
            "nin_code_columns": ["subtype_kode"],
            "mapping_scale_column": "malestokk",
            "mapping_scale_default": "M050",
        }
        out = harmonizer._capture_source_nin_codes(gdf, config)
        assert out["nin_mapping_scale"].iloc[0] == "M050"

    def test_without_fallbacks_scale_stays_null(self, harmonizer):
        gdf = _gdf(subtype_kode=["TA03"])
        config = {"nin_version": "NiN3.0", "nin_code_columns": ["subtype_kode"]}
        out = harmonizer._capture_source_nin_codes(gdf, config)
        assert out["nin_mapping_scale"].iloc[0] is None


class TestExplodeMultiCodes:
    """','-separated code cells become one row per code (mosaic registrations)."""

    def test_multi_code_cell_becomes_one_row_per_code(self, harmonizer):
        gdf = _gdf(kle=["NA_T4-C-1,NA_T2-C-8", "NA_T1-C-1"], registration_id=["a", "b"])
        config = {"nin_code_columns": ["kle"]}
        out = harmonizer._explode_multi_code_rows(gdf, config)
        assert out["kle"].tolist() == ["NA_T4-C-1", "NA_T2-C-8", "NA_T1-C-1"]

    def test_sibling_rows_share_the_geometry(self, harmonizer):
        gdf = _gdf(kle=["NA_T4-C-1,NA_T2-C-8"], registration_id=["a"])
        out = harmonizer._explode_multi_code_rows(gdf, {"nin_code_columns": ["kle"]})
        assert len(out) == 2
        assert out.geometry.iloc[0] == out.geometry.iloc[1]

    def test_include_pattern_is_reapplied_per_code(self, harmonizer):
        gdf = _gdf(kle=["NA_T4-C-1,NA_T4-E-2"], registration_id=["a"])
        config = {
            "nin_code_columns": ["kle"],
            "quality_filters": [
                {
                    "method": "include_kartleggingsenhet_pattern",
                    "include_patterns": ["-C-"],
                }
            ],
        }
        out = harmonizer._explode_multi_code_rows(gdf, config)
        assert out["kle"].tolist() == ["NA_T4-C-1"]
        assert out["registration_id"].tolist() == ["a"]

    def test_single_code_rows_pass_through_unchanged(self, harmonizer):
        gdf = _gdf(kle=["NA_T4-C-1", "NA_T2-C-8"], registration_id=["a", "b"])
        out = harmonizer._explode_multi_code_rows(gdf, {"nin_code_columns": ["kle"]})
        assert out["registration_id"].tolist() == ["a", "b"]

    def test_requires_exactly_one_code_column(self, harmonizer):
        gdf = _gdf(a=["x"], b=["y"], registration_id=["p"])
        with pytest.raises(ValueError, match="exactly one"):
            harmonizer._explode_multi_code_rows(gdf, {"nin_code_columns": ["a", "b"]})

    def test_siblings_share_registration_id(self, harmonizer):
        gdf = _gdf(kle=["NA_T4-C-1,NA_T2-C-8", "NA_T1-C-1"], registration_id=["a", "b"])
        out = harmonizer._explode_multi_code_rows(gdf, {"nin_code_columns": ["kle"]})
        assert out["registration_id"].tolist() == ["a", "a", "b"]
