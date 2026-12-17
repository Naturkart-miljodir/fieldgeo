"""Tests for harvesting NiN 2.3 variabel recordings into `nin3_variabeltrinn`.

Two recording forms: natur_i_vern's ULKM column (``"T4-VM_1"``, a numeric
trinn on the hovedtype-adapted scale) and md_naturtyper's
ninBeskrivelsesvariable column (``"LKMKI_a"``, a basistrinn letter). Both
are converted recording -> 2.3 basistrinn -> NiN 3.0 trinn codes -> the
packed column format (``|`` = one of these, ``;`` separates variables).
What cannot be converted losslessly is dropped and reported; a one-to-many
conversion widens the ``|`` candidate set.

Codes used: T4 = Fastmarksskogsmark, T33 = Semi-naturlig strandeng,
VM = vannmetning, KA = kalkinnhold, KI = kildevannspåvirkning.
"""

from typing import ClassVar

import geopandas as gpd
import pytest
from shapely.geometry import Point

from naturkart.nin.codes.lookup_tables import (
    load_nin3_variabel_definitions,
    load_nin23_variabel_conversion,
)
from naturkart.nin.codes.variabeltrinn import convert_nin23_recording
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


class TestConversionLookup:
    """The generated lookup itself must be valid against the pinned 3.0 scales."""

    def test_every_nin3_target_exists_in_the_pinned_definitions(self):
        definitions = load_nin3_variabel_definitions()
        domains = {variabel: {trinn["verdi"] for trinn in entry["trinn"]} for variabel, entry in definitions.items()}
        conversion = load_nin23_variabel_conversion()["basistrinn_to_nin3"]
        for basistrinn, nin3_codes in conversion.items():
            for code in nin3_codes:
                variabel, verdi = code.rsplit("_", 1)
                assert variabel in domains, f"{basistrinn} -> unknown {variabel}"
                assert verdi in domains[variabel], f"{basistrinn} -> invalid {code}"

    def test_the_decodings_the_datasets_rely_on(self):
        lookup = load_nin23_variabel_conversion()
        # natur_i_vern's most frequent ULKM token
        assert lookup["hovedtype_trinn"]["T4-VM_1"] == ["VM-0", "VM-a"]
        # one-to-many: 2.3 lumped what 3.0 splits into b and c
        assert lookup["basistrinn_to_nin3"]["VM-b"] == ["LM-VM_b", "LM-VM_c"]
        # 2.3 writes the special trinn as ¤, 3.0 as y
        assert lookup["basistrinn_to_nin3"]["KI-¤"] == ["LM-KI_y"]


class TestHovedtypeTrinnFormat:
    """natur_i_vern ULKM: numeric hovedtype-adapted trinn."""

    def test_single_recording_expands_to_its_basistrinn_range(self):
        # T4-VM_1 covers basistrinn 0 (veldrenert) and a (vekselfuktig):
        # the polygon's vannmetning lies somewhere in that range.
        encoded, unconverted = convert_nin23_recording("T4-VM_1", "hovedtype_trinn")
        assert encoded == "LM-VM_0|LM-VM_a"
        assert unconverted == []

    def test_one_to_many_conversion_widens_the_candidate_set(self):
        # T4-VM_2 is basistrinn VM-b, which NiN 3.0 split into b and c.
        # Both stay as candidates — the conversion does not pick one.
        encoded, unconverted = convert_nin23_recording("T4-VM_2", "hovedtype_trinn")
        assert encoded == "LM-VM_b|LM-VM_c"
        assert unconverted == []

    def test_multiple_variables_pack_with_the_standard_separators(self):
        encoded, unconverted = convert_nin23_recording("T33-VM_1,T33-KA_1", "hovedtype_trinn")
        assert encoded == "LM-KA_e|LM-KA_f|LM-KA_g;LM-VM_0|LM-VM_a"
        assert unconverted == []

    def test_recording_without_nin3_equivalent_is_dropped_and_reported(self):
        # T32-SP_1 decodes to basistrinn SP-0 (slåttemarkspreg), which has
        # no NiN 3.0 conversion — dropped, never approximated.
        encoded, unconverted = convert_nin23_recording("T33-VM_1,T32-SP_1", "hovedtype_trinn")
        assert encoded == "LM-VM_0|LM-VM_a"
        assert unconverted == ["T32-SP_1"]

    def test_unknown_hovedtype_code_is_reported(self):
        # Limnic hovedtyper (L4-*) have no Miljovariabler tables.
        encoded, unconverted = convert_nin23_recording("L4-IF_1", "hovedtype_trinn")
        assert encoded is None
        assert unconverted == ["L4-IF_1"]

    def test_malformed_token_is_reported(self):
        encoded, unconverted = convert_nin23_recording("T4-S", "hovedtype_trinn")
        assert encoded is None
        assert unconverted == ["T4-S"]

    def test_empty_and_null_values_convert_to_nothing(self):
        for raw in (None, "", "  ", "nan"):
            assert convert_nin23_recording(raw, "hovedtype_trinn") == (None, [])

    def test_unknown_format_raises(self):
        with pytest.raises(ValueError, match="hovedtype_trinn"):
            convert_nin23_recording("T4-VM_1", "numeric")


class TestLkmBasistrinnFormat:
    """md_naturtyper ninBeskrivelsesvariable: LKM* entries with basistrinn."""

    def test_lkm_entries_convert_and_other_variables_are_ignored(self):
        # A realistic value: rødliste and beskrivelsessystem entries are not
        # variabel recordings and pass through silently — only LKMKI_a is.
        encoded, unconverted = convert_nin23_recording("PRRL-VU_0,LKMKI_a,7FA_0", "lkm_basistrinn")
        assert encoded == "LM-KI_a"
        assert unconverted == []

    def test_special_trinn_symbol_converts_to_nin3_y(self):
        encoded, _ = convert_nin23_recording("LKMKI_¤", "lkm_basistrinn")
        assert encoded == "LM-KI_y"

    def test_lkm_entry_without_nin3_equivalent_is_reported(self):
        # SP (slåttemarkspreg) is a real md uLKM with no 3.0 conversion.
        encoded, unconverted = convert_nin23_recording("LKMSP_0,LKMKI_a", "lkm_basistrinn")
        assert encoded == "LM-KI_a"
        assert unconverted == ["LKMSP_0"]


class TestHarmonizerStep:
    """The config-driven step fills `nin3_variabeltrinn` and drops its source."""

    CONFIG: ClassVar[dict] = {"nin23_variabel_columns": {"ULKM": "hovedtype_trinn"}}

    def test_recordings_land_in_nin3_variabeltrinn(self, harmonizer):
        gdf = _gdf(ULKM=["T4-VM_1", None], nin3_variabeltrinn=[None, None])

        report = {}
        result = harmonizer._convert_nin23_variabeltrinn(gdf, self.CONFIG, report)

        assert result["nin3_variabeltrinn"].tolist() == ["LM-VM_0|LM-VM_a", None]
        assert "ULKM" not in result.columns
        assert report["nin23_variabeltrinn"]["rows_with_values"] == 1

    def test_existing_native_recordings_are_kept_alongside(self, harmonizer):
        gdf = _gdf(ULKM=["T4-VM_1"], nin3_variabeltrinn=["LM-UF_a"])

        result = harmonizer._convert_nin23_variabeltrinn(gdf, self.CONFIG)

        assert result["nin3_variabeltrinn"].tolist() == ["LM-UF_a;LM-VM_0|LM-VM_a"]

    def test_unconverted_recordings_are_counted_in_the_report(self, harmonizer):
        gdf = _gdf(ULKM=["L4-IF_1", "L4-IF_1"], nin3_variabeltrinn=[None, None])

        report = {}
        result = harmonizer._convert_nin23_variabeltrinn(gdf, self.CONFIG, report)

        assert result["nin3_variabeltrinn"].isna().all()
        assert report["nin23_variabeltrinn"]["unconverted_recordings"] == {"L4-IF_1": 2}

    def test_dataset_without_the_config_key_is_untouched(self, harmonizer):
        gdf = _gdf(nin3_variabeltrinn=[None])
        result = harmonizer._convert_nin23_variabeltrinn(gdf, {})
        assert result["nin3_variabeltrinn"].isna().all()
