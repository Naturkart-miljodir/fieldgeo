"""Tests for NiN 3.0 level classification and mapping-scale extraction."""

import pytest

from naturkart.nin.codes.conversions import (
    classify_nin3_code,
    convert_nin23_to_nin3_grunntyper,
    extract_mapping_scale,
    get_hovedtype_of_grunntype_or_kle,
)


class TestClassifyNin3Code:
    """Which hierarchy level does a NiN 3.0 code sit at?"""

    def test_hovedtype_with_prefix(self):
        assert classify_nin3_code("NA-TA03") == ("hovedtype", "NA-TA03", "NA-TA03")

    def test_hovedtype_without_prefix(self):
        # Field data routinely drops the "NA-" prefix.
        assert classify_nin3_code("TA03") == ("hovedtype", "NA-TA03", "NA-TA03")

    def test_kle(self):
        assert classify_nin3_code("TA03-M005-08") == (
            "kle",
            "TA03-M005-08",
            "NA-TA03",
        )

    def test_grunntype(self):
        assert classify_nin3_code("TC08-01") == ("grunntype", "TC08-01", "NA-TC08")

    def test_hovedtypegruppe(self):
        level, code, hovedtype = classify_nin3_code("NA-T")
        assert (level, code) == ("hovedtypegruppe", "NA-T")
        assert hovedtype is None

    def test_trailing_free_text_is_ignored(self):
        assert classify_nin3_code("TC08-01 Kalkfattig") == (
            "grunntype",
            "TC08-01",
            "NA-TC08",
        )

    @pytest.mark.parametrize(
        "code",
        [
            "TD01-X-02",  # project-local aggregation, not a NiN unit
            "TX01",  # not in the hierarchy
            "TG01-M005",  # scale but no unit number
            "NOPE-99",
            "",
        ],
    )
    def test_unrecognized_codes_return_none(self, code):
        """Unknown codes must not be guessed at — callers fall back to hovedtype."""
        assert classify_nin3_code(code) is None


class TestExtractMappingScale:
    """The mapping-unit scale is kept in its source notation."""

    @pytest.mark.parametrize(
        "code,expected",
        [
            ("TA03-M005-08", "M005"),
            ("TG01-M005", "M005"),  # truncated: scale known, unit unknown
            ("I-M005", "M005"),
            ("TC08-M020-03", "M020"),
            ("TD01-M050-01", "M050"),
            ("TA03", None),
            ("TD01-X-02", None),
        ],
    )
    def test_nin3_scales(self, code, expected):
        assert extract_mapping_scale(code, "NiN3.0") == expected

    @pytest.mark.parametrize(
        "code,expected",
        [
            ("T5-B-10", "B"),
            ("T4-C-3", "C"),
            ("T43-D-1", "D"),
            ("T40-E-1", "E"),
            ("T4-1", None),
            ("T4", None),
        ],
    )
    def test_nin23_scales(self, code, expected):
        assert extract_mapping_scale(code, "NiN2.3") == expected

    def test_case_insensitive(self):
        assert extract_mapping_scale("t4-c-3", "NiN2.3") == "C"

    def test_unknown_version_returns_none(self):
        assert extract_mapping_scale("T4-C-3", "NiN9.9") is None


class TestConvertNin23ToNin3Grunntyper:
    """The grunntype level the 2.3 conversion resolves internally."""

    def test_grunntype_conversion(self):
        assert convert_nin23_to_nin3_grunntyper("T4-1") == ["TB01-01", "TB01-13"]

    def test_kle_expands_to_several_grunntyper(self):
        result = convert_nin23_to_nin3_grunntyper("T4-C-3")
        assert result == ["TB01-02", "TB01-03"]

    def test_unmappable_kle_returns_none(self):
        # These KLEs carry no grunntype composition in the NiN 2.3 export.
        assert convert_nin23_to_nin3_grunntyper("T43-C-1") is None

    def test_stays_consistent_with_the_hovedtype_answer(self):
        """Every resolvable grunntype set must roll up to the hovedtype result."""
        for code in ["T4-1", "T4-C-3", "T5-B-10", "T4"]:
            grunntyper = convert_nin23_to_nin3_grunntyper(code)
            hovedtyper = get_hovedtype_of_grunntype_or_kle(code, "NiN2.3", "NiN3.0")
            assert grunntyper is not None
            assert hovedtyper is not None
            # Each hovedtype must be the parent of at least one returned grunntype
            for hovedtype in hovedtyper:
                short = hovedtype.removeprefix("NA-")
                assert any(g.startswith(short) for g in grunntyper)
