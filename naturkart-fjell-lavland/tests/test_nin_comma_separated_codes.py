"""
Tests for comma-separated multi-class code handling.

Tests that comma-separated NiN codes (e.g. from md_naturtyper raw data)
are correctly normalized to pipe notation, and that prefix removal,
KLE conversion, and kartleggingsenhet filters handle multi-part codes.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import Point

from naturkart.nin.harmonizer import DatasetHarmonizer


@pytest.fixture
def harmonizer():
    return DatasetHarmonizer()


@pytest.fixture
def preprocessing_config():
    """Config with prefix removal and KLE conversion enabled."""
    return {
        "dataset_id": "test",
        "column_mappings": {"nin3_hovedtype": "nin3_hovedtype"},
        "preprocessing": {
            "code_preprocessing": {
                "remove_prefix": "NA_",
                "convert_kle_format": True,
            }
        },
    }


def _make_gdf(codes: list[str]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "nin3_hovedtype": codes,
            "geometry": [Point(i, i) for i in range(len(codes))],
        },
        crs="EPSG:25833",
    )


class TestCommaToPipeNormalization:
    """Test that commas are normalized to pipes early in preprocessing."""

    def test_commas_converted_to_pipes(self, harmonizer, preprocessing_config):
        gdf = _make_gdf(["NA_T31-C-1,NA_T4-C-3"])
        result = harmonizer._preprocess_nin_codes(gdf, preprocessing_config)

        # Should use pipe separator, not comma
        assert "," not in result["nin3_hovedtype"].iloc[0]
        assert "|" in result["nin3_hovedtype"].iloc[0]

    def test_single_code_unchanged(self, harmonizer, preprocessing_config):
        gdf = _make_gdf(["NA_T31-C-1"])
        result = harmonizer._preprocess_nin_codes(gdf, preprocessing_config)

        assert result["nin3_hovedtype"].iloc[0] == "T31-1"

    def test_no_commas_no_change(self, harmonizer, preprocessing_config):
        """Codes without commas should not be affected."""
        gdf = _make_gdf(["NA_T4-C-3"])
        result = harmonizer._preprocess_nin_codes(gdf, preprocessing_config)

        assert "," not in result["nin3_hovedtype"].iloc[0]
        assert "|" not in result["nin3_hovedtype"].iloc[0]
        assert result["nin3_hovedtype"].iloc[0] == "T4-3"


class TestPrefixRemovalMultiPart:
    """Test that prefix removal works on each part of a pipe-separated code."""

    def test_prefix_removed_from_all_parts(self, harmonizer):
        gdf = _make_gdf(["NA_T31-C-1,NA_T4-C-3,NA_V1-C-5"])
        config = {
            "dataset_id": "test",
            "column_mappings": {"nin3_hovedtype": "nin3_hovedtype"},
            "preprocessing": {
                "code_preprocessing": {"remove_prefix": "NA_"},
            },
        }

        result = harmonizer._preprocess_nin_codes(gdf, config)

        # All NA_ prefixes should be removed, not just the first
        parts = result["nin3_hovedtype"].iloc[0].split("|")
        assert len(parts) == 3
        for part in parts:
            assert not part.startswith("NA_"), f"Prefix not removed from '{part}'"

    def test_prefix_removal_single_code(self, harmonizer):
        gdf = _make_gdf(["NA_T31-C-1"])
        config = {
            "dataset_id": "test",
            "column_mappings": {"nin3_hovedtype": "nin3_hovedtype"},
            "preprocessing": {
                "code_preprocessing": {"remove_prefix": "NA_"},
            },
        }

        result = harmonizer._preprocess_nin_codes(gdf, config)
        assert result["nin3_hovedtype"].iloc[0] == "T31-C-1"


class TestKLEConversionMultiPart:
    """Test that KLE conversion processes each part individually."""

    def test_each_part_converted(self, harmonizer, preprocessing_config):
        gdf = _make_gdf(["NA_T4-C-3,NA_T31-C-1"])
        result = harmonizer._preprocess_nin_codes(gdf, preprocessing_config)

        parts = result["nin3_hovedtype"].iloc[0].split("|")
        assert len(parts) == 2
        # Both should be converted from KLE to grunntype (no -C- remaining)
        for part in parts:
            assert "-C-" not in part, f"KLE pattern not converted in '{part}'"

    def test_mixed_patterns_each_converted(self, harmonizer, preprocessing_config):
        """Each KLE pattern in a multi-part code should be converted individually.

        Note: KLE codes can expand to multiple grunntyper (e.g. T4-E-1 -> T4-1|T4-5),
        so the number of parts may increase after conversion.
        """
        gdf = _make_gdf(["NA_T31-C-1,NA_T4-E-1"])
        result = harmonizer._preprocess_nin_codes(gdf, preprocessing_config)

        parts = result["nin3_hovedtype"].iloc[0].split("|")
        # At least 2 parts (may be more due to KLE expansion)
        assert len(parts) >= 2
        for part in parts:
            assert "-C-" not in part, f"KLE C-pattern not converted in '{part}'"
            assert "-E-" not in part, f"KLE E-pattern not converted in '{part}'"


class TestIncludeKartleggingsenhetPattern:
    """Test the include_kartleggingsenhet_pattern filter with multi-class codes."""

    def _filter(self, harmonizer, codes, include_patterns):
        gdf = _make_gdf(codes)
        config = {
            "dataset_id": "test",
            "column_mappings": {"nin3_hovedtype": "nin3_hovedtype"},
            "quality_filters": [
                {
                    "name": "test_include",
                    "method": "include_kartleggingsenhet_pattern",
                    "include_patterns": include_patterns,
                }
            ],
        }
        return harmonizer._apply_quality_filters(gdf, config)

    def test_pure_c_kept(self, harmonizer):
        result = self._filter(harmonizer, ["NA_T31-C-1"], ["-C-"])
        assert len(result) == 1

    def test_pure_e_dropped(self, harmonizer):
        result = self._filter(harmonizer, ["NA_T32-E-2"], ["-C-"])
        assert len(result) == 0

    def test_mixed_c_e_dropped(self, harmonizer):
        """A comma-separated entry mixing C and E should be dropped entirely."""
        result = self._filter(harmonizer, ["NA_T27-C-2,NA_T7-E-2"], ["-C-"])
        assert len(result) == 0

    def test_pure_c_multi_kept(self, harmonizer):
        """Multiple C-scale codes in one entry should be kept."""
        result = self._filter(harmonizer, ["NA_T4-C-3,NA_T31-C-1"], ["-C-"])
        assert len(result) == 1

    def test_mixed_batch(self, harmonizer):
        """Test a realistic batch with various combinations."""
        codes = [
            "NA_T31-C-1",  # Pure C — keep
            "NA_T32-E-2,NA_T31-E-3",  # Pure E — drop
            "NA_T27-C-2,NA_T7-E-2",  # Mixed — drop
            "NA_V1-C-5,NA_T7-C-1",  # Pure C multi — keep
            "NA_T4-E-1",  # Pure E — drop
        ]
        result = self._filter(harmonizer, codes, ["-C-"])
        assert len(result) == 2
        kept = result["nin3_hovedtype"].tolist()
        assert "NA_T31-C-1" in kept
        assert "NA_V1-C-5,NA_T7-C-1" in kept

    def test_pipe_separated_also_works(self, harmonizer):
        """Pipe-separated multi-class should also be checked per-part."""
        result = self._filter(harmonizer, ["NA_T27-C-2|NA_T7-E-2"], ["-C-"])
        assert len(result) == 0


class TestExcludeKartleggingsenhetPattern:
    """Test that exclude filter drops row if ANY part matches."""

    def _filter(self, harmonizer, codes, exclude_patterns):
        gdf = _make_gdf(codes)
        config = {
            "dataset_id": "test",
            "column_mappings": {"nin3_hovedtype": "nin3_hovedtype"},
            "quality_filters": [
                {
                    "name": "test_exclude",
                    "method": "exclude_kartleggingsenhet_pattern",
                    "exclude_patterns": exclude_patterns,
                }
            ],
        }
        return harmonizer._apply_quality_filters(gdf, config)

    def test_mixed_entry_dropped(self, harmonizer):
        """If any part of a comma-separated entry contains excluded pattern, drop the row."""
        result = self._filter(harmonizer, ["NA_T27-C-2,NA_T7-E-2"], ["-E-"])
        assert len(result) == 0

    def test_pure_c_kept(self, harmonizer):
        result = self._filter(harmonizer, ["NA_T31-C-1"], ["-E-"])
        assert len(result) == 1

    def test_pure_e_dropped(self, harmonizer):
        result = self._filter(harmonizer, ["NA_T32-E-2"], ["-E-"])
        assert len(result) == 0
