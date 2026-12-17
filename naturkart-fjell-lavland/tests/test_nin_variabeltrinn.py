"""Tests for recorded variabel trinn parsing and encoding."""

import pytest

from naturkart.nin.codes.variabeltrinn import encode, known_variabler, parse_value


class TestParseValue:
    """Splitting one recorded value into trinn codes."""

    def test_simple_range(self):
        trinn, dropped = parse_value("ab", "LM-UF")
        assert trinn == ["LM-UF_a", "LM-UF_b"]
        assert dropped == []

    def test_human_label_suffix_is_stripped(self):
        trinn, dropped = parse_value("abc_Frisk", "LM-UF")
        assert trinn == ["LM-UF_a", "LM-UF_b", "LM-UF_c"]
        assert dropped == []

    def test_zero_is_a_valid_trinn(self):
        trinn, _ = parse_value("0a", "LM-KI")
        assert trinn == ["LM-KI_0", "LM-KI_a"]

    def test_out_of_domain_character_is_dropped_and_reported(self):
        # LM-UF's scale ends at "h" — there is no trinn "i".
        trinn, dropped = parse_value("hi", "LM-UF")
        assert trinn == ["LM-UF_h"]
        assert dropped == ["i"]

    def test_trinn_are_ordered_by_scale_not_input_order(self):
        trinn, _ = parse_value("ba", "LM-UF")
        assert trinn == ["LM-UF_a", "LM-UF_b"]

    @pytest.mark.parametrize("empty", [None, "", "   ", "nan", "None"])
    def test_empty_values_yield_nothing(self, empty):
        assert parse_value(empty, "LM-UF") == ([], [])

    def test_unknown_variabel_raises(self):
        with pytest.raises(KeyError):
            parse_value("ab", "LM-NOPE")

    def test_known_variabler_covers_the_lm_targets(self):
        assert {"LM-UF", "LM-VM", "LM-SV", "LM-KI"} <= known_variabler()


class TestEncode:
    """Encoding a row's recorded values into one column value."""

    def test_sorted_by_variabel_then_scale(self):
        encoded, dropped = encode({"LM-UF": "ab", "LM-KI": "0a", "LM-SV": "b"})
        assert encoded == "LM-KI_0|LM-KI_a;LM-SV_b;LM-UF_a|LM-UF_b"
        assert dropped == {}

    def test_column_order_does_not_change_output(self):
        first, _ = encode({"LM-UF": "ab", "LM-KI": "0a"})
        second, _ = encode({"LM-KI": "0a", "LM-UF": "ab"})
        assert first == second

    def test_dropped_values_are_reported_per_variabel(self):
        encoded, dropped = encode({"LM-UF": "hi"})
        assert encoded == "LM-UF_h"
        assert dropped == {"LM-UF": ["i"]}

    def test_nothing_recorded_gives_none(self):
        assert encode({"LM-UF": None, "LM-KI": ""}) == (None, {})
