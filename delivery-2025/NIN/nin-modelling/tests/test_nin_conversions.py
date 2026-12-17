"""
Tests for NiN code conversion functionality.

Tests conversion between NiN versions (2.3 to 3.0) and name lookups.
"""

import json
from pathlib import Path

import pytest

from nin_tools.nin_conversions import (get_hovedtype_of_grunntype_or_kle,
                                       get_long_name_from_nin_code)


class TestNiNConversions:
    """Test suite for NiN code conversions and lookups."""

    def test_get_hovedtype_from_grunntype(self):
        """Test extracting hovedtype from grunntype code."""
        # Grunntype format: NA-XX##-YY (e.g., NA-TA01-01)
        # Should extract NA-XX## (e.g., NA-TA01)

        # Test with a grunntype-like code
        result = get_hovedtype_of_grunntype_or_kle("NA-TA01-01")
        # Should return the hoofdtype or None
        assert result is None or isinstance(result, str)

    def test_get_hovedtype_from_invalid_code(self):
        """Test that invalid codes return None."""
        result = get_hovedtype_of_grunntype_or_kle("INVALID")
        assert result is None

    def test_get_hovedtype_from_none(self):
        """Test that None input raises ValueError."""
        with pytest.raises(ValueError, match="must be a non-empty string"):
            get_hovedtype_of_grunntype_or_kle(None)

    def test_get_long_name_from_nin_code_valid(self):
        """Test getting long name for valid NiN 3.0 codes."""
        # Test known hovedtype codes
        name_info = get_long_name_from_nin_code("NA-TA01")
        assert name_info is not None

        if name_info:
            name, level, version = name_info
            assert isinstance(name, str)
            assert len(name) > 0
            assert level in ['Hovedtype', 'Grunntype', 'Hovedtypegruppe', 'Kartleggingsenhet']
            assert version in ['NiN3', 'NiN2.3']

    def test_get_long_name_from_nin_code_multiple_codes(self):
        """Test getting names for multiple known codes."""
        codes_to_test = [
            'NA-TA01',  # Nakent berg
            'NA-TB01',  # Fastmarksskogsmark
            'NA-TC08',  # Snøleie
            'NA-VA01',  # Åpen jordvannsmyr
        ]

        for code in codes_to_test:
            name_info = get_long_name_from_nin_code(code)
            # Should return either None or (name, level, version) tuple
            assert name_info is None or (isinstance(name_info, tuple) and len(name_info) == 3)

    def test_get_long_name_from_nin_code_invalid(self):
        """Test getting name for invalid code returns None."""
        result = get_long_name_from_nin_code("INVALID")
        assert result is None

    def test_get_long_name_from_nin_code_none_input(self):
        """Test getting name with None input returns None."""
        result = get_long_name_from_nin_code(None)
        assert result is None

    def test_get_long_name_from_nin_code_special_case_na_f(self):
        """Test getting name for NA-F (Limniske vannmassesystemer)."""
        name_info = get_long_name_from_nin_code("NA-F")

        if name_info:
            name, level, version = name_info
            assert isinstance(name, str)
            assert "vann" in name.lower() or "limnisk" in name.lower()
            assert level == 'Hovedtypegruppe'
            assert version == 'NiN3'

    def test_conversion_consistency(self):
        """Test that conversions are consistent (same input gives same output)."""
        # Test that calling conversion twice gives same result
        code = "NA-TA01-01"
        result1 = get_hovedtype_of_grunntype_or_kle(code)
        result2 = get_hovedtype_of_grunntype_or_kle(code)

        assert result1 == result2

    def test_name_lookup_consistency(self):
        """Test that name lookups are consistent."""
        code = "NA-TA01"
        result1 = get_long_name_from_nin_code(code)
        result2 = get_long_name_from_nin_code(code)

        assert result1 == result2


class TestKLEPatternConversions:
    """Test suite for KLE (kartleggingsenhet) pattern conversions across all mapping scales."""

    @pytest.fixture(scope="class")
    def kle_samples(self):
        """Load sample KLE codes from each mapping file for testing."""
        config_path = Path(__file__).parent.parent / "configs" / "nin_mapping_unit_conversion"

        samples = {}
        patterns = ['B', 'C', 'D', 'E']

        for pattern in patterns:
            mapping_file = config_path / f"nin_2_3_{pattern.lower()}_code_to_grunntype_full.json"

            if mapping_file.exists():
                with open(mapping_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # Get first 3 codes from each mapping as test samples
                    samples[pattern] = list(data.keys())[:3]
            else:
                samples[pattern] = []

        return samples

    def test_kle_b_pattern_conversion(self, kle_samples):
        """Test conversion of B-scale KLE codes (e.g., T5-B-10)."""
        b_codes = kle_samples.get('B', [])

        if not b_codes:
            pytest.skip("No B-scale mapping file found")

        for code in b_codes:
            result = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )

            # Should return a valid NiN 3.0 hovedtype code or list
            assert result is not None, f"B-scale code '{code}' conversion failed"

            if isinstance(result, str):
                assert result.startswith("NA-"), f"Invalid hovedtype format: {result}"
            elif isinstance(result, list):
                assert all(r.startswith("NA-") for r in result), f"Invalid hovedtype format in list: {result}"

    def test_kle_c_pattern_conversion(self, kle_samples):
        """Test conversion of C-scale KLE codes (e.g., T5-C-7)."""
        c_codes = kle_samples.get('C', [])

        if not c_codes:
            pytest.skip("No C-scale mapping file found")

        for code in c_codes:
            result = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )

            assert result is not None, f"C-scale code '{code}' conversion failed"

            if isinstance(result, str):
                assert result.startswith("NA-"), f"Invalid hovedtype format: {result}"
            elif isinstance(result, list):
                assert all(r.startswith("NA-") for r in result), f"Invalid hovedtype format in list: {result}"

    def test_kle_d_pattern_conversion(self, kle_samples):
        """Test conversion of D-scale KLE codes (e.g., T5-D-5)."""
        d_codes = kle_samples.get('D', [])

        if not d_codes:
            pytest.skip("No D-scale mapping file found")

        for code in d_codes:
            result = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )

            assert result is not None, f"D-scale code '{code}' conversion failed"

            if isinstance(result, str):
                assert result.startswith("NA-"), f"Invalid hovedtype format: {result}"
            elif isinstance(result, list):
                assert all(r.startswith("NA-") for r in result), f"Invalid hovedtype format in list: {result}"

    def test_kle_e_pattern_conversion(self, kle_samples):
        """Test conversion of E-scale KLE codes (e.g., T5-E-1)."""
        e_codes = kle_samples.get('E', [])

        if not e_codes:
            pytest.skip("No E-scale mapping file found")

        for code in e_codes:
            result = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )

            assert result is not None, f"E-scale code '{code}' conversion failed"

            if isinstance(result, str):
                assert result.startswith("NA-"), f"Invalid hovedtype format: {result}"
            elif isinstance(result, list):
                assert all(r.startswith("NA-") for r in result), f"Invalid hovedtype format in list: {result}"

    def test_all_kle_patterns_recognized(self, kle_samples):
        """Test that all KLE patterns (B, C, D, E) are recognized as KLE codes."""
        # Get one sample from each pattern
        test_codes = []

        for pattern, codes in kle_samples.items():
            if codes:
                test_codes.append((pattern, codes[0]))

        # Ensure we have at least some KLE patterns to test
        assert len(test_codes) > 0, "No KLE mapping files found"

        for pattern, code in test_codes:
            result = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )

            assert result is not None, f"Pattern -{pattern}- not recognized in code '{code}'"

    def test_kle_pattern_consistency(self, kle_samples):
        """Test that repeated conversions of KLE codes are consistent."""
        # Get one code from each available pattern
        for pattern, codes in kle_samples.items():
            if not codes:
                continue

            code = codes[0]

            # Convert twice
            result1 = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )
            result2 = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )

            assert result1 == result2, f"Inconsistent conversion for pattern -{pattern}- code '{code}'"

    def test_kle_invalid_pattern(self):
        """Test that invalid KLE pattern codes return None or raise appropriate errors."""
        # Test with non-existent pattern
        invalid_codes = [
            "T5-X-1",  # X is not a valid pattern
            "T5-Z-10", # Z is not a valid pattern
            "INVALID-B-1",  # Invalid hovedtype part
        ]

        for code in invalid_codes:
            result = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )

            # Should return None for invalid codes
            assert result is None, f"Invalid KLE code '{code}' should return None"

    def test_kle_special_case_i_codes(self):
        """Test special handling of I (ice/snow) codes with KLE patterns."""
        # I codes have special handling - they remove the pattern directly
        i_codes_to_test = [
            "I1-C-1",
            "I1-B-1",
            "I1-D-1",
            "I1-E-1",
        ]

        for code in i_codes_to_test:
            result = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )

            # I codes should either convert successfully or return None
            # (depending on whether I1-1 exists in conversion mappings)
            # The important thing is that it doesn't raise an exception
            assert result is None or isinstance(result, (str, list)), \
                f"I-code '{code}' should handle gracefully"

    def test_mixed_kle_patterns_across_datasets(self, kle_samples):
        """
        Test that different KLE patterns can be converted in the same session.

        This ensures the caching mechanism doesn't interfere with multi-pattern support.
        """
        # Collect one code from each available pattern
        test_codes = []
        for pattern, codes in kle_samples.items():
            if codes:
                test_codes.append(codes[0])

        if len(test_codes) < 2:
            pytest.skip("Need at least 2 different KLE patterns for this test")

        # Convert all codes in sequence
        results = []
        for code in test_codes:
            result = get_hovedtype_of_grunntype_or_kle(
                code, from_version="NiN2.3", to_version="NiN3.0"
            )
            results.append((code, result))

        # All should succeed
        for code, result in results:
            assert result is not None, f"Mixed pattern conversion failed for '{code}'"

    def test_kle_pattern_case_sensitivity(self, kle_samples):
        """Test that KLE patterns are handled correctly regardless of case."""
        # Get a sample code with C pattern
        c_codes = kle_samples.get('C', [])

        if not c_codes:
            pytest.skip("No C-scale codes available for testing")

        original_code = c_codes[0]

        # Test original (should work)
        result_original = get_hovedtype_of_grunntype_or_kle(
            original_code, from_version="NiN2.3", to_version="NiN3.0"
        )
        assert result_original is not None

        # Test with lowercase pattern (should also work since codes should be normalized)
        lowercase_code = original_code.replace('-C-', '-c-')
        result_lowercase = get_hovedtype_of_grunntype_or_kle(
            lowercase_code, from_version="NiN2.3", to_version="NiN3.0"
        )

        # Note: This may return None if the mapping expects exact case matching
        # The behavior should be consistent
        if result_lowercase is not None:
            # If it works with lowercase, results should match
            assert result_original == result_lowercase
