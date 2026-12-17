"""
Tests for NiN code validation functionality.

Tests the NiNCodeValidator class for validating NiN 3.0 codes at different
hierarchical levels (hovedtype, grunntype, etc.).
"""

from naturkart.nin.codes.code_validator import NiNCodeValidator


class TestNiNCodeValidator:
    """Test suite for NiN code validation."""

    def test_validator_initialization_hovedtype(self):
        """Test validator initializes with hovedtype level."""
        validator = NiNCodeValidator(target_level="hovedtype")
        assert validator.target_level == "hovedtype"
        assert len(validator.valid_codes) > 0

    def test_validator_initialization_grunntype(self):
        """Test validator initializes with grunntype level."""
        validator = NiNCodeValidator(target_level="grunntype")
        assert validator.target_level == "grunntype"
        assert len(validator.valid_codes) > 0

    def test_validator_initialization_all(self):
        """Test validator initializes with all levels."""
        validator = NiNCodeValidator(target_level="all")
        assert validator.target_level == "all"
        assert len(validator.valid_codes) > 0

    def test_valid_hovedtype_codes(self):
        """Test that known valid hovedtype codes are recognized."""
        validator = NiNCodeValidator(target_level="hovedtype")

        valid_codes = [
            "NA-TA01",  # Nakent berg
            "NA-TB01",  # Fastmarksskogsmark
            "NA-TC08",  # Snøleie
            "NA-VA01",  # Åpen jordvannsmyr
            "NA-IA01",  # Snø og isflater
        ]

        for code in valid_codes:
            assert validator.is_valid_code(code), f"{code} should be valid hovedtype"

    def test_valid_grunntype_codes(self):
        """Test that known valid grunntype codes are recognized."""
        validator = NiNCodeValidator(target_level="grunntype")

        # Grunntype codes in hierarchy don't have NA- prefix
        valid_codes = [
            "TA01-01",
            "TB01-01",
        ]

        for code in valid_codes:
            assert validator.is_valid_code(code), f"{code} should be valid grunntype"

        # Hovedtype codes should NOT be valid at grunntype level
        assert not validator.is_valid_code("NA-TA01")

    def test_invalid_codes(self):
        """Test that invalid codes are rejected."""
        validator = NiNCodeValidator(target_level="hovedtype")

        invalid_codes = [
            "INVALID",
            "NA-XX99",  # Non-existent type
            "XX-TA01",  # Wrong natursystem
            "",
            None,
            "TA01",  # Missing natursystem prefix
        ]

        for code in invalid_codes:
            assert not validator.is_valid_code(code), f"{code} should be invalid"

    def test_special_case_na_f(self):
        """Test that NA-F (Hovedtypegruppe for water) is handled specially."""
        # NA-F is a hovedtypegruppe — only valid when explicitly listed
        # in accepted_extra_codes
        validator_without = NiNCodeValidator(target_level="hovedtype")
        assert not validator_without.is_valid_code("NA-F"), "NA-F should not be valid without accepted_extra_codes"

        validator_with = NiNCodeValidator(
            target_level="hovedtype",
            accepted_extra_codes=["NA-F"],
        )
        assert validator_with.is_valid_code("NA-F"), "NA-F should be valid when in accepted_extra_codes"

        # Also valid at 'all' level since hovedtypegrupper are included
        validator_all = NiNCodeValidator(target_level="all")
        assert validator_all.is_valid_code("NA-F"), "NA-F should be valid at 'all' level"

    def test_case_sensitivity(self):
        """Test that validation is case-sensitive (codes must be uppercase)."""
        validator = NiNCodeValidator(target_level="hovedtype")

        # Uppercase is correct format
        assert validator.is_valid_code("NA-TA01")

        # Lowercase should be invalid (codes are case-sensitive and must be uppercase)
        assert not validator.is_valid_code("na-ta01")
        assert not validator.is_valid_code("Na-Ta01")

    def test_hovedtype_not_valid_for_grunntype_level(self):
        """Test that hovedtype codes are not valid when targeting grunntype level."""
        validator = NiNCodeValidator(target_level="grunntype")

        # NA-TA01 is a hovedtype, not a grunntype — should be rejected at grunntype level
        assert not validator.is_valid_code("NA-TA01")

    def test_pipe_separated_multi_class_codes(self):
        """Test validation of pipe-separated multi-class codes."""
        validator = NiNCodeValidator(target_level="hovedtype")

        # Both codes valid
        assert validator.is_valid_code("NA-TA01|NA-TB01")
        # One code invalid
        assert not validator.is_valid_code("NA-TA01|INVALID")
        # All invalid
        assert not validator.is_valid_code("INVALID1|INVALID2")

    def test_batch_validation(self):
        """Test validating multiple codes at once."""
        validator = NiNCodeValidator(target_level="hovedtype")

        codes = ["NA-TA01", "NA-TB01", "INVALID", "NA-TC08"]
        results = [validator.is_valid_code(code) for code in codes]

        assert results == [True, True, False, True]

    def test_get_valid_codes(self):
        """Test retrieving all valid codes."""
        validator = NiNCodeValidator(target_level="hovedtype")
        valid_codes = validator.valid_codes

        assert isinstance(valid_codes, (list, set))
        assert len(valid_codes) > 0
        assert "NA-TA01" in valid_codes
        assert "NA-TB01" in valid_codes
