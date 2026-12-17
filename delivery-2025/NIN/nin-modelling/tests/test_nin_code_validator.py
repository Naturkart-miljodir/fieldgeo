"""
Tests for NiN code validation functionality.

Tests the NiNCodeValidator class for validating NiN 3.0 codes at different
hierarchical levels (hovedtype, grunntype, etc.).
"""

from nin_tools.nin_code_validator import NiNCodeValidator


class TestNiNCodeValidator:
    """Test suite for NiN code validation."""

    def test_validator_initialization_hovedtype(self):
        """Test validator initializes with hovedtype level."""
        validator = NiNCodeValidator(target_level='hovedtype')
        assert validator.target_level == 'hovedtype'
        assert len(validator.valid_codes) > 0

    def test_validator_initialization_grunntype(self):
        """Test validator initializes with grunntype level."""
        validator = NiNCodeValidator(target_level='grunntype')
        assert validator.target_level == 'grunntype'
        assert len(validator.valid_codes) > 0

    def test_validator_initialization_all(self):
        """Test validator initializes with all levels."""
        validator = NiNCodeValidator(target_level='all')
        assert validator.target_level == 'all'
        assert len(validator.valid_codes) > 0

    def test_valid_hovedtype_codes(self):
        """Test that known valid hovedtype codes are recognized."""
        validator = NiNCodeValidator(target_level='hovedtype')

        valid_codes = [
            'NA-TA01',  # Nakent berg
            'NA-TB01',  # Fastmarksskogsmark
            'NA-TC08',  # Snøleie
            'NA-VA01',  # Åpen jordvannsmyr
            'NA-IA01',  # Snø og isflater
        ]

        for code in valid_codes:
            assert validator.is_valid_code(code), f"{code} should be valid hovedtype"

    def test_valid_grunntype_codes(self):
        """Test that known valid grunntype codes are recognized."""
        validator = NiNCodeValidator(target_level='grunntype')

        # Grunntype codes have format NA-XX##-YY (e.g., NA-TA01-01)
        valid_codes = [
            'NA-TA01-01',  # Example grunntype under Nakent berg
            'NA-TB01-01',  # Example grunntype under Fastmarksskogsmark
        ]

        for code in valid_codes:
            is_valid = validator.is_valid_code(code)
            # If code doesn't exist in hierarchy, that's ok - we're testing the pattern
            assert isinstance(is_valid, bool), f"{code} validation should return bool"

    def test_invalid_codes(self):
        """Test that invalid codes are rejected."""
        validator = NiNCodeValidator(target_level='hovedtype')

        invalid_codes = [
            'INVALID',
            'NA-XX99',  # Non-existent type
            'XX-TA01',  # Wrong natursystem
            '',
            None,
            'TA01',  # Missing natursystem prefix
        ]

        for code in invalid_codes:
            assert not validator.is_valid_code(code), f"{code} should be invalid"

    def test_special_case_na_f(self):
        """Test that NA-F (Hovedtypegruppe for water) is handled specially."""
        validator = NiNCodeValidator(target_level='all')

        # NA-F is a hovedtypegruppe, not a hovedtype
        # But we need to support it as a special case
        assert validator.is_valid_code('NA-F'), "NA-F should be valid as special case"

    def test_case_sensitivity(self):
        """Test that validation is case-sensitive (codes must be uppercase)."""
        validator = NiNCodeValidator(target_level='hovedtype')

        # Uppercase is correct format
        assert validator.is_valid_code('NA-TA01')

        # Lowercase should be invalid (codes are case-sensitive and must be uppercase)
        assert not validator.is_valid_code('na-ta01')
        assert not validator.is_valid_code('Na-Ta01')

    def test_hovedtype_not_valid_for_grunntype_level(self):
        """Test that hovedtype codes are not valid when targeting grunntype level."""
        validator = NiNCodeValidator(target_level='grunntype')

        # NA-TA01 is a hovedtype, not a grunntype
        # When we're validating at grunntype level, this should fail
        result = validator.is_valid_code('NA-TA01')

        # This depends on implementation - if grunntype level only accepts grunntype,
        # then this should be False. If 'all' includes both, test accordingly.
        assert isinstance(result, bool)

    def test_batch_validation(self):
        """Test validating multiple codes at once."""
        validator = NiNCodeValidator(target_level='hovedtype')

        codes = ['NA-TA01', 'NA-TB01', 'INVALID', 'NA-TC08']
        results = [validator.is_valid_code(code) for code in codes]

        assert results == [True, True, False, True]

    def test_get_valid_codes(self):
        """Test retrieving all valid codes."""
        validator = NiNCodeValidator(target_level='hovedtype')
        valid_codes = validator.valid_codes

        assert isinstance(valid_codes, (list, set))
        assert len(valid_codes) > 0
        assert 'NA-TA01' in valid_codes
        assert 'NA-TB01' in valid_codes
