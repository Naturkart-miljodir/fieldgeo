"""
NiN Code Validator and Fixer.

This module validates and fixes NiN 3.0 codes to ensure they strictly adhere
to the formats defined in the NiN hierarchy file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


class NiNCodeValidator:
    """Validator for NiN 3.0 codes based on the official hierarchy."""

    def __init__(
        self,
        hierarchy_file: Path | None = None,
        target_level: str = "hovedtype"
    ):
        """
        Initialize validator with NiN hierarchy.

        Args:
            hierarchy_file: Path to NiN hierarchy JSON file. If None, uses default.
            target_level: Hierarchical level to validate against ('hovedtype', 'grunntype', or 'all')
        """
        if hierarchy_file is None:
            # Default to the hierarchy file in configs/
            hierarchy_file = Path(__file__).parents[1] / "configs" / "20250912_nin_natursystem_hierarchy.json"

        self.hierarchy_file = hierarchy_file
        self.target_level = target_level
        self.hierarchy = self._load_hierarchy()
        self.valid_codes = self._extract_valid_codes()

    def _load_hierarchy(self) -> dict[str, Any]:
        """Load the NiN hierarchy from JSON file."""
        with open(self.hierarchy_file, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _extract_valid_codes(self) -> set[str]:
        """Extract all valid NiN codes from the hierarchy based on target level."""
        valid_codes = set()

        for hovedtypegruppe in self.hierarchy.keys():
            # Add hovedtypegrupper only if target_level is 'all'
            if self.target_level == "all":
                valid_codes.add(hovedtypegruppe)

            # Add hovedtyper
            hovedtyper = self.hierarchy[hovedtypegruppe].get('hovedtyper', {})
            for hovedtype in hovedtyper.keys():
                if self.target_level in ("hovedtype", "all"):
                    valid_codes.add(hovedtype)

                # Add grunntyper
                grunntyper_and_kle = hovedtyper[hovedtype].get('grunntyper_and_kle', {})
                grunntyper = grunntyper_and_kle.get('grunntyper', {})
                for grunntype in grunntyper.keys():
                    if self.target_level in ("grunntype", "all"):
                        valid_codes.add(grunntype)

        return valid_codes

    def is_valid_code(self, code: str) -> bool:
        """
        Check if a code is valid according to the hierarchy.

        Args:
            code: NiN code to validate

        Returns:
            True if code is valid, False otherwise
        """
        if pd.isna(code) or not code:
            return False

        # Handle pipe-separated multi-class codes
        if '|' in str(code):
            codes = [c.strip() for c in str(code).split('|')]
            return all(self.is_valid_code(c) for c in codes)

        code_str = str(code).strip().upper()

        # TODO: Special case: NA-F is valid at any hierarchical level
        if code_str == "NA-F":
            return True

        return str(code).strip() in self.valid_codes

    def fix_code(self, code: str) -> str | None:
        """
        Attempt to fix a NiN code by adding the NA- prefix if missing.

        This handles common cases:
        - Missing "NA-" prefix (e.g., "TA01" → "NA-TA01")

        Special cases (project-specific):
        - "NA-I" (hovedtypegruppe) → "NA-IA01" (most common ice type)
        - "I" → "NA-IA01"
        - "F" → "NA-F" (freshwater systems - valid at any level)
        - "NA-F" → "NA-F" (valid at any level)

        Args:
            code: NiN code to fix

        Returns:
            Fixed code if fixable, None if cannot be fixed
        """
        if pd.isna(code) or not code:
            return None

        code_str = str(code).strip()
        upper_code = code_str.upper()

        # Special case: Ice/snow hovedtypegruppe → ice hovedtype
        # This is a project-specific fix where NA-I should become NA-IA01
        if upper_code == "NA-I":
            return "NA-IA01"

        if upper_code == "I":
            return "NA-IA01"

        # Special case: Freshwater systems hovedtypegruppe is valid at any level
        if upper_code == "F":
            return "NA-F"

        if upper_code == "NA-F":
            return "NA-F"

        # If already valid at target level, return as-is
        if code_str in self.valid_codes:
            return code_str

        # Try adding NA- prefix for hovedtyper that are missing it
        # Pattern: TA01, TC01, etc. should become NA-TA01, NA-TC01
        if len(code_str) >= 4:  # Minimum length for codes like TA01
            # Check if it matches pattern like TA01, TC01, VA01, etc.
            if code_str[0].isalpha() and code_str[1].isalpha() and code_str[2:4].isdigit():
                fixed_code = f"NA-{code_str}"
                if fixed_code in self.valid_codes:
                    return fixed_code

        # Check if it's already a valid code with some variations
        # (e.g., different casing, extra whitespace)
        if upper_code in self.valid_codes:
            return upper_code

        # Try with NA- prefix on uppercased code
        if len(code_str) >= 4:
            fixed_code = f"NA-{upper_code}"
            if fixed_code in self.valid_codes:
                return fixed_code

        # Cannot fix
        return None

    def fix_code_with_multiclass(self, code: str) -> str | None:
        """
        Fix a NiN code that may contain pipe-separated multi-class assignments.

        Args:
            code: NiN code (potentially pipe-separated)

        Returns:
            Fixed code(s), or None if cannot be fixed
        """
        if pd.isna(code) or not code:
            return None

        code_str = str(code).strip()

        # Handle pipe-separated multi-class codes
        if '|' in code_str:
            codes = [c.strip() for c in code_str.split('|')]
            fixed_codes = []
            for c in codes:
                fixed = self.fix_code(c)
                if fixed:
                    fixed_codes.append(fixed)
                else:
                    # If any code cannot be fixed, return None
                    return None
            return '|'.join(fixed_codes) if fixed_codes else None

        return self.fix_code(code_str)

    def validate_and_fix_series(
        self,
        series: pd.Series,
        fix: bool = True,
        verbose: bool = False
    ) -> tuple[pd.Series, dict[str, Any]]:
        """
        Validate and optionally fix a pandas Series of NiN codes.

        Args:
            series: Pandas Series containing NiN codes
            fix: Whether to attempt fixing invalid codes
            verbose: Enable verbose output

        Returns:
            Tuple of (fixed_series, validation_report)
        """
        total_codes = len(series)
        valid_count = 0
        fixed_count = 0
        unfixable_count = 0
        unfixable_codes = {}

        result_series = series.copy()

        for idx, code in series.items():
            if pd.isna(code) or not code:
                unfixable_count += 1
                continue

            if self.is_valid_code(code):
                valid_count += 1
            elif fix:
                fixed_code = self.fix_code_with_multiclass(code)
                if fixed_code:
                    result_series.at[idx] = fixed_code
                    fixed_count += 1
                    if verbose:
                        print(f"  Fixed: '{code}' → '{fixed_code}'")
                else:
                    unfixable_count += 1
                    code_str = str(code)
                    if code_str not in unfixable_codes:
                        unfixable_codes[code_str] = 0
                    unfixable_codes[code_str] += 1
            else:
                unfixable_count += 1
                code_str = str(code)
                if code_str not in unfixable_codes:
                    unfixable_codes[code_str] = 0
                unfixable_codes[code_str] += 1

        report = {
            'total_codes': total_codes,
            'valid_count': valid_count,
            'fixed_count': fixed_count,
            'unfixable_count': unfixable_count,
            'unfixable_codes': unfixable_codes,
            'valid_percentage': (valid_count / total_codes * 100) if total_codes > 0 else 0,
            'fixed_percentage': (fixed_count / total_codes * 100) if total_codes > 0 else 0,
            'unfixable_percentage': (unfixable_count / total_codes * 100) if total_codes > 0 else 0
        }

        return result_series, report

    def get_valid_codes_list(self, code_type: str | None = None) -> list[str]:
        """
        Get a list of valid NiN codes, optionally filtered by type.

        Args:
            code_type: Type of codes to return ('hovedtypegruppe', 'hovedtype', 'grunntype', or None for all)

        Returns:
            List of valid codes
        """
        if code_type is None:
            return sorted(self.valid_codes)

        filtered_codes = []

        if code_type == 'hovedtypegruppe':
            filtered_codes = list(self.hierarchy.keys())

        elif code_type == 'hovedtype':
            for hovedtypegruppe_data in self.hierarchy.values():
                hovedtyper = hovedtypegruppe_data.get('hovedtyper', {})
                filtered_codes.extend(hovedtyper.keys())

        elif code_type == 'grunntype':
            for hovedtypegruppe_data in self.hierarchy.values():
                hovedtyper = hovedtypegruppe_data.get('hovedtyper', {})
                for hovedtype_data in hovedtyper.values():
                    grunntyper_and_kle = hovedtype_data.get('grunntyper_and_kle', {})
                    grunntyper = grunntyper_and_kle.get('grunntyper', {})
                    filtered_codes.extend(grunntyper.keys())

        return sorted(filtered_codes)

    def print_validation_report(self, report: dict[str, Any]) -> None:
        """Print a formatted validation report."""
        print("\n" + "="*60)
        print("NiN Code Validation Report")
        print("="*60)
        print(f"Total codes: {report['total_codes']:,}")
        print(f"Valid codes: {report['valid_count']:,} ({report['valid_percentage']:.1f}%)")
        print(f"Fixed codes: {report['fixed_count']:,} ({report['fixed_percentage']:.1f}%)")
        print(f"Unfixable codes: {report['unfixable_count']:,} ({report['unfixable_percentage']:.1f}%)")

        if report['unfixable_codes']:
            print("\nUnfixable codes (showing top 20 by frequency):")
            sorted_unfixable = sorted(
                report['unfixable_codes'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            for code, count in sorted_unfixable[:20]:
                print(f"  '{code}': {count} occurrences")
            if len(sorted_unfixable) > 20:
                remaining = len(sorted_unfixable) - 20
                print(f"  ... and {remaining} more unique unfixable codes")
