"""
NiN Code Validator and Fixer.

This module validates and fixes NiN 3.0 codes to ensure they strictly adhere
to the formats defined in the NiN hierarchy file.

Code aliases (e.g., "NA-I" -> "NA-IA01") come from the per-dataset config
under `code_aliases`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

from naturkart.nin.codes.lookup_tables import NIN3_HIERARCHY_FILE, load_nin3_hierarchy


class NiNCodeValidator:
    """Validator for NiN 3.0 codes based on the official hierarchy."""

    def __init__(
        self,
        hierarchy_file: Path | None = None,
        target_level: str = "hovedtype",
        code_aliases: dict[str, str] | None = None,
        accepted_extra_codes: list[str] | None = None,
    ):
        """Initialize validator with NiN hierarchy.

        Args:
            hierarchy_file: Path to NiN hierarchy JSON file. If None, uses the
                pinned default.
            target_level: Hierarchical level to validate against
                ('hovedtype', 'grunntype', or 'all').
            code_aliases: Mapping of raw code -> canonical code.
                Applied before validation (e.g. {"NA-I": "NA-IA01", "I": "NA-IA01"}).
            accepted_extra_codes: Codes that should be accepted as valid even if they
                are not at the target hierarchy level (e.g. ["NA-F"]).
        """
        self.hierarchy_file = NIN3_HIERARCHY_FILE if hierarchy_file is None else Path(hierarchy_file)
        self.target_level = target_level
        self.code_aliases: dict[str, str] = code_aliases or {}
        self.accepted_extra_codes: set[str] = set(accepted_extra_codes or [])
        self.hierarchy = load_nin3_hierarchy(hierarchy_file)
        self.valid_codes = self._extract_valid_codes()

    def _extract_valid_codes(self) -> set[str]:
        """Extract all valid NiN codes from the hierarchy based on target level."""
        valid_codes: set[str] = set()

        for hovedtypegruppe, htg_data in self.hierarchy.items():
            if self.target_level == "all":
                valid_codes.add(hovedtypegruppe)

            hovedtyper = htg_data.get("hovedtyper", {})
            for hovedtype, ht_data in hovedtyper.items():
                if self.target_level in ("hovedtype", "all"):
                    valid_codes.add(hovedtype)

                grunntyper_and_kle = ht_data.get("grunntyper_and_kle", {})
                grunntyper = grunntyper_and_kle.get("grunntyper", {})
                for grunntype in grunntyper:
                    if self.target_level in ("grunntype", "all"):
                        valid_codes.add(grunntype)

        valid_codes.update(self.accepted_extra_codes)

        return valid_codes

    def is_valid_code(self, code: str) -> bool:
        """Check if a code is valid according to the hierarchy.

        Args:
            code: NiN code to validate

        Returns:
            True if code is valid, False otherwise
        """
        if pd.isna(code) or not code:
            return False

        # Handle pipe-separated multi-class codes
        if "|" in str(code):
            codes = [c.strip() for c in str(code).split("|")]
            return all(self.is_valid_code(c) for c in codes)

        code_str = str(code).strip()

        # Check accepted extra codes (case-insensitive)
        if code_str.upper() in {c.upper() for c in self.accepted_extra_codes}:
            return True

        return code_str in self.valid_codes

    def fix_code(self, code: str) -> str | None:
        """Attempt to fix a NiN code.

        Resolution order:
        1. Apply code_aliases from config
        2. Check if already valid
        3. Try adding NA- prefix

        Args:
            code: NiN code to fix

        Returns:
            Fixed code if fixable, None if cannot be fixed
        """
        if pd.isna(code) or not code:
            return None

        code_str = str(code).strip()
        upper_code = code_str.upper()

        # 1. Check code aliases (case-insensitive lookup)
        upper_aliases = {k.upper(): v for k, v in self.code_aliases.items()}
        if upper_code in upper_aliases:
            return upper_aliases[upper_code]

        # 2. If already valid at target level, return as-is
        if code_str in self.valid_codes:
            return code_str

        # Check accepted extra codes
        if upper_code in {c.upper() for c in self.accepted_extra_codes}:
            # Return the canonical casing from accepted_extra_codes
            for c in self.accepted_extra_codes:
                if c.upper() == upper_code:
                    return c
            return code_str

        # 3. Try adding NA- prefix for codes missing it
        if len(code_str) >= 4 and code_str[0].isalpha() and code_str[1].isalpha() and code_str[2:4].isdigit():
            fixed_code = f"NA-{code_str}"
            if fixed_code in self.valid_codes:
                return fixed_code

        # Try with uppercased code
        if upper_code in self.valid_codes:
            return upper_code

        if len(code_str) >= 4:
            fixed_code = f"NA-{upper_code}"
            if fixed_code in self.valid_codes:
                return fixed_code

        return None

    def fix_code_with_multiclass(self, code: str) -> str | None:
        """Fix a NiN code that may contain pipe-separated multi-class assignments.

        Args:
            code: NiN code (potentially pipe-separated)

        Returns:
            Fixed code(s), or None if cannot be fixed
        """
        if pd.isna(code) or not code:
            return None

        code_str = str(code).strip()

        if "|" in code_str:
            codes = [c.strip() for c in code_str.split("|")]
            fixed_codes = []
            for c in codes:
                fixed = self.fix_code(c)
                if fixed:
                    fixed_codes.append(fixed)
                else:
                    return None
            return "|".join(fixed_codes) if fixed_codes else None

        return self.fix_code(code_str)

    def validate_and_fix_series(
        self,
        series: pd.Series,
        fix: bool = True,
    ) -> tuple[pd.Series, dict[str, Any]]:
        """Validate and optionally fix a pandas Series of NiN codes.

        Args:
            series: Pandas Series containing NiN codes
            fix: Whether to attempt fixing invalid codes

        Returns:
            Tuple of (fixed_series, validation_report)
        """
        total_codes = len(series)
        valid_count = 0
        fixed_count = 0
        unfixable_count = 0
        unfixable_codes: Counter[str] = Counter()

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
                    logger.debug(f"Fixed: '{code}' -> '{fixed_code}'")
                else:
                    unfixable_count += 1
                    unfixable_codes[str(code)] += 1
            else:
                unfixable_count += 1
                unfixable_codes[str(code)] += 1

        report = {
            "total_codes": total_codes,
            "valid_count": valid_count,
            "fixed_count": fixed_count,
            "unfixable_count": unfixable_count,
            "unfixable_codes": dict(unfixable_codes),
            "valid_percentage": (valid_count / total_codes * 100) if total_codes > 0 else 0,
            "fixed_percentage": (fixed_count / total_codes * 100) if total_codes > 0 else 0,
            "unfixable_percentage": (unfixable_count / total_codes * 100) if total_codes > 0 else 0,
        }

        return result_series, report

    def log_validation_report(self, report: dict[str, Any]) -> None:
        """Log a formatted validation report."""
        logger.info("NiN Code Validation Report")
        total = report["total_codes"]
        valid = report["valid_count"]
        fixed = report["fixed_count"]
        unfixable = report["unfixable_count"]
        logger.info(f"Total codes: {total:,}")
        logger.info(f"Valid: {valid:,} ({report['valid_percentage']:.1f}%)")
        logger.info(f"Fixed: {fixed:,} ({report['fixed_percentage']:.1f}%)")
        logger.info(f"Unfixable: {unfixable:,} ({report['unfixable_percentage']:.1f}%)")

        if report["unfixable_codes"]:
            sorted_unfixable = sorted(
                report["unfixable_codes"].items(),
                key=lambda x: x[1],
                reverse=True,
            )
            logger.warning(f"Unfixable codes summary ({len(sorted_unfixable)} unique):")
            for code, count in sorted_unfixable[:20]:
                logger.warning(f"  '{code}': {count} occurrences")
            if len(sorted_unfixable) > 20:
                remaining = len(sorted_unfixable) - 20
                logger.warning(f"  ... and {remaining} more unique unfixable codes")
