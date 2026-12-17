"""OData utility functions.

This module provides utility functions for OData operations,
including date parsing and other common operations.
"""

from datetime import datetime

from cdse_download.exceptions import CDSEODataError


class ODataDateUtils:
    """Utility functions for date parsing in OData responses."""

    @staticmethod
    def parse_date(date_str: str | None) -> datetime:
        """Parse date string to datetime object.

        Args:
            date_str: Date string in various formats

        Returns:
            Parsed datetime object

        Raises:
            CDSEODataError: If date format is invalid
        """
        if not date_str:
            return datetime.now()

        # Try common date formats
        formats = [
            "%Y-%m-%dT%H:%M:%S.%fZ",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
        ]

        for fmt in formats:
            try:
                return datetime.strptime(date_str, fmt)
            except ValueError:
                continue

        # If all formats fail, try ISO format
        try:
            return datetime.fromisoformat(date_str)
        except ValueError as e:
            raise CDSEODataError(f"Invalid date format: {date_str}") from e


class ODataCacheUtils:
    """Utility functions for cache operations in OData client."""

    @staticmethod
    def should_invalidate_cache(url: str) -> bool:
        """Check if cache should be invalidated for a URL.

        Args:
            url: URL to check

        Returns:
            True if cache should be invalidated
        """
        return "/odata/" in url.lower()

    @staticmethod
    def get_cache_category(url: str) -> str:
        """Get cache category for a URL.

        Args:
            url: URL to categorize

        Returns:
            Cache category name
        """
        if "/odata/" in url.lower():
            return "odata"
        return "default"
