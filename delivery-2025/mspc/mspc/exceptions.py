"""Custom exceptions for the MSPC package.

This module defines all custom exception classes used throughout the MSPC package
for handling various error conditions as specified in section 13.4.1.
"""


class MspcError(Exception):
    """Base exception for MSPC operations.

    All other MSPC-specific exceptions inherit from this base class.
    This allows for catching all MSPC-related errors with a single except clause.
    """

    pass


class MspcConnectionError(MspcError):
    """Raised when STAC API connection fails.

    This exception is raised when the client cannot connect to the
    Microsoft Planetary Computer STAC API endpoint, typically due to
    network issues, invalid endpoint URLs, or service unavailability.
    """

    pass


class MspcQueryError(MspcError):
    """Raised when query parameters are invalid.

    This exception is raised when search or filter parameters are
    invalid, malformed, or result in an error from the STAC API.
    Examples include invalid geometries, date ranges, or collection IDs.
    """

    pass


class MspcDownloadError(MspcError):
    """Raised when download operations fail.

    This exception is raised when file downloads fail due to network
    issues, insufficient disk space, permission errors, or invalid
    STAC item URLs.
    """

    pass


class MspcAuthenticationError(MspcError):
    """Raised when authentication is required but not provided.

    This exception is raised when attempting to access private collections
    or resources that require authentication, but no valid credentials
    have been provided or the provided credentials are invalid.
    """

    pass
