"""
Custom exceptions for the CDSE Download package.

This module provides comprehensive exception classes for handling various error
conditions that can occur during CDSE API interactions, authentication, downloads,
and data processing operations.
"""

from __future__ import annotations

from typing import Any


class CDSEError(Exception):
    """
    Base exception class for all CDSE-related errors.

    This is the root exception from which all other CDSE exceptions inherit.
    It provides a consistent interface for error handling across the library.
    """

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        """
        Initialize the base CDSE error.

        Args:
            message: Human-readable error message
            details: Optional dictionary containing additional error context
        """
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __str__(self) -> str:
        """Return string representation of the error."""
        if self.details:
            return f"{self.message} (Details: {self.details})"
        return self.message


# Authentication-related exceptions
class CDSEAuthenticationError(CDSEError):
    """
    Base class for authentication-related errors.

    Raised when authentication with the CDSE services fails or when
    authentication tokens are invalid or expired.
    """


class CDSEInvalidCredentialsError(CDSEAuthenticationError):
    """
    Raised when provided credentials are invalid or rejected by the CDSE service.

    This typically occurs when username/password combinations are incorrect
    or when client credentials are invalid.
    """


class CDSETokenExpiredError(CDSEAuthenticationError):
    """
    Raised when an authentication token has expired.

    This error indicates that the stored token is no longer valid and
    needs to be refreshed or re-obtained.
    """


class CDSETokenRefreshError(CDSEAuthenticationError):
    """
    Raised when token refresh operation fails.

    This occurs when attempting to refresh an expired token but the
    refresh operation is rejected by the authentication service.
    """


class CDSEAuthConfigError(CDSEAuthenticationError):
    """
    Raised when authentication configuration is invalid or missing.

    This includes missing required configuration parameters, invalid
    configuration file format, or unreachable authentication endpoints.
    """


# API-related exceptions
class CDSEAPIError(CDSEError):
    """
    Base class for API-related errors.

    Covers errors that occur during communication with CDSE APIs,
    including both OData and STAC API interactions.
    """

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response_content: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize API error with HTTP response details.

        Args:
            message: Human-readable error message
            status_code: HTTP status code from the failed request
            response_content: Raw response content from the API
            details: Additional error context
        """
        super().__init__(message, details)
        self.status_code = status_code
        self.response_content = response_content


class CDSEODataError(CDSEAPIError):
    """
    Raised when OData API operations fail.

    This includes query construction errors, invalid OData syntax,
    and server-side errors from the OData service.
    """


class CDSESTACError(CDSEAPIError):
    """
    Raised when STAC API operations fail.

    This includes STAC catalog browsing errors, item search failures,
    and invalid STAC query parameters.
    """


class CDSEQueryError(CDSEAPIError):
    """
    Raised when query construction or execution fails.

    This covers both client-side query validation errors and
    server-side query execution failures.
    """


class CDSECollectionError(CDSEAPIError):
    """
    Raised when collection-related operations fail.

    This includes invalid collection names, unavailable collections,
    and collection metadata retrieval errors.
    """


class CDSEProductError(CDSEAPIError):
    """
    Raised when product-related operations fail.

    This includes product not found errors, invalid product IDs,
    and product metadata parsing errors.
    """


class CDSERateLimitError(CDSEAPIError):
    """
    Raised when API rate limits are exceeded.

    This occurs when too many requests are made to the CDSE services
    within a short time period, triggering rate limiting.
    """

    def __init__(
        self,
        message: str,
        retry_after: int | None = None,
        status_code: int | None = None,
        response_content: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize rate limit error with retry information.

        Args:
            message: Human-readable error message
            retry_after: Number of seconds to wait before retrying
            status_code: HTTP status code from the failed request
            response_content: Raw response content from the API
            details: Additional error context
        """
        super().__init__(message, status_code, response_content, details)
        self.retry_after = retry_after


class CDSEServiceUnavailableError(CDSEAPIError):
    """
    Raised when CDSE services are temporarily unavailable.

    This includes server maintenance periods, temporary service outages,
    and upstream service failures.
    """


# Download-related exceptions
class CDSEDownloadError(CDSEError):
    """
    Base class for download-related errors.

    Covers all errors that occur during the download process,
    including network issues, file system problems, and validation failures.
    """

    def __init__(
        self,
        message: str,
        product_id: str | None = None,
        download_url: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize download error with product context.

        Args:
            message: Human-readable error message
            product_id: ID of the product being downloaded
            download_url: URL that failed to download
            details: Additional error context
        """
        super().__init__(message, details)
        self.product_id = product_id
        self.download_url = download_url


class CDSEDownloadTimeoutError(CDSEDownloadError):
    """
    Raised when download operations exceed the configured timeout.

    This occurs when network conditions are poor or when downloading
    very large files over slow connections.
    """


class CDSEDownloadInterruptedError(CDSEDownloadError):
    """
    Raised when download operations are interrupted unexpectedly.

    This includes network disconnections, server-side interruptions,
    and user-initiated cancellations.
    """


class CDSEChecksumError(CDSEDownloadError):
    """
    Raised when downloaded file checksum verification fails.

    This indicates that the downloaded file is corrupted or incomplete
    and does not match the expected checksum.
    """

    def __init__(
        self,
        message: str,
        expected_checksum: str | None = None,
        actual_checksum: str | None = None,
        product_id: str | None = None,
        download_url: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize checksum error with checksum details.

        Args:
            message: Human-readable error message
            expected_checksum: Expected checksum value
            actual_checksum: Actual computed checksum
            product_id: ID of the product being downloaded
            download_url: URL that failed to download
            details: Additional error context
        """
        super().__init__(message, product_id, download_url, details)
        self.expected_checksum = expected_checksum
        self.actual_checksum = actual_checksum


class CDSEStorageError(CDSEDownloadError):
    """
    Raised when storage-related operations fail.

    This includes insufficient disk space, permission errors,
    and file system corruption issues.
    """


class CDSESessionError(CDSEDownloadError):
    """
    Raised when download session management fails.

    This includes session creation failures, invalid session IDs,
    and session state corruption.
    """

    def __init__(
        self,
        message: str,
        session_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize session error with session context.

        Args:
            message: Human-readable error message
            session_id: ID of the affected download session
            details: Additional error context
        """
        super().__init__(message, details=details)
        self.session_id = session_id


# Configuration exceptions
class CDSEConfigurationError(CDSEError):
    """
    Base class for configuration-related errors.

    Covers errors in configuration file parsing, missing required
    configuration parameters, and invalid configuration values.
    """


class CDSEConfigFileError(CDSEConfigurationError):
    """
    Raised when configuration file operations fail.

    This includes file not found errors, permission issues,
    and invalid file formats.
    """

    def __init__(
        self,
        message: str,
        config_file_path: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize config file error with file path context.

        Args:
            message: Human-readable error message
            config_file_path: Path to the configuration file
            details: Additional error context
        """
        super().__init__(message, details)
        self.config_file_path = config_file_path


class CDSEConfigValidationError(CDSEConfigurationError):
    """
    Raised when configuration validation fails.

    This occurs when configuration values are invalid, missing required
    parameters, or when configuration constraints are violated.
    """

    def __init__(
        self,
        message: str,
        invalid_fields: list[str] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize config validation error with field information.

        Args:
            message: Human-readable error message
            invalid_fields: List of configuration fields that failed validation
            details: Additional error context
        """
        super().__init__(message, details)
        self.invalid_fields = invalid_fields or []


# Validation exceptions
class CDSEValidationError(CDSEError):
    """
    Base class for data validation errors.

    Covers input validation failures, data format errors,
    and constraint violations.
    """


class CDSESpatialValidationError(CDSEValidationError):
    """
    Raised when spatial data validation fails.

    This includes invalid bounding boxes, unsupported coordinate systems,
    and malformed geometry data.
    """

    def __init__(
        self,
        message: str,
        invalid_geometry: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize spatial validation error with geometry context.

        Args:
            message: Human-readable error message
            invalid_geometry: The geometry data that failed validation
            details: Additional error context
        """
        super().__init__(message, details)
        self.invalid_geometry = invalid_geometry


class CDSETemporalValidationError(CDSEValidationError):
    """
    Raised when temporal data validation fails.

    This includes invalid date formats, impossible date ranges,
    and temporal constraint violations.
    """

    def __init__(
        self,
        message: str,
        invalid_temporal_range: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize temporal validation error with temporal context.

        Args:
            message: Human-readable error message
            invalid_temporal_range: The temporal range that failed validation
            details: Additional error context
        """
        super().__init__(message, details)
        self.invalid_temporal_range = invalid_temporal_range


class CDSEParameterValidationError(CDSEValidationError):
    """
    Raised when parameter validation fails.

    This includes invalid parameter values, missing required parameters,
    and parameter combination errors.
    """

    def __init__(
        self,
        message: str,
        invalid_parameters: dict[str, Any] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Initialize parameter validation error with parameter context.

        Args:
            message: Human-readable error message
            invalid_parameters: Dictionary of parameters that failed validation
            details: Additional error context
        """
        super().__init__(message, details)
        self.invalid_parameters = invalid_parameters or {}


# Cache-related exceptions
class CDSECacheError(CDSEError):
    """
    Base class for cache-related errors.

    Covers cache initialization failures, cache corruption,
    and cache storage issues.
    """


class CDSECacheStorageError(CDSECacheError):
    """
    Raised when cache storage operations fail.

    This includes disk space issues, permission errors,
    and cache directory creation failures.
    """


class CDSECacheCorruptionError(CDSECacheError):
    """
    Raised when cache data is corrupted or invalid.

    This occurs when cached data cannot be deserialized or
    when cache integrity checks fail.
    """


# Network-related exceptions
class CDSENetworkError(CDSEError):
    """
    Base class for network-related errors.

    Covers connection failures, DNS resolution issues,
    and network timeout errors.
    """


class CDSEConnectionError(CDSENetworkError):
    """
    Raised when network connections fail.

    This includes connection refused errors, DNS resolution failures,
    and network unreachable errors.
    """


class CDSETimeoutError(CDSENetworkError):
    """
    Raised when network operations exceed the configured timeout.

    This occurs when API requests or downloads take longer than
    the specified timeout period.
    """


# Export all exception classes
__all__ = [
    # API exceptions
    "CDSEAPIError",
    "CDSEAuthConfigError",
    # Authentication exceptions
    "CDSEAuthenticationError",
    "CDSECacheCorruptionError",
    # Cache exceptions
    "CDSECacheError",
    "CDSECacheStorageError",
    "CDSEChecksumError",
    "CDSECollectionError",
    "CDSEConfigFileError",
    "CDSEConfigValidationError",
    # Configuration exceptions
    "CDSEConfigurationError",
    "CDSEConnectionError",
    # Download exceptions
    "CDSEDownloadError",
    "CDSEDownloadInterruptedError",
    "CDSEDownloadTimeoutError",
    # Base exception
    "CDSEError",
    "CDSEInvalidCredentialsError",
    # Network exceptions
    "CDSENetworkError",
    "CDSEODataError",
    "CDSEParameterValidationError",
    "CDSEProductError",
    "CDSEQueryError",
    "CDSERateLimitError",
    "CDSESTACError",
    "CDSEServiceUnavailableError",
    "CDSESessionError",
    "CDSESpatialValidationError",
    "CDSEStorageError",
    "CDSETemporalValidationError",
    "CDSETimeoutError",
    "CDSETokenExpiredError",
    "CDSETokenRefreshError",
    # Validation exceptions
    "CDSEValidationError",
]
