"""Retry handling and backoff strategies for CDSE downloads.

Provides retry logic with exponential backoff and configurable retry strategies.
"""

import asyncio
from collections.abc import Callable
from typing import Any
from typing import TypeVar

import httpx
from loguru import logger

from cdse_download.config import DownloadManagerConfig
from cdse_download.exceptions import CDSEDownloadError

T = TypeVar("T")


class RetryHandler:
    """Handles retry logic with configurable backoff strategies."""

    def __init__(self, config: DownloadManagerConfig):
        """Initialize retry handler.

        Args:
            config: Download manager configuration
        """
        self.config = config

    async def execute_with_retry(
        self,
        operation: Callable[..., T],
        *args,
        **kwargs,
    ) -> T:
        """Execute an operation with retry logic.

        Args:
            operation: Async operation to execute
            *args: Positional arguments for operation
            **kwargs: Keyword arguments for operation

        Returns:
            Result of successful operation

        Raises:
            CDSEDownloadError: If all retries fail
        """
        retry_count = 0
        last_exception = None

        while retry_count <= self.config.max_retries:
            try:
                if asyncio.iscoroutinefunction(operation):
                    result = await operation(*args, **kwargs)
                else:
                    result = operation(*args, **kwargs)
                return result

            except (httpx.RequestError, httpx.HTTPStatusError, OSError) as e:
                last_exception = e
                retry_count += 1

                if retry_count > self.config.max_retries:
                    raise CDSEDownloadError(
                        f"Operation failed after {self.config.max_retries} retries: {e}",
                    ) from e

                # Wait before retry with exponential backoff
                delay = self.calculate_backoff_delay(retry_count)
                logger.warning(
                    f"Operation attempt {retry_count} failed, retrying in {delay}s: {e}",
                )
                await asyncio.sleep(delay)

        # Should not reach here, but just in case
        raise CDSEDownloadError(
            f"Operation failed after all retry attempts: {last_exception}",
        ) from last_exception

    def calculate_backoff_delay(self, retry_count: int) -> float:
        """Calculate backoff delay for retry attempt.

        Args:
            retry_count: Current retry attempt number (1-indexed)

        Returns:
            Delay in seconds
        """
        # Exponential backoff: base_delay * (2 ^ (retry_count - 1))
        return self.config.retry_delay * (2 ** (retry_count - 1))

    def should_retry(self, exception: Exception) -> bool:
        """Determine if an exception should trigger a retry.

        Args:
            exception: Exception that occurred

        Returns:
            True if should retry
        """
        # Retry on network errors, timeouts, and certain HTTP errors
        if isinstance(exception, httpx.RequestError | httpx.TimeoutException):
            return True

        if isinstance(exception, httpx.HTTPStatusError):
            # Retry on server errors (5xx) and some client errors
            status_code = exception.response.status_code
            if 500 <= status_code < 600:  # Server errors
                return True
            if status_code in (408, 429):  # Request timeout, too many requests
                return True
            if status_code == 503:  # Service unavailable
                return True

        # Retry on I/O errors
        return isinstance(exception, OSError)

    async def execute_with_custom_retry(
        self,
        operation: Callable[..., T],
        max_retries: int | None = None,
        retry_delay: float | None = None,
        retry_condition: Callable[[Exception], bool] | None = None,
        *args,
        **kwargs,
    ) -> T:
        """Execute operation with custom retry parameters.

        Args:
            operation: Async operation to execute
            max_retries: Override max retries
            retry_delay: Override base retry delay
            retry_condition: Custom retry condition function
            *args: Positional arguments for operation
            **kwargs: Keyword arguments for operation

        Returns:
            Result of successful operation

        Raises:
            CDSEDownloadError: If all retries fail
        """
        max_retries = max_retries or self.config.max_retries
        retry_delay = retry_delay or self.config.retry_delay
        retry_condition = retry_condition or self.should_retry

        retry_count = 0
        last_exception = None

        while retry_count <= max_retries:
            try:
                if asyncio.iscoroutinefunction(operation):
                    result = await operation(*args, **kwargs)
                else:
                    result = operation(*args, **kwargs)
                return result

            except Exception as e:
                last_exception = e

                # Check if we should retry this exception
                if not retry_condition(e):
                    raise CDSEDownloadError(
                        f"Operation failed (non-retryable): {e}"
                    ) from e

                retry_count += 1

                if retry_count > max_retries:
                    raise CDSEDownloadError(
                        f"Operation failed after {max_retries} retries: {e}",
                    ) from e

                # Wait before retry with exponential backoff
                delay = retry_delay * (2 ** (retry_count - 1))
                logger.warning(
                    f"Operation attempt {retry_count} failed, retrying in {delay}s: {e}",
                )
                await asyncio.sleep(delay)

        # Should not reach here, but just in case
        raise CDSEDownloadError(
            f"Operation failed after all retry attempts: {last_exception}",
        ) from last_exception

    def get_retry_stats(self) -> dict[str, Any]:
        """Get retry configuration statistics.

        Returns:
            Dictionary with retry configuration details
        """
        return {
            "max_retries": self.config.max_retries,
            "base_retry_delay": self.config.retry_delay,
            "backoff_strategy": "exponential",
            "max_total_delay": sum(
                self.calculate_backoff_delay(i)
                for i in range(1, self.config.max_retries + 1)
            ),
        }
