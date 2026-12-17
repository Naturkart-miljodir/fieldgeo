"""Base HTTP client for CDSE API requests.

This module provides a shared base HTTP client with common functionality
for authentication, retry logic, error handling, and caching support.
It serves as the foundation for specialized clients (STAC, OData, Download).
"""

import asyncio
import json
from typing import Any

import httpx
from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.cache import CacheManager
from cdse_download.exceptions import CDSEAuthenticationError
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSERateLimitError
from cdse_download.exceptions import CDSEServiceUnavailableError


class BaseHTTPClient:
    """Base HTTP client for CDSE API requests with authentication and retry logic."""

    def __init__(
        self,
        auth: CDSEAuth | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        cache_manager: CacheManager | None = None,
        user_agent: str = "cdse-download/0.1.0",
    ):
        """Initialize base HTTP client.

        Args:
            auth: CDSEAuth instance for authentication
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            backoff_factor: Backoff factor for retry delays
            cache_manager: Cache manager instance
            user_agent: User agent string for requests
        """
        self.auth = auth or CDSEAuth()
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.cache_manager = cache_manager
        self.user_agent = user_agent

    async def _get_base_headers(self) -> dict[str, str]:
        """Get base headers for all requests with automatic authentication.

        Returns:
            Dictionary of base headers
        """
        headers = {
            "Accept": "application/json",
            "User-Agent": self.user_agent,
        }

        # Add authentication headers with automatic refresh/reauthentication
        try:
            headers.update(await self.auth.get_auth_headers_with_refresh())
        except CDSEAuthenticationError:
            logger.warning("Authentication failed, proceeding without auth headers")

        return headers

    async def make_request(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        retry_count: int = 0,
        error_class: type[CDSEError] = CDSEError,
        auth_retry_count: int = 0,
    ) -> httpx.Response:
        """Make HTTP request with authentication and retry logic.

        Args:
            method: HTTP method (GET, POST, etc.)
            url: Request URL
            params: Query parameters
            json_data: JSON request body
            headers: Additional request headers
            retry_count: Current retry attempt for network errors
            error_class: Exception class to raise on errors
            auth_retry_count: Current retry attempt for auth errors

        Returns:
            HTTP response object

        Raises:
            CDSEError: If request fails after all retries
        """
        # Prepare headers with automatic authentication
        request_headers = await self._get_base_headers()

        # Add content type for JSON requests
        if json_data:
            request_headers["Content-Type"] = "application/json"

        # Add additional headers
        if headers:
            request_headers.update(headers)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                logger.debug(f"Making {method} request to {url}")
                response = await client.request(
                    method=method,
                    url=url,
                    params=params,
                    json=json_data,
                    headers=request_headers,
                )

                # Handle rate limiting
                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", 60))
                    raise CDSERateLimitError(
                        f"Rate limit exceeded, retry after {retry_after} seconds",
                        retry_after=retry_after,
                        status_code=response.status_code,
                        response_content=response.text,
                    )

                # Handle service unavailable
                if response.status_code == 503:
                    raise CDSEServiceUnavailableError(
                        "CDSE service is temporarily unavailable",
                        status_code=response.status_code,
                        response_content=response.text,
                    )

                # Handle authentication errors with automatic retry
                if response.status_code in [401, 403]:
                    if auth_retry_count == 0:  # Only retry once for auth errors
                        logger.warning(
                            f"Authentication failed (HTTP {response.status_code}), attempting reauthentication"
                        )
                        try:
                            # Force reauthentication by clearing token and retrying
                            if hasattr(self.auth, '_token_info'):
                                self.auth._token_info = None  # Force reauthentication

                            # Get fresh auth headers (will trigger reauthentication)
                            fresh_headers = await self.auth.get_auth_headers_with_refresh()
                            logger.info("Reauthentication successful, retrying request")

                            # Retry the request with fresh authentication
                            return await self.make_request(
                                method,
                                url,
                                params,
                                json_data,
                                headers,
                                retry_count,
                                error_class,
                                auth_retry_count + 1,
                            )
                        except CDSEAuthenticationError as auth_error:
                            logger.error("Reauthentication failed")
                            # Fall through to raise the original auth error
                            raise CDSEAuthenticationError(
                                f"Authentication failed after retry: {auth_error}"
                            ) from auth_error
                    else:
                        logger.error("Authentication retry already attempted, failing")

                    raise CDSEAuthenticationError(
                        f"Authentication failed (HTTP {response.status_code})"
                    )

                # Handle other client/server errors
                if response.status_code >= 400:
                    error_message = f"HTTP {response.status_code}: {response.text}"
                    raise error_class(
                        error_message,
                        status_code=response.status_code,
                        response_content=response.text,
                    )

                return response

            except httpx.RequestError as e:
                # Retry on network errors
                if retry_count < self.max_retries:
                    delay = self.backoff_factor * (2**retry_count)
                    logger.warning(
                        f"Request failed, retrying in {delay}s (attempt {retry_count + 1}/{self.max_retries}): {e}",
                    )
                    await asyncio.sleep(delay)
                    return await self.make_request(
                        method,
                        url,
                        params,
                        json_data,
                        headers,
                        retry_count + 1,
                        error_class,
                        auth_retry_count,
                    )

                raise error_class(
                    f"Network error after {self.max_retries} retries: {e}",
                ) from e

            except (
                CDSERateLimitError,
                CDSEServiceUnavailableError,
                CDSEAuthenticationError,
            ):
                # Don't retry these errors
                raise

            except Exception as e:
                # Retry on other errors
                if retry_count < self.max_retries:
                    delay = self.backoff_factor * (2**retry_count)
                    logger.warning(
                        f"Request failed, retrying in {delay}s (attempt {retry_count + 1}/{self.max_retries}): {e}",
                    )
                    await asyncio.sleep(delay)
                    return await self.make_request(
                        method,
                        url,
                        params,
                        json_data,
                        headers,
                        retry_count + 1,
                        error_class,
                        auth_retry_count,
                    )

                raise error_class(
                    f"Request failed after {self.max_retries} retries: {e}",
                ) from e

    async def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        cache_ttl: int | None = None,
        error_class: type[CDSEError] = CDSEError,
    ) -> dict[str, Any]:
        """Get JSON response with caching support.

        Args:
            url: Endpoint URL
            params: Query parameters
            headers: Additional request headers
            cache_ttl: Custom cache TTL (overrides default)
            error_class: Exception class to raise on errors

        Returns:
            JSON response data

        Raises:
            CDSEError: If request fails or response is invalid
        """
        # Check cache first
        if self.cache_manager is not None:
            cached_data = self.cache_manager.get(
                "GET", url, params=params, headers=headers
            )
            if cached_data is not None:
                logger.debug(f"Cache hit for request: {url}")
                return cached_data

        # Make the request
        response = await self.make_request(
            "GET", url, params=params, headers=headers, error_class=error_class
        )

        try:
            json_data = response.json()

            # Cache the response
            if self.cache_manager is not None:
                response_headers = dict(response.headers)
                self.cache_manager.put(
                    method="GET",
                    url=url,
                    response_data=json_data,
                    status_code=response.status_code,
                    response_headers=response_headers,
                    params=params,
                    request_headers=headers,
                    ttl=cache_ttl,
                )
                logger.debug(f"Cached response: {url}")

            return json_data

        except json.JSONDecodeError as e:
            raise error_class(f"Invalid JSON response: {e}") from e

    async def post_json(
        self,
        url: str,
        json_data: dict[str, Any],
        headers: dict[str, str] | None = None,
        cache_ttl: int | None = None,
        error_class: type[CDSEError] = CDSEError,
    ) -> dict[str, Any]:
        """Post JSON data with caching support.

        Args:
            url: Endpoint URL
            json_data: JSON request body
            headers: Additional request headers
            cache_ttl: Custom cache TTL (overrides default)
            error_class: Exception class to raise on errors

        Returns:
            JSON response data

        Raises:
            CDSEError: If request fails or response is invalid
        """
        # Check cache first
        if self.cache_manager is not None:
            cached_data = self.cache_manager.get(
                "POST", url, json_data=json_data, headers=headers
            )
            if cached_data is not None:
                logger.debug(f"Cache hit for POST request: {url}")
                return cached_data

        # Make the request
        response = await self.make_request(
            "POST",
            url,
            json_data=json_data,
            headers=headers,
            error_class=error_class,
        )

        try:
            response_data = response.json()

            # Cache the response
            if self.cache_manager is not None:
                response_headers = dict(response.headers)
                self.cache_manager.put(
                    method="POST",
                    url=url,
                    response_data=response_data,
                    status_code=response.status_code,
                    response_headers=response_headers,
                    json_data=json_data,
                    request_headers=headers,
                    ttl=cache_ttl,
                )
                logger.debug(f"Cached POST response: {url}")

            return response_data

        except json.JSONDecodeError as e:
            raise error_class(f"Invalid JSON response: {e}") from e
