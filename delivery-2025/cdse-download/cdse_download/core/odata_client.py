"""HTTP client functionality for OData requests.

This module provides specialized HTTP client functionality for OData API requests,
extending the base HTTP client with OData-specific functionality.
"""

import json
from typing import Any

import httpx
from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.cache import CacheManager
from cdse_download.exceptions import CDSEODataError

from .base_http_client import BaseHTTPClient


class ODataHTTPClient(BaseHTTPClient):
    """HTTP client for OData API requests with authentication and retry logic."""

    def __init__(
        self,
        auth: CDSEAuth,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        cache_manager: CacheManager | None = None,
    ):
        """Initialize HTTP client.

        Args:
            auth: CDSEAuth instance for authentication
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            backoff_factor: Backoff factor for retry delays
            cache_manager: Cache manager instance
        """
        super().__init__(
            auth=auth,
            timeout=timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            cache_manager=cache_manager,
            user_agent="cdse-download/0.1.0",
        )

    async def make_request(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        retry_count: int = 0,
        error_class: type = None,
        auth_retry_count: int = 0,
    ) -> httpx.Response:
        """Make HTTP request with authentication and retry logic.

        Args:
            method: HTTP method (GET, POST, etc.)
            url: Request URL
            params: Query parameters
            json_data: JSON request body
            headers: Request headers
            retry_count: Current retry attempt for network errors
            error_class: Exception class to raise on errors
            auth_retry_count: Current retry attempt for auth errors

        Returns:
            HTTP response object

        Raises:
            CDSEODataError: If request fails after all retries
        """
        # Use the base class method with OData-specific error handling
        if error_class is None:
            error_class = CDSEODataError

        return await super().make_request(
            method=method,
            url=url,
            params=params,
            json_data=json_data,
            headers=headers,
            retry_count=retry_count,
            error_class=error_class,
            auth_retry_count=auth_retry_count,
        )

    async def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        cache_ttl: int | None = None,
    ) -> dict[str, Any]:
        """Get JSON response from OData endpoint with caching support.

        Args:
            url: Endpoint URL
            params: Query parameters
            cache_ttl: Custom cache TTL (overrides default)

        Returns:
            JSON response data

        Raises:
            CDSEODataError: If request fails or response is invalid
        """
        # Check cache first
        if self.cache_manager is not None:
            cached_data = self.cache_manager.get("GET", url, params=params)
            if cached_data is not None:
                logger.debug(f"Cache hit for OData request: {url}")
                return cached_data

        # Make the request
        response = await self.make_request("GET", url, params=params)

        try:
            json_data = response.json()

            # Cache the response
            if self.cache_manager is not None:
                headers = dict(response.headers)
                self.cache_manager.put(
                    method="GET",
                    url=url,
                    response_data=json_data,
                    status_code=response.status_code,
                    response_headers=headers,
                    params=params,
                    ttl=cache_ttl,
                )
                logger.debug(f"Cached OData response: {url}")

            return json_data

        except json.JSONDecodeError as e:
            raise CDSEODataError(f"Invalid JSON response: {e}") from e
