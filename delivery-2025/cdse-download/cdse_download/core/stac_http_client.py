"""HTTP client for STAC API requests.

This module provides a specialized HTTP client for STAC API requests,
extending the base HTTP client with STAC-specific functionality.
"""

from typing import Any

from cdse_download.auth import CDSEAuth
from cdse_download.cache import CacheManager
from cdse_download.config import CacheConfig
from cdse_download.exceptions import CDSESTACError

from .base_http_client import BaseHTTPClient


class STACHTTPClient(BaseHTTPClient):
    """HTTP client for STAC API requests with authentication and caching."""

    def __init__(
        self,
        auth: CDSEAuth | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        cache_config: CacheConfig | None = None,
        enable_cache: bool = True,
    ):
        """Initialize STAC HTTP client.

        Args:
            auth: CDSEAuth instance for authentication
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            backoff_factor: Backoff factor for retry delays
            cache_config: Cache configuration
            enable_cache: Whether to enable caching
        """
        # Initialize cache manager
        cache_manager = None
        if enable_cache:
            cache_manager = CacheManager(cache_config)

        # Initialize base client
        super().__init__(
            auth=auth,
            timeout=timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
            cache_manager=cache_manager,
            user_agent="cdse-download/0.1.0",
        )

    async def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        cache_ttl: int | None = None,
    ) -> dict[str, Any]:
        """Get JSON response from STAC endpoint with caching support.

        Args:
            url: Endpoint URL
            params: Query parameters
            headers: Request headers
            cache_ttl: Custom cache TTL (overrides default)

        Returns:
            JSON response data

        Raises:
            CDSESTACError: If request fails or response is invalid
        """
        return await super().get_json(
            url=url,
            params=params,
            headers=headers,
            cache_ttl=cache_ttl,
            error_class=CDSESTACError,
        )

    async def post_json(
        self,
        url: str,
        json_data: dict[str, Any],
        headers: dict[str, str] | None = None,
        cache_ttl: int | None = None,
    ) -> dict[str, Any]:
        """Post JSON data to STAC endpoint with caching support.

        Args:
            url: Endpoint URL
            json_data: JSON request body
            headers: Request headers
            cache_ttl: Custom cache TTL (overrides default)

        Returns:
            JSON response data

        Raises:
            CDSESTACError: If request fails or response is invalid
        """
        return await super().post_json(
            url=url,
            json_data=json_data,
            headers=headers,
            cache_ttl=cache_ttl,
            error_class=CDSESTACError,
        )

    # STAC-specific cache management methods
    def invalidate_cache_for_url(self, url: str) -> bool:
        """Invalidate cache for specific STAC URL pattern.

        Args:
            url: URL pattern to invalidate

        Returns:
            True if invalidated successfully
        """
        if self.cache_manager is None:
            return False

        # For STAC URLs, clear appropriate categories
        if "/stac/" in url.lower():
            if "/collections" in url.lower():
                return self.cache_manager.clear_category("collections") > 0
            return self.cache_manager.clear_category("stac") > 0

        return False
