"""
HTTP caching module for CLMS query operations.

This module provides a cached HTTP client that caches GET/POST requests and
HEAD responses for content headers. WMS/WMTS/WFS calls are excluded from caching.
"""

import hashlib
import json
import httpx
from typing import Any
from pathlib import Path
from loguru import logger
import diskcache as dc


class CachedHttpClient:
    """HTTP client with disk-based caching that excludes streaming service calls."""

    def __init__(
        self,
        cache_dir: Path | None = None,
        cache_lifetime: int = 86400,  # 1 day in seconds
        timeout: float = 30.0,
    ):
        """
        Initialize cached HTTP client.

        Args:
            cache_dir: Directory for cache storage (defaults to ~/.cache/clms-download/http)
            cache_lifetime: Cache lifetime in seconds (default: 1 day)
            timeout: HTTP request timeout
        """
        self.timeout = timeout
        self.cache_lifetime = cache_lifetime

        # Set up cache directory
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "clms-download" / "http"

        cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache = dc.Cache(str(cache_dir))

        # Create the underlying HTTP client
        self.client = httpx.Client(timeout=timeout)

        logger.debug(
            f"HTTP cache initialized at {cache_dir} with {cache_lifetime}s lifetime"
        )

    def __enter__(self) -> "CachedHttpClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the HTTP client and cache."""
        self.client.close()
        self.cache.close()

    def _should_cache_url(self, url: str) -> bool:
        """
        Determine if a URL should be cached.

        Cache all HTTP calls. OWSLib capabilities are now cached at a higher level
        in CLMSStreamingDiscovery, so HTTP-level caching can be applied to all requests.

        Args:
            url: The URL to check

        Returns:
            True if URL should be cached (always True now)
        """
        # Cache all HTTP requests - OWSLib capabilities are cached at application level
        return True

    def _make_cache_key(self, method: str, url: str, **kwargs: Any) -> str:
        """
        Create a cache key for the request.

        Args:
            method: HTTP method
            url: Request URL
            **kwargs: Additional request parameters

        Returns:
            Cache key string
        """
        # Include method, URL, headers, and params in cache key
        key_data = {
            "method": method.upper(),
            "url": url,
            "headers": kwargs.get("headers", {}),
            "params": kwargs.get("params", {}),
        }

        # For POST requests, include the body data
        if method.upper() == "POST":
            data = kwargs.get("data")
            json_data = kwargs.get("json")
            if data:
                key_data["data"] = data
            if json_data:
                key_data["json"] = json_data

        # Create hash of the key data
        key_str = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()

    def _cache_response(self, cache_key: str, response: httpx.Response) -> None:
        """
        Cache a response.

        Args:
            cache_key: Cache key
            response: HTTP response to cache
        """
        cached_data = {
            "status_code": response.status_code,
            "headers": dict(response.headers),
            "content": response.content,
            "url": str(response.url),
        }

        try:
            self.cache.set(cache_key, cached_data, expire=self.cache_lifetime)
            logger.debug(f"Cached response for key: {cache_key[:16]}...")
        except Exception as e:
            logger.debug(f"Failed to cache response: {e}")

    def _get_cached_response(self, cache_key: str) -> httpx.Response | None:
        """
        Get a cached response.

        Args:
            cache_key: Cache key

        Returns:
            Cached response or None if not found/expired
        """
        try:
            cached_data = self.cache.get(cache_key)
            if cached_data is None:
                return None

            # Create a mock response from cached data
            response = httpx.Response(
                status_code=cached_data["status_code"],
                headers=cached_data["headers"],
                content=cached_data["content"],
                request=httpx.Request("GET", cached_data["url"]),  # Dummy request
            )

            logger.debug(f"Retrieved cached response for key: {cache_key[:16]}...")
            return response

        except Exception as e:
            logger.debug(f"Failed to retrieve cached response: {e}")
            return None

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """
        Make an HTTP request with caching.

        Args:
            method: HTTP method
            url: Request URL
            **kwargs: Additional request parameters

        Returns:
            HTTP response
        """
        # Check if this URL should be cached
        if not self._should_cache_url(url):
            # Make request without caching
            logger.debug(f"Making uncached {method} request to {url}")
            return self.client.request(method, url, **kwargs)

        # Only cache GET and HEAD requests, and POST for API calls
        cacheable_methods = ["GET", "HEAD", "POST"]
        if method.upper() not in cacheable_methods:
            logger.debug(f"Method {method} not cacheable, making direct request")
            return self.client.request(method, url, **kwargs)

        # Create cache key
        cache_key = self._make_cache_key(method, url, **kwargs)

        # Try to get from cache first
        cached_response = self._get_cached_response(cache_key)
        if cached_response:
            return cached_response

        # Make the actual request
        logger.debug(f"Making cached {method} request to {url}")
        response = self.client.request(method, url, **kwargs)

        # Cache successful responses
        if response.status_code < 400:
            self._cache_response(cache_key, response)

        return response

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        """Make a GET request."""
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        """Make a POST request."""
        return self.request("POST", url, **kwargs)

    def head(self, url: str, **kwargs: Any) -> httpx.Response:
        """Make a HEAD request."""
        return self.request("HEAD", url, **kwargs)

    def put(self, url: str, **kwargs: Any) -> httpx.Response:
        """Make a PUT request (not cached)."""
        return self.client.request("PUT", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> httpx.Response:
        """Make a DELETE request (not cached)."""
        return self.client.request("DELETE", url, **kwargs)

    def patch(self, url: str, **kwargs: Any) -> httpx.Response:
        """Make a PATCH request (not cached)."""
        return self.client.request("PATCH", url, **kwargs)

    def clear_cache(self) -> None:
        """Clear all cached data."""
        try:
            self.cache.clear()
            logger.info("HTTP cache cleared")
        except Exception as e:
            logger.error(f"Failed to clear HTTP cache: {e}")

    def get_cache_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        try:
            stats = {
                "size": len(self.cache),
                "cache_dir": str(self.cache.directory),
                "volume": self.cache.volume(),
            }
            return stats
        except Exception as e:
            logger.error(f"Failed to get cache stats: {e}")
            return {"error": str(e)}
