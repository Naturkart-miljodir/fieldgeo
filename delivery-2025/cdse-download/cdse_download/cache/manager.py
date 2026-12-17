"""Main cache manager for coordinating disk storage and cache policies."""

from datetime import datetime
import threading
import time
from typing import Any

from loguru import logger

from cdse_download.config import CacheConfig

from .storage import DiskCacheStorage
from .utils import cache_key_for_request
from .utils import extract_cache_category
from .utils import get_response_ttl
from .utils import should_cache_response


class CacheManager:
    """Central cache manager for CDSE API responses.

    Manages disk-based caching of API query responses with automatic
    cleanup, TTL handling, and category-based organization.
    """

    def __init__(self, config: CacheConfig | None = None):
        """Initialize cache manager.

        Args:
            config: Cache configuration
        """
        self.config = config or CacheConfig()

        # Initialize storage backend
        self.storage = DiskCacheStorage(
            cache_dir=self.config.cache_dir,
            max_size=self.config.max_size,
            enable_compression=True,
        )

        # Thread safety
        self._lock = threading.RLock()

        # Cleanup tracking
        self._last_cleanup = time.time()
        self._cleanup_interval = self.config.cleanup_interval

        # Statistics
        self._stats = {
            "hits": 0,
            "misses": 0,
            "puts": 0,
            "deletes": 0,
            "errors": 0,
        }

        logger.info(f"Cache manager initialized: {self.config.cache_dir}")

    def get(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any | None:
        """Get cached response for request.

        Args:
            method: HTTP method
            url: Request URL
            params: Query parameters
            json_data: JSON request body
            headers: Request headers

        Returns:
            Cached response data or None if not found
        """
        if not self.config.enabled:
            return None

        with self._lock:
            try:
                # Generate cache key
                cache_key = cache_key_for_request(
                    method, url, params, json_data, headers
                )

                # Determine category
                category = extract_cache_category(url)

                # Get from storage
                entry = self.storage.get(cache_key, category)

                if entry is not None:
                    self._stats["hits"] += 1
                    logger.debug(f"Cache hit: {method} {url}")
                    return entry.data
                self._stats["misses"] += 1
                logger.debug(f"Cache miss: {method} {url}")
                return None

            except Exception as e:
                self._stats["errors"] += 1
                logger.warning(f"Cache get error: {e}")
                return None
            finally:
                # Periodic cleanup
                self._maybe_cleanup()

    def put(
        self,
        method: str,
        url: str,
        response_data: Any,
        status_code: int = 200,
        response_headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | None = None,
        request_headers: dict[str, str] | None = None,
        ttl: int | None = None,
    ) -> bool:
        """Cache response for request.

        Args:
            method: HTTP method
            url: Request URL
            response_data: Response data to cache
            status_code: HTTP status code
            response_headers: Response headers
            params: Query parameters
            json_data: JSON request body
            request_headers: Request headers
            ttl: Custom TTL (overrides automatic detection)

        Returns:
            True if cached successfully
        """
        if not self.config.enabled:
            return False

        with self._lock:
            try:
                # Check if response should be cached
                content_length = None
                if response_headers:
                    from contextlib import suppress

                    with suppress(ValueError, TypeError):
                        content_length = int(response_headers.get("content-length", 0))

                if not should_cache_response(
                    status_code, response_headers, content_length
                ):
                    logger.debug(
                        f"Response not cacheable: {method} {url} (status: {status_code})"
                    )
                    return False

                # Generate cache key
                cache_key = cache_key_for_request(
                    method, url, params, json_data, request_headers
                )

                # Determine category and TTL
                category = extract_cache_category(url)
                if ttl is None:
                    ttl = get_response_ttl(
                        response_headers,
                        self._get_default_ttl(category),
                        category,
                    )

                # Store in cache
                success = self.storage.put(
                    cache_key,
                    response_data,
                    category,
                    ttl,
                    response_headers.get("content-type", "application/json")
                    if response_headers
                    else "application/json",
                )

                if success:
                    self._stats["puts"] += 1
                    logger.debug(f"Cached response: {method} {url} (ttl: {ttl}s)")

                return success

            except Exception as e:
                self._stats["errors"] += 1
                logger.warning(f"Cache put error: {e}")
                return False

    def delete(
        self,
        method: str,
        url: str,
        params: dict[str, Any] | None = None,
        json_data: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> bool:
        """Delete cached response.

        Args:
            method: HTTP method
            url: Request URL
            params: Query parameters
            json_data: JSON request body
            headers: Request headers

        Returns:
            True if deleted successfully
        """
        if not self.config.enabled:
            return False

        with self._lock:
            try:
                cache_key = cache_key_for_request(
                    method, url, params, json_data, headers
                )
                category = extract_cache_category(url)

                success = self.storage.delete(cache_key, category)
                if success:
                    self._stats["deletes"] += 1

                return success

            except Exception as e:
                self._stats["errors"] += 1
                logger.warning(f"Cache delete error: {e}")
                return False

    def clear_category(self, category: str) -> int:
        """Clear all entries in a category.

        Args:
            category: Category to clear

        Returns:
            Number of entries deleted
        """
        if not self.config.enabled:
            return 0

        with self._lock:
            try:
                return self.storage.clear_category(category)
            except Exception as e:
                logger.warning(f"Failed to clear category {category}: {e}")
                return 0

    def clear_all(self) -> int:
        """Clear all cache entries.

        Returns:
            Number of entries deleted
        """
        if not self.config.enabled:
            return 0

        with self._lock:
            try:
                count = self.storage.clear_all()
                # Reset stats
                self._stats = dict.fromkeys(self._stats, 0)
                return count
            except Exception as e:
                logger.warning(f"Failed to clear cache: {e}")
                return 0

    def cleanup_expired(self) -> int:
        """Remove expired cache entries.

        Returns:
            Number of expired entries removed
        """
        if not self.config.enabled:
            return 0

        with self._lock:
            try:
                return self.storage.cleanup_expired()
            except Exception as e:
                logger.warning(f"Failed to cleanup expired entries: {e}")
                return 0

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        with self._lock:
            storage_stats = self.storage.get_stats()

            # Calculate hit rate
            total_requests = self._stats["hits"] + self._stats["misses"]
            hit_rate = (
                (self._stats["hits"] / total_requests * 100)
                if total_requests > 0
                else 0
            )

            return {
                "enabled": self.config.enabled,
                "hit_rate": hit_rate,
                "requests": {
                    "hits": self._stats["hits"],
                    "misses": self._stats["misses"],
                    "total": total_requests,
                },
                "operations": {
                    "puts": self._stats["puts"],
                    "deletes": self._stats["deletes"],
                    "errors": self._stats["errors"],
                },
                "storage": storage_stats,
                "config": {
                    "cache_dir": str(self.config.cache_dir),
                    "max_size": self.config.max_size,
                    "default_ttl": self.config.default_ttl,
                    "cleanup_interval": self.config.cleanup_interval,
                },
            }

    def _get_default_ttl(self, category: str) -> int:
        """Get default TTL for category.

        Args:
            category: Cache category

        Returns:
            TTL in seconds
        """
        category_ttls = {
            "collections": self.config.collection_ttl,
            "odata": self.config.product_ttl,
            "stac": self.config.product_ttl,
        }
        return category_ttls.get(category, self.config.default_ttl)

    def _maybe_cleanup(self) -> None:
        """Perform cleanup if interval has passed."""
        current_time = time.time()
        if current_time - self._last_cleanup > self._cleanup_interval:
            self._last_cleanup = current_time
            try:
                expired_count = self.cleanup_expired()
                if expired_count > 0:
                    logger.debug(f"Cleaned up {expired_count} expired cache entries")
            except Exception as e:
                logger.warning(f"Periodic cleanup failed: {e}")

    def invalidate_pattern(self, url_pattern: str) -> int:
        """Invalidate cache entries matching URL pattern.

        Args:
            url_pattern: URL pattern to match (simple substring match)

        Returns:
            Number of entries invalidated
        """
        # This is a simplified implementation
        # For a full implementation, we'd need to track URLs for each cache key
        # For now, we can clear by category

        invalidated = 0

        if "odata" in url_pattern.lower():
            invalidated += self.clear_category("odata")

        if "stac" in url_pattern.lower():
            invalidated += self.clear_category("stac")

        if "collections" in url_pattern.lower():
            invalidated += self.clear_category("collections")

        return invalidated

    def warmup_cache(self, urls: list[tuple[str, str]]) -> None:
        """Warm up cache with common requests.

        Args:
            urls: List of (method, url) tuples to warm up
        """
        # This would be implemented to pre-populate cache
        # with commonly accessed endpoints
        logger.info(f"Cache warmup requested for {len(urls)} URLs")
        # Implementation would make actual requests and cache responses

    def get_cache_size(self) -> int:
        """Get current cache size in bytes.

        Returns:
            Cache size in bytes
        """
        return self.storage.get_cache_size()

    def is_healthy(self) -> bool:
        """Check if cache is healthy and operational.

        Returns:
            True if cache is healthy
        """
        try:
            # Test basic operations
            test_key = "health_check"
            test_data = {"timestamp": datetime.now().isoformat()}

            # Try to store and retrieve
            success = self.storage.put(test_key, test_data, "general", 1)
            if not success:
                return False

            entry = self.storage.get(test_key, "general")
            if entry is None or entry.data != test_data:
                return False

            # Clean up test entry
            self.storage.delete(test_key, "general")

            return True

        except Exception as e:
            logger.warning(f"Cache health check failed: {e}")
            return False
