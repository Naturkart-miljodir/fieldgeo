"""Disk-based caching system for CDSE API queries.

This module provides a comprehensive disk-based caching system specifically
designed for caching API query responses from OData and STAC endpoints.
It does NOT cache actual data downloads, only metadata and query results.
"""

from .manager import CacheManager
from .storage import DiskCacheStorage
from .utils import cache_key_for_request
from .utils import clean_cache_key

__all__ = [
    "CacheManager",
    "DiskCacheStorage",
    "cache_key_for_request",
    "clean_cache_key",
]
