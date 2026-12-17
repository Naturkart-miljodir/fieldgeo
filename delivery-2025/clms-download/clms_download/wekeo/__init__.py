"""
WEKEO module for CLMS download.

This module provides a clean, modular interface for working with WEKEO datasets,
including authentication, client operations, and downloading functionality.
"""

from .auth import WEKEOAuth
from .client import WEKEOClient
from .downloader import WEKEODownloader
from .utils import process_wekeo_query, estimate_dataset_size
from .types import (
    WEKEORequestStatus,
    WEKEOQuery,
    WEKEOChoices,
    WEKEODownloadRequest,
    WEKEOSearchResult,
    WEKEOJobStatus,
)

__all__ = [
    "WEKEOAuth",
    "WEKEOClient",
    "WEKEODownloader",
    "process_wekeo_query",
    "estimate_dataset_size",
    "WEKEORequestStatus",
    "WEKEOQuery",
    "WEKEOChoices",
    "WEKEODownloadRequest",
    "WEKEOSearchResult",
    "WEKEOJobStatus",
]
