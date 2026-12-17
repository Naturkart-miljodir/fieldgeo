"""Download management for CDSE products.

This package provides comprehensive download management capabilities for CDSE products,
including session management, progress tracking, concurrent downloads, and resume functionality.
"""

from .auth_handler import DownloadAuthHandler
from .downloader import Downloader
from .file_utils import FileHandler
from .http_client import CDSEHTTPClient
from .manager import DownloadManager
from .progress import ProgressTracker
from .retry_handler import RetryHandler
from .session import DownloadSession
from .session_manager import DownloadSessionManager

__all__ = [
    "CDSEHTTPClient",
    "DownloadAuthHandler",
    "DownloadManager",
    "DownloadSession",
    "DownloadSessionManager",
    "Downloader",
    "FileHandler",
    "ProgressTracker",
    "RetryHandler",
]
