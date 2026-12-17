"""Download session management for CDSE downloads.

This module provides session management capabilities for tracking and managing
multiple concurrent download sessions.
"""

from typing import Any
import uuid

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.config import ConfigManager
from cdse_download.config import DownloadManagerConfig
from cdse_download.config import NetworkConfig
from cdse_download.config import StorageConfig
from cdse_download.config import get_config_manager
from cdse_download.exceptions import CDSEDownloadError
from cdse_download.models.types import DownloadInfo

from .auth_handler import DownloadAuthHandler
from .file_utils import FileHandler
from .http_client import CDSEHTTPClient
from .retry_handler import RetryHandler
from .session import DownloadSession


class DownloadSessionManager:
    """Manages download sessions for CDSE products.

    Handles session creation, tracking, and lifecycle management for
    download operations.
    """

    def __init__(
        self,
        auth: CDSEAuth,
        config_manager: ConfigManager | None = None,
        storage_config: StorageConfig | None = None,
        download_config: DownloadManagerConfig | None = None,
        network_config: NetworkConfig | None = None,
    ):
        """Initialize download session manager.

        Args:
            auth: CDSE authentication handler
            config_manager: Configuration manager (optional, will create if None)
            storage_config: Storage configuration (optional)
            download_config: Download manager configuration (optional)
            network_config: Network configuration (optional)
        """
        self.auth = auth

        # Configuration management
        self._config_manager = config_manager or get_config_manager()
        self._storage_config = (
            storage_config or self._config_manager.get_storage_config()
        )
        self._download_config = (
            download_config or self._config_manager.get_download_manager_config()
        )
        self._network_config = (
            network_config or self._config_manager.get_network_config()
        )

        # Initialize components
        self._auth_handler = DownloadAuthHandler(self.auth)
        self._file_handler = FileHandler(self._storage_config)
        self._http_client = CDSEHTTPClient(
            self.auth, self._download_config, self._network_config
        )
        self._retry_handler = RetryHandler(
            max_retries=self._download_config.max_retries,
            retry_delay=self._download_config.retry_delay,
            backoff_factor=self._download_config.retry_backoff_factor,
        )

        # Active sessions
        self._sessions: dict[str, DownloadSession] = {}

        logger.info("Download session manager initialized")

    @property
    def storage_config(self) -> StorageConfig:
        """Get current storage configuration."""
        return self._storage_config

    @storage_config.setter
    def storage_config(self, value: StorageConfig) -> None:
        """Set storage configuration."""
        self._storage_config = value

    @property
    def download_config(self) -> DownloadManagerConfig:
        """Get current download configuration."""
        return self._download_config

    @property
    def network_config(self) -> NetworkConfig:
        """Get current network configuration."""
        return self._network_config

    # Configuration shortcuts
    @property
    def max_concurrent(self) -> int:
        """Maximum number of concurrent downloads."""
        return self._download_config.max_concurrent_downloads

    @property
    def chunk_size(self) -> int:
        """Download chunk size in bytes."""
        return self._download_config.chunk_size

    @property
    def timeout(self) -> float:
        """Download timeout in seconds."""
        return self._network_config.timeout

    @property
    def max_retries(self) -> int:
        """Maximum number of retry attempts."""
        return self._download_config.max_retries

    @property
    def retry_delay(self) -> float:
        """Base retry delay in seconds."""
        return self._download_config.retry_delay

    @property
    def verify_ssl(self) -> bool:
        """Whether to verify SSL certificates."""
        return self._network_config.verify_ssl

    def update_config(self, config_manager: ConfigManager | None = None) -> None:
        """Update configuration from manager.

        Args:
            config_manager: Optional config manager to use for updates
        """
        if config_manager:
            self._config_manager = config_manager

        self._storage_config = self._config_manager.get_storage_config()
        self._download_config = self._config_manager.get_download_manager_config()
        self._network_config = self._config_manager.get_network_config()

        # Update component configurations
        self._file_handler = FileHandler(self._storage_config)
        self._http_client = CDSEHTTPClient(
            self.auth, self._download_config, self._network_config
        )
        self._retry_handler = RetryHandler(
            max_retries=self._download_config.max_retries,
            retry_delay=self._download_config.retry_delay,
            backoff_factor=self._download_config.retry_backoff_factor,
        )

        logger.info("Download session manager configuration updated")

    def create_session(
        self,
        products: list[DownloadInfo],
        session_id: str | None = None,
        session_name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DownloadSession:
        """Create a new download session.

        Args:
            products: List of products to download
            session_id: Optional custom session ID (auto-generated if None)
            session_name: Optional session name
            metadata: Optional session metadata

        Returns:
            Created download session

        Raises:
            CDSEDownloadError: If session creation fails
        """
        if session_id is None:
            session_id = str(uuid.uuid4())

        if session_id in self._sessions:
            raise CDSEDownloadError(f"Session {session_id} already exists")

        try:
            session = DownloadSession(
                session_id=session_id,
                session_name=session_name or f"Download Session {session_id[:8]}",
                products=products,
                auth_handler=self._auth_handler,
                file_handler=self._file_handler,
                http_client=self._http_client,
                retry_handler=self._retry_handler,
                metadata=metadata or {},
            )

            self._sessions[session_id] = session
            logger.info(f"Created download session: {session_id}")
            return session

        except Exception as e:
            logger.error(f"Failed to create download session: {e}")
            raise CDSEDownloadError(f"Session creation failed: {e}") from e

    def get_session(self, session_id: str) -> DownloadSession | None:
        """Get an existing download session.

        Args:
            session_id: Session identifier

        Returns:
            Download session if found, None otherwise
        """
        return self._sessions.get(session_id)

    def list_sessions(self) -> list[str]:
        """List all active session IDs.

        Returns:
            List of session identifiers
        """
        return list(self._sessions.keys())

    def remove_session(self, session_id: str) -> bool:
        """Remove a download session.

        Args:
            session_id: Session identifier

        Returns:
            True if session was removed, False if not found
        """
        if session_id in self._sessions:
            self._sessions.pop(session_id)
            logger.info(f"Removed download session: {session_id}")
            return True
        return False

    def get_session_info(self, session_id: str) -> dict[str, Any] | None:
        """Get information about a download session.

        Args:
            session_id: Session identifier

        Returns:
            Session information dictionary or None if not found
        """
        session = self.get_session(session_id)
        if session is None:
            return None

        return {
            "session_id": session.session_id,
            "session_name": session.session_name,
            "created_at": session.created_at.isoformat(),
            "status": session.status.value,
            "total_products": len(session.products),
            "completed_products": session.get_completed_count(),
            "failed_products": session.get_failed_count(),
            "progress": session.get_progress(),
            "metadata": session.metadata,
        }

    def cleanup_completed_sessions(self) -> int:
        """Remove all completed sessions.

        Returns:
            Number of sessions removed
        """
        completed_sessions = [
            session_id
            for session_id, session in self._sessions.items()
            if session.is_completed()
        ]

        for session_id in completed_sessions:
            self.remove_session(session_id)

        logger.info(f"Cleaned up {len(completed_sessions)} completed sessions")
        return len(completed_sessions)

    def cleanup_failed_sessions(self) -> int:
        """Remove all failed sessions.

        Returns:
            Number of sessions removed
        """
        failed_sessions = [
            session_id
            for session_id, session in self._sessions.items()
            if session.is_failed()
        ]

        for session_id in failed_sessions:
            self.remove_session(session_id)

        logger.info(f"Cleaned up {len(failed_sessions)} failed sessions")
        return len(failed_sessions)

    def get_all_sessions_info(self) -> list[dict[str, Any]]:
        """Get information about all active sessions.

        Returns:
            List of session information dictionaries
        """
        return [
            self.get_session_info(session_id) for session_id in self.list_sessions()
        ]

    def close(self) -> None:
        """Close the session manager and clean up resources."""
        logger.info("Closing download session manager")

        # Cancel any running sessions
        for session in self._sessions.values():
            if session.is_running():
                logger.warning(f"Cancelling running session: {session.session_id}")
                # Note: Actual cancellation would need to be implemented in DownloadSession

        self._sessions.clear()
        logger.info("Download session manager closed")
