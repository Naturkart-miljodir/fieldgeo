"""Main download manager for CDSE products.

Provides high-level download management capabilities including concurrent downloads,
resume functionality, checksum verification, and integration with authentication.
Now integrated with the centralized configuration management system.
"""

import asyncio
from collections.abc import Callable
from datetime import datetime
import json
from pathlib import Path
import uuid

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.config import ConfigManager
from cdse_download.config import DownloadManagerConfig
from cdse_download.config import NetworkConfig
from cdse_download.config import StorageConfig
from cdse_download.config import get_config_manager
from cdse_download.exceptions import CDSEDownloadError
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import DownloadError
from cdse_download.models.types import DownloadInfo
from cdse_download.models.types import DownloadStats

from .auth_handler import DownloadAuthHandler
from .file_utils import FileHandler
from .http_client import CDSEHTTPClient
from .progress import ProgressTracker
from .retry_handler import RetryHandler
from .session import DownloadSession


class DownloadManager:
    """Main download manager for CDSE products.

    Handles product downloads with support for concurrent downloads, resume capability,
    checksum verification, and progress tracking. Now integrated with centralized
    configuration management.
    """

    def __init__(
        self,
        auth: CDSEAuth,
        config_manager: ConfigManager | None = None,
        storage_config: StorageConfig | None = None,
        download_config: DownloadManagerConfig | None = None,
        network_config: NetworkConfig | None = None,
        # Legacy parameters for backward compatibility
        max_concurrent: int | None = None,
        chunk_size: int | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        retry_delay: float | None = None,
        verify_ssl: bool | None = None,
    ):
        """Initialize download manager.

        Args:
            auth: CDSE authentication handler
            config_manager: Configuration manager instance (optional)
            storage_config: Storage configuration (optional)
            download_config: Download manager configuration (optional)
            network_config: Network configuration (optional)

            # Legacy parameters (deprecated, use config instead)
            max_concurrent: Maximum concurrent downloads
            chunk_size: Download chunk size in bytes
            timeout: Request timeout in seconds
            max_retries: Maximum retry attempts for failed downloads
            retry_delay: Base delay between retries in seconds
            verify_ssl: Whether to verify SSL certificates
        """
        self.auth = auth

        # Initialize configuration management
        if config_manager is not None:
            self._config_manager = config_manager
        else:
            self._config_manager = get_config_manager()

        # Ensure configuration is loaded
        try:
            self._config = self._config_manager.get()
        except RuntimeError:
            # Configuration not loaded yet
            self._config = self._config_manager.load()

        # Get configurations with override support
        self._storage_config = storage_config or self._config.storage
        self._download_config = download_config or self._config.download_manager
        self._network_config = network_config or self._config.network

        # Apply legacy parameter overrides if provided
        if max_concurrent is not None:
            self._download_config.max_concurrent = max_concurrent
        if chunk_size is not None:
            self._download_config.chunk_size = chunk_size
        if timeout is not None:
            self._download_config.timeout = timeout
        if max_retries is not None:
            self._download_config.max_retries = max_retries
        if retry_delay is not None:
            self._download_config.retry_delay = retry_delay
        if verify_ssl is not None:
            self._network_config.verify_ssl = verify_ssl

        # Internal state
        self._semaphore = asyncio.Semaphore(self._download_config.max_concurrent)
        self._download_sessions: dict[str, DownloadSession] = {}

        # Progress tracking
        self.progress_tracker = ProgressTracker()

        # Initialize modular components
        self.auth_handler = DownloadAuthHandler(self.auth)
        self.file_handler = FileHandler(self._storage_config, self._download_config)
        self.http_client = CDSEHTTPClient(
            self.auth, self._download_config, self._network_config
        )
        self.retry_handler = RetryHandler(self._download_config)

        # Ensure storage directory exists
        Path(self._storage_config.base_path).mkdir(parents=True, exist_ok=True)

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
        """Get current download manager configuration."""
        return self._download_config

    @property
    def network_config(self) -> NetworkConfig:
        """Get current network configuration."""
        return self._network_config

    # Legacy properties for backward compatibility
    @property
    def max_concurrent(self) -> int:
        """Maximum concurrent downloads (legacy property)."""
        return self._download_config.max_concurrent

    @property
    def chunk_size(self) -> int:
        """Download chunk size (legacy property)."""
        return self._download_config.chunk_size

    @property
    def timeout(self) -> float:
        """Request timeout (legacy property)."""
        return self._download_config.timeout

    @property
    def max_retries(self) -> int:
        """Maximum retry attempts (legacy property)."""
        return self._download_config.max_retries

    @property
    def retry_delay(self) -> float:
        """Base retry delay (legacy property)."""
        return self._download_config.retry_delay

    @property
    def verify_ssl(self) -> bool:
        """SSL verification setting (legacy property)."""
        return self._network_config.verify_ssl

    def update_config(self, config_manager: ConfigManager | None = None) -> None:
        """Update configuration.

        Args:
            config_manager: New configuration manager (optional)
        """
        if config_manager is not None:
            self._config_manager = config_manager

        # Reload configuration
        self._config = self._config_manager.get()
        self._storage_config = self._config.storage
        self._download_config = self._config.download_manager
        self._network_config = self._config.network

        # Update semaphore for new concurrent limit
        self._semaphore = asyncio.Semaphore(self._download_config.max_concurrent)

        # Update modular components
        self.file_handler = FileHandler(self._storage_config, self._download_config)
        self.http_client = CDSEHTTPClient(
            self.auth, self._download_config, self._network_config
        )
        self.retry_handler = RetryHandler(self._download_config)

        # Ensure storage directory exists
        Path(self._storage_config.base_path).mkdir(parents=True, exist_ok=True)

    def create_session(
        self,
        session_id: str | None = None,
        products: list[CDSEProduct] | None = None,
    ) -> DownloadSession:
        """Create a new download session.

        Args:
            session_id: Unique session identifier (auto-generated if None)
            products: List of products to download in this session

        Returns:
            New download session
        """
        if session_id is None:
            session_id = f"session_{uuid.uuid4().hex[:8]}"

        if session_id in self._download_sessions:
            raise ValueError(f"Session {session_id} already exists")

        session = DownloadSession(
            session_id=session_id,
            products=products or [],
            storage_config=self._storage_config,
            start_time=datetime.now(),
        )

        self._download_sessions[session_id] = session
        return session

    def get_session(self, session_id: str) -> DownloadSession | None:
        """Get an existing download session.

        Args:
            session_id: Session identifier

        Returns:
            Download session or None if not found
        """
        return self._download_sessions.get(session_id)

    def list_sessions(self) -> list[str]:
        """List all active session IDs.

        Returns:
            List of session identifiers
        """
        return list(self._download_sessions.keys())

    def remove_session(self, session_id: str) -> bool:
        """Remove a download session.

        Args:
            session_id: Session identifier

        Returns:
            True if session was removed, False if not found
        """
        return self._download_sessions.pop(session_id, None) is not None

    async def download_product(
        self,
        product: CDSEProduct,
        destination: Path | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        session_id: str | None = None,
    ) -> Path:
        """Download a single product.

        Args:
            product: Product to download
            destination: Destination file path (auto-generated if None)
            progress_callback: Progress callback function (bytes_downloaded, total_bytes)
            session_id: Session ID for tracking (optional)

        Returns:
            Path to downloaded file

        Raises:
            CDSEDownloadError: If download fails
        """
        async with self._semaphore:
            # Generate destination path if not provided
            if destination is None:
                destination = self.file_handler.generate_file_path(product)

            # Ensure destination directory exists
            self.file_handler.ensure_directory_exists(destination)

            # Check for existing file
            if await self.file_handler.check_existing_file(
                destination, product.checksum
            ):
                logger.info(f"File already exists and verified: {destination}")
                return destination
            if destination.exists():
                logger.warning(f"Existing file checksum mismatch: {destination}")
                destination.unlink()

            # Create download info
            download_info = DownloadInfo(
                url=product.download_url,
                filename=destination.name,
                file_size=product.file_size,
                checksum=product.checksum,
                checksum_algorithm="md5" if product.checksum else None,
            )

            # Start progress tracking
            task_id = None
            if session_id:
                task_id = self.progress_tracker.start_task(
                    product.id,
                    download_info.file_size,
                    session_id,
                )

            try:
                # Perform download with resume support
                downloaded_path = await self._download_with_resume(
                    download_info,
                    destination,
                    progress_callback,
                    task_id,
                )

                # Verify checksum if available
                if (
                    self._download_config.verify_checksums
                    and download_info.checksum
                    and not await self.file_handler.verify_checksum(
                        downloaded_path,
                        download_info.checksum,
                    )
                ):
                    downloaded_path.unlink()
                    raise CDSEDownloadError(
                        f"Checksum verification failed for {product.id}",
                    )

                # Complete progress tracking
                if task_id:
                    self.progress_tracker.complete_task(task_id)

                logger.info(f"Successfully downloaded: {downloaded_path}")
                return downloaded_path

            except Exception as e:
                # Fail progress tracking
                if task_id:
                    self.progress_tracker.fail_task(task_id, str(e))

                # Clean up partial download
                self.file_handler.cleanup_failed_download(destination)

                if isinstance(e, CDSEDownloadError):
                    raise
                raise CDSEDownloadError(f"Download failed for {product.id}: {e}") from e

    async def download_products(
        self,
        products: list[CDSEProduct],
        session_id: str | None = None,
        progress_callback: Callable[[DownloadStats], None] | None = None,
    ) -> DownloadStats:
        """Download multiple products concurrently.

        Args:
            products: List of products to download
            session_id: Session ID for tracking (auto-generated if None)
            progress_callback: Progress callback function

        Returns:
            Download statistics

        Raises:
            CDSEDownloadError: If critical error occurs
        """
        # Create or get session
        if session_id is None:
            session = self.create_session(products=products)
            session_id = session.session_id
        else:
            session = self.get_session(session_id)
            if session is None:
                session = self.create_session(session_id, products)

        # Initialize stats
        total_bytes = sum(p.file_size for p in products)
        stats = DownloadStats(
            session_id=session_id,
            total_products=len(products),
            completed_products=0,
            failed_products=0,
            total_bytes=total_bytes,
            downloaded_bytes=0,
            start_time=datetime.now(),
        )

        # Start session progress tracking
        self.progress_tracker.start_session(session_id, len(products), total_bytes)

        async def download_with_stats(
            product: CDSEProduct,
        ) -> tuple[CDSEProduct, Path | None, str | None]:
            """Download product and track statistics."""
            try:
                result_path = await self.download_product(
                    product,
                    session_id=session_id,
                )
                stats.completed_products += 1
                stats.downloaded_bytes += product.file_size

                # Calculate download speed
                elapsed = (datetime.now() - stats.start_time).total_seconds()
                if elapsed > 0:
                    stats.average_speed = stats.downloaded_bytes / elapsed

                # Update session
                session.add_completed_download(product.id, result_path)

                return product, result_path, None

            except Exception as e:
                stats.failed_products += 1
                error_msg = str(e)

                # Record error
                error = DownloadError(
                    product_id=product.id,
                    error_type=type(e).__name__,
                    error_message=error_msg,
                    timestamp=datetime.now(),
                )
                session.add_error(error)

                logger.error(f"Failed to download {product.id}: {error_msg}")
                return product, None, error_msg

        # Execute downloads concurrently
        tasks = [download_with_stats(product) for product in products]

        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Process results
            for result in results:
                if isinstance(result, Exception):
                    stats.failed_products += 1
                    logger.error(f"Unexpected error during download: {result}")
                elif progress_callback:
                    progress_callback(stats)

        except Exception as e:
            logger.error(f"Critical error during batch download: {e}")
            raise CDSEDownloadError(f"Batch download failed: {e}") from e

        finally:
            # Finalize session
            stats.end_time = datetime.now()
            session.end_time = stats.end_time
            session.stats = stats

            # Complete session progress tracking
            self.progress_tracker.complete_session(session_id)

        return stats

    async def _download_with_resume(
        self,
        download_info: DownloadInfo,
        destination: Path,
        progress_callback: Callable[[int, int], None] | None = None,
        task_id: str | None = None,
    ) -> Path:
        """Download file with resume capability.

        Args:
            download_info: Download information
            destination: Destination file path
            progress_callback: Progress callback function
            task_id: Progress tracking task ID

        Returns:
            Path to downloaded file
        """
        # Get authentication headers using auth handler
        await self.auth_handler.get_authenticated_headers()

        # Check for partial download
        temp_file = self.file_handler.get_temp_file_path(destination)
        resume_pos = self.file_handler.get_resume_position(temp_file)

        # Create progress callback wrapper
        def progress_wrapper(downloaded_bytes: int, total_size: int):
            if progress_callback:
                progress_callback(downloaded_bytes, total_size)
            if task_id:
                self.progress_tracker.update_task(task_id, downloaded_bytes)

        # Use HTTP client for download
        await self.http_client.download_file(
            download_info,
            temp_file,
            resume_pos,
            progress_wrapper,
        )

        # Move temp file to final destination
        self.file_handler.move_temp_to_final(temp_file, destination)
        return destination

    def get_stats(self, session_id: str) -> DownloadStats | None:
        """Get download statistics for a session.

        Args:
            session_id: Session identifier

        Returns:
            Download statistics or None if session not found
        """
        session = self.get_session(session_id)
        return session.stats if session else None

    def cancel_downloads(self, session_id: str) -> bool:
        """Cancel all downloads in a session.

        Args:
            session_id: Session identifier

        Returns:
            True if session was found and cancelled
        """
        session = self.get_session(session_id)
        if session:
            session.is_cancelled = True
            # TODO: Implement task cancellation
            return True
        return False

    def cleanup_temp_files(self, max_age_hours: int = 24) -> int:
        """Clean up old temporary download files.

        Args:
            max_age_hours: Maximum age of temp files to keep

        Returns:
            Number of files cleaned up
        """
        return self.file_handler.cleanup_temp_files(max_age_hours)

    def save_session(self, session_id: str, file_path: Path | None = None) -> None:
        """Save download session to file.

        Args:
            session_id: Session identifier
            file_path: Path to save session (optional)
        """
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"Session {session_id} not found")

        if file_path is None:
            file_path = self._storage_config.base_path / f"{session_id}.json"

        file_path.parent.mkdir(parents=True, exist_ok=True)

        with file_path.open("w", encoding="utf-8") as f:
            json.dump(session.to_dict(), f, indent=2, default=str)

        logger.info(f"Session saved to {file_path}")

    def load_session(self, file_path: Path) -> DownloadSession:
        """Load download session from file.

        Args:
            file_path: Path to session file

        Returns:
            Loaded download session
        """
        with file_path.open(encoding="utf-8") as f:
            data = json.load(f)

        session = DownloadSession.from_dict(data)
        self._download_sessions[session.session_id] = session

        logger.info(f"Session loaded from {file_path}")
        return session

    # Synchronous wrappers for compatibility
    def download_product_sync(
        self,
        product: CDSEProduct,
        destination: Path | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        session_id: str | None = None,
    ) -> Path:
        """Synchronous wrapper for download_product."""
        return asyncio.run(
            self.download_product(product, destination, progress_callback, session_id),
        )

    def download_products_sync(
        self,
        products: list[CDSEProduct],
        session_id: str | None = None,
        progress_callback: Callable[[DownloadStats], None] | None = None,
    ) -> DownloadStats:
        """Synchronous wrapper for download_products."""
        return asyncio.run(
            self.download_products(products, session_id, progress_callback),
        )


# Factory function for backward compatibility
def create_download_manager(
    auth: CDSEAuth,
    config_manager: ConfigManager | None = None,
    storage_path: str | Path | None = None,
    max_concurrent: int | None = None,
    **kwargs,
) -> DownloadManager:
    """Create DownloadManager instance with optional configuration.

    Args:
        auth: CDSE authentication handler
        config_manager: Configuration manager instance
        storage_path: Base storage path (legacy parameter)
        max_concurrent: Maximum concurrent downloads (legacy parameter)
        **kwargs: Additional legacy parameters

    Returns:
        Configured DownloadManager instance
    """
    # Create configuration manager if not provided
    if config_manager is None:
        config_manager = get_config_manager()

    # Load configuration
    config = config_manager.load()

    # Override with legacy parameters if provided
    if storage_path:
        config.storage.base_path = Path(storage_path)
    if max_concurrent:
        config.download_manager.max_concurrent = max_concurrent

    # Apply other legacy parameters
    for key, value in kwargs.items():
        if hasattr(config.download_manager, key):
            setattr(config.download_manager, key, value)
        elif hasattr(config.network, key):
            setattr(config.network, key, value)

    return DownloadManager(auth=auth, config_manager=config_manager)
