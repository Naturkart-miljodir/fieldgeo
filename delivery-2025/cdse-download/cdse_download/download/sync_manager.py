"""Synchronous download manager for CDSE products.

Provides synchronous download management capabilities without async operations,
focusing on reliability and proper authentication handling.
"""

from collections.abc import Callable
from datetime import datetime
import json
from pathlib import Path
import uuid

from loguru import logger
from tqdm import tqdm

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
from .retry_handler import RetryHandler
from .sync_http_client import CDSESyncHTTPClient


class SyncDownloadManager:
    """Synchronous download manager for CDSE products.

    Handles product downloads with proper authentication checks,
    resume capability, checksum verification, and progress tracking.
    All operations are synchronous to avoid asyncio complications.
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
        """Initialize synchronous download manager.

        Args:
            auth: CDSE authentication handler
            config_manager: Configuration manager instance (optional)
            storage_config: Storage configuration (optional)
            download_config: Download manager configuration (optional)
            network_config: Network configuration (optional)

            # Legacy parameters (deprecated, use config instead)
            max_concurrent: Maximum concurrent downloads (not used in sync version)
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

        # Initialize modular components
        self.file_handler = FileHandler(self._storage_config, self._download_config)
        self.http_client = CDSESyncHTTPClient(
            self.auth, self._download_config, self._network_config
        )
        self.retry_handler = RetryHandler(self._download_config)

        # Ensure storage directory exists
        Path(self._storage_config.base_path).mkdir(parents=True, exist_ok=True)

    @property
    def storage_config(self) -> StorageConfig:
        """Get current storage configuration."""
        return self._storage_config

    @property
    def download_config(self) -> DownloadManagerConfig:
        """Get current download manager configuration."""
        return self._download_config

    @property
    def network_config(self) -> NetworkConfig:
        """Get current network configuration."""
        return self._network_config

    def download_product(
        self,
        product: CDSEProduct,
        destination: Path | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        show_progress: bool = True,
    ) -> Path:
        """Download a single product synchronously.

        Args:
            product: Product to download
            destination: Destination file path (auto-generated if None)
            progress_callback: Progress callback function (bytes_downloaded, total_bytes)
            show_progress: Kept for compatibility, progress is always shown

        Returns:
            Path to downloaded file

        Raises:
            CDSEDownloadError: If download fails
        """
        logger.debug(f"Starting synchronous download for product: {product.id}")

        # Ensure authentication is valid before starting
        self._ensure_authentication()

        # Generate destination path if not provided
        if destination is None:
            destination = self.file_handler.generate_file_path(product)

        # Ensure destination directory exists
        self.file_handler.ensure_directory_exists(destination)

        # Check for existing file with checksum verification
        try:
            if self.file_handler.check_existing_file_sync(destination, product.checksum):
                logger.info(f"File already exists and verified: {destination}")
                return destination
        except Exception as e:
            logger.warning(f"Error checking existing file: {e}")

        # Clean up any existing file with wrong checksum
        if destination.exists():
            logger.warning(f"Removing existing file with incorrect checksum: {destination}")
            destination.unlink()

        # Create download info
        download_info = DownloadInfo(
            url=product.download_url,
            filename=destination.name,
            file_size=product.file_size,
            checksum=product.checksum,
            checksum_algorithm="md5" if product.checksum else None,
        )

        try:
            # Perform download with resume support
            downloaded_path = self._download_with_resume(
                download_info,
                destination,
                progress_callback,
                show_progress=show_progress,
            )

            # Verify checksum if available and verification is enabled
            if (
                self._download_config.verify_checksums
                and download_info.checksum
                and not self.file_handler.verify_checksum_sync(
                    downloaded_path,
                    download_info.checksum,
                )
            ):
                downloaded_path.unlink()
                raise CDSEDownloadError(
                    f"Checksum verification failed for {product.id}",
                )

            logger.debug(f"Successfully downloaded: {downloaded_path}")
            return downloaded_path

        except Exception as e:
            # Clean up partial download and any temporary files
            self.file_handler.cleanup_failed_download(destination)

            # Also check if the destination file exists and is incomplete
            if destination.exists() and download_info.file_size:
                actual_size = destination.stat().st_size
                if actual_size != download_info.file_size:
                    logger.warning(
                        f"Removing incomplete file {destination}: "
                        f"{actual_size}/{download_info.file_size} bytes"
                    )
                    destination.unlink()

            if isinstance(e, CDSEDownloadError):
                raise
            raise CDSEDownloadError(f"Download failed for {product.id}: {e}") from e

    def download_products(
        self,
        products: list[CDSEProduct],
        progress_callback: Callable[[int, int, int], None] | None = None,
        show_progress: bool = True,
    ) -> tuple[int, int]:
        """Download multiple products serially.

        Args:
            products: List of products to download
            progress_callback: Progress callback function (completed, failed, total)
            show_progress: Kept for compatibility, progress is always shown

        Returns:
            Tuple of (successful_downloads, failed_downloads)
        """
        logger.debug(f"Starting synchronous download of {len(products)} products")

        successful = 0
        failed = 0

        # Always create product-level progress bar
        product_pbar = tqdm(
            products,
            desc="Downloading products",
            unit="product",
            leave=False,
        )

        for i, product in enumerate(product_pbar, 1):
            product_pbar.set_description(f"Downloading {product.title or product.id}")
            logger.debug(f"[{i}/{len(products)}] Downloading {product.id}")

            try:
                # Download with individual progress bar (nested)
                self.download_product(product, show_progress=show_progress)
                successful += 1
                logger.debug(f"Successfully downloaded {product.id}")
            except Exception as e:
                failed += 1
                logger.error(f"Failed to download {product.id}: {e}")

            # Update progress
            if progress_callback:
                progress_callback(successful, failed, len(products))

        if hasattr(product_pbar, "close"):
            product_pbar.close()

        logger.info(f"Batch download completed: {successful} successful, {failed} failed")
        return successful, failed

    def _download_with_resume(
        self,
        download_info: DownloadInfo,
        destination: Path,
        progress_callback: Callable[[int, int], None] | None = None,
        show_progress: bool = True,
    ) -> Path:
        """Download file from the beginning (no resume).

        Args:
            download_info: Download information
            destination: Destination file path
            progress_callback: Progress callback function
            show_progress: Whether to show tqdm progress bar (kept for compatibility)

        Returns:
            Path to downloaded file
        """
        # Ensure we have valid authentication before download
        self._ensure_authentication()

        # Always start fresh - remove any partial downloads
        temp_file = self.file_handler.get_temp_file_path(destination)
        if temp_file.exists():
            temp_file.unlink()
            logger.debug(f"Removed partial download: {temp_file}")

        # Always show progress bar if file size is known
        pbar = None
        if download_info.file_size:
            pbar = tqdm(
                total=download_info.file_size,
                initial=0,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {destination.name}",
                leave=False,
            )

        # Create progress callback wrapper
        def progress_wrapper(downloaded_bytes: int, total_size: int):
            if pbar:
                # Update progress bar
                pbar.n = downloaded_bytes
                pbar.refresh()
            if progress_callback:
                progress_callback(downloaded_bytes, total_size)

        # Use HTTP client for download
        try:
            result = self.http_client.download_file(
                download_info,
                temp_file,
                0,  # Always start from beginning
                progress_wrapper,
            )

            # Verify file size if known
            if download_info.file_size and temp_file.exists():
                actual_size = temp_file.stat().st_size
                if actual_size != download_info.file_size:
                    logger.error(
                        f"File size mismatch: expected {download_info.file_size} bytes, "
                        f"got {actual_size} bytes"
                    )
                    temp_file.unlink()
                    raise CDSEDownloadError(
                        f"Incomplete download: file size mismatch "
                        f"({actual_size}/{download_info.file_size} bytes)"
                    )

            # Move temp file to final destination
            self.file_handler.move_temp_to_final(temp_file, destination)
            return destination
        except Exception as e:
            # Clean up temp file on any error
            if temp_file.exists():
                logger.debug(f"Cleaning up incomplete download: {temp_file}")
                temp_file.unlink()
            raise
        finally:
            # Close progress bar if it exists
            if pbar:
                pbar.close()

    def _ensure_authentication(self) -> None:
        """Ensure authentication is valid before operations.

        Raises:
            CDSEDownloadError: If authentication fails
        """
        try:
            logger.debug("Verifying authentication before download...")

            # Check if token is valid
            if not self.auth.validate_token_sync():
                logger.debug("Token expired, attempting to refresh or re-authenticate...")

                # Try to refresh token if available, otherwise re-authenticate
                try:
                    self.auth.refresh_token_sync()
                    logger.debug("Token refreshed successfully")
                except Exception as refresh_error:
                    logger.warning(f"Token refresh failed: {refresh_error}, re-authenticating...")
                    self.auth.authenticate_sync()
                    logger.debug("Re-authentication successful")

                # Final verification
                if not self.auth.validate_token_sync():
                    raise CDSEDownloadError("Authentication failed completely")

            logger.debug("Authentication verified successfully")

        except CDSEDownloadError:
            raise
        except Exception as e:
            raise CDSEDownloadError(f"Authentication verification failed: {e}") from e

    def cleanup_temp_files(self, max_age_hours: int = 24) -> int:
        """Clean up old temporary download files.

        Args:
            max_age_hours: Maximum age of temp files to keep

        Returns:
            Number of files cleaned up
        """
        return self.file_handler.cleanup_temp_files(max_age_hours)


# Factory function for creating sync download manager
def create_sync_download_manager(
    auth: CDSEAuth,
    config_manager: ConfigManager | None = None,
    storage_path: str | Path | None = None,
    **kwargs,
) -> SyncDownloadManager:
    """Create SyncDownloadManager instance with optional configuration.

    Args:
        auth: CDSE authentication handler
        config_manager: Configuration manager instance
        storage_path: Base storage path (legacy parameter)
        **kwargs: Additional legacy parameters

    Returns:
        Configured SyncDownloadManager instance
    """
    # Create configuration manager if not provided
    if config_manager is None:
        config_manager = get_config_manager()

    # Load configuration
    config = config_manager.load()

    # Override with legacy parameters if provided
    if storage_path:
        config.storage.base_path = Path(storage_path)

    # Apply other legacy parameters
    for key, value in kwargs.items():
        if hasattr(config.download_manager, key):
            setattr(config.download_manager, key, value)
        elif hasattr(config.network, key):
            setattr(config.network, key, value)

    return SyncDownloadManager(auth=auth, config_manager=config_manager)