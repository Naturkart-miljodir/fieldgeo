"""Core download functionality for CDSE products.

This module provides the core download functionality for individual CDSE products,
focusing on the actual download process including progress tracking, resume
capability, and error handling.
"""

import asyncio
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from loguru import logger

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


class Downloader:
    """Core downloader for individual CDSE products.

    Handles the actual download process for individual products with support
    for progress tracking, resume capability, checksum verification, and
    error handling.
    """

    def __init__(
        self,
        auth_handler: DownloadAuthHandler,
        file_handler: FileHandler,
        http_client: CDSEHTTPClient,
        retry_handler: RetryHandler,
    ):
        """Initialize downloader.

        Args:
            auth_handler: Authentication handler
            file_handler: File handling utilities
            http_client: HTTP client for downloads
            retry_handler: Retry logic handler
        """
        self.auth_handler = auth_handler
        self.file_handler = file_handler
        self.http_client = http_client
        self.retry_handler = retry_handler

    async def download_product(
        self,
        product: CDSEProduct,
        download_path: Path | None = None,
        filename: str | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        checksum_verification: bool = True,
        overwrite: bool = False,
        resume: bool = True,
    ) -> DownloadInfo:
        """Download a single CDSE product.

        Args:
            product: Product to download
            download_path: Directory to save the file (optional)
            filename: Custom filename (optional, will use product name if None)
            progress_callback: Progress callback function(bytes_downloaded, total_bytes)
            checksum_verification: Whether to verify file checksum after download
            overwrite: Whether to overwrite existing files
            resume: Whether to resume incomplete downloads

        Returns:
            Download information with results

        Raises:
            CDSEDownloadError: If download fails
        """
        logger.info(f"Starting download for product: {product.id}")

        start_time = datetime.now()

        # Prepare download info
        download_info = DownloadInfo(
            product=product,
            download_path=download_path,
            filename=filename,
            start_time=start_time,
        )

        try:
            # Determine download URL and file path
            download_url = await self._get_download_url(product)
            target_path = self._get_target_path(product, download_path, filename)

            download_info.target_path = target_path
            download_info.download_url = download_url

            # Check if file already exists and handle accordingly
            if target_path.exists() and not overwrite:
                if not resume:
                    logger.info(f"File already exists: {target_path}")
                    download_info.status = "completed"
                    download_info.completed_at = datetime.now()
                    download_info.bytes_downloaded = target_path.stat().st_size
                    return download_info

                # Resume download
                logger.info(f"Resuming download: {target_path}")
                existing_size = target_path.stat().st_size
                download_info.bytes_downloaded = existing_size

            # Create directory if it doesn't exist
            target_path.parent.mkdir(parents=True, exist_ok=True)

            # Perform the download with retry logic
            download_info = await self.retry_handler.execute_with_retry(
                self._download_with_progress,
                download_info,
                progress_callback,
                resume,
            )

            # Verify checksum if requested and available
            if (
                checksum_verification
                and hasattr(product, "checksum")
                and product.checksum
            ):
                logger.info(f"Verifying checksum for: {target_path}")
                if not await self.file_handler.verify_checksum(
                    target_path, product.checksum
                ):
                    raise CDSEDownloadError(
                        f"Checksum verification failed for {target_path}"
                    )

            download_info.status = "completed"
            download_info.completed_at = datetime.now()

            logger.info(f"Download completed: {target_path}")
            return download_info

        except Exception as e:
            download_info.status = "failed"
            download_info.error = DownloadError(
                code="DOWNLOAD_FAILED",
                message=str(e),
                timestamp=datetime.now(),
            )
            download_info.completed_at = datetime.now()
            logger.error(f"Download failed for product {product.id}: {e}")
            raise CDSEDownloadError(f"Download failed: {e}") from e

    async def download_products(
        self,
        products: list[CDSEProduct],
        download_path: Path | None = None,
        max_concurrent: int = 3,
        progress_callback: Callable[[DownloadStats], None] | None = None,
        checksum_verification: bool = True,
        overwrite: bool = False,
        resume: bool = True,
    ) -> list[DownloadInfo]:
        """Download multiple CDSE products concurrently.

        Args:
            products: List of products to download
            download_path: Directory to save files (optional)
            max_concurrent: Maximum number of concurrent downloads
            progress_callback: Progress callback function(download_stats)
            checksum_verification: Whether to verify file checksums after download
            overwrite: Whether to overwrite existing files
            resume: Whether to resume incomplete downloads

        Returns:
            List of download information for each product

        Raises:
            CDSEDownloadError: If any download fails
        """
        logger.info(f"Starting bulk download of {len(products)} products")

        download_results: list[DownloadInfo] = []
        semaphore = asyncio.Semaphore(max_concurrent)

        # Progress tracking
        progress_tracker = ProgressTracker()

        async def download_with_stats(product: CDSEProduct) -> DownloadInfo:
            async with semaphore:

                def product_progress(bytes_downloaded: int, total_bytes: int) -> None:
                    # Update progress tracker for this product
                    progress_tracker.update_product_progress(
                        product.id, bytes_downloaded, total_bytes
                    )

                    # Call the overall progress callback if provided
                    if progress_callback:
                        stats = progress_tracker.get_stats()
                        progress_callback(stats)

                return await self.download_product(
                    product=product,
                    download_path=download_path,
                    progress_callback=product_progress,
                    checksum_verification=checksum_verification,
                    overwrite=overwrite,
                    resume=resume,
                )

        # Initialize progress tracker with all products
        for product in products:
            progress_tracker.add_product(product.id, 0)  # Size unknown initially

        # Create download tasks
        tasks = [download_with_stats(product) for product in products]

        # Execute downloads with progress tracking
        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    # Create failed download info
                    failed_info = DownloadInfo(
                        product=products[i],
                        start_time=datetime.now(),
                        status="failed",
                        error=DownloadError(
                            code="DOWNLOAD_FAILED",
                            message=str(result),
                            timestamp=datetime.now(),
                        ),
                        completed_at=datetime.now(),
                    )
                    download_results.append(failed_info)
                    logger.error(f"Product download failed: {products[i].id}")
                else:
                    download_results.append(result)

            # Log summary
            completed = sum(1 for r in download_results if r.status == "completed")
            failed = len(download_results) - completed

            logger.info(
                f"Bulk download completed: {completed} successful, {failed} failed"
            )

            return download_results

        except Exception as e:
            logger.error(f"Bulk download failed: {e}")
            raise CDSEDownloadError(f"Bulk download failed: {e}") from e

    async def _get_download_url(self, product: CDSEProduct) -> str:
        """Get the download URL for a product.

        Args:
            product: Product to get download URL for

        Returns:
            Download URL

        Raises:
            CDSEDownloadError: If URL cannot be determined
        """
        # If product has a direct download URL, use it
        if hasattr(product, "download_url") and product.download_url:
            return product.download_url

        # Otherwise, construct download URL from product ID
        # This follows the CDSE API pattern
        base_url = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
        return f"{base_url}({product.id})/$value"

    def _get_target_path(
        self,
        product: CDSEProduct,
        download_path: Path | None,
        filename: str | None,
    ) -> Path:
        """Get target file path for product download.

        Args:
            product: Product to download
            download_path: Directory to save file (optional)
            filename: Custom filename (optional)

        Returns:
            Target file path
        """
        # Use provided path or default storage path
        if download_path is None:
            download_path = self.file_handler.get_default_download_path()

        # Use provided filename or product name
        if filename is None:
            filename = getattr(product, "name", product.id)
            # Ensure filename has extension if not provided
            if not filename.endswith((".zip", ".tar", ".tar.gz")):
                filename += ".zip"  # Default to .zip for CDSE products

        return download_path / filename

    async def _download_with_progress(
        self,
        download_info: DownloadInfo,
        progress_callback: Callable[[int, int], None] | None = None,
        resume: bool = True,
    ) -> DownloadInfo:
        """Perform the actual download with progress tracking.

        Args:
            download_info: Download information
            progress_callback: Progress callback function
            resume: Whether to resume incomplete downloads

        Returns:
            Updated download information

        Raises:
            CDSEDownloadError: If download fails
        """
        try:
            return await self.http_client.download_file(
                download_info=download_info,
                progress_callback=progress_callback,
                resume=resume,
            )

        except Exception as e:
            logger.error(f"Download failed: {e}")
            raise CDSEDownloadError(f"Download failed: {e}") from e

    def get_download_stats(self, download_infos: list[DownloadInfo]) -> DownloadStats:
        """Get download statistics from a list of download info.

        Args:
            download_infos: List of download information

        Returns:
            Download statistics
        """
        total_products = len(download_infos)
        completed = sum(1 for info in download_infos if info.status == "completed")
        failed = sum(1 for info in download_infos if info.status == "failed")
        in_progress = total_products - completed - failed

        total_bytes = sum(info.bytes_downloaded or 0 for info in download_infos)

        return DownloadStats(
            total_products=total_products,
            completed_products=completed,
            failed_products=failed,
            in_progress_products=in_progress,
            total_bytes_downloaded=total_bytes,
            current_download_speed=0.0,  # Would need tracking for real-time speed
        )
