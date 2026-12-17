"""Synchronous HTTP client for CDSE product downloads.

Provides synchronous HTTP client functionality for downloading CDSE products
with features like resume capability, progress tracking, and authentication checks.
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.config import DownloadManagerConfig
from cdse_download.config import NetworkConfig
from cdse_download.exceptions import CDSEAuthenticationError
from cdse_download.exceptions import CDSEDownloadError
from cdse_download.models.types import DownloadInfo


class CDSESyncHTTPClient:
    """Synchronous HTTP client specialized for CDSE product downloads.

    Handles authentication, retry logic, and resume capabilities for
    downloading CDSE products using synchronous HTTP requests.
    """

    def __init__(
        self,
        auth: CDSEAuth,
        download_config: DownloadManagerConfig,
        network_config: NetworkConfig,
    ):
        """Initialize synchronous HTTP client.

        Args:
            auth: CDSE authentication handler
            download_config: Download manager configuration
            network_config: Network configuration
        """
        self.auth = auth
        self.download_config = download_config
        self.network_config = network_config

    def download_file(
        self,
        download_info: DownloadInfo,
        destination: Path,
        resume_pos: int = 0,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Download a file with resume capability synchronously.

        Args:
            download_info: Download information
            destination: Destination file path
            resume_pos: Position to resume from (bytes)
            progress_callback: Optional progress callback

        Returns:
            Path to downloaded file

        Raises:
            CDSEDownloadError: If download fails
        """
        headers = {}

        # Get authentication headers with verification
        headers.update(self._get_authenticated_headers())

        # Set resume header if needed
        if resume_pos > 0:
            headers["Range"] = f"bytes={resume_pos}-"
            logger.info(f"Resuming download from byte {resume_pos}")

        retry_count = 0
        while retry_count <= self.download_config.max_retries:
            try:
                with httpx.Client(
                    timeout=self.download_config.timeout,
                    verify=self.network_config.verify_ssl,
                    proxy=self.network_config.proxy_url,
                    follow_redirects=self.network_config.follow_redirects,
                ) as client:

                    # Verify authentication before download
                    self._verify_authentication_before_download()

                    with client.stream("GET", download_info.url, headers=headers) as response:
                        # Check response status
                        if response.status_code not in (200, 206):
                            raise CDSEDownloadError(
                                f"HTTP {response.status_code}: {response.reason_phrase}",
                            )

                        # Get total size
                        total_size = download_info.file_size
                        if "content-length" in response.headers:
                            content_length = int(response.headers["content-length"])
                            if response.status_code == 206:
                                total_size = resume_pos + content_length
                            else:
                                total_size = content_length

                        # Download file
                        downloaded_bytes = resume_pos
                        mode = "ab" if resume_pos > 0 else "wb"

                        with open(destination, mode) as f:
                            for chunk in response.iter_bytes(self.download_config.chunk_size):
                                f.write(chunk)
                                downloaded_bytes += len(chunk)

                                # Update progress
                                if progress_callback:
                                    progress_callback(downloaded_bytes, total_size)

                    return destination

            except (httpx.RequestError, httpx.HTTPStatusError, OSError) as e:
                retry_count += 1
                if retry_count > self.download_config.max_retries:
                    raise CDSEDownloadError(
                        f"Download failed after {self.download_config.max_retries} retries: {e}",
                    ) from e

                # Wait before retry with exponential backoff
                delay = self.download_config.retry_delay * (2 ** (retry_count - 1))
                logger.warning(
                    f"Download attempt {retry_count} failed, retrying in {delay}s: {e}",
                )
                time.sleep(delay)

                # Reset range header for retry (don't resume on retry)
                if "Range" in headers:
                    del headers["Range"]
                    resume_pos = 0

                # Re-authenticate before retry
                headers.update(self._get_authenticated_headers())

        # Should not reach here
        raise CDSEDownloadError("Download failed after all retry attempts")

    def get_file_info(self, url: str) -> dict[str, Any]:
        """Get file information from URL synchronously.

        Args:
            url: URL to check

        Returns:
            Dictionary with file information

        Raises:
            CDSEDownloadError: If request fails
        """
        headers = self._get_authenticated_headers()

        try:
            with httpx.Client(
                timeout=self.download_config.timeout,
                verify=self.network_config.verify_ssl,
                proxy=self.network_config.proxy_url,
                follow_redirects=self.network_config.follow_redirects,
            ) as client:
                response = client.head(url, headers=headers)

                if response.status_code != 200:
                    raise CDSEDownloadError(
                        f"HTTP {response.status_code}: {response.reason_phrase}",
                    )

                return {
                    "content_length": int(response.headers.get("content-length", 0)),
                    "content_type": response.headers.get("content-type", ""),
                    "last_modified": response.headers.get("last-modified", ""),
                    "etag": response.headers.get("etag", ""),
                    "accept_ranges": response.headers.get("accept-ranges", ""),
                }

        except (httpx.RequestError, httpx.HTTPStatusError) as e:
            raise CDSEDownloadError(f"Failed to get file info: {e}") from e

    def supports_resume(self, url: str) -> bool:
        """Check if URL supports resume downloads.

        Args:
            url: URL to check

        Returns:
            True if resume is supported
        """
        try:
            info = self.get_file_info(url)
            return info.get("accept_ranges", "").lower() == "bytes"
        except Exception:
            return False

    def _get_authenticated_headers(self) -> dict[str, str]:
        """Get authenticated headers with verification and refresh if needed.

        Returns:
            Dictionary with authentication headers

        Raises:
            CDSEDownloadError: If authentication fails
        """
        try:
            # Use the method that handles refresh automatically
            headers = self.auth.get_auth_headers_with_refresh_sync()
            return headers

        except CDSEAuthenticationError as e:
            logger.error(f"Authentication failed: {e}")
            # Try to re-authenticate
            try:
                logger.info("Attempting re-authentication...")
                self.auth.authenticate_sync()
                return self.auth.get_auth_headers()
            except Exception as auth_e:
                raise CDSEDownloadError(f"Authentication failed completely: {auth_e}") from auth_e
        except Exception as e:
            raise CDSEDownloadError(f"Failed to get authentication headers: {e}") from e

    def _verify_authentication_before_download(self) -> None:
        """Verify authentication status before starting download.

        Raises:
            CDSEDownloadError: If authentication verification fails
        """
        try:
            # This will automatically refresh if needed
            _ = self.auth.get_auth_headers_with_refresh_sync()
        except Exception as e:
            raise CDSEDownloadError(f"Authentication verification failed: {e}") from e