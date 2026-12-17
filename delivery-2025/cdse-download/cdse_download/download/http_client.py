"""HTTP client for CDSE product downloads.

Provides specialized HTTP client functionality for downloading CDSE products
with features like resume capability, progress tracking, and retry logic.
"""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Any

import aiofiles
import httpx
from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.config import DownloadManagerConfig
from cdse_download.config import NetworkConfig
from cdse_download.exceptions import CDSEAuthenticationError
from cdse_download.exceptions import CDSEDownloadError
from cdse_download.models.types import DownloadInfo


class CDSEHTTPClient:
    """HTTP client specialized for CDSE product downloads.

    Handles authentication, retry logic, and resume capabilities for
    downloading CDSE products.
    """

    def __init__(
        self,
        auth: CDSEAuth,
        download_config: DownloadManagerConfig,
        network_config: NetworkConfig,
    ):
        """Initialize HTTP client.

        Args:
            auth: CDSE authentication handler
            download_config: Download manager configuration
            network_config: Network configuration
        """
        self.auth = auth
        self.download_config = download_config
        self.network_config = network_config

    async def download_file(
        self,
        download_info: DownloadInfo,
        destination: Path,
        resume_pos: int = 0,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> Path:
        """Download a file with resume capability.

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

        # Get authentication headers
        try:
            auth_headers = self.auth.get_auth_headers()
            headers.update(auth_headers)
        except CDSEAuthenticationError:
            # Try to refresh token or re-authenticate
            logger.warning("Authentication token invalid, attempting refresh...")
            try:
                await self.auth.refresh_token()
                auth_headers = self.auth.get_auth_headers()
                headers.update(auth_headers)
            except Exception as e:
                raise CDSEDownloadError(f"Authentication failed: {e}") from e

        # Set resume header if needed
        if resume_pos > 0:
            headers["Range"] = f"bytes={resume_pos}-"
            logger.info(f"Resuming download from byte {resume_pos}")

        retry_count = 0
        while retry_count <= self.download_config.max_retries:
            try:
                async with httpx.AsyncClient(
                    timeout=self.download_config.timeout,
                    verify=self.network_config.verify_ssl,
                    proxy=self.network_config.proxy_url,
                    follow_redirects=self.network_config.follow_redirects,
                ) as client:
                    response = await client.get(
                        download_info.url,
                        headers=headers,
                    )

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

                    async with aiofiles.open(destination, mode) as f:
                        async for chunk in response.aiter_bytes(
                            self.download_config.chunk_size,
                        ):
                            await f.write(chunk)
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
                await asyncio.sleep(delay)

                # Reset range header for retry (don't resume on retry)
                if "Range" in headers:
                    del headers["Range"]
                    resume_pos = 0

        # Should not reach here
        raise CDSEDownloadError("Download failed after all retry attempts")

    async def get_file_info(self, url: str) -> dict[str, Any]:
        """Get file information from URL.

        Args:
            url: URL to check

        Returns:
            Dictionary with file information

        Raises:
            CDSEDownloadError: If request fails
        """
        headers = {}

        # Get authentication headers
        try:
            auth_headers = self.auth.get_auth_headers()
            headers.update(auth_headers)
        except CDSEAuthenticationError:
            # Try to refresh token
            logger.warning("Authentication token invalid, attempting refresh...")
            try:
                await self.auth.refresh_token()
                auth_headers = self.auth.get_auth_headers()
                headers.update(auth_headers)
            except Exception as e:
                raise CDSEDownloadError(f"Authentication failed: {e}") from e

        try:
            async with httpx.AsyncClient(
                timeout=self.download_config.timeout,
                verify=self.network_config.verify_ssl,
                proxy=self.network_config.proxy_url,
                follow_redirects=self.network_config.follow_redirects,
            ) as client:
                response = await client.head(url, headers=headers)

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
            info = asyncio.run(self.get_file_info(url))
            return info.get("accept_ranges", "").lower() == "bytes"
        except Exception:
            return False
