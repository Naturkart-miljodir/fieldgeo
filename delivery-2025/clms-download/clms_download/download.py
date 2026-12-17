"""
Download manager for CLMS datasets.
"""

import asyncio
import aiofiles
import httpx
from pathlib import Path
from collections.abc import AsyncGenerator
from typing import Any, Protocol
from collections.abc import Callable
from loguru import logger
import aiofiles.threadpool.binary
import geopandas as gpd
import hashlib
import time
from tqdm.asyncio import tqdm
import tqdm as tqdm_module

from .clms import CLMSAuth
from .wekeo import WEKEODownloader


class AsyncReadable(Protocol):
    """Protocol for objects that can be read asynchronously."""

    async def read(self, size: int = -1) -> bytes:
        """Read bytes from the object."""
        ...


class CLMSDownloader:
    """Handle downloading of CLMS datasets."""

    def __init__(self, max_concurrent: int = 4):
        """Initialize downloader with concurrency limit."""
        self.max_concurrent = max_concurrent
        self.auth = CLMSAuth()
        self.wekeo_downloader = WEKEODownloader()
        self.session_stats: dict[str, int | float | None] = {
            "total_files": 0,
            "downloaded_files": 0,
            "failed_files": 0,
            "total_bytes": 0,
            "start_time": None,
        }
        self.progress_callback: Callable[[int], None] | None = None
        self.total_expected_bytes = 0

    async def download_file(
        self,
        url: str,
        output_path: Path,
        expected_checksum: str | None = None,
        progress_callback: Callable[[int], None] | None = None,
        **kwargs: Any,
    ) -> bool:
        """Download a single file asynchronously."""
        try:
            # Check if this is a WEKEO URL
            if url.startswith("wekeo://"):
                return await self._download_wekeo_file(
                    url, output_path, progress_callback, **kwargs
                )
            else:
                return await self._download_http_file(
                    url, output_path, expected_checksum, progress_callback
                )
        except Exception as e:
            logger.error(f"Failed to download {url}: {e}")
            self.session_stats["failed_files"] = (
                self.session_stats["failed_files"] or 0
            ) + 1
            return False

    async def _download_wekeo_file(
        self,
        url: str,
        output_path: Path,
        progress_callback: Callable[[int], None] | None = None,
        **kwargs: Any,
    ) -> bool:
        """Download a file from WEKEO."""
        try:
            # Extract dataset ID from wekeo:// URL
            dataset_id = url.replace("wekeo://", "")

            # Get WEKEO choices and other metadata from kwargs
            wekeo_choices = kwargs.get("wekeo_choices", "")
            bbox = kwargs.get("bbox")
            start_date = kwargs.get("start_date")
            end_date = kwargs.get("end_date")

            # Use default values if not provided
            if not bbox:
                # Default to Europe bounding box
                bbox = [-10, 35, 45, 72]
            if not start_date:
                start_date = "2023-01-01"
            if not end_date:
                end_date = "2023-12-31"

            if not wekeo_choices:
                logger.error("No WEKEO choices provided for dataset download")
                return False

            tqdm_module.tqdm.write(
                f"Downloading WEKEO dataset {dataset_id} to {output_path}\n"
            )

            success = await self.wekeo_downloader.download_dataset(
                wekeo_choices=wekeo_choices,
                output_path=output_path,
                bbox=bbox,
                start_date=start_date,
                end_date=end_date,
            )

            if success:
                # Update stats
                file_size = output_path.stat().st_size if output_path.exists() else 0
                self.session_stats["downloaded_files"] = (
                    self.session_stats["downloaded_files"] or 0
                ) + 1
                self.session_stats["total_bytes"] = (
                    self.session_stats["total_bytes"] or 0
                ) + file_size
                # Report progress
                if progress_callback:
                    progress_callback(file_size)
                tqdm_module.tqdm.write(
                    f"Successfully downloaded WEKEO file: {output_path} ({file_size:,} bytes)\n"
                )

            return success

        except Exception as e:
            logger.error(f"Error downloading WEKEO file {url}: {e}")
            return False

    async def _download_http_file(
        self,
        url: str,
        output_path: Path,
        expected_checksum: str | None = None,
        progress_callback: Callable[[int], None] | None = None,
    ) -> bool:
        """Download a file via HTTP/HTTPS."""
        try:
            headers = {}
            # Only use auth for CLMS API URLs, not external sources
            if self.auth.is_configured() and "land.copernicus.eu" in url:
                headers.update(self.auth.get_auth_headers())

            async with httpx.AsyncClient(timeout=300.0) as client:
                tqdm_module.tqdm.write(f"Downloading {url} to {output_path}\n")

                response = await client.get(url, headers=headers)
                response.raise_for_status()

                # Ensure output directory exists
                output_path.parent.mkdir(parents=True, exist_ok=True)

                # Download with progress tracking and incremental checksum calculation
                file_size = int(response.headers.get("content-length", 0))
                downloaded = 0
                progress_accumulated = 0

                # Initialize checksum calculation if needed
                hash_func = None
                if expected_checksum:
                    if ":" in expected_checksum:
                        algorithm, expected_hash = expected_checksum.split(":", 1)
                    else:
                        algorithm = "sha256"
                        expected_hash = expected_checksum
                    hash_func = hashlib.new(algorithm)

                async with aiofiles.open(output_path, "wb") as f:
                    async for chunk in response.aiter_bytes(chunk_size=65536):
                        await f.write(chunk)
                        downloaded += len(chunk)
                        progress_accumulated += len(chunk)

                        # Update checksum with this chunk
                        if hash_func:
                            hash_func.update(chunk)

                        # Report progress every 1MB to avoid too frequent updates
                        if progress_accumulated >= 1024 * 1024:  # 1MB
                            if progress_callback:
                                progress_callback(progress_accumulated)
                            progress_accumulated = 0

                        # Don't log individual file progress - only use progress bar

                # Report any remaining progress
                if progress_accumulated > 0 and progress_callback:
                    progress_callback(progress_accumulated)

                # Verify checksum if provided (happens within this download task)
                if expected_checksum and hash_func:
                    actual_hash = hash_func.hexdigest()
                    if actual_hash != expected_hash:
                        tqdm_module.tqdm.write(
                            f"Checksum verification failed for {output_path}\n"
                        )
                        output_path.unlink()
                        return False

                self.session_stats["downloaded_files"] = (
                    self.session_stats["downloaded_files"] or 0
                ) + 1
                self.session_stats["total_bytes"] = (
                    self.session_stats["total_bytes"] or 0
                ) + downloaded

                tqdm_module.tqdm.write(
                    f"Successfully downloaded {output_path.name} ({downloaded:,} bytes)\n"
                )
                return True

        except Exception as e:
            logger.error(f"Failed to download {url}: {e}")
            self.session_stats["failed_files"] = (
                self.session_stats["failed_files"] or 0
            ) + 1
            return False

    def _verify_existing_file_checksum(
        self, file_path: Path, expected_checksum: str
    ) -> bool:
        """Verify checksum of existing file (synchronous version for pre-download checks)."""
        try:
            # Extract algorithm and hash from checksum string (e.g., "sha256:abc123")
            if ":" in expected_checksum:
                algorithm, expected_hash = expected_checksum.split(":", 1)
            else:
                algorithm = "sha256"
                expected_hash = expected_checksum

            # Calculate file hash
            hash_func = hashlib.new(algorithm)
            with open(file_path, "rb") as f:
                while chunk := f.read(65536):
                    hash_func.update(chunk)

            actual_hash = hash_func.hexdigest()
            return actual_hash == expected_hash

        except Exception as e:
            logger.error(f"Error verifying checksum: {e}")
            return False

    async def _read_chunks(
        self,
        file_obj: AsyncReadable,
        chunk_size: int = 65536,
    ) -> AsyncGenerator[bytes, None]:
        """Read file in chunks asynchronously."""
        while True:
            chunk = await file_obj.read(chunk_size)
            if not chunk:
                break
            yield chunk

    async def download_batch(
        self,
        download_tasks: list[tuple[str, Path, dict]],
        progress_bar: tqdm | None = None,
    ) -> None:
        """Download multiple files with concurrency control."""
        # Special handling for WEKEO downloads - they should be sequential, not concurrent
        wekeo_tasks = []
        http_tasks = []

        for url, path, metadata in download_tasks:
            if url.startswith("wekeo://"):
                wekeo_tasks.append((url, path, metadata))
            else:
                http_tasks.append((url, path, metadata))

        # Create progress callback for progress bar updates
        def update_progress(bytes_downloaded: int) -> None:
            if progress_bar:
                progress_bar.update(bytes_downloaded)

        # Download WEKEO files sequentially (WEKEO API has rate limits)
        for url, path, metadata in wekeo_tasks:
            tqdm_module.tqdm.write(f"Starting WEKEO download: {url}\n")
            await self.download_file(
                url, path, progress_callback=update_progress, **metadata
            )

        # Download HTTP files concurrently
        if http_tasks:
            semaphore = asyncio.Semaphore(self.max_concurrent)

            async def download_with_semaphore(
                url: str, path: Path, metadata: dict
            ) -> bool:
                async with semaphore:
                    return await self.download_file(
                        url, path, progress_callback=update_progress, **metadata
                    )

            tasks = [
                download_with_semaphore(url, path, metadata)
                for url, path, metadata in http_tasks
            ]

            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Log results for HTTP downloads
            successful = sum(1 for r in results if r is True)
            failed = len(results) - successful
            tqdm_module.tqdm.write(
                f"HTTP batch download completed: {successful} successful, {failed} failed\n"
            )

        total_wekeo = len(wekeo_tasks)
        total_http = len(http_tasks)
        tqdm_module.tqdm.write(
            f"Batch download completed: {total_wekeo} WEKEO files, {total_http} HTTP files\n"
        )

    def download_from_geopackage(self, geopackage_path: Path, output_dir: Path) -> None:
        """Download all files listed in a geopackage."""
        logger.info(f"Starting download from geopackage: {geopackage_path}")

        # Load geopackage
        try:
            gdf = gpd.read_file(geopackage_path, layer="clms_downloads")
        except Exception as e:
            logger.error(f"Error reading geopackage: {e}")
            raise

        # Initialize session stats
        self.session_stats["total_files"] = len(gdf)
        self.session_stats["start_time"] = time.time()

        # Calculate total expected bytes for progress bar
        total_expected_bytes = sum(row.get("file_size", 0) for _, row in gdf.iterrows())
        logger.info(
            f"Expected total download size: {total_expected_bytes / (1024 * 1024):.1f} MB"
        )

        # Prepare download tasks
        download_tasks = []
        for _, row in gdf.iterrows():
            url = row["download_url"]
            filename = row["filename"]
            checksum = row.get("checksum", "")

            output_path = output_dir / filename

            # Skip if file already exists and checksum matches
            if output_path.exists() and checksum:
                if self._verify_existing_file_checksum(output_path, checksum):
                    tqdm_module.tqdm.write(
                        f"Skipping {filename} (already exists with correct checksum)\n"
                    )
                    self.session_stats["downloaded_files"] = (
                        self.session_stats["downloaded_files"] or 0
                    ) + 1
                    # Update progress bar for skipped files
                    file_size = row.get("file_size", 0)
                    if file_size > 0:
                        # We'll update progress when the download batch starts
                        pass
                    continue

            # Prepare download metadata for WEKEO downloads
            download_metadata = {
                "checksum": checksum,
                "wekeo_choices": row.get("wekeo_choices", ""),
                "download_method": row.get("download_method", "direct"),
                "file_size": row.get("file_size", 0),
                # Could add bbox, start_date, end_date from user input later
            }

            download_tasks.append((url, output_path, download_metadata))

        if not download_tasks:
            logger.info("All files already downloaded")
            return

        # Calculate expected bytes for remaining downloads
        remaining_bytes = 0
        skipped_bytes = 0

        for url, output_path, metadata in download_tasks:
            # Try to get file size from metadata or estimate
            if "file_size" in metadata:
                remaining_bytes += metadata["file_size"]
            else:
                # Find file size from geopackage row
                for _, row in gdf.iterrows():
                    if row["download_url"] == url:
                        remaining_bytes += row.get("file_size", 0)
                        break

        # Calculate bytes for skipped files
        for _, row in gdf.iterrows():
            filename = row["filename"]
            output_path = output_dir / filename
            checksum = row.get("checksum", "")
            if output_path.exists() and checksum:
                if self._verify_existing_file_checksum(output_path, checksum):
                    skipped_bytes += row.get("file_size", 0)

        # Run downloads with progress bar
        logger.info(f"Starting download of {len(download_tasks)} files")

        with tqdm(
            total=remaining_bytes + skipped_bytes,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc="Downloading",
            ncols=80,
            initial=skipped_bytes,  # Start with skipped files already in progress
        ) as progress_bar:
            # Use asyncio to run the download batch
            try:
                asyncio.run(self.download_batch(download_tasks, progress_bar))
            except Exception as e:
                logger.error(f"Error during batch download: {e}")
                raise

        # Log final statistics
        self._log_session_stats()

    def _log_session_stats(self) -> None:
        """Log download session statistics."""
        if self.session_stats["start_time"]:
            duration = time.time() - self.session_stats["start_time"]

            logger.info("Download session complete:")
            logger.info(f"  Total files: {self.session_stats['total_files']}")
            logger.info(f"  Downloaded: {self.session_stats['downloaded_files']}")
            logger.info(f"  Failed: {self.session_stats['failed_files']}")
            logger.info(f"  Total bytes: {self.session_stats['total_bytes']:,}")
            logger.info(f"  Duration: {duration:.1f} seconds")

            if duration > 0:
                total_bytes = self.session_stats["total_bytes"] or 0
                rate = total_bytes / duration / 1024 / 1024
                logger.info(f"  Average rate: {rate:.1f} MB/s")
