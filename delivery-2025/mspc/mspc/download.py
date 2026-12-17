"""Direct download manager with progress tracking for STAC items.

This module provides the MspcDownloader class for downloading STAC items and assets
with parallel processing, progress bars, and resume capability as specified in section 2.4.
"""

import httpx
from tqdm import tqdm
from pathlib import Path
import pystac
from concurrent.futures import ThreadPoolExecutor, as_completed
from loguru import logger
import re
from datetime import datetime

from .exceptions import MspcDownloadError


class MspcDownloader:
    """Direct download manager with progress tracking using httpx and tqdm.

    This class handles downloading STAC items and their assets with features including:
    - Parallel downloads with configurable concurrency
    - Progress tracking with tqdm bars (leave=False as required)
    - Resume capability for interrupted downloads
    - Standardized naming conventions
    - httpx for HTTP requests (as required by specification)

    Examples:
        Basic usage:
        >>> downloader = MspcDownloader()
        >>> files = downloader.download_item(item, Path("./downloads"))

        High-performance downloads:
        >>> downloader = MspcDownloader(max_workers=8, chunk_size=16384)
        >>> files = downloader.download_collection(items, Path("./downloads"))

        Streaming to memory:
        >>> data = downloader.stream_to_memory(item, ["B04", "B03"])
    """

    def __init__(
        self,
        max_workers: int = 4,
        chunk_size: int = 8192,
        overwrite: bool = False,
        resume: bool = True,
        skip_existing: bool = False,
    ):
        """Initialize downloader with parallelization and download control settings.

        Args:
            max_workers: Maximum concurrent downloads (default 4).
            chunk_size: Download chunk size in bytes (default 8192).
            overwrite: Force redownload of existing files (default False).
            resume: Enable smart resume for partial downloads (default True).
            skip_existing: Skip existing files with size verification (default False).

        Examples:
            >>> # Default settings
            >>> downloader = MspcDownloader()

            >>> # High-performance configuration
            >>> downloader = MspcDownloader(max_workers=8, chunk_size=32768)

            >>> # Force overwrite existing files
            >>> downloader = MspcDownloader(overwrite=True)

            >>> # Skip existing files with verification
            >>> downloader = MspcDownloader(skip_existing=True, resume=False)
        """
        self.max_workers = max_workers
        self.chunk_size = chunk_size
        self.overwrite = overwrite
        self.resume = resume
        self.skip_existing = skip_existing

        logger.debug(
            f"Initialized MspcDownloader: {max_workers} workers, {chunk_size} bytes chunks, "
            f"overwrite={overwrite}, resume={resume}, skip_existing={skip_existing}"
        )

    def download_item(
        self,
        item: pystac.Item,
        output_dir: Path,
        assets: list[str] | None = None,
        filename_prefix: str = "mspc",
        format: str = "geotiff",
        location_name: str | None = None,
        naming_convention: str = "{collection}_{date}_{location}_{item_id}_{asset}",
    ) -> list[Path]:
        """Download single STAC item using httpx.

        Args:
            item: STAC item to download.
            output_dir: Directory to save downloaded files.
            assets: List of asset names to download (None for all available).
            filename_prefix: Prefix for generated filenames (legacy parameter).
            format: Output format hint ("geotiff", "zarr", "netcdf").
            location_name: Location name for filename generation.
            naming_convention: Filename pattern with placeholders.

        Returns:
            List of paths to downloaded files.

        Raises:
            MspcDownloadError: If download fails.

        Examples:
            >>> # Download all assets
            >>> files = downloader.download_item(item, Path("./downloads"))

            >>> # Download specific assets with custom naming
            >>> files = downloader.download_item(
            ...     item,
            ...     Path("./downloads"),
            ...     assets=["B04", "B03", "B02"],
            ...     location_name="oslo"
            ... )
        """
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Determine which assets to download
            available_assets = list(item.assets.keys())
            if assets is None:
                target_assets = available_assets
            else:
                # Filter for requested assets that exist
                target_assets = [asset for asset in assets if asset in available_assets]
                if not target_assets:
                    logger.warning(
                        f"None of the requested assets {assets} found in item {item.id}"
                    )
                    return []

            logger.info(f"Downloading {len(target_assets)} assets from item {item.id}")

            downloaded_files = []

            # Download each asset with progress bar
            # Truncate item ID for cleaner display
            item_display = item.id[:20] + "..." if len(item.id) > 20 else item.id

            with tqdm(
                total=len(target_assets),
                desc=f"Assets for {item_display}",
                unit="asset",
                leave=False,
            ) as asset_pbar:
                for i, asset_name in enumerate(target_assets, 1):
                    # Update progress bar description with current asset
                    asset_pbar.set_description(
                        f"Assets [{i}/{len(target_assets)}]: {asset_name}"
                    )

                    asset = item.assets[asset_name]

                    # Generate filename using naming convention
                    filename = self._generate_filename(
                        item, asset_name, naming_convention, location_name, format
                    )

                    output_path = output_dir / filename

                    try:
                        # Download the asset
                        was_downloaded = self._download_with_progress(
                            asset.href, output_path
                        )
                        if was_downloaded:
                            downloaded_files.append(output_path)
                            logger.debug(f"Downloaded asset {asset_name}")
                        else:
                            logger.debug(f"Skipped asset {asset_name} (already exists)")

                    except KeyboardInterrupt:
                        # Don't catch Ctrl+C - let it propagate for proper cleanup
                        # Clean up the current partial file if it exists
                        if output_path.exists():
                            try:
                                file_size = output_path.stat().st_size
                                output_path.unlink()
                                logger.warning(
                                    f"Download interrupted, cleaned up partial file: {output_path.name} ({file_size} bytes)"
                                )
                            except Exception:
                                pass
                        raise  # Re-raise KeyboardInterrupt
                    except Exception as e:
                        # Clean up partial file on other errors too
                        if output_path.exists():
                            try:
                                file_size = output_path.stat().st_size
                                output_path.unlink()
                                logger.warning(
                                    f"Download failed, cleaned up partial file: {output_path.name} ({file_size} bytes)"
                                )
                            except Exception:
                                pass
                        logger.error(f"Failed to download asset {asset_name}: {e}")
                        # Continue with other assets rather than failing completely

                    # Update progress bar
                    asset_pbar.update(1)

            logger.info(f"Successfully downloaded {len(downloaded_files)} files")
            return downloaded_files

        except Exception as e:
            error_msg = f"Failed to download item {item.id}: {e}"
            logger.error(error_msg)
            raise MspcDownloadError(error_msg) from e

    def download_collection(
        self,
        items: pystac.ItemCollection,
        output_dir: Path,
        assets: list[str] | None = None,
        filename_prefix: str = "mspc",
        format: str = "geotiff",
        location_name: str | None = None,
        naming_convention: str = "{collection}_{date}_{location}_{item_id}_{asset}",
    ) -> list[Path]:
        """Download multiple items with tqdm progress tracking.

        REQUIRED: Uses tqdm with leave=False for progress bars as specified.

        Args:
            items: Collection of STAC items to download.
            output_dir: Directory to save downloaded files.
            assets: List of asset names to download (None for all available).
            filename_prefix: Prefix for generated filenames (legacy parameter).
            format: Output format hint ("geotiff", "zarr", "netcdf").
            location_name: Location name for filename generation.
            naming_convention: Filename pattern with placeholders.

        Returns:
            List of paths to downloaded files.

        Raises:
            MspcDownloadError: If collection download fails.

        Examples:
            >>> # Download all items in collection
            >>> files = downloader.download_collection(items, Path("./downloads"))

            >>> # Parallel download with progress tracking
            >>> files = downloader.download_collection(
            ...     items,
            ...     Path("./downloads"),
            ...     assets=["B04", "B08"],
            ...     location_name="study_area"
            ... )
        """
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            if not items:
                logger.warning("No items to download")
                return []

            logger.info(
                f"Starting download of {len(items)} items using {self.max_workers} workers"
            )

            all_downloaded_files = []

            # Use ThreadPoolExecutor for parallel downloads
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # Submit all download tasks
                future_to_item = {
                    executor.submit(
                        self.download_item,
                        item,
                        output_dir,
                        assets,
                        filename_prefix,
                        format,
                        location_name,
                        naming_convention,
                    ): item
                    for item in items
                }

                # Process completed downloads with progress bar
                # REQUIRED: tqdm with leave=False as per specification
                with tqdm(
                    total=len(items),
                    desc="Downloading items",
                    unit="items",
                    leave=False,  # REQUIRED: leave=False
                ) as pbar:
                    for future in as_completed(future_to_item):
                        item = future_to_item[future]
                        try:
                            downloaded_files = future.result()
                            all_downloaded_files.extend(downloaded_files)
                            pbar.set_postfix(
                                {
                                    "item": item.id[:20] + "..."
                                    if len(item.id) > 20
                                    else item.id,
                                    "files": len(downloaded_files),
                                }
                            )
                        except Exception as e:
                            logger.error(f"Failed to download item {item.id}: {e}")
                            # Continue with other items
                        finally:
                            pbar.update(1)

            logger.info(
                f"Collection download completed: {len(all_downloaded_files)} files total"
            )
            return all_downloaded_files

        except Exception as e:
            error_msg = f"Failed to download collection: {e}"
            logger.error(error_msg)
            raise MspcDownloadError(error_msg) from e

    def _download_with_progress(self, url: str, output_path: Path) -> bool:
        """Download single file with progress bar and smart resume.

        REQUIRED: Uses httpx for HTTP requests and tqdm(leave=False) for progress
        as specified in section 2.4.

        Args:
            url: URL to download from.
            output_path: Local path to save the file.

        Returns:
            True if file was downloaded, False if skipped.

        Raises:
            MspcDownloadError: If download fails.
        """
        try:
            # Verify existing file and prepare download parameters
            start_pos, mode, headers = self._verify_and_prepare_download(
                url, output_path
            )

            # Check if we should skip this file
            if start_pos == -1:
                logger.debug(f"Skipping {output_path.name}")
                return False

            # mode should never be None here since we didn't skip
            assert mode is not None, (
                "File mode should not be None for non-skipped files"
            )
            logger.debug(f"Starting download: start_pos={start_pos}, mode={mode}")

            # REQUIRED: Use httpx for HTTP requests (no requests/urllib allowed)
            restart_needed = False
            expected_total_size = None

            with httpx.stream("GET", url, headers=headers, timeout=300.0) as response:
                response.raise_for_status()

                # Handle server response to range requests
                if headers.get("Range") and response.status_code == 200:
                    # Server doesn't support resume (returned full file instead of range)
                    logger.debug(
                        "Server returned full file instead of range, restarting download"
                    )
                    restart_needed = True
                elif response.status_code == 416:
                    # Range not satisfiable - check if file is actually complete
                    if output_path.exists():
                        local_size = output_path.stat().st_size
                        # Get expected file size from Content-Range header or make a fresh HEAD request
                        expected_size = None
                        content_range = response.headers.get("content-range")
                        if content_range:
                            # Parse Content-Range header: "bytes */1234"
                            match = re.search(r"\*/(\d+)", content_range)
                            if match:
                                expected_size = int(match.group(1))

                        if expected_size and local_size == expected_size:
                            logger.debug(
                                f"Range not satisfiable, file is complete ({local_size} bytes)"
                            )
                            return False
                        else:
                            # File exists but wrong size - delete and restart
                            logger.warning(
                                f"Range not satisfiable, file incomplete ({local_size} bytes), restarting"
                            )
                            output_path.unlink()
                            restart_needed = True
                    else:
                        raise MspcDownloadError(f"Range not satisfiable for {url}")

                if not restart_needed:
                    # Continue with normal download
                    if headers.get("Range") and response.status_code == 206:
                        logger.debug("Resume request accepted by server")

                    # Get total file size
                    content_length = response.headers.get("content-length")
                    if content_length:
                        if start_pos > 0:
                            # For resumed downloads, content-length is the remaining size
                            total_size = int(content_length) + start_pos
                            expected_total_size = total_size
                        else:
                            total_size = int(content_length)
                            expected_total_size = total_size
                    else:
                        total_size = 0
                        logger.debug("Content-Length header not available")

                    # REQUIRED: Use tqdm with leave=False for progress bars
                    with open(output_path, mode) as f:
                        with tqdm(
                            total=total_size,
                            initial=start_pos,
                            unit="B",
                            unit_scale=True,
                            desc=output_path.name,
                            leave=False,  # REQUIRED: leave=False
                        ) as pbar:
                            for chunk in response.iter_bytes(
                                chunk_size=self.chunk_size
                            ):
                                if chunk:  # Filter out keep-alive chunks
                                    f.write(chunk)
                                    pbar.update(len(chunk))

            # Handle restart case (server doesn't support resume)
            if restart_needed:
                logger.debug("Restarting download without range header")
                start_pos = 0
                mode = "wb"
                headers = {}

                with httpx.stream(
                    "GET", url, headers=headers, timeout=300.0
                ) as response:
                    response.raise_for_status()

                    # Get total file size for fresh download
                    content_length = response.headers.get("content-length")
                    total_size = int(content_length) if content_length else 0
                    expected_total_size = total_size

                    # REQUIRED: Use tqdm with leave=False for progress bars
                    with open(output_path, mode) as f:
                        with tqdm(
                            total=total_size,
                            initial=0,
                            unit="B",
                            unit_scale=True,
                            desc=output_path.name,
                            leave=False,  # REQUIRED: leave=False
                        ) as pbar:
                            for chunk in response.iter_bytes(
                                chunk_size=self.chunk_size
                            ):
                                if chunk:  # Filter out keep-alive chunks
                                    f.write(chunk)
                                    pbar.update(len(chunk))

            # Verify file was downloaded successfully
            if not output_path.exists():
                raise MspcDownloadError(f"File not created: {output_path}")

            file_size = output_path.stat().st_size
            if file_size == 0:
                # Clean up empty file
                output_path.unlink()
                logger.warning(f"Downloaded file was empty, cleaned up: {output_path}")
                raise MspcDownloadError(f"Downloaded file is empty: {output_path}")

            # Validate file size matches expected content length
            if expected_total_size and expected_total_size > 0:
                if file_size != expected_total_size:
                    # File size mismatch - incomplete download
                    output_path.unlink()
                    logger.warning(
                        f"Downloaded file incomplete ({file_size}/{expected_total_size} bytes), "
                        f"cleaned up: {output_path.name}"
                    )
                    raise MspcDownloadError(
                        f"Downloaded file incomplete: expected {expected_total_size} bytes, "
                        f"got {file_size} bytes for {output_path.name}"
                    )

            logger.debug(f"Successfully downloaded {file_size} bytes to {output_path}")
            return True

        except MspcDownloadError:
            # Re-raise our custom errors
            raise
        except Exception as e:
            # Clean up partially downloaded file on any error (Ctrl+C, network issues, etc.)
            if output_path.exists():
                try:
                    file_size = output_path.stat().st_size
                    output_path.unlink()
                    logger.warning(
                        f"Download interrupted ({file_size} bytes), cleaned up partial file: {output_path.name}"
                    )
                except Exception:
                    # Failed to clean up, but don't mask the original error
                    pass
            error_msg = f"Failed to download {url}: {e}"
            logger.error(error_msg)
            raise MspcDownloadError(error_msg) from e

    def stream_to_memory(
        self, item: pystac.Item, assets: list[str]
    ) -> dict[str, bytes]:
        """Stream data to memory for processing using httpx.

        Args:
            item: STAC item containing assets to stream.
            assets: List of asset names to stream into memory.

        Returns:
            Dictionary mapping asset names to their binary content.

        Raises:
            MspcDownloadError: If streaming fails.

        Examples:
            >>> # Stream multiple assets into memory
            >>> data = downloader.stream_to_memory(item, ["B04", "B03", "B02"])
            >>> red_band_data = data["B04"]
        """
        try:
            logger.debug(
                f"Streaming {len(assets)} assets from item {item.id} to memory"
            )

            streamed_data = {}

            for asset_name in assets:
                if asset_name not in item.assets:
                    logger.warning(f"Asset {asset_name} not found in item {item.id}")
                    continue

                asset = item.assets[asset_name]
                url = asset.href

                logger.debug(f"Streaming asset {asset_name} from {url}")

                # REQUIRED: Use httpx for HTTP requests
                with httpx.stream("GET", url, timeout=300.0) as response:
                    response.raise_for_status()

                    # Read all content into memory
                    content = b""
                    total_size = int(response.headers.get("content-length", 0))

                    # REQUIRED: Use tqdm with leave=False
                    with tqdm(
                        total=total_size,
                        unit="B",
                        unit_scale=True,
                        desc=f"Streaming {asset_name}",
                        leave=False,  # REQUIRED: leave=False
                    ) as pbar:
                        for chunk in response.iter_bytes(chunk_size=self.chunk_size):
                            if chunk:
                                content += chunk
                                pbar.update(len(chunk))

                    streamed_data[asset_name] = content
                    logger.debug(
                        f"Streamed {len(content)} bytes for asset {asset_name}"
                    )

            logger.info(f"Successfully streamed {len(streamed_data)} assets to memory")
            return streamed_data

        except Exception as e:
            error_msg = f"Failed to stream assets to memory: {e}"
            logger.error(error_msg)
            raise MspcDownloadError(error_msg) from e

    def _generate_filename(
        self,
        item: pystac.Item,
        asset_name: str,
        naming_convention: str,
        location_name: str | None = None,
        format_hint: str = "geotiff",
    ) -> str:
        """Generate filename using naming convention from section 4.2.4.

        Default pattern: {collection}_{date}_{location}_{item_id}_{asset}.{ext}

        Args:
            item: STAC item being downloaded.
            asset_name: Name of the asset being downloaded.
            naming_convention: Filename pattern with placeholders.
            location_name: Optional location name for the filename.
            format_hint: Output format for extension determination.

        Returns:
            Generated filename string.
        """
        try:
            # Extract date from item (prefer datetime, fallback to properties)
            date_str = "unknown"
            if item.datetime:
                date_str = item.datetime.strftime("%Y%m%d")
            elif "datetime" in item.properties:
                try:
                    dt = datetime.fromisoformat(
                        item.properties["datetime"].replace("Z", "+00:00")
                    )
                    date_str = dt.strftime("%Y%m%d")
                except Exception:
                    logger.debug(f"Could not parse datetime from item {item.id}")

            # Determine file extension based on format hint or asset
            ext = "tif"  # Default
            if format_hint == "zarr":
                ext = "zarr"
            elif format_hint == "netcdf":
                ext = "nc"
            elif asset_name.lower().endswith((".jpg", ".jpeg")):
                ext = "jpg"
            elif asset_name.lower().endswith(".png"):
                ext = "png"

            # Prepare replacement values
            replacements = {
                "collection": item.collection_id or "unknown",
                "date": date_str,
                "location": location_name or "area",
                "item_id": item.id,
                "asset": asset_name,
                "ext": ext,
            }

            # Apply naming convention
            filename = naming_convention
            for placeholder, value in replacements.items():
                filename = filename.replace(f"{{{placeholder}}}", str(value))

            # Add extension if not already present
            if not filename.endswith(f".{ext}"):
                filename = f"{filename}.{ext}"

            # Sanitize filename for filesystem compatibility
            filename = self._sanitize_filename(filename)

            logger.debug(f"Generated filename: {filename}")
            return filename

        except Exception:
            # Fallback to simple naming if generation fails
            safe_item_id = self._sanitize_filename(item.id)
            safe_asset = self._sanitize_filename(asset_name)
            fallback = f"{safe_item_id}_{safe_asset}.tif"
            logger.warning(f"Filename generation failed, using fallback: {fallback}")
            return fallback

    def _verify_and_prepare_download(
        self, url: str, output_path: Path
    ) -> tuple[int, str | None, dict]:
        """Verify existing file and prepare download parameters.

        Args:
            url: URL to download from.
            output_path: Local path where file will be saved.

        Returns:
            Tuple of (start_position, file_mode, headers)
            start_position: -1 indicates skip file, 0 means start from beginning, >0 means resume
            file_mode: "wb" for write, "ab" for append, None if skipping
            headers: HTTP headers to include in request

        Raises:
            MspcDownloadError: For various error conditions.
        """
        try:
            # Get remote file size via HEAD request
            remote_size = 0
            accepts_ranges = False

            try:
                with httpx.Client() as client:
                    head_response = client.head(url, timeout=30.0)
                    head_response.raise_for_status()
                    remote_size = int(head_response.headers.get("content-length", 0))
                    accepts_ranges = (
                        head_response.headers.get("accept-ranges", "none").lower()
                        != "none"
                    )
                    logger.debug(
                        f"Remote file size: {remote_size}, accepts ranges: {accepts_ranges}"
                    )
            except Exception as e:
                logger.debug(
                    f"HEAD request failed: {e}, will discover size during download"
                )
                remote_size = 0
                accepts_ranges = False

            # If file doesn't exist, start fresh download
            if not output_path.exists():
                logger.debug("File doesn't exist, starting fresh download")
                return (0, "wb", {})

            local_size = output_path.stat().st_size
            logger.debug(f"Local file size: {local_size}")

            # Handle overwrite mode
            if self.overwrite:
                logger.debug("Overwrite mode: deleting existing file")
                output_path.unlink()
                return (0, "wb", {})

            # Handle skip-existing mode
            if self.skip_existing:
                if remote_size > 0:
                    if local_size == remote_size:
                        logger.debug("Skip mode: file sizes match, skipping")
                        return (-1, None, {})  # -1 indicates skip
                    else:
                        raise MspcDownloadError(
                            f"Size mismatch for {output_path.name}: "
                            f"local={local_size} bytes, remote={remote_size} bytes"
                        )
                else:
                    # Can't verify size, assume it's correct
                    logger.debug(
                        "Skip mode: remote size unknown, assuming file is correct"
                    )
                    return (-1, None, {})

            # Handle resume mode
            if self.resume:
                # Check for size issues
                if remote_size > 0:
                    if local_size > remote_size:
                        raise MspcDownloadError(
                            f"Local file larger than remote for {output_path.name}: "
                            f"local={local_size} bytes, remote={remote_size} bytes"
                        )
                    elif local_size == remote_size:
                        logger.debug("Resume mode: file already complete, skipping")
                        return (-1, None, {})  # File is complete

                # Check if server supports ranges for resume
                if not accepts_ranges and remote_size > 0:
                    logger.warning(
                        f"Server doesn't support resume for {url}, restarting"
                    )
                    return (0, "wb", {})

                # Smart resume logic based on percentage downloaded
                if remote_size > 0 and local_size < remote_size * 0.1:
                    logger.debug(
                        f"Less than 10% downloaded ({local_size}/{remote_size}), restarting"
                    )
                    return (0, "wb", {})

                # Verify partial download for files >= 1000 bytes
                if local_size >= 1000 and remote_size > 0:
                    if self._verify_partial_download(
                        url, output_path, local_size, remote_size
                    ):
                        logger.debug(
                            f"Verification passed, resuming from byte {local_size}"
                        )
                        headers = {"Range": f"bytes={local_size}-"}
                        return (local_size, "ab", headers)
                    else:
                        logger.warning(
                            "Partial download verification failed, restarting from beginning"
                        )
                        return (0, "wb", {})
                else:
                    # File too small to verify or remote size unknown, just resume
                    logger.debug(
                        f"File too small to verify or remote size unknown, resuming from byte {local_size}"
                    )
                    headers = {"Range": f"bytes={local_size}-"}
                    return (local_size, "ab", headers)

            # Default fallback (shouldn't reach here normally)
            logger.debug("Fallback: starting fresh download")
            return (0, "wb", {})

        except MspcDownloadError:
            # Re-raise our custom errors
            raise
        except Exception as e:
            error_msg = f"Failed to prepare download for {output_path.name}: {e}"
            logger.error(error_msg)
            raise MspcDownloadError(error_msg) from e

    def _verify_partial_download(
        self, url: str, local_path: Path, local_size: int, remote_size: int
    ) -> bool:
        """Verify partial download by comparing overlap bytes.

        Downloads the last 1000 bytes of the partial file from the remote source
        and compares them with the last 1000 bytes of the local file.

        Args:
            url: URL of the remote file.
            local_path: Path to the local partial file.
            local_size: Size of the local partial file.
            remote_size: Expected size of the complete remote file.

        Returns:
            True if the overlap bytes match, False otherwise.
        """
        if local_size < 1000:
            return False  # Too small to verify reliably

        try:
            # Calculate verification range (last 1000 bytes of local file)
            verify_start = local_size - 1000
            verify_end = local_size - 1

            logger.debug(
                f"Verifying partial download: bytes {verify_start}-{verify_end}"
            )

            # Get verification bytes from remote
            headers = {"Range": f"bytes={verify_start}-{verify_end}"}
            with httpx.Client() as client:
                response = client.get(url, headers=headers, timeout=30.0)
                response.raise_for_status()

                if response.status_code != 206:
                    logger.debug(
                        "Server doesn't support range requests for verification"
                    )
                    return False

                remote_bytes = response.content

            # Read last 1000 bytes from local file
            with open(local_path, "rb") as f:
                f.seek(-1000, 2)  # Seek to 1000 bytes before end
                local_bytes = f.read(1000)

            matches = local_bytes == remote_bytes
            logger.debug(
                f"Partial download verification: {'passed' if matches else 'failed'}"
            )
            return matches

        except Exception as e:
            logger.debug(f"Partial download verification failed with error: {e}")
            return False

    def _sanitize_filename(self, filename: str) -> str:
        """Sanitize filename for filesystem compatibility.

        Args:
            filename: Raw filename to sanitize.

        Returns:
            Sanitized filename safe for filesystem use.
        """
        # Replace invalid characters with underscores
        invalid_chars = r'[<>:"/\\|?*]'
        sanitized = re.sub(invalid_chars, "_", filename)

        # Remove or replace other problematic characters
        sanitized = sanitized.replace(" ", "_")

        # Limit filename length (reserve space for extension)
        if len(sanitized) > 200:
            base = sanitized.rsplit(".", 1)[0][:190]
            ext = sanitized.rsplit(".", 1)[1] if "." in sanitized else "tif"
            sanitized = f"{base}.{ext}"

        return sanitized
