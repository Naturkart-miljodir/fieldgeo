"""File handling utilities for CDSE product downloads.

Provides file operations including path generation, checksum verification,
and temporary file cleanup functionality.
"""

from datetime import datetime
import hashlib
from pathlib import Path
import re

import aiofiles
from loguru import logger

from cdse_download.config import DownloadManagerConfig
from cdse_download.config import StorageConfig
from cdse_download.models.types import CDSEProduct


class FileHandler:
    """Handles file operations for CDSE product downloads."""

    def __init__(
        self,
        storage_config: StorageConfig,
        download_config: DownloadManagerConfig,
    ):
        """Initialize file handler.

        Args:
            storage_config: Storage configuration
            download_config: Download configuration
        """
        self.storage_config = storage_config
        self.download_config = download_config

    def _sanitize_path_component(self, component: str) -> str:
        """Sanitize a path component to prevent directory traversal attacks.

        Args:
            component: Path component to sanitize

        Returns:
            Sanitized path component safe for use in file paths
        """
        if not component:
            return "unknown"

        # Remove or replace dangerous characters and sequences
        sanitized = component

        # Remove path traversal sequences
        sanitized = re.sub(r"\.\.+[/\\]", "", sanitized)
        sanitized = re.sub(r"[/\\]\.\.+", "", sanitized)
        sanitized = re.sub(r"^\.\.+", "", sanitized)
        sanitized = re.sub(r"\.\.+$", "", sanitized)

        # Remove absolute path indicators
        sanitized = re.sub(r"^[/\\]+", "", sanitized)

        # Remove or replace other dangerous characters
        # Keep alphanumeric, hyphens, underscores, and dots
        sanitized = re.sub(r"[^a-zA-Z0-9\-_.\s]", "_", sanitized)

        # Remove multiple consecutive dots (but allow single dots for extensions)
        sanitized = re.sub(r"\.{2,}", ".", sanitized)

        # Trim whitespace and replace spaces with underscores
        sanitized = sanitized.strip().replace(" ", "_")

        # Ensure the result is not empty and not just dots
        if not sanitized or sanitized == "." or sanitized == "..":
            sanitized = "unknown"

        # Limit length to reasonable size
        if len(sanitized) > 255:
            sanitized = sanitized[:255]

        return sanitized

    def generate_file_path(self, product: CDSEProduct) -> Path:
        """Generate file path for product based on storage configuration.

        Args:
            product: Product to generate path for

        Returns:
            Generated file path

        Raises:
            ValueError: If the generated path would escape the base directory
        """
        base_path = Path(self.storage_config.base_path).resolve()

        # Organize by configuration with sanitized path components
        if self.storage_config.organize_by == "collection":
            sanitized_collection = self._sanitize_path_component(product.collection)
            base_path = base_path / sanitized_collection
        elif self.storage_config.organize_by == "date":
            date_str = product.sensing_time.strftime("%Y/%m/%d")
            base_path = base_path / date_str
        elif self.storage_config.organize_by == "platform":
            sanitized_platform = self._sanitize_path_component(product.platform)
            base_path = base_path / sanitized_platform

        # Generate filename using pattern with sanitized components
        filename = self.storage_config.filename_pattern.format(
            platform=self._sanitize_path_component(product.platform),
            instrument=self._sanitize_path_component(product.instrument),
            product_type=self._sanitize_path_component(product.product_type),
            sensing_date=product.sensing_time.strftime("%Y%m%d"),
            processing_level=self._sanitize_path_component(product.processing_level),
            product_id=self._sanitize_path_component(product.id),
        )

        # Ensure we have an extension
        if not filename.endswith((".zip", ".tar", ".tar.gz", ".nc", ".tif", ".tiff")):
            # Try to get extension from download URL or use .zip as default
            original_name = Path(product.download_url).name
            if "." in original_name:
                extension = "." + original_name.split(".")[-1]
                filename += extension
            else:
                filename += ".zip"

        # Construct the final path
        final_path = base_path / filename

        # Security check: ensure the final path is within the base directory
        try:
            resolved_final_path = final_path.resolve()
            base_resolved = Path(self.storage_config.base_path).resolve()
            resolved_final_path.relative_to(base_resolved)
        except ValueError as e:
            logger.error(
                f"Path traversal attempt detected: {final_path} would escape base directory {base_resolved}"
            )
            raise ValueError(
                f"Generated path would escape base directory: {final_path}"
            ) from e

        # Create subdirectories if configured (after security check)
        if self.storage_config.create_subdirs:
            final_path.parent.mkdir(parents=True, exist_ok=True)

        return final_path

    def get_temp_file_path(self, destination: Path) -> Path:
        """Get temporary file path for download.

        Args:
            destination: Final destination path

        Returns:
            Temporary file path
        """
        return destination.with_suffix(
            destination.suffix + self.download_config.temp_suffix,
        )

    async def check_existing_file(
        self, file_path: Path, expected_checksum: str | None = None
    ) -> bool:
        """Check if file exists and optionally verify checksum.

        Args:
            file_path: Path to file
            expected_checksum: Expected checksum (optional)

        Returns:
            True if file exists and is valid
        """
        if not file_path.exists():
            return False

        # If checksum verification is disabled, just check existence
        if not self.download_config.verify_checksums or not expected_checksum:
            return True

        # Verify checksum
        try:
            return await self.verify_checksum(file_path, expected_checksum)
        except Exception as e:
            logger.warning(f"Checksum verification failed for {file_path}: {e}")
            return False

    async def verify_checksum(
        self,
        file_path: Path,
        expected_checksum: str,
        algorithm: str = "md5",
    ) -> bool:
        """Verify file checksum.

        Args:
            file_path: Path to file to verify
            expected_checksum: Expected checksum value
            algorithm: Hash algorithm (md5, sha1, sha256)

        Returns:
            True if checksum matches
        """
        try:
            hash_func = getattr(hashlib, algorithm.lower())()

            async with aiofiles.open(file_path, "rb") as f:
                while chunk := await f.read(self.download_config.chunk_size):
                    hash_func.update(chunk)

            calculated_checksum = hash_func.hexdigest()
            return calculated_checksum.lower() == expected_checksum.lower()

        except Exception as e:
            logger.warning(f"Checksum verification failed: {e}")
            return False

    def cleanup_temp_files(self, max_age_hours: int = 24) -> int:
        """Clean up old temporary download files.

        Args:
            max_age_hours: Maximum age of temp files to keep

        Returns:
            Number of files cleaned up
        """
        cleanup_count = 0
        base_path = Path(self.storage_config.base_path)
        temp_pattern = f"*{self.download_config.temp_suffix}"

        try:
            for temp_file in base_path.rglob(temp_pattern):
                if temp_file.is_file():
                    age_hours = (
                        datetime.now().timestamp() - temp_file.stat().st_mtime
                    ) / 3600

                    if age_hours > max_age_hours:
                        temp_file.unlink()
                        cleanup_count += 1
                        logger.debug(f"Cleaned up temp file: {temp_file}")

        except Exception as e:
            logger.warning(f"Error during temp file cleanup: {e}")

        return cleanup_count

    def get_resume_position(self, temp_file: Path) -> int:
        """Get resume position from temporary file.

        Args:
            temp_file: Temporary file path

        Returns:
            Resume position in bytes
        """
        if not temp_file.exists():
            return 0

        if not self.download_config.resume_downloads:
            return 0

        try:
            return temp_file.stat().st_size
        except Exception as e:
            logger.warning(f"Could not get resume position: {e}")
            return 0

    def ensure_directory_exists(self, file_path: Path) -> None:
        """Ensure directory exists for file path.

        Args:
            file_path: File path to create directory for
        """
        file_path.parent.mkdir(parents=True, exist_ok=True)

    def move_temp_to_final(self, temp_file: Path, final_file: Path) -> None:
        """Move temporary file to final destination.

        Args:
            temp_file: Temporary file path
            final_file: Final destination path
        """
        try:
            temp_file.rename(final_file)
        except Exception as e:
            logger.error(f"Failed to move temp file to final destination: {e}")
            raise

    def cleanup_failed_download(self, destination: Path) -> None:
        """Clean up files from failed download.

        Args:
            destination: Destination file path
        """
        try:
            # Remove final file if it exists
            if destination.exists():
                destination.unlink()

            # Remove temp file if it exists
            temp_file = self.get_temp_file_path(destination)
            if temp_file.exists():
                temp_file.unlink()

        except Exception as e:
            logger.warning(f"Error cleaning up failed download: {e}")

    # Synchronous versions of async methods

    def check_existing_file_sync(
        self, file_path: Path, expected_checksum: str | None = None
    ) -> bool:
        """Check if file exists and optionally verify checksum (synchronous).

        Args:
            file_path: Path to file
            expected_checksum: Expected checksum (optional)

        Returns:
            True if file exists and is valid
        """
        if not file_path.exists():
            return False

        # If checksum verification is disabled, just check existence
        if not self.download_config.verify_checksums or not expected_checksum:
            return True

        # Verify checksum
        try:
            return self.verify_checksum_sync(file_path, expected_checksum)
        except Exception as e:
            logger.warning(f"Checksum verification failed for {file_path}: {e}")
            return False

    def verify_checksum_sync(
        self,
        file_path: Path,
        expected_checksum: str,
        algorithm: str = "md5",
    ) -> bool:
        """Verify file checksum (synchronous).

        Args:
            file_path: Path to file to verify
            expected_checksum: Expected checksum value
            algorithm: Hash algorithm (md5, sha1, sha256)

        Returns:
            True if checksum matches
        """
        try:
            hash_func = getattr(hashlib, algorithm.lower())()

            with open(file_path, "rb") as f:
                while chunk := f.read(self.download_config.chunk_size):
                    hash_func.update(chunk)

            calculated_checksum = hash_func.hexdigest()
            return calculated_checksum.lower() == expected_checksum.lower()

        except Exception as e:
            logger.warning(f"Checksum verification failed: {e}")
            return False
