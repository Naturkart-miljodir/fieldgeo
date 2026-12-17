"""File handling utilities for CDSE data conversions.

This module provides utilities for handling CDSE data files, including
SAFE archive extraction, file operations, and temporary file management.
"""

import hashlib
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from collections.abc import Generator

import geopandas as gpd
from loguru import logger

from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEStorageError
from cdse_download.exceptions import CDSEValidationError


class FileHandler:
    """Utility class for file operations in CDSE conversions."""

    @staticmethod
    def extract_safe_archive(
        archive_path: Path, output_dir: Path | None = None
    ) -> Path:
        """Extract SAFE archive to specified directory.

        Args:
            archive_path: Path to SAFE archive (.zip file or directory)
            output_dir: Output directory (if None, extracts to same directory as archive)

        Returns:
            Path to extracted SAFE directory

        Raises:
            CDSEError: If extraction fails
            CDSEValidationError: If archive is invalid
        """
        if not archive_path.exists():
            raise CDSEError(f"Archive not found: {archive_path}")

        # If it's already a directory (unzipped SAFE), return as-is
        if archive_path.is_dir():
            if FileHandler.is_valid_safe_directory(archive_path):
                logger.debug(f"SAFE archive already extracted: {archive_path}")
                return archive_path
            raise CDSEValidationError(
                f"Invalid SAFE directory structure: {archive_path}"
            )

        # Set output directory
        if output_dir is None:
            output_dir = archive_path.parent
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        try:
            if archive_path.suffix.lower() == ".zip":
                extracted_path = FileHandler._extract_zip_archive(
                    archive_path, output_dir
                )
            else:
                raise CDSEValidationError(
                    f"Unsupported archive format: {archive_path.suffix}"
                )

            logger.info(f"Successfully extracted SAFE archive to: {extracted_path}")
            return extracted_path

        except Exception as e:
            raise CDSEError(f"Failed to extract SAFE archive: {e}") from e

    @staticmethod
    def _extract_zip_archive(zip_path: Path, output_dir: Path) -> Path:
        """Extract ZIP archive.

        Args:
            zip_path: Path to ZIP file
            output_dir: Output directory

        Returns:
            Path to extracted directory

        Raises:
            CDSEError: If extraction fails
        """
        try:
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                # Get the root directory name from the archive
                names = zip_ref.namelist()
                if not names:
                    raise CDSEError("Empty ZIP archive")

                # Find common root directory
                root_dirs = set()
                for name in names:
                    if "/" in name:
                        root_dirs.add(name.split("/")[0])
                    else:
                        root_dirs.add(name)

                if len(root_dirs) == 1:
                    root_dir = root_dirs.pop()
                    extracted_path = output_dir / root_dir
                else:
                    # Multiple root entries - create directory based on zip name
                    root_dir = zip_path.stem
                    extracted_path = output_dir / root_dir

                # Extract all files
                zip_ref.extractall(output_dir)

                # Validate extraction
                if not extracted_path.exists():
                    # Try to find the actual extracted directory
                    for item in output_dir.iterdir():
                        if item.is_dir() and item.name.endswith(".SAFE"):
                            extracted_path = item
                            break
                    else:
                        raise CDSEError(
                            f"Could not find extracted SAFE directory in {output_dir}"
                        )

                return extracted_path

        except zipfile.BadZipFile as e:
            raise CDSEError(f"Invalid ZIP archive: {e}") from e

    @staticmethod
    def is_valid_safe_directory(safe_path: Path) -> bool:
        """Check if directory is a valid SAFE archive.

        Args:
            safe_path: Path to potential SAFE directory

        Returns:
            True if valid SAFE directory
        """
        if not safe_path.is_dir():
            return False

        # Check for mandatory files/directories
        mandatory_items = ["manifest.safe"]
        for item in mandatory_items:
            if not (safe_path / item).exists():
                logger.debug(f"Missing mandatory SAFE item: {item}")
                return False

        # Check if it's a SAFE directory by name or content
        if safe_path.name.endswith(".SAFE") or (safe_path / "manifest.safe").exists():
            return True

        return False

    @staticmethod
    def find_data_files(
        safe_path: Path, extensions: list[str] | None = None
    ) -> list[Path]:
        """Find data files in SAFE archive.

        Args:
            safe_path: Path to SAFE directory
            extensions: List of file extensions to find (e.g., ['.jp2', '.tif'])

        Returns:
            List of data file paths

        Raises:
            CDSEValidationError: If SAFE directory is invalid
        """
        if not FileHandler.is_valid_safe_directory(safe_path):
            raise CDSEValidationError(f"Invalid SAFE directory: {safe_path}")

        if extensions is None:
            # Default data file extensions
            extensions = [".jp2", ".tif", ".tiff", ".nc", ".img"]

        data_files = []
        for ext in extensions:
            data_files.extend(safe_path.rglob(f"*{ext}"))
            data_files.extend(safe_path.rglob(f"*{ext.upper()}"))

        logger.debug(f"Found {len(data_files)} data files in {safe_path}")
        return sorted(data_files)

    @staticmethod
    def calculate_file_checksum(file_path: Path, algorithm: str = "md5") -> str:
        """Calculate checksum for a file.

        Args:
            file_path: Path to file
            algorithm: Hash algorithm (md5, sha1, sha256)

        Returns:
            Hexadecimal checksum string

        Raises:
            CDSEError: If checksum calculation fails
        """
        if not file_path.exists():
            raise CDSEError(f"File not found: {file_path}")

        try:
            if algorithm == "md5":
                hasher = hashlib.md5()  # noqa: S324
            elif algorithm == "sha1":
                hasher = hashlib.sha1()  # noqa: S324
            elif algorithm == "sha256":
                hasher = hashlib.sha256()
            else:
                raise ValueError(f"Unsupported hash algorithm: {algorithm}")

            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    hasher.update(chunk)

            checksum = hasher.hexdigest()
            logger.debug(f"Calculated {algorithm} checksum for {file_path}: {checksum}")
            return checksum

        except Exception as e:
            raise CDSEError(f"Failed to calculate checksum: {e}") from e

    @staticmethod
    def verify_file_integrity(
        file_path: Path, expected_checksum: str, algorithm: str = "md5"
    ) -> bool:
        """Verify file integrity using checksum.

        Args:
            file_path: Path to file
            expected_checksum: Expected checksum value
            algorithm: Hash algorithm used

        Returns:
            True if checksums match

        Raises:
            CDSEError: If verification fails
        """
        try:
            actual_checksum = FileHandler.calculate_file_checksum(file_path, algorithm)
            matches = actual_checksum.lower() == expected_checksum.lower()

            if matches:
                logger.debug(f"File integrity verified: {file_path}")
            else:
                logger.warning(
                    f"Checksum mismatch for {file_path}: expected {expected_checksum}, got {actual_checksum}"
                )

            return matches

        except Exception as e:
            raise CDSEError(f"File integrity verification failed: {e}") from e

    @staticmethod
    def get_file_info(file_path: Path) -> dict[str, Any]:
        """Get comprehensive file information.

        Args:
            file_path: Path to file

        Returns:
            Dictionary with file information

        Raises:
            CDSEError: If file information cannot be retrieved
        """
        if not file_path.exists():
            raise CDSEError(f"File not found: {file_path}")

        try:
            stat = file_path.stat()
            info = {
                "path": str(file_path),
                "name": file_path.name,
                "stem": file_path.stem,
                "suffix": file_path.suffix,
                "size_bytes": stat.st_size,
                "size_mb": stat.st_size / (1024 * 1024),
                "created_time": stat.st_ctime,
                "modified_time": stat.st_mtime,
                "is_file": file_path.is_file(),
                "is_dir": file_path.is_dir(),
            }

            # Add checksum if it's a file
            if file_path.is_file():
                info["md5_checksum"] = FileHandler.calculate_file_checksum(
                    file_path, "md5"
                )

            return info

        except Exception as e:
            raise CDSEError(f"Failed to get file info: {e}") from e

    @staticmethod
    def ensure_directory_exists(dir_path: Path, create_parents: bool = True) -> None:
        """Ensure directory exists, creating if necessary.

        Args:
            dir_path: Path to directory
            create_parents: Whether to create parent directories

        Raises:
            CDSEStorageError: If directory creation fails
        """
        try:
            dir_path.mkdir(parents=create_parents, exist_ok=True)
            logger.debug(f"Ensured directory exists: {dir_path}")

        except Exception as e:
            raise CDSEStorageError(f"Failed to create directory {dir_path}: {e}") from e

    @staticmethod
    def safe_move_file(
        source: Path, destination: Path, overwrite: bool = False
    ) -> None:
        """Safely move file to destination.

        Args:
            source: Source file path
            destination: Destination file path
            overwrite: Whether to overwrite existing files

        Raises:
            CDSEStorageError: If move operation fails
        """
        if not source.exists():
            raise CDSEStorageError(f"Source file not found: {source}")

        if destination.exists() and not overwrite:
            raise CDSEStorageError(
                f"Destination exists and overwrite=False: {destination}"
            )

        try:
            # Ensure destination directory exists
            FileHandler.ensure_directory_exists(destination.parent)

            # Move file
            shutil.move(str(source), str(destination))
            logger.debug(f"Moved file: {source} -> {destination}")

        except Exception as e:
            raise CDSEStorageError(f"Failed to move file: {e}") from e

    @staticmethod
    def safe_copy_file(
        source: Path, destination: Path, overwrite: bool = False
    ) -> None:
        """Safely copy file to destination.

        Args:
            source: Source file path
            destination: Destination file path
            overwrite: Whether to overwrite existing files

        Raises:
            CDSEStorageError: If copy operation fails
        """
        if not source.exists():
            raise CDSEStorageError(f"Source file not found: {source}")

        if destination.exists() and not overwrite:
            raise CDSEStorageError(
                f"Destination exists and overwrite=False: {destination}"
            )

        try:
            # Ensure destination directory exists
            FileHandler.ensure_directory_exists(destination.parent)

            # Copy file
            shutil.copy2(str(source), str(destination))
            logger.debug(f"Copied file: {source} -> {destination}")

        except Exception as e:
            raise CDSEStorageError(f"Failed to copy file: {e}") from e

    @staticmethod
    def cleanup_directory(
        dir_path: Path, keep_extensions: list[str] | None = None
    ) -> None:
        """Clean up directory by removing unwanted files.

        Args:
            dir_path: Directory to clean up
            keep_extensions: List of file extensions to keep (others will be removed)

        Raises:
            CDSEStorageError: If cleanup fails
        """
        if not dir_path.exists() or not dir_path.is_dir():
            return

        try:
            removed_count = 0
            for item in dir_path.rglob("*"):
                if item.is_file():
                    # Remove file if extension not in keep list
                    if (
                        keep_extensions is None
                        or item.suffix.lower() not in keep_extensions
                    ):
                        item.unlink()
                        removed_count += 1

            logger.debug(f"Cleaned up {removed_count} files from {dir_path}")

        except Exception as e:
            raise CDSEStorageError(f"Failed to cleanup directory: {e}") from e


class TemporaryFileManager:
    """Context manager for temporary file operations."""

    def __init__(self, prefix: str = "cdse_conversion_", suffix: str = ""):
        """Initialize temporary file manager.

        Args:
            prefix: Prefix for temporary files/directories
            suffix: Suffix for temporary files/directories
        """
        self.prefix = prefix
        self.suffix = suffix
        self.temp_items: list[Path] = []

    def create_temp_file(self, suffix: str | None = None) -> Path:
        """Create temporary file.

        Args:
            suffix: File suffix override

        Returns:
            Path to temporary file
        """
        temp_suffix = suffix or self.suffix
        fd, temp_path = tempfile.mkstemp(prefix=self.prefix, suffix=temp_suffix)
        try:
            temp_file = Path(temp_path)
            self.temp_items.append(temp_file)
            logger.debug(f"Created temporary file: {temp_file}")
            return temp_file
        finally:
            # Close the file descriptor
            import os

            os.close(fd)

    def create_temp_directory(self) -> Path:
        """Create temporary directory.

        Returns:
            Path to temporary directory
        """
        temp_dir = Path(tempfile.mkdtemp(prefix=self.prefix, suffix=self.suffix))
        self.temp_items.append(temp_dir)
        logger.debug(f"Created temporary directory: {temp_dir}")
        return temp_dir

    def cleanup(self) -> None:
        """Clean up all temporary files and directories."""
        for item in self.temp_items:
            try:
                if item.exists():
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        shutil.rmtree(item)
                    logger.debug(f"Cleaned up temporary item: {item}")
            except Exception as e:
                logger.warning(f"Failed to cleanup temporary item {item}: {e}")

        self.temp_items.clear()

    def __enter__(self) -> "TemporaryFileManager":
        """Enter context manager."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Exit context manager and cleanup."""
        self.cleanup()


def iterate_safe_data_files(
    safe_path: Path, chunk_size: int | None = None
) -> Generator[list[Path], None, None]:
    """Iterate through SAFE data files in chunks.

    Args:
        safe_path: Path to SAFE directory
        chunk_size: Number of files per chunk (if None, returns all at once)

    Yields:
        Lists of data file paths

    Raises:
        CDSEValidationError: If SAFE directory is invalid
    """
    data_files = FileHandler.find_data_files(safe_path)

    if chunk_size is None:
        yield data_files
    else:
        for i in range(0, len(data_files), chunk_size):
            yield data_files[i : i + chunk_size]


def get_safe_storage_requirements(safe_path: Path) -> dict[str, Any]:
    """Calculate storage requirements for SAFE archive processing.

    Args:
        safe_path: Path to SAFE directory

    Returns:
        Dictionary with storage requirement information

    Raises:
        CDSEValidationError: If SAFE directory is invalid
    """
    if not FileHandler.is_valid_safe_directory(safe_path):
        raise CDSEValidationError(f"Invalid SAFE directory: {safe_path}")

    total_size = 0
    file_count = 0
    data_file_size = 0
    data_file_count = 0

    try:
        # Calculate total size
        for item in safe_path.rglob("*"):
            if item.is_file():
                size = item.stat().st_size
                total_size += size
                file_count += 1

                # Check if it's a data file
                if item.suffix.lower() in [".jp2", ".tif", ".tiff", ".nc", ".img"]:
                    data_file_size += size
                    data_file_count += 1

        # Estimate workspace requirements (2x for processing + output)
        estimated_workspace = total_size * 2

        return {
            "total_size_bytes": total_size,
            "total_size_mb": total_size / (1024 * 1024),
            "total_size_gb": total_size / (1024 * 1024 * 1024),
            "total_files": file_count,
            "data_files_size_bytes": data_file_size,
            "data_files_size_mb": data_file_size / (1024 * 1024),
            "data_files_count": data_file_count,
            "estimated_workspace_bytes": estimated_workspace,
            "estimated_workspace_gb": estimated_workspace / (1024 * 1024 * 1024),
        }

    except Exception as e:
        raise CDSEError(f"Failed to calculate storage requirements: {e}") from e


def save_gpkg(gdf: gpd.GeoDataFrame, filename: Path | str, **kwargs: Any) -> None:
    """Save GeoDataFrame to GeoPackage file using temporary directory.

    Saves the GeoDataFrame to a temporary location first, then copies
    to the target location. This approach is safer for network drives
    and prevents corruption during writes.

    Args:
        gdf: GeoDataFrame to save
        filename: Output file path
        **kwargs: Additional arguments passed to gdf.to_file()
    """
    filename = Path(filename)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / filename.name
        gdf.to_file(tmp_path, **({"driver": "GPKG"} | kwargs))
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_bytes(tmp_path.read_bytes())
        logger.info("GeoPackage written to {file}", file=filename)
