"""
File utility functions for CLMS download.
"""

import hashlib
import aiofiles
import httpx
from pathlib import Path
from loguru import logger
import aiofiles.threadpool.binary
from collections.abc import AsyncGenerator
from typing import Protocol


class AsyncReadable(Protocol):
    """Protocol for objects that can be read asynchronously."""

    async def read(self, size: int = -1) -> bytes:
        """Read bytes from the object."""
        ...


def get_file_size(url: str, auth_headers: dict[str, str] | None = None) -> int:
    """
    Get file size using HEAD request.

    Args:
        url: URL to check
        auth_headers: Optional authentication headers

    Returns:
        File size in bytes, or 0 if unable to determine
    """
    try:
        headers = {}
        if auth_headers and "land.copernicus.eu" in url:
            headers.update(auth_headers)

        with httpx.Client(timeout=30.0) as client:
            response = client.head(url, headers=headers)

            if response.status_code == 200 and "content-length" in response.headers:
                return int(response.headers["content-length"])
            else:
                logger.debug(
                    f"Could not get file size for {url}: status {response.status_code}"
                )
                return 0

    except Exception as e:
        logger.debug(f"Error getting file size for {url}: {e}")
        return 0


async def verify_file_checksum(file_path: Path, expected_checksum: str) -> bool:
    """
    Verify file checksum.

    Args:
        file_path: Path to file to verify
        expected_checksum: Expected checksum in format "algorithm:hash" or just "hash"

    Returns:
        True if checksum matches, False otherwise
    """
    try:
        # Extract algorithm and hash from checksum string (e.g., "sha256:abc123")
        if ":" in expected_checksum:
            algorithm, expected_hash = expected_checksum.split(":", 1)
        else:
            algorithm = "sha256"
            expected_hash = expected_checksum

        # Calculate file hash
        hash_func = hashlib.new(algorithm)
        async with aiofiles.open(file_path, "rb") as f:
            async for chunk in _read_file_chunks(f):
                hash_func.update(chunk)

        actual_hash = hash_func.hexdigest()
        return actual_hash == expected_hash

    except Exception as e:
        logger.error(f"Error verifying checksum: {e}")
        return False


async def _read_file_chunks(
    file_obj: AsyncReadable, chunk_size: int = 65536
) -> AsyncGenerator[bytes, None]:
    """Read file in chunks asynchronously."""
    while True:
        chunk = await file_obj.read(chunk_size)
        if not chunk:
            break
        yield chunk


def get_country_bounds(country_code: str) -> list[float] | None:
    """
    Get bounding box for a country.

    Args:
        country_code: Two-letter country code

    Returns:
        Bounding box as [west, south, east, north] or None if not found
    """
    # Mock implementation - in real version would query a service
    country_bounds = {
        "NO": [4.5, 57.5, 31.5, 71.5],  # Norway
        "DE": [5.9, 47.3, 15.0, 55.1],  # Germany
        "FR": [-5.1, 42.3, 8.2, 51.1],  # France
    }

    return country_bounds.get(country_code.upper())
