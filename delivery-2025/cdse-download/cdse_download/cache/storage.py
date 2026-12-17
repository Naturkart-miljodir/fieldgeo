"""Disk storage backend for cache system.

Provides file-based storage for cached API responses with compression,
TTL handling, and automatic cleanup.
"""

from datetime import datetime
from datetime import timedelta
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from loguru import logger


class CacheEntry:
    """Represents a single cache entry with metadata."""

    def __init__(
        self,
        key: str,
        data: Any,
        created_at: datetime | None = None,
        ttl: int | None = None,
        content_type: str = "application/json",
    ):
        """Initialize cache entry.

        Args:
            key: Cache key
            data: Data to cache
            created_at: Creation timestamp (defaults to now)
            ttl: Time to live in seconds
            content_type: Content type of the data
        """
        self.key = key
        self.data = data
        self.created_at = created_at or datetime.now()
        self.ttl = ttl
        self.content_type = content_type

    @property
    def expires_at(self) -> datetime | None:
        """Get expiration timestamp."""
        if self.ttl is None:
            return None
        return self.created_at + timedelta(seconds=self.ttl)

    @property
    def is_expired(self) -> bool:
        """Check if entry is expired."""
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at

    @property
    def age_seconds(self) -> float:
        """Get age in seconds."""
        return (datetime.now() - self.created_at).total_seconds()

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "key": self.key,
            "data": self.data,
            "created_at": self.created_at.isoformat(),
            "ttl": self.ttl,
            "content_type": self.content_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CacheEntry":
        """Create from dictionary."""
        return cls(
            key=data["key"],
            data=data["data"],
            created_at=datetime.fromisoformat(data["created_at"]),
            ttl=data.get("ttl"),
            content_type=data.get("content_type", "application/json"),
        )


class DiskCacheStorage:
    """File-based cache storage with compression and TTL support."""

    def __init__(
        self,
        cache_dir: Path,
        max_size: int = 100 * 1024 * 1024,  # 100MB
        enable_compression: bool = True,
    ):
        """Initialize disk cache storage.

        Args:
            cache_dir: Directory to store cache files
            max_size: Maximum cache size in bytes
            enable_compression: Whether to compress cache files
        """
        self.cache_dir = Path(cache_dir)
        self.max_size = max_size
        self.enable_compression = enable_compression

        # Create cache directory
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories for organization
        self._create_subdirs()

    def _create_subdirs(self) -> None:
        """Create cache subdirectories for organization."""
        subdirs = ["odata", "stac", "collections", "metadata", "general"]
        for subdir in subdirs:
            (self.cache_dir / subdir).mkdir(parents=True, exist_ok=True)

    def _get_file_path(self, key: str, category: str = "general") -> Path:
        """Generate file path for cache key.

        Args:
            key: Cache key
            category: Cache category (odata, stac, collections, etc.)

        Returns:
            Path to cache file
        """
        # Hash the key to create a safe filename
        key_hash = hashlib.sha256(key.encode()).hexdigest()

        # Use first 2 chars for subdirectory to distribute files
        subdir = key_hash[:2]
        cache_subdir = self.cache_dir / category / subdir
        cache_subdir.mkdir(parents=True, exist_ok=True)

        filename = f"{key_hash}.cache"
        if self.enable_compression:
            filename += ".gz"

        return cache_subdir / filename

    def get(self, key: str, category: str = "general") -> CacheEntry | None:
        """Get cache entry by key.

        Args:
            key: Cache key
            category: Cache category

        Returns:
            Cache entry or None if not found/expired
        """
        file_path = self._get_file_path(key, category)

        if not file_path.exists():
            return None

        try:
            # Read and decompress if needed
            if self.enable_compression:
                with gzip.open(file_path, "rt", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                with file_path.open("r", encoding="utf-8") as f:
                    data = json.load(f)

            entry = CacheEntry.from_dict(data)

            # Check if expired
            if entry.is_expired:
                logger.debug(f"Cache entry expired: {key}")
                self.delete(key, category)
                return None

            logger.debug(f"Cache hit: {key} (age: {entry.age_seconds:.1f}s)")
            return entry

        except Exception as e:
            logger.warning(f"Failed to read cache entry {key}: {e}")
            # Clean up corrupted file
            from contextlib import suppress

            with suppress(Exception):
                file_path.unlink()
            return None

    def put(
        self,
        key: str,
        data: Any,
        category: str = "general",
        ttl: int | None = None,
        content_type: str = "application/json",
    ) -> bool:
        """Store cache entry.

        Args:
            key: Cache key
            data: Data to cache
            category: Cache category
            ttl: Time to live in seconds
            content_type: Content type

        Returns:
            True if stored successfully
        """
        try:
            entry = CacheEntry(key, data, ttl=ttl, content_type=content_type)
            file_path = self._get_file_path(key, category)

            # Ensure parent directory exists
            file_path.parent.mkdir(parents=True, exist_ok=True)

            # Write with atomic operation using temp file
            temp_path = file_path.with_suffix(file_path.suffix + ".tmp")

            try:
                entry_data = entry.to_dict()

                if self.enable_compression:
                    with gzip.open(temp_path, "wt", encoding="utf-8") as f:
                        json.dump(entry_data, f, separators=(",", ":"))
                else:
                    with temp_path.open("w", encoding="utf-8") as f:
                        json.dump(entry_data, f, separators=(",", ":"))

                # Atomic move
                temp_path.rename(file_path)

                logger.debug(f"Cache stored: {key} (ttl: {ttl}s)")

                # Check cache size and cleanup if needed
                self._check_size_limit()

                return True

            except Exception:
                # Clean up temp file
                if temp_path.exists():
                    temp_path.unlink()
                raise

        except Exception as e:
            logger.warning(f"Failed to store cache entry {key}: {e}")
            return False

    def delete(self, key: str, category: str = "general") -> bool:
        """Delete cache entry.

        Args:
            key: Cache key
            category: Cache category

        Returns:
            True if deleted successfully
        """
        try:
            file_path = self._get_file_path(key, category)
            if file_path.exists():
                file_path.unlink()
                logger.debug(f"Cache deleted: {key}")
                return True
            return False
        except Exception as e:
            logger.warning(f"Failed to delete cache entry {key}: {e}")
            return False

    def exists(self, key: str, category: str = "general") -> bool:
        """Check if cache entry exists and is not expired.

        Args:
            key: Cache key
            category: Cache category

        Returns:
            True if exists and not expired
        """
        entry = self.get(key, category)
        return entry is not None

    def clear_category(self, category: str) -> int:
        """Clear all entries in a category.

        Args:
            category: Category to clear

        Returns:
            Number of entries deleted
        """
        category_dir = self.cache_dir / category
        if not category_dir.exists():
            return 0

        deleted_count = 0
        try:
            for file_path in category_dir.rglob("*.cache*"):
                if file_path.is_file():
                    file_path.unlink()
                    deleted_count += 1

            logger.info(f"Cleared {deleted_count} cache entries from {category}")
            return deleted_count

        except Exception as e:
            logger.warning(f"Failed to clear category {category}: {e}")
            return deleted_count

    def clear_all(self) -> int:
        """Clear all cache entries.

        Returns:
            Number of entries deleted
        """
        deleted_count = 0
        try:
            for file_path in self.cache_dir.rglob("*.cache*"):
                if file_path.is_file():
                    file_path.unlink()
                    deleted_count += 1

            logger.info(f"Cleared {deleted_count} cache entries")
            return deleted_count

        except Exception as e:
            logger.warning(f"Failed to clear cache: {e}")
            return deleted_count

    def cleanup_expired(self) -> int:
        """Remove expired cache entries.

        Returns:
            Number of expired entries removed
        """
        expired_count = 0
        try:
            for file_path in self.cache_dir.rglob("*.cache*"):
                if not file_path.is_file():
                    continue

                try:
                    # Read entry to check expiration
                    if self.enable_compression and file_path.suffix == ".gz":
                        with gzip.open(file_path, "rt", encoding="utf-8") as f:
                            data = json.load(f)
                    else:
                        with file_path.open("r", encoding="utf-8") as f:
                            data = json.load(f)

                    entry = CacheEntry.from_dict(data)
                    if entry.is_expired:
                        file_path.unlink()
                        expired_count += 1

                except Exception:
                    # Remove corrupted files
                    try:
                        file_path.unlink()
                        expired_count += 1
                    except Exception:
                        logger.debug(
                            f"Failed to delete corrupted cache file: {file_path}"
                        )

            if expired_count > 0:
                logger.info(f"Cleaned up {expired_count} expired cache entries")

            return expired_count

        except Exception as e:
            logger.warning(f"Failed to cleanup expired entries: {e}")
            return expired_count

    def get_cache_size(self) -> int:
        """Get total cache size in bytes.

        Returns:
            Total size in bytes
        """
        total_size = 0
        try:
            for file_path in self.cache_dir.rglob("*"):
                if file_path.is_file():
                    total_size += file_path.stat().st_size
        except Exception as e:
            logger.warning(f"Failed to calculate cache size: {e}")

        return total_size

    def _check_size_limit(self) -> None:
        """Check cache size and remove oldest entries if over limit."""
        current_size = self.get_cache_size()

        if current_size <= self.max_size:
            return

        logger.info(
            f"Cache size ({current_size / 1024 / 1024:.1f}MB) exceeds limit ({self.max_size / 1024 / 1024:.1f}MB), cleaning up..."
        )

        # Get all cache files with their modification times
        files_by_mtime = []
        try:
            for file_path in self.cache_dir.rglob("*.cache*"):
                if file_path.is_file():
                    stat = file_path.stat()
                    files_by_mtime.append((stat.st_mtime, file_path, stat.st_size))
        except Exception as e:
            logger.warning(f"Failed to enumerate cache files: {e}")
            return

        # Sort by modification time (oldest first)
        files_by_mtime.sort(key=lambda x: x[0])

        # Remove oldest files until under limit
        deleted_count = 0
        deleted_size = 0
        target_size = int(self.max_size * 0.8)  # Clean to 80% of limit

        for _mtime, file_path, file_size in files_by_mtime:
            try:
                file_path.unlink()
                deleted_count += 1
                deleted_size += file_size
                current_size -= file_size

                if current_size <= target_size:
                    break

            except Exception as e:
                logger.warning(f"Failed to delete cache file {file_path}: {e}")

        logger.info(
            f"Deleted {deleted_count} cache files ({deleted_size / 1024 / 1024:.1f}MB) to stay under size limit"
        )

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics.

        Returns:
            Dictionary with cache statistics
        """
        stats = {
            "total_size": 0,
            "total_files": 0,
            "categories": {},
            "oldest_entry": None,
            "newest_entry": None,
        }

        oldest_mtime = float("inf")
        newest_mtime = 0

        try:
            for category_dir in self.cache_dir.iterdir():
                if not category_dir.is_dir():
                    continue

                category_stats = {
                    "size": 0,
                    "files": 0,
                }

                for file_path in category_dir.rglob("*.cache*"):
                    if file_path.is_file():
                        file_stat = file_path.stat()
                        file_size = file_stat.st_size
                        file_mtime = file_stat.st_mtime

                        stats["total_size"] += file_size
                        stats["total_files"] += 1
                        category_stats["size"] += file_size
                        category_stats["files"] += 1

                        if file_mtime < oldest_mtime:
                            oldest_mtime = file_mtime
                            stats["oldest_entry"] = datetime.fromtimestamp(file_mtime)

                        if file_mtime > newest_mtime:
                            newest_mtime = file_mtime
                            stats["newest_entry"] = datetime.fromtimestamp(file_mtime)

                if category_stats["files"] > 0:
                    stats["categories"][category_dir.name] = category_stats

        except Exception as e:
            logger.warning(f"Failed to get cache stats: {e}")

        return stats
