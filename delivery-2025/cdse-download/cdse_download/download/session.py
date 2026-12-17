"""Download session management for CDSE products.

Provides session-based download management with state persistence, error tracking,
and metadata management for batch downloads.
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any

from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import DownloadError
from cdse_download.models.types import DownloadStats
from cdse_download.models.types import StorageConfig


class DownloadSession:
    """Download session for managing batch downloads.

    Tracks download progress, errors, and metadata for a group of related downloads.
    Provides session persistence and recovery capabilities.
    """

    def __init__(
        self,
        session_id: str,
        products: list[CDSEProduct] | None = None,
        storage_config: StorageConfig | None = None,
        start_time: datetime | None = None,
    ):
        """Initialize download session.

        Args:
            session_id: Unique session identifier
            products: List of products to download
            storage_config: Storage configuration
            start_time: Session start time (defaults to now)
        """
        self.session_id = session_id
        self.products = products or []
        self.storage_config = storage_config
        self.start_time = start_time or datetime.now()
        self.end_time: datetime | None = None

        # Download tracking
        self.completed_downloads: dict[str, Path] = {}
        self.failed_downloads: dict[str, str] = {}
        self.download_errors: list[DownloadError] = []
        self.is_cancelled = False

        # Session metadata
        self.metadata: dict[str, Any] = {}
        self.stats: DownloadStats | None = None

    def add_product(self, product: CDSEProduct) -> None:
        """Add a product to the session.

        Args:
            product: Product to add
        """
        if product.id not in [p.id for p in self.products]:
            self.products.append(product)

    def remove_product(self, product_id: str) -> bool:
        """Remove a product from the session.

        Args:
            product_id: Product ID to remove

        Returns:
            True if product was removed, False if not found
        """
        original_count = len(self.products)
        self.products = [p for p in self.products if p.id != product_id]
        return len(self.products) < original_count

    def add_completed_download(self, product_id: str, file_path: Path) -> None:
        """Mark a product download as completed.

        Args:
            product_id: Product ID
            file_path: Path to downloaded file
        """
        self.completed_downloads[product_id] = file_path

        # Remove from failed downloads if it was there
        self.failed_downloads.pop(product_id, None)

    def add_failed_download(self, product_id: str, error_message: str) -> None:
        """Mark a product download as failed.

        Args:
            product_id: Product ID
            error_message: Error message
        """
        self.failed_downloads[product_id] = error_message

        # Remove from completed downloads if it was there
        self.completed_downloads.pop(product_id, None)

    def add_error(self, error: DownloadError) -> None:
        """Add a download error to the session.

        Args:
            error: Download error information
        """
        self.download_errors.append(error)

    def get_product_status(self, product_id: str) -> str:
        """Get the download status of a product.

        Args:
            product_id: Product ID

        Returns:
            Status: 'completed', 'failed', 'pending', or 'not_found'
        """
        if product_id in self.completed_downloads:
            return "completed"
        if product_id in self.failed_downloads:
            return "failed"
        if any(p.id == product_id for p in self.products):
            return "pending"
        return "not_found"

    def get_completed_products(self) -> list[tuple[str, Path]]:
        """Get list of successfully downloaded products.

        Returns:
            List of (product_id, file_path) tuples
        """
        return list(self.completed_downloads.items())

    def get_failed_products(self) -> list[tuple[str, str]]:
        """Get list of failed product downloads.

        Returns:
            List of (product_id, error_message) tuples
        """
        return list(self.failed_downloads.items())

    def get_pending_products(self) -> list[CDSEProduct]:
        """Get list of products not yet downloaded.

        Returns:
            List of pending products
        """
        completed_ids = set(self.completed_downloads.keys())
        failed_ids = set(self.failed_downloads.keys())

        return [
            p
            for p in self.products
            if p.id not in completed_ids and p.id not in failed_ids
        ]

    def retry_failed_downloads(self) -> list[CDSEProduct]:
        """Get list of failed products for retry.

        Returns:
            List of products that failed and can be retried
        """
        failed_ids = set(self.failed_downloads.keys())
        return [p for p in self.products if p.id in failed_ids]

    def clear_failed_downloads(self) -> None:
        """Clear all failed download records."""
        self.failed_downloads.clear()
        # Keep errors for reference but clear retry count
        for error in self.download_errors:
            error.retry_count = 0

    @property
    def total_products(self) -> int:
        """Total number of products in session."""
        return len(self.products)

    @property
    def completed_count(self) -> int:
        """Number of completed downloads."""
        return len(self.completed_downloads)

    @property
    def failed_count(self) -> int:
        """Number of failed downloads."""
        return len(self.failed_downloads)

    @property
    def pending_count(self) -> int:
        """Number of pending downloads."""
        return len(self.get_pending_products())

    @property
    def success_rate(self) -> float:
        """Calculate download success rate as percentage."""
        if self.total_products == 0:
            return 0.0
        return (self.completed_count / self.total_products) * 100

    @property
    def is_complete(self) -> bool:
        """Check if all downloads are complete (either succeeded or failed)."""
        return self.pending_count == 0

    @property
    def duration(self) -> float:
        """Get session duration in seconds."""
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()

    def get_total_size(self) -> int:
        """Calculate total size of all products in bytes."""
        return sum(product.file_size for product in self.products)

    def get_downloaded_size(self) -> int:
        """Calculate total size of completed downloads in bytes."""
        completed_ids = set(self.completed_downloads.keys())
        return sum(
            product.file_size
            for product in self.products
            if product.id in completed_ids
        )

    def get_download_statistics(self) -> dict[str, Any]:
        """Get comprehensive download statistics.

        Returns:
            Dictionary with session statistics
        """
        total_size = self.get_total_size()
        downloaded_size = self.get_downloaded_size()

        stats = {
            "session_id": self.session_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": self.duration,
            "total_products": self.total_products,
            "completed_products": self.completed_count,
            "failed_products": self.failed_count,
            "pending_products": self.pending_count,
            "success_rate_percent": self.success_rate,
            "total_size_bytes": total_size,
            "downloaded_size_bytes": downloaded_size,
            "is_complete": self.is_complete,
            "is_cancelled": self.is_cancelled,
        }

        if downloaded_size > 0 and self.duration > 0:
            stats["average_speed_bytes_per_second"] = downloaded_size / self.duration
        else:
            stats["average_speed_bytes_per_second"] = 0.0

        return stats

    def get_error_summary(self) -> dict[str, Any]:
        """Get summary of download errors.

        Returns:
            Dictionary with error statistics and details
        """
        error_types = {}
        for error in self.download_errors:
            error_type = error.error_type
            if error_type not in error_types:
                error_types[error_type] = {
                    "count": 0,
                    "products": [],
                    "latest_message": "",
                    "latest_timestamp": None,
                }

            error_types[error_type]["count"] += 1
            error_types[error_type]["products"].append(error.product_id)

            if (
                error_types[error_type]["latest_timestamp"] is None
                or error.timestamp > error_types[error_type]["latest_timestamp"]
            ):
                error_types[error_type]["latest_message"] = error.error_message
                error_types[error_type]["latest_timestamp"] = error.timestamp

        return {
            "total_errors": len(self.download_errors),
            "unique_error_types": len(error_types),
            "error_types": error_types,
            "failed_products": list(self.failed_downloads.keys()),
        }

    def update_metadata(self, key: str, value: Any) -> None:
        """Update session metadata.

        Args:
            key: Metadata key
            value: Metadata value
        """
        self.metadata[key] = value

    def get_metadata(self, key: str, default: Any = None) -> Any:
        """Get session metadata.

        Args:
            key: Metadata key
            default: Default value if key not found

        Returns:
            Metadata value or default
        """
        return self.metadata.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        """Convert session to dictionary representation.

        Returns:
            Dictionary representation of the session
        """
        return {
            "session_id": self.session_id,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "products": [product.to_dict() for product in self.products],
            "storage_config": self.storage_config.to_dict()
            if self.storage_config
            else None,
            "completed_downloads": {
                product_id: str(path)
                for product_id, path in self.completed_downloads.items()
            },
            "failed_downloads": dict(self.failed_downloads),
            "download_errors": [error.to_dict() for error in self.download_errors],
            "is_cancelled": self.is_cancelled,
            "metadata": self.metadata,
            "stats": self.stats.to_dict() if self.stats else None,
            "statistics": self.get_download_statistics(),
            "error_summary": self.get_error_summary(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DownloadSession":
        """Create session from dictionary representation.

        Args:
            data: Dictionary representation

        Returns:
            Reconstructed download session
        """
        session = cls(
            session_id=data["session_id"],
            start_time=datetime.fromisoformat(data["start_time"]),
        )

        if data.get("end_time"):
            session.end_time = datetime.fromisoformat(data["end_time"])

        # Reconstruct products
        session.products = [
            CDSEProduct(
                id=p["id"],
                collection=p["collection"],
                title=p["title"],
                description=p["description"],
                geometry=p["geometry"],
                properties=p["properties"],
                assets={},  # Simplified for now
                download_url=p["download_url"],
                file_size=p["file_size"],
                checksum=p["checksum"],
                processing_level=p["processing_level"],
                platform=p["platform"],
                instrument=p["instrument"],
                product_type=p["product_type"],
                sensing_time=datetime.fromisoformat(p["sensing_time"]),
            )
            for p in data.get("products", [])
        ]

        # Reconstruct storage config
        if data.get("storage_config"):
            sc = data["storage_config"]
            session.storage_config = StorageConfig(
                base_path=sc["base_path"],
                organize_by=sc.get("organize_by", "collection"),
                filename_pattern=sc.get("filename_pattern", "{product_id}"),
                create_subdirs=sc.get("create_subdirs", True),
                verify_checksums=sc.get("verify_checksums", True),
            )

        # Reconstruct completed downloads
        session.completed_downloads = {
            product_id: Path(path_str)
            for product_id, path_str in data.get("completed_downloads", {}).items()
        }

        # Reconstruct failed downloads
        session.failed_downloads = dict(data.get("failed_downloads", {}))

        # Reconstruct download errors
        session.download_errors = [
            DownloadError(
                product_id=e["product_id"],
                error_type=e["error_type"],
                error_message=e["error_message"],
                timestamp=datetime.fromisoformat(e["timestamp"]),
                retry_count=e.get("retry_count", 0),
            )
            for e in data.get("download_errors", [])
        ]

        session.is_cancelled = data.get("is_cancelled", False)
        session.metadata = data.get("metadata", {})

        # Reconstruct stats if available
        if data.get("stats"):
            stats_data = data["stats"]
            session.stats = DownloadStats(
                session_id=stats_data["session_id"],
                total_products=stats_data["total_products"],
                completed_products=stats_data["completed_products"],
                failed_products=stats_data["failed_products"],
                total_bytes=stats_data["total_bytes"],
                downloaded_bytes=stats_data["downloaded_bytes"],
                start_time=datetime.fromisoformat(stats_data["start_time"]),
                end_time=datetime.fromisoformat(stats_data["end_time"])
                if stats_data.get("end_time")
                else None,
                average_speed=stats_data.get("average_speed", 0.0),
                estimated_completion=datetime.fromisoformat(
                    stats_data["estimated_completion"],
                )
                if stats_data.get("estimated_completion")
                else None,
            )

        return session

    def save_to_file(self, file_path: Path) -> None:
        """Save session to file.

        Args:
            file_path: Path to save session file
        """
        file_path.parent.mkdir(parents=True, exist_ok=True)

        with file_path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def load_from_file(cls, file_path: Path) -> "DownloadSession":
        """Load session from file.

        Args:
            file_path: Path to session file

        Returns:
            Loaded download session
        """
        with file_path.open(encoding="utf-8") as f:
            data = json.load(f)

        return cls.from_dict(data)

    def __repr__(self) -> str:
        """String representation of the session."""
        return (
            f"DownloadSession(id={self.session_id}, "
            f"products={self.total_products}, "
            f"completed={self.completed_count}, "
            f"failed={self.failed_count}, "
            f"pending={self.pending_count})"
        )
