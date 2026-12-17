"""Individual progress task tracking.

Provides progress tracking for individual download tasks with speed calculation,
status management, and time estimation capabilities.
"""

from datetime import datetime
import time
from typing import Any


class ProgressTask:
    """Individual progress tracking task.

    Represents a single download task with progress tracking capabilities.
    """

    def __init__(
        self,
        task_id: str,
        product_id: str,
        total_size: int,
        session_id: str | None = None,
        description: str | None = None,
    ):
        """Initialize progress task.

        Args:
            task_id: Unique task identifier
            product_id: Product being downloaded
            total_size: Total size in bytes
            session_id: Session this task belongs to
            description: Task description
        """
        self.task_id = task_id
        self.product_id = product_id
        self.total_size = total_size
        self.session_id = session_id
        self.description = description or f"Downloading {product_id}"

        # Progress tracking
        self.downloaded_bytes = 0
        self.start_time = datetime.now()
        self.end_time: datetime | None = None
        self.status = "pending"  # pending, active, completed, failed, cancelled
        self.error_message: str | None = None

        # Speed calculation
        self._last_update_time = time.time()
        self._last_downloaded_bytes = 0
        self.current_speed = 0.0  # bytes per second
        self.average_speed = 0.0  # bytes per second

    def update(self, downloaded_bytes: int) -> None:
        """Update progress.

        Args:
            downloaded_bytes: Total bytes downloaded so far
        """
        current_time = time.time()

        # Update status
        if self.status == "pending":
            self.status = "active"

        # Calculate speed
        if current_time > self._last_update_time:
            time_diff = current_time - self._last_update_time
            bytes_diff = downloaded_bytes - self._last_downloaded_bytes

            self.current_speed = bytes_diff / time_diff

            # Calculate average speed from start
            total_time = current_time - self.start_time.timestamp()
            if total_time > 0:
                self.average_speed = downloaded_bytes / total_time

        self.downloaded_bytes = downloaded_bytes
        self._last_update_time = current_time
        self._last_downloaded_bytes = downloaded_bytes

    def complete(self) -> None:
        """Mark task as completed."""
        self.status = "completed"
        self.end_time = datetime.now()
        self.downloaded_bytes = self.total_size

    def fail(self, error_message: str) -> None:
        """Mark task as failed.

        Args:
            error_message: Error description
        """
        self.status = "failed"
        self.end_time = datetime.now()
        self.error_message = error_message

    def cancel(self) -> None:
        """Mark task as cancelled."""
        self.status = "cancelled"
        self.end_time = datetime.now()

    @property
    def progress_percent(self) -> float:
        """Calculate progress percentage."""
        if self.total_size == 0:
            return 100.0 if self.status == "completed" else 0.0
        return min(100.0, (self.downloaded_bytes / self.total_size) * 100.0)

    @property
    def is_active(self) -> bool:
        """Check if task is currently active."""
        return self.status == "active"

    @property
    def is_complete(self) -> bool:
        """Check if task is complete (success or failure)."""
        return self.status in ("completed", "failed", "cancelled")

    @property
    def duration(self) -> float:
        """Get task duration in seconds."""
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()

    @property
    def estimated_completion(self) -> datetime | None:
        """Estimate completion time based on current speed."""
        if (
            self.status not in ("active", "pending")
            or self.average_speed <= 0
            or self.downloaded_bytes >= self.total_size
        ):
            return None

        remaining_bytes = self.total_size - self.downloaded_bytes
        remaining_seconds = remaining_bytes / self.average_speed

        return datetime.fromtimestamp(time.time() + remaining_seconds)

    def to_dict(self) -> dict[str, Any]:
        """Convert task to dictionary representation."""
        return {
            "task_id": self.task_id,
            "product_id": self.product_id,
            "session_id": self.session_id,
            "description": self.description,
            "total_size": self.total_size,
            "downloaded_bytes": self.downloaded_bytes,
            "progress_percent": self.progress_percent,
            "status": self.status,
            "error_message": self.error_message,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration": self.duration,
            "current_speed": self.current_speed,
            "average_speed": self.average_speed,
            "estimated_completion": self.estimated_completion.isoformat()
            if self.estimated_completion
            else None,
        }
