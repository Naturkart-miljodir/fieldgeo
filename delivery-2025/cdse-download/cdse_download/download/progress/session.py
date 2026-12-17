"""Progress session tracking for multiple download tasks.

Provides session-level progress tracking that aggregates progress from multiple
individual tasks and provides overall session statistics.
"""

from datetime import datetime
from typing import Any

from .task import ProgressTask


class ProgressSession:
    """Progress tracking for a download session.

    Manages progress tracking for multiple related downloads.
    """

    def __init__(
        self,
        session_id: str,
        total_products: int,
        total_size: int,
        description: str | None = None,
    ):
        """Initialize progress session.

        Args:
            session_id: Unique session identifier
            total_products: Total number of products to download
            total_size: Total size of all downloads in bytes
            description: Session description
        """
        self.session_id = session_id
        self.total_products = total_products
        self.total_size = total_size
        self.description = description or f"Download session {session_id}"

        # Progress tracking
        self.completed_products = 0
        self.failed_products = 0
        self.downloaded_bytes = 0
        self.start_time = datetime.now()
        self.end_time: datetime | None = None
        self.status = "active"  # active, completed, cancelled

        # Task tracking
        self.tasks: dict[str, ProgressTask] = {}

    def add_task(self, task: ProgressTask) -> None:
        """Add a task to the session.

        Args:
            task: Progress task to add
        """
        self.tasks[task.task_id] = task

    def update_task(self, task_id: str, downloaded_bytes: int) -> None:
        """Update task progress.

        Args:
            task_id: Task identifier
            downloaded_bytes: Bytes downloaded for this task
        """
        if task_id in self.tasks:
            task = self.tasks[task_id]
            old_downloaded = task.downloaded_bytes
            task.update(downloaded_bytes)

            # Update session totals
            self.downloaded_bytes += downloaded_bytes - old_downloaded

    def complete_task(self, task_id: str) -> None:
        """Mark task as completed.

        Args:
            task_id: Task identifier
        """
        if task_id in self.tasks:
            task = self.tasks[task_id]
            if task.status != "completed":
                task.complete()
                self.completed_products += 1

                # Update session totals
                self.downloaded_bytes += task.total_size - task.downloaded_bytes

    def fail_task(self, task_id: str, error_message: str) -> None:
        """Mark task as failed.

        Args:
            task_id: Task identifier
            error_message: Error description
        """
        if task_id in self.tasks:
            task = self.tasks[task_id]
            if task.status not in ("completed", "failed"):
                task.fail(error_message)
                self.failed_products += 1

    def complete_session(self) -> None:
        """Mark session as completed."""
        self.status = "completed"
        self.end_time = datetime.now()

    def cancel_session(self) -> None:
        """Mark session as cancelled."""
        self.status = "cancelled"
        self.end_time = datetime.now()

        # Cancel all active tasks
        for task in self.tasks.values():
            if task.is_active:
                task.cancel()

    @property
    def progress_percent(self) -> float:
        """Calculate overall session progress percentage."""
        if self.total_size == 0:
            # Use product count if no size information
            if self.total_products == 0:
                return 100.0
            completed_ratio = (
                self.completed_products + self.failed_products
            ) / self.total_products
            return min(100.0, completed_ratio * 100.0)

        return min(100.0, (self.downloaded_bytes / self.total_size) * 100.0)

    @property
    def is_complete(self) -> bool:
        """Check if session is complete."""
        return self.status in ("completed", "cancelled") or (
            self.completed_products + self.failed_products >= self.total_products
        )

    @property
    def duration(self) -> float:
        """Get session duration in seconds."""
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()

    @property
    def average_speed(self) -> float:
        """Calculate average download speed in bytes per second."""
        if self.duration <= 0:
            return 0.0
        return self.downloaded_bytes / self.duration

    def to_dict(self) -> dict[str, Any]:
        """Convert session to dictionary representation."""
        return {
            "session_id": self.session_id,
            "description": self.description,
            "total_products": self.total_products,
            "total_size": self.total_size,
            "completed_products": self.completed_products,
            "failed_products": self.failed_products,
            "downloaded_bytes": self.downloaded_bytes,
            "progress_percent": self.progress_percent,
            "status": self.status,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration": self.duration,
            "average_speed": self.average_speed,
            "is_complete": self.is_complete,
            "tasks": {tid: task.to_dict() for tid, task in self.tasks.items()},
        }
