"""Main progress tracking system.

Provides centralized progress tracking for all downloads with support for
multiple sessions, callbacks, and reporting.
"""

from collections.abc import Callable
from datetime import datetime
import threading
from typing import Any
import uuid

from loguru import logger
from tqdm import tqdm

from .session import ProgressSession
from .task import ProgressTask


class ProgressTracker:
    """Main progress tracking system.

    Provides centralized progress tracking for all downloads with support for
    multiple sessions, callbacks, and reporting.
    """

    def __init__(self, enable_tqdm: bool = True):
        """Initialize progress tracker.

        Args:
            enable_tqdm: Whether to enable tqdm progress bars
        """
        self.enable_tqdm = enable_tqdm

        # Thread safety
        self._lock = threading.RLock()

        # Tracking data
        self._sessions: dict[str, ProgressSession] = {}
        self._tasks: dict[str, ProgressTask] = {}
        self._progress_bars: dict[str, tqdm] = {}

        # Callbacks
        self._task_callbacks: list[Callable[[str, ProgressTask], None]] = []
        self._session_callbacks: list[Callable[[str, ProgressSession], None]] = []

    def add_task_callback(self, callback: Callable[[str, ProgressTask], None]) -> None:
        """Add a task progress callback.

        Args:
            callback: Function to call on task updates (task_id, task)
        """
        with self._lock:
            self._task_callbacks.append(callback)

    def add_session_callback(
        self,
        callback: Callable[[str, ProgressSession], None],
    ) -> None:
        """Add a session progress callback.

        Args:
            callback: Function to call on session updates (session_id, session)
        """
        with self._lock:
            self._session_callbacks.append(callback)

    def start_session(
        self,
        session_id: str,
        total_products: int,
        total_size: int,
        description: str | None = None,
    ) -> ProgressSession:
        """Start tracking a new session.

        Args:
            session_id: Unique session identifier
            total_products: Total number of products
            total_size: Total size in bytes
            description: Session description

        Returns:
            New progress session
        """
        with self._lock:
            if session_id in self._sessions:
                raise ValueError(f"Session {session_id} already exists")

            session = ProgressSession(
                session_id,
                total_products,
                total_size,
                description,
            )
            self._sessions[session_id] = session

            # Create progress bar if enabled
            if self.enable_tqdm:
                self._progress_bars[session_id] = tqdm(
                    total=total_size,
                    desc=description or f"Session {session_id}",
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                )

            # Notify callbacks
            for callback in self._session_callbacks:
                try:
                    callback(session_id, session)
                except Exception as e:
                    logger.warning(f"Session callback error: {e}")

            return session

    def start_task(
        self,
        product_id: str,
        total_size: int,
        session_id: str | None = None,
        description: str | None = None,
    ) -> str:
        """Start tracking a new task.

        Args:
            product_id: Product being downloaded
            total_size: Total size in bytes
            session_id: Session this task belongs to
            description: Task description

        Returns:
            Task identifier
        """
        with self._lock:
            task_id = f"task_{uuid.uuid4().hex[:8]}"

            task = ProgressTask(
                task_id,
                product_id,
                total_size,
                session_id,
                description,
            )
            self._tasks[task_id] = task

            # Add to session if specified
            if session_id and session_id in self._sessions:
                self._sessions[session_id].add_task(task)

            # Notify callbacks
            for callback in self._task_callbacks:
                try:
                    callback(task_id, task)
                except Exception as e:
                    logger.warning(f"Task callback error: {e}")

            return task_id

    def update_task(self, task_id: str, downloaded_bytes: int) -> None:
        """Update task progress.

        Args:
            task_id: Task identifier
            downloaded_bytes: Bytes downloaded so far
        """
        with self._lock:
            if task_id not in self._tasks:
                return

            task = self._tasks[task_id]
            old_downloaded = task.downloaded_bytes
            task.update(downloaded_bytes)

            # Update session if applicable
            if task.session_id and task.session_id in self._sessions:
                session = self._sessions[task.session_id]
                session.update_task(task_id, downloaded_bytes)

                # Update progress bar
                if task.session_id in self._progress_bars:
                    pbar = self._progress_bars[task.session_id]
                    pbar.update(downloaded_bytes - old_downloaded)

                # Notify session callbacks
                for callback in self._session_callbacks:
                    try:
                        callback(task.session_id, session)
                    except Exception as e:
                        logger.warning(f"Session callback error: {e}")

            # Notify task callbacks
            for callback in self._task_callbacks:
                try:
                    callback(task_id, task)
                except Exception as e:
                    logger.warning(f"Task callback error: {e}")

    def complete_task(self, task_id: str) -> None:
        """Mark task as completed.

        Args:
            task_id: Task identifier
        """
        with self._lock:
            if task_id not in self._tasks:
                return

            task = self._tasks[task_id]

            # Update session if applicable BEFORE marking task as completed
            if task.session_id and task.session_id in self._sessions:
                session = self._sessions[task.session_id]
                session.complete_task(task_id)

                # Update progress bar
                if task.session_id in self._progress_bars:
                    pbar = self._progress_bars[task.session_id]
                    remaining = task.total_size - task.downloaded_bytes
                    if remaining > 0:
                        pbar.update(remaining)

                # Notify session callbacks
                for callback in self._session_callbacks:
                    try:
                        callback(task.session_id, session)
                    except Exception as e:
                        logger.warning(f"Session callback error: {e}")

            # Mark task as completed after session update
            task.complete()

            # Notify task callbacks
            for callback in self._task_callbacks:
                try:
                    callback(task_id, task)
                except Exception as e:
                    logger.warning(f"Task callback error: {e}")

    def fail_task(self, task_id: str, error_message: str) -> None:
        """Mark task as failed.

        Args:
            task_id: Task identifier
            error_message: Error description
        """
        with self._lock:
            if task_id not in self._tasks:
                return

            task = self._tasks[task_id]
            task.fail(error_message)

            # Update session if applicable
            if task.session_id and task.session_id in self._sessions:
                session = self._sessions[task.session_id]
                session.fail_task(task_id, error_message)

                # Notify session callbacks
                for callback in self._session_callbacks:
                    try:
                        callback(task.session_id, session)
                    except Exception as e:
                        logger.warning(f"Session callback error: {e}")

            # Notify task callbacks
            for callback in self._task_callbacks:
                try:
                    callback(task_id, task)
                except Exception as e:
                    logger.warning(f"Task callback error: {e}")

    def complete_session(self, session_id: str) -> None:
        """Mark session as completed.

        Args:
            session_id: Session identifier
        """
        with self._lock:
            if session_id not in self._sessions:
                return

            session = self._sessions[session_id]
            session.complete_session()

            # Close progress bar
            if session_id in self._progress_bars:
                self._progress_bars[session_id].close()
                del self._progress_bars[session_id]

            # Notify callbacks
            for callback in self._session_callbacks:
                try:
                    callback(session_id, session)
                except Exception as e:
                    logger.warning(f"Session callback error: {e}")

    def cancel_session(self, session_id: str) -> None:
        """Cancel a session.

        Args:
            session_id: Session identifier
        """
        with self._lock:
            if session_id not in self._sessions:
                return

            session = self._sessions[session_id]
            session.cancel_session()

            # Close progress bar
            if session_id in self._progress_bars:
                self._progress_bars[session_id].close()
                del self._progress_bars[session_id]

            # Notify callbacks
            for callback in self._session_callbacks:
                try:
                    callback(session_id, session)
                except Exception as e:
                    logger.warning(f"Session callback error: {e}")

    def get_task(self, task_id: str) -> ProgressTask | None:
        """Get task by ID.

        Args:
            task_id: Task identifier

        Returns:
            Progress task or None if not found
        """
        with self._lock:
            return self._tasks.get(task_id)

    def get_session(self, session_id: str) -> ProgressSession | None:
        """Get session by ID.

        Args:
            session_id: Session identifier

        Returns:
            Progress session or None if not found
        """
        with self._lock:
            return self._sessions.get(session_id)

    def list_sessions(self) -> list[str]:
        """List all session IDs.

        Returns:
            List of session identifiers
        """
        with self._lock:
            return list(self._sessions.keys())

    def list_tasks(self, session_id: str | None = None) -> list[str]:
        """List task IDs, optionally filtered by session.

        Args:
            session_id: Optional session filter

        Returns:
            List of task identifiers
        """
        with self._lock:
            if session_id is None:
                return list(self._tasks.keys())

            return [
                task_id
                for task_id, task in self._tasks.items()
                if task.session_id == session_id
            ]

    def get_overall_stats(self) -> dict[str, Any]:
        """Get overall progress statistics.

        Returns:
            Dictionary with overall statistics
        """
        with self._lock:
            total_sessions = len(self._sessions)
            active_sessions = sum(
                1 for s in self._sessions.values() if not s.is_complete
            )
            total_tasks = len(self._tasks)
            active_tasks = sum(1 for t in self._tasks.values() if t.is_active)
            completed_tasks = sum(
                1 for t in self._tasks.values() if t.status == "completed"
            )
            failed_tasks = sum(1 for t in self._tasks.values() if t.status == "failed")

            total_size = sum(s.total_size for s in self._sessions.values())
            downloaded_size = sum(s.downloaded_bytes for s in self._sessions.values())

            return {
                "total_sessions": total_sessions,
                "active_sessions": active_sessions,
                "total_tasks": total_tasks,
                "active_tasks": active_tasks,
                "completed_tasks": completed_tasks,
                "failed_tasks": failed_tasks,
                "total_size": total_size,
                "downloaded_size": downloaded_size,
                "progress_percent": (downloaded_size / total_size * 100.0)
                if total_size > 0
                else 0.0,
            }

    def cleanup_completed(self, max_age_hours: int = 24) -> int:
        """Clean up completed sessions and tasks.

        Args:
            max_age_hours: Maximum age to keep completed items

        Returns:
            Number of items cleaned up
        """
        cleanup_count = 0
        current_time = datetime.now()

        with self._lock:
            # Clean up completed sessions
            sessions_to_remove = []
            for session_id, session in self._sessions.items():
                if (
                    session.is_complete
                    and session.end_time
                    and (current_time - session.end_time).total_seconds()
                    > max_age_hours * 3600
                ):
                    sessions_to_remove.append(session_id)

            for session_id in sessions_to_remove:
                del self._sessions[session_id]
                cleanup_count += 1

                # Clean up progress bar if still exists
                if session_id in self._progress_bars:
                    self._progress_bars[session_id].close()
                    del self._progress_bars[session_id]

            # Clean up orphaned tasks
            tasks_to_remove = []
            for task_id, task in self._tasks.items():
                if (
                    task.is_complete
                    and task.end_time
                    and (current_time - task.end_time).total_seconds()
                    > max_age_hours * 3600
                ):
                    tasks_to_remove.append(task_id)

            for task_id in tasks_to_remove:
                del self._tasks[task_id]
                cleanup_count += 1

        return cleanup_count
