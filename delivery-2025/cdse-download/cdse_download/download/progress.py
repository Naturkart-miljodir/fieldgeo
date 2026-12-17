"""Progress tracking and reporting for CDSE downloads.

Provides comprehensive progress tracking for individual downloads and batch sessions
with real-time updates, statistics, and reporting capabilities.

This module has been modularized following the "one file - one purpose" principle.
The implementation is now split across:
- progress/task.py: Individual task progress tracking
- progress/session.py: Session-level progress tracking
- progress/tracker.py: Main progress tracking system

This file serves as the main entry point for backward compatibility.
"""

# Import all classes from the modularized progress package
from .progress import ProgressSession
from .progress import ProgressTask
from .progress import ProgressTracker

__all__ = [
    "ProgressSession",
    "ProgressTask",
    "ProgressTracker",
]
