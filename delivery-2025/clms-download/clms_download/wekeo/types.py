"""
WEKEO types module.

This module defines common data structures and types used across
the WEKEO functionality.
"""

from typing import Any, TypedDict
from enum import Enum


class WEKEORequestStatus(Enum):
    """Status of a WEKEO data request."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WEKEOQuery(TypedDict, total=False):
    """Structure for WEKEO API query parameters."""

    dataset_id: str
    bbox: list[float]
    start: str
    end: str
    itemsPerPage: int
    startIndex: int


class WEKEOChoices(TypedDict, total=False):
    """Structure for WEKEO choices JSON."""

    datasetId: str
    stringChoiceValues: list[dict[str, str]]
    boundingBoxValues: list[dict[str, Any]]
    dateRangeSelectValues: list[dict[str, str]]


class WEKEODownloadRequest(TypedDict, total=False):
    """Structure for WEKEO download request."""

    dataset_id: str
    product_id: str
    location: str


class WEKEOSearchResult(TypedDict, total=False):
    """Structure for WEKEO search results."""

    features: list[dict[str, Any]]
    jobId: str
    totalResults: int


class WEKEOJobStatus(TypedDict, total=False):
    """Structure for WEKEO job status."""

    jobId: str
    status: str
    message: str
    progress: int
    results: list[dict[str, Any]]
