"""
CLMS types and data structures.

This module defines common types and data structures used across the CLMS module.
"""

from typing import Any, TYPE_CHECKING, Union
from dataclasses import dataclass
import httpx

if TYPE_CHECKING:
    from ..clms.http_cache import CachedHttpClient

# Type alias for HTTP clients
HttpClient = Union[httpx.Client, "CachedHttpClient"]


@dataclass
class StreamingServiceResult:
    """Result of streaming service capability test."""

    status: str  # "success" or "error"
    error: str = ""
    info: str = ""


@dataclass
class CLMSDataset:
    """CLMS dataset information."""

    uid: str
    title: str
    description: str
    formats: list[str]
    download_info: dict[str, Any] | list[dict[str, Any]]
    is_prepackaged: bool
    download_method: str
    web_url: str
    streaming_services: dict[str, str]
    streaming_capabilities: dict[str, StreamingServiceResult]
    total_size_mb: float


@dataclass
class CLMSDownloadFeature:
    """CLMS download feature information."""

    dataset_uid: str
    download_info_id: str
    title: str
    filename: str
    download_url: str
    file_size: int
    format: str
    collection: str
    full_path: str
    source: str
    prepackaged: bool
    download_method: str
    wekeo_choices: str
    web_url: str
    streaming_services: dict[str, str]
    streaming_capabilities: dict[str, StreamingServiceResult]
    country: str
    # geometry and other spatial fields would be added as needed


# Type aliases for common data structures
CLMSDatasetList = list[CLMSDataset]
CLMSFeatureList = list[CLMSDownloadFeature]
StreamingServices = dict[str, str]  # service_type -> service_url
StreamingCapabilities = dict[
    str, StreamingServiceResult
]  # service_type -> capability result
