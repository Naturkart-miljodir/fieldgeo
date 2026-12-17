"""
CLMS module for CLMS download.

This module provides a clean, modular interface for working with CLMS datasets,
including authentication, client operations, streaming service discovery, and
download functionality.
"""

from .auth import CLMSAuth
from .client import CLMSClient
from .streaming import CLMSStreamingDiscovery
from .types import (
    StreamingServiceResult,
    CLMSDataset,
    CLMSDownloadFeature,
    CLMSDatasetList,
    CLMSFeatureList,
    StreamingServices,
    StreamingCapabilities,
)
from .utils import (
    convert_api_to_web_url,
    get_country_bounds,
    get_file_size_from_url,
    process_download_info,
    create_mock_datasets,
    create_mock_features,
    fix_service_url,
    extract_base_url,
)

__all__ = [
    "CLMSAuth",
    "CLMSClient",
    "CLMSStreamingDiscovery",
    "StreamingServiceResult",
    "CLMSDataset",
    "CLMSDownloadFeature",
    "CLMSDatasetList",
    "CLMSFeatureList",
    "StreamingServices",
    "StreamingCapabilities",
    "convert_api_to_web_url",
    "get_country_bounds",
    "get_file_size_from_url",
    "process_download_info",
    "create_mock_datasets",
    "create_mock_features",
    "fix_service_url",
    "extract_base_url",
]
