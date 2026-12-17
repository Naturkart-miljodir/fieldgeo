"""
Dataset search functionality for CLMS API.
"""

import httpx
from typing import Any
from collections.abc import Callable
from loguru import logger
from urllib.parse import urljoin

from .file_utils import get_file_size
from .streaming import StreamingServiceDiscovery


class DatasetSearcher:
    """Handles searching for datasets in the CLMS API."""

    def __init__(
        self,
        client: httpx.Client,
        base_url: str,
        auth_headers_func: Callable[[], dict[str, str]],
    ):
        """
        Initialize dataset searcher.

        Args:
            client: HTTP client for making requests
            base_url: Base URL for the API
            auth_headers_func: Function that returns authentication headers
        """
        self.client = client
        self.base_url = base_url
        self.auth_headers_func = auth_headers_func
        self.streaming_discovery = StreamingServiceDiscovery(client)

    def search_datasets(
        self, search_term: str | None = None, country: str | None = None
    ) -> list[dict[str, Any]]:
        """Search for available datasets."""
        params = {
            "portal_type": "DataSet",
            "metadata_fields": [
                "UID",
                "title",
                "description",
                "dataset_full_format",
                "dataset_download_information",
                "@id",  # Include web URL
            ],
        }

        if search_term:
            params["SearchableText"] = search_term

        if country:
            params["country"] = country

        try:
            response = self._make_request("GET", "api/@search", params=params)
            datasets = response.get("items", [])

            # Process datasets to extract relevant information
            processed_datasets = []
            for dataset in datasets:
                processed_dataset = self._process_dataset(dataset)
                processed_datasets.append(processed_dataset)

            return processed_datasets

        except Exception as e:
            logger.error(f"Error searching datasets: {e}")
            # Return mock data for development/testing
            return self._get_mock_datasets(search_term, country)

    def _process_dataset(self, dataset: dict[str, Any]) -> dict[str, Any]:
        """Process a single dataset from the API response."""
        # Extract prepackaged status and size information
        download_info = dataset.get("dataset_download_information", [])
        is_prepackaged = False

        # Check for prepackaged data in different API response formats
        if isinstance(download_info, dict) and "items" in download_info:
            # Real API format - items indicate prepackaged datasets
            is_prepackaged = len(download_info["items"]) > 0
        elif isinstance(download_info, list):
            # Mock/fallback format
            is_prepackaged = any(
                info.get("prepackaged", False)
                for info in download_info
                if isinstance(info, dict)
            )

        # Calculate total size and determine download method
        total_size = 0
        download_method = "unknown"

        if isinstance(download_info, dict) and "items" in download_info:
            total_size, download_method = self._calculate_dataset_size(download_info)
        else:
            # Fallback for mock data format
            total_size = self._calculate_mock_dataset_size(download_info)

        # Convert API URL to web URL
        web_url = ""
        api_url = dataset.get("@id", "")
        if api_url and "/api/" in api_url:
            web_url = api_url.replace("/api/", "/")

        # Discover streaming services from the web page
        streaming_services = self.streaming_discovery.discover_services(web_url)

        # Test streaming service capabilities
        streaming_capabilities = self.streaming_discovery.test_service_capabilities(
            streaming_services
        )

        # Filter out non-working services
        working_services = {}
        working_capabilities = {}
        for service_type, service_url in streaming_services.items():
            cap_result = streaming_capabilities.get(service_type, {})
            if cap_result.get("status") == "success":
                working_services[service_type] = service_url
                working_capabilities[service_type] = cap_result

        processed_dataset = {
            "uid": dataset.get("UID"),
            "title": dataset.get("title"),
            "description": dataset.get("description"),
            "formats": dataset.get("dataset_full_format", []),
            "download_info": download_info,
            "is_prepackaged": is_prepackaged,
            "download_method": download_method,
            "web_url": web_url,
            "streaming_services": working_services,
            "streaming_capabilities": working_capabilities,
            "total_size_mb": total_size / (1024 * 1024) if total_size > 0 else 0,
        }

        return processed_dataset

    def _calculate_dataset_size(self, download_info: dict[str, Any]) -> tuple[int, str]:
        """Calculate total size and determine download method from download info."""
        total_size = 0
        download_method = "unknown"

        for info in download_info["items"]:
            if isinstance(info, dict):
                # Get download URL to check file size and method
                full_path = info.get("full_path", "")
                wekeo_choices = info.get("wekeo_choices", "")

                if full_path and full_path.startswith("http"):
                    # Direct download (VITO, etc.)
                    auth_headers = self.auth_headers_func()
                    file_size = get_file_size(full_path, auth_headers)
                    total_size += file_size
                    download_method = "direct"
                elif wekeo_choices and full_path and not full_path.startswith("http"):
                    # WEKEO dataset
                    download_method = "wekeo"
                    # Estimate WEKEO file size
                    try:
                        # Import here to avoid circular import
                        from ..wekeo import WEKEOClient

                        wekeo_client = WEKEOClient()
                        file_size = wekeo_client.estimate_dataset_size(wekeo_choices)
                        total_size += file_size
                    except Exception as e:
                        logger.debug(f"Could not estimate WEKEO file size: {e}")
                        # Add default estimate of 500MB
                        total_size += 500 * 1024 * 1024
                else:
                    # Fallback to CLMS API URL (might not work for size check)
                    api_url = f"https://land.copernicus.eu/api/download/{info.get('UID', '')}/{info.get('@id', '')}"

                    # Check if this needs special access
                    if (
                        info.get("full_path") is None
                        and info.get("full_format") is None
                    ):
                        # This looks like a dataset that needs special access
                        logger.debug("Dataset appears to need special access")
                        file_size = 0  # Unknown size
                        download_method = "special_access"
                    else:
                        auth_headers = self.auth_headers_func()
                        file_size = get_file_size(api_url, auth_headers)
                        download_method = "clms_api"

                    total_size += file_size

        return total_size, download_method

    def _calculate_mock_dataset_size(self, download_info: list[dict[str, Any]]) -> int:
        """Calculate total size from mock data format."""
        total_size = 0.0

        for info in download_info:
            if isinstance(info, dict):
                size_str = info.get("file_size", "0")
                if isinstance(size_str, (str, int, float)):
                    try:
                        if isinstance(size_str, str):
                            # Remove any non-numeric characters except decimal point
                            clean_size = "".join(
                                c for c in size_str if c.isdigit() or c == "."
                            )
                            if clean_size:
                                total_size += float(clean_size)
                        else:
                            total_size += float(size_str)
                    except (ValueError, TypeError):
                        continue

        return int(total_size)

    def _make_request(
        self, method: str, endpoint: str, **kwargs: Any
    ) -> dict[str, Any]:
        """Make authenticated request to CLMS API."""
        url = urljoin(self.base_url, endpoint)

        # Set default headers
        headers = kwargs.get("headers", {})
        headers.update(
            {"Accept": "application/json", "Content-Type": "application/json"}
        )

        # Add authentication headers if configured
        try:
            auth_headers = self.auth_headers_func()
            if auth_headers:
                headers.update(auth_headers)
        except Exception as e:
            logger.warning(f"Authentication failed: {e}, proceeding without auth")

        kwargs["headers"] = headers

        try:
            logger.debug(f"Making {method} request to {url}")
            logger.debug(f"Headers: {headers}")
            logger.debug(f"Params: {kwargs.get('params', {})}")
            response = self.client.request(method, url, **kwargs)
            logger.debug(f"Response status: {response.status_code}")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error(f"API request failed: {e}")
            if "response" in locals():
                logger.debug(f"Response status: {response.status_code}")
                if hasattr(response, "text"):
                    logger.debug(f"Response body: {response.text}")
            raise

    def _get_mock_datasets(
        self, search_term: str | None = None, country: str | None = None
    ) -> list[dict[str, Any]]:
        """Return mock datasets for testing."""
        mock_datasets = [
            {
                "uid": "clms-hrvpp-vi-smv-10m-europe-yearly",
                "title": "Season Maximum Value 2017-present (raster 10 m), Europe, yearly",
                "description": "Maximum value that the Plant Phenology Index reaches during the vegetation growing season",
                "formats": ["GeoTIFF", "NetCDF"],
                "download_info": [
                    {
                        "id": "smv-2017-2024",
                        "temporal_extent": "2017-2024",
                        "spatial_resolution": "10m",
                        "projection": "EPSG:3035",
                        "prepackaged": True,
                        "file_size": "2500",
                    }
                ],
                "is_prepackaged": True,
                "download_method": "wekeo",
                "web_url": "https://land.copernicus.eu/en/products/vegetation/season-maximum-value-10m-europe-yearly",
                "streaming_services": {},
                "streaming_capabilities": {},
                "total_size_mb": 2500,
            },
            {
                "uid": "clms-hrvpp-vi-sav-10m-europe-yearly",
                "title": "Season Amplitude Value 2017-present (raster 10 m), Europe, yearly",
                "description": "Amplitude value of the Plant Phenology Index during the vegetation growing season",
                "formats": ["GeoTIFF"],
                "download_info": [
                    {
                        "id": "sav-2017-2024",
                        "temporal_extent": "2017-2024",
                        "spatial_resolution": "10m",
                        "projection": "EPSG:3035",
                        "prepackaged": False,
                        "file_size": "1800",
                    }
                ],
                "is_prepackaged": False,
                "download_method": "wekeo",
                "web_url": "https://land.copernicus.eu/en/products/vegetation/season-amplitude-value-10m-europe-yearly",
                "streaming_services": {},
                "streaming_capabilities": {},
                "total_size_mb": 1800,
            },
        ]

        # Filter by search term if provided
        if search_term:
            search_lower = search_term.lower()
            mock_datasets = [
                d
                for d in mock_datasets
                if search_lower in str(d["title"]).lower()
                or search_lower in str(d["description"]).lower()
            ]

        return mock_datasets
