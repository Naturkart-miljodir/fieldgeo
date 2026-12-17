"""
Dataset query functionality for CLMS API.
"""

import httpx
from typing import Any
from collections.abc import Callable
from pathlib import Path
from loguru import logger
from urllib.parse import urljoin
from shapely.geometry import box

from .file_utils import get_file_size
from .streaming import StreamingServiceDiscovery


class DatasetQuerier:
    """Handles querying specific datasets for download features."""

    def __init__(
        self,
        client: httpx.Client,
        base_url: str,
        auth_headers_func: Callable[[], dict[str, str]],
    ):
        """
        Initialize dataset querier.

        Args:
            client: HTTP client for making requests
            base_url: Base URL for the API
            auth_headers_func: Function that returns authentication headers
        """
        self.client = client
        self.base_url = base_url
        self.auth_headers_func = auth_headers_func
        self.streaming_discovery = StreamingServiceDiscovery(client)

    def query_dataset(
        self,
        dataset_uid: str,
        country: str | None = None,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query specific dataset and return download features."""
        logger.info(f"Querying dataset {dataset_uid}")

        try:
            # First, get detailed dataset information
            dataset_details = self._get_dataset_details(dataset_uid)

            # Check if this dataset has prepackaged options
            download_info = dataset_details.get("dataset_download_information", {})
            logger.debug(f"Dataset download info: {download_info}")

            # Look for prepackaged collections
            prepackaged_features = []

            # Handle the API response structure
            if isinstance(download_info, dict) and "items" in download_info:
                items = download_info["items"]
                for info in items:
                    if isinstance(info, dict):
                        feature = self._process_download_info(
                            info,
                            dataset_uid,
                            dataset_details,
                            country,
                            bbox,
                            start_date,
                            end_date,
                        )
                        prepackaged_features.append(feature)

            if prepackaged_features:
                return prepackaged_features

        except Exception as e:
            logger.error(f"Error querying real dataset {dataset_uid}: {e}")

        # Fallback to mock data
        return self._get_mock_features(dataset_uid, country, bbox, start_date, end_date)

    def _get_dataset_details(self, dataset_uid: str) -> dict[str, Any]:
        """Get detailed information for a specific dataset."""
        params = {
            "portal_type": "DataSet",
            "UID": dataset_uid,
            "metadata_fields": [
                "UID",
                "title",
                "description",
                "dataset_full_format",
                "dataset_download_information",
                "@id",  # Include web URL
            ],
        }

        response = self._make_request("GET", "api/@search", params=params)
        items = response.get("items", [])

        if items:
            return items[0]
        else:
            raise ValueError(f"Dataset {dataset_uid} not found")

    def _process_download_info(
        self,
        info: dict[str, Any],
        dataset_uid: str,
        dataset_details: dict[str, Any],
        country: str | None,
        bbox: list[float] | None,
        start_date: str | None,
        end_date: str | None,
    ) -> dict[str, Any]:
        """Process download information to create a feature."""
        # These appear to be prepackaged full dataset downloads
        full_path = info.get("full_path", "")
        wekeo_choices = info.get("wekeo_choices", "")

        # Determine download method and URL
        if full_path and full_path.startswith("http"):
            # Direct download URL (VITO, etc.)
            download_url = full_path
            filename_from_url = Path(full_path).name
            auth_headers = self.auth_headers_func()
            file_size = get_file_size(download_url, auth_headers)
            download_method = "direct"
        elif wekeo_choices and full_path and not full_path.startswith("http"):
            # WEKEO dataset - use wekeo_choices for download
            download_url = "wekeo://" + full_path  # Special protocol for WEKEO
            filename_from_url = f"{dataset_uid}_{info.get('name', 'data').lower()}_{info.get('collection', '').lower()}.{info.get('full_format', 'tiff').lower()}"

            # Estimate WEKEO file size based on query parameters
            try:
                # Import here to avoid circular import
                from ..wekeo import WEKEOClient

                wekeo_client = WEKEOClient()
                file_size = wekeo_client.estimate_dataset_size(
                    wekeo_choices=wekeo_choices,
                    bbox=bbox,
                    start_date=start_date,
                    end_date=end_date,
                )
                logger.debug(
                    f"Estimated WEKEO file size: {file_size / (1024 * 1024):.1f} MB"
                )
            except Exception as e:
                logger.debug(f"Could not estimate WEKEO file size: {e}")
                file_size = 500 * 1024 * 1024  # Default to 500MB

            download_method = "wekeo"
        else:
            # CLMS API download (might not work)
            download_url = f"https://land.copernicus.eu/api/download/{dataset_uid}/{info.get('@id', '')}"
            filename_from_url = f"{dataset_uid}_{info.get('name', 'data').lower()}.{info.get('full_format', 'unknown').lower()}"

            # Some datasets might require special handling
            if info.get("full_path") is None and info.get("full_format") is None:
                # This looks like a dataset that needs special access
                logger.debug(
                    f"Dataset {dataset_uid} appears to need special access - no direct download available"
                )
                file_size = 0  # Unknown size
                download_method = "special_access"
            else:
                auth_headers = self.auth_headers_func()
                file_size = get_file_size(download_url, auth_headers)
                download_method = "clms_api"

        # Convert API URL to web URL for the dataset
        web_url = ""
        api_url = dataset_details.get("@id", "")
        if api_url and "/api/" in api_url:
            web_url = api_url.replace("/api/", "/")

        # Discover streaming services for this dataset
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

        feature = {
            "dataset_uid": dataset_uid,
            "download_info_id": info.get("@id", info.get("id")),
            "title": f"Prepackaged {info.get('name', 'dataset')} ({info.get('full_format', 'Unknown format')})",
            "filename": filename_from_url,
            "download_url": download_url,
            "file_size": file_size,
            "format": info.get("full_format", "Unknown"),
            "collection": info.get("collection", ""),
            "full_path": full_path,
            "source": info.get("full_source", "EEA"),
            "prepackaged": True,
            "download_method": download_method,
            "wekeo_choices": wekeo_choices,
            "web_url": web_url,
            "streaming_services": working_services,
            "streaming_capabilities": working_capabilities,
            "geometry": box(bbox[0], bbox[1], bbox[2], bbox[3])
            if bbox
            else box(-10, 35, 45, 72),  # Europe bbox
            "country": country or "EU",
        }

        return feature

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

    def _get_mock_features(
        self,
        dataset_uid: str,
        country: str | None = None,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Generate mock features for testing."""
        features = []

        # Norway bounding box (approximate)
        norway_bbox = [4.5, 57.5, 31.5, 71.5]

        # Generate mock tiles
        years = ["2017", "2018", "2019", "2020", "2021", "2022", "2023", "2024"]

        # Filter years by date range if provided
        if start_date:
            start_year = int(start_date.split("-")[0])
            years = [y for y in years if int(y) >= start_year]
        if end_date:
            end_year = int(end_date.split("-")[0])
            years = [y for y in years if int(y) <= end_year]

        # Use provided bbox or Norway bbox
        tile_bbox = bbox or norway_bbox

        for year in years:
            feature = {
                "dataset_uid": dataset_uid,
                "year": year,
                "filename": f"clms_hrvpp_vi_smv_10m_europe_{year}.tif",
                "download_url": f"https://land.copernicus.eu/api/download/{dataset_uid}/{year}",
                "file_size": 1024 * 1024 * 150,  # ~150MB
                "checksum": f"sha256:{year}abcdef123456",
                "temporal_extent": f"{year}-01-01/{year}-12-31",
                "spatial_resolution": "10m",
                "projection": "EPSG:3035",
                "web_url": "https://land.copernicus.eu/en/products/vegetation/season-maximum-value-10m-europe-yearly",
                "streaming_services": {},
                "streaming_capabilities": {},
                "geometry": box(tile_bbox[0], tile_bbox[1], tile_bbox[2], tile_bbox[3]),
                "country": country or "NO",
                "format": "GeoTIFF",
            }
            features.append(feature)

        return features
