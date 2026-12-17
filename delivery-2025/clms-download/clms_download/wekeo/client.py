"""
WEKEO API client module.

This module provides the main client for interacting with the WEKEO HDA API,
including search, download initiation, and status checking.
"""

from typing import Any
from loguru import logger
import httpx

from .auth import WEKEOAuth
from .utils import process_wekeo_query, estimate_dataset_size


class WEKEOClient:
    """Client for WEKEO HDA API operations."""

    def __init__(self, auth: WEKEOAuth | None = None):
        """Initialize WEKEO client."""
        self.auth = auth or WEKEOAuth()
        self.base_url = self.auth.config.get(
            "base_url", "https://gateway.prod.wekeo2.eu"
        )
        self.client = httpx.Client(timeout=300.0)

    def __enter__(self) -> "WEKEOClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.client.close()

    def _make_request(
        self, method: str, endpoint: str, **kwargs: Any
    ) -> dict[str, Any]:
        """Make authenticated request to WEKEO API."""
        url = f"{self.base_url}{endpoint}"

        # Set default headers
        headers = kwargs.get("headers", {})
        if self.auth.is_configured():
            headers.update(self.auth.get_auth_headers())

        kwargs["headers"] = headers

        try:
            logger.debug(f"Making {method} request to {url}")
            response = self.client.request(method, url, **kwargs)
            logger.debug(f"Response status: {response.status_code}")
            response.raise_for_status()

            # Handle different response types
            content_type = response.headers.get("content-type", "")
            if "application/json" in content_type:
                return response.json()
            else:
                return {"content": response.content, "headers": dict(response.headers)}

        except httpx.HTTPError as e:
            logger.error(f"WEKEO API request failed: {e}")
            if hasattr(e, "response") and hasattr(e.response, "text"):
                logger.debug(f"Response body: {e.response.text}")
            raise

    def get_dataset_metadata(self, dataset_id: str) -> dict[str, Any]:
        """Get metadata for a specific dataset."""
        # Replace : with %3A for URL encoding
        encoded_dataset_id = dataset_id.replace(":", "%3A")
        endpoint = f"/hda-broker/api/v1/dataaccess/queryable/{encoded_dataset_id}"
        return self._make_request("GET", endpoint)

    def search_data(self, query: dict[str, Any]) -> dict[str, Any]:
        """Search for data using the provided query."""
        endpoint = "/hda-broker/api/v1/dataaccess/search"
        return self._make_request("POST", endpoint, json=query)

    def check_request_status(self, job_id: str) -> dict[str, Any]:
        """Check the status of a data request."""
        # Use the different broker URL for status checks
        status_url = f"https://wekeo-broker.prod.wekeo2.eu/databroker/datarequest/status/{job_id}"

        headers = {}
        if self.auth.is_configured():
            headers.update(self.auth.get_auth_headers())

        try:
            response = self.client.get(status_url, headers=headers)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error(f"Error checking request status: {e}")
            raise

    def get_results(self, job_id: str) -> dict[str, Any]:
        """Get results for a completed job."""
        # Use the different broker URL for results
        results_url = f"https://wekeo-broker.prod.wekeo2.eu/databroker/datarequest/jobs/{job_id}/result"

        headers = {}
        if self.auth.is_configured():
            headers.update(self.auth.get_auth_headers())

        try:
            response = self.client.get(results_url, headers=headers)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPError as e:
            logger.error(f"Error getting results: {e}")
            raise

    def initiate_download(self, download_request: dict[str, Any]) -> dict[str, Any]:
        """Initiate download for the dataset."""
        endpoint = "/hda-broker/api/v1/dataaccess/download"
        return self._make_request("POST", endpoint, json=download_request)

    def download_file(self, download_id: str) -> bytes:
        """Download the actual file data."""
        endpoint = f"/hda-broker/api/v1/dataaccess/download/{download_id}"
        response_data = self._make_request("GET", endpoint)

        # The response should contain the actual file content
        if isinstance(response_data, dict) and "content" in response_data:
            return response_data["content"]
        else:
            raise ValueError("Unexpected response format for file download")

    def accept_license(self, license_id: str) -> bool:
        """Accept terms and conditions for a dataset license."""
        endpoint = f"/hda-broker/api/v1/termsaccepted/{license_id}"
        try:
            self._make_request("PUT", endpoint)
            logger.info(f"Successfully accepted license: {license_id}")
            return True
        except Exception as e:
            logger.error(f"Error accepting license {license_id}: {e}")
            return False

    def process_wekeo_query(
        self,
        wekeo_choices: str,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """Process WEKEO query choices and create a proper API query."""
        return process_wekeo_query(wekeo_choices, bbox, start_date, end_date)

    def estimate_dataset_size(
        self,
        wekeo_choices: str,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> int:
        """Estimate the size of a WEKEO dataset based on query parameters."""
        return estimate_dataset_size(wekeo_choices, bbox, start_date, end_date)
