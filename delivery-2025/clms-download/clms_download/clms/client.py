"""
CLMS API client for querying and retrieving dataset metadata.

This module provides the main CLMSClient class with core functionality for
dataset search, querying, and metadata retrieval.
"""

import httpx
from typing import Any, overload, Literal
from pathlib import Path
from loguru import logger
import geopandas as gpd
from shapely.geometry import box
import pandas as pd
from urllib.parse import urljoin
import re

from .auth import CLMSAuth
from .streaming import CLMSStreamingDiscovery
from .http_cache import CachedHttpClient
from .types import CLMSDataset, CLMSDownloadFeature, CLMSFeatureList, HttpClient
from dataclasses import asdict
from .utils import (
    convert_api_to_web_url,
    get_country_bounds,
    process_download_info,
    create_mock_datasets,
    create_mock_features,
)
from ..wekeo import WEKEOClient


class CLMSClient:
    """Client for CLMS API operations."""

    client: HttpClient

    def __init__(
        self, base_url: str = "https://land.copernicus.eu", use_cache: bool = True
    ):
        """Initialize CLMS client."""
        self.base_url = base_url
        self.auth = CLMSAuth()
        self.wekeo_client = WEKEOClient()

        # Use cached HTTP client for all operations (OWSLib capabilities cached at higher level)
        if use_cache:
            self.client = CachedHttpClient(timeout=30.0)
        else:
            self.client = httpx.Client(timeout=30.0)

        # Use the same client for both web pages and OWSLib calls (capabilities cached separately)
        self.streaming_discovery = CLMSStreamingDiscovery(
            web_client=self.client, owslib_client=self.client
        )

    def __enter__(self) -> "CLMSClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.client.close()
        self.wekeo_client.client.close()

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
        if self.auth.is_configured():
            try:
                auth_headers = self.auth.get_auth_headers()
                headers.update(auth_headers)
            except Exception as e:
                logger.warning(f"Authentication failed: {e}, proceeding without auth")
                # Don't raise, continue without auth

        kwargs["headers"] = headers

        try:
            logger.debug(f"Making {method} request to {url}")
            logger.debug(f"Headers: {headers}")
            logger.debug(f"Params: {kwargs.get('params', {})}")
            response = self.client.request(method, url, **kwargs)
            logger.debug(f"Response status: {response.status_code}")
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, Exception) as e:
            logger.error(f"API request failed: {e}")
            # Only log response details if response exists
            if "response" in locals():
                logger.debug(f"Response status: {response.status_code}")
                if hasattr(response, "text"):
                    logger.debug(f"Response body: {response.text}")
            raise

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
                processed_dataset = self._process_dataset_response(dataset)
                processed_datasets.append(asdict(processed_dataset))

            return processed_datasets

        except Exception as e:
            logger.error(f"Error searching datasets: {e}")
            # Return mock data for development/testing
            mock_datasets = create_mock_datasets(search_term, country)
            return [asdict(ds) for ds in mock_datasets]

    def _process_dataset_response(self, dataset: dict[str, Any]) -> CLMSDataset:
        """Process a single dataset response from the API."""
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

        # Process download information
        auth_headers = None
        if self.auth.is_configured():
            try:
                auth_headers = self.auth.get_auth_headers()
            except Exception:
                pass

        total_size, download_method = process_download_info(
            download_info, dataset.get("UID", ""), auth_headers
        )

        # Handle WEKEO size estimation
        if download_method == "wekeo":
            if isinstance(download_info, dict) and "items" in download_info:
                for info in download_info["items"]:
                    if isinstance(info, dict):
                        wekeo_choices = info.get("wekeo_choices", "")
                        if wekeo_choices:
                            try:
                                estimated_size = (
                                    self.wekeo_client.estimate_dataset_size(
                                        wekeo_choices
                                    )
                                )
                                total_size = estimated_size
                            except Exception as e:
                                logger.debug(f"Could not estimate WEKEO file size: {e}")

        # Convert API URL to web URL
        web_url = convert_api_to_web_url(dataset.get("@id", ""))

        # Discover streaming services from the web page
        streaming_services = self.streaming_discovery.discover_streaming_services(
            web_url
        )

        # Test streaming service capabilities
        streaming_capabilities = self.streaming_discovery.test_service_capabilities(
            streaming_services
        )

        # Filter out non-working services
        working_services = {}
        working_capabilities = {}
        for service_type, service_url in streaming_services.items():
            cap_result = streaming_capabilities.get(service_type)
            if cap_result and cap_result.status == "success":
                working_services[service_type] = service_url
                working_capabilities[service_type] = cap_result

        return CLMSDataset(
            uid=dataset.get("UID", ""),
            title=dataset.get("title", ""),
            description=dataset.get("description", ""),
            formats=dataset.get("dataset_full_format", []),
            download_info=download_info,
            is_prepackaged=is_prepackaged,
            download_method=download_method,
            web_url=web_url,
            streaming_services=working_services,
            streaming_capabilities=working_capabilities,
            total_size_mb=total_size / (1024 * 1024) if total_size > 0 else 0,
        )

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

    @overload
    def query_dataset(
        self,
        dataset_uid: str,
        country: str | None = None,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        return_details: Literal[False] = False,
    ) -> list[dict[str, Any]]: ...

    @overload
    def query_dataset(
        self,
        dataset_uid: str,
        country: str | None = None,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        return_details: Literal[True] = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]: ...

    def query_dataset(
        self,
        dataset_uid: str,
        country: str | None = None,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        return_details: bool = False,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, Any] | None]:
        """Query specific dataset and return download features with optional dataset details."""
        logger.debug(f"Querying dataset {dataset_uid}")

        dataset_details = None
        try:
            # First, get detailed dataset information
            dataset_details = self._get_dataset_details(dataset_uid)

            # Check if this dataset has prepackaged options
            download_info = dataset_details.get("dataset_download_information", {})
            logger.debug(f"Dataset download info: {download_info}")

            # Process prepackaged features
            prepackaged_features = self._process_prepackaged_features(
                dataset_details, bbox, start_date, end_date, country
            )

            if prepackaged_features:
                features_dict = []
                for feature in prepackaged_features:
                    feature_dict = asdict(feature)
                    # Add geometry field (using bbox if provided, otherwise default)
                    tile_bbox = bbox or [4.5, 57.5, 31.5, 71.5]  # Norway bbox
                    feature_dict["geometry"] = box(
                        tile_bbox[0], tile_bbox[1], tile_bbox[2], tile_bbox[3]
                    )
                    features_dict.append(feature_dict)

                if return_details:
                    return features_dict, dataset_details
                else:
                    return features_dict

        except Exception as e:
            logger.error(f"Error querying real dataset {dataset_uid}: {e}")

        # Fallback to mock data
        mock_features = create_mock_features(
            dataset_uid, country, bbox, start_date, end_date
        )
        features_dict = []
        for feature in mock_features:
            feature_dict = asdict(feature)
            # Add geometry field (using bbox if provided, otherwise default)
            tile_bbox = bbox or [4.5, 57.5, 31.5, 71.5]  # Norway bbox
            feature_dict["geometry"] = box(
                tile_bbox[0], tile_bbox[1], tile_bbox[2], tile_bbox[3]
            )
            feature_dict["year"] = feature_dict[
                "download_info_id"
            ]  # For backward compatibility
            feature_dict["checksum"] = (
                f"sha256:{feature_dict['download_info_id']}abcdef123456"  # Mock checksum
            )
            features_dict.append(feature_dict)

        if return_details:
            return features_dict, dataset_details
        else:
            return features_dict

    def get_dataset_info(self, dataset_uid: str) -> dict[str, Any]:
        """Get formatted dataset information for display."""
        try:
            dataset_details = self._get_dataset_details(dataset_uid)
            return self._format_dataset_for_display(dataset_details)
        except Exception as e:
            logger.error(f"Error getting dataset info for {dataset_uid}: {e}")
            return {
                "uid": dataset_uid,
                "title": "Unknown Dataset",
                "description": "Dataset information not available",
                "total_size_mb": 0,
                "is_prepackaged": False,
                "download_method": "unknown",
                "web_url": "",
                "streaming_services": {},
                "streaming_capabilities": {},
            }

    def _format_dataset_for_display(
        self, dataset_details: dict[str, Any]
    ) -> dict[str, Any]:
        """Format dataset details for display."""
        dataset = self._process_dataset_response(dataset_details)
        # Convert to dict format for compatibility with display function
        return {
            "uid": dataset.uid,
            "title": dataset.title,
            "description": dataset.description,
            "total_size_mb": dataset.total_size_mb,
            "is_prepackaged": dataset.is_prepackaged,
            "download_method": dataset.download_method,
            "web_url": dataset.web_url,
            "streaming_services": dataset.streaming_services,
            "streaming_capabilities": {
                service: asdict(cap)
                for service, cap in dataset.streaming_capabilities.items()
            },
        }

    def _process_prepackaged_features(
        self,
        dataset_details: dict[str, Any],
        bbox: list[float] | None,
        start_date: str | None,
        end_date: str | None,
        country: str | None,
    ) -> CLMSFeatureList:
        """Process prepackaged features from dataset details."""
        download_info = dataset_details.get("dataset_download_information", {})
        dataset_uid = dataset_details.get("UID", "")
        prepackaged_features = []

        # Convert API URL to web URL for the dataset
        web_url = convert_api_to_web_url(dataset_details.get("@id", ""))

        # Handle the API response structure
        if isinstance(download_info, dict) and "items" in download_info:
            items = download_info["items"]

            # Discover streaming services once per dataset (not per file)
            streaming_services = self.streaming_discovery.discover_streaming_services(
                web_url
            )
            streaming_capabilities = self.streaming_discovery.test_service_capabilities(
                streaming_services
            )

            # Filter out non-working services
            working_services = {}
            working_capabilities = {}
            for service_type, service_url in streaming_services.items():
                cap_result = streaming_capabilities.get(service_type)
                if cap_result and cap_result.status == "success":
                    working_services[service_type] = service_url
                    working_capabilities[service_type] = cap_result

            for info in items:
                if isinstance(info, dict):
                    feature = self._create_feature_from_download_info(
                        info,
                        dataset_details,
                        bbox,
                        start_date,
                        end_date,
                        country,
                        working_services,
                        working_capabilities,
                        web_url,
                    )
                    prepackaged_features.append(feature)

        return prepackaged_features

    def _create_feature_from_download_info(
        self,
        info: dict[str, Any],
        dataset_details: dict[str, Any],
        bbox: list[float] | None,
        start_date: str | None,
        end_date: str | None,
        country: str | None,
        streaming_services: dict[str, str] | None = None,
        streaming_capabilities: dict[str, Any] | None = None,
        web_url: str | None = None,
    ) -> CLMSDownloadFeature:
        """Create a download feature from download info."""
        dataset_uid = dataset_details.get("UID", "")
        full_path = info.get("full_path", "")
        wekeo_choices = info.get("wekeo_choices", "")

        # Determine download method and URL
        if full_path and full_path.startswith("http"):
            # Direct download URL (VITO, etc.)
            download_url = full_path
            filename_from_url = Path(full_path).name
            auth_headers = None
            if self.auth.is_configured():
                try:
                    auth_headers = self.auth.get_auth_headers()
                except Exception:
                    pass
            file_size = self._get_file_size(download_url, auth_headers)
            download_method = "direct"
        elif wekeo_choices and full_path and not full_path.startswith("http"):
            # WEKEO dataset - use wekeo_choices for download
            download_url = "wekeo://" + full_path  # Special protocol for WEKEO
            filename_from_url = f"{dataset_uid}_{info.get('name', 'data').lower()}_{info.get('collection', '').lower()}.{info.get('full_format', 'tiff').lower()}"

            # Estimate WEKEO file size based on query parameters
            try:
                file_size = self.wekeo_client.estimate_dataset_size(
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
                auth_headers = None
                if self.auth.is_configured():
                    try:
                        auth_headers = self.auth.get_auth_headers()
                    except Exception:
                        pass
                file_size = self._get_file_size(download_url, auth_headers)
                download_method = "clms_api"

        # Use pre-discovered streaming services if provided, otherwise discover them
        if streaming_services is not None and streaming_capabilities is not None:
            working_services = streaming_services
            working_capabilities = streaming_capabilities
        else:
            # Fallback: discover streaming services for this dataset (slower)
            if web_url is None:
                web_url = convert_api_to_web_url(dataset_details.get("@id", ""))
            discovered_services = self.streaming_discovery.discover_streaming_services(
                web_url
            )
            discovered_capabilities = (
                self.streaming_discovery.test_service_capabilities(discovered_services)
            )

            # Filter out non-working services
            working_services = {}
            working_capabilities = {}
            for service_type, service_url in discovered_services.items():
                cap_result = discovered_capabilities.get(service_type)
                if cap_result and cap_result.status == "success":
                    working_services[service_type] = service_url
                    working_capabilities[service_type] = cap_result

        return CLMSDownloadFeature(
            dataset_uid=dataset_uid,
            download_info_id=info.get("@id", info.get("id", "")),
            title=f"Prepackaged {info.get('name', 'dataset')} ({info.get('full_format', 'Unknown format')})",
            filename=filename_from_url,
            download_url=download_url,
            file_size=file_size,
            format=info.get("full_format", "Unknown"),
            collection=info.get("collection", ""),
            full_path=full_path,
            source=info.get("full_source", "EEA"),
            prepackaged=True,
            download_method=download_method,
            wekeo_choices=wekeo_choices,
            web_url=web_url or "",
            streaming_services=working_services,
            streaming_capabilities=working_capabilities,
            country=country or "EU",
        )

    def _get_file_size(
        self, url: str, auth_headers: dict[str, str] | None = None
    ) -> int:
        """Get file size using HEAD request."""
        try:
            headers = auth_headers or {}
            response = self.client.head(url, headers=headers)

            if response.status_code == 200 and "content-length" in response.headers:
                return int(response.headers["content-length"])
            else:
                logger.debug(
                    f"Could not get file size for {url}: status {response.status_code}"
                )
                return 0

        except Exception as e:
            logger.debug(f"Error getting file size for {url}: {e}")
            return 0

    def save_to_geopackage(
        self, features: list[dict[str, Any]], output_path: Path
    ) -> None:
        """Save features to a geopackage file."""
        if not features:
            logger.warning("No features to save")
            return

        # Convert to GeoDataFrame
        df_data = []
        geometries = []

        for feature in features:
            # Create a bbox geometry (would need to be enhanced for real spatial data)
            geometry = feature.get(
                "geometry", box(-10, 35, 45, 72)
            )  # Default Europe bbox
            geometries.append(geometry)

            # Start with the feature data
            feature_data = feature.copy()

            # Remove geometry from feature data (it's handled separately)
            feature_data.pop("geometry", None)

            # Flatten streaming services into separate columns
            streaming_services = feature_data.pop("streaming_services", {})
            streaming_capabilities = feature_data.pop("streaming_capabilities", {})

            for service_type, service_url in streaming_services.items():
                feature_data[f"{service_type}_url"] = service_url

                # Add capability test results
                cap_result = streaming_capabilities.get(service_type, {})
                if isinstance(cap_result, dict):
                    feature_data[f"{service_type}_status"] = cap_result.get(
                        "status", "unknown"
                    )
                    if cap_result.get("error"):
                        feature_data[f"{service_type}_error"] = cap_result["error"]
                    if cap_result.get("info"):
                        feature_data[f"{service_type}_info"] = cap_result["info"]
                elif hasattr(cap_result, "status"):  # Handle dataclass
                    feature_data[f"{service_type}_status"] = cap_result.status
                    if cap_result.error:
                        feature_data[f"{service_type}_error"] = cap_result.error
                    if cap_result.info:
                        feature_data[f"{service_type}_info"] = cap_result.info

            df_data.append(feature_data)

        df = pd.DataFrame(df_data)
        gdf = gpd.GeoDataFrame(df, geometry=geometries, crs="EPSG:4326")

        # Save to geopackage
        gdf.to_file(output_path, driver="GPKG", layer="clms_downloads")

        logger.info(f"Saved {len(features)} features to {output_path}")

    def get_country_bounds(self, country_code: str) -> list[float] | None:
        """Get bounding box for a country."""
        return get_country_bounds(country_code)

    def _get_mock_datasets(
        self, search_term: str | None = None, country: str | None = None
    ) -> list[dict[str, Any]]:
        """Get mock datasets for testing."""
        mock_datasets = create_mock_datasets(search_term, country)
        return [asdict(ds) for ds in mock_datasets]

    def _get_mock_features(
        self,
        dataset_uid: str,
        country: str | None = None,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Get mock features for testing."""
        mock_features = create_mock_features(
            dataset_uid, country, bbox, start_date, end_date
        )
        features_dict = []
        for feature in mock_features:
            feature_dict = asdict(feature)
            # Add geometry field (using bbox if provided, otherwise default)
            tile_bbox = bbox or [4.5, 57.5, 31.5, 71.5]  # Norway bbox
            feature_dict["geometry"] = box(
                tile_bbox[0], tile_bbox[1], tile_bbox[2], tile_bbox[3]
            )
            feature_dict["year"] = feature_dict[
                "download_info_id"
            ]  # For backward compatibility
            feature_dict["checksum"] = (
                f"sha256:{feature_dict['download_info_id']}abcdef123456"  # Mock checksum
            )
            features_dict.append(feature_dict)
        return features_dict

    # Backward compatibility methods for streaming functionality
    def _discover_streaming_services(self, web_url: str) -> dict[str, str]:
        """Discover streaming services (backward compatibility)."""
        return self.streaming_discovery.discover_streaming_services(web_url)

    def _test_service_capabilities(self, services: dict[str, str]) -> dict[str, Any]:
        """Test service capabilities (backward compatibility)."""
        capabilities = self.streaming_discovery.test_service_capabilities(services)
        # Convert dataclasses to dictionaries for backward compatibility
        result: dict[str, Any] = {}
        for service_type, cap_result in capabilities.items():
            if hasattr(cap_result, "status"):
                result[service_type] = asdict(cap_result)
            else:
                # cap_result is already a dict in this case
                result[service_type] = (
                    cap_result if isinstance(cap_result, dict) else asdict(cap_result)
                )
        return result

    def _test_single_service(self, service_type: str, service_url: str) -> bool:
        """Test single service (backward compatibility)."""
        return self.streaming_discovery._test_single_service(service_type, service_url)

    def _fix_and_expand_services(self, services: dict[str, str]) -> dict[str, str]:
        """Fix and expand services (backward compatibility)."""
        return self.streaming_discovery._fix_and_expand_services(services)

    def _fix_service_url(self, url: str, service_type: str) -> str | None:
        """Fix service URL (backward compatibility)."""
        if not url:
            return None

        # Try multiple URL variations, prioritizing correct service parameters
        candidates = []

        # Check if service parameter needs fixing
        if "?service=" in url.lower():
            # Extract the service parameter value
            service_match = re.search(r"[?&]service=([^&]+)", url, flags=re.IGNORECASE)
            if service_match:
                service_param = service_match.group(1).lower()
                expected_service = service_type.upper()

                if service_param != expected_service.lower():
                    # First try the corrected service parameter
                    fixed_url = re.sub(
                        r"([?&])service=[^&]+",
                        f"\\1service={expected_service}",
                        url,
                        flags=re.IGNORECASE,
                    )
                    candidates.append(fixed_url)

                    # Also try removing service parameter entirely and rebuilding
                    no_service_url = re.sub(
                        r"[?&]service=[^&]+&?", "", url, flags=re.IGNORECASE
                    )
                    no_service_url = re.sub(
                        r"[?&]$", "", no_service_url
                    )  # Clean trailing ? or &
                    if no_service_url != url:
                        # Add correct service and request parameters
                        separator = "&" if "?" in no_service_url else "?"
                        candidates.append(
                            f"{no_service_url}{separator}request=GetCapabilities&service={expected_service}"
                        )

                    # Finally try the original (even though it has wrong service param)
                    candidates.append(url)
                else:
                    # Service parameter is correct, use original first
                    candidates.append(url)
            else:
                candidates.append(url)
        else:
            candidates.append(url)

        # Add standard GetCapabilities format if not present
        if "getcapabilities" not in url.lower():
            base_url = url.split("?")[0]
            standard_url = (
                f"{base_url}?request=GetCapabilities&service={service_type.upper()}"
            )
            if standard_url not in candidates:
                candidates.append(standard_url)

        # Test each candidate
        for candidate in candidates:
            if self._test_single_service(service_type, candidate):
                return candidate

        return None

    def _extract_base_url(self, service_url: str) -> str | None:
        """Extract base URL (backward compatibility)."""
        from .utils import extract_base_url

        return extract_base_url(service_url)

    def clear_http_cache(self) -> None:
        """Clear the HTTP cache if using cached client."""
        if hasattr(self.client, "clear_cache"):
            self.client.clear_cache()
            logger.info("HTTP cache cleared")
        else:
            logger.warning("No cache to clear (caching disabled)")

    def get_cache_stats(self) -> dict[str, Any]:
        """Get HTTP cache statistics if using cached client."""
        if hasattr(self.client, "get_cache_stats"):
            return self.client.get_cache_stats()
        else:
            return {"error": "Caching disabled"}

    def close(self) -> None:
        """Close the client and all resources."""
        self.client.close()
        self.wekeo_client.client.close()
