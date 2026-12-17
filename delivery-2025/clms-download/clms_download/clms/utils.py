"""
CLMS utility functions.

This module provides utility functions for CLMS operations.
"""

import re
from typing import Any
from loguru import logger
import httpx

from .types import CLMSDataset, CLMSDownloadFeature


def convert_api_to_web_url(api_url: str) -> str:
    """Convert API URL to web URL."""
    if api_url and "/api/" in api_url:
        return api_url.replace("/api/", "/")
    return api_url


def get_country_bounds(country_code: str) -> list[float] | None:
    """Get bounding box for a country."""
    # Mock implementation - in real version would query a service
    country_bounds: dict[str, list[float]] = {
        "NO": [4.5, 57.5, 31.5, 71.5],  # Norway
        "DE": [5.9, 47.3, 15.0, 55.1],  # Germany
        "FR": [-5.1, 42.3, 8.2, 51.1],  # France
        "EU": [-10, 35, 45, 72],  # Europe
    }

    return country_bounds.get(country_code.upper())


def get_file_size_from_url(url: str, auth_headers: dict[str, str] | None = None) -> int:
    """Get file size using HEAD request."""
    try:
        headers = auth_headers or {}

        with httpx.Client(timeout=30.0) as client:
            response = client.head(url, headers=headers)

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


def process_download_info(
    download_info: dict[str, Any] | list[dict[str, Any]],
    dataset_uid: str,
    auth_headers: dict[str, str] | None = None,
) -> tuple[int, str]:
    """
    Process download information and return total size and download method.

    Returns:
        tuple: (total_size_bytes, download_method)
    """
    total_size = 0
    download_method = "unknown"

    if isinstance(download_info, dict) and "items" in download_info:
        for info in download_info["items"]:
            if isinstance(info, dict):
                full_path = info.get("full_path", "")
                wekeo_choices = info.get("wekeo_choices", "")

                if full_path and full_path.startswith("http"):
                    # Direct download URL (VITO, etc.)
                    file_size = get_file_size_from_url(full_path, auth_headers)
                    total_size += file_size
                    download_method = "direct"
                elif wekeo_choices and full_path and not full_path.startswith("http"):
                    # WEKEO dataset
                    download_method = "wekeo"
                    # Would need WEKEOClient to estimate size
                    total_size += 500 * 1024 * 1024  # Default 500MB
                else:
                    # CLMS API URL
                    api_url = f"https://land.copernicus.eu/api/download/{dataset_uid}/{info.get('@id', '')}"

                    if (
                        info.get("full_path") is None
                        and info.get("full_format") is None
                    ):
                        download_method = "special_access"
                        file_size = 0
                    else:
                        file_size = get_file_size_from_url(api_url, auth_headers)
                        download_method = "clms_api"

                    total_size += file_size

    return total_size, download_method


def create_mock_datasets(
    search_term: str | None = None, country: str | None = None
) -> list[CLMSDataset]:
    """Create mock datasets for testing."""
    mock_datasets = [
        CLMSDataset(
            uid="clms-hrvpp-vi-smv-10m-europe-yearly",
            title="Season Maximum Value 2017-present (raster 10 m), Europe, yearly",
            description="Maximum value that the Plant Phenology Index reaches during the vegetation growing season",
            formats=["GeoTIFF", "NetCDF"],
            download_info=[
                {
                    "id": "smv-2017-2024",
                    "temporal_extent": "2017-2024",
                    "spatial_resolution": "10m",
                    "projection": "EPSG:3035",
                    "prepackaged": True,
                    "file_size": "2500",
                }
            ],
            is_prepackaged=True,
            download_method="wekeo",
            web_url="https://land.copernicus.eu/en/products/vegetation/season-maximum-value-10m-europe-yearly",
            streaming_services={},
            streaming_capabilities={},
            total_size_mb=2500,
        ),
        CLMSDataset(
            uid="clms-hrvpp-vi-sav-10m-europe-yearly",
            title="Season Amplitude Value 2017-present (raster 10 m), Europe, yearly",
            description="Amplitude value of the Plant Phenology Index during the vegetation growing season",
            formats=["GeoTIFF"],
            download_info=[
                {
                    "id": "sav-2017-2024",
                    "temporal_extent": "2017-2024",
                    "spatial_resolution": "10m",
                    "projection": "EPSG:3035",
                    "prepackaged": False,
                    "file_size": "1800",
                }
            ],
            is_prepackaged=False,
            download_method="wekeo",
            web_url="https://land.copernicus.eu/en/products/vegetation/season-amplitude-value-10m-europe-yearly",
            streaming_services={},
            streaming_capabilities={},
            total_size_mb=1800,
        ),
    ]

    # Filter by search term if provided
    if search_term:
        search_lower = search_term.lower()
        mock_datasets = [
            d
            for d in mock_datasets
            if search_lower in d.title.lower() or search_lower in d.description.lower()
        ]

    return mock_datasets


def create_mock_features(
    dataset_uid: str,
    country: str | None = None,
    bbox: list[float] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[CLMSDownloadFeature]:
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
        feature = CLMSDownloadFeature(
            dataset_uid=dataset_uid,
            download_info_id=year,
            title=f"Season Maximum Value {year}",
            filename=f"clms_hrvpp_vi_smv_10m_europe_{year}.tif",
            download_url=f"https://land.copernicus.eu/api/download/{dataset_uid}/{year}",
            file_size=1024 * 1024 * 150,  # ~150MB
            format="GeoTIFF",
            collection="",
            full_path="",
            source="EEA",
            prepackaged=True,
            download_method="clms_api",
            wekeo_choices="",
            web_url="https://land.copernicus.eu/en/products/vegetation/season-maximum-value-10m-europe-yearly",
            streaming_services={},
            streaming_capabilities={},
            country=country or "NO",
        )
        features.append(feature)

    return features


def fix_service_url(url: str, service_type: str) -> str | None:
    """Fix common issues in service URLs."""
    if not url:
        return None

    # Check if service parameter needs fixing
    if "?service=" in url.lower():
        # Extract the service parameter value
        service_match = re.search(r"[?&]service=([^&]+)", url, flags=re.IGNORECASE)
        if service_match:
            service_param = service_match.group(1).lower()
            expected_service = service_type.upper()

            if service_param != expected_service.lower():
                # Fix the service parameter
                fixed_url = re.sub(
                    r"([?&])service=[^&]+",
                    f"\\1service={expected_service}",
                    url,
                    flags=re.IGNORECASE,
                )
                return fixed_url

    # Add standard GetCapabilities format if not present
    if "getcapabilities" not in url.lower():
        base_url = url.split("?")[0]
        standard_url = (
            f"{base_url}?request=GetCapabilities&service={service_type.upper()}"
        )
        return standard_url

    return url


def extract_base_url(service_url: str) -> str | None:
    """Extract base URL from a service URL for opportunistic discovery."""
    if not service_url:
        return None

    # Remove query parameters
    base_url = service_url.split("?")[0]

    # Remove common service-specific paths
    patterns_to_remove = [
        r"/wms$",
        r"/wmts$",
        r"/wfs$",
        r"/WMSServer$",
        r"/ImageServer/WMSServer$",
        r"/gwc/service/wmts$",
    ]

    for pattern in patterns_to_remove:
        base_url = re.sub(pattern, "", base_url, flags=re.IGNORECASE)

    return base_url
