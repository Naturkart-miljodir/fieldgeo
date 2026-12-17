"""
CLMS API client for querying and retrieving dataset metadata.
"""

import httpx
from typing import Any
from pathlib import Path
from loguru import logger
import geopandas as gpd
import pandas as pd

from .auth import CLMSAuth
from .wekeo import WEKEOClient
from .core.dataset_search import DatasetSearcher
from .core.dataset_query import DatasetQuerier
from .core.file_utils import get_country_bounds


class CLMSClient:
    """Client for CLMS API operations."""

    def __init__(self, base_url: str = "https://land.copernicus.eu"):
        """Initialize CLMS client."""
        self.base_url = base_url
        self.auth = CLMSAuth()
        self.wekeo_client = WEKEOClient()
        self.client = httpx.Client(timeout=30.0)

        # Initialize specialized components
        self.dataset_searcher = DatasetSearcher(
            client=self.client,
            base_url=base_url,
            auth_headers_func=self._get_auth_headers,
        )

        self.dataset_querier = DatasetQuerier(
            client=self.client,
            base_url=base_url,
            auth_headers_func=self._get_auth_headers,
        )

    def __enter__(self) -> "CLMSClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.client.close()
        self.wekeo_client.client.close()

    def _get_auth_headers(self) -> dict[str, str]:
        """Get authentication headers if configured."""
        if self.auth.is_configured():
            try:
                return self.auth.get_auth_headers()
            except Exception as e:
                logger.warning(f"Authentication failed: {e}")
                return {}
        return {}

    def search_datasets(
        self, search_term: str | None = None, country: str | None = None
    ) -> list[dict[str, Any]]:
        """Search for available datasets."""
        return self.dataset_searcher.search_datasets(search_term, country)

    def query_dataset(
        self,
        dataset_uid: str,
        country: str | None = None,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query specific dataset and return download features."""
        return self.dataset_querier.query_dataset(
            dataset_uid, country, bbox, start_date, end_date
        )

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
            # Extract geometry
            geometry = feature.pop("geometry")
            geometries.append(geometry)

            # Flatten streaming services into separate columns
            feature_data = feature.copy()
            streaming_services = feature_data.pop("streaming_services", {})
            streaming_capabilities = feature_data.pop("streaming_capabilities", {})

            for service_type, service_url in streaming_services.items():
                feature_data[f"{service_type}_url"] = service_url

                # Add capability test results
                cap_result = streaming_capabilities.get(service_type, {})
                feature_data[f"{service_type}_status"] = cap_result.get(
                    "status", "unknown"
                )
                if cap_result.get("error"):
                    feature_data[f"{service_type}_error"] = cap_result["error"]
                if cap_result.get("info"):
                    feature_data[f"{service_type}_info"] = cap_result["info"]

            df_data.append(feature_data)

        df = pd.DataFrame(df_data)
        gdf = gpd.GeoDataFrame(df, geometry=geometries, crs="EPSG:4326")

        # Save to geopackage
        gdf.to_file(output_path, driver="GPKG", layer="clms_downloads")

        logger.info(f"Saved {len(features)} features to {output_path}")

    def get_country_bounds(self, country_code: str) -> list[float] | None:
        """Get bounding box for a country."""
        return get_country_bounds(country_code)

    # Backward compatibility methods for streaming functionality
    def _discover_streaming_services(self, web_url: str) -> dict[str, str]:
        """Discover streaming services (backward compatibility)."""
        return self.dataset_searcher.streaming_discovery.discover_services(web_url)

    def _test_service_capabilities(
        self, services: dict[str, str]
    ) -> dict[str, dict[str, str]]:
        """Test service capabilities (backward compatibility)."""
        return self.dataset_searcher.streaming_discovery.test_service_capabilities(
            services
        )

    def _fix_and_expand_services(self, services: dict[str, str]) -> dict[str, str]:
        """Fix and expand services (backward compatibility)."""
        return self.dataset_searcher.streaming_discovery._fix_and_expand_services(
            services
        )

    def _test_single_service(self, service_type: str, service_url: str) -> bool:
        """Test single service (backward compatibility)."""
        return self.dataset_searcher.streaming_discovery._test_single_service(
            service_type, service_url
        )
