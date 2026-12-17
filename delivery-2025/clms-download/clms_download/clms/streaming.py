"""
CLMS streaming service discovery and testing.

This module handles the complex web scraping logic for discovering WMS/WMTS/WFS
service URLs and testing their capabilities.
"""

import re
from loguru import logger
from bs4 import BeautifulSoup
from owslib.wms import WebMapService
from owslib.wmts import WebMapTileService
from owslib.wfs import WebFeatureService
import diskcache as dc
from pathlib import Path

from .types import (
    StreamingServiceResult,
    StreamingServices,
    StreamingCapabilities,
    HttpClient,
)
from .utils import fix_service_url, extract_base_url


class CLMSStreamingDiscovery:
    """Handles discovery and testing of CLMS streaming services."""

    def __init__(
        self,
        web_client: HttpClient | None = None,
        owslib_client: HttpClient | None = None,
        client: HttpClient | None = None,
    ):
        """
        Initialize with HTTP clients.

        Args:
            web_client: Client for web page fetching (can be cached)
            owslib_client: Client for OWSLib calls (should not be cached)
            client: Backward compatibility - single client for both purposes
        """
        # Backward compatibility: if old single 'client' parameter is used
        if client is not None and web_client is None:
            web_client = client
            owslib_client = owslib_client or client

        self.web_client = web_client
        self.owslib_client = owslib_client or web_client

        # Set up capabilities cache (separate from HTTP cache)
        cache_dir = Path.home() / ".cache" / "clms-download" / "capabilities"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.capabilities_cache = dc.Cache(str(cache_dir))
        self.cache_lifetime = 86400  # 1 day in seconds

        logger.debug(f"OWSLib capabilities cache initialized at {cache_dir}")

    def discover_streaming_services(self, web_url: str) -> StreamingServices:
        """
        Discover WMS/WMTS/WFS service URLs by parsing the dataset web page.

        Args:
            web_url: The web URL of the dataset page

        Returns:
            Dictionary with discovered service URLs
        """
        services: StreamingServices = {}

        if not web_url:
            return services

        try:
            logger.debug(f"Discovering streaming services for {web_url}")

            # Fetch the web page using cached client
            if self.web_client is None:
                logger.debug(
                    "No web client configured, skipping streaming service discovery"
                )
                return services
            response = self.web_client.get(web_url, timeout=10.0)
            response.raise_for_status()

            # Parse HTML content
            soup = BeautifulSoup(response.text, "html.parser")
            page_text = soup.get_text().lower()

            # Common WMS/WMTS/WFS URL patterns
            service_patterns = {
                "wms": [
                    r"https?://[^\s<>]*wms[^\s<>]*\?[^\s<>]*getcapabilities[^\s<>]*",
                    r"https?://[^\s<>]*geoserver[^\s<>]*/wms[^\s<>]*",
                    r"https?://[^\s<>]*arcgis[^\s<>]*/services[^\s<>]*/wmsserver[^\s<>]*",
                    r"https?://[^\s<>]*discomap[^\s<>]*/wmsserver[^\s<>]*",
                    r"https?://[^\s<>]*phenology[^\s<>]*/wms[^\s<>]*",
                ],
                "wmts": [
                    r"https?://[^\s<>]*wmts[^\s<>]*\?[^\s<>]*getcapabilities[^\s<>]*",
                    r"https?://[^\s<>]*geoserver[^\s<>]*/gwc/service/wmts[^\s<>]*",
                    r"https?://[^\s<>]*phenology[^\s<>]*/wmts[^\s<>]*",
                ],
                "wfs": [
                    r"https?://[^\s<>]*wfs[^\s<>]*\?[^\s<>]*getcapabilities[^\s<>]*",
                    r"https?://[^\s<>]*geoserver[^\s<>]*/wfs[^\s<>]*",
                ],
            }

            # Search for service URLs in the HTML content
            html_content = response.text

            for service_type, patterns in service_patterns.items():
                for pattern in patterns:
                    matches = re.findall(pattern, html_content, re.IGNORECASE)
                    if matches:
                        # Take the first match and clean it up
                        service_url = matches[0]
                        # Remove any trailing punctuation or HTML artifacts
                        service_url = re.sub(r'["\'>]+$', "", service_url)
                        # Remove any HTML tags at the end
                        service_url = re.sub(r"</[^>]*>$", "", service_url)
                        # Decode HTML entities
                        service_url = (
                            service_url.replace("&amp;", "&")
                            .replace("&lt;", "<")
                            .replace("&gt;", ">")
                        )
                        services[service_type] = service_url
                        logger.debug(
                            f"Found {service_type.upper()} service: {service_url}"
                        )
                        break  # Take first match for each service type

            # Look for specific known service endpoints in links and text
            links = soup.find_all("a", href=True)
            for link in links:
                href = link.get("href", "").lower()

                # Check for common service patterns in links
                if "wms" in href and "getcapabilities" in href:
                    if "wms" not in services:
                        url = (
                            link.get("href")
                            .replace("&amp;", "&")
                            .replace("&lt;", "<")
                            .replace("&gt;", ">")
                        )
                        services["wms"] = url
                elif "wmts" in href and "getcapabilities" in href:
                    if "wmts" not in services:
                        url = (
                            link.get("href")
                            .replace("&amp;", "&")
                            .replace("&lt;", "<")
                            .replace("&gt;", ">")
                        )
                        services["wmts"] = url
                elif "wfs" in href and "getcapabilities" in href:
                    if "wfs" not in services:
                        url = (
                            link.get("href")
                            .replace("&amp;", "&")
                            .replace("&lt;", "<")
                            .replace("&gt;", ">")
                        )
                        services["wfs"] = url

            # Look for streaming service base URLs without GetCapabilities
            base_service_patterns = {
                "wms_base": [
                    r"https?://[^\s]*phenology\.vgt\.vito\.be/wms",
                    r"https?://[^\s]*discomap\.eea\.europa\.eu[^\s]*/wmsserver",
                    r"https?://[^\s]*geoserver[^\s]*/wms",
                ],
                "wmts_base": [
                    r"https?://[^\s]*phenology\.vgt\.vito\.be/wmts",
                    r"https?://[^\s]*geoserver[^\s]*/gwc/service/wmts",
                ],
            }

            for service_type, patterns in base_service_patterns.items():
                service_key = service_type.replace("_base", "")
                if (
                    service_key not in services
                ):  # Only if we haven't found a GetCapabilities URL
                    for pattern in patterns:
                        matches = re.findall(pattern, html_content, re.IGNORECASE)
                        if matches:
                            base_url = matches[0]
                            # Add GetCapabilities request
                            if service_key == "wms":
                                services[service_key] = (
                                    f"{base_url}?request=GetCapabilities&service=WMS"
                                )
                            elif service_key == "wmts":
                                services[service_key] = (
                                    f"{base_url}?request=GetCapabilities&service=WMTS"
                                )
                            logger.debug(
                                f"Found {service_key.upper()} base service: {base_url}"
                            )
                            break

        except Exception as e:
            logger.debug(f"Error discovering streaming services for {web_url}: {e}")

        # Post-process discovered services to fix URLs and find pairs
        services = self._fix_and_expand_services(services)

        return services

    def _fix_and_expand_services(
        self, services: StreamingServices
    ) -> StreamingServices:
        """
        Fix discovered service URLs and try to find WMS/WMTS pairs.

        Args:
            services: Dictionary of discovered services

        Returns:
            Dictionary of fixed and expanded services
        """
        fixed_services = {}
        base_urls = set()

        # First pass: fix existing URLs and extract base URLs
        for service_type, service_url in services.items():
            # Fix common URL issues
            fixed_url = fix_service_url(service_url, service_type)
            if fixed_url and self._test_single_service(service_type, fixed_url):
                fixed_services[service_type] = fixed_url

                # Extract base URL for opportunistic discovery
                base_url = extract_base_url(fixed_url)
                if base_url:
                    base_urls.add(base_url)

        # Second pass: opportunistic discovery of WMS/WMTS pairs
        for base_url in base_urls:
            # Try to find WMS if we don't have it
            if "wms" not in fixed_services:
                wms_candidates = [
                    f"{base_url}/wms?request=GetCapabilities&service=WMS",
                    f"{base_url}/wms?request=GetCapabilities",
                    f"{base_url}?request=GetCapabilities&service=WMS",
                ]
                for candidate in wms_candidates:
                    if self._test_single_service("wms", candidate):
                        fixed_services["wms"] = candidate
                        logger.debug(
                            f"Found WMS via opportunistic discovery: {candidate}"
                        )
                        break

            # Try to find WMTS if we don't have it
            if "wmts" not in fixed_services:
                wmts_candidates = [
                    f"{base_url}/wmts?request=GetCapabilities&service=WMTS",
                    f"{base_url}/wmts?request=GetCapabilities",
                    f"{base_url}/gwc/service/wmts?request=GetCapabilities&service=WMTS",
                ]
                for candidate in wmts_candidates:
                    if self._test_single_service("wmts", candidate):
                        fixed_services["wmts"] = candidate
                        logger.debug(
                            f"Found WMTS via opportunistic discovery: {candidate}"
                        )
                        break

        return fixed_services

    def _test_single_service(self, service_type: str, service_url: str) -> bool:
        """
        Quick test if a single service URL works.
        Uses cached results when available, otherwise performs quick test.

        Args:
            service_type: Type of service (wms, wmts, wfs)
            service_url: URL to test

        Returns:
            True if service works, False otherwise
        """
        # Check cache first for quick test
        cached_result = self._get_cached_capabilities(service_type, service_url)
        if cached_result:
            return cached_result.status == "success"

        # No cache, perform quick test
        try:
            logger.debug(f"Quick testing {service_type.upper()}: {service_url}")

            if service_type.lower() == "wms":
                wms = WebMapService(service_url, timeout=5)
                success = len(list(wms.contents.keys())) > 0
                if success:
                    # Cache successful quick test result
                    layer_count = len(list(wms.contents.keys()))
                    result = StreamingServiceResult(
                        status="success",
                        error="",
                        info=f"WMS v{wms.version}, {layer_count} layers",
                    )
                    self._cache_capabilities(service_type, service_url, result)
                return success
            elif service_type.lower() == "wmts":
                wmts = WebMapTileService(service_url, timeout=5)
                success = len(list(wmts.contents.keys())) > 0
                if success:
                    # Cache successful quick test result
                    layer_count = len(list(wmts.contents.keys()))
                    result = StreamingServiceResult(
                        status="success",
                        error="",
                        info=f"WMTS v{wmts.version}, {layer_count} layers",
                    )
                    self._cache_capabilities(service_type, service_url, result)
                return success
            elif service_type.lower() == "wfs":
                wfs = WebFeatureService(service_url, timeout=5)
                success = len(list(wfs.contents.keys())) > 0
                if success:
                    # Cache successful quick test result
                    feature_count = len(list(wfs.contents.keys()))
                    result = StreamingServiceResult(
                        status="success",
                        error="",
                        info=f"WFS v{wfs.version}, {feature_count} feature types",
                    )
                    self._cache_capabilities(service_type, service_url, result)
                return success

        except Exception as e:
            logger.debug(
                f"Quick test failed for {service_type.upper()} {service_url}: {str(e)[:100]}"
            )
            # Cache failed result to avoid retesting immediately
            result = StreamingServiceResult(
                status="error",
                error=str(e)[:60],
                info="",
            )
            self._cache_capabilities(service_type, service_url, result)

        return False

    def _get_cached_capabilities(
        self, service_type: str, service_url: str
    ) -> StreamingServiceResult | None:
        """Get cached capabilities for a service URL."""
        cache_key = f"{service_type}:{service_url}"
        try:
            cached_result = self.capabilities_cache.get(cache_key)
            if cached_result and "status" in cached_result:
                logger.debug(
                    f"Retrieved cached {service_type.upper()} capabilities for {service_url}"
                )
                return StreamingServiceResult(
                    status=cached_result["status"],
                    error=cached_result.get("error", ""),
                    info=cached_result.get("info", ""),
                )
        except Exception as e:
            logger.debug(f"Failed to retrieve cached capabilities: {e}")
        return None

    def _cache_capabilities(
        self, service_type: str, service_url: str, result: StreamingServiceResult
    ) -> None:
        """Cache capabilities result for a service URL."""
        cache_key = f"{service_type}:{service_url}"
        try:
            # Convert dataclass to dict for caching
            cached_data = {
                "status": result.status,
                "error": result.error,
                "info": result.info,
            }
            self.capabilities_cache.set(
                cache_key, cached_data, expire=self.cache_lifetime
            )
            logger.debug(
                f"Cached {service_type.upper()} capabilities for {service_url}"
            )
        except Exception as e:
            logger.debug(f"Failed to cache capabilities: {e}")

    def _test_service_capabilities_uncached(
        self, service_type: str, service_url: str
    ) -> StreamingServiceResult:
        """Test service capabilities without caching (internal method)."""
        try:
            logger.debug(f"Testing {service_type.upper()} capabilities: {service_url}")

            if service_type.lower() == "wms":
                # Test WMS using OWSLib
                wms = WebMapService(service_url, timeout=10)
                layer_count = len(list(wms.contents.keys()))
                return StreamingServiceResult(
                    status="success",
                    error="",
                    info=f"WMS v{wms.version}, {layer_count} layers",
                )

            elif service_type.lower() == "wmts":
                # Test WMTS using OWSLib
                wmts = WebMapTileService(service_url, timeout=10)
                layer_count = len(list(wmts.contents.keys()))
                return StreamingServiceResult(
                    status="success",
                    error="",
                    info=f"WMTS v{wmts.version}, {layer_count} layers",
                )

            elif service_type.lower() == "wfs":
                # Test WFS using OWSLib
                wfs = WebFeatureService(service_url, timeout=10)
                feature_count = len(list(wfs.contents.keys()))
                return StreamingServiceResult(
                    status="success",
                    error="",
                    info=f"WFS v{wfs.version}, {feature_count} feature types",
                )

            else:
                # For unknown service types, fall back to simple HTTP check using owslib_client
                if self.owslib_client is None:
                    return StreamingServiceResult(
                        status="error",
                        error="No HTTP client configured",
                        info="",
                    )
                response = self.owslib_client.head(
                    service_url, timeout=10.0, follow_redirects=True
                )
                if response.status_code == 405:
                    response = self.owslib_client.get(
                        service_url, timeout=10.0, follow_redirects=True
                    )

                if response.status_code == 200:
                    return StreamingServiceResult(
                        status="success",
                        error="",
                        info=f"HTTP {response.status_code}",
                    )
                else:
                    return StreamingServiceResult(
                        status="error",
                        error=f"HTTP {response.status_code}",
                        info="",
                    )

        except Exception as e:
            error_msg = str(e)
            # Simplify common error messages
            if "timed out" in error_msg.lower() or "timeout" in error_msg.lower():
                error_msg = "Request timeout"
            elif "connection" in error_msg.lower():
                error_msg = "Connection error"
            elif "404" in error_msg:
                error_msg = "Service not found (404)"
            elif "403" in error_msg:
                error_msg = "Access forbidden (403)"
            elif "500" in error_msg:
                error_msg = "Server error (500)"
            elif len(error_msg) > 60:
                error_msg = error_msg[:60] + "..."

            return StreamingServiceResult(
                status="error",
                error=error_msg,
                info="",
            )

    def test_service_capabilities(
        self, services: StreamingServices
    ) -> StreamingCapabilities:
        """
        Test if the discovered streaming services are accessible using OWSLib.
        Uses cached results when available.

        Args:
            services: Dictionary of service type -> URL

        Returns:
            Dictionary with test results
        """
        test_results = {}

        for service_type, service_url in services.items():
            # Try to get cached result first
            cached_result = self._get_cached_capabilities(service_type, service_url)
            if cached_result:
                test_results[service_type] = cached_result
            else:
                # No cache, test and cache the result
                result = self._test_service_capabilities_uncached(
                    service_type, service_url
                )
                test_results[service_type] = result
                self._cache_capabilities(service_type, service_url, result)

        return test_results
