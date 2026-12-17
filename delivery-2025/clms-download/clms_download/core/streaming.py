"""
Streaming service discovery and testing functionality.
"""

import re
import httpx
from loguru import logger
from bs4 import BeautifulSoup
from owslib.wms import WebMapService
from owslib.wmts import WebMapTileService
from owslib.wfs import WebFeatureService


class StreamingServiceDiscovery:
    """Handles discovery and testing of streaming services (WMS, WMTS, WFS)."""

    def __init__(self, client: httpx.Client):
        """
        Initialize streaming service discovery.

        Args:
            client: HTTP client for making requests
        """
        self.client = client

    def discover_services(self, web_url: str) -> dict[str, str]:
        """
        Discover WMS/WMTS/WFS service URLs by parsing the dataset web page.

        Args:
            web_url: The web URL of the dataset page

        Returns:
            Dictionary with discovered service URLs
        """
        services: dict[str, str] = {}

        if not web_url:
            return services

        try:
            logger.debug(f"Discovering streaming services for {web_url}")

            # Fetch the web page
            response = self.client.get(web_url, timeout=10.0)
            response.raise_for_status()

            # Parse HTML content
            soup = BeautifulSoup(response.text, "html.parser")

            # Common WMS/WMTS/WFS URL patterns
            service_patterns = {
                "wms": [
                    r"https?://[^\s]*wms[^\s]*\?[^\s]*getcapabilities[^\s]*",
                    r"https?://[^\s]*geoserver[^\s]*/wms[^\s]*",
                    r"https?://[^\s]*arcgis[^\s]*/services[^\s]*/wmsserver[^\s]*",
                    r"https?://[^\s]*discomap[^\s]*/wmsserver[^\s]*",
                    r"https?://[^\s]*phenology[^\s]*/wms[^\s]*",
                ],
                "wmts": [
                    r"https?://[^\s]*wmts[^\s]*\?[^\s]*getcapabilities[^\s]*",
                    r"https?://[^\s]*geoserver[^\s]*/gwc/service/wmts[^\s]*",
                    r"https?://[^\s]*phenology[^\s]*/wmts[^\s]*",
                ],
                "wfs": [
                    r"https?://[^\s]*wfs[^\s]*\?[^\s]*getcapabilities[^\s]*",
                    r"https?://[^\s]*geoserver[^\s]*/wfs[^\s]*",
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

            # Look for specific known service endpoints in links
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
                if service_key not in services:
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

    def test_service_capabilities(
        self, services: dict[str, str]
    ) -> dict[str, dict[str, str]]:
        """
        Test if the discovered streaming services are accessible using OWSLib.

        Args:
            services: Dictionary of service type -> URL

        Returns:
            Dictionary with test results: {service_type: {"status": "success|error", "error": "...", "info": "..."}}
        """
        test_results = {}

        for service_type, service_url in services.items():
            try:
                logger.debug(
                    f"Testing {service_type.upper()} capabilities: {service_url}"
                )

                if service_type.lower() == "wms":
                    # Test WMS using OWSLib
                    wms = WebMapService(service_url, timeout=10)
                    layer_count = len(list(wms.contents.keys()))
                    test_results[service_type] = {
                        "status": "success",
                        "error": "",
                        "info": f"WMS v{wms.version}, {layer_count} layers",
                    }

                elif service_type.lower() == "wmts":
                    # Test WMTS using OWSLib
                    wmts = WebMapTileService(service_url, timeout=10)
                    layer_count = len(list(wmts.contents.keys()))
                    test_results[service_type] = {
                        "status": "success",
                        "error": "",
                        "info": f"WMTS v{wmts.version}, {layer_count} layers",
                    }

                elif service_type.lower() == "wfs":
                    # Test WFS using OWSLib
                    wfs = WebFeatureService(service_url, timeout=10)
                    feature_count = len(list(wfs.contents.keys()))
                    test_results[service_type] = {
                        "status": "success",
                        "error": "",
                        "info": f"WFS v{wfs.version}, {feature_count} feature types",
                    }

                else:
                    # For unknown service types, fall back to simple HTTP check
                    response = self.client.head(
                        service_url, timeout=10.0, follow_redirects=True
                    )
                    if response.status_code == 405:
                        response = self.client.get(
                            service_url, timeout=10.0, follow_redirects=True
                        )

                    if response.status_code == 200:
                        test_results[service_type] = {
                            "status": "success",
                            "error": "",
                            "info": f"HTTP {response.status_code}",
                        }
                    else:
                        test_results[service_type] = {
                            "status": "error",
                            "error": f"HTTP {response.status_code}",
                            "info": "",
                        }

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

                test_results[service_type] = {
                    "status": "error",
                    "error": error_msg,
                    "info": "",
                }

        return test_results

    def _fix_and_expand_services(self, services: dict[str, str]) -> dict[str, str]:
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
            fixed_url = self._fix_service_url(service_url, service_type)
            if fixed_url:
                fixed_services[service_type] = fixed_url

                # Extract base URL for opportunistic discovery
                base_url = self._extract_base_url(fixed_url)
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

    def _fix_service_url(self, url: str, service_type: str) -> str | None:
        """
        Fix common issues in service URLs.

        Args:
            url: Original service URL
            service_type: Expected service type (wms, wmts, wfs)

        Returns:
            Fixed URL or None if unfixable
        """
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

    def _test_single_service(self, service_type: str, service_url: str) -> bool:
        """
        Quick test if a single service URL works.

        Args:
            service_type: Type of service (wms, wmts, wfs)
            service_url: URL to test

        Returns:
            True if service works, False otherwise
        """
        try:
            logger.debug(f"Quick testing {service_type.upper()}: {service_url}")

            if service_type.lower() == "wms":
                wms = WebMapService(service_url, timeout=5)
                return len(list(wms.contents.keys())) > 0
            elif service_type.lower() == "wmts":
                wmts = WebMapTileService(service_url, timeout=5)
                return len(list(wmts.contents.keys())) > 0
            elif service_type.lower() == "wfs":
                wfs = WebFeatureService(service_url, timeout=5)
                return len(list(wfs.contents.keys())) > 0

        except Exception as e:
            logger.debug(
                f"Quick test failed for {service_type.upper()} {service_url}: {str(e)[:100]}"
            )

        return False
