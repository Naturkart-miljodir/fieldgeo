"""
Tests for streaming service discovery and capabilities.
"""

from unittest.mock import patch, MagicMock

from clms_download.clms import CLMSClient


class TestStreamingServiceDiscovery:
    """Test streaming service discovery functionality."""

    def test_discover_streaming_services_empty_url(self):
        """Test discovery with empty URL."""
        client = CLMSClient()
        services = client._discover_streaming_services("")
        assert services == {}

    @patch("clms_download.clms.streaming.httpx.Client")
    def test_discover_streaming_services_basic(self, mock_client):
        """Test basic streaming service discovery."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = """
        <html>
        <body>
        <a href="https://phenology.vgt.vito.be/wms?service=WMS&request=GetCapabilities">WMS Service</a>
        <a href="https://phenology.vgt.vito.be/wmts?service=WMTS&request=GetCapabilities">WMTS Service</a>
        </body>
        </html>
        """
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance

        services = client._discover_streaming_services("https://example.com/dataset")

        assert "wms" in services
        assert "wmts" in services
        assert "https://phenology.vgt.vito.be/wms" in services["wms"]
        assert "https://phenology.vgt.vito.be/wmts" in services["wmts"]

    @patch("clms_download.clms.streaming.httpx.Client")
    def test_discover_streaming_services_with_patterns(self, mock_client):
        """Test discovery with URL patterns in page content."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = """
        <html>
        <body>
        <p>Access via WMS: https://globalland.vito.be/wms?service=WMS&request=GetCapabilities</p>
        <p>Or use WMTS: https://globalland.vito.be/wmts?service=WMTS&request=GetCapabilities</p>
        <p>Vector data: https://globalland.vito.be/wfs?service=WFS&request=GetCapabilities</p>
        </body>
        </html>
        """
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance

        with patch.object(
            client.streaming_discovery,
            "_fix_and_expand_services",
            return_value={
                "wms": "https://globalland.vito.be/wms?service=WMS&request=GetCapabilities",
                "wmts": "https://globalland.vito.be/wmts?service=WMTS&request=GetCapabilities",
                "wfs": "https://globalland.vito.be/wfs?service=WFS&request=GetCapabilities",
            },
        ):
            services = client._discover_streaming_services(
                "https://example.com/dataset"
            )

            assert "wms" in services
            assert "wmts" in services
            assert "wfs" in services
            assert "globalland.vito.be" in services["wms"]
            assert "globalland.vito.be" in services["wmts"]
            assert "globalland.vito.be" in services["wfs"]

    @patch("clms_download.clms.streaming.httpx.Client")
    def test_discover_streaming_services_arcgis(self, mock_client):
        """Test discovery of ArcGIS services."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = """
        <html>
        <body>
        <p>ArcGIS WMS: https://image.discomap.eea.europa.eu/arcgis/services/GioLand/VHR_2021_LAEA/ImageServer/WMSServer</p>
        </body>
        </html>
        """
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance

        with patch.object(
            client.streaming_discovery,
            "_fix_and_expand_services",
            return_value={
                "wms": "https://image.discomap.eea.europa.eu/arcgis/services/GioLand/VHR_2021_LAEA/ImageServer/WMSServer?request=GetCapabilities&service=WMS"
            },
        ):
            services = client._discover_streaming_services(
                "https://example.com/dataset"
            )

            assert "wms" in services
            assert "arcgis" in services["wms"]
            assert "WMSServer" in services["wms"]

    @patch("clms_download.clms.streaming.httpx.Client")
    def test_discover_streaming_services_http_error(self, mock_client):
        """Test discovery with HTTP error."""
        mock_client_instance = MagicMock()
        mock_client_instance.get.side_effect = Exception("HTTP error")
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance

        services = client._discover_streaming_services("https://example.com/dataset")

        assert services == {}

    def test_fix_and_expand_services_basic(self):
        """Test fixing and expanding service URLs."""
        client = CLMSClient()

        services = {
            "wms": "https://example.com/wms?service=WMS&request=GetCapabilities",
            "wmts": "https://example.com/wmts?service=WMTS&request=GetCapabilities",
        }

        with patch.object(
            client.streaming_discovery, "_test_single_service", return_value=True
        ):
            fixed_services = client._fix_and_expand_services(services)

            assert "wms" in fixed_services
            assert "wmts" in fixed_services

    def test_fix_service_url_correct_service(self):
        """Test fixing service URL with correct service parameter."""
        client = CLMSClient()

        url = "https://example.com/wms?service=WMS&request=GetCapabilities"

        with patch.object(
            client.streaming_discovery, "_test_single_service", return_value=True
        ):
            fixed_url = client._fix_service_url(url, "wms")

            assert fixed_url == url

    def test_fix_service_url_wrong_service(self):
        """Test fixing service URL with wrong service parameter."""
        client = CLMSClient()

        url = "https://example.com/wms?service=WMTS&request=GetCapabilities"

        with patch.object(
            client.streaming_discovery, "_test_single_service"
        ) as mock_test:
            # First call (corrected URL) succeeds
            mock_test.return_value = True

            fixed_url = client._fix_service_url(url, "wms")

            assert fixed_url is not None
            assert "service=WMS" in fixed_url
            assert "service=WMTS" not in fixed_url

    def test_fix_service_url_no_getcapabilities(self):
        """Test fixing service URL without GetCapabilities."""
        client = CLMSClient()

        url = "https://example.com/wms"

        with patch.object(
            client.streaming_discovery, "_test_single_service"
        ) as mock_test:
            # First call (original URL) fails, second call (with GetCapabilities) succeeds
            mock_test.side_effect = [False, True]

            fixed_url = client._fix_service_url(url, "wms")

            assert fixed_url is not None
            assert "request=GetCapabilities" in fixed_url
            assert "service=WMS" in fixed_url

    def test_fix_service_url_unfixable(self):
        """Test fixing unfixable service URL."""
        client = CLMSClient()

        url = "https://example.com/broken"

        with patch.object(client, "_test_single_service", return_value=False):
            fixed_url = client._fix_service_url(url, "wms")

            assert fixed_url is None

    def test_extract_base_url_basic(self):
        """Test extracting base URL from service URL."""
        client = CLMSClient()

        service_url = (
            "https://example.com/geoserver/wms?service=WMS&request=GetCapabilities"
        )
        base_url = client._extract_base_url(service_url)

        assert base_url == "https://example.com/geoserver"

    def test_extract_base_url_arcgis(self):
        """Test extracting base URL from ArcGIS service URL."""
        client = CLMSClient()

        service_url = (
            "https://example.com/arcgis/services/test/ImageServer/WMSServer?service=WMS"
        )
        base_url = client._extract_base_url(service_url)

        assert base_url == "https://example.com/arcgis/services/test/ImageServer"

    def test_extract_base_url_gwc(self):
        """Test extracting base URL from GeoWebCache service URL."""
        client = CLMSClient()

        service_url = "https://example.com/geoserver/gwc/service/wmts?service=WMTS"
        base_url = client._extract_base_url(service_url)

        # The current implementation removes '/gwc/service/wmts$' but not '/gwc/service'
        assert base_url == "https://example.com/geoserver/gwc/service"

    def test_extract_base_url_empty(self):
        """Test extracting base URL from empty URL."""
        client = CLMSClient()

        base_url = client._extract_base_url("")

        assert base_url is None


class TestStreamingServiceCapabilities:
    """Test streaming service capabilities testing."""

    @patch("clms_download.clms.streaming.WebMapService")
    def test_test_single_service_wms_success(self, mock_wms):
        """Test successful WMS service test."""
        mock_wms_instance = MagicMock()
        mock_wms_instance.contents = {"layer1": {}, "layer2": {}}
        mock_wms.return_value = mock_wms_instance

        client = CLMSClient()
        result = client._test_single_service("wms", "https://example.com/wms")

        assert result is True

    @patch("clms_download.clms.streaming.WebMapService")
    def test_test_single_service_wms_failure(self, mock_wms):
        """Test failed WMS service test."""
        mock_wms.side_effect = Exception("WMS error")

        client = CLMSClient()
        result = client._test_single_service("wms", "https://example.com/wms")

        assert result is False

    @patch("clms_download.clms.streaming.WebMapTileService")
    def test_test_single_service_wmts_success(self, mock_wmts):
        """Test successful WMTS service test."""
        mock_wmts_instance = MagicMock()
        mock_wmts_instance.contents = {"layer1": {}, "layer2": {}}
        mock_wmts.return_value = mock_wmts_instance

        client = CLMSClient()
        result = client._test_single_service("wmts", "https://example.com/wmts")

        assert result is True

    @patch("clms_download.clms.streaming.WebMapTileService")
    def test_test_single_service_wmts_failure(self, mock_wmts):
        """Test failed WMTS service test."""
        mock_wmts.side_effect = Exception("WMTS error")

        client = CLMSClient()
        result = client._test_single_service("wmts", "https://example.com/wmts")

        assert result is False

    @patch("clms_download.clms.streaming.WebFeatureService")
    def test_test_single_service_wfs_success(self, mock_wfs):
        """Test successful WFS service test."""
        mock_wfs_instance = MagicMock()
        mock_wfs_instance.contents = {"feature1": {}, "feature2": {}}
        mock_wfs.return_value = mock_wfs_instance

        client = CLMSClient()
        result = client._test_single_service("wfs", "https://example.com/wfs")

        assert result is True

    @patch("clms_download.clms.streaming.WebFeatureService")
    def test_test_single_service_wfs_failure(self, mock_wfs):
        """Test failed WFS service test."""
        mock_wfs.side_effect = Exception("WFS error")

        client = CLMSClient()
        result = client._test_single_service("wfs", "https://example.com/wfs")

        assert result is False

    @patch("clms_download.clms.streaming.WebMapService")
    def test_test_service_capabilities_wms_success(self, mock_wms):
        """Test WMS capabilities testing."""
        mock_wms_instance = MagicMock()
        mock_wms_instance.contents = {"layer1": {}, "layer2": {}}
        mock_wms_instance.version = "1.3.0"
        mock_wms.return_value = mock_wms_instance

        client = CLMSClient()
        services = {
            "wms": "https://example.com/wms?service=WMS&request=GetCapabilities"
        }
        results = client._test_service_capabilities(services)

        assert results["wms"]["status"] == "success"
        assert "WMS v1.3.0" in results["wms"]["info"]
        assert "2 layers" in results["wms"]["info"]
        assert results["wms"]["error"] == ""

    @patch("clms_download.clms.streaming.WebMapTileService")
    def test_test_service_capabilities_wmts_success(self, mock_wmts):
        """Test WMTS capabilities testing."""
        mock_wmts_instance = MagicMock()
        mock_wmts_instance.contents = {"layer1": {}, "layer2": {}, "layer3": {}}
        mock_wmts_instance.version = "1.0.0"
        mock_wmts.return_value = mock_wmts_instance

        client = CLMSClient()
        services = {
            "wmts": "https://example.com/wmts?service=WMTS&request=GetCapabilities"
        }
        results = client._test_service_capabilities(services)

        assert results["wmts"]["status"] == "success"
        assert "WMTS v1.0.0" in results["wmts"]["info"]
        assert "3 layers" in results["wmts"]["info"]
        assert results["wmts"]["error"] == ""

    @patch("clms_download.clms.streaming.WebFeatureService")
    def test_test_service_capabilities_wfs_success(self, mock_wfs):
        """Test WFS capabilities testing."""
        mock_wfs_instance = MagicMock()
        mock_wfs_instance.contents = {"feature1": {}}
        mock_wfs_instance.version = "2.0.0"
        mock_wfs.return_value = mock_wfs_instance

        client = CLMSClient()
        services = {
            "wfs": "https://example.com/wfs?service=WFS&request=GetCapabilities"
        }
        results = client._test_service_capabilities(services)

        assert results["wfs"]["status"] == "success"
        assert "WFS v2.0.0" in results["wfs"]["info"]
        assert "1 feature types" in results["wfs"]["info"]
        assert results["wfs"]["error"] == ""

    @patch("clms_download.clms.streaming.WebMapService")
    def test_test_service_capabilities_wms_failure(self, mock_wms):
        """Test WMS capabilities testing failure."""
        mock_wms.side_effect = Exception("Connection timeout")

        client = CLMSClient()
        services = {
            "wms": "https://example.com/wms?service=WMS&request=GetCapabilities"
        }
        results = client._test_service_capabilities(services)

        assert results["wms"]["status"] == "error"
        assert "timeout" in results["wms"]["error"].lower()
        assert results["wms"]["info"] == ""

    @patch("clms_download.clms.streaming.WebMapService")
    def test_test_service_capabilities_wms_timeout(self, mock_wms):
        """Test WMS capabilities testing with timeout."""
        mock_wms.side_effect = Exception("Request timed out")

        client = CLMSClient()
        services = {
            "wms": "https://example.com/wms?service=WMS&request=GetCapabilities"
        }
        results = client._test_service_capabilities(services)

        assert results["wms"]["status"] == "error"
        assert results["wms"]["error"] == "Request timeout"
        assert results["wms"]["info"] == ""

    @patch("clms_download.clms.streaming.WebMapService")
    def test_test_service_capabilities_wms_404(self, mock_wms):
        """Test WMS capabilities testing with 404 error."""
        mock_wms.side_effect = Exception("HTTP 404 Not Found")

        client = CLMSClient()
        services = {
            "wms": "https://example.com/wms?service=WMS&request=GetCapabilities"
        }
        results = client._test_service_capabilities(services)

        assert results["wms"]["status"] == "error"
        assert results["wms"]["error"] == "Service not found (404)"
        assert results["wms"]["info"] == ""

    @patch("clms_download.clms.streaming.WebMapService")
    def test_test_service_capabilities_wms_403(self, mock_wms):
        """Test WMS capabilities testing with 403 error."""
        mock_wms.side_effect = Exception("HTTP 403 Forbidden")

        client = CLMSClient()
        services = {
            "wms": "https://example.com/wms?service=WMS&request=GetCapabilities"
        }
        results = client._test_service_capabilities(services)

        assert results["wms"]["status"] == "error"
        assert results["wms"]["error"] == "Access forbidden (403)"
        assert results["wms"]["info"] == ""

    @patch("clms_download.clms.streaming.WebMapService")
    def test_test_service_capabilities_wms_500(self, mock_wms):
        """Test WMS capabilities testing with 500 error."""
        mock_wms.side_effect = Exception("HTTP 500 Internal Server Error")

        client = CLMSClient()
        services = {
            "wms": "https://example.com/wms?service=WMS&request=GetCapabilities"
        }
        results = client._test_service_capabilities(services)

        assert results["wms"]["status"] == "error"
        assert results["wms"]["error"] == "Server error (500)"
        assert results["wms"]["info"] == ""

    @patch("clms_download.clms.streaming.WebMapService")
    def test_test_service_capabilities_long_error(self, mock_wms):
        """Test WMS capabilities testing with long error message."""
        long_error = "A very long error message that exceeds the normal length limit and should be truncated"
        mock_wms.side_effect = Exception(long_error)

        client = CLMSClient()
        services = {
            "wms": "https://example.com/wms?service=WMS&request=GetCapabilities"
        }
        results = client._test_service_capabilities(services)

        assert results["wms"]["status"] == "error"
        assert len(results["wms"]["error"]) <= 63  # 60 chars + "..."
        assert results["wms"]["error"].endswith("...")

    @patch("clms_download.clms.streaming.httpx.Client")
    def test_test_service_capabilities_unknown_service_success(self, mock_client):
        """Test capabilities testing for unknown service type."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = MagicMock()
        mock_client_instance.head.return_value = mock_response
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance
        services = {"unknown": "https://example.com/unknown"}
        results = client._test_service_capabilities(services)

        assert results["unknown"]["status"] == "success"
        assert results["unknown"]["info"] == "HTTP 200"
        assert results["unknown"]["error"] == ""

    @patch("clms_download.clms.streaming.httpx.Client")
    def test_test_service_capabilities_unknown_service_head_405(self, mock_client):
        """Test capabilities testing for unknown service type with 405 on HEAD."""
        mock_head_response = MagicMock()
        mock_head_response.status_code = 405

        mock_get_response = MagicMock()
        mock_get_response.status_code = 200
        mock_get_response.raise_for_status = MagicMock()

        mock_client_instance = MagicMock()
        mock_client_instance.head.return_value = mock_head_response
        mock_client_instance.get.return_value = mock_get_response
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance
        services = {"unknown": "https://example.com/unknown"}
        results = client._test_service_capabilities(services)

        assert results["unknown"]["status"] == "success"
        assert results["unknown"]["info"] == "HTTP 200"
        assert results["unknown"]["error"] == ""

    @patch("clms_download.clms.streaming.httpx.Client")
    def test_test_service_capabilities_unknown_service_error(self, mock_client):
        """Test capabilities testing for unknown service type with error."""
        mock_response = MagicMock()
        mock_response.status_code = 404

        mock_client_instance = MagicMock()
        mock_client_instance.head.return_value = mock_response
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance
        services = {"unknown": "https://example.com/unknown"}
        results = client._test_service_capabilities(services)

        assert results["unknown"]["status"] == "error"
        assert results["unknown"]["error"] == "HTTP 404"
        assert results["unknown"]["info"] == ""

    def test_test_service_capabilities_multiple_services(self):
        """Test capabilities testing for multiple services."""
        client = CLMSClient()
        services = {
            "wms": "https://example.com/wms",
            "wmts": "https://example.com/wmts",
            "wfs": "https://example.com/wfs",
        }

        with (
            patch("clms_download.clms.streaming.WebMapService") as mock_wms,
            patch("clms_download.clms.streaming.WebMapTileService") as mock_wmts,
            patch("clms_download.clms.streaming.WebFeatureService") as mock_wfs,
        ):
            # Set up mocks
            mock_wms_instance = MagicMock()
            mock_wms_instance.contents = {"layer1": {}}
            mock_wms_instance.version = "1.3.0"
            mock_wms.return_value = mock_wms_instance

            mock_wmts_instance = MagicMock()
            mock_wmts_instance.contents = {"layer1": {}, "layer2": {}}
            mock_wmts_instance.version = "1.0.0"
            mock_wmts.return_value = mock_wmts_instance

            mock_wfs_instance = MagicMock()
            mock_wfs_instance.contents = {"feature1": {}}
            mock_wfs_instance.version = "2.0.0"
            mock_wfs.return_value = mock_wfs_instance

            results = client._test_service_capabilities(services)

            assert len(results) == 3
            assert results["wms"]["status"] == "success"
            assert results["wmts"]["status"] == "success"
            assert results["wfs"]["status"] == "success"
            assert "1 layers" in results["wms"]["info"]
            assert "2 layers" in results["wmts"]["info"]
            assert "1 feature types" in results["wfs"]["info"]
