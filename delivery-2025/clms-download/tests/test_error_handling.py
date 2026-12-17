"""
Tests for error handling across the CLMS download system.
"""

import pytest
import tempfile
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
import httpx

from clms_download.clms import CLMSClient, CLMSAuth
from clms_download.wekeo import WEKEOAuth, WEKEOClient
from clms_download.download import CLMSDownloader


class TestAuthenticationErrorHandling:
    """Test error handling in authentication modules."""

    def test_clms_auth_invalid_yaml_config(self):
        """Test CLMS auth with invalid YAML config."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "invalid_config.yml"
            # Write invalid YAML
            config_path.write_text("invalid: yaml: content: [")

            auth = CLMSAuth(config_path=config_path)

            # Should handle invalid YAML gracefully
            assert auth.config == {}
            assert not auth.is_configured()

    def test_clms_auth_jwt_creation_without_private_key(self):
        """Test JWT creation without private key."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)

            # Save config with only client_id (missing private_key)
            auth.config = {"client_id": "test_client"}

            with pytest.raises(
                ValueError, match="private_key and client_id must be configured"
            ):
                auth._create_jwt_token()

    def test_clms_auth_jwt_creation_without_client_id(self):
        """Test JWT creation without client_id."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)

            # Save config with only private_key (missing client_id)
            auth.config = {"private_key": "test_private_key"}

            with pytest.raises(
                ValueError, match="private_key and client_id must be configured"
            ):
                auth._create_jwt_token()

    @patch("clms_download.auth.httpx.post")
    @patch.object(CLMSAuth, "_create_jwt_token")
    def test_clms_auth_token_request_failure(self, mock_create_jwt, mock_post):
        """Test token request failure."""
        mock_create_jwt.return_value = "test_jwt_token"
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_request = MagicMock()
        mock_post.side_effect = httpx.HTTPStatusError(
            "401 Unauthorized", request=mock_request, response=mock_response
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)
            auth.save_config("test_client", "test_private_key")

            with pytest.raises(httpx.HTTPStatusError):
                auth._get_access_token()

    @patch("clms_download.auth.httpx.post")
    @patch.object(CLMSAuth, "_create_jwt_token")
    def test_clms_auth_token_request_network_error(self, mock_create_jwt, mock_post):
        """Test token request with network error."""
        mock_create_jwt.return_value = "test_jwt_token"
        mock_request = MagicMock()
        mock_post.side_effect = httpx.ConnectError(
            "Connection failed", request=mock_request
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)
            auth.save_config("test_client", "test_private_key")

            with pytest.raises(httpx.ConnectError):
                auth._get_access_token()

    def test_wekeo_auth_invalid_yaml_config(self):
        """Test WEKEO auth with invalid YAML config."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "invalid_wekeo_config.yml"
            # Write invalid YAML
            config_path.write_text("invalid: yaml: content: [")

            auth = WEKEOAuth(config_path=config_path)

            # Should handle invalid YAML gracefully
            assert auth.config == {}
            assert not auth.is_configured()

    def test_wekeo_auth_missing_credentials(self):
        """Test WEKEO auth with missing credentials."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = WEKEOAuth(config_path=config_path)

            with pytest.raises(
                ValueError, match="WEKEO username and password must be configured"
            ):
                auth._get_access_token()

    @patch("clms_download.wekeo.auth.httpx.Client")
    def test_wekeo_auth_token_request_failure(self, mock_client):
        """Test WEKEO token request failure."""
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "401 Unauthorized", request=MagicMock(), response=MagicMock()
        )

        mock_client_instance = MagicMock()
        mock_client_instance.post.return_value = mock_response
        mock_client.return_value.__enter__.return_value = mock_client_instance

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = WEKEOAuth(config_path=config_path)
            auth.save_config("test_user", "test_pass")

            with pytest.raises(httpx.HTTPStatusError):
                auth._get_access_token()


class TestAPIErrorHandling:
    """Test error handling in API client."""

    @patch("clms_download.api.httpx.Client")
    def test_api_client_request_failure(self, mock_client):
        """Test API client request failure."""
        mock_response = MagicMock()
        mock_response.status_code = 500
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "500 Server Error", request=MagicMock(), response=MagicMock()
        )

        mock_client_instance = MagicMock()
        mock_client_instance.request.return_value = mock_response
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance

        with pytest.raises(httpx.HTTPStatusError):
            client._make_request("GET", "api/test")

    @patch("clms_download.api.httpx.Client")
    def test_api_client_network_error(self, mock_client):
        """Test API client network error."""
        mock_client_instance = MagicMock()
        mock_request = MagicMock()
        mock_client_instance.request.side_effect = httpx.ConnectError(
            "Connection failed", request=mock_request
        )
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance

        with pytest.raises(httpx.ConnectError):
            client._make_request("GET", "api/test")

    @patch("clms_download.api.httpx.Client")
    def test_api_client_timeout_error(self, mock_client):
        """Test API client timeout error."""
        mock_client_instance = MagicMock()
        mock_request = MagicMock()
        mock_client_instance.request.side_effect = httpx.TimeoutException(
            "Request timed out", request=mock_request
        )
        mock_client.return_value = mock_client_instance

        client = CLMSClient()
        client.client = mock_client_instance

        with pytest.raises(httpx.TimeoutException):
            client._make_request("GET", "api/test")

    def test_api_client_auth_failure_graceful(self):
        """Test API client graceful handling of auth failure."""
        client = CLMSClient()

        # Mock auth to raise exception
        with (
            patch.object(client.auth, "is_configured", return_value=True),
            patch.object(
                client.auth, "get_auth_headers", side_effect=Exception("Auth failed")
            ),
            patch.object(client.client, "request") as mock_request,
        ):
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"result": "success"}
            mock_response.raise_for_status = MagicMock()
            mock_request.return_value = mock_response

            # Should not raise exception, should continue without auth
            result = client._make_request("GET", "api/test")

            assert result == {"result": "success"}

    def test_api_client_invalid_json_response(self):
        """Test API client handling invalid JSON response."""
        client = CLMSClient()

        with patch.object(client.client, "request") as mock_request:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.raise_for_status = MagicMock()
            mock_response.json.side_effect = ValueError("Invalid JSON")
            mock_request.return_value = mock_response

            with pytest.raises(ValueError):
                client._make_request("GET", "api/test")

    def test_api_search_datasets_fallback_to_mock(self):
        """Test search datasets fallback to mock data."""
        client = CLMSClient()

        # Mock _make_request to raise exception
        with patch.object(client, "_make_request", side_effect=Exception("API error")):
            datasets = client.search_datasets()

            # Should return mock data
            assert isinstance(datasets, list)
            assert len(datasets) > 0
            assert datasets[0]["uid"] == "clms-hrvpp-vi-smv-10m-europe-yearly"

    def test_api_query_dataset_fallback_to_mock(self):
        """Test query dataset fallback to mock data."""
        client = CLMSClient()

        # Mock _get_dataset_details to raise exception
        with patch.object(
            client, "_get_dataset_details", side_effect=Exception("API error")
        ):
            features = client.query_dataset("test-dataset")

            # Should return mock data
            assert isinstance(features, list)
            assert len(features) > 0

    def test_api_get_dataset_details_not_found(self):
        """Test get dataset details when dataset not found."""
        client = CLMSClient()

        # Mock _make_request to return empty items
        with patch.object(client, "_make_request", return_value={"items": []}):
            with pytest.raises(ValueError, match="Dataset test-dataset not found"):
                client._get_dataset_details("test-dataset")

    def test_api_get_file_size_error(self):
        """Test file size retrieval error handling."""
        client = CLMSClient()

        with patch.object(
            client.client, "head", side_effect=Exception("Network error")
        ):
            size = client._get_file_size("https://example.com/file.tif")

            # Should return 0 on error
            assert size == 0

    def test_api_get_file_size_no_content_length(self):
        """Test file size retrieval without content-length header."""
        client = CLMSClient()

        with patch.object(client.client, "head") as mock_head:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.headers = {}  # No content-length
            mock_head.return_value = mock_response

            size = client._get_file_size("https://example.com/file.tif")

            # Should return 0 when no content-length
            assert size == 0

    def test_api_save_to_geopackage_empty_features(self):
        """Test saving empty features to geopackage."""
        client = CLMSClient()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "empty.gpkg"

            # Should not raise exception
            client.save_to_geopackage([], output_path)

            # File should not be created
            assert not output_path.exists()


class TestWEKEOErrorHandling:
    """Test error handling in WEKEO client."""

    def test_wekeo_client_make_request_failure(self):
        """Test WEKEO client request failure."""
        client = WEKEOClient()

        with patch.object(client.client, "request") as mock_request:
            mock_request.side_effect = httpx.HTTPStatusError(
                "500 Server Error", request=MagicMock(), response=MagicMock()
            )

            with pytest.raises(httpx.HTTPStatusError):
                client._make_request("GET", "/test")

    def test_wekeo_client_get_dataset_metadata_encoding(self):
        """Test WEKEO dataset metadata with special characters."""
        client = WEKEOClient()

        with patch.object(client, "_make_request") as mock_request:
            mock_request.return_value = {"metadata": "success"}

            result = client.get_dataset_metadata("test:dataset:with:colons")

            assert result == {"metadata": "success"}
            # Check that colons were URL encoded
            mock_request.assert_called_once_with(
                "GET",
                "/hda-broker/api/v1/dataaccess/queryable/test%3Adataset%3Awith%3Acolons",
            )

    def test_wekeo_client_check_request_status_error(self):
        """Test WEKEO check request status error."""
        client = WEKEOClient()

        with patch.object(
            client.client,
            "get",
            side_effect=httpx.HTTPStatusError(
                "404 Not Found", request=MagicMock(), response=MagicMock()
            ),
        ):
            with pytest.raises(httpx.HTTPStatusError):
                client.check_request_status("test_job_id")

    def test_wekeo_client_get_results_error(self):
        """Test WEKEO get results error."""
        client = WEKEOClient()

        with patch.object(
            client.client,
            "get",
            side_effect=httpx.HTTPStatusError(
                "404 Not Found", request=MagicMock(), response=MagicMock()
            ),
        ):
            with pytest.raises(httpx.HTTPStatusError):
                client.get_results("test_job_id")

    def test_wekeo_client_download_file_invalid_response(self):
        """Test WEKEO download file with invalid response."""
        client = WEKEOClient()

        with patch.object(
            client, "_make_request", return_value={"invalid": "response"}
        ):
            with pytest.raises(
                ValueError, match="Unexpected response format for file download"
            ):
                client.download_file("test_download_id")

    def test_wekeo_client_accept_license_error(self):
        """Test WEKEO accept license error."""
        client = WEKEOClient()

        with patch.object(
            client, "_make_request", side_effect=Exception("License error")
        ):
            result = client.accept_license("test_license_id")

            assert result is False

    def test_wekeo_client_process_query_invalid_json(self):
        """Test WEKEO process query with invalid JSON."""
        client = WEKEOClient()

        with pytest.raises(ValueError, match="Invalid wekeo_choices format"):
            client.process_wekeo_query("invalid json")

    def test_wekeo_client_process_query_missing_dataset_id(self):
        """Test WEKEO process query with missing dataset_id."""
        client = WEKEOClient()

        wekeo_choices = json.dumps(
            {
                "stringChoiceValues": [],
                "boundingBoxValues": [],
                "dateRangeSelectValues": [],
            }
        )

        result = client.process_wekeo_query(wekeo_choices)

        assert result["dataset_id"] is None

    def test_wekeo_client_estimate_size_invalid_json(self):
        """Test WEKEO estimate size with invalid JSON."""
        client = WEKEOClient()

        size = client.estimate_dataset_size("invalid json")

        # Should return default size
        assert size == 500 * 1024 * 1024

    def test_wekeo_client_estimate_size_invalid_dates(self):
        """Test WEKEO estimate size with invalid dates."""
        client = WEKEOClient()

        wekeo_choices = json.dumps(
            {"datasetId": "EO:CLMS:DAT:HRVPP_ST_MAXV_10M", "stringChoiceValues": []}
        )

        size = client.estimate_dataset_size(
            wekeo_choices, start_date="invalid-date", end_date="also-invalid"
        )

        # Should still return a valid size (temporal factor = 1.0)
        assert size > 0


class TestDownloadErrorHandling:
    """Test error handling in download functionality."""

    @pytest.mark.asyncio
    async def test_download_file_http_error(self):
        """Test download file with HTTP error."""
        downloader = CLMSDownloader()

        with patch("clms_download.download.httpx.AsyncClient") as mock_client:
            mock_client_instance = MagicMock()
            mock_client_instance.get.side_effect = httpx.HTTPStatusError(
                "404 Not Found", request=MagicMock(), response=MagicMock()
            )
            mock_client.return_value.__aenter__.return_value = mock_client_instance

            result = await downloader.download_file(
                "https://example.com/file.tif", Path("/tmp/test.tif")
            )

            assert result is False
            assert downloader.session_stats["failed_files"] == 1

    @pytest.mark.asyncio
    async def test_download_file_network_error(self):
        """Test download file with network error."""
        downloader = CLMSDownloader()

        with patch("clms_download.download.httpx.AsyncClient") as mock_client:
            mock_client_instance = MagicMock()
            mock_client_instance.get.side_effect = httpx.ConnectError(
                "Connection failed"
            )
            mock_client.return_value.__aenter__.return_value = mock_client_instance

            result = await downloader.download_file(
                "https://example.com/file.tif", Path("/tmp/test.tif")
            )

            assert result is False
            assert downloader.session_stats["failed_files"] == 1

    @pytest.mark.asyncio
    async def test_download_file_checksum_failure(self):
        """Test download file with checksum failure."""
        downloader = CLMSDownloader()

        with patch("clms_download.download.httpx.AsyncClient") as mock_client:
            # Mock successful download
            mock_response = MagicMock()
            mock_response.headers = {"content-length": "12"}
            mock_response.raise_for_status = MagicMock()

            async def mock_aiter_bytes(chunk_size=8192):
                yield b"test_content"

            mock_response.aiter_bytes = mock_aiter_bytes

            mock_client_instance = MagicMock()
            mock_client_instance.get.return_value = mock_response
            mock_client.return_value.__aenter__.return_value = mock_client_instance

            with tempfile.TemporaryDirectory() as tmp_dir:
                output_path = Path(tmp_dir) / "test.tif"

                # Mock checksum verification to fail
                with patch.object(downloader, "_verify_checksum", return_value=False):
                    result = await downloader.download_file(
                        "https://example.com/file.tif",
                        output_path,
                        expected_checksum="sha256:wrong_checksum",
                    )

                    assert result is False
                    assert not output_path.exists()  # File should be deleted

    @pytest.mark.asyncio
    async def test_verify_checksum_invalid_algorithm(self):
        """Test checksum verification with invalid algorithm."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            test_file = Path(tmp_dir) / "test.txt"
            test_file.write_bytes(b"test content")

            # Invalid algorithm should return False
            result = await downloader._verify_checksum(test_file, "invalid_algo:abc123")

            assert result is False

    @pytest.mark.asyncio
    async def test_verify_checksum_file_not_found(self):
        """Test checksum verification with missing file."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_file = Path(tmp_dir) / "missing.txt"

            result = await downloader._verify_checksum(missing_file, "sha256:abc123")

            assert result is False

    @pytest.mark.asyncio
    async def test_download_wekeo_file_missing_choices(self):
        """Test WEKEO download with missing choices."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test.tif"

            result = await downloader._download_wekeo_file(
                "wekeo://test_dataset", output_path
            )

            assert result is False

    @pytest.mark.asyncio
    async def test_download_wekeo_file_error(self):
        """Test WEKEO download with error."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test.tif"

            # Mock WEKEO downloader to raise exception
            with patch.object(
                downloader.wekeo_downloader,
                "download_dataset",
                side_effect=Exception("WEKEO error"),
            ):
                result = await downloader._download_wekeo_file(
                    "wekeo://test_dataset",
                    output_path,
                    wekeo_choices='{"datasetId": "test"}',
                )

                assert result is False

    def test_download_from_geopackage_invalid_file(self):
        """Test download from invalid geopackage file."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            invalid_file = Path(tmp_dir) / "invalid.gpkg"
            invalid_file.write_text("not a geopackage")
            output_dir = Path(tmp_dir) / "downloads"

            with pytest.raises(Exception):
                downloader.download_from_geopackage(invalid_file, output_dir)

    def test_download_from_geopackage_missing_file(self):
        """Test download from missing geopackage file."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            missing_file = Path(tmp_dir) / "missing.gpkg"
            output_dir = Path(tmp_dir) / "downloads"

            with pytest.raises(Exception):
                downloader.download_from_geopackage(missing_file, output_dir)

    def test_download_from_geopackage_batch_error(self):
        """Test download from geopackage with batch error."""
        downloader = CLMSDownloader()

        with tempfile.TemporaryDirectory() as tmp_dir:
            import geopandas as gpd
            from shapely.geometry import box

            # Create test geopackage
            geopackage_path = Path(tmp_dir) / "test.gpkg"
            output_dir = Path(tmp_dir) / "downloads"

            test_data = {
                "dataset_uid": ["test-dataset"],
                "filename": ["test.tif"],
                "download_url": ["https://example.com/test.tif"],
                "checksum": ["sha256:abc123"],
                "geometry": [box(0, 0, 1, 1)],
            }

            gdf = gpd.GeoDataFrame(test_data, crs="EPSG:4326")
            gdf.to_file(geopackage_path, driver="GPKG", layer="clms_downloads")

            # Mock download_batch to raise exception
            with patch.object(
                downloader, "download_batch", side_effect=Exception("Batch error")
            ):
                with pytest.raises(Exception):
                    downloader.download_from_geopackage(geopackage_path, output_dir)

    @pytest.mark.asyncio
    async def test_download_batch_with_mixed_errors(self):
        """Test download batch with mixed success/failure."""
        downloader = CLMSDownloader()

        download_tasks = [
            ("https://example.com/file1.tif", Path("/tmp/file1.tif"), {"checksum": ""}),
            (
                "wekeo://dataset1",
                Path("/tmp/dataset1.tif"),
                {"wekeo_choices": '{"datasetId": "test"}'},
            ),
            ("https://example.com/file2.tif", Path("/tmp/file2.tif"), {"checksum": ""}),
        ]

        # Mock download_file to succeed for HTTP, fail for WEKEO
        async def mock_download_file(url, path, **kwargs):
            if url.startswith("wekeo://"):
                return False
            return True

        with patch.object(downloader, "download_file", side_effect=mock_download_file):
            await downloader.download_batch(download_tasks)

            # Should complete without raising exceptions
