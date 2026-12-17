"""
Tests for WEKEO authentication and client functionality.
"""

import pytest
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch, MagicMock

from clms_download.wekeo import WEKEOAuth, WEKEOClient


class TestWEKEOAuth:
    """Test WEKEO authentication."""

    def test_wekeo_auth_initialization(self):
        """Test WEKEO auth can be initialized."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "wekeo_config.yml"
            auth = WEKEOAuth(config_path=config_path)
            assert auth.config_path == config_path
            assert auth.access_token is None
            assert auth.token_expires_at is None

    def test_wekeo_auth_with_custom_config_path(self):
        """Test WEKEO auth with custom config path."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "custom_wekeo_config.yml"
            auth = WEKEOAuth(config_path=config_path)
            assert auth.config_path == config_path

    def test_wekeo_is_configured_false_by_default(self):
        """Test that WEKEO auth is not configured by default."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "nonexistent_wekeo_config.yml"
            auth = WEKEOAuth(config_path=config_path)
            assert not auth.is_configured()

    def test_wekeo_save_and_load_config(self):
        """Test saving and loading WEKEO configuration."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_wekeo_config.yml"
            auth = WEKEOAuth(config_path=config_path)

            # Save config
            username = "test_user"
            password = "test_pass"
            base_url = "https://test.wekeo.eu"

            auth.save_config(username, password, base_url)

            # Check file exists
            assert config_path.exists()

            # Create new auth instance and check config is loaded
            auth2 = WEKEOAuth(config_path=config_path)
            assert auth2.is_configured()
            assert auth2.config["username"] == username
            assert auth2.config["password"] == password
            assert auth2.config["base_url"] == base_url

    def test_wekeo_load_nonexistent_config(self):
        """Test loading WEKEO config when file doesn't exist."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "nonexistent_wekeo.yml"
            auth = WEKEOAuth(config_path=config_path)

            assert auth.config == {}
            assert not auth.is_configured()

    @patch("clms_download.wekeo.auth.httpx.Client")
    def test_wekeo_get_access_token_json(self, mock_client):
        """Test getting WEKEO access token with JSON format."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_wekeo_config.yml"
            auth = WEKEOAuth(config_path=config_path)
            auth.save_config("test_user", "test_pass")

            # Mock successful response
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.json.return_value = {"access_token": "test_wekeo_token"}
            mock_response.raise_for_status = MagicMock()

            mock_client_instance = MagicMock()
            mock_client_instance.post.return_value = mock_response
            mock_client.return_value.__enter__.return_value = mock_client_instance

            token = auth._get_access_token()

            assert token == "test_wekeo_token"
            assert auth.access_token == "test_wekeo_token"
            assert auth.token_expires_at is not None

    @patch("clms_download.wekeo.auth.httpx.Client")
    def test_wekeo_get_access_token_fallback_to_form(self, mock_client):
        """Test getting WEKEO access token with fallback to form data."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_wekeo_config.yml"
            auth = WEKEOAuth(config_path=config_path)
            auth.save_config("test_user", "test_pass")

            # Mock first request fails with 400, second succeeds
            mock_response_fail = MagicMock()
            mock_response_fail.status_code = 400

            mock_response_success = MagicMock()
            mock_response_success.status_code = 200
            mock_response_success.json.return_value = {
                "access_token": "test_wekeo_token"
            }
            mock_response_success.raise_for_status = MagicMock()

            mock_client_instance = MagicMock()
            mock_client_instance.post.side_effect = [
                mock_response_fail,
                mock_response_success,
            ]
            mock_client.return_value.__enter__.return_value = mock_client_instance

            token = auth._get_access_token()

            assert token == "test_wekeo_token"
            assert mock_client_instance.post.call_count == 2

    @patch.object(WEKEOAuth, "_get_access_token")
    def test_wekeo_get_auth_headers(self, mock_get_token):
        """Test getting WEKEO authentication headers."""
        mock_get_token.return_value = "test_wekeo_token"

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_wekeo_config.yml"
            auth = WEKEOAuth(config_path=config_path)
            auth.save_config("test_user", "test_pass")

            # Set access token directly to avoid calling _get_access_token
            auth.access_token = "test_wekeo_token"
            auth.token_expires_at = time.time() + 3600

            headers = auth.get_auth_headers()

            assert headers["Authorization"] == "Bearer test_wekeo_token"
            assert headers["Accept"] == "application/json"
            assert headers["Content-Type"] == "application/json"

    @patch.object(WEKEOAuth, "_get_access_token")
    def test_wekeo_get_auth_headers_token_refresh(self, mock_get_token):
        """Test that expired WEKEO tokens are refreshed."""
        mock_get_token.return_value = "new_wekeo_token"

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_wekeo_config.yml"
            auth = WEKEOAuth(config_path=config_path)
            auth.save_config("test_user", "test_pass")

            # Set expired token
            auth.access_token = "old_wekeo_token"
            auth.token_expires_at = time.time() - 100  # Expired 100 seconds ago

            # Mock will set new access token
            def mock_get_token_side_effect():
                auth.access_token = "new_wekeo_token"
                auth.token_expires_at = time.time() + 3600
                return "new_wekeo_token"

            mock_get_token.side_effect = mock_get_token_side_effect

            headers = auth.get_auth_headers()

            assert headers["Authorization"] == "Bearer new_wekeo_token"
            mock_get_token.assert_called_once()

    def test_wekeo_save_config_with_defaults(self):
        """Test saving WEKEO config with default values."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_wekeo_config.yml"
            auth = WEKEOAuth(config_path=config_path)

            auth.save_config("test_user", "test_pass")

            assert auth.config["username"] == "test_user"
            assert auth.config["password"] == "test_pass"
            assert auth.config["base_url"] == "https://gateway.prod.wekeo2.eu"


class TestWEKEOClient:
    """Test WEKEO client functionality."""

    def test_wekeo_client_initialization(self):
        """Test WEKEO client can be initialized."""
        client = WEKEOClient()
        assert client.auth is not None
        assert client.base_url == "https://gateway.prod.wekeo2.eu"
        assert client.client is not None

    def test_wekeo_client_context_manager(self):
        """Test WEKEO client context manager."""
        with WEKEOClient() as client:
            assert client.client is not None

    @patch("clms_download.wekeo.auth.httpx.Client")
    def test_wekeo_make_request_success(self, mock_client):
        """Test successful WEKEO API request."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.headers = {"content-type": "application/json"}
        mock_response.json.return_value = {"result": "success"}
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = MagicMock()
        mock_client_instance.request.return_value = mock_response
        mock_client.return_value = mock_client_instance

        client = WEKEOClient()
        client.client = mock_client_instance

        result = client._make_request("GET", "/test")

        assert result == {"result": "success"}
        mock_client_instance.request.assert_called_once()

    @patch("clms_download.wekeo.auth.httpx.Client")
    def test_wekeo_make_request_with_auth(self, mock_client):
        """Test WEKEO API request with authentication."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_wekeo_config.yml"

            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_response.headers = {"content-type": "application/json"}
            mock_response.json.return_value = {"result": "success"}
            mock_response.raise_for_status = MagicMock()

            mock_client_instance = MagicMock()
            mock_client_instance.request.return_value = mock_response
            mock_client.return_value = mock_client_instance

            client = WEKEOClient()
            client.client = mock_client_instance
            client.auth.config_path = config_path
            client.auth.save_config("test_user", "test_pass")
            client.auth.access_token = "test_token"
            client.auth.token_expires_at = time.time() + 3600

            result = client._make_request("GET", "/test")

            assert result == {"result": "success"}
            # Check that auth headers were added
            call_args = mock_client_instance.request.call_args
            headers = call_args[1]["headers"]
            assert "Authorization" in headers
            assert headers["Authorization"] == "Bearer test_token"

    def test_wekeo_get_dataset_metadata(self):
        """Test getting dataset metadata."""
        with patch.object(WEKEOClient, "_make_request") as mock_request:
            mock_request.return_value = {"dataset": "metadata"}

            client = WEKEOClient()
            result = client.get_dataset_metadata("test:dataset")

            assert result == {"dataset": "metadata"}
            mock_request.assert_called_once_with(
                "GET", "/hda-broker/api/v1/dataaccess/queryable/test%3Adataset"
            )

    def test_wekeo_search_data(self):
        """Test searching data."""
        with patch.object(WEKEOClient, "_make_request") as mock_request:
            mock_request.return_value = {"results": []}

            client = WEKEOClient()
            query = {"dataset_id": "test:dataset"}
            result = client.search_data(query)

            assert result == {"results": []}
            mock_request.assert_called_once_with(
                "POST", "/hda-broker/api/v1/dataaccess/search", json=query
            )

    @patch("clms_download.wekeo.auth.httpx.Client")
    def test_wekeo_check_request_status(self, mock_client):
        """Test checking request status."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"status": "completed"}
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_client.return_value = mock_client_instance

        client = WEKEOClient()
        client.client = mock_client_instance

        result = client.check_request_status("test_job_id")

        assert result == {"status": "completed"}
        expected_url = "https://wekeo-broker.prod.wekeo2.eu/databroker/datarequest/status/test_job_id"
        # Check that get was called with the right URL (headers will include auth)
        mock_client_instance.get.assert_called_once()
        args, kwargs = mock_client_instance.get.call_args
        assert args[0] == expected_url

    @patch("clms_download.wekeo.auth.httpx.Client")
    def test_wekeo_get_results(self, mock_client):
        """Test getting results."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"results": ["file1.nc", "file2.nc"]}
        mock_response.raise_for_status = MagicMock()

        mock_client_instance = MagicMock()
        mock_client_instance.get.return_value = mock_response
        mock_client.return_value = mock_client_instance

        client = WEKEOClient()
        client.client = mock_client_instance

        result = client.get_results("test_job_id")

        assert result == {"results": ["file1.nc", "file2.nc"]}
        expected_url = "https://wekeo-broker.prod.wekeo2.eu/databroker/datarequest/jobs/test_job_id/result"
        # Check that get was called with the right URL (headers will include auth)
        mock_client_instance.get.assert_called_once()
        args, kwargs = mock_client_instance.get.call_args
        assert args[0] == expected_url

    def test_wekeo_initiate_download(self):
        """Test initiating download."""
        with patch.object(WEKEOClient, "_make_request") as mock_request:
            mock_request.return_value = {"job_id": "test_job_id"}

            client = WEKEOClient()
            download_request = {"dataset_id": "test:dataset"}
            result = client.initiate_download(download_request)

            assert result == {"job_id": "test_job_id"}
            mock_request.assert_called_once_with(
                "POST", "/hda-broker/api/v1/dataaccess/download", json=download_request
            )

    def test_wekeo_download_file(self):
        """Test downloading file."""
        with patch.object(WEKEOClient, "_make_request") as mock_request:
            mock_request.return_value = {"content": b"test_file_content"}

            client = WEKEOClient()
            result = client.download_file("test_download_id")

            assert result == b"test_file_content"
            mock_request.assert_called_once_with(
                "GET", "/hda-broker/api/v1/dataaccess/download/test_download_id"
            )

    def test_wekeo_accept_license(self):
        """Test accepting license."""
        with patch.object(WEKEOClient, "_make_request") as mock_request:
            mock_request.return_value = {}

            client = WEKEOClient()
            result = client.accept_license("test_license_id")

            assert result is True
            mock_request.assert_called_once_with(
                "PUT", "/hda-broker/api/v1/termsaccepted/test_license_id"
            )

    def test_wekeo_accept_license_failure(self):
        """Test accepting license failure."""
        with patch.object(WEKEOClient, "_make_request") as mock_request:
            mock_request.side_effect = Exception("License acceptance failed")

            client = WEKEOClient()
            result = client.accept_license("test_license_id")

            assert result is False

    def test_wekeo_process_query_basic(self):
        """Test processing WEKEO query choices."""
        client = WEKEOClient()

        wekeo_choices = json.dumps(
            {
                "datasetId": "EO:CLMS:DAT:HRVPP_ST_MAXV_10M",
                "stringChoiceValues": [
                    {"name": "year", "value": "2023"},
                    {"name": "season", "value": "1"},
                ],
                "boundingBoxValues": [{"bbox": [5.0, 58.0, 10.0, 62.0]}],
                "dateRangeSelectValues": [{"start": "2023-01-01", "end": "2023-12-31"}],
            }
        )

        result = client.process_wekeo_query(wekeo_choices)

        assert result["dataset_id"] == "EO:CLMS:DAT:HRVPP_ST_MAXV_10M"
        assert result["year"] == "2023"
        assert result["season"] == "1"
        assert result["bbox"] == [5.0, 58.0, 10.0, 62.0]
        assert result["start"] == "2023-01-01T00:00:00.000Z"
        assert result["end"] == "2023-12-31T23:59:59.999Z"
        assert result["itemsPerPage"] == 100
        assert result["startIndex"] == 0

    def test_wekeo_process_query_with_bbox_variables(self):
        """Test processing WEKEO query with bbox variables."""
        client = WEKEOClient()

        wekeo_choices = json.dumps(
            {
                "datasetId": "EO:CLMS:DAT:HRVPP_ST_MAXV_10M",
                "stringChoiceValues": [],
                "boundingBoxValues": [{"bbox": ["@xmin", "@ymin", "@xmax", "@ymax"]}],
                "dateRangeSelectValues": [{"start": "@startdate", "end": "@enddate"}],
            }
        )

        bbox = [5.0, 58.0, 10.0, 62.0]
        result = client.process_wekeo_query(
            wekeo_choices, bbox=bbox, start_date="2023-01-01", end_date="2023-12-31"
        )

        assert result["dataset_id"] == "EO:CLMS:DAT:HRVPP_ST_MAXV_10M"
        assert result["bbox"] == [
            str(x) for x in bbox
        ]  # Values are converted to strings
        assert result["start"] == "2023-01-01T00:00:00.000Z"
        assert result["end"] == "2023-12-31T23:59:59.999Z"

    def test_wekeo_process_query_invalid_json(self):
        """Test processing invalid WEKEO query."""
        client = WEKEOClient()

        invalid_json = "not valid json"

        with pytest.raises(ValueError, match="Invalid wekeo_choices format"):
            client.process_wekeo_query(invalid_json)

    def test_wekeo_estimate_dataset_size_basic(self):
        """Test estimating dataset size."""
        client = WEKEOClient()

        wekeo_choices = json.dumps(
            {"datasetId": "EO:CLMS:DAT:HRVPP_ST_MAXV_10M", "stringChoiceValues": []}
        )

        size = client.estimate_dataset_size(wekeo_choices)

        # Should return size for Season Maximum Value dataset
        assert size == 500 * 1024 * 1024  # 500MB in bytes

    def test_wekeo_estimate_dataset_size_with_bbox(self):
        """Test estimating dataset size with bounding box."""
        client = WEKEOClient()

        wekeo_choices = json.dumps(
            {"datasetId": "EO:CLMS:DAT:HRVPP_ST_MAXV_10M", "stringChoiceValues": []}
        )

        # Small bbox (1% of Europe)
        bbox = [5.0, 58.0, 5.55, 58.37]  # Approximately 1% of Europe
        size = client.estimate_dataset_size(wekeo_choices, bbox=bbox)

        # Should be much smaller than default
        assert size < 10 * 1024 * 1024  # Less than 10MB

    def test_wekeo_estimate_dataset_size_with_dates(self):
        """Test estimating dataset size with date range."""
        client = WEKEOClient()

        wekeo_choices = json.dumps(
            {"datasetId": "EO:CLMS:DAT:HRVPP_ST_MAXV_10M", "stringChoiceValues": []}
        )

        # Half year
        size = client.estimate_dataset_size(
            wekeo_choices, start_date="2023-01-01", end_date="2023-06-30"
        )

        # Should be roughly half the default size
        assert size < 300 * 1024 * 1024  # Less than 300MB

    def test_wekeo_estimate_dataset_size_with_season(self):
        """Test estimating dataset size with season selection."""
        client = WEKEOClient()

        wekeo_choices = json.dumps(
            {
                "datasetId": "EO:CLMS:DAT:HRVPP_ST_MAXV_10M",
                "stringChoiceValues": [{"name": "season", "value": "1"}],
            }
        )

        size = client.estimate_dataset_size(wekeo_choices)

        # Should be smaller with season selection
        assert size < 300 * 1024 * 1024  # Less than 300MB

    def test_wekeo_estimate_dataset_size_unknown_dataset(self):
        """Test estimating size for unknown dataset."""
        client = WEKEOClient()

        wekeo_choices = json.dumps(
            {"datasetId": "UNKNOWN:DATASET:ID", "stringChoiceValues": []}
        )

        size = client.estimate_dataset_size(wekeo_choices)

        # Should return default size
        assert size == 1000 * 1024 * 1024  # 1GB in bytes

    def test_wekeo_estimate_dataset_size_error_handling(self):
        """Test error handling in size estimation."""
        client = WEKEOClient()

        # Invalid JSON
        invalid_json = "not valid json"

        size = client.estimate_dataset_size(invalid_json)

        # Should return default estimate
        assert size == 500 * 1024 * 1024  # 500MB in bytes
