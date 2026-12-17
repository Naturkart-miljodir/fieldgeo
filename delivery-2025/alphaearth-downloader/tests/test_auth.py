"""Tests for authentication functionality."""

import pytest
from unittest.mock import Mock, patch
from pathlib import Path

from alphaearth.utils import (
    save_credentials,
    load_credentials,
    clear_credentials,
    get_env_file_path,
)
from alphaearth.core import AlphaEarthClient


class TestCredentialStorage:
    """Test credential storage utilities."""

    def setup_method(self):
        """Set up test fixtures."""
        self.test_env_content = """GEE_PROJECT_ID=test-project
GEE_SERVICE_ACCOUNT_EMAIL=test@example.com
GEE_PRIVATE_KEY_FILE=/path/to/key.json
"""

    @patch("alphaearth.utils.Path.cwd")
    def test_get_env_file_path(self, mock_cwd):
        """Test getting .env file path."""
        mock_cwd.return_value = Path("/test/dir")
        env_path = get_env_file_path()
        assert env_path == Path("/test/dir/.env")

    @patch("alphaearth.utils.get_env_file_path")
    @patch("alphaearth.utils.set_key")
    @patch("pathlib.Path.touch")
    def test_save_credentials_all_params(self, mock_touch, mock_set_key, mock_get_env):
        """Test saving all credential parameters."""
        mock_env_file = Path("/test/.env")
        mock_get_env.return_value = mock_env_file

        save_credentials(
            project_id="test-project",
            service_account_email="test@example.com",
            private_key_file="/path/to/key.json",
        )

        mock_touch.assert_called_once_with(exist_ok=True)
        assert mock_set_key.call_count == 3
        mock_set_key.assert_any_call(
            str(mock_env_file), "GEE_PROJECT_ID", "test-project"
        )
        mock_set_key.assert_any_call(
            str(mock_env_file), "GEE_SERVICE_ACCOUNT_EMAIL", "test@example.com"
        )
        mock_set_key.assert_any_call(
            str(mock_env_file), "GEE_PRIVATE_KEY_FILE", "/path/to/key.json"
        )

    @patch("alphaearth.utils.get_env_file_path")
    @patch("alphaearth.utils.set_key")
    @patch("pathlib.Path.touch")
    def test_save_credentials_partial(self, mock_touch, mock_set_key, mock_get_env):
        """Test saving only some credential parameters."""
        mock_env_file = Path("/test/.env")
        mock_get_env.return_value = mock_env_file

        save_credentials(project_id="test-project")

        mock_touch.assert_called_once_with(exist_ok=True)
        mock_set_key.assert_called_once_with(
            str(mock_env_file), "GEE_PROJECT_ID", "test-project"
        )

    @patch("alphaearth.utils.get_env_file_path")
    @patch("alphaearth.utils.load_dotenv")
    @patch("os.getenv")
    def test_load_credentials_file_exists(
        self, mock_getenv, mock_load_dotenv, mock_get_env
    ):
        """Test loading credentials when .env file exists."""
        mock_env_file = Mock()
        mock_env_file.exists.return_value = True
        mock_get_env.return_value = mock_env_file

        mock_getenv.side_effect = lambda key: {
            "GEE_PROJECT_ID": "test-project",
            "GEE_SERVICE_ACCOUNT_EMAIL": "test@example.com",
            "GEE_PRIVATE_KEY_FILE": "/path/to/key.json",
        }.get(key)

        credentials = load_credentials()

        mock_load_dotenv.assert_called_once_with(mock_env_file)
        assert credentials == {
            "project_id": "test-project",
            "service_account_email": "test@example.com",
            "private_key_file": "/path/to/key.json",
        }

    @patch("alphaearth.utils.get_env_file_path")
    @patch("alphaearth.utils.load_dotenv")
    @patch("os.getenv")
    def test_load_credentials_file_not_exists(
        self, mock_getenv, mock_load_dotenv, mock_get_env
    ):
        """Test loading credentials when .env file doesn't exist."""
        mock_env_file = Mock()
        mock_env_file.exists.return_value = False
        mock_get_env.return_value = mock_env_file

        mock_getenv.return_value = None

        credentials = load_credentials()

        mock_load_dotenv.assert_not_called()
        assert credentials == {
            "project_id": None,
            "service_account_email": None,
            "private_key_file": None,
        }

    @patch("alphaearth.utils.get_env_file_path")
    def test_clear_credentials_file_exists(self, mock_get_env):
        """Test clearing credentials when file exists."""
        mock_env_file = Mock()
        mock_env_file.exists.return_value = True
        mock_get_env.return_value = mock_env_file

        clear_credentials()

        mock_env_file.unlink.assert_called_once()

    @patch("alphaearth.utils.get_env_file_path")
    def test_clear_credentials_file_not_exists(self, mock_get_env):
        """Test clearing credentials when file doesn't exist."""
        mock_env_file = Mock()
        mock_env_file.exists.return_value = False
        mock_get_env.return_value = mock_env_file

        clear_credentials()

        mock_env_file.unlink.assert_not_called()


class TestAlphaEarthClientAuth:
    """Test AlphaEarthClient authentication."""

    @patch("alphaearth.core.load_credentials")
    def test_init_with_project_id(self, mock_load_credentials):
        """Test initialization with explicit project ID."""
        client = AlphaEarthClient(project_id="explicit-project")
        assert client.project_id == "explicit-project"
        mock_load_credentials.assert_not_called()

    @patch("alphaearth.core.load_credentials")
    def test_init_without_project_id(self, mock_load_credentials):
        """Test initialization without project ID loads from credentials."""
        mock_load_credentials.return_value = {"project_id": "loaded-project"}
        client = AlphaEarthClient()
        assert client.project_id == "loaded-project"
        mock_load_credentials.assert_called_once()

    @patch("alphaearth.core.load_credentials")
    def test_init_no_project_id_available(self, mock_load_credentials):
        """Test initialization when no project ID is available."""
        mock_load_credentials.return_value = {"project_id": None}
        client = AlphaEarthClient()
        assert client.project_id is None

    @patch("alphaearth.core.load_credentials")
    @patch("alphaearth.core.ee")
    @patch("pathlib.Path.exists")
    def test_authenticate_with_service_account(
        self, mock_exists, mock_ee, mock_load_credentials
    ):
        """Test authentication with service account."""
        mock_load_credentials.return_value = {
            "service_account_email": "test@example.com",
            "private_key_file": "/path/to/key.json",
        }
        mock_exists.return_value = True
        mock_credentials = Mock()
        mock_ee.ServiceAccountCredentials.return_value = mock_credentials
        mock_ee.ImageCollection.return_value = Mock()

        client = AlphaEarthClient(project_id="test-project")
        client.authenticate()

        mock_ee.ServiceAccountCredentials.assert_called_once_with(
            "test@example.com", "/path/to/key.json"
        )
        mock_ee.Initialize.assert_called_once_with(
            credentials=mock_credentials, project="test-project"
        )
        assert client._authenticated is True

    @patch("alphaearth.core.load_credentials")
    @patch("alphaearth.core.ee")
    @patch("pathlib.Path.exists")
    def test_authenticate_service_account_key_not_found(
        self, mock_exists, mock_ee, mock_load_credentials
    ):
        """Test authentication when service account key file doesn't exist."""
        mock_load_credentials.return_value = {
            "service_account_email": "test@example.com",
            "private_key_file": "/path/to/key.json",
        }
        mock_exists.return_value = False
        mock_ee.ImageCollection.return_value = Mock()

        client = AlphaEarthClient(project_id="test-project")
        client.authenticate()

        # Should fall back to regular authentication
        mock_ee.Initialize.assert_called_once_with(project="test-project")
        assert client._authenticated is True

    @patch("alphaearth.core.load_credentials")
    @patch("alphaearth.core.ee")
    def test_authenticate_oauth_with_project(self, mock_ee, mock_load_credentials):
        """Test OAuth authentication with project ID."""
        mock_load_credentials.return_value = {
            "service_account_email": None,
            "private_key_file": None,
        }
        mock_ee.ImageCollection.return_value = Mock()

        client = AlphaEarthClient(project_id="test-project")
        client.authenticate()

        mock_ee.Initialize.assert_called_once_with(project="test-project")
        assert client._authenticated is True

    @patch("alphaearth.core.load_credentials")
    @patch("alphaearth.core.ee")
    def test_authenticate_oauth_without_project(self, mock_ee, mock_load_credentials):
        """Test OAuth authentication without project ID."""
        mock_load_credentials.return_value = {
            "service_account_email": None,
            "private_key_file": None,
        }
        mock_ee.ImageCollection.return_value = Mock()

        client = AlphaEarthClient()
        client.authenticate()

        mock_ee.Initialize.assert_called_once_with()
        assert client._authenticated is True

    @patch("alphaearth.core.load_credentials")
    @patch("alphaearth.core.ee")
    def test_authenticate_failure(self, mock_ee, mock_load_credentials):
        """Test authentication failure."""
        mock_load_credentials.return_value = {
            "service_account_email": None,
            "private_key_file": None,
        }
        mock_ee.Initialize.side_effect = Exception("Auth failed")

        client = AlphaEarthClient()

        with pytest.raises(Exception, match="Auth failed"):
            client.authenticate()

        assert client._authenticated is False
