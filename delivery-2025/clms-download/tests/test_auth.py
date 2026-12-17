"""
Tests for CLMS authentication.
"""

import pytest
from pathlib import Path
import tempfile
import time
from unittest.mock import patch, MagicMock

from clms_download.clms import CLMSAuth


class TestCLMSAuth:
    """Test CLMS authentication."""

    def test_auth_initialization(self):
        """Test auth can be initialized."""
        auth = CLMSAuth()
        assert auth.config_path is not None
        assert auth.access_token is None
        assert auth.token_expires_at is None

    def test_auth_with_custom_config_path(self):
        """Test auth with custom config path."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "custom_config.yml"
            auth = CLMSAuth(config_path=config_path)
            assert auth.config_path == config_path

    def test_is_configured_false_by_default(self):
        """Test that auth is not configured by default."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "nonexistent_config.yml"
            auth = CLMSAuth(config_path=config_path)
            assert not auth.is_configured()

    def test_save_and_load_config(self):
        """Test saving and loading configuration."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)

            # Save config
            client_id = "test_client_id"
            private_key = "test_private_key"
            token_endpoint = "https://test.example.com/token"

            auth.save_config(client_id, private_key, token_endpoint)

            # Check file exists
            assert config_path.exists()

            # Create new auth instance and check config is loaded
            auth2 = CLMSAuth(config_path=config_path)
            assert auth2.is_configured()
            assert auth2.config["client_id"] == client_id
            assert auth2.config["private_key"] == private_key
            assert auth2.config["token_endpoint"] == token_endpoint

    def test_load_nonexistent_config(self):
        """Test loading config when file doesn't exist."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "nonexistent.yml"
            auth = CLMSAuth(config_path=config_path)

            assert auth.config == {}
            assert not auth.is_configured()

    @patch("clms_download.auth.jwt.encode")
    def test_create_jwt_token(self, mock_jwt_encode):
        """Test JWT token creation."""
        mock_jwt_encode.return_value = "test_jwt_token"

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)

            auth.save_config("test_client", "test_private_key")

            token = auth._create_jwt_token()

            assert token == "test_jwt_token"
            mock_jwt_encode.assert_called_once()

            # Check JWT payload structure
            call_args = mock_jwt_encode.call_args
            payload = call_args[0][0]

            assert payload["iss"] == "test_client"
            assert payload["sub"] == "test_client"
            assert "exp" in payload
            assert "iat" in payload
            assert "jti" in payload

    def test_create_jwt_token_missing_config(self):
        """Test JWT token creation with missing config."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "nonexistent_config.yml"
            auth = CLMSAuth(config_path=config_path)

            with pytest.raises(
                ValueError, match="private_key and client_id must be configured"
            ):
                auth._create_jwt_token()

    @patch("clms_download.auth.httpx.post")
    @patch.object(CLMSAuth, "_create_jwt_token")
    def test_get_access_token(self, mock_create_jwt, mock_post):
        """Test getting access token."""
        mock_create_jwt.return_value = "test_jwt_token"

        # Mock successful response
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "access_token": "test_access_token",
            "expires_in": 3600,
        }
        mock_post.return_value = mock_response

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)
            auth.save_config("test_client", "test_private_key")

            token = auth._get_access_token()

            assert token == "test_access_token"
            assert auth.access_token == "test_access_token"
            assert auth.token_expires_at is not None

    @patch.object(CLMSAuth, "_get_access_token")
    def test_get_auth_headers(self, mock_get_token):
        """Test getting authentication headers."""
        mock_get_token.return_value = "test_access_token"

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)
            auth.save_config("test_client", "test_private_key")

            # Set access token directly to avoid calling _get_access_token
            auth.access_token = "test_access_token"
            auth.token_expires_at = time.time() + 3600

            headers = auth.get_auth_headers()

            assert headers["Authorization"] == "Bearer test_access_token"
            assert headers["Content-Type"] == "application/json"

    @patch.object(CLMSAuth, "_get_access_token")
    def test_get_auth_headers_token_refresh(self, mock_get_token):
        """Test that expired tokens are refreshed."""
        mock_get_token.return_value = "new_access_token"

        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)
            auth.save_config("test_client", "test_private_key")

            # Set expired token
            auth.access_token = "old_token"
            auth.token_expires_at = time.time() - 100  # Expired 100 seconds ago

            # Mock will set new access token
            def mock_get_token_side_effect():
                auth.access_token = "new_access_token"
                auth.token_expires_at = time.time() + 3600
                return "new_access_token"

            mock_get_token.side_effect = mock_get_token_side_effect

            headers = auth.get_auth_headers()

            assert headers["Authorization"] == "Bearer new_access_token"
            mock_get_token.assert_called_once()

    def test_save_config_with_defaults(self):
        """Test saving config with default values."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_path = Path(tmp_dir) / "test_config.yml"
            auth = CLMSAuth(config_path=config_path)

            auth.save_config("test_client", "test_key")

            assert auth.config["client_id"] == "test_client"
            assert auth.config["private_key"] == "test_key"
            assert (
                auth.config["token_endpoint"]
                == "https://land.copernicus.eu/@@oauth2-token"
            )
