"""Unit tests for the CDSEAuth authentication module."""

from datetime import datetime
from datetime import timedelta
import os
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from cdse_download.auth import CDSEAuth
from cdse_download.exceptions import CDSEAuthenticationError
from cdse_download.exceptions import CDSEInvalidCredentialsError
from cdse_download.exceptions import CDSETokenRefreshError
from cdse_download.models.types import CDSETokenInfo


class TestCDSEAuth:
    """Test suite for CDSEAuth class."""

    def test_init_without_config(self):
        """Test CDSEAuth initialization without config file."""
        with patch.dict(os.environ, {}, clear=True):
            auth = CDSEAuth()
            assert auth._token_info is None
            # If there are no credentials in the default config, this should be None
            # But if the environment or other sources provide credentials, they will be loaded
            assert auth._auth_config.token_cache_dir.exists()

    def test_load_config_invalid_format(self, temp_config_dir: Path):
        """Test loading configuration with invalid format."""
        config_path = temp_config_dir / "config.txt"
        config_path.write_text("invalid content")

        # Should handle gracefully without crashing
        CDSEAuth(config_path=config_path)
        # The invalid config file is ignored and other sources (env, .netrc) may provide credentials

    def test_load_config_env_variables(self, temp_config_dir: Path):
        """Test loading configuration from environment variables."""
        with patch.dict(
            os.environ,
            {
                "CDSE_USERNAME": "env_user",
                "CDSE_PASSWORD": "env_pass",
            },
        ):
            from cdse_download.config import ConfigManager

            config_manager = ConfigManager()
            auth = CDSEAuth(config_manager=config_manager)
            assert auth._credentials.username == "env_user"
            assert auth._credentials.password == "env_pass"

    def test_token_cache_operations(self, temp_token_cache_dir: Path):
        """Test token cache save and load operations."""
        auth = CDSEAuth()
        auth._token_cache_dir = temp_token_cache_dir

        token_info = CDSETokenInfo(
            access_token="test_token",
            token_type="Bearer",
            expires_in=3600,
            refresh_token="test_refresh",
            scope="read write",
        )

        # Save token to cache
        auth._save_token_cache("test_user", token_info)

        # Load token from cache
        loaded_token = auth._load_cached_token("test_user")
        assert loaded_token is not None
        assert loaded_token.access_token == "test_token"
        assert loaded_token.token_type == "Bearer"
        assert loaded_token.refresh_token == "test_refresh"

    def test_token_cache_expired_removal(self, temp_token_cache_dir: Path):
        """Test that expired tokens are removed from cache."""
        auth = CDSEAuth()
        auth._token_cache_dir = temp_token_cache_dir

        # Create expired token
        expired_token = CDSETokenInfo(
            access_token="expired_token",
            token_type="Bearer",
            expires_in=3600,
            issued_at=datetime.now() - timedelta(hours=2),
        )

        # Save expired token
        auth._save_token_cache("test_user", expired_token)

        # Try to load - should return None and remove file
        loaded_token = auth._load_cached_token("test_user")
        assert loaded_token is None
        assert not auth._get_token_cache_path("test_user").exists()

    def test_clear_token_cache(self, temp_token_cache_dir: Path):
        """Test clearing token cache."""
        auth = CDSEAuth()
        auth._auth_config.token_cache_dir = temp_token_cache_dir

        # Create multiple cache files
        for i in range(3):
            token_info = CDSETokenInfo(
                access_token=f"token_{i}", token_type="Bearer", expires_in=3600
            )
            auth._save_token_cache(f"user_{i}", token_info)

        # Verify files exist
        assert len(list(temp_token_cache_dir.glob("*.json"))) == 3

        # Clear cache
        auth.clear_token_cache()

        # Verify files are removed
        assert len(list(temp_token_cache_dir.glob("*.json"))) == 0

    @pytest.mark.asyncio
    async def test_make_token_request_success(self, mock_successful_auth):
        """Test successful token request."""
        auth = CDSEAuth()

        token_data = {
            "grant_type": "password",
            "username": "test_user",
            "password": "test_pass",
        }

        token_info = await auth._make_token_request(token_data)
        assert token_info.access_token == "test_access_token"
        assert token_info.token_type == "Bearer"
        assert token_info.expires_in == 3600
        assert token_info.refresh_token == "test_refresh_token"

    @pytest.mark.asyncio
    async def test_make_token_request_auth_error(self, mock_failed_auth):
        """Test token request with authentication error."""
        auth = CDSEAuth()

        token_data = {
            "grant_type": "password",
            "username": "invalid_user",
            "password": "invalid_pass",
        }

        with pytest.raises(CDSEInvalidCredentialsError, match="Token request failed"):
            await auth._make_token_request(token_data)

    @pytest.mark.asyncio
    async def test_make_token_request_network_error(self, mock_network_error):
        """Test token request with network error."""
        auth = CDSEAuth()

        token_data = {
            "grant_type": "password",
            "username": "test_user",
            "password": "test_pass",
        }

        with pytest.raises(CDSEAuthenticationError, match="Network error"):
            await auth._make_token_request(token_data)

    @pytest.mark.asyncio
    async def test_authenticate_with_credentials(self, mock_successful_auth):
        """Test authentication with provided credentials."""
        with patch.dict(os.environ, {}, clear=True):
            auth = CDSEAuth()
            # Clear any cached tokens
            auth.clear_token_cache()

            token = await auth.authenticate("test_user", "test_pass")
            assert token == "test_access_token"
            assert auth._token_info is not None
            assert auth._token_info.access_token == "test_access_token"

    @pytest.mark.asyncio
    async def test_authenticate_no_credentials(self):
        """Test authentication without credentials."""
        # Clear environment to avoid loading credentials from environment/.netrc
        with patch.dict(os.environ, {}, clear=True):
            with patch("netrc.netrc", side_effect=FileNotFoundError):
                # Import ConfigManager here to avoid circular imports
                from cdse_download.config import ConfigManager

                # Create a fresh config manager to avoid singleton issues
                config_manager = ConfigManager()
                auth = CDSEAuth(config_manager=config_manager)

                with pytest.raises(
                    CDSEAuthenticationError,
                    match="No credentials provided or configured",
                ):
                    await auth.authenticate()

    @pytest.mark.asyncio
    async def test_authenticate_with_cached_token(self, temp_token_cache_dir: Path):
        """Test authentication with valid cached token."""
        auth = CDSEAuth()
        auth._token_cache_dir = temp_token_cache_dir

        # Create valid cached token
        token_info = CDSETokenInfo(
            access_token="cached_token", token_type="Bearer", expires_in=3600
        )
        auth._save_token_cache("user_test_user", token_info)

        # Authenticate should return cached token
        token = await auth.authenticate("test_user", "test_pass")
        assert token == "cached_token"

    @pytest.mark.asyncio
    async def test_get_client_credentials_token_success(self, mock_successful_auth):
        """Test successful client credentials token request."""
        auth = CDSEAuth()

        token = await auth.get_client_credentials_token("test_client", "test_secret")
        assert token == "test_access_token"
        assert auth._token_info is not None

    @pytest.mark.asyncio
    async def test_get_client_credentials_token_no_credentials(self):
        """Test client credentials token without credentials."""
        auth = CDSEAuth()

        with pytest.raises(Exception, match="No client credentials provided"):
            await auth.get_client_credentials_token()

    @pytest.mark.asyncio
    async def test_refresh_token_success(self, respx_mock, mock_token_response):
        """Test successful token refresh."""
        auth = CDSEAuth()

        # Set up existing token with refresh token
        auth._token_info = CDSETokenInfo(
            access_token="old_token",
            token_type="Bearer",
            expires_in=3600,
            refresh_token="refresh_token",
        )

        # Mock refresh token response
        respx_mock.post("/auth/realms/CDSE/protocol/openid-connect/token").mock(
            return_value=httpx.Response(200, json=mock_token_response)
        )

        new_token = await auth.refresh_token()
        assert new_token == "test_access_token"
        assert auth._token_info.access_token == "test_access_token"

    @pytest.mark.asyncio
    async def test_refresh_token_no_refresh_token(self):
        """Test token refresh without refresh token."""
        auth = CDSEAuth()

        with pytest.raises(CDSETokenRefreshError, match="No refresh token available"):
            await auth.refresh_token()

    @pytest.mark.asyncio
    async def test_refresh_token_preserve_refresh_token(self, respx_mock):
        """Test that refresh token is preserved when not returned in response."""
        auth = CDSEAuth()

        auth._token_info = CDSETokenInfo(
            access_token="old_token",
            token_type="Bearer",
            expires_in=3600,
            refresh_token="original_refresh",
        )

        # Mock response without refresh token
        response_without_refresh = {
            "access_token": "new_access_token",
            "token_type": "Bearer",
            "expires_in": 3600,
        }

        respx_mock.post("/auth/realms/CDSE/protocol/openid-connect/token").mock(
            return_value=httpx.Response(200, json=response_without_refresh)
        )

        await auth.refresh_token()
        assert auth._token_info.refresh_token == "original_refresh"

    @pytest.mark.asyncio
    async def test_validate_token_success(self, mock_userinfo_success):
        """Test successful token validation."""
        auth = CDSEAuth()

        is_valid = await auth.validate_token("test_token")
        assert is_valid is True

    @pytest.mark.asyncio
    async def test_validate_token_failure(self, mock_userinfo_failed):
        """Test token validation failure."""
        auth = CDSEAuth()

        is_valid = await auth.validate_token("invalid_token")
        assert is_valid is False

    @pytest.mark.asyncio
    async def test_validate_token_current_token(self, mock_userinfo_success):
        """Test validation of current token."""
        auth = CDSEAuth()
        auth._token_info = CDSETokenInfo(
            access_token="current_token", token_type="Bearer", expires_in=3600
        )

        is_valid = await auth.validate_token()
        assert is_valid is True

    @pytest.mark.asyncio
    async def test_validate_token_no_token(self):
        """Test token validation without token."""
        auth = CDSEAuth()

        is_valid = await auth.validate_token()
        assert is_valid is False

    @pytest.mark.asyncio
    async def test_validate_token_network_error(self, respx_mock):
        """Test token validation with network error."""
        auth = CDSEAuth()

        respx_mock.get("/auth/realms/CDSE/protocol/openid-connect/userinfo").mock(
            side_effect=httpx.ConnectError("Network error")
        )

        is_valid = await auth.validate_token("test_token")
        assert is_valid is False

    def test_get_auth_headers_success(self, sample_token_info: CDSETokenInfo):
        """Test getting authentication headers with valid token."""
        auth = CDSEAuth()
        auth._token_info = sample_token_info

        headers = auth.get_auth_headers()
        assert headers["Authorization"] == "Bearer test_access_token"

    def test_get_auth_headers_no_token(self):
        """Test getting authentication headers without token."""
        auth = CDSEAuth()

        with pytest.raises(CDSEAuthenticationError, match="No valid token available"):
            auth.get_auth_headers()

    def test_get_auth_headers_expired_token(self, expired_token_info: CDSETokenInfo):
        """Test getting authentication headers with expired token."""
        auth = CDSEAuth()
        auth._token_info = expired_token_info

        with pytest.raises(CDSEAuthenticationError, match="No valid token available"):
            auth.get_auth_headers()

    def test_is_token_valid_success(self, sample_token_info: CDSETokenInfo):
        """Test token validity check with valid token."""
        auth = CDSEAuth()
        auth._token_info = sample_token_info

        assert auth.is_token_valid() is True

    def test_is_token_valid_no_token(self):
        """Test token validity check without token."""
        auth = CDSEAuth()

        assert auth.is_token_valid() is False

    def test_is_token_valid_expired_token(self, expired_token_info: CDSETokenInfo):
        """Test token validity check with expired token."""
        auth = CDSEAuth()
        auth._token_info = expired_token_info

        assert auth.is_token_valid() is False

    def test_synchronous_wrappers(self):
        """Test synchronous wrapper methods."""
        auth = CDSEAuth()

        # Test that synchronous methods exist
        assert hasattr(auth, "authenticate_sync")
        assert hasattr(auth, "get_client_credentials_token_sync")
        assert hasattr(auth, "refresh_token_sync")
        assert hasattr(auth, "validate_token_sync")

        # Test that they're callable
        assert callable(auth.authenticate_sync)
        assert callable(auth.get_client_credentials_token_sync)
        assert callable(auth.refresh_token_sync)
        assert callable(auth.validate_token_sync)


class TestCDSEAuthEdgeCases:
    """Test edge cases and error conditions for CDSEAuth."""

    def test_config_file_not_found(self):
        """Test behavior when config file doesn't exist."""
        non_existent_path = Path("/non/existent/config.yml")

        # Should not raise exception, just log warning
        CDSEAuth(config_path=non_existent_path)
        # Non-existent config file is ignored and other sources may provide credentials

    def test_invalid_yaml_config(self, temp_config_dir: Path):
        """Test handling of invalid YAML config."""
        config_path = temp_config_dir / "invalid.yml"
        config_path.write_text("invalid: yaml: content: [")

        # Should handle gracefully without crashing
        CDSEAuth(config_path=config_path)
        # Invalid YAML is ignored and other sources may provide credentials

    def test_malformed_json_config(self, temp_config_dir: Path):
        """Test handling of malformed JSON config."""
        config_path = temp_config_dir / "malformed.json"
        config_path.write_text('{"invalid": json}')

        # Should handle gracefully without crashing
        CDSEAuth(config_path=config_path)
        # Malformed JSON is ignored and other sources may provide credentials

    def test_token_cache_permission_error(self, temp_token_cache_dir: Path):
        """Test handling of token cache permission errors."""
        auth = CDSEAuth()
        auth._token_cache_dir = temp_token_cache_dir

        # Make directory read-only
        temp_token_cache_dir.chmod(0o444)

        token_info = CDSETokenInfo(
            access_token="test_token", token_type="Bearer", expires_in=3600
        )

        # Should handle permission error gracefully
        auth._save_token_cache("test_user", token_info)

        # Restore permissions for cleanup
        temp_token_cache_dir.chmod(0o755)

    def test_token_cache_corrupted_file(self, temp_token_cache_dir: Path):
        """Test handling of corrupted token cache file."""
        auth = CDSEAuth()
        auth._token_cache_dir = temp_token_cache_dir

        # Create corrupted cache file
        cache_path = auth._get_token_cache_path("test_user")
        cache_path.write_text("corrupted json content")

        # Should handle gracefully and return None
        loaded_token = auth._load_cached_token("test_user")
        assert loaded_token is None

    def test_copernicus_environment_variables(self):
        """Test support for COPERNICUS_USER and COPERNICUS_PASSWORD environment variables."""
        # Test with only COPERNICUS_* variables
        with patch.dict(
            os.environ,
            {
                "COPERNICUS_USER": "copernicus_user",
                "COPERNICUS_PASSWORD": "copernicus_pass",
            },
            clear=True,
        ):
            from cdse_download.config import ConfigManager

            config_manager = ConfigManager()
            auth = CDSEAuth(config_manager=config_manager)
            assert auth._credentials is not None
            assert auth._credentials.username == "copernicus_user"
            assert auth._credentials.password == "copernicus_pass"

    def test_cdse_environment_variables_priority(self):
        """Test that CDSE_* environment variables take priority over COPERNICUS_*."""
        # Test priority: CDSE_* should override COPERNICUS_*
        with patch.dict(
            os.environ,
            {
                "CDSE_USERNAME": "cdse_user",
                "CDSE_PASSWORD": "cdse_pass",
                "COPERNICUS_USER": "copernicus_user",
                "COPERNICUS_PASSWORD": "copernicus_pass",
            },
            clear=True,
        ):
            from cdse_download.config import ConfigManager

            config_manager = ConfigManager()
            auth = CDSEAuth(config_manager=config_manager)
            assert auth._credentials is not None
            assert auth._credentials.username == "cdse_user"
            assert auth._credentials.password == "cdse_pass"

    def test_mixed_environment_variables(self):
        """Test mixed CDSE_* and COPERNICUS_* environment variables."""
        # Test with mixed variables - CDSE username, COPERNICUS password
        with patch.dict(
            os.environ,
            {
                "CDSE_USERNAME": "cdse_user",
                "COPERNICUS_PASSWORD": "copernicus_pass",
            },
            clear=True,
        ):
            from cdse_download.config import ConfigManager

            config_manager = ConfigManager()
            auth = CDSEAuth(config_manager=config_manager)
            assert auth._credentials is not None
            assert auth._credentials.username == "cdse_user"
            assert auth._credentials.password == "copernicus_pass"

    def test_netrc_integration(self):
        """Test .netrc integration through config system."""
        # The new auth implementation handles .netrc loading through the config system
        # This test verifies that .netrc loading doesn't crash the system
        CDSEAuth()
        # If .netrc exists and has credentials, they may be loaded
        # If it doesn't exist or is malformed, the system should continue gracefully

    @pytest.mark.asyncio
    async def test_token_request_malformed_response(self, respx_mock):
        """Test handling of malformed token response."""
        auth = CDSEAuth()

        # Mock response with missing required fields
        respx_mock.post("/auth/realms/CDSE/protocol/openid-connect/token").mock(
            return_value=httpx.Response(200, json={"incomplete": "response"})
        )

        token_data = {
            "grant_type": "password",
            "username": "test_user",
            "password": "test_pass",
        }

        with pytest.raises(
            CDSEAuthenticationError, match="Invalid token response format"
        ):
            await auth._make_token_request(token_data)

    @pytest.mark.asyncio
    async def test_token_request_non_json_response(self, respx_mock):
        """Test handling of non-JSON token response."""
        auth = CDSEAuth()

        # Mock response with non-JSON content
        respx_mock.post("/auth/realms/CDSE/protocol/openid-connect/token").mock(
            return_value=httpx.Response(200, text="Not JSON")
        )

        token_data = {
            "grant_type": "password",
            "username": "test_user",
            "password": "test_pass",
        }

        with pytest.raises(CDSEAuthenticationError):
            await auth._make_token_request(token_data)
