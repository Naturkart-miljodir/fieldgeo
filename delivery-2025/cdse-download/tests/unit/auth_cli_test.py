"""Comprehensive tests for authentication CLI commands."""

import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest
from click.testing import CliRunner

from cdse_download.auth_cli import auth_cli
from cdse_download.exceptions import (
    CDSEAuthenticationError,
    CDSEInvalidCredentialsError,
)


@pytest.fixture
def cli_runner():
    """Create CLI runner for testing."""
    return CliRunner()


@pytest.fixture
def mock_context():
    """Create mock click context."""
    return {"config_manager": Mock()}


class TestAuthCLI:
    """Test auth CLI commands."""

    @patch("cdse_download.auth_cli.CDSEAuth")
    @patch("cdse_download.auth_cli.asyncio.run")
    def test_login_success(
        self, mock_asyncio_run, mock_auth_class, cli_runner, mock_context
    ):
        """Test successful login."""
        # Setup mocks
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_asyncio_run.return_value = "test_token"
        mock_auth.is_token_valid.return_value = True

        # Test login command
        result = cli_runner.invoke(
            auth_cli, ["login", "-u", "testuser", "-p", "testpass"], obj=mock_context
        )

        assert result.exit_code == 0
        assert "Authentication successful!" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_status_with_credentials(self, mock_auth_class, cli_runner, mock_context):
        """Test status command with credentials."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_auth._credentials = Mock()
        mock_auth._credentials.username = "testuser"
        mock_auth.is_token_valid.return_value = True

        # Test status command
        result = cli_runner.invoke(auth_cli, ["status"], obj=mock_context)

        assert result.exit_code == 0
        assert "Credentials configured for user: testuser" in result.output
        assert "Valid authentication token available" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_status_no_credentials(self, mock_auth_class, cli_runner, mock_context):
        """Test status with no credentials."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_auth._credentials = None
        mock_auth.is_token_valid.return_value = False

        # Test status command
        result = cli_runner.invoke(auth_cli, ["status"], obj=mock_context)

        assert result.exit_code == 0
        assert "No credentials configured" in result.output
        assert "No valid authentication token" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_logout_all(self, mock_auth_class, cli_runner, mock_context):
        """Test logout all tokens."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_auth.is_token_valid.return_value = False

        # Test logout command
        result = cli_runner.invoke(
            auth_cli, ["logout", "--all", "--yes"], obj=mock_context
        )

        assert result.exit_code == 0
        assert "All cached tokens cleared" in result.output
        mock_auth.clear_token_cache.assert_called_once()

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_config_show(self, mock_auth_class, cli_runner, mock_context):
        """Test config show command."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_auth._credentials = Mock()
        mock_auth._credentials.username = "testuser"
        mock_auth._credentials.password = "testpass"
        mock_auth._credentials.client_id = None
        mock_auth._credentials.client_secret = None
        mock_auth.token_url = "https://example.com/token"
        mock_auth.userinfo_url = "https://example.com/userinfo"
        mock_auth._auth_config = Mock()
        mock_auth._auth_config.token_cache_dir = "/home/user/.cdse/tokens"

        # Test config show command
        result = cli_runner.invoke(auth_cli, ["config", "--show"], obj=mock_context)

        assert result.exit_code == 0
        assert "CDSE Authentication Configuration" in result.output
        assert "Username: testuser" in result.output
        assert "Token URL: https://example.com/token" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    @patch("cdse_download.auth_cli.asyncio.run")
    def test_login_with_invalid_credentials(
        self, mock_asyncio_run, mock_auth_class, cli_runner, mock_context
    ):
        """Test login with invalid credentials."""
        # Setup mocks
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_asyncio_run.side_effect = CDSEInvalidCredentialsError(
            "Invalid credentials"
        )

        # Test login command
        result = cli_runner.invoke(
            auth_cli, ["login", "-u", "baduser", "-p", "badpass"], obj=mock_context
        )

        assert result.exit_code == 1
        assert "Authentication failed: Invalid credentials" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    @patch("cdse_download.auth_cli.asyncio.run")
    def test_login_with_auth_error(
        self, mock_asyncio_run, mock_auth_class, cli_runner, mock_context
    ):
        """Test login with authentication error."""
        # Setup mocks
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_asyncio_run.side_effect = CDSEAuthenticationError("Network error")

        # Test login command
        result = cli_runner.invoke(
            auth_cli, ["login", "-u", "testuser", "-p", "testpass"], obj=mock_context
        )

        assert result.exit_code == 1
        assert "Authentication failed: Network error" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    @patch("cdse_download.auth_cli.asyncio.run")
    def test_login_test_mode(
        self, mock_asyncio_run, mock_auth_class, cli_runner, mock_context
    ):
        """Test login in test mode (no caching)."""
        # Setup mocks
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_asyncio_run.return_value = "test_token"

        # Test login command in test mode
        result = cli_runner.invoke(
            auth_cli,
            ["login", "-u", "testuser", "-p", "testpass", "--test"],
            obj=mock_context,
        )

        assert result.exit_code == 0
        assert "Test authentication successful!" in result.output
        assert "No token cached due to --test flag" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    @patch("cdse_download.auth_cli.asyncio.run")
    def test_login_with_save_env(
        self, mock_asyncio_run, mock_auth_class, cli_runner, mock_context
    ):
        """Test login with save environment variables option."""
        # Setup mocks
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_asyncio_run.return_value = "test_token"
        mock_auth.is_token_valid.return_value = True

        # Test login command with save-env flag
        result = cli_runner.invoke(
            auth_cli,
            ["login", "-u", "testuser", "-p", "testpass", "--save-env"],
            obj=mock_context,
        )

        assert result.exit_code == 0
        assert "export CDSE_USERNAME='testuser'" in result.output
        assert "export CDSE_PASSWORD='testpass'" in result.output
        assert "export COPERNICUS_USER='testuser'" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    @patch("cdse_download.auth_cli.asyncio.run")
    def test_login_token_validation_success(
        self, mock_asyncio_run, mock_auth_class, cli_runner, mock_context
    ):
        """Test login with successful token validation."""
        # Setup mocks
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_asyncio_run.side_effect = [
            "test_token",
            True,
        ]  # authenticate then validate
        mock_auth.is_token_valid.return_value = True

        # Test login command
        result = cli_runner.invoke(
            auth_cli, ["login", "-u", "testuser", "-p", "testpass"], obj=mock_context
        )

        assert result.exit_code == 0
        assert "Token validation successful!" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    @patch("cdse_download.auth_cli.asyncio.run")
    def test_login_token_validation_failed(
        self, mock_asyncio_run, mock_auth_class, cli_runner, mock_context
    ):
        """Test login with failed token validation."""
        # Setup mocks
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_asyncio_run.side_effect = [
            "test_token",
            False,
        ]  # authenticate then validate
        mock_auth.is_token_valid.return_value = True

        # Test login command
        result = cli_runner.invoke(
            auth_cli, ["login", "-u", "testuser", "-p", "testpass"], obj=mock_context
        )

        assert result.exit_code == 0
        assert "Token validation failed" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    @patch("cdse_download.auth_cli.asyncio.run")
    def test_status_verbose(
        self, mock_asyncio_run, mock_auth_class, cli_runner, mock_context
    ):
        """Test status command in verbose mode."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_auth._credentials = Mock()
        mock_auth._credentials.username = "testuser"
        mock_auth.is_token_valid.return_value = True
        mock_auth._auth_config = Mock()
        mock_auth._auth_config.token_cache_dir = Path("/tmp/tokens")
        mock_asyncio_run.return_value = True

        # Mock cache directory
        with (
            patch("pathlib.Path.exists") as mock_exists,
            patch("pathlib.Path.glob") as mock_glob,
            patch("os.getenv") as mock_getenv,
        ):
            mock_exists.return_value = True
            mock_glob.return_value = [Path("token1.json"), Path("token2.json")]
            mock_getenv.side_effect = (
                lambda key: "set_value" if key == "CDSE_USERNAME" else None
            )

            # Test status command in verbose mode
            result = cli_runner.invoke(
                auth_cli, ["status", "--verbose"], obj=mock_context
            )

            assert result.exit_code == 0
            assert "Token cache directory:" in result.output
            assert "Cached token files: 2" in result.output
            assert "Environment Variables:" in result.output
            assert "Token validation successful" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_logout_current_user(self, mock_auth_class, cli_runner, mock_context):
        """Test logout for current user."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_auth._current_cache_identifier = "user_testuser"
        mock_auth.is_token_valid.return_value = False

        # Test logout command
        result = cli_runner.invoke(auth_cli, ["logout", "--yes"], obj=mock_context)

        assert result.exit_code == 0
        assert "Current user token cleared" in result.output
        mock_auth._clear_token_cache.assert_called_once_with("user_testuser")

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_logout_no_active_session(self, mock_auth_class, cli_runner, mock_context):
        """Test logout with no active session."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_auth._current_cache_identifier = None
        mock_auth._credentials = None
        mock_auth.is_token_valid.return_value = False

        # Test logout command
        result = cli_runner.invoke(auth_cli, ["logout", "--yes"], obj=mock_context)

        assert result.exit_code == 0
        assert "No active session or configured user found" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_config_set_username_warning(
        self, mock_auth_class, cli_runner, mock_context
    ):
        """Test config command with username setting (should warn)."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth

        # Test config command
        result = cli_runner.invoke(
            auth_cli, ["config", "--set-username", "newuser"], obj=mock_context
        )

        assert result.exit_code == 0
        assert "Setting username via command line" in result.output
        assert "Consider using CDSE_USERNAME environment variable" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_config_set_password_warning(
        self, mock_auth_class, cli_runner, mock_context
    ):
        """Test config command with password setting (should warn)."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth

        # Test config command
        result = cli_runner.invoke(
            auth_cli, ["config", "--set-password", "newpass"], obj=mock_context
        )

        assert result.exit_code == 0
        assert (
            "WARNING: Setting password via command line is insecure!" in result.output
        )
        assert "Use CDSE_PASSWORD environment variable instead:" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_config_set_token_cache_dir(
        self, mock_auth_class, cli_runner, mock_context
    ):
        """Test config command with token cache directory setting."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth

        # Test config command
        result = cli_runner.invoke(
            auth_cli,
            ["config", "--token-cache-dir", "/new/cache/dir"],
            obj=mock_context,
        )

        assert result.exit_code == 0
        assert (
            "To set token cache directory, use environment variable:" in result.output
        )
        assert "export CDSE_TOKEN_CACHE_DIR='/new/cache/dir'" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_config_no_changes(self, mock_auth_class, cli_runner, mock_context):
        """Test config command with no changes specified."""
        # Setup mock
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth

        # Test config command
        result = cli_runner.invoke(auth_cli, ["config"], obj=mock_context)

        assert result.exit_code == 0
        assert "No configuration changes specified" in result.output
        assert "Use environment variables to configure authentication:" in result.output

    def test_auth_help(self, cli_runner):
        """Test auth help command."""
        result = cli_runner.invoke(auth_cli, ["--help"])

        assert result.exit_code == 0
        assert "Manage CDSE authentication" in result.output
        assert "login" in result.output
        assert "status" in result.output
        assert "logout" in result.output
        assert "config" in result.output

    def test_login_help(self, cli_runner):
        """Test login command help."""
        result = cli_runner.invoke(auth_cli, ["login", "--help"])

        assert result.exit_code == 0
        assert "Interactive authentication setup" in result.output
        assert "--username" in result.output
        assert "--password" in result.output
        assert "--save-env" in result.output
        assert "--test" in result.output

    def test_status_help(self, cli_runner):
        """Test status command help."""
        result = cli_runner.invoke(auth_cli, ["status", "--help"])

        assert result.exit_code == 0
        assert "Check current authentication status" in result.output
        assert "--verbose" in result.output

    def test_logout_help(self, cli_runner):
        """Test logout command help."""
        result = cli_runner.invoke(auth_cli, ["logout", "--help"])

        assert result.exit_code == 0
        assert "Clear cached authentication tokens" in result.output
        assert "--all" in result.output

    def test_config_help(self, cli_runner):
        """Test config command help."""
        result = cli_runner.invoke(auth_cli, ["config", "--help"])

        assert result.exit_code == 0
        assert "Configure authentication settings" in result.output
        assert "--show" in result.output
        assert "--set-username" in result.output
        assert "--token-cache-dir" in result.output


class TestAuthCLIErrorHandling:
    """Test error handling in auth CLI commands."""

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_status_exception_handling(self, mock_auth_class, cli_runner, mock_context):
        """Test status command exception handling."""
        # Setup mock to raise exception
        mock_auth_class.side_effect = Exception("Unexpected error")

        # Test status command
        result = cli_runner.invoke(auth_cli, ["status"], obj=mock_context)

        assert result.exit_code == 1
        assert "Error checking authentication status:" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_logout_exception_handling(self, mock_auth_class, cli_runner, mock_context):
        """Test logout command exception handling."""
        # Setup mock to raise exception
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_auth.clear_token_cache.side_effect = Exception("Cache error")

        # Test logout command
        result = cli_runner.invoke(
            auth_cli, ["logout", "--all", "--yes"], obj=mock_context
        )

        assert result.exit_code == 1
        assert "Error during logout:" in result.output

    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_config_exception_handling(self, mock_auth_class, cli_runner, mock_context):
        """Test config command exception handling."""
        # Setup mock to raise exception
        mock_auth_class.side_effect = Exception("Config error")

        # Test config command
        result = cli_runner.invoke(auth_cli, ["config", "--show"], obj=mock_context)

        assert result.exit_code == 1
        assert "Error managing configuration:" in result.output
