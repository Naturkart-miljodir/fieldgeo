"""Tests for login CLI command."""

from unittest.mock import Mock, patch
from click.testing import CliRunner
import tempfile

from alphaearth.cli import cli, login


class TestLoginCommand:
    """Test login CLI command."""

    def setup_method(self):
        """Set up test fixtures."""
        self.runner = CliRunner()

    def test_login_help(self):
        """Test login command help."""
        result = self.runner.invoke(cli, ["login", "--help"])
        assert result.exit_code == 0
        assert "Configure Google Earth Engine authentication" in result.output

    @patch("alphaearth.cli.clear_credentials")
    def test_login_clear_credentials(self, mock_clear):
        """Test clearing credentials."""
        result = self.runner.invoke(login, ["--clear"])

        assert result.exit_code == 0
        assert "Credentials cleared successfully" in result.output
        mock_clear.assert_called_once()

    @patch("alphaearth.cli.load_credentials")
    @patch("alphaearth.cli.save_credentials")
    @patch("ee.Authenticate")
    @patch("ee.Initialize")
    def test_login_oauth_with_project_id(
        self, mock_initialize, mock_authenticate, mock_save, mock_load
    ):
        """Test OAuth login with project ID provided."""
        mock_load.return_value = {"project_id": None}

        result = self.runner.invoke(login, ["--oauth", "--project-id", "test-project"])

        assert result.exit_code == 0
        assert "OAuth authentication successful" in result.output
        assert "Project ID saved: test-project" in result.output
        mock_authenticate.assert_called_once()
        mock_initialize.assert_called_once_with(project="test-project")
        mock_save.assert_called_once_with(project_id="test-project")

    @patch("alphaearth.cli.load_credentials")
    @patch("alphaearth.cli.save_credentials")
    @patch("ee.Authenticate")
    @patch("ee.Initialize")
    def test_login_oauth_with_existing_project(
        self, mock_initialize, mock_authenticate, mock_save, mock_load
    ):
        """Test OAuth login using existing project ID."""
        mock_load.return_value = {"project_id": "existing-project"}

        result = self.runner.invoke(login, ["--oauth"])

        assert result.exit_code == 0
        assert "OAuth authentication successful" in result.output
        mock_initialize.assert_called_once_with(project="existing-project")
        mock_save.assert_called_once_with(project_id="existing-project")

    @patch("alphaearth.cli.load_credentials")
    @patch("alphaearth.cli.save_credentials")
    @patch("ee.Authenticate")
    @patch("ee.Initialize")
    def test_login_oauth_prompt_project_id(
        self, mock_initialize, mock_authenticate, mock_save, mock_load
    ):
        """Test OAuth login with project ID prompt."""
        mock_load.return_value = {"project_id": None}

        result = self.runner.invoke(login, ["--oauth"], input="prompted-project\n")

        assert result.exit_code == 0
        assert "Enter your Google Cloud project ID" in result.output
        mock_initialize.assert_called_once_with(project="prompted-project")
        mock_save.assert_called_once_with(project_id="prompted-project")

    @patch("alphaearth.cli.load_credentials")
    @patch("alphaearth.cli.save_credentials")
    @patch("ee.ServiceAccountCredentials")
    @patch("ee.Initialize")
    def test_login_service_account_with_params(
        self, mock_initialize, mock_service_creds, mock_save, mock_load
    ):
        """Test service account login with all parameters."""
        mock_load.return_value = {"project_id": None}
        mock_credentials = Mock()
        mock_service_creds.return_value = mock_credentials

        with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
            result = self.runner.invoke(
                login,
                [
                    "--project-id",
                    "test-project",
                    "--service-account-email",
                    "test@example.com",
                    "--private-key-file",
                    tmp.name,
                ],
            )

        assert result.exit_code == 0
        assert "Service account authentication successful" in result.output
        assert "Project ID saved: test-project" in result.output
        assert "Service account saved: test@example.com" in result.output

        mock_service_creds.assert_called_once_with("test@example.com", tmp.name)
        mock_initialize.assert_called_once_with(
            credentials=mock_credentials, project="test-project"
        )
        mock_save.assert_called_once_with(
            project_id="test-project",
            service_account_email="test@example.com",
            private_key_file=tmp.name,
        )

    @patch("alphaearth.cli.load_credentials")
    @patch("alphaearth.cli.save_credentials")
    @patch("ee.ServiceAccountCredentials")
    @patch("ee.Initialize")
    def test_login_service_account_with_prompts(
        self, mock_initialize, mock_service_creds, mock_save, mock_load
    ):
        """Test service account login with prompts for missing parameters."""
        mock_load.return_value = {}
        mock_credentials = Mock()
        mock_service_creds.return_value = mock_credentials

        with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
            # Provide service account email to trigger service account flow,
            # but let other params be prompted
            result = self.runner.invoke(
                login,
                ["--service-account-email", "test@example.com"],
                input=f"{tmp.name}\ntest-project\n",
            )

        assert result.exit_code == 0
        assert "Enter path to private key JSON file" in result.output
        assert "Enter Google Cloud project ID" in result.output
        mock_save.assert_called_once_with(
            project_id="test-project",
            service_account_email="test@example.com",
            private_key_file=tmp.name,
        )

    @patch("alphaearth.cli.load_credentials")
    @patch("alphaearth.cli.save_credentials")
    @patch("ee.ServiceAccountCredentials")
    @patch("ee.Initialize")
    def test_login_service_account_with_existing_project(
        self, mock_initialize, mock_service_creds, mock_save, mock_load
    ):
        """Test service account login using existing project ID."""
        mock_load.return_value = {"project_id": "existing-project"}
        mock_credentials = Mock()
        mock_service_creds.return_value = mock_credentials

        with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
            result = self.runner.invoke(
                login,
                [
                    "--service-account-email",
                    "test@example.com",
                    "--private-key-file",
                    tmp.name,
                ],
            )

        assert result.exit_code == 0
        assert "existing-project" in result.output
        mock_initialize.assert_called_once_with(
            credentials=mock_credentials, project="existing-project"
        )

    @patch("alphaearth.cli.load_credentials")
    @patch("ee.Authenticate")
    def test_login_oauth_authentication_failure(self, mock_authenticate, mock_load):
        """Test OAuth authentication failure."""
        mock_load.return_value = {"project_id": None}
        mock_authenticate.side_effect = Exception("Auth failed")

        result = self.runner.invoke(login, ["--oauth"], input="test-project\n")

        assert result.exit_code == 1
        assert "Error: Authentication failed - Auth failed" in result.output

    @patch("alphaearth.cli.load_credentials")
    @patch("ee.ServiceAccountCredentials")
    def test_login_service_account_authentication_failure(
        self, mock_service_creds, mock_load
    ):
        """Test service account authentication failure."""
        mock_load.return_value = {"project_id": None}
        mock_service_creds.side_effect = Exception("Invalid key")

        with tempfile.NamedTemporaryFile(suffix=".json") as tmp:
            result = self.runner.invoke(
                login,
                [
                    "--project-id",
                    "test-project",
                    "--service-account-email",
                    "test@example.com",
                    "--private-key-file",
                    tmp.name,
                ],
            )

        assert result.exit_code == 1
        assert "Error: Authentication failed - Invalid key" in result.output

    def test_login_service_account_file_not_found(self):
        """Test service account login with non-existent key file."""
        result = self.runner.invoke(
            login,
            [
                "--project-id",
                "test-project",
                "--service-account-email",
                "test@example.com",
                "--private-key-file",
                "/nonexistent/key.json",
            ],
        )

        assert result.exit_code == 2  # Click validation error
        assert "does not exist" in result.output
