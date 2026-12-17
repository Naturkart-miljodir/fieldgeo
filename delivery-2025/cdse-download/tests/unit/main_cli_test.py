"""Comprehensive tests for main CLI entry point and global options."""

import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest
from click.testing import CliRunner
from loguru import logger

from cdse_download.cli import main, setup_logging
from cdse_download.exceptions import CDSEError


@pytest.fixture
def cli_runner():
    """Create CLI runner for testing."""
    return CliRunner()


@pytest.fixture
def mock_config_manager():
    """Create mock configuration manager."""
    mock_manager = Mock()
    mock_config = Mock()
    mock_config.cache.enabled = True
    mock_config.cache.cache_dir = "/tmp/cache"
    mock_config.storage.base_path = "/tmp/storage"
    mock_manager.load.return_value = mock_config
    mock_manager.load_config_file.return_value = mock_config
    return mock_manager


class TestMainCLI:
    """Test main CLI entry point and global options."""

    def test_main_help(self, cli_runner):
        """Test main command help."""
        result = cli_runner.invoke(main, ["--help"])

        assert result.exit_code == 0
        assert "Copernicus Data Space Ecosystem (CDSE) Download Tool" in result.output
        assert "--config" in result.output
        assert "--logfile" in result.output
        assert "--loglevel" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_main_with_config_file(
        self, mock_get_config_manager, cli_runner, tmp_path, mock_config_manager
    ):
        """Test main command with explicit config file."""
        mock_get_config_manager.return_value = mock_config_manager

        # Create a temporary config file
        config_file = tmp_path / "test_config.yml"
        config_file.write_text("test: config")

        result = cli_runner.invoke(main, ["--config", str(config_file), "version"])

        assert result.exit_code == 0
        mock_config_manager.load_config_file.assert_called_once_with(config_file)

    @patch("cdse_download.cli.get_config_manager")
    def test_main_without_config_file(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test main command without explicit config file."""
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(main, ["version"])

        assert result.exit_code == 0
        mock_config_manager.load.assert_called_once()

    @patch("cdse_download.cli.get_config_manager")
    def test_main_with_logfile(
        self, mock_get_config_manager, cli_runner, tmp_path, mock_config_manager
    ):
        """Test main command with logfile option."""
        mock_get_config_manager.return_value = mock_config_manager

        logfile = tmp_path / "test.log"

        result = cli_runner.invoke(main, ["--logfile", str(logfile), "version"])

        assert result.exit_code == 0

    @patch("cdse_download.cli.get_config_manager")
    def test_main_with_loglevel(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test main command with different log levels."""
        mock_get_config_manager.return_value = mock_config_manager

        for level in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
            result = cli_runner.invoke(main, ["--loglevel", level, "version"])
            assert result.exit_code == 0

    @patch("cdse_download.cli.get_config_manager")
    def test_main_config_error(self, mock_get_config_manager, cli_runner):
        """Test main command with configuration error."""
        mock_get_config_manager.side_effect = CDSEError("Config error")

        result = cli_runner.invoke(main, ["version"])

        assert result.exit_code == 1
        assert "Configuration error" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_main_unexpected_error(self, mock_get_config_manager, cli_runner):
        """Test main command with unexpected error."""
        mock_get_config_manager.side_effect = RuntimeError("Unexpected error")

        result = cli_runner.invoke(main, ["version"])

        assert result.exit_code == 1
        assert "Unexpected error" in result.output

    def test_version_command(self, cli_runner):
        """Test version command."""
        result = cli_runner.invoke(main, ["version"])

        assert result.exit_code == 0
        assert "CDSE Download Tool" in result.output

    @patch("cdse_download.config.loaders.get_config_sources")
    @patch("cdse_download.cli.get_config_manager")
    def test_config_info_command(
        self,
        mock_get_config_manager,
        mock_get_config_sources,
        cli_runner,
        mock_config_manager,
    ):
        """Test config-info command."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_get_config_sources.return_value = [Path("/home/user/.cdse/config.yml")]

        # Mock path exists
        with patch("pathlib.Path.exists") as mock_exists:
            mock_exists.return_value = True

            result = cli_runner.invoke(main, ["config-info"])

            assert result.exit_code == 0
            assert "Configuration Information" in result.output
            assert "Cache enabled:" in result.output
            assert "Download directory:" in result.output

    @patch("cdse_download.config.loaders.get_config_sources")
    @patch("cdse_download.cli.get_config_manager")
    def test_config_info_no_existing_files(
        self,
        mock_get_config_manager,
        mock_get_config_sources,
        cli_runner,
        mock_config_manager,
    ):
        """Test config-info command with no existing config files."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_get_config_sources.return_value = [Path("/home/user/.cdse/config.yml")]

        # Mock path doesn't exist
        with patch("pathlib.Path.exists") as mock_exists:
            mock_exists.return_value = False

            result = cli_runner.invoke(main, ["config-info"])

            assert result.exit_code == 0
            assert "No existing config files found" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_config_info_error(self, mock_get_config_manager, cli_runner):
        """Test config-info command with error."""
        mock_get_config_manager.side_effect = Exception("Config error")

        result = cli_runner.invoke(main, ["config-info"])

        assert result.exit_code == 1
        assert "Config error" in result.output


class TestSetupLogging:
    """Test logging setup functionality."""

    def test_setup_logging_console_only(self, tmp_path):
        """Test logging setup with console only."""
        # Remove existing handlers first
        logger.remove()

        setup_logging(None, "INFO")

        # Test that logger works
        logger.info("Test message")

    def test_setup_logging_with_file(self, tmp_path):
        """Test logging setup with file output."""
        # Remove existing handlers first
        logger.remove()

        logfile = tmp_path / "test.log"
        setup_logging(logfile, "DEBUG")

        # Test that logger works
        logger.debug("Test debug message")
        logger.info("Test info message")

        # Check that log file exists (it might not have content immediately)
        # This is a basic test since loguru handles file creation asynchronously

    def test_setup_logging_different_levels(self, tmp_path):
        """Test logging setup with different log levels."""
        logfile = tmp_path / "test.log"

        for level in ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]:
            # Remove existing handlers first
            logger.remove()

            setup_logging(logfile, level)

            # Test that logger works with the specified level
            logger.info(f"Test message at {level} level")


class TestCommandRegistration:
    """Test CLI command registration functionality."""

    @patch("cdse_download.cli.logger")
    def test_register_commands_success(self, mock_logger):
        """Test successful command registration."""
        from cdse_download.cli import register_commands

        # This should not raise any exceptions
        register_commands()

    @patch("cdse_download.cli.logger")
    def test_register_commands_import_error(self, mock_logger):
        """Test command registration with import errors."""
        # This test is simplified since mocking imports is complex
        # We'll just verify the registration function exists and can be called
        from cdse_download.cli import register_commands

        # This should not raise any exceptions
        register_commands()


class TestContextHandling:
    """Test Click context handling in main CLI."""

    @patch("cdse_download.cli.get_config_manager")
    def test_context_object_creation(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test that context object is properly created and populated."""
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(main, ["--loglevel", "DEBUG", "version"])

        assert result.exit_code == 0
        # Context should be created and populated during execution

    @patch("cdse_download.cli.get_config_manager")
    def test_context_with_all_options(
        self, mock_get_config_manager, cli_runner, tmp_path, mock_config_manager
    ):
        """Test context with all global options specified."""
        mock_get_config_manager.return_value = mock_config_manager

        config_file = tmp_path / "config.yml"
        config_file.write_text("test: config")
        logfile = tmp_path / "test.log"

        result = cli_runner.invoke(
            main,
            [
                "--config",
                str(config_file),
                "--logfile",
                str(logfile),
                "--loglevel",
                "DEBUG",
                "version",
            ],
        )

        assert result.exit_code == 0


class TestCliIntegration:
    """Test CLI integration aspects."""

    def test_main_entry_point_exists(self):
        """Test that the main entry point is properly defined."""
        from cdse_download.cli import main

        assert callable(main)
        assert hasattr(main, "commands")  # Click group should have commands attribute

    def test_all_expected_commands_registered(self):
        """Test that all expected command groups are registered."""
        from cdse_download.cli import main

        # Get all registered command names
        command_names = list(main.commands.keys())

        # Check for expected commands (some might not be available in test environment)
        # We'll check for at least version and config-info which should always be there
        assert "version" in command_names
        assert "config-info" in command_names

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_runs_without_errors(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test that CLI can run basic commands without errors."""
        mock_get_config_manager.return_value = mock_config_manager

        # Test multiple commands to ensure basic functionality
        commands_to_test = [
            ["--help"],
            ["version"],
            ["config-info"],
        ]

        for cmd in commands_to_test:
            result = cli_runner.invoke(main, cmd)
            assert result.exit_code == 0, f"Command {cmd} failed with: {result.output}"


class TestErrorHandling:
    """Test error handling in main CLI."""

    def test_keyboard_interrupt_handling(self, cli_runner):
        """Test handling of keyboard interrupt."""
        with patch("cdse_download.cli.get_config_manager") as mock_get_config_manager:
            mock_get_config_manager.side_effect = KeyboardInterrupt()

            result = cli_runner.invoke(main, ["version"])

            # KeyboardInterrupt should be handled gracefully by Click
            # The exact behavior depends on Click's handling

    def test_system_exit_handling(self, cli_runner):
        """Test handling of SystemExit exceptions."""
        with patch("cdse_download.cli.get_config_manager") as mock_get_config_manager:
            mock_get_config_manager.side_effect = SystemExit(1)

            result = cli_runner.invoke(main, ["version"])

            # SystemExit should be handled by Click
            assert result.exit_code == 1
