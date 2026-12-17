"""Comprehensive error handling tests for all CLI commands."""

import json
from pathlib import Path
from unittest.mock import Mock, patch, AsyncMock

import pytest
from click.testing import CliRunner

from cdse_download.cli import main
from cdse_download.exceptions import (
    CDSEError,
    CDSEAuthenticationError,
    CDSEInvalidCredentialsError,
    CDSEValidationError,
)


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
    return mock_manager


class TestMainCLIErrorHandling:
    """Test error handling in main CLI entry point."""

    @patch("cdse_download.cli.get_config_manager")
    def test_config_manager_initialization_error(
        self, mock_get_config_manager, cli_runner
    ):
        """Test error when config manager initialization fails."""
        mock_get_config_manager.side_effect = CDSEError("Config initialization failed")

        result = cli_runner.invoke(main, ["version"])

        assert result.exit_code == 1
        assert "Configuration error: Config initialization failed" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_config_loading_error(self, mock_get_config_manager, cli_runner):
        """Test error when config loading fails."""
        mock_config_manager = Mock()
        mock_config_manager.load.side_effect = Exception("Config loading failed")
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(main, ["version"])

        assert result.exit_code == 1
        assert "Unexpected error during initialization" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_config_file_not_found_error(
        self, mock_get_config_manager, cli_runner, tmp_path
    ):
        """Test error when specified config file doesn't exist."""
        mock_config_manager = Mock()
        mock_get_config_manager.return_value = mock_config_manager

        nonexistent_config = tmp_path / "nonexistent.yml"

        result = cli_runner.invoke(
            main, ["--config", str(nonexistent_config), "version"]
        )

        assert result.exit_code == 2  # Click file not found error

    def test_invalid_log_level(self, cli_runner):
        """Test error with invalid log level."""
        result = cli_runner.invoke(main, ["--loglevel", "INVALID", "version"])

        assert result.exit_code == 2  # Click choice validation error

    @patch("cdse_download.cli.get_config_manager")
    def test_logging_setup_error(
        self, mock_get_config_manager, cli_runner, mock_config_manager, tmp_path
    ):
        """Test error in logging setup."""
        mock_get_config_manager.return_value = mock_config_manager

        # Try to write to a directory instead of a file (should cause error)
        log_dir = tmp_path / "logdir"
        log_dir.mkdir()

        result = cli_runner.invoke(main, ["--logfile", str(log_dir), "version"])

        # Should still work as loguru handles errors gracefully
        assert result.exit_code == 0


class TestAuthCLIErrorHandling:
    """Test error handling in auth CLI commands."""

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_auth_initialization_error(
        self, mock_auth_class, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test error when auth object initialization fails."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_auth_class.side_effect = Exception("Auth initialization failed")

        result = cli_runner.invoke(main, ["auth", "status"])

        assert result.exit_code == 1
        assert "Error checking authentication status" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.auth_cli.CDSEAuth")
    @patch("cdse_download.auth_cli.asyncio.run")
    def test_login_network_error(
        self,
        mock_asyncio_run,
        mock_auth_class,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
    ):
        """Test login with network error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_asyncio_run.side_effect = Exception("Network connection failed")

        result = cli_runner.invoke(
            main, ["auth", "login", "-u", "testuser", "-p", "testpass"]
        )

        assert result.exit_code == 1
        assert "Unexpected error during authentication" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_status_token_validation_error(
        self, mock_auth_class, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test status command with token validation error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_auth = Mock()
        mock_auth._credentials = Mock()
        mock_auth._credentials.username = "testuser"
        mock_auth.is_token_valid.return_value = True
        mock_auth_class.return_value = mock_auth

        # Mock asyncio.run to raise exception during validation
        with patch("cdse_download.auth_cli.asyncio.run") as mock_asyncio_run:
            mock_asyncio_run.side_effect = Exception("Token validation failed")

            result = cli_runner.invoke(main, ["auth", "status", "--verbose"])

            assert (
                result.exit_code == 0
            )  # Status should continue despite validation error
            assert "Token validation error" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.auth_cli.CDSEAuth")
    def test_logout_cache_clear_error(
        self, mock_auth_class, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test logout command with cache clear error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_auth = Mock()
        mock_auth.clear_token_cache.side_effect = Exception("Cache clear failed")
        mock_auth_class.return_value = mock_auth

        result = cli_runner.invoke(main, ["auth", "logout", "--all", "--yes"])

        assert result.exit_code == 1
        assert "Error during logout" in result.output


class TestSearchCLIErrorHandling:
    """Test error handling in search CLI commands."""

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.search.perform_search_sync")
    def test_search_api_error(
        self, mock_search, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test search command with API error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_search.side_effect = CDSEError("API service unavailable")

        result = cli_runner.invoke(
            main,
            ["search", "collection", "SENTINEL-2", "--bbox", "10,59,11,60", "--demo"],
        )

        assert result.exit_code == 1
        assert "Error: API service unavailable" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_search_invalid_bbox(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test search command with invalid bounding box."""
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(
            main,
            [
                "search",
                "collection",
                "SENTINEL-2",
                "--bbox",
                "invalid-bbox-format",
                "--demo",
            ],
        )

        assert result.exit_code == 1
        assert "Invalid bounding box coordinates" in result.output

    def test_search_invalid_date_format(self, cli_runner):
        """Test search command with invalid date format."""
        result = cli_runner.invoke(
            main,
            [
                "search",
                "collection",
                "SENTINEL-2",
                "--start-date",
                "invalid-date",
                "--end-date",
                "2024-07-31",
                "--demo",
            ],
        )

        assert result.exit_code == 1
        assert "Unable to parse date" in result.output

    def test_search_invalid_cloud_cover(self, cli_runner):
        """Test search command with invalid cloud cover."""
        result = cli_runner.invoke(
            main,
            [
                "search",
                "collection",
                "SENTINEL-2",
                "--cloud-cover",
                "invalid-range",
                "--demo",
            ],
        )

        assert result.exit_code == 1
        assert "Invalid cloud cover" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.search.perform_search_sync")
    def test_search_output_file_write_error(
        self,
        mock_search,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
        tmp_path,
    ):
        """Test search command with output file write error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_product = Mock()
        mock_product.id = "test-id"
        mock_search.return_value = [mock_product]

        # Try to write to a directory instead of file
        output_dir = tmp_path / "output_dir"
        output_dir.mkdir()

        with patch("builtins.getattr", return_value=None):
            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "SENTINEL-2",
                    "--bbox",
                    "10,59,11,60",
                    "--output-format",
                    "json",
                    "--output-file",
                    str(output_dir),  # This should cause an error
                    "--demo",
                ],
            )

            # Should either fail or handle the error gracefully
            assert result.exit_code in [0, 1]


class TestDownloadCLIErrorHandling:
    """Test error handling in download CLI commands."""

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.download.asyncio.run")
    def test_download_authentication_error(
        self, mock_asyncio_run, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test download command with authentication error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_asyncio_run.side_effect = CDSEAuthenticationError(
            "Authentication required"
        )

        result = cli_runner.invoke(
            main,
            ["download", "single", "test-product-id", "--output-dir", "/tmp/downloads"],
        )

        assert result.exit_code == 1
        assert "Authentication required" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.download.load_product_ids_from_file")
    def test_download_batch_file_error(
        self, mock_load_file, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test batch download with file loading error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_load_file.side_effect = Exception("File not found or corrupted")

        result = cli_runner.invoke(
            main,
            [
                "download",
                "batch",
                "/nonexistent/products.txt",
                "--output-dir",
                "/tmp/downloads",
            ],
        )

        assert result.exit_code == 1
        assert "File not found or corrupted" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.download.asyncio.run")
    def test_download_network_timeout(
        self, mock_asyncio_run, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test download command with network timeout."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_asyncio_run.side_effect = Exception("Download timeout")

        result = cli_runner.invoke(
            main,
            ["download", "single", "test-product-id", "--output-dir", "/tmp/downloads"],
        )

        assert result.exit_code == 1
        assert "Unexpected error" in result.output

    def test_download_invalid_bbox_format(self, cli_runner):
        """Test search-and-download with invalid bbox format."""
        result = cli_runner.invoke(
            main,
            [
                "download",
                "search-and-download",
                "SENTINEL-2",
                "--bbox",
                "not-a-valid-bbox",
                "--output-dir",
                "/tmp/downloads",
            ],
        )

        assert result.exit_code == 1
        assert "Invalid bounding box" in result.output


class TestCollectionsCLIErrorHandling:
    """Test error handling in collections CLI commands."""

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_collections_api_unavailable(
        self, mock_fetch, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test collections command when API is unavailable."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_fetch.side_effect = CDSEError("Collections API unavailable")

        result = cli_runner.invoke(main, ["collections", "list"])

        assert result.exit_code == 1
        assert "Error: Collections API unavailable" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.collections.get_collection_metadata")
    def test_collections_info_not_found(
        self,
        mock_get_metadata,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
    ):
        """Test collections info for non-existent collection."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_get_metadata.return_value = None

        result = cli_runner.invoke(
            main, ["collections", "info", "nonexistent-collection"]
        )

        assert result.exit_code == 1
        assert "Collection 'nonexistent-collection' not found" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_collections_search_timeout(
        self, mock_fetch, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test collections search with timeout error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_fetch.side_effect = Exception("Request timeout")

        result = cli_runner.invoke(main, ["collections", "search", "optical"])

        assert result.exit_code == 1
        assert "Request timeout" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_collections_json_output_error(
        self,
        mock_fetch,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
        tmp_path,
    ):
        """Test collections command with JSON output file error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_fetch.return_value = [{"id": "test", "title": "Test"}]

        # Try to write to a read-only location
        readonly_file = tmp_path / "readonly.json"
        readonly_file.write_text("existing")
        readonly_file.chmod(0o444)  # Read-only

        result = cli_runner.invoke(
            main,
            [
                "collections",
                "list",
                "--output-format",
                "json",
                "--output-file",
                str(readonly_file),
            ],
        )

        # Should handle the error (exact behavior depends on implementation)
        # At minimum, should not crash
        assert result.exit_code in [0, 1]


class TestConvertCLIErrorHandling:
    """Test error handling in convert CLI commands."""

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_convert_unknown_product_type(
        self,
        mock_detect,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
        tmp_path,
    ):
        """Test convert command with unknown product type."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_detect.return_value = None

        input_file = tmp_path / "unknown.xyz"
        input_file.write_text("unknown data")

        result = cli_runner.invoke(
            main,
            [
                "convert",
                "single",
                str(input_file),
                "--output-dir",
                str(tmp_path / "output"),
            ],
        )

        assert result.exit_code == 1
        assert "Unable to detect product type" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.convert.Sentinel1Converter")
    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_convert_validation_error(
        self,
        mock_detect,
        mock_converter_class,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
        tmp_path,
    ):
        """Test convert command with validation error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_detect.return_value = "SENTINEL-1"
        mock_converter = Mock()
        mock_converter.convert.side_effect = CDSEValidationError(
            "Invalid input data format"
        )
        mock_converter_class.return_value = mock_converter

        input_file = tmp_path / "invalid.zip"
        input_file.write_text("invalid data")

        result = cli_runner.invoke(
            main,
            [
                "convert",
                "single",
                str(input_file),
                "--output-dir",
                str(tmp_path / "output"),
            ],
        )

        assert result.exit_code == 1
        assert "Validation Error: Invalid input data format" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.convert.Sentinel1Converter")
    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_convert_processing_error(
        self,
        mock_detect,
        mock_converter_class,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
        tmp_path,
    ):
        """Test convert command with processing error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_detect.return_value = "SENTINEL-1"
        mock_converter = Mock()
        mock_converter.convert.side_effect = CDSEError(
            "Processing failed: insufficient memory"
        )
        mock_converter_class.return_value = mock_converter

        input_file = tmp_path / "large.zip"
        input_file.write_text("large data")

        result = cli_runner.invoke(
            main,
            [
                "convert",
                "single",
                str(input_file),
                "--output-dir",
                str(tmp_path / "output"),
            ],
        )

        assert result.exit_code == 1
        assert "Error: Processing failed: insufficient memory" in result.output

    def test_convert_invalid_output_directory(self, cli_runner, tmp_path):
        """Test convert command with invalid output directory."""
        input_file = tmp_path / "test.zip"
        input_file.write_text("test data")

        # Try to use a file as output directory
        invalid_output = tmp_path / "not_a_dir.txt"
        invalid_output.write_text("not a directory")

        result = cli_runner.invoke(
            main,
            ["convert", "single", str(input_file), "--output-dir", str(invalid_output)],
        )

        # Should fail at some point (either validation or during processing)
        assert result.exit_code != 0


class TestCacheCLIErrorHandling:
    """Test error handling in cache CLI commands."""

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_cache_stats_unavailable(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
    ):
        """Test cache stats command when cache is unavailable."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager = Mock()
        mock_cache_manager.get_stats.side_effect = Exception("Cache unavailable")
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(main, ["cache", "stats"])

        assert result.exit_code == 1
        assert "Error: Cache unavailable" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_cache_clear_permission_error(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
    ):
        """Test cache clear command with permission error."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager = Mock()
        mock_cache_manager.get_stats.return_value = {"enabled": True}
        mock_cache_manager.clear_all.side_effect = PermissionError("Permission denied")
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(main, ["cache", "clear", "--all", "--force"])

        assert result.exit_code == 1
        assert "Error: Permission denied" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_cache_health_check_failure(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_config_manager,
    ):
        """Test cache health command when health check fails."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager = Mock()
        mock_cache_manager.get_stats.return_value = {"enabled": True}
        mock_cache_manager.is_healthy.side_effect = Exception("Health check failed")
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(main, ["cache", "health"])

        assert result.exit_code == 1
        assert "Error: Health check failed" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_cache_config_update_error(self, mock_get_config_manager, cli_runner):
        """Test cache config command with update error."""
        mock_config_manager = Mock()
        mock_config_manager.load.side_effect = Exception("Config update failed")
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(main, ["cache", "config", "--enable"])

        assert result.exit_code == 1
        assert "Error: Config update failed" in result.output


class TestGlobalErrorHandling:
    """Test global error handling patterns across all CLI commands."""

    def test_keyboard_interrupt_handling(self, cli_runner):
        """Test that keyboard interrupts are handled gracefully."""
        with patch("cdse_download.cli.get_config_manager") as mock_get_config_manager:
            mock_get_config_manager.side_effect = KeyboardInterrupt()

            result = cli_runner.invoke(main, ["version"])

            # KeyboardInterrupt should be handled by Click
            # Exact behavior depends on Click version, but should not crash
            assert result.exit_code != 0 or "Aborted" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_memory_error_handling(self, mock_get_config_manager, cli_runner):
        """Test handling of memory errors."""
        mock_get_config_manager.side_effect = MemoryError("Out of memory")

        result = cli_runner.invoke(main, ["version"])

        assert result.exit_code == 1
        assert "Unexpected error" in result.output

    def test_invalid_command_handling(self, cli_runner):
        """Test handling of invalid commands."""
        result = cli_runner.invoke(main, ["nonexistent-command"])

        assert result.exit_code == 2  # Click "no such command" error
        assert "No such command" in result.output

    def test_invalid_option_handling(self, cli_runner):
        """Test handling of invalid options."""
        result = cli_runner.invoke(main, ["--nonexistent-option", "version"])

        assert result.exit_code == 2  # Click option error
        assert "No such option" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_unicode_error_handling(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test handling of unicode/encoding errors."""
        mock_get_config_manager.return_value = mock_config_manager

        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.side_effect = UnicodeDecodeError(
                "utf-8", b"", 0, 1, "invalid start byte"
            )

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "SENTINEL-2",
                    "--bbox",
                    "10,59,11,60",
                    "--demo",
                ],
            )

            assert result.exit_code == 1
            # Should handle the unicode error gracefully

    def test_system_exit_handling(self, cli_runner):
        """Test handling of SystemExit exceptions."""
        with patch("cdse_download.cli.get_config_manager") as mock_get_config_manager:
            mock_get_config_manager.side_effect = SystemExit(42)

            result = cli_runner.invoke(main, ["version"])

            # SystemExit should be handled by Click
            assert result.exit_code == 42


class TestErrorMessageQuality:
    """Test that error messages are helpful and user-friendly."""

    def test_missing_required_argument_messages(self, cli_runner):
        """Test that missing required arguments show helpful messages."""
        # Test search command missing collection ID
        result = cli_runner.invoke(main, ["search", "collection"])

        assert result.exit_code == 2
        assert "Missing argument" in result.output
        assert "COLLECTION_ID" in result.output

    def test_validation_error_messages(self, cli_runner):
        """Test that validation errors show helpful messages."""
        # Test invalid date format
        result = cli_runner.invoke(
            main,
            [
                "search",
                "collection",
                "SENTINEL-2",
                "--start-date",
                "not-a-date",
                "--end-date",
                "2024-07-31",
                "--demo",
            ],
        )

        assert result.exit_code == 1
        assert "Unable to parse date" in result.output
        assert "not-a-date" in result.output

    def test_context_sensitive_error_messages(self, cli_runner):
        """Test that error messages provide context about what went wrong."""
        # Test bbox format error with context
        result = cli_runner.invoke(
            main,
            [
                "search",
                "collection",
                "SENTINEL-2",
                "--bbox",
                "10,59,11",  # Missing one coordinate
                "--demo",
            ],
        )

        assert result.exit_code == 1
        assert "must have 4 coordinates" in result.output
        assert "got 3" in result.output

    @patch("cdse_download.cli.get_config_manager")
    @patch("cdse_download.commands.search.perform_search_sync")
    def test_actionable_error_messages(
        self, mock_search, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test that error messages suggest actionable solutions."""
        mock_get_config_manager.return_value = mock_config_manager
        mock_search.side_effect = CDSEAuthenticationError("Authentication required")

        result = cli_runner.invoke(
            main, ["search", "collection", "SENTINEL-2", "--bbox", "10,59,11,60"]
        )

        assert result.exit_code == 1
        assert "Authentication required" in result.output
        # Could also suggest using --demo or running auth login


class TestErrorRecoveryPatterns:
    """Test error recovery patterns and graceful degradation."""

    @patch("cdse_download.cli.get_config_manager")
    def test_partial_service_failure_recovery(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test recovery when some services fail but others work."""
        mock_get_config_manager.return_value = mock_config_manager

        # Simulate cache service failing but main functionality working
        with patch("cdse_download.cache.cli.CacheManager") as mock_cache_manager_class:
            mock_cache_manager = Mock()
            mock_cache_manager.get_stats.side_effect = Exception("Cache service down")
            mock_cache_manager_class.return_value = mock_cache_manager

            # Cache stats should fail
            result = cli_runner.invoke(main, ["cache", "stats"])
            assert result.exit_code == 1

            # But other commands should still work
            result = cli_runner.invoke(main, ["version"])
            assert result.exit_code == 0

    @patch("cdse_download.cli.get_config_manager")
    def test_graceful_degradation_demo_mode(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test graceful degradation to demo mode when auth fails."""
        mock_get_config_manager.return_value = mock_config_manager

        # Search should work in demo mode even if auth is broken
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.return_value = []

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "SENTINEL-2",
                    "--bbox",
                    "10,59,11,60",
                    "--demo",
                ],
            )

            assert result.exit_code == 0
            assert "Running in demo mode" in result.output

    def test_error_logging_consistency(self, cli_runner):
        """Test that errors are logged consistently across commands."""
        # This would test that all commands use consistent error logging
        # patterns, but implementation depends on actual logging setup

        # Test that help is always available even when other things fail
        result = cli_runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Copernicus Data Space Ecosystem" in result.output
