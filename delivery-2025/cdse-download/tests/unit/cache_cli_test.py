"""Comprehensive tests for cache CLI commands."""

import json
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

from cdse_download.cache.cli import (
    cache_cli,
    format_size,
    _parse_size_string,
    get_cache_manager,
)


@pytest.fixture
def cli_runner():
    """Create CLI runner for testing."""
    return CliRunner()


@pytest.fixture
def mock_context():
    """Create mock click context."""
    return {"config_manager": Mock()}


@pytest.fixture
def mock_cache_manager():
    """Create mock cache manager."""
    mock_manager = Mock()
    mock_stats = {
        "enabled": True,
        "hit_rate": 75.5,
        "requests": {"total": 1000, "hits": 755, "misses": 245},
        "operations": {"puts": 300, "deletes": 50, "errors": 5},
        "storage": {
            "total_size": 1073741824,  # 1 GB
            "total_files": 150,
            "categories": {
                "odata": {"files": 80, "size": 536870912},  # 512 MB
                "stac": {"files": 60, "size": 268435456},  # 256 MB
                "collections": {"files": 10, "size": 268435456},  # 256 MB
            },
            "oldest_entry": "2024-07-01T10:00:00Z",
            "newest_entry": "2024-07-31T15:30:00Z",
        },
        "config": {
            "cache_dir": "/tmp/cdse_cache",
            "max_size": 2147483648,  # 2 GB
        },
    }
    mock_manager.get_stats.return_value = mock_stats
    mock_manager.is_healthy.return_value = True
    return mock_manager


class TestFormatSize:
    """Test size formatting utility function."""

    def test_format_bytes(self):
        """Test formatting of byte sizes."""
        assert format_size(500) == "500.0 B"
        assert format_size(1023) == "1023.0 B"

    def test_format_kilobytes(self):
        """Test formatting of kilobyte sizes."""
        assert format_size(1024) == "1.0 KB"
        assert format_size(1536) == "1.5 KB"
        assert format_size(1048575) == "1024.0 KB"

    def test_format_megabytes(self):
        """Test formatting of megabyte sizes."""
        assert format_size(1048576) == "1.0 MB"
        assert format_size(1572864) == "1.5 MB"
        assert format_size(1073741823) == "1024.0 MB"

    def test_format_gigabytes(self):
        """Test formatting of gigabyte sizes."""
        assert format_size(1073741824) == "1.0 GB"
        assert format_size(1610612736) == "1.5 GB"
        assert format_size(1099511627775) == "1024.0 GB"

    def test_format_terabytes(self):
        """Test formatting of terabyte sizes."""
        assert format_size(1099511627776) == "1.0 TB"
        assert format_size(1649267441664) == "1.5 TB"


class TestParseSizeString:
    """Test size string parsing utility function."""

    def test_parse_bytes(self):
        """Test parsing byte values."""
        assert _parse_size_string("1024") == 1024
        assert _parse_size_string("1024B") == 1024
        assert _parse_size_string("1024b") == 1024

    def test_parse_kilobytes(self):
        """Test parsing kilobyte values."""
        assert _parse_size_string("1K") == 1024
        assert _parse_size_string("1KB") == 1024
        assert _parse_size_string("1kb") == 1024
        assert _parse_size_string("2.5K") == int(2.5 * 1024)

    def test_parse_megabytes(self):
        """Test parsing megabyte values."""
        assert _parse_size_string("1M") == 1024**2
        assert _parse_size_string("1MB") == 1024**2
        assert _parse_size_string("1mb") == 1024**2
        assert _parse_size_string("100M") == 100 * 1024**2

    def test_parse_gigabytes(self):
        """Test parsing gigabyte values."""
        assert _parse_size_string("1G") == 1024**3
        assert _parse_size_string("1GB") == 1024**3
        assert _parse_size_string("1gb") == 1024**3
        assert _parse_size_string("5G") == 5 * 1024**3

    def test_parse_terabytes(self):
        """Test parsing terabyte values."""
        assert _parse_size_string("1T") == 1024**4
        assert _parse_size_string("1TB") == 1024**4
        assert _parse_size_string("1tb") == 1024**4


class TestCacheCLI:
    """Test cache CLI commands."""

    def test_cache_help(self, cli_runner):
        """Test cache command help."""
        result = cli_runner.invoke(cache_cli, ["--help"])

        assert result.exit_code == 0
        assert "Cache management commands" in result.output
        assert "stats" in result.output
        assert "clear" in result.output
        assert "cleanup" in result.output
        assert "health" in result.output
        assert "config" in result.output

    def test_stats_help(self, cli_runner):
        """Test stats subcommand help."""
        result = cli_runner.invoke(cache_cli, ["stats", "--help"])

        assert result.exit_code == 0
        assert "Show cache statistics" in result.output
        assert "--category" in result.output
        assert "--json" in result.output

    def test_clear_help(self, cli_runner):
        """Test clear subcommand help."""
        result = cli_runner.invoke(cache_cli, ["clear", "--help"])

        assert result.exit_code == 0
        assert "Clear cache entries" in result.output
        assert "--category" in result.output
        assert "--all" in result.output
        assert "--force" in result.output

    def test_cleanup_help(self, cli_runner):
        """Test cleanup subcommand help."""
        result = cli_runner.invoke(cache_cli, ["cleanup", "--help"])

        assert result.exit_code == 0
        assert "Clean up expired cache entries" in result.output

    def test_health_help(self, cli_runner):
        """Test health subcommand help."""
        result = cli_runner.invoke(cache_cli, ["health", "--help"])

        assert result.exit_code == 0
        assert "Check cache health" in result.output

    def test_config_help(self, cli_runner):
        """Test config subcommand help."""
        result = cli_runner.invoke(cache_cli, ["config", "--help"])

        assert result.exit_code == 0
        assert "Configure cache settings" in result.output
        assert "--enable" in result.output
        assert "--ttl" in result.output
        assert "--max-size" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_stats_command_success(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_cache_manager,
    ):
        """Test successful stats command."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(cache_cli, ["stats"])

        assert result.exit_code == 0
        assert "Cache Statistics" in result.output
        assert "Hit Rate: 75.5%" in result.output
        assert "Total Requests: 1000" in result.output
        assert "Hits: 755" in result.output
        assert "Misses: 245" in result.output
        assert "Total Size: 1.0 GB" in result.output
        assert "Total Files: 150" in result.output
        assert "odata: 80 files, 512.0 MB" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_stats_command_json_output(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_cache_manager,
    ):
        """Test stats command with JSON output."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(cache_cli, ["stats", "--json"])

        assert result.exit_code == 0

        # Parse JSON output
        json_data = json.loads(result.output)
        assert json_data["enabled"] is True
        assert json_data["hit_rate"] == 75.5
        assert json_data["requests"]["total"] == 1000

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_stats_command_disabled_cache(
        self, mock_cache_manager_class, mock_get_config_manager, cli_runner
    ):
        """Test stats command with disabled cache."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        mock_cache_manager = Mock()
        mock_cache_manager.get_stats.return_value = {"enabled": False}
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(cache_cli, ["stats"])

        assert result.exit_code == 0
        assert "Cache is disabled" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_clear_command_all(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_cache_manager,
    ):
        """Test clear command with --all flag."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager_class.return_value = mock_cache_manager
        mock_cache_manager.clear_all.return_value = 150

        result = cli_runner.invoke(cache_cli, ["clear", "--all", "--force"])

        assert result.exit_code == 0
        assert "Cleared 150 cache entries" in result.output
        mock_cache_manager.clear_all.assert_called_once()

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_clear_command_category(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_cache_manager,
    ):
        """Test clear command with specific category."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager_class.return_value = mock_cache_manager
        mock_cache_manager.clear_category.return_value = 80

        result = cli_runner.invoke(
            cache_cli, ["clear", "--category", "odata", "--force"]
        )

        assert result.exit_code == 0
        assert "Cleared 80 cache entries" in result.output
        mock_cache_manager.clear_category.assert_called_once_with("odata")

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_clear_command_no_options(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_cache_manager,
    ):
        """Test clear command without options."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(cache_cli, ["clear", "--force"])

        assert result.exit_code == 1
        assert "Please specify --category or --all" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_clear_command_disabled_cache(
        self, mock_cache_manager_class, mock_get_config_manager, cli_runner
    ):
        """Test clear command with disabled cache."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        mock_cache_manager = Mock()
        mock_cache_manager.get_stats.return_value = {"enabled": False}
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(cache_cli, ["clear", "--all", "--force"])

        assert result.exit_code == 0
        assert "Cache is disabled" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_cleanup_command_success(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_cache_manager,
    ):
        """Test successful cleanup command."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager_class.return_value = mock_cache_manager
        mock_cache_manager.cleanup_expired.return_value = 25

        result = cli_runner.invoke(cache_cli, ["cleanup"])

        assert result.exit_code == 0
        assert "Cleaned up 25 expired cache entries" in result.output
        mock_cache_manager.cleanup_expired.assert_called_once()

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_invalidate_command_success(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_cache_manager,
    ):
        """Test successful invalidate command."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager_class.return_value = mock_cache_manager
        mock_cache_manager.invalidate_pattern.return_value = 15

        result = cli_runner.invoke(cache_cli, ["invalidate", "*/collections/*"])

        assert result.exit_code == 0
        assert (
            "Invalidated 15 cache entries matching '*/collections/*'" in result.output
        )
        mock_cache_manager.invalidate_pattern.assert_called_once_with("*/collections/*")

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_health_command_healthy(
        self,
        mock_cache_manager_class,
        mock_get_config_manager,
        cli_runner,
        mock_cache_manager,
    ):
        """Test health command with healthy cache."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager
        mock_cache_manager_class.return_value = mock_cache_manager
        mock_cache_manager.is_healthy.return_value = True

        result = cli_runner.invoke(cache_cli, ["health"])

        assert result.exit_code == 0
        assert "✓ Cache is healthy" in result.output
        mock_cache_manager.is_healthy.assert_called_once()

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_health_command_unhealthy(
        self, mock_cache_manager_class, mock_get_config_manager, cli_runner
    ):
        """Test health command with unhealthy cache."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        mock_cache_manager = Mock()
        mock_cache_manager.get_stats.return_value = {"enabled": True}
        mock_cache_manager.is_healthy.return_value = False
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(cache_cli, ["health"])

        assert result.exit_code == 1
        assert "✗ Cache health check failed" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    def test_config_command_show(self, mock_get_config_manager, cli_runner):
        """Test config command show functionality."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config.cache.enabled = True
        mock_config.cache.cache_dir = "/tmp/cdse_cache"
        mock_config.cache.max_size = 2147483648  # 2 GB
        mock_config.cache.default_ttl = 3600
        mock_config.cache.collection_ttl = 86400
        mock_config.cache.product_ttl = 3600
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(cache_cli, ["config"])

        assert result.exit_code == 0
        assert "Current Cache Configuration:" in result.output
        assert "Enabled: True" in result.output
        assert "Cache Directory: /tmp/cdse_cache" in result.output
        assert "Max Size: 2.0 GB" in result.output
        assert "Default TTL: 3600 seconds" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    def test_config_command_enable(self, mock_get_config_manager, cli_runner):
        """Test config command enable cache."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(cache_cli, ["config", "--enable"])

        assert result.exit_code == 0
        assert "Cache enabled" in result.output
        assert "Configuration updated" in result.output
        assert mock_config.cache.enabled is True

    @patch("cdse_download.cache.cli.get_config_manager")
    def test_config_command_disable(self, mock_get_config_manager, cli_runner):
        """Test config command disable cache."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(cache_cli, ["config", "--disable"])

        assert result.exit_code == 0
        assert "Cache disabled" in result.output
        assert "Configuration updated" in result.output
        assert mock_config.cache.enabled is False

    @patch("cdse_download.cache.cli.get_config_manager")
    def test_config_command_set_ttl(self, mock_get_config_manager, cli_runner):
        """Test config command set TTL."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(cache_cli, ["config", "--ttl", "7200"])

        assert result.exit_code == 0
        assert "Default TTL set to 7200 seconds" in result.output
        assert "Configuration updated" in result.output
        assert mock_config.cache.default_ttl == 7200

    @patch("cdse_download.cache.cli.get_config_manager")
    def test_config_command_set_max_size(self, mock_get_config_manager, cli_runner):
        """Test config command set max size."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(cache_cli, ["config", "--max-size", "500MB"])

        assert result.exit_code == 0
        assert "Max cache size set to 500.0 MB" in result.output
        assert "Configuration updated" in result.output
        assert mock_config.cache.max_size == 500 * 1024 * 1024


class TestCacheCLIErrorHandling:
    """Test error handling in cache CLI commands."""

    @patch("cdse_download.cache.cli.get_config_manager")
    def test_stats_command_error(self, mock_get_config_manager, cli_runner):
        """Test stats command with error."""
        mock_get_config_manager.side_effect = Exception("Config error")

        result = cli_runner.invoke(cache_cli, ["stats"])

        assert result.exit_code == 1
        assert "Error: Config error" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_clear_command_error(
        self, mock_cache_manager_class, mock_get_config_manager, cli_runner
    ):
        """Test clear command with error."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        mock_cache_manager = Mock()
        mock_cache_manager.get_stats.return_value = {"enabled": True}
        mock_cache_manager.clear_all.side_effect = Exception("Clear error")
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(cache_cli, ["clear", "--all", "--force"])

        assert result.exit_code == 1
        assert "Error: Clear error" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_cleanup_command_error(
        self, mock_cache_manager_class, mock_get_config_manager, cli_runner
    ):
        """Test cleanup command with error."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        mock_cache_manager = Mock()
        mock_cache_manager.get_stats.return_value = {"enabled": True}
        mock_cache_manager.cleanup_expired.side_effect = Exception("Cleanup error")
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(cache_cli, ["cleanup"])

        assert result.exit_code == 1
        assert "Error: Cleanup error" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    @patch("cdse_download.cache.cli.CacheManager")
    def test_health_command_error(
        self, mock_cache_manager_class, mock_get_config_manager, cli_runner
    ):
        """Test health command with error."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        mock_cache_manager = Mock()
        mock_cache_manager.get_stats.return_value = {"enabled": True}
        mock_cache_manager.is_healthy.side_effect = Exception("Health check error")
        mock_cache_manager_class.return_value = mock_cache_manager

        result = cli_runner.invoke(cache_cli, ["health"])

        assert result.exit_code == 1
        assert "Error: Health check error" in result.output

    @patch("cdse_download.cache.cli.get_config_manager")
    def test_config_command_error(self, mock_get_config_manager, cli_runner):
        """Test config command with error."""
        mock_get_config_manager.side_effect = Exception("Config error")

        result = cli_runner.invoke(cache_cli, ["config"])

        assert result.exit_code == 1
        assert "Error: Config error" in result.output


class TestCacheCLIIntegration:
    """Test cache CLI integration functionality."""

    @patch("cdse_download.cache.cli.get_config_manager")
    def test_get_cache_manager_function(self, mock_get_config_manager):
        """Test get_cache_manager utility function."""
        # Setup mocks
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache = Mock()
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.return_value = mock_config_manager

        with patch("cdse_download.cache.cli.CacheManager") as mock_cache_manager_class:
            mock_cache_manager = Mock()
            mock_cache_manager_class.return_value = mock_cache_manager

            result = get_cache_manager()

            assert result == mock_cache_manager
            mock_cache_manager_class.assert_called_once_with(mock_config.cache)

    def test_clear_command_confirmation_prompt(self, cli_runner):
        """Test clear command confirmation prompt."""
        with (
            patch(
                "cdse_download.cache.cli.get_config_manager"
            ) as mock_get_config_manager,
            patch("cdse_download.cache.cli.CacheManager") as mock_cache_manager_class,
        ):
            # Setup mocks
            mock_config_manager = Mock()
            mock_config = Mock()
            mock_config.cache = Mock()
            mock_config_manager.load.return_value = mock_config
            mock_get_config_manager.return_value = mock_config_manager

            mock_cache_manager = Mock()
            mock_cache_manager.get_stats.return_value = {"enabled": True}
            mock_cache_manager_class.return_value = mock_cache_manager

            # Test with 'n' (no) response
            result = cli_runner.invoke(cache_cli, ["clear", "--all"], input="n\n")

            assert result.exit_code == 0
            assert "Cancelled" in result.output
            mock_cache_manager.clear_all.assert_not_called()

    def test_cache_integration_with_clients(self):
        """Test cache integration helper functions."""
        from cdse_download.cache.cli import (
            create_odata_client_with_cache,
            create_stac_client_with_cache,
        )

        with (
            patch(
                "cdse_download.cache.cli.get_config_manager"
            ) as mock_get_config_manager,
            patch("cdse_download.cache.cli.CDSEODataClient") as mock_odata_client,
            patch("cdse_download.cache.cli.CDSESTACClient") as mock_stac_client,
        ):
            # Setup mocks
            mock_config_manager = Mock()
            mock_config = Mock()
            mock_config.cache = Mock()
            mock_config.cache.enabled = True
            mock_config_manager.load.return_value = mock_config
            mock_get_config_manager.return_value = mock_config_manager

            # Test OData client creation
            create_odata_client_with_cache(test_param="test")
            mock_odata_client.assert_called_once_with(
                cache_config=mock_config.cache, enable_cache=True, test_param="test"
            )

            # Test STAC client creation
            create_stac_client_with_cache(test_param="test")
            mock_stac_client.assert_called_once_with(
                cache_config=mock_config.cache, enable_cache=True, test_param="test"
            )
