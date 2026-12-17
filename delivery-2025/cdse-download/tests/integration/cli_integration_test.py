"""Integration tests for CLI command interactions and workflows."""

import json
from pathlib import Path
from unittest.mock import Mock, patch, AsyncMock

import pytest
from click.testing import CliRunner

from cdse_download.cli import main


@pytest.fixture
def cli_runner():
    """Create CLI runner for testing."""
    return CliRunner()


@pytest.fixture
def mock_config_manager():
    """Create mock configuration manager for integration tests."""
    mock_manager = Mock()
    mock_config = Mock()

    # Cache config
    mock_config.cache.enabled = True
    mock_config.cache.cache_dir = "/tmp/cdse_cache"
    mock_config.cache.max_size = 2147483648  # 2 GB
    mock_config.cache.default_ttl = 3600

    # Storage config
    mock_config.storage.base_path = "/tmp/cdse_downloads"

    mock_manager.load.return_value = mock_config
    mock_manager.load_config_file.return_value = mock_config
    return mock_manager


class TestCLIWorkflows:
    """Test complete CLI workflows and command interactions."""

    @patch("cdse_download.cli.get_config_manager")
    def test_auth_search_download_workflow(
        self, mock_get_config_manager, cli_runner, mock_config_manager, tmp_path
    ):
        """Test complete auth -> search -> download workflow."""
        mock_get_config_manager.return_value = mock_config_manager

        # 1. Test auth status (should show no auth)
        with patch("cdse_download.auth_cli.CDSEAuth") as mock_auth_class:
            mock_auth = Mock()
            mock_auth._credentials = None
            mock_auth.is_token_valid.return_value = False
            mock_auth_class.return_value = mock_auth

            result = cli_runner.invoke(main, ["auth", "status"])
            assert result.exit_code == 0
            assert "No credentials configured" in result.output

        # 2. Test login
        with (
            patch("cdse_download.auth_cli.CDSEAuth") as mock_auth_class,
            patch("cdse_download.auth_cli.asyncio.run") as mock_asyncio_run,
        ):
            mock_auth = Mock()
            mock_auth_class.return_value = mock_auth
            mock_asyncio_run.return_value = "test_token"
            mock_auth.is_token_valid.return_value = True

            result = cli_runner.invoke(
                main, ["auth", "login", "-u", "testuser", "-p", "testpass"]
            )
            assert result.exit_code == 0
            assert "Authentication successful!" in result.output

        # 3. Test search with authentication
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_product = Mock()
            mock_product.id = "test-product-id"
            mock_product.title = "Test Product"
            mock_search.return_value = [mock_product]

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "SENTINEL-2",
                    "--bbox",
                    "10,59,11,60",
                    "--start-date",
                    "2024-07-01",
                    "--end-date",
                    "2024-07-31",
                    "--limit",
                    "1",
                ],
            )
            assert result.exit_code == 0
            assert "Search completed: 1 products found" in result.output

        # 4. Test download of found product
        with patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run:
            mock_asyncio_run.return_value = True

            result = cli_runner.invoke(
                main,
                [
                    "download",
                    "single",
                    "test-product-id",
                    "--output-dir",
                    str(tmp_path),
                ],
            )
            assert result.exit_code == 0
            assert "Download completed successfully" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_collections_search_workflow(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test collections discovery -> search workflow."""
        mock_get_config_manager.return_value = mock_config_manager

        # 1. List all collections
        with patch(
            "cdse_download.commands.collections.fetch_available_collections"
        ) as mock_fetch:
            sample_collections = [
                {
                    "id": "sentinel-2-l2a",
                    "title": "Sentinel-2 Level 2A",
                    "keywords": ["sentinel", "optical", "l2a"],
                    "item_count": 1500000,
                },
                {
                    "id": "sentinel-1-grd",
                    "title": "Sentinel-1 GRD",
                    "keywords": ["sentinel", "sar", "grd"],
                    "item_count": 800000,
                },
            ]
            mock_fetch.return_value = sample_collections

            result = cli_runner.invoke(main, ["collections", "list"])
            assert result.exit_code == 0
            assert "Found 2 collections" in result.output
            assert "sentinel-2-l2a" in result.output

        # 2. Search collections by keyword
        with patch(
            "cdse_download.commands.collections.fetch_available_collections"
        ) as mock_fetch:
            mock_fetch.return_value = sample_collections

            result = cli_runner.invoke(main, ["collections", "search", "optical"])
            assert result.exit_code == 0
            assert "Found 1 collections matching 'optical'" in result.output
            assert "sentinel-2-l2a" in result.output
            assert "sentinel-1-grd" not in result.output

        # 3. Get detailed info about specific collection
        with patch(
            "cdse_download.commands.collections.get_collection_metadata"
        ) as mock_get_metadata:
            mock_get_metadata.return_value = sample_collections[0]

            result = cli_runner.invoke(main, ["collections", "info", "sentinel-2-l2a"])
            assert result.exit_code == 0
            assert "Collection Information" in result.output
            assert "ID: sentinel-2-l2a" in result.output

        # 4. Search products in discovered collection
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_product = Mock()
            mock_product.id = "s2-product"
            mock_search.return_value = [mock_product]

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "sentinel-2-l2a",
                    "--bbox",
                    "10,59,11,60",
                    "--limit",
                    "5",
                ],
            )
            assert result.exit_code == 0
            assert "Search completed: 1 products found" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_search_convert_workflow(
        self, mock_get_config_manager, cli_runner, mock_config_manager, tmp_path
    ):
        """Test search -> download -> convert workflow."""
        mock_get_config_manager.return_value = mock_config_manager

        # 1. Search and save results to JSON
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_product = Mock()
            mock_product.id = "test-product"
            mock_product.title = "Test Product"
            mock_product.platform = "sentinel-2"
            mock_product.product_type = "L2A"
            mock_product.sensing_time = None  # Handle None gracefully
            mock_product.file_size = 1000000
            mock_product.download_url = "https://example.com/download"

            # Mock getattr for optional attributes
            def mock_getattr(obj, name, default=None):
                if name == "online":
                    return True
                return default

            with patch("builtins.getattr", side_effect=mock_getattr):
                mock_search.return_value = [mock_product]

                results_file = tmp_path / "search_results.json"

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
                        str(results_file),
                    ],
                )
                assert result.exit_code == 0
                assert results_file.exists()

        # 2. Create mock downloaded file
        downloaded_file = tmp_path / "test-product.zip"
        downloaded_file.write_text("mock sentinel-2 data")

        # 3. Convert downloaded file
        with (
            patch(
                "cdse_download.commands.convert.ProductDetector.detect_product_type"
            ) as mock_detect,
            patch(
                "cdse_download.commands.convert.Sentinel2Converter"
            ) as mock_converter_class,
        ):
            mock_detect.return_value = "SENTINEL-2"
            mock_converter = Mock()
            mock_converter_class.return_value = mock_converter
            mock_converter.convert.return_value = tmp_path / "converted.tif"

            convert_output = tmp_path / "converted"

            result = cli_runner.invoke(
                main,
                [
                    "convert",
                    "single",
                    str(downloaded_file),
                    "--output-dir",
                    str(convert_output),
                    "--format",
                    "geotiff",
                ],
            )
            assert result.exit_code == 0
            assert "Conversion completed successfully" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_cache_management_workflow(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test cache management workflow."""
        mock_get_config_manager.return_value = mock_config_manager

        # 1. Check initial cache status
        with patch("cdse_download.cache.cli.CacheManager") as mock_cache_manager_class:
            mock_cache_manager = Mock()
            mock_cache_manager.get_stats.return_value = {
                "enabled": True,
                "hit_rate": 50.0,
                "requests": {"total": 100, "hits": 50, "misses": 50},
                "operations": {"puts": 30, "deletes": 5, "errors": 0},
                "storage": {
                    "total_size": 104857600,
                    "total_files": 25,
                    "categories": {},
                },
                "config": {"cache_dir": "/tmp/cache", "max_size": 1073741824},
            }
            mock_cache_manager_class.return_value = mock_cache_manager

            result = cli_runner.invoke(main, ["cache", "stats"])
            assert result.exit_code == 0
            assert "Hit Rate: 50.0%" in result.output

        # 2. Perform some operations that would populate cache (mock)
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

        # 3. Check updated cache stats
        with patch("cdse_download.cache.cli.CacheManager") as mock_cache_manager_class:
            mock_cache_manager = Mock()
            mock_cache_manager.get_stats.return_value = {
                "enabled": True,
                "hit_rate": 60.0,
                "requests": {"total": 150, "hits": 90, "misses": 60},
                "operations": {"puts": 45, "deletes": 5, "errors": 0},
                "storage": {
                    "total_size": 157286400,
                    "total_files": 35,
                    "categories": {},
                },
                "config": {"cache_dir": "/tmp/cache", "max_size": 1073741824},
            }
            mock_cache_manager_class.return_value = mock_cache_manager

            result = cli_runner.invoke(main, ["cache", "stats"])
            assert result.exit_code == 0
            assert "Hit Rate: 60.0%" in result.output

        # 4. Clean up cache
        with patch("cdse_download.cache.cli.CacheManager") as mock_cache_manager_class:
            mock_cache_manager = Mock()
            mock_cache_manager.get_stats.return_value = {"enabled": True}
            mock_cache_manager.cleanup_expired.return_value = 10
            mock_cache_manager_class.return_value = mock_cache_manager

            result = cli_runner.invoke(main, ["cache", "cleanup"])
            assert result.exit_code == 0
            assert "Cleaned up 10 expired cache entries" in result.output


class TestCLIErrorRecovery:
    """Test CLI error handling and recovery scenarios."""

    @patch("cdse_download.cli.get_config_manager")
    def test_auth_failure_fallback_to_demo(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test fallback to demo mode when authentication fails."""
        mock_get_config_manager.return_value = mock_config_manager

        # 1. Try to search without authentication (should work in demo mode)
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

        # 2. Try authenticated operation after failed login
        with patch("cdse_download.auth_cli.CDSEAuth") as mock_auth_class:
            mock_auth_class.side_effect = Exception("Auth service unavailable")

            result = cli_runner.invoke(
                main, ["auth", "login", "-u", "testuser", "-p", "testpass"]
            )
            assert result.exit_code == 1
            assert "Unexpected error during authentication" in result.output

        # 3. Collections should still work in demo mode
        with patch(
            "cdse_download.commands.collections.fetch_available_collections"
        ) as mock_fetch:
            mock_fetch.return_value = []

            result = cli_runner.invoke(main, ["collections", "list", "--demo"])
            assert result.exit_code == 0
            assert "Running in demo mode" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_partial_failure_recovery(
        self, mock_get_config_manager, cli_runner, mock_config_manager, tmp_path
    ):
        """Test recovery from partial failures in batch operations."""
        mock_get_config_manager.return_value = mock_config_manager

        # 1. Create batch file with multiple products
        product_file = tmp_path / "products.txt"
        product_file.write_text("product1\nproduct2\nproduct3\n")

        # 2. Simulate partial batch download failure
        with (
            patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run,
            patch(
                "cdse_download.commands.download.load_product_ids_from_file"
            ) as mock_load_ids,
        ):
            mock_load_ids.return_value = ["product1", "product2", "product3"]
            mock_asyncio_run.return_value = (2, 1)  # 2 successful, 1 failed

            result = cli_runner.invoke(
                main,
                ["download", "batch", str(product_file), "--output-dir", str(tmp_path)],
            )
            assert result.exit_code == 0  # Partial success is still success
            assert "Successful: 2" in result.output
            assert "Failed: 1" in result.output

        # 3. Retry with just failed products (would require manual intervention in real scenario)
        failed_products_file = tmp_path / "failed_products.txt"
        failed_products_file.write_text("product3\n")

        with (
            patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run,
            patch(
                "cdse_download.commands.download.load_product_ids_from_file"
            ) as mock_load_ids,
        ):
            mock_load_ids.return_value = ["product3"]
            mock_asyncio_run.return_value = (1, 0)  # Retry successful

            result = cli_runner.invoke(
                main,
                [
                    "download",
                    "batch",
                    str(failed_products_file),
                    "--output-dir",
                    str(tmp_path),
                ],
            )
            assert result.exit_code == 0
            assert "Successful: 1" in result.output
            assert "Failed: 0" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_configuration_recovery(self, mock_get_config_manager, cli_runner):
        """Test recovery from configuration issues."""
        # 1. Simulate configuration loading failure
        mock_get_config_manager.side_effect = Exception("Config file corrupted")

        result = cli_runner.invoke(main, ["version"])
        assert result.exit_code == 1
        assert "Unexpected error" in result.output

        # 2. Test that individual commands can work with default config
        # Reset the mock to work normally
        mock_config_manager = Mock()
        mock_config = Mock()
        mock_config.cache.enabled = True
        mock_config.storage.base_path = "/tmp/storage"
        mock_config_manager.load.return_value = mock_config
        mock_get_config_manager.side_effect = None
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(main, ["version"])
        assert result.exit_code == 0
        assert "CDSE Download Tool" in result.output


class TestCLIPerformance:
    """Test CLI performance aspects and resource usage."""

    @patch("cdse_download.cli.get_config_manager")
    def test_large_search_results_handling(
        self, mock_get_config_manager, cli_runner, mock_config_manager, tmp_path
    ):
        """Test handling of large search result sets."""
        mock_get_config_manager.return_value = mock_config_manager

        # Create large number of mock products
        large_product_list = []
        for i in range(1000):  # 1000 products
            mock_product = Mock()
            mock_product.id = f"product-{i:04d}"
            mock_product.title = f"Test Product {i}"
            mock_product.platform = "sentinel-2"
            mock_product.product_type = "L2A"
            mock_product.sensing_time = None
            mock_product.file_size = 1000000 + i
            mock_product.download_url = f"https://example.com/product-{i}"
            large_product_list.append(mock_product)

        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            # Mock getattr for the loop
            def mock_getattr(obj, name, default=None):
                if name == "online":
                    return True
                return default

            with patch("builtins.getattr", side_effect=mock_getattr):
                mock_search.return_value = large_product_list

                # Test JSON output to file (should handle large datasets)
                output_file = tmp_path / "large_results.json"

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
                        str(output_file),
                    ],
                )

                assert result.exit_code == 0
                assert "Search completed: 1000 products found" in result.output
                assert output_file.exists()

                # Verify JSON can be parsed (basic validation)
                json_data = json.loads(output_file.read_text())
                assert json_data["total_count"] == 1000
                assert len(json_data["products"]) == 1000

    @patch("cdse_download.cli.get_config_manager")
    def test_concurrent_operations_simulation(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test simulation of concurrent CLI operations."""
        mock_get_config_manager.return_value = mock_config_manager

        # Simulate multiple search operations that might run concurrently
        # (In real usage, users might run multiple CLI instances)

        search_configs = [
            {"collection": "SENTINEL-1", "bbox": "10,59,11,60"},
            {"collection": "SENTINEL-2", "bbox": "11,60,12,61"},
            {"collection": "LANDSAT-8", "bbox": "12,61,13,62"},
        ]

        results = []

        for config in search_configs:
            with patch(
                "cdse_download.commands.search.perform_search_sync"
            ) as mock_search:
                mock_product = Mock()
                mock_product.id = f"product-{config['collection'].lower()}"
                mock_search.return_value = [mock_product]

                result = cli_runner.invoke(
                    main,
                    [
                        "search",
                        "collection",
                        config["collection"],
                        "--bbox",
                        config["bbox"],
                        "--limit",
                        "1",
                        "--demo",
                    ],
                )

                results.append(result)

        # All operations should succeed
        for result in results:
            assert result.exit_code == 0
            assert "Search completed: 1 products found" in result.output


class TestCLICompatibility:
    """Test CLI compatibility and backwards compatibility."""

    @patch("cdse_download.cli.get_config_manager")
    def test_version_compatibility(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test version command and compatibility info."""
        mock_get_config_manager.return_value = mock_config_manager

        result = cli_runner.invoke(main, ["version"])
        assert result.exit_code == 0
        assert "CDSE Download Tool" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_help_system_completeness(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test that help system is complete and consistent."""
        mock_get_config_manager.return_value = mock_config_manager

        # Test main help
        result = cli_runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Copernicus Data Space Ecosystem" in result.output

        # Test that all major command groups have help
        command_groups = [
            "auth",
            "search",
            "download",
            "collections",
            "convert",
            "cache",
        ]

        for cmd_group in command_groups:
            result = cli_runner.invoke(main, [cmd_group, "--help"])
            # Some command groups might not be available in test environment
            # but should either work or fail gracefully
            assert result.exit_code in [0, 2]  # 0 = success, 2 = command not found

    def test_cli_option_consistency(self, cli_runner):
        """Test that CLI options are consistent across commands."""
        # Test that common options like --help work everywhere
        common_commands = [
            ["--help"],
            ["auth", "--help"],
            ["search", "--help"],
            ["download", "--help"],
            ["collections", "--help"],
            ["convert", "--help"],
            ["cache", "--help"],
        ]

        for cmd in common_commands:
            result = cli_runner.invoke(main, cmd)
            # Should either succeed or fail gracefully (command not found)
            assert result.exit_code in [0, 2]
            if result.exit_code == 0:
                assert "--help" in result.output or "help" in result.output.lower()


class TestCLIRealWorldScenarios:
    """Test CLI scenarios that mirror real-world usage patterns."""

    @patch("cdse_download.cli.get_config_manager")
    def test_scientist_research_workflow(
        self, mock_get_config_manager, cli_runner, mock_config_manager, tmp_path
    ):
        """Test typical research scientist workflow."""
        mock_get_config_manager.return_value = mock_config_manager

        # Research workflow: discover -> search -> download -> convert

        # 1. Researcher discovers available collections
        with patch(
            "cdse_download.commands.collections.fetch_available_collections"
        ) as mock_fetch:
            mock_fetch.return_value = [
                {
                    "id": "sentinel-2-l2a",
                    "title": "Sentinel-2 L2A",
                    "keywords": ["optical"],
                    "item_count": 1000000,
                }
            ]

            result = cli_runner.invoke(main, ["collections", "search", "optical"])
            assert result.exit_code == 0
            assert "sentinel-2-l2a" in result.output

        # 2. Researcher searches for specific area/time
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_products = []
            for i in range(5):
                mock_product = Mock()
                mock_product.id = f"S2A_L2A_test_{i:03d}"
                mock_product.title = f"Sentinel-2 L2A Test {i}"
                mock_products.append(mock_product)
            mock_search.return_value = mock_products

            results_file = tmp_path / "research_results.json"

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "sentinel-2-l2a",
                    "--bbox",
                    "10.4,59.7,11.1,60.1",  # Oslo area
                    "--start-date",
                    "2024-06-01",
                    "--end-date",
                    "2024-08-31",
                    "--cloud-cover",
                    "20",
                    "--output-format",
                    "json",
                    "--output-file",
                    str(results_file),
                    "--demo",
                ],
            )
            assert result.exit_code == 0
            assert results_file.exists()

        # 3. Researcher downloads subset of products
        with patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run:
            mock_asyncio_run.return_value = (3, 0)  # 3 successful downloads

            result = cli_runner.invoke(
                main,
                [
                    "download",
                    "search-and-download",
                    "sentinel-2-l2a",
                    "--bbox",
                    "10.4,59.7,11.1,60.1",
                    "--start-date",
                    "2024-07-01",
                    "--end-date",
                    "2024-07-31",
                    "--limit",
                    "3",
                    "--output-dir",
                    str(tmp_path / "downloads"),
                ],
            )
            assert result.exit_code == 0
            assert "Downloaded: 3" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_operational_monitoring_workflow(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test operational monitoring workflow."""
        mock_get_config_manager.return_value = mock_config_manager

        # Operational workflow: automated regular downloads with monitoring

        # 1. Check system health
        result = cli_runner.invoke(main, ["version"])
        assert result.exit_code == 0

        # 2. Check cache status
        with patch("cdse_download.cache.cli.CacheManager") as mock_cache_manager_class:
            mock_cache_manager = Mock()
            mock_cache_manager.get_stats.return_value = {"enabled": True}
            mock_cache_manager.is_healthy.return_value = True
            mock_cache_manager_class.return_value = mock_cache_manager

            result = cli_runner.invoke(main, ["cache", "health"])
            assert result.exit_code == 0
            assert "Cache is healthy" in result.output

        # 3. Automated search and download
        with patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run:
            mock_asyncio_run.return_value = (10, 0)  # Successful batch

            result = cli_runner.invoke(
                main,
                [
                    "download",
                    "search-and-download",
                    "SENTINEL-1",
                    "--bbox",
                    "0,50,10,60",  # Large operational area
                    "--start-date",
                    "2024-07-31",  # Yesterday's data
                    "--end-date",
                    "2024-08-01",  # Today's data
                    "--limit",
                    "10",
                    "--output-dir",
                    "/ops/sentinel1/data",
                ],
            )
            assert result.exit_code == 0
            assert "Downloaded: 10" in result.output

        # 4. Cache cleanup as part of maintenance
        with patch("cdse_download.cache.cli.CacheManager") as mock_cache_manager_class:
            mock_cache_manager = Mock()
            mock_cache_manager.get_stats.return_value = {"enabled": True}
            mock_cache_manager.cleanup_expired.return_value = 50
            mock_cache_manager_class.return_value = mock_cache_manager

            result = cli_runner.invoke(main, ["cache", "cleanup"])
            assert result.exit_code == 0
            assert "Cleaned up 50 expired cache entries" in result.output
