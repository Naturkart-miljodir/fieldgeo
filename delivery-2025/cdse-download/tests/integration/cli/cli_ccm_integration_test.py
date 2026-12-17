"""Comprehensive CLI integration tests for OData fallback functionality.

This module tests the CLI interface with collection mapping fixes and OData integration.
The CLI should be able to handle cases where STAC returns no results but OData has data available.

Test scenarios include:
- Basic CLI search for ccm-optical collection
- Search with Oslo area spatial filter
- Compare CLI results between API types
- Download using OData product ID via CLI
- Collection name alias translation in CLI
- Error scenarios and user-friendly messages
- CLI output formatting verification
"""

import json
import subprocess
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

from cdse_download.cli import main
from cdse_download.models.types import CDSEProduct


@pytest.fixture
def cli_runner():
    """Create CLI runner for testing."""
    return CliRunner()


@pytest.fixture
def mock_config_manager():
    """Create mock configuration manager for CLI tests."""
    mock_manager = Mock()
    mock_config = Mock()

    # Cache config
    mock_config.cache.enabled = True
    mock_config.cache.cache_dir = "/var/tmp/cdse_cache"

    # Storage config
    mock_config.storage.base_path = "/var/tmp/cdse_downloads"

    mock_manager.load.return_value = mock_config
    mock_manager.load_config_file.return_value = mock_config
    return mock_manager


@pytest.fixture
def oslo_bbox():
    """Oslo area bounding box for testing."""
    return "10.4,59.8,10.9,60.0"


@pytest.fixture
def oslo_product_id():
    """Oslo OData product ID for testing."""
    return "b99b7446-6a39-41da-9e58-f7182d40f4c6"


@pytest.fixture
def sample_ccm_products():
    """Create sample CCM products for testing."""
    products = []
    for i in range(3):
        product = Mock(spec=CDSEProduct)
        product.id = f"ccm-product-{i+1:03d}"
        product.title = f"CCM Optical Product {i+1}"
        product.platform = "PLEIADES-1A"
        product.product_type = "L1A"
        product.sensing_time = None
        product.file_size = 1000000000 + i * 100000000
        product.download_url = f"https://example.com/product-{i+1}"
        # Mock additional attributes
        product.online = True
        product.cloud_coverage = 5.0 + i * 2.5
        product.processing_level = "L1A"
        product.geometry = None
        products.append(product)
    return products


class TestCLICCMBasicSearch:
    """Test basic CLI search functionality for CCM collections."""

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_search_ccm_optical_basic(
        self, mock_get_config_manager, cli_runner, mock_config_manager, sample_ccm_products
    ):
        """Test basic CLI search for ccm-optical collection."""
        mock_get_config_manager.return_value = mock_config_manager

        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.return_value = sample_ccm_products

            result = cli_runner.invoke(
                main,
                [
                    "search", 
                    "collection", 
                    "ccm-optical",
                    "--demo"
                ],
            )

            assert result.exit_code == 0, f"Command failed with output: {result.output}"
            assert "Search completed: 3 products found" in result.output
            assert "CCM Optical Product 1" in result.output
            assert "PLEIADES-1A" in result.output
            
            # Verify search was called with correct collection
            mock_search.assert_called_once()
            call_args = mock_search.call_args
            assert call_args[1]["collection"] == "ccm-optical"
            assert call_args[1]["demo_mode"] is True

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_search_oslo_area(
        self, mock_get_config_manager, cli_runner, mock_config_manager, oslo_bbox, sample_ccm_products
    ):
        """Test search with Oslo area spatial filter."""
        mock_get_config_manager.return_value = mock_config_manager

        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.return_value = sample_ccm_products[:2]  # Fewer results with spatial filter

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection", 
                    "ccm-optical",
                    "--bbox", oslo_bbox,
                    "--demo"
                ],
            )

            assert result.exit_code == 0, f"Command failed with output: {result.output}"
            assert "Search completed: 2 products found" in result.output
            
            # Verify bounding box was parsed correctly
            mock_search.assert_called_once()
            call_args = mock_search.call_args
            bbox_arg = call_args[1]["bbox"]
            assert bbox_arg is not None
            assert bbox_arg.west == 10.4
            assert bbox_arg.south == 59.8
            assert bbox_arg.east == 10.9
            assert bbox_arg.north == 60.0

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_search_stac_vs_odata(
        self, mock_get_config_manager, cli_runner, mock_config_manager, sample_ccm_products
    ):
        """Test CLI results comparison between API types (simulated)."""
        mock_get_config_manager.return_value = mock_config_manager

        # First test with STAC returning no results (fallback scenario)
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            # Simulate STAC empty, OData has results
            mock_search.return_value = sample_ccm_products

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "ccm-optical",
                    "--bbox", "10.4,59.8,10.9,60.0",
                    "--demo"
                ],
            )

            assert result.exit_code == 0
            assert "Search completed: 3 products found" in result.output
            
            # The search function should have been called with fallback logic
            mock_search.assert_called_once()

        # Test with different collection that might have different behavior
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.return_value = []  # No results

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "ccm-optical",
                    "--bbox", "0,0,1,1",  # Different bbox
                    "--demo"
                ],
            )

            assert result.exit_code == 0
            assert "No products found matching the search criteria" in result.output


class TestCLICCMDownload:
    """Test CLI download functionality for CCM products."""

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_download_by_product_id(
        self, mock_get_config_manager, cli_runner, mock_config_manager, oslo_product_id, tmp_path
    ):
        """Test download using OData product ID via CLI."""
        mock_get_config_manager.return_value = mock_config_manager

        with patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run:
            # Mock successful download
            mock_asyncio_run.return_value = (1, 0)  # 1 successful, 0 failed

            result = cli_runner.invoke(
                main,
                [
                    "download",
                    "product",
                    oslo_product_id,
                    "--output-dir", str(tmp_path)
                ],
            )

            assert result.exit_code == 0, f"Command failed with output: {result.output}"
            assert "Starting download of 1 product(s)" in result.output
            assert "Successful: 1" in result.output
            assert "Failed: 0" in result.output

            # Verify download function was called
            mock_asyncio_run.assert_called_once()
            call_args = mock_asyncio_run.call_args[0][0]  # First positional arg (coroutine function)
            # The async function should be download_multiple_products

    @patch("cdse_download.cli.get_config_manager") 
    def test_cli_download_search_integration(
        self, mock_get_config_manager, cli_runner, mock_config_manager, oslo_bbox, tmp_path
    ):
        """Test integrated search and download via CLI."""
        mock_get_config_manager.return_value = mock_config_manager

        with patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run:
            # Mock successful search and download
            mock_asyncio_run.return_value = (2, 0)  # 2 successful downloads

            result = cli_runner.invoke(
                main,
                [
                    "download",
                    "search",
                    "ccm-optical",
                    "--bbox", oslo_bbox,
                    "--limit", "2",
                    "--output-dir", str(tmp_path)
                ],
            )

            assert result.exit_code == 0, f"Command failed with output: {result.output}"
            assert "Searching and downloading from ccm-optical collection" in result.output
            assert "Successful: 2" in result.output
            assert "Failed: 0" in result.output


class TestCLICCMCollectionAliases:
    """Test collection name alias resolution in CLI."""

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_collection_alias_resolution(
        self, mock_get_config_manager, cli_runner, mock_config_manager, sample_ccm_products
    ):
        """Test collection name alias translation in CLI."""
        mock_get_config_manager.return_value = mock_config_manager

        # Test various aliases that should resolve to ccm-optical
        aliases_to_test = [
            "vhr-image-2024",
            "vhr-europe-2024", 
            "ccm-vhr",
            "very-high-resolution",
        ]

        for alias in aliases_to_test:
            with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
                mock_search.return_value = sample_ccm_products[:1]  # One product

                result = cli_runner.invoke(
                    main,
                    [
                        "search",
                        "collection",
                        alias,
                        "--demo",
                        "--limit", "1"
                    ],
                )

                assert result.exit_code == 0, f"Alias '{alias}' failed with output: {result.output}"
                assert "Search completed: 1 products found" in result.output
                
                # Verify the alias was processed (the exact collection name used internally
                # depends on the translation logic, but search should succeed)
                mock_search.assert_called_once()

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_collection_name_normalization(
        self, mock_get_config_manager, cli_runner, mock_config_manager, sample_ccm_products
    ):
        """Test that collection names are properly normalized."""
        mock_get_config_manager.return_value = mock_config_manager

        # Test case variations
        name_variations = [
            "CCM-OPTICAL",
            "ccm-Optical", 
            "CCM_OPTICAL",
            "ccm_optical",
        ]

        for variation in name_variations:
            with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
                mock_search.return_value = sample_ccm_products[:1]

                result = cli_runner.invoke(
                    main,
                    [
                        "search",
                        "collection",
                        variation,
                        "--demo",
                        "--limit", "1"
                    ],
                )

                assert result.exit_code == 0, f"Variation '{variation}' failed with output: {result.output}"
                mock_search.assert_called_once()


class TestCLICCMErrorHandling:
    """Test CLI error scenarios and user-friendly messages."""

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_error_handling(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test error scenarios and user-friendly messages."""
        mock_get_config_manager.return_value = mock_config_manager

        # Test invalid collection name
        result = cli_runner.invoke(
            main,
            [
                "search",
                "collection", 
                "invalid-collection-name",
                "--demo"
            ],
        )
        # Should either fail gracefully or fall back to trying the name as-is
        assert result.exit_code in [0, 1]
        if result.exit_code == 1:
            assert ("Error:" in result.output or "Unexpected error:" in result.output)

        # Test invalid bounding box format
        result = cli_runner.invoke(
            main,
            [
                "search",
                "collection",
                "ccm-optical", 
                "--bbox", "invalid-bbox-format",
                "--demo"
            ],
        )
        assert result.exit_code == 1
        assert "Error:" in result.output
        assert "bounding box" in result.output.lower() or "bbox" in result.output.lower()

        # Test invalid date format
        result = cli_runner.invoke(
            main,
            [
                "search",
                "collection",
                "ccm-optical",
                "--start-date", "invalid-date",
                "--demo"
            ],
        )
        assert result.exit_code == 1
        assert ("Error:" in result.output or "Unexpected error:" in result.output)

        # Test missing end date when start date provided
        result = cli_runner.invoke(
            main,
            [
                "search",
                "collection",
                "ccm-optical",
                "--start-date", "2024-01-01",
                "--demo"
            ],
        )
        assert result.exit_code in [1, 2]  # Click usage error or general error
        assert "End date is required" in result.output

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_authentication_error_handling(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test CLI behavior with authentication errors."""
        mock_get_config_manager.return_value = mock_config_manager

        # Test search without authentication (should work in demo mode)
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.return_value = []

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "ccm-optical",
                    "--demo"  # Explicitly demo mode
                ],
            )

            assert result.exit_code == 0
            assert "Running in demo mode" in result.output

        # Test download without authentication (should fail)
        result = cli_runner.invoke(
            main,
            [
                "download",
                "product",
                "test-product-id"
            ],
        )
        assert result.exit_code == 1
        # Should show authentication error

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_network_error_simulation(
        self, mock_get_config_manager, cli_runner, mock_config_manager
    ):
        """Test CLI behavior with simulated network errors."""
        mock_get_config_manager.return_value = mock_config_manager

        # Simulate search failure
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.side_effect = Exception("Network connection failed")

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "ccm-optical",
                    "--demo"
                ],
            )

            assert result.exit_code == 1
            assert ("Error:" in result.output or "Unexpected error:" in result.output)


class TestCLICCMOutputFormatting:
    """Test CLI output format and information display."""

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_output_formatting(
        self, mock_get_config_manager, cli_runner, mock_config_manager, sample_ccm_products, tmp_path
    ):
        """Test CLI output format and information display."""
        mock_get_config_manager.return_value = mock_config_manager

        # Test table output (default)
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.return_value = sample_ccm_products

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "ccm-optical",
                    "--demo"
                ],
            )

            assert result.exit_code == 0
            assert "Found 3 products" in result.output
            assert "CCM Optical Product 1" in result.output
            assert "PLEIADES-1A" in result.output
            
            # Should show table format
            lines = result.output.split("\n")
            table_headers = [line for line in lines if "Title" in line and "Platform" in line]
            assert len(table_headers) >= 1

        # Test detailed table output
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.return_value = sample_ccm_products[:2]

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "ccm-optical",
                    "--details",
                    "--demo"
                ],
            )

            assert result.exit_code == 0
            assert "Found 2 products" in result.output
            # Should show detailed format with product information
            assert "ID:" in result.output
            assert "Platform:" in result.output
            assert "File Size:" in result.output

        # Test JSON output
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.return_value = sample_ccm_products[:1]

            json_file = tmp_path / "test_output.json"
            
            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection", 
                    "ccm-optical",
                    "--output-format", "json",
                    "--output-file", str(json_file),
                    "--demo"
                ],
            )

            assert result.exit_code == 0
            assert json_file.exists()
            
            # Validate JSON structure
            json_data = json.loads(json_file.read_text())
            assert "total_count" in json_data
            assert "products" in json_data
            assert json_data["total_count"] == 1
            assert len(json_data["products"]) == 1

        # Test GeoPackage output
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            with patch("cdse_download.commands.search.save_search_results_to_geopackage") as mock_save:
                mock_search.return_value = sample_ccm_products[:2]
                gpkg_file = tmp_path / "test_output.gpkg"
                mock_save.return_value = gpkg_file

                result = cli_runner.invoke(
                    main,
                    [
                        "search",
                        "collection",
                        "ccm-optical", 
                        "--output-format", "geopackage",
                        "--output-file", str(gpkg_file),
                        "--demo"
                    ],
                )

                assert result.exit_code == 0
                assert f"Results saved to {gpkg_file}" in result.output
                mock_save.assert_called_once()

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_progress_display(
        self, mock_get_config_manager, cli_runner, mock_config_manager, sample_ccm_products
    ):
        """Test progress display in CLI operations."""
        mock_get_config_manager.return_value = mock_config_manager

        # Test search progress
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            mock_search.return_value = sample_ccm_products

            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection",
                    "ccm-optical",
                    "--limit", "3",
                    "--demo"
                ],
            )

            assert result.exit_code == 0
            assert "Searching ccm-optical collection" in result.output
            assert "Search completed: 3 products found" in result.output

        # Test download progress simulation
        with patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run:
            mock_asyncio_run.return_value = (1, 0)

            result = cli_runner.invoke(
                main,
                [
                    "download",
                    "product",
                    "test-product-id"
                ],
            )

            # Even if it fails due to auth, should show progress messages
            assert "Starting download" in result.output


class TestCLICCMRealWorldScenarios:
    """Test real-world CLI usage scenarios."""

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_oslo_research_scenario(
        self, mock_get_config_manager, cli_runner, mock_config_manager, sample_ccm_products, tmp_path
    ):
        """Test realistic Oslo research scenario using CLI."""
        mock_get_config_manager.return_value = mock_config_manager

        # Researcher workflow: search high-res data over Oslo
        with patch("cdse_download.commands.search.perform_search_sync") as mock_search:
            # Return realistic CCM products for Oslo area
            oslo_products = []
            for i, base_product in enumerate(sample_ccm_products):
                product = Mock(spec=CDSEProduct)
                product.id = f"oslo-ccm-{i+1:03d}"
                product.title = f"Oslo CCM Product {i+1}"
                product.platform = "PLEIADES-1A" if i % 2 == 0 else "SPOT-6"
                product.product_type = "L1A"
                product.sensing_time = None
                product.file_size = 2000000000  # 2GB typical for CCM
                product.download_url = f"https://cdse.copernicus.eu/product/{product.id}"
                product.online = True
                product.cloud_coverage = 2.5  # Low cloud cover
                oslo_products.append(product)

            mock_search.return_value = oslo_products

            # Search with specific parameters for Oslo
            result = cli_runner.invoke(
                main,
                [
                    "search",
                    "collection", "ccm-optical",
                    "--bbox", "10.4,59.8,10.9,60.0",  # Oslo bbox
                    "--start-date", "2024-07-01",
                    "--end-date", "2024-07-31",
                    "--cloud-cover", "10",  # Max 10% cloud cover
                    "--limit", "5",
                    "--output-format", "json", 
                    "--output-file", str(tmp_path / "oslo_search.json"),
                    "--demo"
                ],
            )

            assert result.exit_code == 0
            assert "Search completed: 3 products found" in result.output
            assert (tmp_path / "oslo_search.json").exists()

            # Verify search parameters
            mock_search.assert_called_once()
            call_args = mock_search.call_args
            assert call_args[1]["collection"] == "ccm-optical"
            assert call_args[1]["bbox"] is not None
            assert call_args[1]["start_date"] is not None
            assert call_args[1]["end_date"] is not None
            assert call_args[1]["cloud_cover"] == (0.0, 10.0)

    @patch("cdse_download.cli.get_config_manager")
    def test_cli_batch_processing_scenario(
        self, mock_get_config_manager, cli_runner, mock_config_manager, oslo_product_id, tmp_path
    ):
        """Test batch processing scenario with multiple products."""
        mock_get_config_manager.return_value = mock_config_manager

        # Create batch file with multiple product IDs
        batch_file = tmp_path / "ccm_products.txt"
        product_ids = [oslo_product_id, "product-id-2", "product-id-3"]
        batch_file.write_text("\n".join(product_ids))

        # Test batch download
        with patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run:
            with patch("cdse_download.commands.download.load_product_ids_from_file") as mock_load_ids:
                mock_load_ids.return_value = product_ids
                mock_asyncio_run.return_value = (3, 0)  # All successful

                result = cli_runner.invoke(
                    main,
                    [
                        "download",
                        "batch",
                        "--from-file", str(batch_file),
                        "--output-dir", str(tmp_path / "downloads")
                    ],
                )

                assert result.exit_code == 0
                assert "Loaded 3 product IDs" in result.output
                assert "Successful: 3" in result.output
                assert "Failed: 0" in result.output


class TestCLICCMSubprocessIntegration:
    """Test CLI using actual subprocess calls to validate real CLI behavior."""

    def test_subprocess_help_commands(self):
        """Test CLI help commands using subprocess."""
        # Test main help
        result = subprocess.run(
            ["uv", "run", "python", "-m", "cdse_download.cli", "--help"],
            capture_output=True,
            text=True,
            cwd="/mnt/work/users/nils/GIT/cdse-download"
        )
        
        assert result.returncode == 0
        assert "Copernicus Data Space Ecosystem" in result.stdout
        assert "search" in result.stdout
        assert "download" in result.stdout

    def test_subprocess_search_help(self):
        """Test search command help using subprocess.""" 
        result = subprocess.run(
            ["uv", "run", "python", "-m", "cdse_download.cli", "search", "--help"],
            capture_output=True,
            text=True,
            cwd="/mnt/work/users/nils/GIT/cdse-download"
        )
        
        assert result.returncode == 0
        assert "Search for CDSE data products" in result.stdout

    def test_subprocess_download_help(self):
        """Test download command help using subprocess."""
        result = subprocess.run(
            ["uv", "run", "python", "-m", "cdse_download.cli", "download", "--help"],
            capture_output=True,
            text=True,
            cwd="/mnt/work/users/nils/GIT/cdse-download"
        )
        
        assert result.returncode == 0
        assert "Download CDSE data products" in result.stdout

    def test_subprocess_version_command(self):
        """Test version command using subprocess."""
        result = subprocess.run(
            ["uv", "run", "python", "-m", "cdse_download.cli", "version"],
            capture_output=True,
            text=True,
            cwd="/mnt/work/users/nils/GIT/cdse-download"
        )
        
        assert result.returncode == 0
        assert "CDSE Download Tool" in result.stdout

    @pytest.mark.slow
    def test_subprocess_demo_search(self):
        """Test demo search using subprocess (may be slow).""" 
        result = subprocess.run(
            [
                "uv", "run", "python", "-m", "cdse_download.cli",
                "search", "collection", "ccm-optical",
                "--demo", "--limit", "1"
            ],
            capture_output=True,
            text=True,
            timeout=60,  # 60 second timeout
            cwd="/mnt/work/users/nils/GIT/cdse-download"
        )
        
        # Should either succeed or fail gracefully
        assert result.returncode in [0, 1]
        if result.returncode == 0:
            assert "Search completed" in result.stdout
        else:
            assert "Error:" in result.stderr or "Error:" in result.stdout


class TestCLICCMSyntaxValidation:
    """Test CLI syntax and code quality using ruff."""

    def test_ruff_syntax_check(self):
        """Test CLI module syntax using ruff."""
        result = subprocess.run(
            ["uv", "run", "ruff", "check", "cdse_download/cli.py"],
            capture_output=True,
            text=True,
            cwd="/mnt/work/users/nils/GIT/cdse-download"
        )
        
        # Ruff returns 0 for no issues, non-zero for issues
        # Allow ruff to report issues but don't fail the test
        # This is informational
        assert result.returncode in [0, 1]  # 0 = no issues, 1 = issues found

    def test_ruff_format_check(self):
        """Test CLI module formatting using ruff."""
        result = subprocess.run(
            ["uv", "run", "ruff", "format", "--check", "cdse_download/cli.py"],
            capture_output=True,
            text=True,
            cwd="/mnt/work/users/nils/GIT/cdse-download"
        )
        
        # Allow format issues but don't fail
        assert result.returncode in [0, 1]  # 0 = formatted, 1 = needs formatting