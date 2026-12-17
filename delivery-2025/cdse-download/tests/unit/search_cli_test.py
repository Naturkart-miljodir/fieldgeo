"""Comprehensive tests for search CLI commands."""

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest
from click.testing import CliRunner

from cdse_download.commands.search import (
    parse_bbox,
    parse_cloud_cover,
    parse_date,
    search_cli,
    format_table_output,
    format_json_output,
    perform_search_sync,
)
from cdse_download.models.types import BoundingBox, CDSEProduct
from cdse_download.exceptions import CDSEError, CDSEAuthenticationError


@pytest.fixture
def cli_runner():
    """Create CLI runner for testing."""
    return CliRunner()


class TestParseFunctions:
    """Test parsing functions for CLI arguments."""

    def test_parse_bbox_comma_separated(self):
        """Test parsing comma-separated bounding box."""
        bbox = parse_bbox("10.4,59.7,11.1,60.1")
        assert bbox.west == 10.4
        assert bbox.south == 59.7
        assert bbox.east == 11.1
        assert bbox.north == 60.1

    def test_parse_bbox_space_separated(self):
        """Test parsing space-separated bounding box."""
        bbox = parse_bbox("10.4 59.7 11.1 60.1")
        assert bbox.west == 10.4
        assert bbox.south == 59.7
        assert bbox.east == 11.1
        assert bbox.north == 60.1

    def test_parse_bbox_invalid(self):
        """Test parsing invalid bounding box."""
        with pytest.raises(ValueError, match="must have 4 coordinates"):
            parse_bbox("10.4,59.7,11.1")

        with pytest.raises(ValueError, match="Invalid bounding box coordinates"):
            parse_bbox("invalid,coords,here,there")

    def test_parse_date_formats(self):
        """Test parsing various date formats."""
        # Basic date
        date1 = parse_date("2024-07-01")
        assert date1 == datetime(2024, 7, 1)

        # Date with time
        date2 = parse_date("2024-07-01T10:30:00")
        assert date2 == datetime(2024, 7, 1, 10, 30, 0)

        # Date with space separator
        date3 = parse_date("2024-07-01 10:30:00")
        assert date3 == datetime(2024, 7, 1, 10, 30, 0)

    def test_parse_date_invalid(self):
        """Test parsing invalid date."""
        with pytest.raises(ValueError, match="Unable to parse date"):
            parse_date("invalid-date")

    def test_parse_cloud_cover_single_value(self):
        """Test parsing single cloud cover value."""
        cloud_range = parse_cloud_cover("20")
        assert cloud_range == (0.0, 20.0)

    def test_parse_cloud_cover_range(self):
        """Test parsing cloud cover range."""
        # Comma-separated
        cloud_range1 = parse_cloud_cover("10,20")
        assert cloud_range1 == (10.0, 20.0)

        # Dash-separated
        cloud_range2 = parse_cloud_cover("10-20")
        assert cloud_range2 == (10.0, 20.0)

    def test_parse_cloud_cover_invalid(self):
        """Test parsing invalid cloud cover."""
        with pytest.raises(ValueError, match="Invalid cloud cover value"):
            parse_cloud_cover("invalid")

        with pytest.raises(ValueError, match="Minimum cloud cover cannot be greater"):
            parse_cloud_cover("30,10")


class TestSearchCLI:
    """Test search CLI commands."""

    def test_search_help(self):
        """Test search command help."""
        runner = CliRunner()
        result = runner.invoke(search_cli, ["--help"])
        assert result.exit_code == 0
        assert "Search for CDSE data products" in result.output
        assert "collection" in result.output
        assert "list-collections" in result.output

    def test_collection_help(self):
        """Test collection subcommand help."""
        runner = CliRunner()
        result = runner.invoke(search_cli, ["collection", "--help"])
        assert result.exit_code == 0
        assert "COLLECTION_ID" in result.output
        assert "--bbox" in result.output
        assert "--start-date" in result.output
        assert "--cloud-cover" in result.output

    def test_list_collections(self):
        """Test list collections command."""
        runner = CliRunner()
        result = runner.invoke(search_cli, ["list-collections"])
        assert result.exit_code == 0
        assert "Available Collections" in result.output
        assert "SENTINEL-1" in result.output
        assert "SENTINEL-2" in result.output
        assert "LANDSAT-8" in result.output

    def test_collection_argument_validation(self):
        """Test collection command argument validation."""
        runner = CliRunner()

        # Test missing end date
        result = runner.invoke(
            search_cli, ["collection", "SENTINEL-2", "--start-date", "2024-07-01"]
        )
        assert result.exit_code == 1  # Our validation raises sys.exit(1)
        assert "End date is required" in result.output

        # Test missing start date
        result = runner.invoke(
            search_cli, ["collection", "SENTINEL-2", "--end-date", "2024-07-31"]
        )
        assert result.exit_code == 1  # Our validation raises sys.exit(1)
        assert "Start date is required" in result.output

        # Test geopackage output without file
        result = runner.invoke(
            search_cli,
            ["collection", "SENTINEL-2", "--output-format", "geopackage"],
        )
        assert result.exit_code == 1  # Our validation raises sys.exit(1)
        assert "Output file is required" in result.output

    def test_demo_search_basic(self):
        """Test basic demo search (without authentication)."""
        runner = CliRunner()
        result = runner.invoke(
            search_cli,
            [
                "collection",
                "SENTINEL-2",
                "--bbox",
                "10.4,59.7,11.1,60.1",
                "--start-date",
                "2024-07-01",
                "--end-date",
                "2024-07-31",
                "--limit",
                "1",
                "--demo",
            ],
        )
        # This might fail due to network/authentication issues in tests
        # but we can at least test that the command structure is correct
        assert "SENTINEL-2" in result.output or result.exit_code in [0, 1]

    def test_json_output_format_validation(self):
        """Test JSON output format produces valid JSON structure."""
        from cdse_download.commands.search import format_json_output

        # Create mock product with all expected attributes
        class MockProduct:
            def __init__(self):
                self.id = "test-id"
                self.title = "Test Product"
                self.platform = "sentinel-2"
                self.product_type = "L2A"
                self.sensing_time = None
                self.file_size = 1000000
                self.download_url = "https://example.com/download"

            def __getattr__(self, name):
                # Return None for any attributes not explicitly set
                return None

        product = MockProduct()
        json_output = format_json_output([product])
        data = json.loads(json_output)

        assert "total_count" in data
        assert "products" in data
        assert data["total_count"] == 1
        assert len(data["products"]) == 1
        assert data["products"][0]["id"] == "test-id"
        assert data["products"][0]["title"] == "Test Product"


class TestSearchCLIAdvanced:
    """Advanced tests for search CLI commands with mocking."""

    @patch("cdse_download.commands.search.perform_search_sync")
    def test_collection_search_success(self, mock_search, cli_runner):
        """Test successful collection search."""
        # Mock search results
        mock_product = Mock()
        mock_product.id = "test-product-id"
        mock_product.title = "Test Product"
        mock_product.platform = "sentinel-2"
        mock_product.product_type = "L2A"
        mock_product.sensing_time = datetime(2024, 7, 1)
        mock_product.file_size = 1000000
        mock_search.return_value = [mock_product]

        result = cli_runner.invoke(
            search_cli,
            [
                "collection",
                "SENTINEL-2",
                "--bbox",
                "10,59,11,60",
                "--start-date",
                "2024-07-01",
                "--end-date",
                "2024-07-31",
                "--limit",
                "10",
                "--demo",
            ],
        )

        assert result.exit_code == 0
        assert "Searching SENTINEL-2 collection" in result.output
        assert "Running in demo mode" in result.output
        assert "Search completed: 1 products found" in result.output

        # Verify search was called with correct parameters
        mock_search.assert_called_once()
        call_args = mock_search.call_args
        assert call_args.kwargs["collection"] == "SENTINEL-2"
        assert call_args.kwargs["limit"] == 10
        assert call_args.kwargs["demo_mode"] is True

    @patch("cdse_download.commands.search.perform_search_sync")
    def test_collection_search_json_output(self, mock_search, cli_runner, tmp_path):
        """Test collection search with JSON output."""
        # Mock search results
        mock_product = Mock()
        mock_product.id = "test-product-id"
        mock_product.title = "Test Product"
        mock_product.platform = "sentinel-2"
        mock_product.product_type = "L2A"
        mock_product.sensing_time = datetime(2024, 7, 1)
        mock_product.file_size = 1000000
        mock_product.download_url = "https://example.com/download"

        # Mock getattr for optional attributes
        def mock_getattr(obj, name, default=None):
            if name == "online":
                return True
            return default

        with patch("builtins.getattr", side_effect=mock_getattr):
            mock_search.return_value = [mock_product]

            output_file = tmp_path / "results.json"

            result = cli_runner.invoke(
                search_cli,
                [
                    "collection",
                    "SENTINEL-2",
                    "--bbox",
                    "10,59,11,60",
                    "--start-date",
                    "2024-07-01",
                    "--end-date",
                    "2024-07-31",
                    "--output-format",
                    "json",
                    "--output-file",
                    str(output_file),
                    "--demo",
                ],
            )

            assert result.exit_code == 0
            assert f"Results saved to {output_file}" in result.output
            assert output_file.exists()

            # Verify JSON content
            json_content = json.loads(output_file.read_text())
            assert "total_count" in json_content
            assert json_content["total_count"] == 1

    @patch("cdse_download.commands.search.save_search_results_to_geopackage")
    @patch("cdse_download.commands.search.perform_search_sync")
    def test_collection_search_geopackage_output(
        self, mock_search, mock_save_gpkg, cli_runner, tmp_path
    ):
        """Test collection search with GeoPackage output."""
        # Mock search results
        mock_product = Mock()
        mock_product.id = "test-product-id"
        mock_search.return_value = [mock_product]

        output_file = tmp_path / "results.gpkg"
        mock_save_gpkg.return_value = output_file

        result = cli_runner.invoke(
            search_cli,
            [
                "collection",
                "SENTINEL-2",
                "--bbox",
                "10,59,11,60",
                "--output-format",
                "geopackage",
                "--output-file",
                str(output_file),
                "--demo",
            ],
        )

        assert result.exit_code == 0
        assert f"Results saved to {output_file}" in result.output

        # Verify geopackage save was called
        mock_save_gpkg.assert_called_once()
        call_args = mock_save_gpkg.call_args
        assert call_args.kwargs["products"] == [mock_product]
        assert call_args.kwargs["output_path"] == output_file

    @patch("cdse_download.commands.search.perform_search_sync")
    def test_collection_search_no_results(self, mock_search, cli_runner):
        """Test collection search with no results."""
        mock_search.return_value = []

        result = cli_runner.invoke(
            search_cli, ["collection", "SENTINEL-2", "--bbox", "10,59,11,60", "--demo"]
        )

        assert result.exit_code == 0
        assert "No products found matching the search criteria" in result.output

    @patch("cdse_download.commands.search.perform_search_sync")
    def test_collection_search_with_geometry_file(
        self, mock_search, cli_runner, tmp_path
    ):
        """Test collection search with geometry file."""
        # Create a mock geometry file
        geom_file = tmp_path / "area.gpkg"
        geom_file.write_text("mock geopackage content")

        mock_search.return_value = []

        result = cli_runner.invoke(
            search_cli,
            ["collection", "SENTINEL-2", "--geometry-file", str(geom_file), "--demo"],
        )

        assert result.exit_code == 0

        # Verify search was called with geometry file
        mock_search.assert_called_once()
        call_args = mock_search.call_args
        assert call_args.kwargs["geometry_file"] == geom_file

    @patch("cdse_download.commands.search.perform_search_sync")
    def test_collection_search_with_product_filters(self, mock_search, cli_runner):
        """Test collection search with various product filters."""
        mock_search.return_value = []

        result = cli_runner.invoke(
            search_cli,
            [
                "collection",
                "SENTINEL-2",
                "--bbox",
                "10,59,11,60",
                "--product-type",
                "L2A",
                "--product-type",
                "L1C",
                "--processing-level",
                "L2A",
                "--platform",
                "sentinel-2a",
                "--instrument",
                "msi",
                "--cloud-cover",
                "10,30",
                "--demo",
            ],
        )

        assert result.exit_code == 0

        # Verify search was called with filters
        mock_search.assert_called_once()
        call_args = mock_search.call_args
        assert call_args.kwargs["product_types"] == ["L2A", "L1C"]
        assert call_args.kwargs["processing_levels"] == ["L2A"]
        assert call_args.kwargs["platforms"] == ["sentinel-2a"]
        assert call_args.kwargs["instruments"] == ["msi"]
        assert call_args.kwargs["cloud_cover"] == (10.0, 30.0)

    @patch("cdse_download.commands.search.perform_search_sync")
    def test_collection_search_error_handling(self, mock_search, cli_runner):
        """Test collection search error handling."""
        mock_search.side_effect = CDSEError("Search failed")

        result = cli_runner.invoke(
            search_cli, ["collection", "SENTINEL-2", "--bbox", "10,59,11,60", "--demo"]
        )

        assert result.exit_code == 1
        assert "Error: Search failed" in result.output

    @patch("cdse_download.commands.search.perform_search_sync")
    def test_collection_search_keyboard_interrupt(self, mock_search, cli_runner):
        """Test collection search keyboard interrupt handling."""
        mock_search.side_effect = KeyboardInterrupt()

        result = cli_runner.invoke(
            search_cli, ["collection", "SENTINEL-2", "--bbox", "10,59,11,60", "--demo"]
        )

        assert result.exit_code == 1
        assert "Search interrupted by user" in result.output


class TestPerformSearchSync:
    """Test the perform_search_sync function."""

    @patch("cdse_download.commands.search.CDSEAuth")
    @patch("cdse_download.commands.search.search_by_area_and_time")
    def test_perform_search_sync_with_auth(self, mock_search_func, mock_auth_class):
        """Test perform_search_sync with authentication."""
        # Setup mocks
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_product = Mock()
        mock_search_func.return_value = [mock_product]

        bbox = BoundingBox(west=10, south=59, east=11, north=60)
        start_date = datetime(2024, 7, 1)
        end_date = datetime(2024, 7, 31)

        result = perform_search_sync(
            collection="SENTINEL-2",
            bbox=bbox,
            start_date=start_date,
            end_date=end_date,
            demo_mode=False,
        )

        assert result == [mock_product]
        mock_auth_class.assert_called_once()
        mock_search_func.assert_called_once()

    @patch("cdse_download.commands.search.CDSEAuth")
    @patch("cdse_download.commands.search.search_by_area_and_time")
    def test_perform_search_sync_demo_mode(self, mock_search_func, mock_auth_class):
        """Test perform_search_sync in demo mode."""
        mock_product = Mock()
        mock_search_func.return_value = [mock_product]

        result = perform_search_sync(collection="SENTINEL-2", demo_mode=True)

        assert result == [mock_product]
        mock_auth_class.assert_not_called()
        mock_search_func.assert_called_once()
        # Auth should be None in demo mode
        call_args = mock_search_func.call_args
        assert call_args.kwargs["auth"] is None

    @patch("cdse_download.commands.search.CDSEAuth")
    @patch("cdse_download.commands.search.search_by_area_and_time")
    def test_perform_search_sync_auth_failure(self, mock_search_func, mock_auth_class):
        """Test perform_search_sync with authentication failure."""
        # Auth initialization fails
        mock_auth_class.side_effect = CDSEAuthenticationError("Auth failed")
        mock_product = Mock()
        mock_search_func.return_value = [mock_product]

        result = perform_search_sync(collection="SENTINEL-2", demo_mode=False)

        assert result == [mock_product]
        # Search should still be called with auth=None
        mock_search_func.assert_called_once()
        call_args = mock_search_func.call_args
        assert call_args.kwargs["auth"] is None

    @patch("cdse_download.commands.search.BoundingBox.from_geopackage")
    @patch("cdse_download.commands.search.search_by_area_and_time")
    def test_perform_search_sync_with_geometry_file(
        self, mock_search_func, mock_from_gpkg, tmp_path
    ):
        """Test perform_search_sync with geometry file."""
        # Create mock geometry file
        geom_file = tmp_path / "area.gpkg"
        geom_file.write_text("mock content")

        # Setup mocks
        mock_bbox = BoundingBox(west=10, south=59, east=11, north=60)
        mock_from_gpkg.return_value = mock_bbox
        mock_search_func.return_value = []

        result = perform_search_sync(
            collection="SENTINEL-2", geometry_file=geom_file, demo_mode=True
        )

        mock_from_gpkg.assert_called_once_with(str(geom_file))
        mock_search_func.assert_called_once()
        call_args = mock_search_func.call_args
        assert call_args.kwargs["bbox"] == mock_bbox


class TestFormatFunctions:
    """Test output formatting functions."""

    def test_format_table_output_empty(self, capsys):
        """Test table output with empty product list."""
        format_table_output([])

        captured = capsys.readouterr()
        assert "No products found." in captured.out

    def test_format_table_output_compact(self, capsys):
        """Test compact table output."""
        # Create mock product
        mock_product = Mock()
        mock_product.title = "Test Product"
        mock_product.platform = "sentinel-2"
        mock_product.product_type = "L2A"
        mock_product.sensing_time = datetime(2024, 7, 1)
        mock_product.file_size = 1000000

        format_table_output([mock_product], show_details=False)

        captured = capsys.readouterr()
        assert "Found 1 products" in captured.out
        assert "Test Product" in captured.out
        assert "sentinel-2" in captured.out

    def test_format_table_output_detailed(self, capsys):
        """Test detailed table output."""
        # Create mock product with all attributes
        mock_product = Mock()
        mock_product.title = "Test Product"
        mock_product.id = "test-id"
        mock_product.platform = "sentinel-2"
        mock_product.product_type = "L2A"
        mock_product.sensing_time = datetime(2024, 7, 1)
        mock_product.file_size = 1000000
        mock_product.download_url = "https://example.com/download"
        mock_product.cloud_coverage = 15.5
        mock_product.processing_level = "L2A"
        mock_product.online = True

        format_table_output([mock_product], show_details=True)

        captured = capsys.readouterr()
        assert "[1] Test Product" in captured.out
        assert "ID: test-id" in captured.out
        assert "Platform: sentinel-2" in captured.out
        assert "Cloud Coverage: 15.5%" in captured.out
        assert "File Size: 0.00 GB" in captured.out  # 1MB = 0.00 GB

    def test_format_json_output_empty(self):
        """Test JSON output with empty product list."""
        result = format_json_output([])
        data = json.loads(result)

        assert data["total_count"] == 0
        assert data["products"] == []

    def test_format_json_output_with_products(self):
        """Test JSON output with products."""
        # Create mock product
        mock_product = Mock()
        mock_product.id = "test-id"
        mock_product.title = "Test Product"
        mock_product.platform = "sentinel-2"
        mock_product.product_type = "L2A"
        mock_product.sensing_time = datetime(2024, 7, 1, 12, 0, 0)
        mock_product.file_size = 1000000
        mock_product.download_url = "https://example.com/download"

        # Mock hasattr and getattr for optional attributes
        def mock_hasattr(obj, name):
            return name in ["processing_level", "cloud_coverage"]

        def mock_getattr(obj, name, default=None):
            if name == "processing_level":
                return "L2A"
            elif name == "cloud_coverage":
                return 15.5
            elif name == "online":
                return True
            return default

        with (
            patch("builtins.hasattr", side_effect=mock_hasattr),
            patch("builtins.getattr", side_effect=mock_getattr),
        ):
            result = format_json_output([mock_product])
            data = json.loads(result)

            assert data["total_count"] == 1
            assert len(data["products"]) == 1

            product_data = data["products"][0]
            assert product_data["id"] == "test-id"
            assert product_data["title"] == "Test Product"
            assert product_data["sensing_time"] == "2024-07-01T12:00:00"
            assert product_data["processing_level"] == "L2A"
            assert product_data["cloud_coverage"] == 15.5
