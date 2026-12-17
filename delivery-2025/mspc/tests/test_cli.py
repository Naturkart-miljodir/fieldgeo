"""Tests for the CLI module.

This module contains comprehensive tests for all 7 CLI commands,
including option parsing, error handling, and output formatting
as specified in sections 4.1-4.2.7 and 13.5.
"""

from unittest.mock import Mock, patch
from pathlib import Path
from click.testing import CliRunner

from mspc.cli import cli
from mspc.exceptions import MspcConnectionError, MspcDownloadError


class TestMspcCLI:
    """Test suite for MSPC CLI commands."""

    def setup_method(self):
        """Setup test runner for each test."""
        self.runner = CliRunner()

    def test_cli_group_help(self):
        """Test main CLI group help output."""
        result = self.runner.invoke(cli, ["--help"])

        assert result.exit_code == 0
        assert "Microsoft Planetary Computer data access tool" in result.output
        assert "login" in result.output
        assert "info" in result.output
        assert "query" in result.output
        assert "download" in result.output
        assert "search" in result.output
        assert "discover" in result.output

    def test_cli_global_options(self):
        """Test global options are parsed correctly."""
        with patch("mspc.cli.setup_logging") as mock_setup:
            # Use a real command instead of --help so setup_logging gets called
            result = self.runner.invoke(
                cli,
                [
                    "--logfile",
                    "/test/log.txt",
                    "--loglevel",
                    "DEBUG",
                    "login",
                    "--endpoint",
                    "https://custom-stac.example.com",
                ],
            )

            assert result.exit_code == 0
            mock_setup.assert_called_once_with("/test/log.txt", "DEBUG")

    def test_cli_logging_setup_failure(self):
        """Test CLI with logging setup failure."""
        with patch("mspc.cli.setup_logging", side_effect=Exception("Log setup failed")):
            # Use a real command instead of --help so setup_logging gets called
            result = self.runner.invoke(cli, ["login"])

            assert result.exit_code == 1
            assert "Failed to setup logging" in result.output

    # LOGIN COMMAND TESTS

    def test_login_command_default(self):
        """Test login command with default options."""
        result = self.runner.invoke(cli, ["login"])

        assert result.exit_code == 0
        assert "Microsoft Planetary Computer Login" in result.output
        assert (
            "Most Microsoft Planetary Computer data is publicly accessible"
            in result.output
        )
        assert "Ready to access public collections!" in result.output

    def test_login_command_clear(self):
        """Test login command with --clear option."""
        result = self.runner.invoke(cli, ["login", "--clear"])

        assert result.exit_code == 0
        assert "Authentication cleared" in result.output

    def test_login_command_custom_endpoint(self):
        """Test login command with custom endpoint."""
        custom_endpoint = "https://custom-stac.example.com/v1"
        result = self.runner.invoke(cli, ["login", "--endpoint", custom_endpoint])

        assert result.exit_code == 0
        assert custom_endpoint in result.output

    def test_login_command_failure(self):
        """Test login command with exception."""
        with patch("mspc.cli.logger.info", side_effect=Exception("Login error")):
            result = self.runner.invoke(cli, ["login"])

            assert result.exit_code == 1
            assert "Error:" in result.output

    # INFO COMMAND TESTS

    @patch("mspc.cli.MspcClient")
    @patch("mspc.cli.MspcDatasetSearch")
    def test_info_command_general(self, mock_search, mock_client):
        """Test info command without specific collection."""
        # Mock client
        mock_client_instance = Mock()
        mock_client_instance.get_collections.return_value = [
            {"id": "sentinel-2-l2a", "title": "Sentinel-2 Level 2A"},
            {"id": "landsat-c2-l2", "title": "Landsat Collection 2 Level 2"},
        ]
        mock_client.return_value = mock_client_instance

        # Mock search for popular collections
        mock_search_instance = Mock()
        mock_search_instance.list_popular_collections.return_value = [
            {
                "id": "sentinel-2-l2a",
                "title": "Sentinel-2 Level 2A",
                "license_info": {"access_type": "public"},
            },
            {
                "id": "landsat-c2-l2",
                "title": "Landsat Collection 2 Level 2",
                "license_info": {"access_type": "public"},
            },
        ]
        mock_search.return_value = mock_search_instance

        result = self.runner.invoke(cli, ["info"])

        assert result.exit_code == 0
        assert "Microsoft Planetary Computer Information" in result.output
        assert "Available Collections: 2" in result.output
        assert "Popular Collections:" in result.output
        assert "sentinel-2-l2a" in result.output
        assert "landsat-c2-l2" in result.output

    @patch("mspc.cli.MspcClient")
    @patch("mspc.cli.MspcDatasetSearch")
    def test_info_command_specific_collection(self, mock_search, mock_client):
        """Test info command with specific collection."""
        mock_search_instance = Mock()
        mock_collection_info = {
            "id": "sentinel-2-l2a",
            "title": "Sentinel-2 Level 2A",
            "description": "This is a test collection with optical satellite imagery for testing purposes.",
            "license_info": {
                "access_type": "public",
                "license": "CC0",
                "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
                "attribution_required": False,
            },
            "temporal_extent": {
                "start": "2020-01-01T00:00:00Z",
                "end": "2024-12-31T23:59:59Z",
            },
            "spatial_extent": {
                "west": -180.0,
                "south": -90.0,
                "east": 180.0,
                "north": 90.0,
            },
            "assets": {
                "B04": {"title": "Red band", "type": "image/tiff"},
                "B03": {"title": "Green band", "type": "image/tiff"},
                "B02": {"title": "Blue band", "type": "image/tiff"},
            },
            "sample_items": [
                {
                    "id": "S2A_MSIL2A_20240615T103021_test",
                    "datetime": "2024-06-15T10:30:21Z",
                    "assets": ["B04", "B03", "B02"],
                }
            ],
        }
        mock_search_instance.get_collection_info.return_value = mock_collection_info
        mock_search_instance._extract_access_links.return_value = [
            "📚 https://example.com/docs - Documentation",
            "📜 https://example.com/license - License terms",
        ]
        mock_search.return_value = mock_search_instance

        result = self.runner.invoke(cli, ["info", "--collection", "sentinel-2-l2a"])

        assert result.exit_code == 0
        assert "Collection Information: sentinel-2-l2a" in result.output
        assert "Sentinel-2 Level 2A" in result.output
        assert "This is a test collection" in result.output
        assert "License: 🌐 CC0" in result.output
        assert "Access: Public" in result.output
        assert "Time Range:" in result.output
        assert "Spatial Extent:" in result.output
        assert "Available Assets (3):" in result.output
        assert "B04: Red band" in result.output
        assert "Example Item:" in result.output

    @patch("mspc.cli.MspcClient")
    def test_info_command_connection_error(self, mock_client):
        """Test info command with connection error."""
        mock_client.side_effect = MspcConnectionError("Failed to connect to STAC API")

        result = self.runner.invoke(cli, ["info"])

        assert result.exit_code == 1
        assert "Error:" in result.output
        assert "Failed to connect" in result.output

    # QUERY COMMAND TESTS

    @patch("mspc.cli.MspcClient")
    def test_query_command_point_success(self, mock_client):
        """Test query command with point geometry."""
        # Mock client and query chain
        mock_query = Mock()
        mock_items = [
            Mock(
                id="S2A_MSIL2A_20240615T103021_test",
                datetime=Mock(strftime=Mock(return_value="2024-06-15")),
                assets={"B04": Mock(), "B03": Mock(), "B02": Mock()},
                properties={"eo:cloud_cover": 15.3},
                bbox=[10.7, 59.9, 10.8, 60.0],
            ),
            Mock(
                id="S2A_MSIL2A_20240620T103021_test",
                datetime=Mock(strftime=Mock(return_value="2024-06-20")),
                assets={"B04": Mock(), "B03": Mock()},
                properties={"eo:cloud_cover": 8.7},
                bbox=[10.75, 59.85, 10.85, 59.95],
            ),
        ]
        mock_query.search.return_value = mock_items
        # Mock query filtering methods to return the query itself for chaining
        mock_query.filter_by_geometry.return_value = mock_query
        mock_query.filter_by_datetime.return_value = mock_query
        mock_query.filter_by_time.return_value = mock_query
        mock_query.filter_by_cloud_cover.return_value = mock_query

        mock_client_instance = Mock()
        mock_client_instance.search_collection.return_value = mock_query
        mock_client.return_value = mock_client_instance

        result = self.runner.invoke(
            cli,
            [
                "query",
                "--collection",
                "sentinel-2-l2a",
                "--point",
                "10.7522",
                "59.9139",
                "--start-date",
                "2024-06-01",
                "--end-date",
                "2024-06-30",
                "--limit",
                "5",
            ],
        )

        assert result.exit_code == 0
        assert "Query Results" in result.output
        assert "Collection: sentinel-2-l2a" in result.output
        assert "Location: Point(10.752, 59.914)" in result.output
        assert "Time Range: 2024-06-01 to 2024-06-30" in result.output
        assert "Found: 2 items" in result.output
        assert "S2A_MSIL2A_20240615T103021_test" in result.output
        assert "S2A_MSIL2A_20240620T103021_test" in result.output
        assert "Use 'mspc download' with the same parameters" in result.output

    @patch("mspc.cli.MspcClient")
    @patch("mspc.cli.load_geopackage")
    def test_query_command_geometry_file(self, mock_load_geopackage, mock_client):
        """Test query command with geometry file."""
        # Mock geometry loading
        mock_gdf = Mock()
        mock_load_geopackage.return_value = mock_gdf

        # Mock client and query
        mock_query = Mock()
        mock_query.search.return_value = []
        # Mock query filtering methods to return the query itself for chaining
        mock_query.filter_by_geometry.return_value = mock_query
        mock_query.filter_by_time.return_value = mock_query
        mock_query.filter_by_cloud_cover.return_value = mock_query
        mock_client_instance = Mock()
        mock_client_instance.search_collection.return_value = mock_query
        mock_client.return_value = mock_client_instance

        with self.runner.isolated_filesystem():
            # Create a temporary geometry file
            Path("study_area.gpkg").touch()

            result = self.runner.invoke(
                cli,
                [
                    "query",
                    "--collection",
                    "landsat-c2-l2",
                    "--geometry",
                    "study_area.gpkg",
                    "--date",
                    "2024-06-15",
                ],
            )

        assert result.exit_code == 0
        assert "Collection: landsat-c2-l2" in result.output
        assert "Location: study_area" in result.output
        assert "Time Range: 2024-06-15" in result.output
        assert "No items found matching the criteria" in result.output
        mock_load_geopackage.assert_called_once()

    def test_query_command_validation_errors(self):
        """Test query command validation errors."""
        # Test missing geometry/point
        result = self.runner.invoke(
            cli,
            ["query", "--collection", "sentinel-2-l2a", "--start-date", "2024-01-01"],
        )

        assert result.exit_code == 1
        assert "Must specify either --geometry or --point" in result.output

        # Test conflicting date options
        result = self.runner.invoke(
            cli,
            [
                "query",
                "--collection",
                "sentinel-2-l2a",
                "--point",
                "10.75",
                "59.91",
                "--date",
                "2024-06-15",
                "--start-date",
                "2024-06-01",
            ],
        )

        assert result.exit_code == 1
        assert (
            "--date is mutually exclusive with --start-date/--end-date" in result.output
        )

    @patch("mspc.cli.MspcClient")
    def test_query_command_verbose_output(self, mock_client):
        """Test query command with verbose output."""
        mock_item = Mock(
            id="test_item",
            datetime=Mock(strftime=Mock(return_value="2024-06-15")),
            assets={
                "B04": Mock(),
                "B03": Mock(),
                "B02": Mock(),
                "B08": Mock(),
                "B11": Mock(),
                "B12": Mock(),
            },
            properties={"eo:cloud_cover": 12.5},
            bbox=[10.7, 59.9, 10.8, 60.0],
        )

        mock_query = Mock()
        mock_query.search.return_value = [mock_item]
        # Mock query filtering methods to return the query itself for chaining
        mock_query.filter_by_geometry.return_value = mock_query
        mock_query.filter_by_time.return_value = mock_query
        mock_query.filter_by_cloud_cover.return_value = mock_query
        mock_client_instance = Mock()
        mock_client_instance.search_collection.return_value = mock_query
        mock_client.return_value = mock_client_instance

        result = self.runner.invoke(
            cli,
            [
                "query",
                "--collection",
                "sentinel-2-l2a",
                "--point",
                "10.75",
                "59.91",
                "--date",
                "2024-06-15",
                "--verbose",
            ],
        )

        assert result.exit_code == 0
        assert "Assets: 6 available - B04, B03, B02, B08, B11" in result.output
        assert "... and 1 more" in result.output
        assert "Cloud Cover: 12.5%" in result.output
        assert "Bounds: [10.700, 59.900, 10.800, 60.000]" in result.output

    # DOWNLOAD COMMAND TESTS

    @patch("mspc.cli.MspcClient")
    @patch("mspc.cli.MspcDownloader")
    def test_download_command_success(self, mock_downloader, mock_client):
        """Test download command successful execution."""
        # Mock items for search
        mock_items = [
            Mock(id="test_item_1", assets={"B04": Mock(), "B03": Mock()}),
            Mock(id="test_item_2", assets={"B04": Mock(), "B03": Mock()}),
        ]

        # Mock query chain
        mock_query = Mock()
        mock_query.search.return_value = mock_items
        # Mock query filtering methods to return the query itself for chaining
        mock_query.filter_by_geometry.return_value = mock_query
        mock_query.filter_by_time.return_value = mock_query
        mock_query.filter_by_cloud_cover.return_value = mock_query
        mock_client_instance = Mock()
        mock_client_instance.search_collection.return_value = mock_query
        mock_client.return_value = mock_client_instance

        # Mock downloader
        downloaded_files = [
            Path("/test/downloads/file1.tif"),
            Path("/test/downloads/file2.tif"),
            Path("/test/downloads/file3.tif"),
        ]
        mock_downloader_instance = Mock()
        mock_downloader_instance.download_collection.return_value = downloaded_files
        mock_downloader.return_value = mock_downloader_instance

        result = self.runner.invoke(
            cli,
            [
                "download",
                "--collection",
                "sentinel-2-l2a",
                "--point",
                "10.75",
                "59.91",
                "--date",
                "2024-06-15",
                "--output-dir",
                "/test/downloads",
                "--assets",
                "B04,B03,B02",
                "--location-name",
                "oslo",
            ],
        )

        assert result.exit_code == 0
        assert "Download Plan" in result.output
        assert "Collection: sentinel-2-l2a" in result.output
        assert "Items: 2" in result.output
        assert "Output Directory: /test/downloads" in result.output
        assert "Assets: B04, B03, B02" in result.output
        assert "Download Complete!" in result.output
        assert "Downloaded: 3 files" in result.output
        assert "file1.tif" in result.output

    @patch("mspc.cli.MspcClient")
    def test_download_command_dry_run(self, mock_client):
        """Test download command with dry run."""
        # Mock items
        mock_item = Mock(
            id="S2A_MSIL2A_20240615T103021_test",
            datetime=Mock(strftime=Mock(return_value="2024-06-15")),
            assets={"B04": Mock(), "B03": Mock(), "B02": Mock()},
        )

        mock_query = Mock()
        mock_query.search.return_value = [mock_item]
        # Mock query filtering methods to return the query itself for chaining
        mock_query.filter_by_geometry.return_value = mock_query
        mock_query.filter_by_time.return_value = mock_query
        mock_query.filter_by_cloud_cover.return_value = mock_query
        mock_client_instance = Mock()
        mock_client_instance.search_collection.return_value = mock_query
        mock_client.return_value = mock_client_instance

        result = self.runner.invoke(
            cli,
            [
                "download",
                "--collection",
                "sentinel-2-l2a",
                "--point",
                "10.75",
                "59.91",
                "--date",
                "2024-06-15",
                "--assets",
                "B04,B03",
                "--dry-run",
            ],
        )

        assert result.exit_code == 0
        assert "DRY RUN - Preview only" in result.output
        assert "S2A_MSIL2A_20240615T103021_test (2024-06-15)" in result.output
        assert "Would download: B04, B03" in result.output
        assert "Remove --dry-run to proceed" in result.output

    @patch("mspc.cli.MspcClient")
    def test_download_command_no_items(self, mock_client):
        """Test download command with no matching items."""
        mock_query = Mock()
        mock_query.search.return_value = []
        # Mock query filtering methods to return the query itself for chaining
        mock_query.filter_by_geometry.return_value = mock_query
        mock_query.filter_by_time.return_value = mock_query
        mock_query.filter_by_cloud_cover.return_value = mock_query
        mock_client_instance = Mock()
        mock_client_instance.search_collection.return_value = mock_query
        mock_client.return_value = mock_client_instance

        result = self.runner.invoke(
            cli,
            [
                "download",
                "--collection",
                "sentinel-2-l2a",
                "--point",
                "10.75",
                "59.91",
                "--date",
                "2024-06-15",
            ],
        )

        assert result.exit_code == 0
        assert "No items found matching the criteria" in result.output
        assert "Use 'mspc query' with the same parameters" in result.output

    @patch("mspc.cli.MspcClient")
    @patch("mspc.cli.MspcDownloader")
    def test_download_command_download_error(self, mock_downloader, mock_client):
        """Test download command with download error."""
        # Mock successful query
        mock_item = Mock(id="test_item")
        mock_item.assets = {"B04": Mock(), "B03": Mock(), "B02": Mock()}  # Mock assets
        mock_item.datetime = None  # Mock datetime attribute
        mock_items = [mock_item]
        mock_query = Mock()
        mock_query.search.return_value = mock_items
        # Mock query filtering methods to return the query itself for chaining
        mock_query.filter_by_geometry.return_value = mock_query
        mock_query.filter_by_time.return_value = mock_query
        mock_query.filter_by_cloud_cover.return_value = mock_query
        mock_client_instance = Mock()
        mock_client_instance.search_collection.return_value = mock_query
        mock_client.return_value = mock_client_instance

        # Mock downloader failure
        mock_downloader_instance = Mock()
        mock_downloader_instance.download_collection.side_effect = MspcDownloadError(
            "Download failed"
        )
        mock_downloader.return_value = mock_downloader_instance

        result = self.runner.invoke(
            cli,
            [
                "download",
                "--collection",
                "sentinel-2-l2a",
                "--point",
                "10.75",
                "59.91",
                "--date",
                "2024-06-15",
            ],
        )

        assert result.exit_code == 1
        assert "Error: Download failed" in result.output

    # SEARCH COMMAND TESTS

    @patch("mspc.cli.MspcDatasetSearch")
    def test_search_command_basic(self, mock_search):
        """Test basic search command."""
        mock_search_instance = Mock()
        mock_collections = [
            {
                "id": "sentinel-2-l2a",
                "title": "Sentinel-2 Level 2A",
                "description": "Optical satellite imagery from the European Space Agency's Sentinel-2 satellites.",
                "providers": ["ESA"],
                "keywords": ["optical", "satellite", "multispectral"],
                "temporal_extent": {
                    "start": "2020-01-01T00:00:00Z",
                    "end": "2024-12-31T23:59:59Z",
                },
            },
            {
                "id": "landsat-c2-l2",
                "title": "Landsat Collection 2 Level 2",
                "description": "Landsat Collection 2 Level-2 surface reflectance and surface temperature products.",
                "providers": ["USGS"],
                "keywords": ["optical", "landsat"],
                "temporal_extent": {
                    "start": "2013-01-01T00:00:00Z",
                    "end": "2024-12-31T23:59:59Z",
                },
            },
        ]
        mock_search_instance.search_collections.return_value = mock_collections
        mock_search.return_value = mock_search_instance

        result = self.runner.invoke(
            cli, ["search", "--keyword", "sentinel", "--limit", "10"]
        )

        assert result.exit_code == 0
        assert "Searching Collections" in result.output
        assert "Keyword: sentinel" in result.output
        assert "Found 2 collections:" in result.output
        assert "sentinel-2-l2a" in result.output
        assert "Sentinel-2 Level 2A" in result.output
        assert "Provider: ESA" in result.output
        assert "Keywords: optical, satellite, multispectral" in result.output
        assert "Time Range: 2020 - 2024" in result.output

    @patch("mspc.cli.MspcDatasetSearch")
    def test_search_command_with_license(self, mock_search):
        """Test search command with license information."""
        mock_search_instance = Mock()
        mock_collections = [
            {
                "id": "sentinel-2-l2a",
                "title": "Sentinel-2 Level 2A",
                "description": "Test collection",
                "providers": ["ESA"],
                "keywords": ["optical"],
                "license_info": {
                    "access_type": "public",
                    "license": "CC0",
                    "attribution_required": False,
                    "usage_restrictions": "",
                },
            }
        ]
        mock_search_instance.search_collections.return_value = mock_collections
        mock_search.return_value = mock_search_instance

        result = self.runner.invoke(
            cli, ["search", "--keyword", "sentinel", "--show-license"]
        )

        assert result.exit_code == 0
        assert "sentinel-2-l2a 🌐 CC0" in result.output
        assert (
            "Attribution: Required" not in result.output
        )  # Should not show false attribution

    @patch("mspc.cli.MspcDatasetSearch")
    def test_search_command_no_results(self, mock_search):
        """Test search command with no results."""
        mock_search_instance = Mock()
        mock_search_instance.search_collections.return_value = []
        mock_search.return_value = mock_search_instance

        result = self.runner.invoke(cli, ["search", "--keyword", "nonexistent"])

        assert result.exit_code == 0
        assert "No collections found matching the criteria" in result.output
        assert "Try adjusting your search terms:" in result.output

    @patch("mspc.cli.MspcDatasetSearch")
    def test_search_command_provider_filter(self, mock_search):
        """Test search command with provider filtering."""
        mock_search_instance = Mock()
        mock_collections = [
            {
                "id": "modis-13q1-061",
                "title": "MODIS Vegetation Indices",
                "description": "MODIS vegetation index data",
                "providers": ["NASA"],
                "keywords": ["vegetation"],
            },
            {
                "id": "landsat-c2-l2",
                "title": "Landsat Collection 2 Level 2",
                "description": "Landsat surface reflectance",
                "providers": ["USGS"],
                "keywords": ["landsat"],
            },
        ]
        mock_search_instance.search_collections.return_value = mock_collections
        mock_search.return_value = mock_search_instance

        result = self.runner.invoke(cli, ["search", "--provider", "nasa"])

        assert result.exit_code == 0
        assert "Provider: nasa" in result.output
        assert "Found 1 collections:" in result.output
        assert "modis-13q1-061" in result.output
        assert "landsat-c2-l2" not in result.output

    # METADATA COMMAND TESTS

    # METADATA TESTS REMOVED - functionality merged into info command
    # REMOVED:     # The following tests were removed: test_metadata_command_display, test_metadata_command_export_json,
    # REMOVED:     # test_metadata_command_export_csv, test_metadata_command_collection_not_found
    # REMOVED:         # REMOVED: metadata command no longer exists
    # REMOVED:         mock_search_instance = Mock()
    # REMOVED:         mock_collection_info = {
    # REMOVED:             "id": "sentinel-2-l2a",
    # REMOVED:             "title": "Sentinel-2 Level 2A",
    # REMOVED:             "description": "Comprehensive satellite imagery collection providing high-resolution optical data from the European Space Agency's Sentinel-2 satellites. This collection includes surface reflectance products processed to Level 2A standard, suitable for land monitoring, agriculture, and environmental applications.",
    # REMOVED:             "license_info": {
    # REMOVED:                 "access_type": "public",
    # REMOVED:                 "license": "CC0",
    # REMOVED:                 "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
    # REMOVED:                 "attribution_required": False,
    # REMOVED:             },
    # REMOVED:             "temporal_extent": {
    # REMOVED:                 "start": "2020-01-01T00:00:00Z",
    # REMOVED:                 "end": "2024-12-31T23:59:59Z",
    # REMOVED:             },
    # REMOVED:             "spatial_extent": {
    # REMOVED:                 "west": -180.0,
    # REMOVED:                 "south": -90.0,
    # REMOVED:                 "east": 180.0,
    # REMOVED:                 "north": 90.0,
    # REMOVED:             },
    # REMOVED:             "assets": {
    # REMOVED:                 "B04": {
    # REMOVED:                     "title": "Red band",
    # REMOVED:                     "type": "image/tiff",
    # REMOVED:                     "description": "Red spectral band (665nm)",
    # REMOVED:                 },
    # REMOVED:                 "B03": {
    # REMOVED:                     "title": "Green band",
    # REMOVED:                     "type": "image/tiff",
    # REMOVED:                     "description": "Green spectral band (560nm)",
    # REMOVED:                 },
    # REMOVED:                 "B02": {
    # REMOVED:                     "title": "Blue band",
    # REMOVED:                     "type": "image/tiff",
    # REMOVED:                     "description": "Blue spectral band (490nm)",
    # REMOVED:                 },
    # REMOVED:             },
    # REMOVED:             "sample_items": [
    # REMOVED:                 {
    # REMOVED:                     "id": "S2A_MSIL2A_20240615T103021_test",
    # REMOVED:                     "datetime": "2024-06-15T10:30:21Z",
    # REMOVED:                     "assets": ["B04", "B03", "B02"],
    # REMOVED:                 },
    # REMOVED:                 {
    # REMOVED:                     "id": "S2A_MSIL2A_20240620T103021_test",
    # REMOVED:                     "datetime": "2024-06-20T10:30:21Z",
    # REMOVED:                     "assets": ["B04", "B03", "B02"],
    # REMOVED:                 },
    # REMOVED:             ],
    # REMOVED:             "keywords": [
    # REMOVED:                 "optical",
    # REMOVED:                 "satellite",
    # REMOVED:                 "multispectral",
    # REMOVED:                 "ESA",
    # REMOVED:                 "sentinel",
    # REMOVED:                 "earth observation",
    # REMOVED:                 "remote sensing",
    # REMOVED:             ],
    # REMOVED:             "providers": [
    # REMOVED:                 {"name": "European Space Agency", "roles": ["producer"]},
    # REMOVED:                 {"name": "Microsoft", "roles": ["host", "processor"]},
    # REMOVED:             ],
    # REMOVED:         }
    # REMOVED:         mock_search_instance.get_collection_info.return_value = mock_collection_info
    # REMOVED:         mock_search_instance._extract_access_links.return_value = [
    # REMOVED:             "📄 https://example.com/docs/sentinel-2-l2a",
    # REMOVED:             "🌐 https://example.com/access/sentinel-2-l2a",
    # REMOVED:         ]
    # REMOVED:         mock_search.return_value = mock_search_instance
    # REMOVED:
    # REMOVED:         # REMOVED
    # REMOVED:
    # REMOVED:         assert result.exit_code == 0
    # REMOVED:         assert "Collection Metadata: sentinel-2-l2a" in result.output
    # REMOVED:         assert "Title: Sentinel-2 Level 2A" in result.output
    # REMOVED:         assert "Description:" in result.output
    # REMOVED:         assert "Comprehensive satellite imagery collection" in result.output
    # REMOVED:         assert "License Information:" in result.output
    # REMOVED:         assert "License: 🌐 CC0" in result.output
    # REMOVED:         assert "Access Type: Public" in result.output
    # REMOVED:         assert "Temporal Extent:" in result.output
    # REMOVED:         assert "Start: 2020-01-01T00:00:00Z" in result.output
    # REMOVED:         assert "Spatial Extent:" in result.output
    # REMOVED:         assert "Available Assets (3):" in result.output
    # REMOVED:         assert "B04: Red band (image/tiff)" in result.output
    # REMOVED:         assert "Sample Items (2):" in result.output
    # REMOVED:         assert "S2A_MSIL2A_20240615T103021_test" in result.output
    # REMOVED:         assert "Keywords: optical, satellite, multispectral" in result.output
    # REMOVED:         assert "Providers:" in result.output
    # REMOVED:         assert "European Space Agency (producer)" in result.output
    # REMOVED:
    # REMOVED:     @patch("mspc.cli.MspcDatasetSearch")
    # REMOVED:     def test_metadata_command_export_json(self, mock_search):
    # REMOVED:         """Test metadata command with JSON export."""
    # REMOVED:         mock_search_instance = Mock()
    # REMOVED:         mock_collection_info = {
    # REMOVED:             "id": "sentinel-2-l2a",
    # REMOVED:             "title": "Sentinel-2 Level 2A",
    # REMOVED:             "description": "Test collection",
    # REMOVED:             "license": "CC0",
    # REMOVED:             "license_info": {"access_type": "public"},
    # REMOVED:             "keywords": ["optical"],
    # REMOVED:             "providers": [{"name": "ESA"}],
    # REMOVED:             "assets": {"B04": {"title": "Red band"}},
    # REMOVED:             "sample_items": [],
    # REMOVED:             "fetch_time": 1234567890,
    # REMOVED:         }
    # REMOVED:         mock_search_instance.get_collection_info.return_value = mock_collection_info
    # REMOVED:         mock_search.return_value = mock_search_instance
    # REMOVED:
    # REMOVED:         with self.runner.isolated_filesystem():
    # REMOVED:             result = self.runner.invoke(
    # REMOVED:                 cli, ["metadata", "sentinel-2-l2a", "--export", "json"]
    # REMOVED:             )
    # REMOVED:
    # REMOVED:             assert result.exit_code == 0
    # REMOVED:             assert "Metadata exported to:" in result.output
    # REMOVED:             assert "sentinel-2-l2a_metadata_" in result.output
    # REMOVED:             assert ".json" in result.output
    # REMOVED:
    # REMOVED:             # Check that file was created
    # REMOVED:             json_files = list(Path(".").glob("sentinel-2-l2a_metadata_*.json"))
    # REMOVED:             assert len(json_files) == 1
    # REMOVED:
    # REMOVED:             # Verify JSON content
    # REMOVED:             with open(json_files[0]) as f:
    # REMOVED:                 data = json.load(f)
    # REMOVED:             assert data["collection_id"] == "sentinel-2-l2a"
    # REMOVED:             assert data["title"] == "Sentinel-2 Level 2A"
    # REMOVED:
    # REMOVED:     @patch("mspc.cli.MspcDatasetSearch")
    # REMOVED:     def test_metadata_command_export_csv(self, mock_search):
    # REMOVED:         """Test metadata command with CSV export."""
    # REMOVED:         mock_search_instance = Mock()
    # REMOVED:         mock_collection_info = {
    # REMOVED:             "id": "test-collection",
    # REMOVED:             "title": "Test Collection",
    # REMOVED:             "description": "Short description",
    # REMOVED:             "license": "CC0",
    # REMOVED:             "assets": {
    # REMOVED:                 "B04": {
    # REMOVED:                     "title": "Red band",
    # REMOVED:                     "type": "image/tiff",
    # REMOVED:                     "description": "Red spectral band",
    # REMOVED:                 },
    # REMOVED:                 "B03": {
    # REMOVED:                     "title": "Green band",
    # REMOVED:                     "type": "image/tiff",
    # REMOVED:                     "description": "Green spectral band",
    # REMOVED:                 },
    # REMOVED:             },
    # REMOVED:         }
    # REMOVED:         mock_search_instance.get_collection_info.return_value = mock_collection_info
    # REMOVED:         mock_search_instance._extract_access_links.return_value = [
    # REMOVED:             "📄 https://example.com/docs/test-collection"
    # REMOVED:         ]
    # REMOVED:         mock_search.return_value = mock_search_instance
    # REMOVED:
    # REMOVED:         with self.runner.isolated_filesystem():
    # REMOVED:             result = self.runner.invoke(
    # REMOVED:                 cli, ["metadata", "test-collection", "--export", "csv"]
    # REMOVED:             )
    # REMOVED:
    # REMOVED:             assert result.exit_code == 0
    # REMOVED:             assert "Metadata exported to:" in result.output
    # REMOVED:             assert ".csv" in result.output
    # REMOVED:
    # REMOVED:             # Check that CSV file was created
    # REMOVED:             csv_files = list(Path(".").glob("test-collection_metadata_*.csv"))
    # REMOVED:             assert len(csv_files) == 1
    # REMOVED:
    # REMOVED:     @patch("mspc.cli.MspcDatasetSearch")
    # REMOVED:     def test_metadata_command_collection_not_found(self, mock_search):
    # REMOVED:         """Test metadata command with non-existent collection."""
    # REMOVED:         mock_search_instance = Mock()
    # REMOVED:         mock_search_instance.get_collection_info.side_effect = MspcQueryError(
    # REMOVED:             "Collection not found"
    # REMOVED:         )
    # REMOVED:         mock_search.return_value = mock_search_instance
    # REMOVED:
    # REMOVED:         # REMOVED
    # REMOVED:
    # REMOVED:         assert result.exit_code == 1
    # REMOVED:         assert "Error:" in result.output
    # REMOVED:         assert "Collection not found" in result.output
    # REMOVED:
    # ENDPOINT ALIAS TESTS

    def test_endpoint_alias_resolution_in_cli(self):
        """Test that endpoint aliases work in CLI commands."""
        # Test that help shows endpoint option for info command
        result = self.runner.invoke(cli, ["info", "--help"])
        assert result.exit_code == 0
        assert "--endpoint" in result.output
        assert "STAC endpoint (alias or URL, default: mspc)" in result.output

    def test_invalid_endpoint_alias_error_message(self):
        """Test that invalid endpoint aliases show helpful error message."""
        result = self.runner.invoke(cli, ["info", "--endpoint", "invalid-alias"])
        assert result.exit_code == 1
        assert "Unknown endpoint alias 'invalid-alias'" in result.output
        assert "Valid endpoint aliases:" in result.output
        assert "mspc" in result.output
        assert "gee" in result.output
        assert "Microsoft Planetary Computer" in result.output

    # ERROR HANDLING TESTS

    @patch("mspc.cli.MspcClient")
    def test_query_command_unexpected_error(self, mock_client):
        """Test query command with unexpected error."""
        mock_client.side_effect = Exception("Unexpected error occurred")

        result = self.runner.invoke(
            cli,
            ["query", "--collection", "sentinel-2-l2a", "--point", "10.75", "59.91"],
        )

        assert result.exit_code == 1
        assert "Error: Unexpected error occurred" in result.output

    @patch("mspc.cli.MspcDatasetSearch")
    def test_search_command_connection_error(self, mock_search):
        """Test search command with connection error."""
        mock_search.side_effect = MspcConnectionError("Failed to connect")

        result = self.runner.invoke(cli, ["search", "--keyword", "sentinel"])

        assert result.exit_code == 1
        assert "Error:" in result.output
        assert "Failed to connect" in result.output

    # COMMAND INTEGRATION TESTS

    @patch("mspc.cli.MspcClient")
    @patch("mspc.cli.load_geopackage")
    def test_query_download_integration(self, mock_load_geopackage, mock_client):
        """Test that query and download commands use compatible parameters."""
        # Mock geometry loading
        mock_gdf = Mock()
        mock_load_geopackage.return_value = mock_gdf

        # Mock client and query
        mock_query = Mock()
        mock_item = Mock(id="test_item")
        mock_item.datetime = None  # Add datetime attribute to prevent CLI errors
        # Create a proper dict-like mock for assets that supports both 'in' and .keys()
        mock_assets = {"B04": Mock(), "B03": Mock(), "B02": Mock()}
        mock_item.assets = mock_assets
        # Ensure properties is also available
        mock_item.properties = {}
        mock_query.search.return_value = [mock_item]
        # Mock query filtering methods to return the query itself for chaining
        mock_query.filter_by_geometry.return_value = mock_query
        mock_query.filter_by_time.return_value = mock_query
        mock_query.filter_by_cloud_cover.return_value = mock_query
        # Mock download method for the query
        mock_query.download.return_value = []
        mock_client_instance = Mock()
        mock_client_instance.search_collection.return_value = mock_query
        mock_client.return_value = mock_client_instance

        with self.runner.isolated_filesystem():
            # Create geometry file
            Path("area.gpkg").touch()

            # Test query command
            query_result = self.runner.invoke(
                cli,
                [
                    "query",
                    "--collection",
                    "sentinel-2-l2a",
                    "--geometry",
                    "area.gpkg",
                    "--start-date",
                    "2024-01-01",
                    "--end-date",
                    "2024-12-31",
                    "--cloud-cover",
                    "20",
                ],
            )

            assert query_result.exit_code == 0
            assert "Use 'mspc download' with the same parameters" in query_result.output

            # Verify the same parameters work for download (dry run)
            with patch("mspc.cli.MspcDownloader"):
                download_result = self.runner.invoke(
                    cli,
                    [
                        "download",
                        "--collection",
                        "sentinel-2-l2a",
                        "--geometry",
                        "area.gpkg",
                        "--start-date",
                        "2024-01-01",
                        "--end-date",
                        "2024-12-31",
                        "--cloud-cover",
                        "20",
                        "--dry-run",
                    ],
                )

                assert download_result.exit_code == 0
                assert "DRY RUN - Preview only" in download_result.output

    @patch("mspc.cli.TileDownloader")
    @patch("mspc.cli.MspcClient")
    def test_download_tile_command_help(self, mock_client_class, mock_downloader_class):
        """Test download-tile command help output."""
        result = self.runner.invoke(cli, ["download-tile", "--help"])

        assert result.exit_code == 0
        assert (
            "Download Sentinel-2 time series for a specific MGRS tile" in result.output
        )
        assert "--tile" in result.output
        assert "--start-date" in result.output
        assert "--end-date" in result.output
        assert "--cloud" in result.output

    @patch("mspc.cli.TileDownloader")
    @patch("mspc.cli.MspcClient")
    def test_download_tile_command_success(
        self, mock_client_class, mock_downloader_class, tmp_path
    ):
        """Test successful download-tile command execution."""
        # Setup mocks
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        mock_downloader = Mock()
        mock_downloader.download_tile_timeseries.return_value = [
            Path("test1.tif"),
            Path("test2.tif"),
        ]
        mock_downloader_class.return_value = mock_downloader

        result = self.runner.invoke(
            cli,
            [
                "download-tile",
                "--tile",
                "31TCJ",
                "--start-date",
                "2024-11-01",
                "--end-date",
                "2024-11-15",
                "--cloud",
                "50",
                "--output-dir",
                str(tmp_path),
                "--assets",
                "B04,B03,B02",
            ],
        )

        assert result.exit_code == 0
        assert "Successfully downloaded 2 files" in result.output

        # Verify method calls
        mock_client_class.assert_called_once()
        mock_downloader_class.assert_called_once()
        mock_downloader.download_tile_timeseries.assert_called_once_with(
            tile_id="31TCJ",
            start_date="2024-11-01",
            end_date="2024-11-15",
            output_dir=tmp_path,
            max_cloud_cover=50.0,
            assets=["B04", "B03", "B02"],
            naming_scheme="compact",
        )

    @patch("mspc.cli.TileDownloader")
    @patch("mspc.cli.MspcClient")
    def test_download_tile_command_missing_required_args(
        self, mock_client_class, mock_downloader_class
    ):
        """Test download-tile command with missing required arguments."""
        result = self.runner.invoke(cli, ["download-tile"])

        assert result.exit_code != 0
        assert "Missing option" in result.output

        result = self.runner.invoke(cli, ["download-tile", "--tile", "31TCJ"])

        assert result.exit_code != 0
        assert "Missing option" in result.output
