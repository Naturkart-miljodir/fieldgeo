"""Tests for CLI functionality."""

from unittest.mock import Mock, patch
from click.testing import CliRunner
import tempfile
from pathlib import Path

from alphaearth.cli import cli, download, info, query


class TestCLI:
    """Test CLI commands."""

    def setup_method(self):
        """Set up test fixtures."""
        self.runner = CliRunner()

    def test_cli_help(self):
        """Test CLI help command."""
        result = self.runner.invoke(cli, ["--help"])
        assert result.exit_code == 0
        assert "AlphaEarth Satellite Embedding V1 Dataset" in result.output

    @patch("alphaearth.cli.setup_logging")
    @patch("alphaearth.cli.AlphaEarthClient")
    def test_cli_with_logging_options(self, mock_client_class, mock_setup_logging):
        """Test CLI with logging options."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            cli, ["--logfile", "/tmp/test.log", "--loglevel", "DEBUG", "info"]
        )
        assert result.exit_code == 0
        mock_setup_logging.assert_called_once_with("/tmp/test.log", "DEBUG")


class TestDownloadCommand:
    """Test download command."""

    def setup_method(self):
        """Set up test fixtures."""
        self.runner = CliRunner()

    def test_download_no_geometry_or_point(self):
        """Test download command without geometry or point."""
        result = self.runner.invoke(download, ["--date", "2023"])
        assert result.exit_code == 1
        assert "Must specify either --geometry or --point" in result.output

    def test_download_no_date_options(self):
        """Test download command without any date options."""
        result = self.runner.invoke(download, ["--point", "0", "0"])
        assert result.exit_code == 1
        assert "Must specify --date or year range" in result.output

    def test_download_conflicting_date_options(self):
        """Test download command with conflicting date options."""
        result = self.runner.invoke(
            download, ["--point", "0", "0", "--date", "2023", "--start-year", "2020"]
        )
        assert result.exit_code == 1
        assert (
            "--date is mutually exclusive with --start-year and --end-year"
            in result.output
        )

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("alphaearth.cli.load_geopackage")
    def test_download_with_geometry_file(self, mock_load_geopackage, mock_client_class):
        """Test download command with geometry file."""
        # Mock geopackage loading
        mock_gdf = Mock()
        mock_load_geopackage.return_value = mock_gdf

        # Mock client and query
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query
        mock_query.download.return_value = [Path("/tmp/test.tif")]
        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        with tempfile.NamedTemporaryFile(suffix=".gpkg") as tmp:
            result = self.runner.invoke(
                download,
                [
                    "--geometry",
                    tmp.name,
                    "--date",
                    "2023",
                ],
            )

        assert result.exit_code == 0
        assert "Successfully initiated download" in result.output
        mock_client.authenticate.assert_called_once()
        mock_client.filter_by_geometry.assert_called_once_with(mock_gdf)
        mock_query.filter_by_time.assert_called_once_with("2023-01-01", "2023-12-31")

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_download_with_point(self, mock_client_class):
        """Test download command with point coordinates."""
        # Mock client and query
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query
        mock_query.download.return_value = [Path("/tmp/test.tif")]
        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            download,
            [
                "--point",
                "10.0",
                "20.0",
                "--start-year",
                "2020",
                "--end-year",
                "2023",
            ],
        )

        assert result.exit_code == 0
        assert "Successfully initiated download" in result.output
        mock_client.filter_by_geometry.assert_called_once_with([10.0, 20.0])

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_download_with_project_id(self, mock_client_class):
        """Test download command with project ID."""
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query
        mock_query.download.return_value = []
        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            download,
            [
                "--project-id",
                "test-project",
                "--point",
                "0",
                "0",
                "--date",
                "2023",
            ],
        )

        assert result.exit_code == 0
        mock_client_class.assert_called_once_with("test-project")

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_download_no_files_found(self, mock_client_class):
        """Test download when no files are found."""
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query
        mock_query.download.return_value = []  # No files found
        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            download,
            [
                "--point",
                "0",
                "0",
                "--date",
                "2023",
            ],
        )

        assert result.exit_code == 0
        assert "No files found matching the query criteria" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_download_authentication_error(self, mock_client_class):
        """Test download with authentication error."""
        mock_client = Mock()
        mock_client.authenticate.side_effect = Exception("Auth failed")
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            download,
            [
                "--point",
                "0",
                "0",
                "--date",
                "2023",
            ],
        )

        assert result.exit_code == 1
        assert "Error: Auth failed" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_download_with_dry_run_flag(self, mock_client_class):
        """Test download command with --dry-run flag."""
        # Mock client and query
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query
        mock_query.download.return_value = [Path("/tmp/test_32UMG_20230101.tif")]
        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            download,
            [
                "--point",
                "10.0",
                "20.0",
                "--date",
                "2023",
                "--dry-run",
            ],
        )

        assert result.exit_code == 0
        assert "DRY-RUN:" in result.output
        assert "files would be downloaded" in result.output
        assert "No tasks were enqueued to Google Drive" in result.output

        # Verify the download method was called with dry_run=True
        mock_query.download.assert_called_once()
        call_args = mock_query.download.call_args
        # The call should be: download(path, prefix, s2_grids, dry_run)
        assert call_args[0][3]  # dry_run parameter should be True

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_download_with_s2_grids_flag(self, mock_client_class):
        """Test download command with --s2-grids/--numerical-grids flag."""
        # Mock client and query
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query
        mock_query.download.return_value = [Path("/tmp/test_33N561_20230101.tif")]
        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        # Test with --numerical-grids (s2_grids=False)
        result = self.runner.invoke(
            download,
            [
                "--point",
                "10.0",
                "20.0",
                "--date",
                "2023",
                "--numerical-grids",
                "--dry-run",
            ],
        )

        assert result.exit_code == 0

        # Verify the download method was called with s2_grids=False
        mock_query.download.assert_called_once()
        call_args = mock_query.download.call_args
        # The call should be: download(path, prefix, s2_grids, dry_run)
        assert not call_args[0][2]  # s2_grids parameter should be False


class TestInfoCommand:
    """Test info command."""

    def setup_method(self):
        """Set up test fixtures."""
        self.runner = CliRunner()

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_info_success(self, mock_client_class):
        """Test successful info command."""
        mock_client = Mock()
        mock_client.COLLECTION_ID = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(info)

        assert result.exit_code == 0
        assert "AlphaEarth Satellite Embedding V1 Dataset Information" in result.output
        assert "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL" in result.output
        assert "64 (bands A00-A63)" in result.output
        assert "Connected to Google Earth Engine" in result.output
        mock_client.authenticate.assert_called_once()

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_info_with_project_id(self, mock_client_class):
        """Test info command with project ID."""
        mock_client = Mock()
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(info, ["--project-id", "test-project"])

        assert result.exit_code == 0
        mock_client_class.assert_called_once_with("test-project")

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_info_authentication_error(self, mock_client_class):
        """Test info command with authentication error."""
        mock_client = Mock()
        mock_client.authenticate.side_effect = Exception("Auth failed")
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(info)

        assert result.exit_code == 1
        assert "Error: Auth failed" in result.output


class TestQueryCommand:
    """Test query command."""

    def setup_method(self):
        """Set up test fixtures."""
        self.runner = CliRunner()

    def test_query_no_geometry_or_point(self):
        """Test query command without geometry or point."""
        result = self.runner.invoke(query, ["--date", "2023"])
        assert result.exit_code == 1
        assert "Must specify either --geometry or --point" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("alphaearth.cli.load_geopackage")
    @patch("alphaearth.cli.datetime")
    def test_query_with_geometry_file(
        self, mock_datetime, mock_load_geopackage, mock_client_class
    ):
        """Test query command with geometry file."""
        # Mock geopackage loading
        mock_gdf = Mock()
        mock_load_geopackage.return_value = mock_gdf

        # Mock datetime
        mock_datetime.fromtimestamp.return_value.strftime.return_value = "2023-01-01"

        # Mock client and query
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query

        # Mock collection info
        mock_collection_info = {
            "features": [
                {
                    "id": "test_image_1",
                    "properties": {
                        "system:time_start": 1672531200000,  # 2023-01-01
                        "system:band_names": ["A00", "A01", "A02"],
                    },
                },
                {
                    "id": "test_image_2",
                    "properties": {
                        "system:time_start": 1672617600000,  # 2023-01-02
                        "system:band_names": ["A00", "A01", "A02"],
                    },
                },
            ]
        }
        mock_query.collection.getInfo.return_value = mock_collection_info
        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        with tempfile.NamedTemporaryFile(suffix=".gpkg") as tmp:
            result = self.runner.invoke(
                query,
                [
                    "--geometry",
                    tmp.name,
                    "--date",
                    "2023",
                ],
            )

        assert result.exit_code == 0
        assert "Query Results: 2 images found" in result.output
        assert "test_image_1" in result.output
        assert "test_image_2" in result.output
        assert "3 embedding dimensions" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_query_with_point(self, mock_client_class):
        """Test query command with point coordinates."""
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query
        mock_query.collection.getInfo.return_value = {"features": []}
        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            query,
            [
                "--point",
                "10.0",
                "20.0",
                "--date",
                "2023",
            ],
        )

        assert result.exit_code == 0
        assert "Query Results: 0 images found" in result.output
        mock_client.filter_by_geometry.assert_called_once_with([10.0, 20.0])

    @patch("alphaearth.cli.AlphaEarthClient")
    def test_query_authentication_error(self, mock_client_class):
        """Test query with authentication error."""
        mock_client = Mock()
        mock_client.authenticate.side_effect = Exception("Auth failed")
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            query,
            [
                "--point",
                "0",
                "0",
                "--date",
                "2023",
            ],
        )

        assert result.exit_code == 1
        assert "Error: Auth failed" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("alphaearth.cli.datetime")
    def test_query_verbose_flag(self, mock_datetime, mock_client_class):
        """Test query command with --verbose flag."""
        # Mock datetime
        mock_datetime.fromtimestamp.return_value.strftime.return_value = "2023-01-01"

        # Mock client and query
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query

        # Mock collection info with test image
        mock_query.collection.getInfo.return_value = {
            "features": [
                {
                    "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image",
                    "properties": {
                        "system:time_start": 1672531200000,  # 2023-01-01
                        "system:band_names": ["A00", "A01", "A02"],
                    },
                }
            ]
        }

        # Mock detailed metadata
        mock_detailed_metadata = {
            "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image",
            "spatial": {
                "projection": {"crs": "EPSG:32610"},
                "scale": 10.0,
                "bounds": {
                    "coordinates": [
                        [
                            [-120.0, 35.0],
                            [-119.0, 35.0],
                            [-119.0, 36.0],
                            [-120.0, 36.0],
                            [-120.0, 35.0],
                        ]
                    ]
                },
            },
            "bands": [{"id": "A00", "data_type": {"type": "float"}}],
            "properties": {"system:version": "1.0"},
        }

        mock_query.get_detailed_metadata.return_value = mock_detailed_metadata
        mock_query.format_verbose_metadata.return_value = "    Projection: 10N\n    CRS: EPSG:32610\n    Block ID: 10N350\n    Scale: 10.0m"

        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            query,
            [
                "--point",
                "10.0",
                "20.0",
                "--date",
                "2023",
                "--verbose",
            ],
        )

        assert result.exit_code == 0
        assert "Query Results: 1 images found" in result.output
        assert "Projection: 10N" in result.output
        assert "CRS: EPSG:32610" in result.output
        assert "Block ID: 10N350" in result.output
        mock_query.get_detailed_metadata.assert_called_once()
        mock_query.format_verbose_metadata.assert_called_once()

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("alphaearth.cli.datetime")
    def test_query_verbose_metadata_error(self, mock_datetime, mock_client_class):
        """Test query command with --verbose flag when metadata retrieval fails."""
        # Mock datetime
        mock_datetime.fromtimestamp.return_value.strftime.return_value = "2023-01-01"

        # Mock client and query
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query

        # Mock collection info with test image
        mock_query.collection.getInfo.return_value = {
            "features": [
                {
                    "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image",
                    "properties": {
                        "system:time_start": 1672531200000,  # 2023-01-01
                    },
                }
            ]
        }

        # Mock metadata error
        mock_query.get_detailed_metadata.side_effect = Exception("Metadata error")

        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            query,
            [
                "--point",
                "10.0",
                "20.0",
                "--date",
                "2023",
                "--verbose",
            ],
        )

        assert result.exit_code == 0
        assert "Query Results: 1 images found" in result.output
        assert "Metadata Error: Metadata error" in result.output

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("alphaearth.cli.datetime")
    def test_query_with_s2_grids_flag(self, mock_datetime, mock_client_class):
        """Test query command with --s2-grids flag."""
        # Mock datetime
        mock_datetime.fromtimestamp.return_value.strftime.return_value = "2023-01-01"

        # Mock client and query
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query

        # Mock collection info
        mock_query.collection.getInfo.return_value = {
            "features": [
                {
                    "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image",
                    "properties": {"system:time_start": 1672531200000},
                }
            ]
        }

        # Mock detailed metadata
        mock_detailed_metadata = {
            "id": "test",
            "spatial": {},
            "bands": [],
            "properties": {},
        }
        mock_query.get_detailed_metadata.return_value = mock_detailed_metadata
        mock_query.format_verbose_metadata.return_value = (
            "    Projection: 33N\n    CRS: EPSG:32633\n    Block ID: 33UMG"
        )

        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            query,
            ["--point", "10.0", "20.0", "--date", "2023", "--verbose", "--s2-grids"],
        )

        assert result.exit_code == 0
        # Check that format_verbose_metadata was called with s2_grids=True
        mock_query.format_verbose_metadata.assert_called_with(
            mock_detailed_metadata, True
        )

    @patch("alphaearth.cli.AlphaEarthClient")
    @patch("alphaearth.cli.datetime")
    def test_query_with_numerical_grids_flag(self, mock_datetime, mock_client_class):
        """Test query command with --numerical-grids flag."""
        # Mock datetime
        mock_datetime.fromtimestamp.return_value.strftime.return_value = "2023-01-01"

        # Mock client and query
        mock_client = Mock()
        mock_query = Mock()
        mock_query.filter_by_time.return_value = mock_query

        # Mock collection info
        mock_query.collection.getInfo.return_value = {
            "features": [
                {
                    "id": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL/test_image",
                    "properties": {"system:time_start": 1672531200000},
                }
            ]
        }

        # Mock detailed metadata
        mock_detailed_metadata = {
            "id": "test",
            "spatial": {},
            "bands": [],
            "properties": {},
        }
        mock_query.get_detailed_metadata.return_value = mock_detailed_metadata
        mock_query.format_verbose_metadata.return_value = (
            "    Projection: 33N\n    CRS: EPSG:32633\n    Block ID: 33N561"
        )

        mock_client.filter_by_geometry.return_value = mock_query
        mock_client_class.return_value = mock_client

        result = self.runner.invoke(
            query,
            [
                "--point",
                "10.0",
                "20.0",
                "--date",
                "2023",
                "--verbose",
                "--numerical-grids",
            ],
        )

        assert result.exit_code == 0
        # Check that format_verbose_metadata was called with s2_grids=False
        mock_query.format_verbose_metadata.assert_called_with(
            mock_detailed_metadata, False
        )
