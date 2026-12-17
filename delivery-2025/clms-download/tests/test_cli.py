"""
Tests for CLI commands.
"""

from click.testing import CliRunner
from pathlib import Path
import tempfile

from clms_download.cli import query_cli, download_cli


class TestQueryCLI:
    """Test clms-query CLI commands."""

    def test_query_cli_help(self):
        """Test that query CLI shows help."""
        runner = CliRunner()
        result = runner.invoke(query_cli, ["--help"])
        assert result.exit_code == 0
        assert "Query CLMS datasets" in result.output

    def test_find_help(self):
        """Test that find command shows help."""
        runner = CliRunner()
        result = runner.invoke(query_cli, ["find", "--help"])
        assert result.exit_code == 0
        assert "Find available datasets" in result.output

    def test_find_command(self):
        """Test find command with search term."""
        runner = CliRunner()
        result = runner.invoke(query_cli, ["find", "-s", "Season Maximum"])
        assert result.exit_code == 0
        assert "Found" in result.output
        # Check that search results contain some key elements
        assert (
            "Season Maximum" in result.output
            or "season maximum" in result.output.lower()
        )

    def test_find_command_with_country(self):
        """Test find command with country filter."""
        runner = CliRunner()
        result = runner.invoke(query_cli, ["find", "-c", "NO"])
        assert result.exit_code == 0
        assert "Found" in result.output

    def test_query_command(self):
        """Test query command with geopackage output."""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_output.gpkg"

            result = runner.invoke(
                query_cli,
                [
                    "query",
                    "clms-hrvpp-vi-smv-10m-europe-yearly",
                    "-o",
                    str(output_path),
                    "-c",
                    "NO",
                ],
            )

            assert result.exit_code == 0
            assert output_path.exists()
            assert "Saved" in result.output

    def test_query_command_with_bbox(self):
        """Test query command with bounding box."""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_bbox.gpkg"

            result = runner.invoke(
                query_cli,
                [
                    "query",
                    "clms-hrvpp-vi-smv-10m-europe-yearly",
                    "-o",
                    str(output_path),
                    "--bbox",
                    "5.0,58.0,10.0,62.0",
                ],
            )

            assert result.exit_code == 0
            assert output_path.exists()

    def test_query_command_with_dates(self):
        """Test query command with date filters."""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_dates.gpkg"

            result = runner.invoke(
                query_cli,
                [
                    "query",
                    "clms-hrvpp-vi-smv-10m-europe-yearly",
                    "-o",
                    str(output_path),
                    "--start-date",
                    "2020-01-01",
                    "--end-date",
                    "2022-12-31",
                ],
            )

            assert result.exit_code == 0
            assert output_path.exists()


class TestDownloadCLI:
    """Test clms-download CLI command."""

    def test_download_cli_help(self):
        """Test that download CLI shows help."""
        runner = CliRunner()
        result = runner.invoke(download_cli, ["--help"])
        assert result.exit_code == 0
        assert "Download datasets from geopackage" in result.output

    def test_download_missing_file(self):
        """Test download with missing geopackage file."""
        runner = CliRunner()
        result = runner.invoke(
            download_cli, ["nonexistent.gpkg", "-o", "/tmp/downloads"]
        )
        assert result.exit_code != 0

    def test_download_from_geopackage(self):
        """Test download from valid geopackage."""
        runner = CliRunner()

        with tempfile.TemporaryDirectory() as tmp_dir:
            # First create a geopackage
            output_path = Path(tmp_dir) / "test_download.gpkg"
            download_dir = Path(tmp_dir) / "downloads"

            # Create geopackage
            result = runner.invoke(
                query_cli,
                [
                    "query",
                    "clms-hrvpp-vi-smv-10m-europe-yearly",
                    "-o",
                    str(output_path),
                    "-c",
                    "NO",
                ],
            )
            assert result.exit_code == 0

            # Test download (will fail on actual URLs but should process geopackage)
            result = runner.invoke(
                download_cli,
                [str(output_path), "-o", str(download_dir), "--max-concurrent", "1"],
            )

            assert result.exit_code == 0
            assert download_dir.exists()
            assert "Download session complete" in result.output
