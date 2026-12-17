"""Comprehensive tests for collections CLI commands."""

import json
from unittest.mock import Mock, patch, AsyncMock

import pytest
from click.testing import CliRunner

from cdse_download.commands.collections import (
    collections_cli,
    format_collections_table,
)
from cdse_download.exceptions import CDSEError, CDSEAuthenticationError


@pytest.fixture
def cli_runner():
    """Create CLI runner for testing."""
    return CliRunner()


@pytest.fixture
def mock_context():
    """Create mock click context."""
    return {"config_manager": Mock()}


@pytest.fixture
def sample_collections():
    """Sample collections data for testing."""
    return [
        {
            "id": "sentinel-2-l2a",
            "title": "Sentinel-2 Level 2A",
            "description": "Sentinel-2 Level 2A atmospheric corrected products",
            "license": "proprietary",
            "keywords": ["sentinel", "optical", "l2a", "atmospheric", "corrected"],
            "item_count": 1500000,
            "extent": {
                "temporal": {
                    "interval": [["2015-06-23T00:00:00Z", "2024-12-31T23:59:59Z"]]
                }
            },
        },
        {
            "id": "sentinel-1-grd",
            "title": "Sentinel-1 GRD",
            "description": "Sentinel-1 Ground Range Detected products",
            "license": "proprietary",
            "keywords": ["sentinel", "sar", "grd", "c-band"],
            "item_count": 800000,
            "extent": {
                "temporal": {
                    "interval": [["2014-10-03T00:00:00Z", "2024-12-31T23:59:59Z"]]
                }
            },
        },
        {
            "id": "landsat-8-l2",
            "title": "Landsat-8 Level 2",
            "description": "Landsat-8 Collection 2 Level-2 Science Products",
            "license": "proprietary",
            "keywords": ["landsat", "optical", "l2", "usgs"],
            "item_count": 300000,
            "extent": {
                "temporal": {
                    "interval": [["2013-04-11T00:00:00Z", "2024-12-31T23:59:59Z"]]
                }
            },
        },
    ]


class TestCollectionsCLI:
    """Test collections CLI commands."""

    def test_collections_help(self, cli_runner):
        """Test collections command help."""
        result = cli_runner.invoke(collections_cli, ["--help"])

        assert result.exit_code == 0
        assert "Discover and explore CDSE collections" in result.output
        assert "list" in result.output
        assert "info" in result.output
        assert "search" in result.output

    def test_list_help(self, cli_runner):
        """Test list subcommand help."""
        result = cli_runner.invoke(collections_cli, ["list", "--help"])

        assert result.exit_code == 0
        assert "List available collections" in result.output
        assert "--mission" in result.output
        assert "--data-type" in result.output
        assert "--output-format" in result.output

    def test_info_help(self, cli_runner):
        """Test info subcommand help."""
        result = cli_runner.invoke(collections_cli, ["info", "--help"])

        assert result.exit_code == 0
        assert "Show detailed information" in result.output
        assert "COLLECTION_ID" in result.output

    def test_search_help(self, cli_runner):
        """Test search subcommand help."""
        result = cli_runner.invoke(collections_cli, ["search", "--help"])

        assert result.exit_code == 0
        assert "Search collections by keywords" in result.output
        assert "KEYWORDS" in result.output
        assert "--output-format" in result.output

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_list_collections_success(self, mock_fetch, cli_runner, sample_collections):
        """Test successful collections listing."""
        mock_fetch.return_value = sample_collections

        result = cli_runner.invoke(collections_cli, ["list"])

        assert result.exit_code == 0
        assert "Found 3 collections" in result.output
        assert "sentinel-2-l2a" in result.output
        assert "sentinel-1-grd" in result.output
        assert "landsat-8-l2" in result.output

        mock_fetch.assert_called_once()

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_list_collections_detailed(
        self, mock_fetch, cli_runner, sample_collections
    ):
        """Test detailed collections listing."""
        mock_fetch.return_value = sample_collections

        result = cli_runner.invoke(collections_cli, ["list", "--details"])

        assert result.exit_code == 0
        assert "[1] sentinel-2-l2a" in result.output
        assert "Title: Sentinel-2 Level 2A" in result.output
        assert "Description: Sentinel-2 Level 2A atmospheric" in result.output
        assert (
            "Keywords: sentinel, optical, l2a, atmospheric, corrected" in result.output
        )
        assert "Items: 1,500,000" in result.output
        assert (
            "Temporal Coverage: 2015-06-23T00:00:00Z to 2024-12-31T23:59:59Z"
            in result.output
        )

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_list_collections_json_output(
        self, mock_fetch, cli_runner, sample_collections, tmp_path
    ):
        """Test collections listing with JSON output."""
        mock_fetch.return_value = sample_collections

        output_file = tmp_path / "collections.json"

        result = cli_runner.invoke(
            collections_cli,
            ["list", "--output-format", "json", "--output-file", str(output_file)],
        )

        assert result.exit_code == 0
        assert f"Results saved to {output_file}" in result.output
        assert output_file.exists()

        # Verify JSON content
        json_content = json.loads(output_file.read_text())
        assert "total_count" in json_content
        assert json_content["total_count"] == 3
        assert "collections" in json_content
        assert len(json_content["collections"]) == 3

    @patch("cdse_download.commands.collections.get_collections_by_mission")
    def test_list_collections_by_mission(
        self, mock_get_by_mission, cli_runner, sample_collections
    ):
        """Test collections listing filtered by mission."""
        # Return only Sentinel collections
        sentinel_collections = [c for c in sample_collections if "sentinel" in c["id"]]
        mock_get_by_mission.return_value = sentinel_collections

        result = cli_runner.invoke(collections_cli, ["list", "--mission", "sentinel"])

        assert result.exit_code == 0
        assert "Found 2 collections" in result.output
        assert "sentinel-2-l2a" in result.output
        assert "sentinel-1-grd" in result.output
        assert "landsat-8-l2" not in result.output

        mock_get_by_mission.assert_called_once_with("sentinel")

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_list_collections_no_results(self, mock_fetch, cli_runner):
        """Test collections listing with no results."""
        mock_fetch.return_value = []

        result = cli_runner.invoke(collections_cli, ["list"])

        assert result.exit_code == 0
        assert "No collections found" in result.output

    @patch("cdse_download.commands.collections.get_collection_metadata")
    def test_info_collection_success(
        self, mock_get_metadata, cli_runner, sample_collections
    ):
        """Test successful collection info retrieval."""
        mock_get_metadata.return_value = sample_collections[0]

        result = cli_runner.invoke(collections_cli, ["info", "sentinel-2-l2a"])

        assert result.exit_code == 0
        assert "Collection Information" in result.output
        assert "ID: sentinel-2-l2a" in result.output
        assert "Title: Sentinel-2 Level 2A" in result.output
        assert "Description: Sentinel-2 Level 2A atmospheric" in result.output

        mock_get_metadata.assert_called_once_with("sentinel-2-l2a")

    @patch("cdse_download.commands.collections.get_collection_metadata")
    def test_info_collection_not_found(self, mock_get_metadata, cli_runner):
        """Test collection info for non-existent collection."""
        mock_get_metadata.return_value = None

        result = cli_runner.invoke(collections_cli, ["info", "non-existent-collection"])

        assert result.exit_code == 1
        assert "Collection 'non-existent-collection' not found" in result.output

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_search_collections_success(
        self, mock_fetch, cli_runner, sample_collections
    ):
        """Test successful collection search by keywords."""
        mock_fetch.return_value = sample_collections

        result = cli_runner.invoke(collections_cli, ["search", "optical"])

        assert result.exit_code == 0
        assert "Found 2 collections matching 'optical'" in result.output
        assert "sentinel-2-l2a" in result.output
        assert "landsat-8-l2" in result.output
        assert "sentinel-1-grd" not in result.output  # SAR, not optical

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_search_collections_multiple_keywords(
        self, mock_fetch, cli_runner, sample_collections
    ):
        """Test collection search with multiple keywords."""
        mock_fetch.return_value = sample_collections

        result = cli_runner.invoke(collections_cli, ["search", "sentinel", "l2a"])

        assert result.exit_code == 0
        assert "Found 1 collections matching 'sentinel l2a'" in result.output
        assert "sentinel-2-l2a" in result.output
        assert "sentinel-1-grd" not in result.output  # Doesn't have l2a
        assert "landsat-8-l2" not in result.output  # Not sentinel

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_search_collections_no_matches(
        self, mock_fetch, cli_runner, sample_collections
    ):
        """Test collection search with no matches."""
        mock_fetch.return_value = sample_collections

        result = cli_runner.invoke(collections_cli, ["search", "nonexistent"])

        assert result.exit_code == 0
        assert "No collections found matching 'nonexistent'" in result.output

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_list_collections_error(self, mock_fetch, cli_runner):
        """Test collections listing with error."""
        mock_fetch.side_effect = CDSEError("API error")

        result = cli_runner.invoke(collections_cli, ["list"])

        assert result.exit_code == 1
        assert "Error: API error" in result.output

    @patch("cdse_download.commands.collections.get_collection_metadata")
    def test_info_collection_error(self, mock_get_metadata, cli_runner):
        """Test collection info with error."""
        mock_get_metadata.side_effect = CDSEError("Metadata error")

        result = cli_runner.invoke(collections_cli, ["info", "sentinel-2-l2a"])

        assert result.exit_code == 1
        assert "Error: Metadata error" in result.output

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_search_collections_error(self, mock_fetch, cli_runner):
        """Test collection search with error."""
        mock_fetch.side_effect = CDSEError("Search error")

        result = cli_runner.invoke(collections_cli, ["search", "optical"])

        assert result.exit_code == 1
        assert "Error: Search error" in result.output

    @patch("cdse_download.commands.collections.CDSEAuth")
    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_list_collections_with_auth(
        self, mock_fetch, mock_auth_class, cli_runner, sample_collections
    ):
        """Test collections listing with authentication."""
        mock_auth = Mock()
        mock_auth_class.return_value = mock_auth
        mock_fetch.return_value = sample_collections

        result = cli_runner.invoke(collections_cli, ["list"])

        assert result.exit_code == 0
        mock_auth_class.assert_called_once()
        mock_fetch.assert_called_once()

    @patch("cdse_download.commands.collections.CDSEAuth")
    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_list_collections_auth_failure(
        self, mock_fetch, mock_auth_class, cli_runner, sample_collections
    ):
        """Test collections listing with authentication failure."""
        mock_auth_class.side_effect = CDSEAuthenticationError("Auth failed")
        mock_fetch.return_value = sample_collections

        result = cli_runner.invoke(collections_cli, ["list", "--demo"])

        assert result.exit_code == 0
        assert "Running in demo mode" in result.output
        mock_fetch.assert_called_once()

    def test_list_collections_demo_mode(self, cli_runner):
        """Test collections listing in demo mode."""
        with patch(
            "cdse_download.commands.collections.fetch_available_collections"
        ) as mock_fetch:
            mock_fetch.return_value = []

            result = cli_runner.invoke(collections_cli, ["list", "--demo"])

            assert result.exit_code == 0
            assert "Running in demo mode" in result.output


class TestFormatCollectionsTable:
    """Test collections table formatting."""

    def test_format_collections_table_empty(self, capsys):
        """Test table formatting with empty collections list."""
        format_collections_table([], show_details=False)

        captured = capsys.readouterr()
        assert "No collections found." in captured.out

    def test_format_collections_table_compact(self, capsys, sample_collections):
        """Test compact table formatting."""
        format_collections_table(sample_collections, show_details=False)

        captured = capsys.readouterr()
        assert "Found 3 collections" in captured.out
        assert "sentinel-2-l2a" in captured.out
        assert "sentinel-1-grd" in captured.out
        assert "landsat-8-l2" in captured.out
        assert "1,500,000" in captured.out  # Item count for Sentinel-2

    def test_format_collections_table_detailed(self, capsys, sample_collections):
        """Test detailed table formatting."""
        format_collections_table(sample_collections, show_details=True)

        captured = capsys.readouterr()
        assert "[1] sentinel-2-l2a" in captured.out
        assert "Title: Sentinel-2 Level 2A" in captured.out
        assert "Description: Sentinel-2 Level 2A atmospheric" in captured.out
        assert (
            "Keywords: sentinel, optical, l2a, atmospheric, corrected" in captured.out
        )
        assert "Items: 1,500,000" in captured.out
        assert "Temporal Coverage:" in captured.out

    def test_format_collections_table_long_description(self, capsys):
        """Test table formatting with long description."""
        long_desc_collection = {
            "id": "test-collection",
            "title": "Test Collection",
            "description": "This is a very long description that exceeds the 200 character limit for table formatting and should be truncated with ellipsis to keep the output readable and properly formatted in the terminal display.",
            "keywords": ["test"],
            "item_count": 1000,
        }

        format_collections_table([long_desc_collection], show_details=True)

        captured = capsys.readouterr()
        assert (
            "Description: This is a very long description that exceeds the 200 character limit for table formatting and should be truncated with ellipsis to keep the output readable and properly..."
            in captured.out
        )

    def test_format_collections_table_many_keywords(self, capsys):
        """Test table formatting with many keywords."""
        many_keywords_collection = {
            "id": "test-collection",
            "title": "Test Collection",
            "description": "Test description",
            "keywords": [
                "keyword1",
                "keyword2",
                "keyword3",
                "keyword4",
                "keyword5",
                "keyword6",
                "keyword7",
            ],
            "item_count": 1000,
        }

        format_collections_table([many_keywords_collection], show_details=True)

        captured = capsys.readouterr()
        assert (
            "Keywords: keyword1, keyword2, keyword3, keyword4, keyword5 (and 2 more)"
            in captured.out
        )

    def test_format_collections_table_missing_fields(self, capsys):
        """Test table formatting with missing optional fields."""
        minimal_collection = {
            "id": "minimal-collection",
            "title": "Minimal Collection",
            # Missing description, keywords, item_count, extent
        }

        format_collections_table([minimal_collection], show_details=True)

        captured = capsys.readouterr()
        assert "[1] minimal-collection" in captured.out
        assert "Title: Minimal Collection" in captured.out
        # Should handle missing fields gracefully

    def test_format_collections_table_open_temporal_extent(self, capsys):
        """Test table formatting with open temporal extent."""
        open_extent_collection = {
            "id": "open-collection",
            "title": "Open Collection",
            "extent": {"temporal": {"interval": [[None, "2024-12-31T23:59:59Z"]]}},
        }

        format_collections_table([open_extent_collection], show_details=True)

        captured = capsys.readouterr()
        assert "Temporal Coverage: Open to 2024-12-31T23:59:59Z" in captured.out


class TestCollectionsCLIIntegration:
    """Test collections CLI integration aspects."""

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_collections_json_output_to_stdout(
        self, mock_fetch, cli_runner, sample_collections
    ):
        """Test JSON output to stdout."""
        mock_fetch.return_value = sample_collections

        result = cli_runner.invoke(collections_cli, ["list", "--output-format", "json"])

        assert result.exit_code == 0

        # Parse the JSON output
        json_data = json.loads(result.output)
        assert json_data["total_count"] == 3
        assert len(json_data["collections"]) == 3

    @patch("cdse_download.commands.collections.get_validator")
    @patch("cdse_download.commands.collections.get_translator")
    def test_collections_with_validation_and_translation(
        self, mock_get_translator, mock_get_validator, cli_runner
    ):
        """Test collections functionality with validation and translation."""
        # Setup mocks
        mock_validator = Mock()
        mock_get_validator.return_value = mock_validator

        mock_translator = Mock()
        mock_get_translator.return_value = mock_translator

        with patch(
            "cdse_download.commands.collections.fetch_available_collections"
        ) as mock_fetch:
            mock_fetch.return_value = []

            result = cli_runner.invoke(collections_cli, ["list"])

            assert result.exit_code == 0

    def test_collections_mission_filtering_options(self, cli_runner):
        """Test that mission filtering options are available."""
        result = cli_runner.invoke(collections_cli, ["list", "--help"])

        assert result.exit_code == 0
        assert "--mission" in result.output
        # Could test specific mission values if they're documented in help

    def test_collections_data_type_filtering_options(self, cli_runner):
        """Test that data type filtering options are available."""
        result = cli_runner.invoke(collections_cli, ["list", "--help"])

        assert result.exit_code == 0
        assert "--data-type" in result.output

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_collections_keyboard_interrupt(self, mock_fetch, cli_runner):
        """Test collections command keyboard interrupt handling."""
        mock_fetch.side_effect = KeyboardInterrupt()

        result = cli_runner.invoke(collections_cli, ["list"])

        # Click should handle KeyboardInterrupt gracefully
        # The exact behavior depends on Click's handling
        assert result.exit_code != 0 or "Aborted" in result.output


class TestCollectionsCLIErrorHandling:
    """Test error handling in collections CLI."""

    @patch("cdse_download.commands.collections.fetch_available_collections")
    def test_network_error_handling(self, mock_fetch, cli_runner):
        """Test handling of network errors."""
        mock_fetch.side_effect = CDSEError("Network connection failed")

        result = cli_runner.invoke(collections_cli, ["list"])

        assert result.exit_code == 1
        assert "Error: Network connection failed" in result.output

    @patch("cdse_download.commands.collections.get_collection_metadata")
    def test_collection_not_found_handling(self, mock_get_metadata, cli_runner):
        """Test handling when collection is not found."""
        mock_get_metadata.return_value = None

        result = cli_runner.invoke(collections_cli, ["info", "nonexistent"])

        assert result.exit_code == 1
        assert "Collection 'nonexistent' not found" in result.output

    def test_invalid_output_format(self, cli_runner):
        """Test handling of invalid output format."""
        result = cli_runner.invoke(
            collections_cli, ["list", "--output-format", "invalid"]
        )

        assert result.exit_code != 0
        # Click should handle invalid choice

    def test_missing_output_file_for_json(self, cli_runner):
        """Test JSON output without specifying output file."""
        # This should work (output to stdout) but test that it's handled properly
        with patch(
            "cdse_download.commands.collections.fetch_available_collections"
        ) as mock_fetch:
            mock_fetch.return_value = []

            result = cli_runner.invoke(
                collections_cli, ["list", "--output-format", "json"]
            )

            assert result.exit_code == 0
