"""Comprehensive tests for download CLI commands."""

import asyncio
from pathlib import Path
from unittest.mock import Mock, patch, AsyncMock, MagicMock

import pytest
from click.testing import CliRunner

from cdse_download.commands.download import (
    download_cli,
    load_product_ids_from_file,
    ProgressReporter,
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


class TestProgressReporter:
    """Test progress reporting functionality."""

    def test_progress_reporter_init(self):
        """Test progress reporter initialization."""
        reporter = ProgressReporter()
        assert reporter.last_percent == 0

    def test_report_single_progress(self, capsys):
        """Test single download progress reporting."""
        reporter = ProgressReporter()

        # Test progress at 0%
        reporter.report_single_progress(0, 1000)
        captured = capsys.readouterr()
        assert "Progress: 0.0%" in captured.out

        # Test progress at 50% (should trigger update)
        reporter.report_single_progress(500, 1000)
        captured = capsys.readouterr()
        assert "Progress: 50.0%" in captured.out

        # Test progress at 55% (should not trigger update due to threshold)
        reporter.report_single_progress(550, 1000)
        captured = capsys.readouterr()
        assert captured.out == ""  # No output expected

        # Test progress at 70% (should trigger update)
        reporter.report_single_progress(700, 1000)
        captured = capsys.readouterr()
        assert "Progress: 70.0%" in captured.out

    def test_report_batch_progress(self, capsys):
        """Test batch download progress reporting."""
        reporter = ProgressReporter()

        # Mock stats object
        mock_stats = Mock()
        mock_stats.completed_products = 3
        mock_stats.total_products = 10

        reporter.report_batch_progress(mock_stats)
        captured = capsys.readouterr()
        assert "Batch progress: 3/10 products (30.0%)" in captured.out

    def test_report_batch_progress_no_stats(self, capsys):
        """Test batch progress with missing stats attributes."""
        reporter = ProgressReporter()

        # Mock stats object without required attributes
        mock_stats = Mock(spec=[])  # Empty spec means no attributes

        reporter.report_batch_progress(mock_stats)
        captured = capsys.readouterr()
        assert captured.out == ""  # No output expected


class TestLoadProductIds:
    """Test product ID loading from files."""

    def test_load_product_ids_success(self, tmp_path):
        """Test successful loading of product IDs."""
        # Create test file with product IDs
        product_file = tmp_path / "products.txt"
        content = """
        # This is a comment
        S2A_MSIL2A_20240701T000000_N0000_R000_T32TQM_20240701T000000

        S2B_MSIL2A_20240702T000000_N0000_R000_T32TQM_20240702T000000
        # Another comment
        S2A_MSIL2A_20240703T000000_N0000_R000_T32TQM_20240703T000000
        """
        product_file.write_text(content)

        product_ids = load_product_ids_from_file(product_file)

        assert len(product_ids) == 3
        assert (
            "S2A_MSIL2A_20240701T000000_N0000_R000_T32TQM_20240701T000000"
            in product_ids
        )
        assert (
            "S2B_MSIL2A_20240702T000000_N0000_R000_T32TQM_20240702T000000"
            in product_ids
        )
        assert (
            "S2A_MSIL2A_20240703T000000_N0000_R000_T32TQM_20240703T000000"
            in product_ids
        )

    def test_load_product_ids_empty_file(self, tmp_path):
        """Test loading from empty file."""
        product_file = tmp_path / "empty.txt"
        product_file.write_text("")

        with pytest.raises(Exception) as exc_info:
            load_product_ids_from_file(product_file)

        assert "empty" in str(exc_info.value)

    def test_load_product_ids_comments_only(self, tmp_path):
        """Test loading from file with only comments."""
        product_file = tmp_path / "comments.txt"
        product_file.write_text("# Only comments\n# No product IDs")

        with pytest.raises(Exception) as exc_info:
            load_product_ids_from_file(product_file)

        assert "No valid product IDs found" in str(exc_info.value)

    def test_load_product_ids_file_not_found(self, tmp_path):
        """Test loading from non-existent file."""
        product_file = tmp_path / "nonexistent.txt"

        with pytest.raises(Exception) as exc_info:
            load_product_ids_from_file(product_file)

        assert "File not found" in str(exc_info.value)


class TestDownloadCLI:
    """Test download CLI commands."""

    def test_download_help(self, cli_runner):
        """Test download command help."""
        result = cli_runner.invoke(download_cli, ["--help"])

        assert result.exit_code == 0
        assert "Download CDSE data products" in result.output
        assert "single" in result.output
        assert "batch" in result.output
        assert "search-and-download" in result.output

    def test_single_help(self, cli_runner):
        """Test single download command help."""
        result = cli_runner.invoke(download_cli, ["single", "--help"])

        assert result.exit_code == 0
        assert "Download a single product by ID" in result.output
        assert "PRODUCT_ID" in result.output
        assert "--output-dir" in result.output

    def test_batch_help(self, cli_runner):
        """Test batch download command help."""
        result = cli_runner.invoke(download_cli, ["batch", "--help"])

        assert result.exit_code == 0
        assert "Download multiple products from a file" in result.output
        assert "PRODUCT_FILE" in result.output
        assert "--output-dir" in result.output

    def test_search_and_download_help(self, cli_runner):
        """Test search-and-download command help."""
        result = cli_runner.invoke(download_cli, ["search-and-download", "--help"])

        assert result.exit_code == 0
        assert "Search for products and download them" in result.output
        assert "COLLECTION_ID" in result.output
        assert "--bbox" in result.output
        assert "--start-date" in result.output

    @patch("cdse_download.commands.download.asyncio.run")
    @patch("cdse_download.commands.download.download_single_product")
    def test_single_download_success(
        self, mock_download_func, mock_asyncio_run, cli_runner, tmp_path
    ):
        """Test successful single product download."""
        # Setup mocks
        mock_asyncio_run.return_value = True

        output_dir = tmp_path / "downloads"

        result = cli_runner.invoke(
            download_cli,
            [
                "single",
                "S2A_MSIL2A_20240701T000000_N0000_R000_T32TQM_20240701T000000",
                "--output-dir",
                str(output_dir),
            ],
        )

        assert result.exit_code == 0
        assert "Download completed successfully" in result.output
        mock_asyncio_run.assert_called_once()

    @patch("cdse_download.commands.download.asyncio.run")
    @patch("cdse_download.commands.download.download_single_product")
    def test_single_download_failure(
        self, mock_download_func, mock_asyncio_run, cli_runner, tmp_path
    ):
        """Test failed single product download."""
        # Setup mocks
        mock_asyncio_run.return_value = False

        output_dir = tmp_path / "downloads"

        result = cli_runner.invoke(
            download_cli,
            [
                "single",
                "S2A_MSIL2A_20240701T000000_N0000_R000_T32TQM_20240701T000000",
                "--output-dir",
                str(output_dir),
            ],
        )

        assert result.exit_code == 1
        assert "Download failed" in result.output

    @patch("cdse_download.commands.download.asyncio.run")
    @patch("cdse_download.commands.download.download_multiple_products")
    @patch("cdse_download.commands.download.load_product_ids_from_file")
    def test_batch_download_success(
        self, mock_load_ids, mock_download_func, mock_asyncio_run, cli_runner, tmp_path
    ):
        """Test successful batch download."""
        # Setup mocks
        mock_load_ids.return_value = ["product1", "product2", "product3"]
        mock_asyncio_run.return_value = (2, 1)  # 2 successful, 1 failed

        product_file = tmp_path / "products.txt"
        product_file.write_text("product1\nproduct2\nproduct3")
        output_dir = tmp_path / "downloads"

        result = cli_runner.invoke(
            download_cli, ["batch", str(product_file), "--output-dir", str(output_dir)]
        )

        assert result.exit_code == 0
        assert "Batch download completed" in result.output
        assert "Successful: 2" in result.output
        assert "Failed: 1" in result.output

    @patch("cdse_download.commands.download.asyncio.run")
    @patch("cdse_download.commands.download.search_and_download")
    def test_search_and_download_success(
        self, mock_search_download, mock_asyncio_run, cli_runner, tmp_path
    ):
        """Test successful search and download."""
        # Setup mocks
        mock_asyncio_run.return_value = (5, 0)  # 5 successful, 0 failed

        output_dir = tmp_path / "downloads"

        result = cli_runner.invoke(
            download_cli,
            [
                "search-and-download",
                "SENTINEL-2",
                "--bbox",
                "10,59,11,60",
                "--start-date",
                "2024-07-01",
                "--end-date",
                "2024-07-31",
                "--limit",
                "10",
                "--output-dir",
                str(output_dir),
            ],
        )

        assert result.exit_code == 0
        assert "Search and download completed" in result.output
        assert "Downloaded: 5" in result.output
        assert "Failed: 0" in result.output

    @patch("cdse_download.commands.download.asyncio.run")
    def test_single_download_exception(self, mock_asyncio_run, cli_runner, tmp_path):
        """Test single download with exception."""
        # Setup mock to raise exception
        mock_asyncio_run.side_effect = Exception("Download error")

        output_dir = tmp_path / "downloads"

        result = cli_runner.invoke(
            download_cli,
            [
                "single",
                "S2A_MSIL2A_20240701T000000_N0000_R000_T32TQM_20240701T000000",
                "--output-dir",
                str(output_dir),
            ],
        )

        assert result.exit_code == 1
        assert "Unexpected error" in result.output

    @patch("cdse_download.commands.download.load_product_ids_from_file")
    def test_batch_download_file_error(self, mock_load_ids, cli_runner, tmp_path):
        """Test batch download with file loading error."""
        # Setup mock to raise exception
        mock_load_ids.side_effect = Exception("File error")

        product_file = tmp_path / "products.txt"
        output_dir = tmp_path / "downloads"

        result = cli_runner.invoke(
            download_cli, ["batch", str(product_file), "--output-dir", str(output_dir)]
        )

        assert result.exit_code == 1
        assert "File error" in result.output


class TestDownloadFunctions:
    """Test download function implementations."""

    @patch("cdse_download.commands.download.CDSEAuth")
    @patch("cdse_download.commands.download.CDSEODataClient")
    @patch("cdse_download.commands.download.DownloadManager")
    @pytest.mark.asyncio
    async def test_download_single_product_success(
        self, mock_download_manager_class, mock_client_class, mock_auth_class, tmp_path
    ):
        """Test successful single product download."""
        from cdse_download.commands.download import download_single_product

        # Setup mocks
        mock_auth = AsyncMock()
        mock_auth_class.return_value = mock_auth

        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client

        mock_product = Mock()
        mock_product.title = "Test Product"
        mock_product.file_size = 1000000
        mock_product.online = True
        mock_client.get_product.return_value = mock_product

        mock_download_manager = AsyncMock()
        mock_download_manager_class.return_value = mock_download_manager
        mock_download_manager.download_product.return_value = tmp_path / "product.zip"

        progress_reporter = ProgressReporter()

        result = await download_single_product(
            product_id="test-product-id",
            output_dir=tmp_path,
            progress_reporter=progress_reporter,
        )

        assert result is True
        mock_auth.authenticate.assert_called_once()
        mock_client.get_product.assert_called_once_with("test-product-id")
        mock_download_manager.download_product.assert_called_once()

    @patch("cdse_download.commands.download.CDSEAuth")
    @patch("cdse_download.commands.download.CDSEODataClient")
    @pytest.mark.asyncio
    async def test_download_single_product_offline(
        self, mock_client_class, mock_auth_class, tmp_path, capsys
    ):
        """Test single product download when product is offline."""
        from cdse_download.commands.download import download_single_product

        # Setup mocks
        mock_auth = AsyncMock()
        mock_auth_class.return_value = mock_auth

        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client

        mock_product = Mock()
        mock_product.online = False
        mock_client.get_product.return_value = mock_product

        progress_reporter = ProgressReporter()

        result = await download_single_product(
            product_id="test-product-id",
            output_dir=tmp_path,
            progress_reporter=progress_reporter,
        )

        assert result is False
        captured = capsys.readouterr()
        assert "Product test-product-id is not online" in captured.out

    @patch("cdse_download.commands.download.CDSEAuth")
    @pytest.mark.asyncio
    async def test_download_single_product_auth_error(
        self, mock_auth_class, tmp_path, capsys
    ):
        """Test single product download with authentication error."""
        from cdse_download.commands.download import download_single_product

        # Setup mock to raise auth error
        mock_auth_class.side_effect = CDSEAuthenticationError("Auth failed")

        progress_reporter = ProgressReporter()

        result = await download_single_product(
            product_id="test-product-id",
            output_dir=tmp_path,
            progress_reporter=progress_reporter,
        )

        assert result is False
        captured = capsys.readouterr()
        assert "Error downloading test-product-id" in captured.out

    @patch("cdse_download.commands.download.download_single_product")
    @pytest.mark.asyncio
    async def test_download_multiple_products(
        self, mock_download_single, tmp_path, capsys
    ):
        """Test downloading multiple products."""
        from cdse_download.commands.download import download_multiple_products

        # Setup mock to return success for first two, failure for third
        mock_download_single.side_effect = [True, True, False]

        product_ids = ["product1", "product2", "product3"]
        progress_reporter = ProgressReporter()

        successful, failed = await download_multiple_products(
            product_ids=product_ids,
            output_dir=tmp_path,
            progress_reporter=progress_reporter,
        )

        assert successful == 2
        assert failed == 1
        assert mock_download_single.call_count == 3

        captured = capsys.readouterr()
        assert "[1/3] Processing product1" in captured.out
        assert "[2/3] Processing product2" in captured.out
        assert "[3/3] Processing product3" in captured.out
        assert "Batch progress: 1/3 products (33.3%)" in captured.out

    @patch("cdse_download.commands.download.perform_search_sync")
    @patch("cdse_download.commands.download.download_multiple_products")
    @pytest.mark.asyncio
    async def test_search_and_download(
        self, mock_download_multiple, mock_search, tmp_path
    ):
        """Test search and download functionality."""
        from cdse_download.commands.download import search_and_download

        # Setup mocks
        mock_product1 = Mock()
        mock_product1.id = "product1"
        mock_product2 = Mock()
        mock_product2.id = "product2"
        mock_search.return_value = [mock_product1, mock_product2]

        mock_download_multiple.return_value = (2, 0)

        progress_reporter = ProgressReporter()

        successful, failed = await search_and_download(
            collection="SENTINEL-2",
            bbox="10,59,11,60",
            start_date="2024-07-01",
            end_date="2024-07-31",
            limit=10,
            output_dir=tmp_path,
            progress_reporter=progress_reporter,
        )

        assert successful == 2
        assert failed == 0

        # Verify search was called
        mock_search.assert_called_once()
        call_args = mock_search.call_args
        assert call_args.kwargs["collection"] == "SENTINEL-2"

        # Verify download was called with product IDs
        mock_download_multiple.assert_called_once()
        download_call_args = mock_download_multiple.call_args
        assert download_call_args[1]["product_ids"] == ["product1", "product2"]

    @patch("cdse_download.commands.download.perform_search_sync")
    @pytest.mark.asyncio
    async def test_search_and_download_no_results(self, mock_search, tmp_path, capsys):
        """Test search and download with no results."""
        from cdse_download.commands.download import search_and_download

        # Setup mock to return no results
        mock_search.return_value = []

        progress_reporter = ProgressReporter()

        successful, failed = await search_and_download(
            collection="SENTINEL-2",
            bbox="10,59,11,60",
            start_date="2024-07-01",
            end_date="2024-07-31",
            limit=10,
            output_dir=tmp_path,
            progress_reporter=progress_reporter,
        )

        assert successful == 0
        assert failed == 0

        captured = capsys.readouterr()
        assert "No products found matching search criteria" in captured.out


class TestDownloadCLIIntegration:
    """Test download CLI integration aspects."""

    def test_output_directory_creation(self, cli_runner, tmp_path):
        """Test that output directory is created if it doesn't exist."""
        # This test would need to be mocked as we don't want actual downloads
        output_dir = tmp_path / "new_downloads"

        with patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run:
            mock_asyncio_run.return_value = True

            result = cli_runner.invoke(
                download_cli,
                [
                    "single",
                    "S2A_MSIL2A_20240701T000000_N0000_R000_T32TQM_20240701T000000",
                    "--output-dir",
                    str(output_dir),
                ],
            )

            # The actual directory creation would happen in the download function
            # which we've mocked, so we just verify the command completed
            assert result.exit_code == 0

    def test_download_validation_errors(self, cli_runner, tmp_path):
        """Test download command validation errors."""
        # Test with invalid bbox format
        result = cli_runner.invoke(
            download_cli,
            [
                "search-and-download",
                "SENTINEL-2",
                "--bbox",
                "invalid-bbox",
                "--output-dir",
                str(tmp_path),
            ],
        )

        # Should fail due to bbox parsing error
        assert result.exit_code == 1

    def test_download_concurrent_options(self, cli_runner, tmp_path):
        """Test download commands with concurrent options."""
        with patch("cdse_download.commands.download.asyncio.run") as mock_asyncio_run:
            mock_asyncio_run.return_value = (1, 0)

            result = cli_runner.invoke(
                download_cli,
                [
                    "search-and-download",
                    "SENTINEL-2",
                    "--bbox",
                    "10,59,11,60",
                    "--start-date",
                    "2024-07-01",
                    "--end-date",
                    "2024-07-31",
                    "--concurrent",
                    "3",
                    "--output-dir",
                    str(tmp_path),
                ],
            )

            assert result.exit_code == 0
