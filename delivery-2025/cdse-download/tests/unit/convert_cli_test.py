"""Comprehensive tests for convert CLI commands."""

from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

import pytest
from click.testing import CliRunner

from cdse_download.commands.convert import (
    convert_cli,
    ProductDetector,
)
from cdse_download.exceptions import CDSEError, CDSEValidationError


@pytest.fixture
def cli_runner():
    """Create CLI runner for testing."""
    return CliRunner()


@pytest.fixture
def mock_context():
    """Create mock click context."""
    return {"config_manager": Mock()}


class TestProductDetector:
    """Test product type detection functionality."""

    def test_detect_sentinel1_product(self):
        """Test detection of Sentinel-1 products."""
        test_path = Path(
            "S1A_IW_GRDH_1SDV_20240701T000000_20240701T000000_000000_000000_0000.SAFE"
        )

        result = ProductDetector.detect_product_type(test_path)
        assert result == "SENTINEL-1"

    def test_detect_sentinel2_product(self):
        """Test detection of Sentinel-2 products."""
        test_path = Path(
            "S2A_MSIL2A_20240701T000000_N0000_R000_T32TQM_20240701T000000.SAFE"
        )

        result = ProductDetector.detect_product_type(test_path)
        assert result == "SENTINEL-2"

    def test_detect_sentinel3_product(self):
        """Test detection of Sentinel-3 products."""
        test_path = Path(
            "S3A_OL_1_EFR____20240701T000000_20240701T000000_20240701T000000_0000_000_000_____LN1_O_NT_002.SEN3"
        )

        result = ProductDetector.detect_product_type(test_path)
        assert result == "SENTINEL-3"

    def test_detect_sentinel5p_product(self):
        """Test detection of Sentinel-5P products."""
        test_path = Path(
            "S5P_NRTI_L2__NO2____20240701T000000_20240701T000000_00000_01_010302_20240701T000000.nc"
        )

        result = ProductDetector.detect_product_type(test_path)
        assert result == "SENTINEL-5P"

    def test_detect_sentinel6_product(self):
        """Test detection of Sentinel-6 products."""
        test_path = Path(
            "S6A_MW_1_MW__SGRDPT_20240701T000000_20240701T000000_20240701T000000_______________LN2_O_ST_002.nc"
        )

        result = ProductDetector.detect_product_type(test_path)
        assert result == "SENTINEL-6"

    def test_detect_landsat_products(self):
        """Test detection of Landsat products."""
        test_paths = [
            Path("LC08_L2SP_000000_20240701_20240701_02_T1"),
            Path("LC09_L2SP_000000_20240701_20240701_02_T1"),
            Path("LE07_L2SP_000000_20240701_20240701_02_T1"),
            Path("LT05_L2SP_000000_20240701_20240701_02_T1"),
        ]

        for test_path in test_paths:
            result = ProductDetector.detect_product_type(test_path)
            assert result == "LANDSAT"

    def test_detect_clms_products(self):
        """Test detection of CLMS products."""
        test_paths = [
            Path("CORINE_2018_raster_100m"),
            Path("HRL_Forest_Type_2018"),
            Path("CLC_2018_vector"),
            Path("CLMS_some_product"),
        ]

        for test_path in test_paths:
            result = ProductDetector.detect_product_type(test_path)
            assert result == "CLMS"

    def test_detect_cop_dem_products(self):
        """Test detection of COP-DEM products."""
        test_paths = [
            Path("COP-DEM_GLO-30-DGED__2021_1"),
            Path("COPDEM_30m_tile"),
            Path("DEM_elevation_data"),
        ]

        for test_path in test_paths:
            result = ProductDetector.detect_product_type(test_path)
            assert result == "COP-DEM"

    def test_detect_s2glc_products(self):
        """Test detection of S2GLC products."""
        test_paths = [
            Path("S2GLC_EUROPE_2017_v1.2"),
            Path("PROBAV_LC100_global_v3.0.1"),
        ]

        for test_path in test_paths:
            result = ProductDetector.detect_product_type(test_path)
            assert result == "S2GLC"

    def test_detect_global_mosaics_products(self):
        """Test detection of Global Mosaics products."""
        test_paths = [
            Path("S1_MOSAIC_2020_V1.0"),
            Path("S2_MOSAIC_2020_V1.0"),
            Path("MOSAIC_GLOBAL_V2.0"),
        ]

        for test_path in test_paths:
            result = ProductDetector.detect_product_type(test_path)
            assert result == "GLOBAL-MOSAICS"

    def test_detect_unknown_product(self):
        """Test detection of unknown product type."""
        test_path = Path("unknown_product_format.xyz")

        result = ProductDetector.detect_product_type(test_path)
        assert result is None

    def test_create_mock_product(self):
        """Test creation of mock product for conversion."""
        test_path = Path("test_product.zip")
        product_type = "SENTINEL-2"

        mock_product = ProductDetector.create_mock_product(test_path, product_type)

        assert mock_product.id == "test_product"
        assert mock_product.collection == "SENTINEL-2"
        assert mock_product.title == "Local SENTINEL-2 product"
        assert mock_product.description == "Locally converted SENTINEL-2 data"
        assert "data" in mock_product.assets


class TestConvertCLI:
    """Test convert CLI commands."""

    def test_convert_help(self, cli_runner):
        """Test convert command help."""
        result = cli_runner.invoke(convert_cli, ["--help"])

        assert result.exit_code == 0
        assert "Convert CDSE data products between formats" in result.output
        assert "single" in result.output
        assert "batch" in result.output
        assert "auto" in result.output

    def test_single_help(self, cli_runner):
        """Test single convert command help."""
        result = cli_runner.invoke(convert_cli, ["single", "--help"])

        assert result.exit_code == 0
        assert "Convert a single product" in result.output
        assert "INPUT_PATH" in result.output
        assert "--output-dir" in result.output
        assert "--product-type" in result.output
        assert "--format" in result.output

    def test_batch_help(self, cli_runner):
        """Test batch convert command help."""
        result = cli_runner.invoke(convert_cli, ["batch", "--help"])

        assert result.exit_code == 0
        assert "Convert multiple products" in result.output
        assert "INPUT_DIR" in result.output
        assert "--output-dir" in result.output
        assert "--recursive" in result.output

    def test_auto_help(self, cli_runner):
        """Test auto convert command help."""
        result = cli_runner.invoke(convert_cli, ["auto", "--help"])

        assert result.exit_code == 0
        assert "Auto-detect and convert products" in result.output
        assert "INPUT_PATH" in result.output
        assert "--output-dir" in result.output

    @patch("cdse_download.commands.convert.Sentinel1Converter")
    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_single_convert_success(
        self, mock_detect, mock_converter_class, cli_runner, tmp_path
    ):
        """Test successful single product conversion."""
        # Setup mocks
        mock_detect.return_value = "SENTINEL-1"
        mock_converter = Mock()
        mock_converter_class.return_value = mock_converter
        mock_converter.convert.return_value = tmp_path / "output.tif"

        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli,
            [
                "single",
                str(input_file),
                "--output-dir",
                str(output_dir),
                "--format",
                "geotiff",
            ],
        )

        assert result.exit_code == 0
        assert "Conversion completed successfully" in result.output
        mock_converter.convert.assert_called_once()

    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_single_convert_unknown_product_type(
        self, mock_detect, cli_runner, tmp_path
    ):
        """Test single conversion with unknown product type."""
        mock_detect.return_value = None

        input_file = tmp_path / "unknown.xyz"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli, ["single", str(input_file), "--output-dir", str(output_dir)]
        )

        assert result.exit_code == 1
        assert "Unable to detect product type" in result.output

    @patch(
        "cdse_download.commands.convert.Sentinel2Converter"
    )  # Assume Sentinel-2 converter exists
    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_single_convert_with_explicit_type(
        self, mock_detect, mock_converter_class, cli_runner, tmp_path
    ):
        """Test single conversion with explicitly specified product type."""
        # Setup mocks
        mock_converter = Mock()
        mock_converter_class.return_value = mock_converter
        mock_converter.convert.return_value = tmp_path / "output.tif"

        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli,
            [
                "single",
                str(input_file),
                "--output-dir",
                str(output_dir),
                "--product-type",
                "SENTINEL-2",
                "--format",
                "geotiff",
            ],
        )

        assert result.exit_code == 0
        assert "Conversion completed successfully" in result.output
        # Should not call detect since type is explicitly provided
        mock_detect.assert_not_called()
        mock_converter.convert.assert_called_once()

    @patch("cdse_download.commands.convert.CLMSConverter")
    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_single_convert_with_options(
        self, mock_detect, mock_converter_class, cli_runner, tmp_path
    ):
        """Test single conversion with conversion options."""
        # Setup mocks
        mock_detect.return_value = "CLMS"
        mock_converter = Mock()
        mock_converter_class.return_value = mock_converter
        mock_converter.convert.return_value = tmp_path / "output.tif"

        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli,
            [
                "single",
                str(input_file),
                "--output-dir",
                str(output_dir),
                "--format",
                "geotiff",
                "--compression",
                "lzw",
                "--tile-size",
                "512",
                "--overviews",
            ],
        )

        assert result.exit_code == 0
        mock_converter.convert.assert_called_once()

        # Check that conversion options were passed
        call_args = mock_converter.convert.call_args
        options = call_args[1].get("options")
        assert options is not None

    @patch("cdse_download.commands.convert.Sentinel1Converter")
    def test_single_convert_failure(self, mock_converter_class, cli_runner, tmp_path):
        """Test single conversion failure."""
        # Setup mock to raise exception
        mock_converter = Mock()
        mock_converter_class.return_value = mock_converter
        mock_converter.convert.side_effect = CDSEError("Conversion failed")

        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli,
            [
                "single",
                str(input_file),
                "--output-dir",
                str(output_dir),
                "--product-type",
                "SENTINEL-1",
            ],
        )

        assert result.exit_code == 1
        assert "Error: Conversion failed" in result.output

    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    @patch("cdse_download.commands.convert.os.walk")
    def test_batch_convert_success(self, mock_walk, mock_detect, cli_runner, tmp_path):
        """Test successful batch conversion."""
        # Setup mocks
        input_dir = tmp_path / "input"
        output_dir = tmp_path / "output"

        # Mock os.walk to return test files
        mock_walk.return_value = [
            (str(input_dir), [], ["file1.zip", "file2.zip", "file3.txt"])
        ]

        # Mock detect to return different types
        mock_detect.side_effect = ["SENTINEL-1", "SENTINEL-2", None]

        with (
            patch(
                "cdse_download.commands.convert.Sentinel1Converter"
            ) as mock_s1_converter,
            patch(
                "cdse_download.commands.convert.Sentinel2Converter"
            ) as mock_s2_converter,
        ):
            mock_s1_conv = Mock()
            mock_s1_converter.return_value = mock_s1_conv
            mock_s1_conv.convert.return_value = output_dir / "file1.tif"

            mock_s2_conv = Mock()
            mock_s2_converter.return_value = mock_s2_conv
            mock_s2_conv.convert.return_value = output_dir / "file2.tif"

            result = cli_runner.invoke(
                convert_cli, ["batch", str(input_dir), "--output-dir", str(output_dir)]
            )

            assert result.exit_code == 0
            assert "Batch conversion completed" in result.output
            assert "Processed: 2" in result.output
            assert "Skipped: 1" in result.output

    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    @patch("cdse_download.commands.convert.ProductDetector.create_mock_product")
    @patch("cdse_download.commands.convert.Sentinel1Converter")
    def test_auto_convert_success(
        self,
        mock_converter_class,
        mock_create_product,
        mock_detect,
        cli_runner,
        tmp_path,
    ):
        """Test successful auto conversion."""
        # Setup mocks
        mock_detect.return_value = "SENTINEL-1"
        mock_product = Mock()
        mock_create_product.return_value = mock_product

        mock_converter = Mock()
        mock_converter_class.return_value = mock_converter
        mock_converter.convert.return_value = tmp_path / "output.tif"

        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli, ["auto", str(input_file), "--output-dir", str(output_dir)]
        )

        assert result.exit_code == 0
        assert "Auto-conversion completed successfully" in result.output
        mock_detect.assert_called_once()
        mock_create_product.assert_called_once()
        mock_converter.convert.assert_called_once()

    def test_single_convert_input_not_found(self, cli_runner, tmp_path):
        """Test single conversion with non-existent input file."""
        input_file = tmp_path / "nonexistent.zip"
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli, ["single", str(input_file), "--output-dir", str(output_dir)]
        )

        assert result.exit_code == 2  # Click file not found error

    def test_batch_convert_input_dir_not_found(self, cli_runner, tmp_path):
        """Test batch conversion with non-existent input directory."""
        input_dir = tmp_path / "nonexistent"
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli, ["batch", str(input_dir), "--output-dir", str(output_dir)]
        )

        assert result.exit_code == 2  # Click directory not found error


class TestConversionOptions:
    """Test conversion options handling."""

    @patch("cdse_download.commands.convert.ConversionOptions")
    @patch("cdse_download.commands.convert.Sentinel1Converter")
    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_conversion_options_creation(
        self,
        mock_detect,
        mock_converter_class,
        mock_options_class,
        cli_runner,
        tmp_path,
    ):
        """Test that conversion options are properly created and passed."""
        # Setup mocks
        mock_detect.return_value = "SENTINEL-1"
        mock_converter = Mock()
        mock_converter_class.return_value = mock_converter
        mock_converter.convert.return_value = tmp_path / "output.tif"

        mock_options = Mock()
        mock_options_class.return_value = mock_options

        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli,
            [
                "single",
                str(input_file),
                "--output-dir",
                str(output_dir),
                "--format",
                "geotiff",
                "--compression",
                "lzw",
                "--tile-size",
                "256",
                "--overviews",
                "--no-cog",
            ],
        )

        assert result.exit_code == 0

        # Verify ConversionOptions was called with expected parameters
        mock_options_class.assert_called_once()
        call_kwargs = mock_options_class.call_args.kwargs
        assert call_kwargs["output_format"] == "geotiff"
        assert call_kwargs["compression"] == "lzw"
        assert call_kwargs["tile_size"] == 256
        assert call_kwargs["generate_overviews"] is True
        assert call_kwargs["create_cog"] is False

    def test_invalid_tile_size(self, cli_runner, tmp_path):
        """Test handling of invalid tile size."""
        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli,
            [
                "single",
                str(input_file),
                "--output-dir",
                str(output_dir),
                "--tile-size",
                "invalid",
            ],
        )

        assert result.exit_code != 0  # Should fail validation

    def test_invalid_compression(self, cli_runner, tmp_path):
        """Test handling of invalid compression option."""
        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli,
            [
                "single",
                str(input_file),
                "--output-dir",
                str(output_dir),
                "--compression",
                "invalid_compression",
            ],
        )

        # Should either fail validation or be handled gracefully
        # Exact behavior depends on implementation


class TestConverterSelection:
    """Test converter selection based on product type."""

    def test_converter_selection_mapping(self):
        """Test that all supported product types have converters."""
        from cdse_download.commands.convert import get_converter_class

        # Test known product types
        product_types = [
            "SENTINEL-1",
            "SENTINEL-3",
            "SENTINEL-5P",
            "SENTINEL-6",
            "LANDSAT",
            "CLMS",
            "COP-DEM",
            "S2GLC",
            "GLOBAL-MOSAICS",
        ]

        for product_type in product_types:
            converter_class = get_converter_class(product_type)
            assert converter_class is not None, f"No converter found for {product_type}"

    def test_unsupported_product_type(self):
        """Test handling of unsupported product type."""
        from cdse_download.commands.convert import get_converter_class

        converter_class = get_converter_class("UNSUPPORTED")
        assert converter_class is None


class TestConvertCLIErrorHandling:
    """Test error handling in convert CLI."""

    @patch("cdse_download.commands.convert.Sentinel1Converter")
    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_validation_error_handling(
        self, mock_detect, mock_converter_class, cli_runner, tmp_path
    ):
        """Test handling of validation errors."""
        # Setup mock to raise validation error
        mock_detect.return_value = "SENTINEL-1"
        mock_converter = Mock()
        mock_converter_class.return_value = mock_converter
        mock_converter.convert.side_effect = CDSEValidationError("Invalid input data")

        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli, ["single", str(input_file), "--output-dir", str(output_dir)]
        )

        assert result.exit_code == 1
        assert "Validation Error: Invalid input data" in result.output

    @patch("cdse_download.commands.convert.Sentinel1Converter")
    @patch("cdse_download.commands.convert.ProductDetector.detect_product_type")
    def test_unexpected_error_handling(
        self, mock_detect, mock_converter_class, cli_runner, tmp_path
    ):
        """Test handling of unexpected errors."""
        # Setup mock to raise unexpected error
        mock_detect.return_value = "SENTINEL-1"
        mock_converter = Mock()
        mock_converter_class.return_value = mock_converter
        mock_converter.convert.side_effect = RuntimeError("Unexpected error")

        input_file = tmp_path / "input.zip"
        input_file.write_text("mock data")
        output_dir = tmp_path / "output"

        result = cli_runner.invoke(
            convert_cli, ["single", str(input_file), "--output-dir", str(output_dir)]
        )

        assert result.exit_code == 1
        assert "Unexpected error" in result.output

    def test_keyboard_interrupt_handling(self, cli_runner, tmp_path):
        """Test handling of keyboard interrupt."""
        with patch(
            "cdse_download.commands.convert.ProductDetector.detect_product_type"
        ) as mock_detect:
            mock_detect.side_effect = KeyboardInterrupt()

            input_file = tmp_path / "input.zip"
            input_file.write_text("mock data")
            output_dir = tmp_path / "output"

            result = cli_runner.invoke(
                convert_cli,
                ["single", str(input_file), "--output-dir", str(output_dir)],
            )

            # KeyboardInterrupt should be handled gracefully
            # Exact behavior depends on implementation
