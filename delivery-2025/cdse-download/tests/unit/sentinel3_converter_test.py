"""Tests for Sentinel-3 converter functionality."""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.sentinel3_converter import Sentinel3Converter
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct


class TestSentinel3Converter:
    """Test suite for Sentinel3Converter class."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield Path(tmp_dir)

    @pytest.fixture
    def conversion_options(self, temp_dir):
        """Create conversion options for testing."""
        return ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir,
            compress_output=True,
            validate_output=True,
            preserve_metadata=True,
        )

    @pytest.fixture
    def sentinel3_converter(self, conversion_options):
        """Create Sentinel3Converter instance."""
        return Sentinel3Converter(conversion_options)

    @pytest.fixture
    def sample_sentinel3_product(self):
        """Create sample Sentinel-3 product for testing."""
        return CDSEProduct(
            id="S3A_OL_1_EFR_20240615T103031_20240615T103331_20240615T124455_0179_111_094_2340_PS1_O_NT_004.SEN3",
            collection="SENTINEL-3",
            title="Sentinel-3 OLCI Level 1 EFR",
            description="OLCI Level 1 EFR Product",
            geometry={
                "type": "Polygon",
                "coordinates": [[[-10, 40], [10, 40], [10, 60], [-10, 60], [-10, 40]]],
            },
            properties={},
            assets={
                "product": CDSEAsset(
                    href="https://example.com/product.zip",
                    title="Product",
                    media_type="application/zip",
                    file_size=1000000,
                    roles=["data"],
                )
            },
            download_url="https://example.com/download",
            file_size=1000000,
            checksum="abc123",
            processing_level="L1",
            platform="SENTINEL-3A",
            instrument="OLCI",
            product_type="OL_1_EFR",
            sensing_time=datetime(2024, 6, 15, 10, 30, 31),
        )

    def test_initialization(self, sentinel3_converter):
        """Test Sentinel3Converter initialization."""
        assert sentinel3_converter.converter_name == "Sentinel3Converter"
        assert "SAFE" in sentinel3_converter.supported_input_formats
        assert "NetCDF" in sentinel3_converter.supported_input_formats
        assert "GeoTIFF" in sentinel3_converter.supported_output_formats
        assert "COG" in sentinel3_converter.supported_output_formats
        assert sentinel3_converter.supported_instruments == ["OLCI", "SLSTR", "SRAL"]

    def test_extract_product_format(
        self, sentinel3_converter, sample_sentinel3_product
    ):
        """Test product format extraction."""
        format_str = sentinel3_converter._extract_product_format(
            sample_sentinel3_product
        )
        assert format_str == "SAFE"

    def test_extract_product_format_unknown(self, sentinel3_converter):
        """Test product format extraction for unknown platform."""
        product = CDSEProduct(
            id="UNKNOWN_PRODUCT",
            collection="UNKNOWN",
            title="Unknown Product",
            description="Unknown Product",
            geometry={},
            properties={},
            assets={},
            download_url="",
            file_size=0,
            checksum="",
            processing_level="",
            platform="UNKNOWN",
            instrument="UNKNOWN",
            product_type="",
            sensing_time=datetime.now(),
        )
        format_str = sentinel3_converter._extract_product_format(product)
        assert format_str == "UNKNOWN"

    def test_get_output_extension(self, sentinel3_converter):
        """Test output extension generation."""
        extension = sentinel3_converter._get_output_extension()
        assert extension == ""  # Individual band files have their own extensions

    def test_determine_instrument_from_product(
        self, sentinel3_converter, sample_sentinel3_product
    ):
        """Test instrument determination from product metadata."""
        netcdf_files = [Path("dummy.nc")]
        instrument = sentinel3_converter._determine_instrument(
            sample_sentinel3_product, netcdf_files
        )
        assert instrument == "OLCI"

    def test_determine_instrument_from_filenames(
        self, sentinel3_converter, sample_sentinel3_product
    ):
        """Test instrument determination from NetCDF file names."""
        # Create a product without instrument info to test filename-based detection
        product_no_instrument = CDSEProduct(
            id="S3A_TEST",
            collection="SENTINEL-3",
            title="Test Product",
            description="Test",
            geometry={},
            properties={},
            assets={},
            download_url="",
            file_size=0,
            checksum="",
            processing_level="",
            platform="SENTINEL-3A",
            instrument="",  # No instrument info
            product_type="",
            sensing_time=datetime.now(),
        )

        # Test OLCI detection
        olci_files = [Path("olci_radiance.nc"), Path("other.nc")]
        instrument = sentinel3_converter._determine_instrument(
            product_no_instrument, olci_files
        )
        assert instrument == "OLCI"

        # Test SLSTR detection
        slstr_files = [Path("slstr_radiance.nc"), Path("other.nc")]
        instrument = sentinel3_converter._determine_instrument(
            product_no_instrument, slstr_files
        )
        assert instrument == "SLSTR"

        # Test SRAL detection
        sral_files = [Path("sral_measurement.nc"), Path("other.nc")]
        instrument = sentinel3_converter._determine_instrument(
            product_no_instrument, sral_files
        )
        assert instrument == "SRAL"

    def test_find_band_file(self, sentinel3_converter, temp_dir):
        """Test finding band files in NetCDF list."""
        # Create dummy NetCDF files
        nc_files = [
            temp_dir / "oa01_radiance.nc",
            temp_dir / "oa02_radiance.nc",
            temp_dir / "other.nc",
        ]

        for nc_file in nc_files:
            nc_file.touch()

        # Test finding by filename
        found_file = sentinel3_converter._find_band_file(nc_files, "Oa01")
        assert found_file == nc_files[0]

        # Test not found
        found_file = sentinel3_converter._find_band_file(nc_files, "NonExistent")
        assert found_file is None

    def test_find_sral_measurement_file(self, sentinel3_converter, temp_dir):
        """Test finding SRAL measurement file."""
        # Create dummy files
        nc_files = [temp_dir / "standard_measurement.nc", temp_dir / "other.nc"]

        for nc_file in nc_files:
            nc_file.touch()

        # Test finding measurement file
        found_file = sentinel3_converter._find_sral_measurement_file(nc_files)
        assert found_file == nc_files[0]

        # Test with no measurement file
        other_files = [temp_dir / "other.nc"]
        found_file = sentinel3_converter._find_sral_measurement_file(other_files)
        assert found_file == other_files[0]  # Returns first file as fallback

    def test_create_geotiff_tags(self, sentinel3_converter, sample_sentinel3_product):
        """Test GeoTIFF metadata tags creation using modernized approach."""
        # Test that the converter uses the standardized utility approach
        # The _create_geotiff_tags method was removed in favor of create_standardized_geotiff

        # Test band wavelength extraction
        wavelength = sentinel3_converter._get_band_wavelength("Oa01")
        assert wavelength == [400.0]

        # Test band resolution extraction
        resolution = sentinel3_converter._get_band_resolution("Oa01")
        assert resolution == 300.0

        # Test data type determination
        data_type = sentinel3_converter._determine_band_data_type("Oa01")
        assert data_type == "continuous"

        # Test modernized metadata approach works
        metadata = sentinel3_converter.get_conversion_metadata(sample_sentinel3_product)
        assert "converter" in metadata
        assert "conversion_time" in metadata
        assert "conversion_options" in metadata
        assert metadata["converter"] == "Sentinel3Converter"

    def test_extract_spatial_metadata_from_files(self, sentinel3_converter, temp_dir):
        """Test spatial metadata extraction from files."""
        # Create dummy files
        tiff_files = [temp_dir / "oa01_radiance.tif", temp_dir / "oa02_radiance.tif"]
        json_files = [temp_dir / "metadata.json"]

        for file_path in tiff_files + json_files:
            file_path.touch()

        # Mock the test to avoid actual rasterio reading
        with patch("rasterio.open") as mock_open:
            mock_src = Mock()
            mock_src.width = 1000
            mock_src.height = 1000
            mock_src.dtypes = ["uint16"]
            mock_src.crs = "EPSG:4326"
            mock_src.transform = [0.003, 0, -180, 0, -0.003, 90]
            mock_src.bounds = [-180, -90, 180, 90]
            mock_src.res = [0.003, 0.003]
            mock_open.return_value.__enter__.return_value = mock_src

            spatial_info = sentinel3_converter._extract_spatial_metadata_from_files(
                tiff_files
            )

            assert "bands" in spatial_info
            assert len(spatial_info["bands"]) == 2
            assert "oa01_radiance" in spatial_info["bands"]
            assert "oa02_radiance" in spatial_info["bands"]

    @patch(
        "cdse_download.conversion.sentinel3_converter.FileHandler.is_valid_safe_directory"
    )
    def test_validate_sentinel3_safe_invalid_directory(
        self, mock_is_valid, sentinel3_converter, temp_dir
    ):
        """Test validation of invalid SAFE directory."""
        mock_is_valid.return_value = False

        with pytest.raises(CDSEValidationError, match="Invalid SAFE directory"):
            sentinel3_converter._validate_sentinel3_safe(temp_dir)

    def test_validate_sentinel3_safe_missing_manifest(
        self, sentinel3_converter, temp_dir
    ):
        """Test validation with missing manifest file."""
        # Create a directory structure without manifest
        with patch(
            "cdse_download.conversion.sentinel3_converter.FileHandler.is_valid_safe_directory",
            return_value=True,
        ):
            with pytest.raises(CDSEValidationError, match="Missing manifest.safe"):
                sentinel3_converter._validate_sentinel3_safe(temp_dir)

    def test_validate_sentinel3_safe_no_netcdf_files(
        self, sentinel3_converter, temp_dir
    ):
        """Test validation with no NetCDF files."""
        # Create manifest file
        manifest_path = temp_dir / "manifest.safe"
        manifest_path.touch()

        with patch(
            "cdse_download.conversion.sentinel3_converter.FileHandler.is_valid_safe_directory",
            return_value=True,
        ):
            with pytest.raises(CDSEValidationError, match="No NetCDF files found"):
                sentinel3_converter._validate_sentinel3_safe(temp_dir)

    def test_validate_sentinel3_safe_valid(self, sentinel3_converter, temp_dir):
        """Test validation of valid SAFE directory."""
        # Create manifest file and NetCDF file
        manifest_path = temp_dir / "manifest.safe"
        manifest_path.touch()
        nc_path = temp_dir / "data.nc"
        nc_path.touch()

        with patch(
            "cdse_download.conversion.sentinel3_converter.FileHandler.is_valid_safe_directory",
            return_value=True,
        ):
            # Should not raise any exception
            sentinel3_converter._validate_sentinel3_safe(temp_dir)

    def test_find_netcdf_files(self, sentinel3_converter, temp_dir):
        """Test finding NetCDF files in SAFE directory."""
        # Create NetCDF files
        nc_files = [
            temp_dir / "data1.nc",
            temp_dir / "data2.NC",
            temp_dir / "subdir" / "data3.nc",
        ]

        # Create subdirectory
        (temp_dir / "subdir").mkdir()

        for nc_file in nc_files:
            nc_file.touch()

        found_files = sentinel3_converter._find_netcdf_files(temp_dir)
        assert len(found_files) == 3
        assert all(f.suffix.lower() == ".nc" for f in found_files)

    @patch(
        "cdse_download.conversion.sentinel3_converter.FileHandler.extract_safe_archive"
    )
    @pytest.mark.asyncio
    async def test_extract_safe_archive_zip(
        self, mock_extract, sentinel3_converter, temp_dir
    ):
        """Test extracting ZIP SAFE archive."""
        zip_path = temp_dir / "archive.zip"
        zip_path.touch()
        extracted_path = temp_dir / "extracted"
        extracted_path.mkdir()

        mock_extract.return_value = extracted_path

        result = await sentinel3_converter._extract_safe_archive(zip_path)
        assert result == extracted_path
        mock_extract.assert_called_once_with(zip_path)

    @pytest.mark.asyncio
    async def test_extract_safe_archive_directory(self, sentinel3_converter, temp_dir):
        """Test extracting directory SAFE archive."""
        result = await sentinel3_converter._extract_safe_archive(temp_dir)
        assert result == temp_dir

    @pytest.mark.asyncio
    async def test_extract_safe_archive_unsupported(
        self, sentinel3_converter, temp_dir
    ):
        """Test extracting unsupported format."""
        unsupported_path = temp_dir / "archive.tar"
        unsupported_path.touch()

        with pytest.raises(CDSEValidationError, match="Unsupported input format"):
            await sentinel3_converter._extract_safe_archive(unsupported_path)

    @pytest.mark.asyncio
    async def test_validate_converted_output_missing_directory(
        self, sentinel3_converter, temp_dir
    ):
        """Test validation of missing output directory."""
        missing_dir = temp_dir / "missing"
        product = Mock()

        with pytest.raises(
            CDSEValidationError, match="Output directory does not exist"
        ):
            await sentinel3_converter.validate_converted_output(missing_dir, product)

    @pytest.mark.asyncio
    async def test_validate_converted_output_not_directory(
        self, sentinel3_converter, temp_dir
    ):
        """Test validation of non-directory output path."""
        file_path = temp_dir / "file.txt"
        file_path.touch()
        product = Mock()

        with pytest.raises(CDSEValidationError, match="Output path is not a directory"):
            await sentinel3_converter.validate_converted_output(file_path, product)

    @pytest.mark.asyncio
    async def test_validate_converted_output_no_files(
        self, sentinel3_converter, temp_dir
    ):
        """Test validation with no converted files."""
        empty_dir = temp_dir / "empty"
        empty_dir.mkdir()
        product = Mock()

        with pytest.raises(CDSEValidationError, match="No converted files found"):
            await sentinel3_converter.validate_converted_output(empty_dir, product)

    @pytest.mark.asyncio
    async def test_validate_converted_output_success(
        self, sentinel3_converter, temp_dir
    ):
        """Test successful validation."""
        # Create mock GeoTIFF file
        tiff_file = temp_dir / "test.tif"
        tiff_file.touch()

        # Create mock JSON file
        json_file = temp_dir / "metadata.json"
        json_file.write_text('{"test": "data"}')

        product = Mock()

        with patch("rasterio.open") as mock_open:
            mock_src = Mock()
            mock_src.count = 1
            mock_src.width = 1000
            mock_src.height = 1000
            mock_src.read.return_value = Mock(mask=Mock(all=Mock(return_value=False)))
            mock_open.return_value.__enter__.return_value = mock_src

            # Should not raise any exception
            result = await sentinel3_converter.validate_converted_output(
                temp_dir, product
            )
            assert result is True

    @pytest.mark.asyncio
    async def test_validate_converted_output_invalid_geotiff(
        self, sentinel3_converter, temp_dir
    ):
        """Test validation with invalid GeoTIFF."""
        # Create mock GeoTIFF file
        tiff_file = temp_dir / "test.tif"
        tiff_file.touch()
        product = Mock()

        with patch("rasterio.open") as mock_open:
            mock_src = Mock()
            mock_src.count = 0  # Invalid: no bands
            mock_open.return_value.__enter__.return_value = mock_src

            with pytest.raises(CDSEValidationError, match="GeoTIFF has no bands"):
                await sentinel3_converter.validate_converted_output(temp_dir, product)

    @pytest.mark.asyncio
    async def test_validate_converted_output_invalid_json(
        self, sentinel3_converter, temp_dir
    ):
        """Test validation with invalid JSON."""
        # Create invalid JSON file
        json_file = temp_dir / "metadata.json"
        json_file.write_text('{"invalid": json}')  # Invalid JSON

        product = Mock()

        with pytest.raises(CDSEValidationError, match="Output validation failed"):
            await sentinel3_converter.validate_converted_output(temp_dir, product)

    def test_band_definitions(self, sentinel3_converter):
        """Test band definitions for different instruments."""
        # Test OLCI bands
        assert len(sentinel3_converter.olci_bands) == 21
        assert sentinel3_converter.olci_bands[0] == "Oa01"
        assert sentinel3_converter.olci_bands[-1] == "Oa21"

        # Test SLSTR bands
        assert len(sentinel3_converter.slstr_bands) == 11
        assert "S1" in sentinel3_converter.slstr_bands
        assert "S9" in sentinel3_converter.slstr_bands
        assert "F1" in sentinel3_converter.slstr_bands
        assert "F2" in sentinel3_converter.slstr_bands
