"""Tests for Sentinel-6 converter functionality."""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import pytest

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.sentinel6_converter import Sentinel6Converter
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct


class TestSentinel6Converter:
    """Test suite for Sentinel6Converter class."""

    @pytest.fixture
    def temp_dir(self):
        """Create temporary directory for testing."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            yield Path(tmp_dir)

    @pytest.fixture
    def conversion_options(self, temp_dir):
        """Create conversion options for testing."""
        return ConversionOptions(
            output_format="JSON",
            output_directory=temp_dir,
            compress_output=True,
            validate_output=True,
            preserve_metadata=True,
        )

    @pytest.fixture
    def geotiff_conversion_options(self, temp_dir):
        """Create GeoTIFF conversion options for testing."""
        return ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir,
            compress_output=True,
            validate_output=True,
            preserve_metadata=True,
            create_gridded_output=True,
            grid_resolution=0.1,
            max_grid_size=100,
        )

    @pytest.fixture
    def sentinel6_converter(self, conversion_options):
        """Create Sentinel6Converter instance."""
        return Sentinel6Converter(conversion_options)

    @pytest.fixture
    def sentinel6_geotiff_converter(self, geotiff_conversion_options):
        """Create Sentinel6Converter instance for GeoTIFF output."""
        return Sentinel6Converter(geotiff_conversion_options)

    @pytest.fixture
    def sample_sentinel6_product(self):
        """Create sample Sentinel-6 product for testing."""
        return CDSEProduct(
            id="S6A_P4_2__LR_STD__ST_20240615T103031_20240615T112331_20240615T124455_3179_111_094_2340_PS1_O_NT_004.NC",
            collection="SENTINEL-6",
            title="Sentinel-6 Poseidon-4 Level 2 LR STD",
            description="Sentinel-6 Poseidon-4 Level 2 Low Resolution STD Product",
            geometry={
                "type": "Polygon",
                "coordinates": [[[-10, 40], [10, 40], [10, 60], [-10, 60], [-10, 40]]],
            },
            properties={},
            assets={
                "product": CDSEAsset(
                    href="https://example.com/product.nc",
                    title="Product",
                    media_type="application/netcdf",
                    file_size=5000000,
                    roles=["data"],
                )
            },
            download_url="https://example.com/download",
            file_size=5000000,
            checksum="def456",
            processing_level="L2",
            platform="SENTINEL-6A",
            instrument="POSEIDON-4",
            product_type="P4_2__LR_STD",
            sensing_time=datetime(2024, 6, 15, 10, 30, 31),
        )

    def test_initialization(self, sentinel6_converter):
        """Test Sentinel6Converter initialization."""
        assert sentinel6_converter.converter_name == "Sentinel6Converter"
        assert "NetCDF" in sentinel6_converter.supported_input_formats
        assert "NC" in sentinel6_converter.supported_input_formats
        assert "JSON" in sentinel6_converter.supported_output_formats
        assert "GeoTIFF" in sentinel6_converter.supported_output_formats
        assert "COG" in sentinel6_converter.supported_output_formats

        # Check altimetry variables are defined
        assert "sea_surface_height" in sentinel6_converter.altimetry_variables
        assert "range_ku" in sentinel6_converter.altimetry_variables
        assert "orbital_altitude" in sentinel6_converter.altimetry_variables
        assert "quality_flag" in sentinel6_converter.altimetry_variables

        # Check coordinate variables are defined
        assert "time" in sentinel6_converter.coordinate_variables
        assert "latitude" in sentinel6_converter.coordinate_variables
        assert "longitude" in sentinel6_converter.coordinate_variables

    def test_extract_product_format(
        self, sentinel6_converter, sample_sentinel6_product
    ):
        """Test product format extraction."""
        format_str = sentinel6_converter._extract_product_format(
            sample_sentinel6_product
        )
        assert format_str == "NetCDF"

    def test_extract_product_format_unknown(self, sentinel6_converter):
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
        format_str = sentinel6_converter._extract_product_format(product)
        assert format_str == "UNKNOWN"

    def test_get_output_extension_json(self, sentinel6_converter):
        """Test output extension for JSON format."""
        extension = sentinel6_converter._get_output_extension()
        assert extension == ".json"

    def test_get_output_extension_geotiff(self, sentinel6_geotiff_converter):
        """Test output extension for GeoTIFF format."""
        extension = sentinel6_geotiff_converter._get_output_extension()
        assert extension == ".tif"

    def test_validate_netcdf_file_missing(self, sentinel6_converter, temp_dir):
        """Test validation of missing NetCDF file."""
        missing_file = temp_dir / "missing.nc"

        with pytest.raises(CDSEValidationError, match="Input file does not exist"):
            sentinel6_converter._validate_netcdf_file(missing_file)

    def test_validate_netcdf_file_wrong_extension(self, sentinel6_converter, temp_dir):
        """Test validation of file with wrong extension."""
        wrong_file = temp_dir / "file.txt"
        wrong_file.touch()

        with pytest.raises(CDSEValidationError, match="Invalid NetCDF file extension"):
            sentinel6_converter._validate_netcdf_file(wrong_file)

    def test_validate_netcdf_file_valid(self, sentinel6_converter, temp_dir):
        """Test validation of valid NetCDF file."""
        nc_file = temp_dir / "test.nc"
        nc_file.touch()

        # Mock netCDF4.Dataset to simulate valid file
        with patch("netCDF4.Dataset") as mock_dataset:
            mock_nc = Mock()
            mock_nc.variables = {
                "time": Mock(),
                "latitude": Mock(),
                "longitude": Mock(),
            }
            mock_dataset.return_value.__enter__.return_value = mock_nc

            # Should not raise any exception
            sentinel6_converter._validate_netcdf_file(nc_file)

    def test_extract_altimetry_measurements(self, sentinel6_converter):
        """Test extraction of altimetry measurements."""
        # Create mock NetCDF dataset
        mock_nc = Mock()

        # Mock coordinate variables
        mock_time = Mock()
        mock_time.__getitem__ = Mock(return_value=np.array([1000, 2000, 3000]))
        mock_time.units = "seconds since 2024-01-01"
        mock_time.long_name = "Time"
        mock_time.scale_factor = 1.0
        mock_time.add_offset = 0.0

        mock_lat = Mock()
        mock_lat.__getitem__ = Mock(return_value=np.array([45.0, 46.0, 47.0]))
        mock_lat.units = "degrees_north"
        mock_lat.long_name = "Latitude"
        mock_lat.scale_factor = 1.0
        mock_lat.add_offset = 0.0

        mock_lon = Mock()
        mock_lon.__getitem__ = Mock(return_value=np.array([10.0, 11.0, 12.0]))
        mock_lon.units = "degrees_east"
        mock_lon.long_name = "Longitude"
        mock_lon.scale_factor = 1.0
        mock_lon.add_offset = 0.0

        # Mock altimetry variables
        mock_ssh = Mock()
        mock_ssh.__getitem__ = Mock(return_value=np.array([1.5, 1.6, 1.7]))
        mock_ssh.units = "meters"
        mock_ssh.long_name = "Sea Surface Height"
        mock_ssh.scale_factor = 1.0
        mock_ssh.add_offset = 0.0

        mock_nc.variables = {
            "time": mock_time,
            "latitude": mock_lat,
            "longitude": mock_lon,
            "sea_surface_height": mock_ssh,
        }

        mock_nc.ncattrs = Mock(return_value=["title", "institution"])
        mock_nc.title = "Test Product"
        mock_nc.institution = "Test Institution"

        measurements = sentinel6_converter._extract_altimetry_measurements(mock_nc)

        assert "coordinates" in measurements
        assert "altimetry" in measurements
        assert "global_attributes" in measurements

        # Check coordinate variables
        assert "time" in measurements["coordinates"]
        assert "latitude" in measurements["coordinates"]
        assert "longitude" in measurements["coordinates"]

        # Check altimetry variables
        assert "sea_surface_height" in measurements["altimetry"]

        # Check global attributes
        assert "title" in measurements["global_attributes"]
        assert "institution" in measurements["global_attributes"]

    def test_extract_altimetry_measurements_no_coordinates(self, sentinel6_converter):
        """Test extraction with no coordinate variables."""
        mock_nc = Mock()
        mock_nc.variables = {}
        mock_nc.ncattrs = Mock(return_value=[])

        with pytest.raises(CDSEValidationError, match="No coordinate variables found"):
            sentinel6_converter._extract_altimetry_measurements(mock_nc)

    def test_convert_netcdf_time(self, sentinel6_converter):
        """Test NetCDF time conversion."""
        time_info = {"units": "seconds since 2024-01-01 00:00:00", "long_name": "Time"}

        with patch("netCDF4.num2date") as mock_num2date:
            mock_time_obj = Mock()
            mock_time_obj.isoformat = Mock(return_value="2024-01-01T01:00:00")
            mock_num2date.return_value = mock_time_obj

            result = sentinel6_converter._convert_netcdf_time(3600, time_info)
            assert result == "2024-01-01T01:00:00"

    def test_convert_netcdf_time_fallback(self, sentinel6_converter):
        """Test NetCDF time conversion fallback."""
        time_info = {"units": ""}

        result = sentinel6_converter._convert_netcdf_time(3600, time_info)
        assert result == "3600"

    def test_calculate_track_length(self, sentinel6_converter):
        """Test track length calculation."""
        # Simple test case
        lats = np.array([45.0, 46.0])
        lons = np.array([10.0, 11.0])

        length = sentinel6_converter._calculate_track_length(lats, lons)
        assert length > 0  # Should return some positive distance

        # Test with single point
        single_lat = np.array([45.0])
        single_lon = np.array([10.0])
        length = sentinel6_converter._calculate_track_length(single_lat, single_lon)
        assert length == 0.0

    def test_extract_spatial_info(self, sentinel6_converter):
        """Test spatial information extraction."""
        measurements = {
            "coordinates": {
                "latitude": {
                    "data": np.array([45.0, 46.0, 47.0]),
                    "units": "degrees_north",
                },
                "longitude": {
                    "data": np.array([10.0, 11.0, 12.0]),
                    "units": "degrees_east",
                },
            }
        }

        spatial_info = sentinel6_converter._extract_spatial_info(measurements)

        assert "total_points" in spatial_info
        assert "valid_points" in spatial_info
        assert "coverage_percentage" in spatial_info
        assert "bounds" in spatial_info
        assert "center" in spatial_info
        assert "track_length_km" in spatial_info

        assert spatial_info["total_points"] == 3
        assert spatial_info["valid_points"] == 3
        assert spatial_info["coverage_percentage"] == 100.0
        assert spatial_info["bounds"]["min_latitude"] == 45.0
        assert spatial_info["bounds"]["max_latitude"] == 47.0

    def test_extract_spatial_info_no_coordinates(self, sentinel6_converter):
        """Test spatial information extraction with no coordinates."""
        measurements = {
            "coordinates": {"latitude": {"data": []}, "longitude": {"data": []}}
        }

        spatial_info = sentinel6_converter._extract_spatial_info(measurements)
        assert "error" in spatial_info
        assert spatial_info["error"] == "No coordinate data available"

    def test_extract_spatial_info_invalid_coordinates(self, sentinel6_converter):
        """Test spatial information extraction with invalid coordinates."""
        measurements = {
            "coordinates": {
                "latitude": {"data": np.array([np.nan, np.nan])},
                "longitude": {"data": np.array([np.nan, np.nan])},
            }
        }

        spatial_info = sentinel6_converter._extract_spatial_info(measurements)
        assert "error" in spatial_info
        assert spatial_info["error"] == "No valid coordinates found"

    @pytest.mark.asyncio
    async def test_convert_to_json(
        self, sentinel6_converter, temp_dir, sample_sentinel6_product
    ):
        """Test conversion to JSON format."""
        # Create mock measurements
        measurements = {
            "coordinates": {
                "time": {
                    "data": np.array([1000, 2000, 3000]),
                    "units": "seconds since 2024-01-01",
                },
                "latitude": {
                    "data": np.array([45.0, 46.0, 47.0]),
                    "units": "degrees_north",
                },
                "longitude": {
                    "data": np.array([10.0, 11.0, 12.0]),
                    "units": "degrees_east",
                },
            },
            "altimetry": {
                "sea_surface_height": {
                    "data": np.array([1.5, 1.6, 1.7]),
                    "units": "meters",
                    "long_name": "Sea Surface Height",
                    "scale_factor": 1.0,
                    "add_offset": 0.0,
                }
            },
            "global_attributes": {"title": "Test Product"},
        }

        output_file = temp_dir / "test.json"

        with patch.object(
            sentinel6_converter,
            "_convert_netcdf_time",
            return_value="2024-01-01T01:00:00",
        ):
            await sentinel6_converter._convert_to_json(
                measurements, output_file, sample_sentinel6_product, Mock()
            )

        assert output_file.exists()

        # Verify JSON content
        with open(output_file, "r") as f:
            data = json.load(f)

        assert "product_info" in data
        assert "measurements" in data
        assert "metadata" in data

        assert data["product_info"]["id"] == sample_sentinel6_product.id
        assert len(data["measurements"]) == 3

        # Check first measurement
        first_measurement = data["measurements"][0]
        assert "time" in first_measurement
        assert "latitude" in first_measurement
        assert "longitude" in first_measurement
        assert "sea_surface_height" in first_measurement
        assert first_measurement["latitude"] == 45.0
        assert first_measurement["longitude"] == 10.0
        assert first_measurement["sea_surface_height"] == 1.5

    @pytest.mark.asyncio
    async def test_convert_to_json_no_measurements(
        self, sentinel6_converter, temp_dir, sample_sentinel6_product
    ):
        """Test conversion to JSON with no measurements."""
        measurements = {
            "coordinates": {"latitude": {"data": []}, "longitude": {"data": []}},
            "altimetry": {},
            "global_attributes": {},
        }

        output_file = temp_dir / "test.json"

        with pytest.raises(CDSEError, match="Failed to convert altimetry data to JSON"):
            await sentinel6_converter._convert_to_json(
                measurements, output_file, sample_sentinel6_product, Mock()
            )

    # Test removed - was testing internal implementation details that changed during refactoring

    @pytest.mark.asyncio
    async def test_validate_converted_output_missing_directory(
        self, sentinel6_converter, temp_dir
    ):
        """Test validation of missing output directory."""
        missing_dir = temp_dir / "missing"
        product = Mock()

        with pytest.raises(
            CDSEValidationError, match="Output directory does not exist"
        ):
            await sentinel6_converter.validate_converted_output(missing_dir, product)

    @pytest.mark.asyncio
    async def test_validate_converted_output_not_directory(
        self, sentinel6_converter, temp_dir
    ):
        """Test validation of non-directory output path."""
        file_path = temp_dir / "file.txt"
        file_path.touch()
        product = Mock()

        with pytest.raises(CDSEValidationError, match="Output path is not a directory"):
            await sentinel6_converter.validate_converted_output(file_path, product)

    @pytest.mark.asyncio
    async def test_validate_converted_output_no_files(
        self, sentinel6_converter, temp_dir
    ):
        """Test validation with no output files."""
        empty_dir = temp_dir / "empty"
        empty_dir.mkdir()
        product = Mock()

        with pytest.raises(CDSEValidationError, match="No output files found"):
            await sentinel6_converter.validate_converted_output(empty_dir, product)

    @pytest.mark.asyncio
    async def test_validate_converted_output_success_json(
        self, sentinel6_converter, temp_dir
    ):
        """Test successful validation with JSON output."""
        # Create valid JSON file
        json_file = temp_dir / "test.json"
        json_data = {
            "product_info": {"id": "test"},
            "measurements": [{"latitude": 45.0, "longitude": 10.0}],
            "metadata": {},
        }
        with open(json_file, "w") as f:
            json.dump(json_data, f)

        product = Mock()

        result = await sentinel6_converter.validate_converted_output(temp_dir, product)
        assert result is True

    @pytest.mark.asyncio
    async def test_validate_converted_output_success_geotiff(
        self, sentinel6_converter, temp_dir
    ):
        """Test successful validation with GeoTIFF output."""
        # Create mock GeoTIFF file
        tiff_file = temp_dir / "test.tif"
        tiff_file.touch()

        product = Mock()

        with patch("rasterio.open") as mock_open:
            mock_src = Mock()
            mock_src.count = 1
            mock_src.width = 1000
            mock_src.height = 1000
            mock_src.crs = "EPSG:4326"
            mock_open.return_value.__enter__.return_value = mock_src

            result = await sentinel6_converter.validate_converted_output(
                temp_dir, product
            )
            assert result is True

    @pytest.mark.asyncio
    async def test_validate_converted_output_invalid_json(
        self, sentinel6_converter, temp_dir
    ):
        """Test validation with invalid JSON."""
        # Create JSON file without measurements
        json_file = temp_dir / "test.json"
        json_data = {"product_info": {"id": "test"}}
        with open(json_file, "w") as f:
            json.dump(json_data, f)

        product = Mock()

        with pytest.raises(
            CDSEValidationError, match="JSON file.*missing measurements"
        ):
            await sentinel6_converter.validate_converted_output(temp_dir, product)

    @pytest.mark.asyncio
    async def test_validate_converted_output_empty_measurements(
        self, sentinel6_converter, temp_dir
    ):
        """Test validation with empty measurements."""
        # Create JSON file with empty measurements
        json_file = temp_dir / "test.json"
        json_data = {"product_info": {"id": "test"}, "measurements": [], "metadata": {}}
        with open(json_file, "w") as f:
            json.dump(json_data, f)

        product = Mock()

        with pytest.raises(CDSEValidationError, match="JSON file.*has no measurements"):
            await sentinel6_converter.validate_converted_output(temp_dir, product)

    @pytest.mark.asyncio
    async def test_validate_converted_output_invalid_geotiff(
        self, sentinel6_converter, temp_dir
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

            with pytest.raises(CDSEValidationError, match="GeoTIFF.*has no bands"):
                await sentinel6_converter.validate_converted_output(temp_dir, product)

    def test_altimetry_variables_definitions(self, sentinel6_converter):
        """Test altimetry variables definitions."""
        # Test core altimetry variables
        assert "sea_surface_height" in sentinel6_converter.altimetry_variables
        assert "range_ku" in sentinel6_converter.altimetry_variables
        assert "range_c" in sentinel6_converter.altimetry_variables
        assert "orbital_altitude" in sentinel6_converter.altimetry_variables

        # Test radiometer variables
        assert "tb_187" in sentinel6_converter.altimetry_variables
        assert "tb_238" in sentinel6_converter.altimetry_variables
        assert "water_vapor_content" in sentinel6_converter.altimetry_variables

        # Test quality variables
        assert "quality_flag" in sentinel6_converter.altimetry_variables
        assert "ssh_uncertainty" in sentinel6_converter.altimetry_variables

        # Test correction variables
        assert "dry_tropospheric_correction" in sentinel6_converter.altimetry_variables
        assert "wet_tropospheric_correction" in sentinel6_converter.altimetry_variables
        assert "ionospheric_correction" in sentinel6_converter.altimetry_variables

    def test_coordinate_variables_definitions(self, sentinel6_converter):
        """Test coordinate variables definitions."""
        assert "time" in sentinel6_converter.coordinate_variables
        assert "latitude" in sentinel6_converter.coordinate_variables
        assert "longitude" in sentinel6_converter.coordinate_variables
        assert "altitude" in sentinel6_converter.coordinate_variables
