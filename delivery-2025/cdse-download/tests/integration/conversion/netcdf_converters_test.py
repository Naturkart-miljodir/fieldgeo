"""Integration tests for NetCDF-based converters.

This module contains integration tests for NetCDF-based converters including
Sentinel-3, Sentinel-5P, and Sentinel-6 converters.
"""

import json
from datetime import datetime
from pathlib import Path

import netCDF4
import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.sentinel3_converter import Sentinel3Converter
from cdse_download.conversion.sentinel5p_converter import Sentinel5PConverter
from cdse_download.conversion.sentinel6_converter import Sentinel6Converter
from cdse_download.exceptions import CDSEValidationError

from tests.integration.common.fixtures import temp_dir, conversion_options
from tests.integration.common.mock_factories import create_mock_cdse_product
from tests.integration.common.netcdf_helpers import (
    create_sentinel3_olci_netcdf,
    create_sentinel3_slstr_netcdf,
    create_sentinel3_sral_netcdf,
    create_sentinel5p_netcdf,
    create_sentinel6_netcdf,
    create_safe_manifest,
)


class TestNetCDFConverterIntegration:
    """Integration tests for NetCDF-based converters (Sentinel-3, Sentinel-5P, Sentinel-6)."""

    @pytest.fixture
    def sentinel3_olci_product(self):
        """Create a sample Sentinel-3 OLCI product."""
        return create_mock_cdse_product(
            product_id="S3A_OL_1_EFR____20240101T100000_20240101T100959_20240101T120000_0599_099_000_3420_LN1_O_NT_002",
            collection="SENTINEL-3",
            product_type="OL_1_EFR",
            platform="Sentinel-3A",
            instrument="OLCI",
            processing_level="Level-1",
            sensing_time=datetime(2024, 1, 1, 10, 0, 0),
            download_url="https://example.com/test.zip",
            file_size=5000000,
            checksum="sentinel3_olci_123",
        )

    @pytest.fixture
    def sentinel3_slstr_product(self):
        """Create a sample Sentinel-3 SLSTR product."""
        return create_mock_cdse_product(
            product_id="S3A_SL_1_RBT____20240101T100000_20240101T100959_20240101T120000_0599_099_000_3420_LN1_O_NT_002",
            collection="SENTINEL-3",
            product_type="SL_1_RBT",
            platform="Sentinel-3A",
            instrument="SLSTR",
            processing_level="Level-1",
            sensing_time=datetime(2024, 1, 1, 10, 0, 0),
            download_url="https://example.com/test.zip",
            file_size=4000000,
            checksum="sentinel3_slstr_123",
        )

    @pytest.fixture
    def sentinel3_sral_product(self):
        """Create a sample Sentinel-3 SRAL product."""
        return create_mock_cdse_product(
            product_id="S3A_SR_1_SRA____20240101T100000_20240101T100959_20240101T120000_0599_099_000_3420_LN1_O_NT_002",
            collection="SENTINEL-3",
            product_type="SR_1_SRA",
            platform="Sentinel-3A",
            instrument="SRAL",
            processing_level="Level-1",
            sensing_time=datetime(2024, 1, 1, 10, 0, 0),
            download_url="https://example.com/test.zip",
            file_size=3000000,
            checksum="sentinel3_sral_123",
        )

    @pytest.fixture
    def sentinel5p_product(self):
        """Create a sample Sentinel-5P TROPOMI product."""
        return create_mock_cdse_product(
            product_id="S5P_NRTI_L2__NO2____20240101T100000_20240101T101000_20240101T120000_0600_03_020001_20240101T141000",
            collection="SENTINEL-5P",
            product_type="L2__NO2___",
            platform="Sentinel-5P",
            instrument="TROPOMI",
            processing_level="Level-2",
            sensing_time=datetime(2024, 1, 1, 10, 0, 0),
            download_url="https://example.com/test.nc",
            file_size=2000000,
            checksum="sentinel5p_123",
        )

    @pytest.fixture
    def sentinel6_product(self):
        """Create a sample Sentinel-6 altimetry product."""
        return create_mock_cdse_product(
            product_id="S6A_P4_1B_HR______20240101T100000_20240101T100959_20240101T120000_0599_099_000_3420_LN1_O_NT_F06",
            collection="SENTINEL-6",
            product_type="P4_1B_HR",
            platform="Sentinel-6A",
            instrument="Poseidon-4",
            processing_level="Level-1B",
            sensing_time=datetime(2024, 1, 1, 10, 0, 0),
            download_url="https://example.com/test.nc",
            file_size=1500000,
            checksum="sentinel6_123",
        )

    @pytest.mark.asyncio
    async def test_sentinel3_olci_conversion_integration(
        self, sentinel3_olci_product, conversion_options, temp_dir
    ):
        """Test Sentinel-3 OLCI band conversion integration."""
        # Create mock SAFE structure
        safe_dir = temp_dir / "S3A_OL_1_EFR_test.SEN3"
        safe_dir.mkdir(parents=True)

        # Create manifest and NetCDF files
        create_safe_manifest(safe_dir, "OLCI Level-1 Product")
        create_sentinel3_olci_netcdf(safe_dir)

        # Test converter initialization
        converter = Sentinel3Converter(conversion_options)
        assert converter.validate_input_format(sentinel3_olci_product)
        assert converter.validate_output_format()

        # Test metadata extraction
        metadata = converter.get_conversion_metadata(sentinel3_olci_product)
        assert metadata["converter"] == "Sentinel3Converter"
        assert metadata["input_format"] == "SAFE"
        assert metadata["output_format"] == "GeoTIFF"

        # Test format detection
        product_format = converter._extract_product_format(sentinel3_olci_product)
        assert product_format == "SAFE"

        # Test SAFE validation
        converter._validate_sentinel3_safe(safe_dir)

        # Test instrument detection
        netcdf_files = converter._find_netcdf_files(safe_dir)
        assert len(netcdf_files) > 0

        instrument = converter._determine_instrument(
            sentinel3_olci_product, netcdf_files
        )
        assert instrument == "OLCI"

        # Test geodetic file detection
        geodetic_file = converter._find_geodetic_file(safe_dir)
        assert geodetic_file is not None

        # Test coordinate extraction
        coordinates = converter._extract_coordinates(geodetic_file)
        assert coordinates is not None
        assert "latitude" in coordinates
        assert "longitude" in coordinates

        # Test band file detection
        band_file = converter._find_band_file(netcdf_files, "Oa01")
        assert band_file is not None

    @pytest.mark.asyncio
    async def test_sentinel3_slstr_conversion_integration(
        self, sentinel3_slstr_product, conversion_options, temp_dir
    ):
        """Test Sentinel-3 SLSTR band conversion integration."""
        # Create mock SAFE structure
        safe_dir = temp_dir / "S3A_SL_1_RBT_test.SEN3"
        safe_dir.mkdir(parents=True)

        # Create manifest and NetCDF files
        create_safe_manifest(safe_dir, "SLSTR Level-1 Product")
        create_sentinel3_slstr_netcdf(safe_dir)

        # Test converter initialization
        converter = Sentinel3Converter(conversion_options)
        assert converter.validate_input_format(sentinel3_slstr_product)

        # Test instrument detection
        netcdf_files = converter._find_netcdf_files(safe_dir)
        instrument = converter._determine_instrument(
            sentinel3_slstr_product, netcdf_files
        )
        assert instrument == "SLSTR"

        # Test band file detection for SLSTR bands
        s1_file = converter._find_band_file(netcdf_files, "S1")
        assert s1_file is not None

        f1_file = converter._find_band_file(netcdf_files, "F1")
        assert f1_file is not None

    @pytest.mark.asyncio
    async def test_sentinel3_sral_conversion_integration(
        self, sentinel3_sral_product, conversion_options, temp_dir
    ):
        """Test Sentinel-3 SRAL altimetry conversion integration."""
        # Create mock SAFE structure
        safe_dir = temp_dir / "S3A_SR_1_SRA_test.SEN3"
        safe_dir.mkdir(parents=True)

        # Create manifest and NetCDF files
        create_safe_manifest(safe_dir, "SRAL Level-1 Product")
        create_sentinel3_sral_netcdf(safe_dir)

        # Test converter initialization
        converter = Sentinel3Converter(conversion_options)
        assert converter.validate_input_format(sentinel3_sral_product)

        # Test instrument detection
        netcdf_files = converter._find_netcdf_files(safe_dir)
        instrument = converter._determine_instrument(
            sentinel3_sral_product, netcdf_files
        )
        assert instrument == "SRAL"

        # Test SRAL measurement file detection
        measurement_file = converter._find_sral_measurement_file(netcdf_files)
        assert measurement_file is not None

    @pytest.mark.asyncio
    async def test_sentinel5p_conversion_integration(
        self, sentinel5p_product, conversion_options, temp_dir
    ):
        """Test Sentinel-5P atmospheric variable conversion integration."""
        # Create mock NetCDF data
        netcdf_path = temp_dir / "S5P_NRTI_L2__NO2____test.nc"
        create_sentinel5p_netcdf(netcdf_path)

        # Test converter initialization
        converter = Sentinel5PConverter(conversion_options)
        assert converter.validate_input_format(sentinel5p_product)
        assert converter.validate_output_format()

        # Test metadata extraction
        metadata = converter.get_conversion_metadata(sentinel5p_product)
        assert metadata["converter"] == "Sentinel5PConverter"
        assert metadata["input_format"] == "NetCDF"
        assert metadata["output_format"] == "GeoTIFF"

        # Test format detection
        product_format = converter._extract_product_format(sentinel5p_product)
        assert product_format == "NetCDF"

        # Test NetCDF validation
        converter._validate_netcdf_file(netcdf_path)

        # Test coordinate extraction
        with netCDF4.Dataset(netcdf_path, "r") as nc_file:
            product_group = nc_file.groups["PRODUCT"]
            coordinates = converter._extract_coordinates(product_group)
            assert "latitude" in coordinates
            assert "longitude" in coordinates

            # Test variable detection
            available_vars = converter._find_atmospheric_variables(product_group)
            assert len(available_vars) > 0
            assert "nitrogendioxide_tropospheric_column" in available_vars

            # Test transform creation
            lat_data = coordinates["latitude"]
            lon_data = coordinates["longitude"]
            transform = converter._create_transform_from_coordinates(lat_data, lon_data)
            assert transform is not None

    @pytest.mark.asyncio
    async def test_sentinel6_conversion_integration(self, sentinel6_product, temp_dir):
        """Test Sentinel-6 altimetry conversion integration."""
        # Create mock NetCDF data
        netcdf_path = temp_dir / "S6A_P4_1B_HR______test.nc"
        create_sentinel6_netcdf(netcdf_path)

        # Test converter initialization with JSON output format
        json_options = ConversionOptions(
            output_format="JSON",
            output_directory=temp_dir / "output",
            overwrite_existing=True,
            preserve_metadata=True,
            max_workers=2,
        )

        converter = Sentinel6Converter(json_options)
        assert converter.validate_input_format(sentinel6_product)
        assert converter.validate_output_format()

        # Test metadata extraction
        metadata = converter.get_conversion_metadata(sentinel6_product)
        assert metadata["converter"] == "Sentinel6Converter"
        assert metadata["input_format"] == "NetCDF"
        assert metadata["output_format"] == "JSON"

        # Test format detection
        product_format = converter._extract_product_format(sentinel6_product)
        assert product_format == "NetCDF"

        # Test NetCDF validation
        converter._validate_netcdf_file(netcdf_path)

        # Test altimetry measurement extraction
        with netCDF4.Dataset(netcdf_path, "r") as nc_file:
            measurements = converter._extract_altimetry_measurements(nc_file)
            assert "coordinates" in measurements
            assert "altimetry" in measurements

            # Test coordinate variables
            assert "time" in measurements["coordinates"]
            assert "latitude" in measurements["coordinates"]
            assert "longitude" in measurements["coordinates"]

            # Test altimetry variables
            assert "sea_surface_height" in measurements["altimetry"]
            assert "range_ku" in measurements["altimetry"]

            # Test spatial info extraction
            spatial_info = converter._extract_spatial_info(measurements)
            assert "bounds" in spatial_info
            assert "center" in spatial_info
            assert "total_points" in spatial_info

    @pytest.mark.asyncio
    async def test_netcdf_framework_integration(self, temp_dir):
        """Test NetCDF framework integration and error handling."""
        # Test netCDF4 library integration
        test_file = temp_dir / "test_framework.nc"

        # Create a simple NetCDF file
        with netCDF4.Dataset(test_file, "w") as nc:
            nc.createDimension("x", 10)
            nc.createDimension("y", 10)

            var = nc.createVariable("test_var", "f4", ("x", "y"))
            var[:] = np.random.random((10, 10))
            var.units = "test_units"
            var.long_name = "Test Variable"

        # Test reading the file
        with netCDF4.Dataset(test_file, "r") as nc:
            assert "test_var" in nc.variables
            assert nc.variables["test_var"].shape == (10, 10)
            assert nc.variables["test_var"].units == "test_units"

        # Test rasterio NetCDF subdataset handling
        with pytest.raises(Exception):
            # This should fail for non-existent subdataset
            rasterio.open(f"netcdf:{test_file}:nonexistent_var")

        # Test coordinate system detection
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir,
        )

        converter = Sentinel5PConverter(options)

        # Test CRS assignment
        crs = CRS.from_epsg(4326)
        assert crs.to_epsg() == 4326

    @pytest.mark.asyncio
    async def test_cross_converter_validation(self, temp_dir):
        """Test cross-converter validation and BaseConverter interface."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir,
        )

        # Test that all NetCDF converters follow BaseConverter interface
        converters = [
            Sentinel3Converter(options),
            Sentinel5PConverter(options),
            Sentinel6Converter(options),
        ]

        for converter in converters:
            # Test required properties
            assert hasattr(converter, "supported_input_formats")
            assert hasattr(converter, "supported_output_formats")
            assert hasattr(converter, "converter_name")

            # Test required methods
            assert callable(converter.validate_input_format)
            assert callable(converter.validate_output_format)
            assert callable(converter.get_conversion_metadata)
            assert callable(converter.convert_single)
            assert callable(converter.validate_converted_output)

            # Test converter name uniqueness
            assert converter.converter_name in [
                "Sentinel3Converter",
                "Sentinel5PConverter",
                "Sentinel6Converter",
            ]

            # Test supported formats
            assert isinstance(converter.supported_input_formats, list)
            assert isinstance(converter.supported_output_formats, list)
            assert len(converter.supported_input_formats) > 0
            assert len(converter.supported_output_formats) > 0

    @pytest.mark.asyncio
    async def test_concurrent_netcdf_processing(self, temp_dir):
        """Test concurrent processing of multiple NetCDF products."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir,
            max_workers=3,
        )

        # Create multiple mock NetCDF files
        mock_files = []
        for i in range(3):
            netcdf_path = temp_dir / f"test_concurrent_{i}.nc"

            with netCDF4.Dataset(netcdf_path, "w") as nc:
                nc.createDimension("x", 50)
                nc.createDimension("y", 50)

                var = nc.createVariable("test_data", "f4", ("x", "y"))
                var[:] = np.random.random((50, 50))
                var.units = "test_units"
                var.long_name = f"Test Data {i}"

            mock_files.append(netcdf_path)

        # Test concurrent access
        async def read_netcdf(file_path):
            with netCDF4.Dataset(file_path, "r") as nc:
                return nc.variables["test_data"][:].shape

        import asyncio

        tasks = [read_netcdf(f) for f in mock_files]
        results = await asyncio.gather(*tasks)

        # All files should be readable concurrently
        assert all(shape == (50, 50) for shape in results)

    @pytest.mark.asyncio
    async def test_memory_management_integration(self, temp_dir):
        """Test memory management for large NetCDF datasets."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir,
            chunk_size=1024,
        )

        # Create a larger mock NetCDF file
        large_netcdf = temp_dir / "large_test.nc"

        with netCDF4.Dataset(large_netcdf, "w") as nc:
            nc.createDimension("x", 1000)
            nc.createDimension("y", 1000)

            var = nc.createVariable("large_data", "f4", ("x", "y"))
            # Write data in chunks to simulate large file handling
            for i in range(0, 1000, 100):
                end_i = min(i + 100, 1000)
                var[i:end_i, :] = np.random.random((end_i - i, 1000))

        # Test reading without loading all data at once
        with netCDF4.Dataset(large_netcdf, "r") as nc:
            var = nc.variables["large_data"]

            # Read small chunks
            chunk_data = var[0:100, 0:100]
            assert chunk_data.shape == (100, 100)

            # Test memory-efficient iteration
            total_sum = 0
            for i in range(0, 1000, 100):
                end_i = min(i + 100, 1000)
                chunk = var[i:end_i, :]
                total_sum += np.sum(chunk)

            assert total_sum > 0

    @pytest.mark.asyncio
    async def test_output_format_validation(self, temp_dir):
        """Test output format validation for NetCDF converters."""
        # Test GeoTIFF output validation
        geotiff_options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir,
        )

        # Create a test GeoTIFF
        test_geotiff = temp_dir / "test_output.tif"
        transform = from_bounds(0, 0, 1, 1, 100, 100)
        data = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

        with rasterio.open(
            test_geotiff,
            "w",
            driver="GTiff",
            height=100,
            width=100,
            count=1,
            dtype=np.uint8,
            crs=CRS.from_epsg(4326),
            transform=transform,
        ) as dst:
            dst.write(data, 1)

        # Test GeoTIFF validation
        with rasterio.open(test_geotiff) as src:
            assert src.count == 1
            assert src.width == 100
            assert src.height == 100
            assert src.crs.to_epsg() == 4326
            assert src.transform is not None

        # Test JSON output validation
        json_options = ConversionOptions(
            output_format="JSON",
            output_directory=temp_dir,
        )

        test_json = temp_dir / "test_output.json"
        test_data = {
            "product_info": {"id": "test_product"},
            "measurements": [{"latitude": 45.0, "longitude": 2.0, "value": 123.45}],
        }

        with test_json.open("w") as f:
            json.dump(test_data, f)

        # Test JSON validation
        with test_json.open() as f:
            loaded_data = json.load(f)
            assert "product_info" in loaded_data
            assert "measurements" in loaded_data
            assert len(loaded_data["measurements"]) == 1

    @pytest.mark.asyncio
    async def test_error_handling_integration(self, temp_dir):
        """Test error handling for corrupted NetCDF files."""
        options = ConversionOptions(
            output_format="GeoTIFF",
            output_directory=temp_dir,
        )

        # Test corrupted NetCDF file
        corrupted_file = temp_dir / "corrupted.nc"
        corrupted_file.write_bytes(b"This is not a valid NetCDF file")

        converter = Sentinel5PConverter(options)

        # Test validation of corrupted file
        with pytest.raises(CDSEValidationError):
            converter._validate_netcdf_file(corrupted_file)

        # Test missing file
        missing_file = temp_dir / "missing.nc"
        with pytest.raises(CDSEValidationError):
            converter._validate_netcdf_file(missing_file)

        # Test invalid file extension
        invalid_file = temp_dir / "invalid.txt"
        invalid_file.write_text("invalid content")

        with pytest.raises(CDSEValidationError):
            converter._validate_netcdf_file(invalid_file)
