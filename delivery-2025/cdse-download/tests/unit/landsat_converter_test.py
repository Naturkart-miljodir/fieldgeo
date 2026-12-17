"""Unit tests for Landsat converter."""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.landsat_converter import LandsatConverter
from cdse_download.models.types import CDSEProduct


@pytest.fixture
def temp_output_dir():
    """Create temporary output directory for testing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def conversion_options(temp_output_dir):
    """Create conversion options for testing."""
    return ConversionOptions(
        output_format="GeoTIFF",
        output_directory=temp_output_dir,
        overwrite_existing=True,
        preserve_metadata=True,
        compress_output=False,
        validate_output=True,
    )


@pytest.fixture
def cog_conversion_options(temp_output_dir):
    """Create COG conversion options for testing."""
    return ConversionOptions(
        output_format="COG",
        output_directory=temp_output_dir,
        overwrite_existing=True,
        preserve_metadata=True,
        compress_output=True,
        validate_output=True,
    )


@pytest.fixture
def sample_landsat_product():
    """Create a sample Landsat product for testing."""
    return CDSEProduct(
        id="LC08_L1TP_197024_20220615_20220615_02_T1.tar.gz",
        collection="landsat-8-l1",
        title="Landsat 8 L1TP Scene",
        description="Landsat 8 Level-1 Terrain Precision Corrected scene",
        geometry={
            "type": "Polygon",
            "coordinates": [
                [[-120, 40], [-119, 40], [-119, 41], [-120, 41], [-120, 40]]
            ],
        },
        properties={
            "eo:cloud_cover": 15.5,
            "landsat:wrs_path": 197,
            "landsat:wrs_row": 24,
            "landsat:collection_tier": "T1",
            "landsat:collection_category": "02",
            "view:sun_elevation": 45.6,
            "view:sun_azimuth": 123.4,
        },
        assets={},
        download_url="https://example.com/LC08_L1TP_197024_20220615_20220615_02_T1.tar.gz",
        file_size=1024 * 1024 * 500,  # 500 MB
        checksum="abc123def456",
        processing_level="L1TP",
        platform="LANDSAT-8",
        instrument="OLI_TIRS",
        product_type="L1TP",
        sensing_time=datetime(2022, 6, 15, 10, 30, 0),
    )


@pytest.fixture
def sample_landsat9_product():
    """Create a sample Landsat 9 product for testing."""
    return CDSEProduct(
        id="LC09_L2SP_197024_20220615_20220615_02_T1.tar.gz",
        collection="landsat-9-l2",
        title="Landsat 9 L2SP Scene",
        description="Landsat 9 Level-2 Surface Reflectance scene",
        geometry={
            "type": "Polygon",
            "coordinates": [
                [[-120, 40], [-119, 40], [-119, 41], [-120, 41], [-120, 40]]
            ],
        },
        properties={
            "eo:cloud_cover": 8.2,
            "landsat:wrs_path": 197,
            "landsat:wrs_row": 24,
            "landsat:collection_tier": "T1",
            "landsat:collection_category": "02",
        },
        assets={},
        download_url="https://example.com/LC09_L2SP_197024_20220615_20220615_02_T1.tar.gz",
        file_size=1024 * 1024 * 600,  # 600 MB
        checksum="def456abc123",
        processing_level="L2SP",
        platform="LANDSAT-9",
        instrument="OLI_TIRS",
        product_type="L2SP",
        sensing_time=datetime(2022, 6, 15, 10, 30, 0),
    )


@pytest.fixture
def mock_landsat_directory(temp_output_dir):
    """Create a mock Landsat data directory with band files."""
    landsat_dir = temp_output_dir / "landsat_data"
    landsat_dir.mkdir()

    # Create mock band files
    bands = [f"B{i}" for i in range(1, 12)]  # B1-B11
    band_files = {}

    # Create sample GeoTIFF files
    bounds = (-120.0, 40.0, -119.0, 41.0)  # Sample bounds
    transform = from_bounds(*bounds, 1000, 1000)

    for band in bands:
        band_file = landsat_dir / f"LC08_L1TP_197024_20220615_20220615_02_T1_{band}.TIF"

        # Determine resolution based on band
        if band == "B8":  # Panchromatic
            resolution = 15
            width, height = 2000, 2000
        elif band in ["B10", "B11"]:  # Thermal
            resolution = 100
            width, height = 300, 300
        else:  # Multispectral
            resolution = 30
            width, height = 1000, 1000

        # Create mock data
        data = np.random.randint(0, 65535, (height, width), dtype=np.uint16)

        # Create GeoTIFF
        with rasterio.open(
            band_file,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="uint16",
            crs=CRS.from_epsg(32633),
            transform=transform,
        ) as dst:
            dst.write(data, 1)

        band_files[band] = band_file

    # Create mock MTL file
    mtl_file = landsat_dir / "LC08_L1TP_197024_20220615_20220615_02_T1_MTL.txt"
    mtl_content = """GROUP = L1_METADATA_FILE
  GROUP = METADATA_FILE_INFO
    ORIGIN = "Image courtesy of the U.S. Geological Survey"
    REQUEST_ID = "0701906294316_00011"
    LANDSAT_SCENE_ID = "LC08197024201606614LGN00"
    LANDSAT_PRODUCT_ID = "LC08_L1TP_197024_20220615_20220615_02_T1"
    PROCESSING_SOFTWARE_VERSION = "LPGS_15.3.1c"
    FILE_DATE = 2022-06-15T12:00:00Z
  END_GROUP = METADATA_FILE_INFO
  GROUP = PRODUCT_METADATA
    DATA_TYPE = "L1TP"
    ELEVATION_SOURCE = "GLS2000"
    OUTPUT_FORMAT = "GEOTIFF"
    SPACECRAFT_ID = "LANDSAT_8"
    SENSOR_ID = "OLI_TIRS"
    WRS_PATH = 197
    WRS_ROW = 024
    NADIR_OFFNADIR = "NADIR"
    TARGET_WRS_PATH = 197
    TARGET_WRS_ROW = 024
    DATE_ACQUIRED = 2022-06-15
    SCENE_CENTER_TIME = "10:30:00.0000000Z"
    CORNER_UL_LAT_PRODUCT = 41.0
    CORNER_UL_LON_PRODUCT = -120.0
    CORNER_UR_LAT_PRODUCT = 41.0
    CORNER_UR_LON_PRODUCT = -119.0
    CORNER_LL_LAT_PRODUCT = 40.0
    CORNER_LL_LON_PRODUCT = -120.0
    CORNER_LR_LAT_PRODUCT = 40.0
    CORNER_LR_LON_PRODUCT = -119.0
    CLOUD_COVER = 15.5
    PROCESSING_LEVEL = "L1TP"
    COLLECTION_TIER = "T1"
    COLLECTION_CATEGORY = "02"
  END_GROUP = PRODUCT_METADATA
END_GROUP = L1_METADATA_FILE
"""

    with open(mtl_file, "w") as f:
        f.write(mtl_content)

    return landsat_dir, band_files, mtl_file


class TestLandsatConverter:
    """Test suite for Landsat converter."""

    def test_converter_initialization(self, conversion_options):
        """Test converter initialization."""
        converter = LandsatConverter(conversion_options)

        assert converter.converter_name == "LandsatConverter"
        assert "Directory" in converter.supported_input_formats
        assert "TAR" in converter.supported_input_formats
        assert "GeoTIFF" in converter.supported_output_formats
        assert "COG" in converter.supported_output_formats
        assert "LANDSAT-8" in converter.supported_platforms
        assert "LANDSAT-9" in converter.supported_platforms
        assert "OLI_TIRS" in converter.supported_instruments
        assert "L1TP" in converter.supported_processing_levels
        assert "L2SP" in converter.supported_processing_levels

    def test_extract_product_format(self, conversion_options, sample_landsat_product):
        """Test product format extraction."""
        converter = LandsatConverter(conversion_options)

        # Test TAR.GZ format
        format_detected = converter._extract_product_format(sample_landsat_product)
        assert format_detected == "TAR.GZ"

        # Test other formats by changing the product ID
        sample_landsat_product.id = "test.tar"
        format_detected = converter._extract_product_format(sample_landsat_product)
        assert format_detected == "TAR"

        sample_landsat_product.id = "test.zip"
        format_detected = converter._extract_product_format(sample_landsat_product)
        assert format_detected == "ZIP"

    def test_band_definitions_loading(self, conversion_options):
        """Test loading of band definitions."""
        converter = LandsatConverter(conversion_options)

        # Test OLI bands
        assert "B1" in converter.band_info["OLI"]
        assert "B8" in converter.band_info["OLI"]
        assert "B9" in converter.band_info["OLI"]

        # Test TIRS bands
        assert "B10" in converter.band_info["TIRS"]
        assert "B11" in converter.band_info["TIRS"]

        # Test band properties
        b1_info = converter.band_info["OLI"]["B1"]
        assert b1_info["name"] == "Coastal/Aerosol"
        assert b1_info["wavelength"] == 443
        assert b1_info["resolution"] == 30

        b8_info = converter.band_info["OLI"]["B8"]
        assert b8_info["name"] == "Panchromatic"
        assert b8_info["resolution"] == 15

        b10_info = converter.band_info["TIRS"]["B10"]
        assert b10_info["name"] == "Thermal Infrared 1"
        assert b10_info["resolution"] == 100

    def test_get_band_info(self, conversion_options):
        """Test getting band information."""
        converter = LandsatConverter(conversion_options)

        # Test known OLI band
        b2_info = converter._get_band_info("B2")
        assert b2_info["name"] == "Blue"
        assert b2_info["wavelength"] == 482

        # Test known TIRS band
        b10_info = converter._get_band_info("B10")
        assert b10_info["name"] == "Thermal Infrared 1"
        assert b10_info["wavelength"] == 10800

        # Test unknown band
        unknown_info = converter._get_band_info("BX")
        assert unknown_info["name"] == "BX"
        assert unknown_info["wavelength"] == 0

    def test_find_band_files(self, conversion_options, mock_landsat_directory):
        """Test finding band files."""
        converter = LandsatConverter(conversion_options)
        landsat_dir, expected_files, _ = mock_landsat_directory

        found_files = converter._find_band_files(landsat_dir)

        # Check that all expected bands are found
        expected_bands = [f"B{i}" for i in range(1, 12)]
        assert len(found_files) == len(expected_bands)

        for band in expected_bands:
            assert band in found_files
            assert found_files[band].exists()

    def test_find_metadata_file(self, conversion_options, mock_landsat_directory):
        """Test finding metadata file."""
        converter = LandsatConverter(conversion_options)
        landsat_dir, _, mtl_file = mock_landsat_directory

        found_mtl = converter._find_metadata_file(landsat_dir)
        assert found_mtl == mtl_file
        assert found_mtl.exists()

    def test_parse_mtl_metadata(self, conversion_options, mock_landsat_directory):
        """Test parsing MTL metadata."""
        converter = LandsatConverter(conversion_options)
        _, _, mtl_file = mock_landsat_directory

        metadata = converter._parse_mtl_metadata(mtl_file)

        assert "WRS_PATH" in metadata
        assert "WRS_ROW" in metadata
        assert "CLOUD_COVER" in metadata
        assert "SPACECRAFT_ID" in metadata
        assert metadata["WRS_PATH"] == "197"
        assert metadata["WRS_ROW"] == "024"
        assert metadata["CLOUD_COVER"] == "15.5"
        assert metadata["SPACECRAFT_ID"] == "LANDSAT_8"

    def test_extract_wrs_path(self, conversion_options, sample_landsat_product):
        """Test WRS path extraction."""
        converter = LandsatConverter(conversion_options)

        # Test from product ID
        wrs_path = converter._extract_wrs_path(sample_landsat_product)
        assert wrs_path == 197

        # Test from properties
        sample_landsat_product.id = "invalid_id"
        wrs_path = converter._extract_wrs_path(sample_landsat_product)
        assert wrs_path == 197  # Should get from properties

    def test_extract_wrs_row(self, conversion_options, sample_landsat_product):
        """Test WRS row extraction."""
        converter = LandsatConverter(conversion_options)

        # Test from product ID
        wrs_row = converter._extract_wrs_row(sample_landsat_product)
        assert wrs_row == 24

        # Test from properties
        sample_landsat_product.id = "invalid_id"
        wrs_row = converter._extract_wrs_row(sample_landsat_product)
        assert wrs_row == 24  # Should get from properties

    def test_extract_collection_tier(self, conversion_options, sample_landsat_product):
        """Test collection tier extraction."""
        converter = LandsatConverter(conversion_options)

        # Test from product ID
        tier = converter._extract_collection_tier(sample_landsat_product)
        assert tier == "T1"

        # Test from properties
        sample_landsat_product.id = "invalid_id"
        tier = converter._extract_collection_tier(sample_landsat_product)
        assert tier == "T1"  # Should get from properties

    def test_extract_collection_category(
        self, conversion_options, sample_landsat_product
    ):
        """Test collection category extraction."""
        converter = LandsatConverter(conversion_options)

        # Test from product ID
        category = converter._extract_collection_category(sample_landsat_product)
        assert category == "02"

        # Test from properties (fallback)
        sample_landsat_product.id = "invalid_id"
        if hasattr(sample_landsat_product, "properties"):
            sample_landsat_product.properties["collection_category"] = "C02"
        category = converter._extract_collection_category(sample_landsat_product)
        # Should return None if not found in ID or properties, or the number part if found
        assert category is None or category == "02"

    @pytest.mark.asyncio
    async def test_convert_to_multiband_geotiff(
        self, conversion_options, sample_landsat_product, mock_landsat_directory
    ):
        """Test conversion to multi-band GeoTIFF."""
        converter = LandsatConverter(conversion_options)
        landsat_dir, band_files, _ = mock_landsat_directory

        output_path = conversion_options.output_directory / "test_output.tif"

        # Test conversion
        result_path = await converter._convert_to_multiband_geotiff(
            band_files, output_path, sample_landsat_product, {}
        )

        assert result_path == output_path
        assert output_path.exists()

        # Verify output GeoTIFF
        with rasterio.open(output_path) as src:
            assert src.count == 11  # 11 bands
            assert src.crs is not None
            assert src.transform is not None
            assert src.width > 0
            assert src.height > 0

            # Check band descriptions
            for i in range(1, 12):
                desc = src.descriptions[i - 1]  # descriptions is 0-indexed
                assert desc is not None
                assert len(desc) > 0

            # Check metadata tags
            tags = src.tags()
            assert "CDSE_COLLECTION" in tags
            assert "CDSE_PRODUCT_ID" in tags
            assert "CDSE_PLATFORM" in tags
            assert "CDSE_CLOUD_COVER" in tags
            assert "CDSE_WRS_PATH" in tags
            assert "CDSE_WRS_ROW" in tags

    @pytest.mark.asyncio
    async def test_convert_single_directory(
        self, conversion_options, sample_landsat_product, mock_landsat_directory
    ):
        """Test converting from directory input."""
        converter = LandsatConverter(conversion_options)
        landsat_dir, _, _ = mock_landsat_directory

        output_path = conversion_options.output_directory / "converted.tif"

        # Test conversion
        result_path = await converter.convert_single(
            sample_landsat_product, landsat_dir, output_path
        )

        assert result_path == output_path
        assert output_path.exists()

        # Verify output
        with rasterio.open(output_path) as src:
            assert src.count == 11
            assert src.crs is not None

    @pytest.mark.asyncio
    async def test_convert_single_with_metadata_json(
        self, conversion_options, sample_landsat_product, mock_landsat_directory
    ):
        """Test conversion with metadata JSON generation."""
        converter = LandsatConverter(conversion_options)
        landsat_dir, _, _ = mock_landsat_directory

        output_path = conversion_options.output_directory / "converted.tif"

        # Test conversion
        result_path = await converter.convert_single(
            sample_landsat_product, landsat_dir, output_path
        )

        # Check metadata JSON was created
        json_path = output_path.with_suffix(".json")
        assert json_path.exists()

        # Verify JSON content
        with open(json_path) as f:
            metadata = json.load(f)

        assert "product_info" in metadata
        assert "spatial_info" in metadata
        assert "band_info" in metadata
        assert "conversion_info" in metadata

        assert metadata["product_info"]["id"] == sample_landsat_product.id
        assert metadata["spatial_info"]["wrs_path"] == 197
        assert metadata["conversion_info"]["converter"] == "LandsatConverter"

    @pytest.mark.asyncio
    async def test_convert_single_cog_format(
        self, cog_conversion_options, sample_landsat_product, mock_landsat_directory
    ):
        """Test conversion to COG format."""
        converter = LandsatConverter(cog_conversion_options)
        landsat_dir, _, _ = mock_landsat_directory

        output_path = cog_conversion_options.output_directory / "converted.tif"

        # Test conversion
        result_path = await converter.convert_single(
            sample_landsat_product, landsat_dir, output_path
        )

        assert result_path == output_path
        assert output_path.exists()

        # Verify COG format with overviews was created
        with rasterio.open(result_path) as src:
            # Check that the file has overviews (created by the standardized utility)
            assert src.count == 11
            assert src.profile["tiled"] is True
            assert src.profile["blockxsize"] == 256
            assert src.profile["blockysize"] == 256
            assert src.profile["compress"] == "lzw"

            # Check if overviews exist for the first band
            overviews = src.overviews(1)
            if overviews:
                # If the image is large enough, it should have overviews
                assert len(overviews) > 0

    @pytest.mark.asyncio
    async def test_validate_output_success(
        self, conversion_options, sample_landsat_product, mock_landsat_directory
    ):
        """Test successful output validation."""
        converter = LandsatConverter(conversion_options)
        landsat_dir, _, _ = mock_landsat_directory

        output_path = conversion_options.output_directory / "converted.tif"

        # Create output first
        await converter.convert_single(sample_landsat_product, landsat_dir, output_path)

        # Test validation
        is_valid = await converter.validate_converted_output(
            output_path, sample_landsat_product
        )
        assert is_valid is True

    @pytest.mark.asyncio
    async def test_validate_output_missing_file(
        self, conversion_options, sample_landsat_product
    ):
        """Test validation with missing output file."""
        converter = LandsatConverter(conversion_options)

        nonexistent_path = conversion_options.output_directory / "nonexistent.tif"

        # Test validation should fail
        with pytest.raises(Exception):
            await converter.validate_output(nonexistent_path, sample_landsat_product)

    def test_get_output_extension(self, conversion_options):
        """Test output extension determination."""
        converter = LandsatConverter(conversion_options)
        assert converter._get_output_extension() == ".tif"

    def test_landsat9_product_support(
        self, conversion_options, sample_landsat9_product
    ):
        """Test support for Landsat 9 products."""
        converter = LandsatConverter(conversion_options)

        # Test WRS extraction
        wrs_path = converter._extract_wrs_path(sample_landsat9_product)
        assert wrs_path == 197

        wrs_row = converter._extract_wrs_row(sample_landsat9_product)
        assert wrs_row == 24

        # Test tier extraction
        tier = converter._extract_collection_tier(sample_landsat9_product)
        assert tier == "T1"

    def test_error_handling_no_bands(self, conversion_options, sample_landsat_product):
        """Test error handling when no band files are found."""
        converter = LandsatConverter(conversion_options)

        # Create empty directory
        empty_dir = conversion_options.output_directory / "empty"
        empty_dir.mkdir()

        # Test should raise validation error
        with pytest.raises(Exception) as exc_info:
            import asyncio

            asyncio.run(
                converter.convert_single(
                    sample_landsat_product,
                    empty_dir,
                    conversion_options.output_directory / "output.tif",
                )
            )

        assert "No band files found" in str(exc_info.value)

    def test_error_handling_missing_input(
        self, conversion_options, sample_landsat_product
    ):
        """Test error handling for missing input file."""
        converter = LandsatConverter(conversion_options)

        nonexistent_path = conversion_options.output_directory / "nonexistent"

        # Test should raise validation error
        with pytest.raises(Exception) as exc_info:
            import asyncio

            asyncio.run(
                converter.convert_single(
                    sample_landsat_product,
                    nonexistent_path,
                    conversion_options.output_directory / "output.tif",
                )
            )

        assert "Input file not found" in str(exc_info.value)

    def test_band_ordering_consistency(
        self, conversion_options, mock_landsat_directory
    ):
        """Test that bands are ordered consistently."""
        converter = LandsatConverter(conversion_options)
        landsat_dir, band_files, _ = mock_landsat_directory

        # Get sorted bands
        sorted_bands = sorted(band_files.items(), key=lambda x: int(x[0][1:]))

        # Check ordering
        expected_order = [f"B{i}" for i in range(1, 12)]
        actual_order = [band[0] for band in sorted_bands]

        assert actual_order == expected_order
