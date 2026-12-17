"""Unit tests for COP-DEM converter.

Tests the COPDEMConverter class with mock elevation data files.
"""

import json
import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.cop_dem_converter import COPDEMConverter
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.cop_dem import COPDEMCoverage
from cdse_download.models.cop_dem import COPDEMFormat
from cdse_download.models.cop_dem import COPDEMGridID
from cdse_download.models.cop_dem import COPDEMInstrument
from cdse_download.models.cop_dem import COPDEMPlatform
from cdse_download.models.cop_dem import COPDEMProcessingLevel
from cdse_download.models.cop_dem import COPDEMProductType
from cdse_download.models.cop_dem import COPDEMResolution
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct


@pytest.fixture
def sample_cop_dem_product_30m():
    """Create a sample COP-DEM GLO-30 product for testing."""
    return CDSEProduct(
        id="COP-DEM_GLO-30-DGED__2022_1_N59E010_0004",
        collection="COP-DEM",
        title="COP-DEM GLO-30 DGED N59E010",
        description="Copernicus DEM Global 30m resolution",
        geometry={
            "type": "Polygon",
            "coordinates": [[[10, 59], [11, 59], [11, 60], [10, 60], [10, 59]]],
        },
        properties={"datetime": "2022-01-01T00:00:00Z"},
        assets={
            "data": CDSEAsset(
                href="test_dem.tif", title="DEM Data", media_type="image/tiff"
            )
        },
        download_url="https://example.com/test_dem.tif",
        file_size=50000000,
        checksum="abc123def456",
        processing_level="LEVEL3",
        platform="COPERNICUS-DEM",
        instrument="SAR",
        product_type="GLO_30_DGED",
        sensing_time=datetime(2022, 1, 1, 0, 0, 0),
    )


@pytest.fixture
def sample_cop_dem_product_10m():
    """Create a sample COP-DEM EEA-10 product for testing."""
    return CDSEProduct(
        id="COP-DEM_EEA-10-INSP__2021_1_N59E010_0001",
        collection="COP-DEM",
        title="COP-DEM EEA-10 INSP N59E010",
        description="Copernicus DEM Europe 10m resolution",
        geometry={
            "type": "Polygon",
            "coordinates": [[[10, 59], [11, 59], [11, 60], [10, 60], [10, 59]]],
        },
        properties={"datetime": "2021-01-01T00:00:00Z"},
        assets={
            "data": CDSEAsset(
                href="test_dem_10m.tif", title="DEM Data", media_type="image/tiff"
            )
        },
        download_url="https://example.com/test_dem_10m.tif",
        file_size=200000000,
        checksum="def456ghi789",
        processing_level="LEVEL3",
        platform="COPERNICUS-DEM",
        instrument="SAR",
        product_type="EEA_10_INSP",
        sensing_time=datetime(2021, 1, 1, 0, 0, 0),
    )


@pytest.fixture
def conversion_options():
    """Create conversion options for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield ConversionOptions(
            output_format="COG",
            output_directory=Path(temp_dir),
            overwrite_existing=True,
            preserve_metadata=True,
            compress_output=True,
            validate_output=True,
            cleanup_intermediate=True,
            max_workers=1,
        )


@pytest.fixture
def mock_dem_file_30m():
    """Create a mock DEM GeoTIFF file for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        dem_path = Path(temp_dir) / "test_dem_30m.tif"

        # Create realistic elevation data (mountains to valleys)
        width, height = 3600, 3600  # 30m resolution for 1-degree tile
        elevation_data = np.random.randint(
            -50, 3000, size=(height, width), dtype=np.int16
        )

        # Add some realistic patterns (higher values in center, lower at edges)
        y, x = np.ogrid[:height, :width]
        center_y, center_x = height // 2, width // 2
        distance_from_center = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
        elevation_data = elevation_data + (
            1000 * np.exp(-distance_from_center / 1000)
        ).astype(np.int16)

        # Set up geospatial transform for N59E010 tile
        transform = from_bounds(10.0, 59.0, 11.0, 60.0, width, height)

        # Create GeoTIFF
        with rasterio.open(
            dem_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=rasterio.int16,
            crs=CRS.from_epsg(4326),
            transform=transform,
            nodata=-32768,
        ) as dst:
            dst.write(elevation_data, 1)
            dst.set_band_description(1, "Elevation")
            dst.update_tags(
                AREA_OR_POINT="Point", VERTICAL_DATUM="EGM2008", ELEVATION_UNIT="meters"
            )

        yield dem_path


@pytest.fixture
def mock_dem_file_10m():
    """Create a mock high-resolution DEM GeoTIFF file for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        dem_path = Path(temp_dir) / "test_dem_10m.tif"

        # Create realistic elevation data for 10m resolution
        width, height = 10800, 10800  # 10m resolution for 1-degree tile
        # Use smaller array for testing to avoid memory issues
        width, height = 1080, 1080  # 0.1-degree for testing
        elevation_data = np.random.randint(
            0, 2000, size=(height, width), dtype=np.int16
        )

        # Set up geospatial transform for partial N59E010 tile
        transform = from_bounds(10.0, 59.0, 10.1, 59.1, width, height)

        # Create GeoTIFF
        with rasterio.open(
            dem_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=rasterio.int16,
            crs=CRS.from_epsg(4326),
            transform=transform,
            nodata=-32768,
        ) as dst:
            dst.write(elevation_data, 1)
            dst.set_band_description(1, "Elevation")
            dst.update_tags(
                AREA_OR_POINT="Point", VERTICAL_DATUM="EGM2008", ELEVATION_UNIT="meters"
            )

        yield dem_path


class TestCOPDEMConverter:
    """Test cases for COPDEMConverter."""

    def test_initialization(self, conversion_options):
        """Test converter initialization."""
        converter = COPDEMConverter(conversion_options)

        assert converter.converter_name == "COPDEMConverter"
        assert "GeoTIFF" in converter.supported_input_formats
        assert "DTED" in converter.supported_input_formats
        assert "COG" in converter.supported_output_formats
        assert converter.vertical_datum == "EGM2008"
        assert converter.horizontal_datum == "WGS84-G1150"

    def test_extract_product_format(
        self, conversion_options, sample_cop_dem_product_30m
    ):
        """Test product format extraction."""
        converter = COPDEMConverter(conversion_options)

        # Test DGED format detection
        format_detected = converter._extract_product_format(sample_cop_dem_product_30m)
        assert format_detected == "DGED"

        # Test DTED format detection
        sample_cop_dem_product_30m.product_type = "GLO_30_DTED"
        format_detected = converter._extract_product_format(sample_cop_dem_product_30m)
        assert format_detected == "DTED"

    def test_detect_cop_dem_metadata_30m(
        self, conversion_options, sample_cop_dem_product_30m, mock_dem_file_30m
    ):
        """Test COP-DEM metadata detection for 30m product."""
        converter = COPDEMConverter(conversion_options)

        metadata = converter._detect_cop_dem_metadata(
            mock_dem_file_30m, sample_cop_dem_product_30m
        )

        assert metadata.resolution == COPDEMResolution.RES_30M
        assert metadata.coverage == COPDEMCoverage.GLOBAL
        assert metadata.format_type == COPDEMFormat.DGED
        assert metadata.vertical_datum == "EGM2008"
        assert metadata.horizontal_datum == "WGS84-G1150"
        assert metadata.elevation_min is not None
        assert metadata.elevation_max is not None

    def test_detect_cop_dem_metadata_10m(
        self, conversion_options, sample_cop_dem_product_10m, mock_dem_file_10m
    ):
        """Test COP-DEM metadata detection for 10m product."""
        converter = COPDEMConverter(conversion_options)

        metadata = converter._detect_cop_dem_metadata(
            mock_dem_file_10m, sample_cop_dem_product_10m
        )

        assert metadata.resolution == COPDEMResolution.RES_10M
        assert metadata.coverage == COPDEMCoverage.EUROPE
        assert metadata.format_type == COPDEMFormat.INSP

    def test_extract_resolution(self, conversion_options):
        """Test resolution extraction from product information."""
        converter = COPDEMConverter(conversion_options)

        # Test 30m resolution
        product_30m = Mock()
        product_30m.title = "COP-DEM GLO-30 DGED"
        product_30m.product_type = "GLO_30_DGED"
        assert converter._extract_resolution(product_30m) == COPDEMResolution.RES_30M

        # Test 10m resolution
        product_10m = Mock()
        product_10m.title = "COP-DEM EEA-10 INSP"
        product_10m.product_type = "EEA_10_INSP"
        assert converter._extract_resolution(product_10m) == COPDEMResolution.RES_10M

        # Test 90m resolution
        product_90m = Mock()
        product_90m.title = "COP-DEM GLO-90 DGED"
        product_90m.product_type = "GLO_90_DGED"
        assert converter._extract_resolution(product_90m) == COPDEMResolution.RES_90M

    def test_extract_coverage(self, conversion_options):
        """Test coverage extraction from product information."""
        converter = COPDEMConverter(conversion_options)

        # Test Europe coverage
        product_eur = Mock()
        product_eur.title = "COP-DEM EEA-10"
        product_eur.product_type = "EEA_10_INSP"
        assert converter._extract_coverage(product_eur) == COPDEMCoverage.EUROPE

        # Test Global coverage
        product_glo = Mock()
        product_glo.title = "COP-DEM GLO-30"
        product_glo.product_type = "GLO_30_DGED"
        assert converter._extract_coverage(product_glo) == COPDEMCoverage.GLOBAL

    def test_parse_grid_id_from_text(self, conversion_options):
        """Test grid ID parsing from text."""
        converter = COPDEMConverter(conversion_options)

        # Test valid grid IDs
        assert converter._parse_grid_id_from_text("N59E010") == "N59E010"
        assert converter._parse_grid_id_from_text("S45W123") == "S45W123"
        assert (
            converter._parse_grid_id_from_text("COP-DEM_GLO-30-DGED_N59E010")
            == "N59E010"
        )

        # Test invalid/missing grid IDs
        assert converter._parse_grid_id_from_text("no_grid_here") is None
        assert converter._parse_grid_id_from_text("") is None

    def test_analyze_elevation_data(self, conversion_options, mock_dem_file_30m):
        """Test elevation data analysis."""
        converter = COPDEMConverter(conversion_options)

        stats = converter._analyze_elevation_data(mock_dem_file_30m)

        assert "min" in stats
        assert "max" in stats
        assert "mean" in stats
        assert "dtype" in stats
        assert stats["min"] < stats["max"]
        assert stats["dtype"] == "int16"

    @pytest.mark.asyncio
    async def test_is_valid_cog(self, conversion_options, mock_dem_file_30m):
        """Test COG validation check."""
        converter = COPDEMConverter(conversion_options)

        # Mock file is not a COG initially
        is_cog = await converter._is_valid_cog(mock_dem_file_30m)
        assert not is_cog  # Basic GeoTIFF is not COG compliant

    @pytest.mark.asyncio
    async def test_convert_single_basic(
        self, conversion_options, sample_cop_dem_product_30m, mock_dem_file_30m
    ):
        """Test basic single file conversion."""
        converter = COPDEMConverter(conversion_options)

        output_path = (
            conversion_options.output_directory / "converted" / "test_output.tif"
        )

        with patch.object(converter, "_is_valid_cog", return_value=False):
            result_path = await converter.convert_single(
                sample_cop_dem_product_30m, mock_dem_file_30m, output_path
            )

        assert result_path.exists()
        assert result_path.suffix == ".tif"

        # Verify the output is a valid GeoTIFF
        with rasterio.open(result_path) as src:
            assert src.driver == "GTiff"
            assert src.count >= 1
            assert src.crs is not None
            assert src.width > 0
            assert src.height > 0

    @pytest.mark.asyncio
    async def test_convert_single_with_metadata(
        self, conversion_options, sample_cop_dem_product_30m, mock_dem_file_30m
    ):
        """Test conversion with metadata preservation."""
        conversion_options.preserve_metadata = True
        converter = COPDEMConverter(conversion_options)

        output_path = (
            conversion_options.output_directory / "converted" / "test_output_meta.tif"
        )

        with patch.object(converter, "_is_valid_cog", return_value=False):
            result_path = await converter.convert_single(
                sample_cop_dem_product_30m, mock_dem_file_30m, output_path
            )

        # Check that metadata JSON was created
        metadata_path = result_path.with_suffix(".json")
        assert metadata_path.exists()

        # Validate metadata content
        with open(metadata_path, "r") as f:
            metadata = json.load(f)

        assert "conversion_info" in metadata
        assert "product_info" in metadata
        assert "cop_dem_metadata" in metadata
        assert "spatial_info" in metadata
        assert metadata["product_info"]["id"] == sample_cop_dem_product_30m.id

    def test_create_cop_dem_geotiff_tags(
        self, conversion_options, sample_cop_dem_product_30m
    ):
        """Test COP-DEM GeoTIFF tags creation."""
        converter = COPDEMConverter(conversion_options)

        # Create mock metadata
        from cdse_download.models.cop_dem import COPDEMMetadata

        cop_dem_metadata = COPDEMMetadata(
            resolution=COPDEMResolution.RES_30M,
            coverage=COPDEMCoverage.GLOBAL,
            format_type=COPDEMFormat.DGED,
            processing_level=COPDEMProcessingLevel.LEVEL3,
            platform=COPDEMPlatform.COPERNICUS_DEM,
            instrument=COPDEMInstrument.SAR,
            product_type=COPDEMProductType.DEM,
            grid_id=COPDEMGridID("N59E010"),
            elevation_min=-100.0,
            elevation_max=2500.0,
            elevation_mean=450.0,
        )

        tags = converter._create_cop_dem_additional_tags(cop_dem_metadata)

        # Product-level tags are now handled by standardized generation
        # Check COP-DEM specific additional tags
        assert "COP_DEM_RESOLUTION" in tags
        assert "COP_DEM_COVERAGE" in tags
        assert "VERTICAL_DATUM" in tags
        assert "HORIZONTAL_DATUM" in tags
        assert "GRID_ID" in tags
        assert "ELEVATION_MIN" in tags
        assert "ELEVATION_MAX" in tags
        assert tags["COP_DEM_RESOLUTION"] == "30m"
        assert tags["COP_DEM_COVERAGE"] == "global"
        assert tags["GRID_ID"] == "N59E010"

    @pytest.mark.asyncio
    async def test_validate_converted_output(
        self, conversion_options, sample_cop_dem_product_30m, mock_dem_file_30m
    ):
        """Test output validation."""
        converter = COPDEMConverter(conversion_options)

        # Test with valid file
        is_valid = await converter.validate_converted_output(
            mock_dem_file_30m, sample_cop_dem_product_30m
        )
        assert is_valid

        # Test with non-existent file
        non_existent = Path("/tmp/does_not_exist.tif")
        with pytest.raises(CDSEValidationError):
            await converter.validate_converted_output(
                non_existent, sample_cop_dem_product_30m
            )

    def test_extract_spatial_metadata(self, conversion_options, mock_dem_file_30m):
        """Test spatial metadata extraction."""
        converter = COPDEMConverter(conversion_options)

        spatial_metadata = converter._extract_spatial_metadata(mock_dem_file_30m)

        assert "width" in spatial_metadata
        assert "height" in spatial_metadata
        assert "crs" in spatial_metadata
        assert "bounds" in spatial_metadata
        assert "center" in spatial_metadata
        assert "pixel_size" in spatial_metadata

        # Verify bounds are reasonable for test data
        bounds = spatial_metadata["bounds"]
        assert 10.0 <= bounds["west"] <= bounds["east"] <= 11.0
        assert 59.0 <= bounds["south"] <= bounds["north"] <= 60.0

    def test_generate_grid_metadata(self, conversion_options):
        """Test grid metadata generation."""
        converter = COPDEMConverter(conversion_options)

        # Create mock metadata with grid ID
        from cdse_download.models.cop_dem import COPDEMMetadata

        cop_dem_metadata = COPDEMMetadata(
            resolution=COPDEMResolution.RES_30M,
            coverage=COPDEMCoverage.GLOBAL,
            format_type=COPDEMFormat.DGED,
            processing_level=COPDEMProcessingLevel.LEVEL3,
            platform=COPDEMPlatform.COPERNICUS_DEM,
            instrument=COPDEMInstrument.SAR,
            product_type=COPDEMProductType.DEM,
            grid_id=COPDEMGridID("N59E010"),
        )

        spatial_info = {
            "bounds": {"west": 10.0, "south": 59.0, "east": 11.0, "north": 60.0}
        }

        grid_metadata = converter._generate_grid_metadata(
            cop_dem_metadata, spatial_info
        )

        assert "grid_system" in grid_metadata
        assert "tile_size_degrees" in grid_metadata
        assert "grid_id" in grid_metadata
        assert "bounds_decimal_degrees" in grid_metadata
        assert grid_metadata["tile_size_degrees"] == 1.0

    def test_generate_elevation_metadata(self, conversion_options, mock_dem_file_30m):
        """Test elevation metadata generation."""
        converter = COPDEMConverter(conversion_options)

        # Create mock metadata
        from cdse_download.models.cop_dem import COPDEMMetadata

        cop_dem_metadata = COPDEMMetadata(
            resolution=COPDEMResolution.RES_30M,
            coverage=COPDEMCoverage.GLOBAL,
            format_type=COPDEMFormat.DGED,
            processing_level=COPDEMProcessingLevel.LEVEL3,
            platform=COPDEMPlatform.COPERNICUS_DEM,
            instrument=COPDEMInstrument.SAR,
            product_type=COPDEMProductType.DEM,
            elevation_min=-100.0,
            elevation_max=2500.0,
            elevation_mean=450.0,
            nodata_value=-32768.0,
        )

        elevation_metadata = converter._generate_elevation_metadata(
            cop_dem_metadata, mock_dem_file_30m
        )

        assert "unit" in elevation_metadata
        assert "vertical_datum" in elevation_metadata
        assert "data_type" in elevation_metadata
        assert "statistics" in elevation_metadata
        assert "nodata_value" in elevation_metadata
        assert "resolution" in elevation_metadata
        assert elevation_metadata["unit"] == "meters"
        assert elevation_metadata["vertical_datum"] == "EGM2008"
        assert elevation_metadata["resolution"]["value"] == 30

    def test_generate_quality_metadata(self, conversion_options):
        """Test quality metadata generation."""
        converter = COPDEMConverter(conversion_options)

        # Test different resolutions
        from cdse_download.models.cop_dem import COPDEMMetadata

        # 10m resolution metadata
        metadata_10m = COPDEMMetadata(
            resolution=COPDEMResolution.RES_10M,
            coverage=COPDEMCoverage.EUROPE,
            format_type=COPDEMFormat.INSP,
            processing_level=COPDEMProcessingLevel.LEVEL3,
            platform=COPDEMPlatform.COPERNICUS_DEM,
            instrument=COPDEMInstrument.SAR,
            product_type=COPDEMProductType.DEM,
        )

        quality_metadata = converter._generate_quality_metadata(metadata_10m)

        assert "vertical_accuracy" in quality_metadata
        assert "processing_level" in quality_metadata
        assert "data_source" in quality_metadata
        assert "format_compliance" in quality_metadata
        assert "< 2m" in quality_metadata["vertical_accuracy"]  # 10m accuracy

        # 30m resolution metadata
        metadata_30m = COPDEMMetadata(
            resolution=COPDEMResolution.RES_30M,
            coverage=COPDEMCoverage.GLOBAL,
            format_type=COPDEMFormat.DGED,
            processing_level=COPDEMProcessingLevel.LEVEL3,
            platform=COPDEMPlatform.COPERNICUS_DEM,
            instrument=COPDEMInstrument.SAR,
            product_type=COPDEMProductType.DEM,
        )

        quality_metadata = converter._generate_quality_metadata(metadata_30m)
        assert "< 4m" in quality_metadata["vertical_accuracy"]  # 30m/90m accuracy

    def test_input_format_validation(
        self, conversion_options, sample_cop_dem_product_30m
    ):
        """Test input format validation."""
        converter = COPDEMConverter(conversion_options)

        # Should pass for valid COP-DEM product
        assert converter.validate_input_format(sample_cop_dem_product_30m)

        # Test with invalid format
        invalid_product = Mock()
        invalid_product.title = "Invalid format"
        invalid_product.product_type = "UNKNOWN"
        invalid_product.id = "test"

        with patch.object(converter, "_extract_product_format", return_value="INVALID"):
            with pytest.raises(CDSEValidationError):
                converter.validate_input_format(invalid_product)

    def test_output_format_validation(self, conversion_options):
        """Test output format validation."""
        converter = COPDEMConverter(conversion_options)

        # Should pass for valid output format
        assert converter.validate_output_format()

        # Test with invalid output format
        conversion_options.output_format = "INVALID_FORMAT"
        with pytest.raises(CDSEValidationError):
            converter.validate_output_format()


class TestCOPDEMGridIDIntegration:
    """Test COP-DEM converter integration with grid ID functionality."""

    def test_grid_id_extraction_and_usage(self, conversion_options):
        """Test grid ID extraction and usage in metadata."""
        converter = COPDEMConverter(conversion_options)

        # Test grid ID parsing from product title
        product_with_grid = Mock()
        product_with_grid.title = "COP-DEM_GLO-30-DGED__2022_1_N59E010_0004"
        product_with_grid.product_type = "GLO_30_DGED"

        # Mock file path
        mock_file = Mock()
        mock_file.name = "N59E010_dem.tif"
        mock_file.exists.return_value = True
        mock_file.stat.return_value.st_size = 1000000

        grid_id = converter._extract_grid_id(product_with_grid, mock_file)

        assert grid_id is not None
        assert grid_id.grid_id == "N59E010"
        assert grid_id.latitude_degrees == 59.0
        assert grid_id.longitude_degrees == 10.0

    def test_bounds_calculation_from_grid(self, conversion_options):
        """Test that grid bounds are correctly calculated."""
        from cdse_download.models.cop_dem import COPDEMGridID

        grid_id = COPDEMGridID("N59E010")
        bounds = grid_id.get_tile_bounds()

        # Verify 1-degree tile bounds
        assert bounds.west == 10.0
        assert bounds.south == 59.0
        assert bounds.east == 11.0
        assert bounds.north == 60.0
