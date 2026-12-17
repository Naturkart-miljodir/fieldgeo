"""Unit tests for CLMS converter.

Tests the CLMSConverter class with mock CLMS data files.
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
from cdse_download.conversion.clms_converter import CLMSConverter
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.clms import CLMSDataCategory
from cdse_download.models.clms import CLMSCoverageType
from cdse_download.models.clms import CLMSFrequency
from cdse_download.models.clms import CLMSProductType
from cdse_download.models.clms import CLMSResolution
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct


@pytest.fixture
def sample_clms_product_corine():
    """Create a sample CLMS CORINE Land Cover product for testing."""
    return CDSEProduct(
        id="CLMS_CORINE_2018_100m_V2020_20u1",
        collection="CLMS",
        title="CORINE Land Cover 2018 100m V2020",
        description="CORINE Land Cover 2018 - 100m resolution",
        geometry={
            "type": "Polygon",
            "coordinates": [[[5, 45], [15, 45], [15, 55], [5, 55], [5, 45]]],
        },
        properties={"datetime": "2018-01-01T00:00:00Z"},
        assets={
            "data": CDSEAsset(
                href="test_clc.tif", title="Land Cover Data", media_type="image/tiff"
            )
        },
        download_url="https://example.com/test_clc.tif",
        file_size=1024000,
        checksum="sha256:abcd1234",
        platform="LANDSAT",
        instrument="OLI",
        product_type="CORINE_LAND_COVER",
        processing_level="L3",
        sensing_time=datetime(2018, 1, 1),
    )


@pytest.fixture
def sample_clms_product_ndvi():
    """Create a sample CLMS NDVI product for testing."""
    return CDSEProduct(
        id="CLMS_NDVI_300m_V1_DEKAD_20230101",
        collection="CLMS",
        title="CLMS NDVI 300m 10-daily V1.0",
        description="Vegetation Index NDVI 300m 10-daily",
        geometry={
            "type": "Polygon",
            "coordinates": [[[5, 45], [15, 45], [15, 55], [5, 55], [5, 45]]],
        },
        properties={"datetime": "2023-01-01T00:00:00Z"},
        assets={
            "data": CDSEAsset(
                href="test_ndvi.tif", title="NDVI Data", media_type="image/tiff"
            )
        },
        download_url="https://example.com/test_ndvi.tif",
        file_size=512000,
        checksum="sha256:efgh5678",
        platform="PROBA-V",
        instrument="VEGETATION",
        product_type="VEGETATION_INDICES",
        processing_level="L3",
        sensing_time=datetime(2023, 1, 1),
    )


@pytest.fixture
def sample_clms_vector_product():
    """Create a sample CLMS vector product for testing."""
    return CDSEProduct(
        id="CLMS_UA_2018_VECTOR_V1",
        collection="CLMS",
        title="Urban Atlas 2018 Vector V1.0",
        description="Urban Atlas 2018 - Vector format",
        geometry={
            "type": "Polygon",
            "coordinates": [[[5, 45], [15, 45], [15, 55], [5, 55], [5, 45]]],
        },
        properties={"datetime": "2018-01-01T00:00:00Z"},
        assets={
            "data": CDSEAsset(
                href="test_ua.shp",
                title="Urban Atlas Vector",
                media_type="application/x-shapefile",
            )
        },
        download_url="https://example.com/test_ua.shp",
        file_size=2048000,
        checksum="sha256:ijkl9012",
        platform="SENTINEL-2",
        instrument="MSI",
        product_type="URBAN_ATLAS",
        processing_level="L3",
        sensing_time=datetime(2018, 1, 1),
    )


@pytest.fixture
def temp_output_dir():
    """Create temporary directory for test outputs."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def conversion_options(temp_output_dir):
    """Create conversion options for testing."""
    return ConversionOptions(
        output_format="GeoTIFF",
        output_directory=temp_output_dir,
        overwrite_existing=True,
        preserve_metadata=True,
        compress_output=True,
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
def vector_conversion_options(temp_output_dir):
    """Create vector conversion options for testing."""
    return ConversionOptions(
        output_format="GPKG",
        output_directory=temp_output_dir,
        overwrite_existing=True,
        preserve_metadata=True,
        compress_output=False,
        validate_output=True,
    )


def create_test_raster_file(output_path: Path, data_type: str = "categorical") -> Path:
    """Create a test raster file for CLMS testing.

    Args:
        output_path: Path for the test file
        data_type: Type of data ('categorical' or 'continuous')

    Returns:
        Path to created test file
    """
    # Create test raster data
    width, height = 100, 100

    if data_type == "categorical":
        # Create categorical data (land cover classes)
        data = np.random.randint(1, 45, size=(height, width), dtype=np.uint8)
    else:
        # Create continuous data (vegetation indices)
        data = np.random.uniform(-1, 1, size=(height, width)).astype(np.float32)

    # Create test GeoTIFF
    transform = from_bounds(5, 45, 15, 55, width, height)
    crs = CRS.from_epsg(4326)

    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=0 if data_type == "categorical" else -9999,
    ) as dst:
        dst.write(data, 1)

    return output_path


class TestCLMSConverter:
    """Test cases for CLMSConverter class."""

    def test_converter_initialization(self, conversion_options):
        """Test converter initialization."""
        converter = CLMSConverter(conversion_options)

        assert converter.converter_name == "CLMSConverter"
        assert "GeoTIFF" in converter.supported_input_formats
        assert "Shapefile" in converter.supported_input_formats
        assert "GeoTIFF" in converter.supported_output_formats
        assert "COG" in converter.supported_output_formats
        assert "GPKG" in converter.supported_output_formats

    def test_extract_product_format_raster(self, sample_clms_product_corine):
        """Test product format extraction for raster data."""
        converter = CLMSConverter(Mock())

        # Test GeoTIFF format detection
        format_detected = converter._extract_product_format(sample_clms_product_corine)
        assert format_detected == "GeoTIFF"

    def test_extract_product_format_vector(self, sample_clms_vector_product):
        """Test product format extraction for vector data."""
        converter = CLMSConverter(Mock())

        # Test Shapefile format detection
        format_detected = converter._extract_product_format(sample_clms_vector_product)
        assert format_detected == "Shapefile"

    def test_clms_metadata_detection_corine(
        self, sample_clms_product_corine, temp_output_dir
    ):
        """Test CLMS metadata detection for CORINE product."""
        converter = CLMSConverter(Mock())

        # Create test file
        test_file = create_test_raster_file(
            temp_output_dir / "test_corine.tif", "categorical"
        )

        # Test metadata detection
        metadata = converter._detect_clms_metadata(
            test_file, sample_clms_product_corine
        )

        assert metadata.data_category == CLMSDataCategory.LAND_COVER_LAND_USE
        assert metadata.product_type == CLMSProductType.CORINE_LAND_COVER
        assert metadata.coverage_type == CLMSCoverageType.PAN_EUROPEAN
        assert metadata.spatial_resolution == CLMSResolution.RES_100M
        assert metadata.frequency == CLMSFrequency.YEARLY

    def test_clms_metadata_detection_ndvi(
        self, sample_clms_product_ndvi, temp_output_dir
    ):
        """Test CLMS metadata detection for NDVI product."""
        converter = CLMSConverter(Mock())

        # Create test file
        test_file = create_test_raster_file(
            temp_output_dir / "test_ndvi.tif", "continuous"
        )

        # Test metadata detection
        metadata = converter._detect_clms_metadata(test_file, sample_clms_product_ndvi)

        assert metadata.data_category == CLMSDataCategory.BIO_GEOPHYSICAL
        assert metadata.product_type == CLMSProductType.VEGETATION_INDICES
        assert metadata.coverage_type == CLMSCoverageType.PAN_EUROPEAN
        assert metadata.spatial_resolution == CLMSResolution.RES_300M
        assert metadata.frequency == CLMSFrequency.TEN_DAILY

    def test_spatial_resolution_detection(
        self, sample_clms_product_corine, temp_output_dir
    ):
        """Test spatial resolution detection from file."""
        converter = CLMSConverter(Mock())

        # Create test file with 100m resolution
        test_file = temp_output_dir / "test_100m.tif"
        width, height = 100, 100
        data = np.random.randint(1, 45, size=(height, width), dtype=np.uint8)

        # Create transform with 100m pixel size
        transform = from_bounds(0, 0, 10000, 10000, width, height)  # 100m pixels
        crs = CRS.from_epsg(3857)  # Projected CRS

        with rasterio.open(
            test_file,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=data.dtype,
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(data, 1)

        # Test resolution detection
        resolution = converter._analyze_file_resolution(test_file)
        assert resolution == CLMSResolution.RES_100M

    @pytest.mark.asyncio
    async def test_convert_raster_single(
        self, sample_clms_product_corine, conversion_options, temp_output_dir
    ):
        """Test single raster conversion."""
        converter = CLMSConverter(conversion_options)

        # Create test input file
        input_file = create_test_raster_file(
            temp_output_dir / "input_corine.tif", "categorical"
        )
        output_file = temp_output_dir / "output_corine.tif"

        # Test conversion
        result_path = await converter.convert_single(
            sample_clms_product_corine, input_file, output_file
        )

        # Verify output
        assert result_path.exists()
        assert result_path == output_file

        # Check output file properties
        with rasterio.open(result_path) as src:
            assert src.count == 1
            assert src.crs is not None
            assert src.transform is not None

            # Check metadata tags
            tags = src.tags()
            assert "CLMS_DATA_CATEGORY" in tags
            assert "CLMS_PRODUCT_TYPE" in tags
            assert "NATIVE_RESOLUTION_PRESERVED" in tags
            assert "NATIVE_PROJECTION_PRESERVED" in tags

    @pytest.mark.asyncio
    async def test_convert_raster_single_cog(
        self, sample_clms_product_corine, cog_conversion_options, temp_output_dir
    ):
        """Test single raster conversion to COG."""
        converter = CLMSConverter(cog_conversion_options)

        # Create test input file
        input_file = create_test_raster_file(
            temp_output_dir / "input_corine.tif", "categorical"
        )
        output_file = temp_output_dir / "output_corine.tif"

        # Test conversion
        result_path = await converter.convert_single(
            sample_clms_product_corine, input_file, output_file
        )

        # Verify output
        assert result_path.exists()

        # Check COG structure (now uses standardized 256x256 tiling)
        with rasterio.open(result_path) as src:
            assert src.profile["tiled"] is True
            assert src.profile["blockxsize"] == 256
            assert src.profile["blockysize"] == 256
            assert src.overviews(1) is not None  # Should have overviews

    @pytest.mark.asyncio
    async def test_convert_continuous_data(
        self, sample_clms_product_ndvi, conversion_options, temp_output_dir
    ):
        """Test conversion of continuous data (NDVI)."""
        converter = CLMSConverter(conversion_options)

        # Create test input file with continuous data
        input_file = create_test_raster_file(
            temp_output_dir / "input_ndvi.tif", "continuous"
        )
        output_file = temp_output_dir / "output_ndvi.tif"

        # Test conversion
        result_path = await converter.convert_single(
            sample_clms_product_ndvi, input_file, output_file
        )

        # Verify output
        assert result_path.exists()

        # Check output file properties
        with rasterio.open(result_path) as src:
            assert src.dtypes[0] == "float32"

            # Check metadata tags
            tags = src.tags()
            assert tags["CLMS_DATA_CATEGORY"] == "bio_geophysical"
            assert tags["CLMS_PRODUCT_TYPE"] == "vegetation_indices"

    @pytest.mark.asyncio
    async def test_metadata_json_generation(
        self, sample_clms_product_corine, conversion_options, temp_output_dir
    ):
        """Test metadata JSON generation."""
        converter = CLMSConverter(conversion_options)

        # Create test input file
        input_file = create_test_raster_file(
            temp_output_dir / "input_corine.tif", "categorical"
        )
        output_file = temp_output_dir / "output_corine.tif"

        # Test conversion
        result_path = await converter.convert_single(
            sample_clms_product_corine, input_file, output_file
        )

        # Check for metadata JSON file
        metadata_file = result_path.with_suffix(".json")
        assert metadata_file.exists()

        # Verify metadata content
        with open(metadata_file, "r") as f:
            metadata = json.load(f)

        assert "conversion_info" in metadata
        assert "product_info" in metadata
        assert "clms_metadata" in metadata
        assert "spatial_info" in metadata
        assert "data_characteristics" in metadata
        assert "quality_info" in metadata
        assert "classification_info" in metadata
        assert "temporal_info" in metadata

        # Check specific CLMS metadata
        clms_meta = metadata["clms_metadata"]
        assert clms_meta["data_category"] == "land_cover_land_use"
        assert clms_meta["product_type"] == "corine_land_cover"

        # Check data characteristics
        data_chars = metadata["data_characteristics"]
        assert data_chars["native_resolution_preserved"] is True
        assert data_chars["native_projection_preserved"] is True

    @pytest.mark.asyncio
    async def test_raster_validation(
        self, sample_clms_product_corine, conversion_options, temp_output_dir
    ):
        """Test raster output validation."""
        converter = CLMSConverter(conversion_options)

        # Create test input file
        input_file = create_test_raster_file(
            temp_output_dir / "input_corine.tif", "categorical"
        )
        output_file = temp_output_dir / "output_corine.tif"

        # Test conversion
        result_path = await converter.convert_single(
            sample_clms_product_corine, input_file, output_file
        )

        # Test validation
        is_valid = await converter.validate_converted_output(
            result_path, sample_clms_product_corine
        )
        assert is_valid is True

    def test_land_cover_classes_loading(self, conversion_options):
        """Test land cover classes loading."""
        converter = CLMSConverter(conversion_options)

        # Check that land cover classes are loaded
        assert "CORINE" in converter.land_cover_classes
        assert "Urban_Atlas" in converter.land_cover_classes

        # Check CORINE structure
        corine_classes = converter.land_cover_classes["CORINE"]
        assert "description" in corine_classes
        assert "levels" in corine_classes
        assert "classes" in corine_classes
        assert corine_classes["levels"] == 3

    def test_vegetation_indices_loading(self, conversion_options):
        """Test vegetation indices loading."""
        converter = CLMSConverter(conversion_options)

        # Check that vegetation indices are loaded
        assert "NDVI" in converter.vegetation_indices
        assert "LAI" in converter.vegetation_indices
        assert "FAPAR" in converter.vegetation_indices

        # Check NDVI structure
        ndvi_info = converter.vegetation_indices["NDVI"]
        assert "description" in ndvi_info
        assert "formula" in ndvi_info
        assert "range" in ndvi_info
        assert "units" in ndvi_info
        assert ndvi_info["range"] == [-1, 1]

    def test_get_output_extension(self, conversion_options, vector_conversion_options):
        """Test output extension determination."""
        # Test GeoTIFF extension
        converter = CLMSConverter(conversion_options)
        assert converter._get_output_extension() == ".tif"

        # Test GPKG extension
        converter = CLMSConverter(vector_conversion_options)
        assert converter._get_output_extension() == ".gpkg"

    def test_is_categorical_data(self, conversion_options):
        """Test categorical data detection."""
        converter = CLMSConverter(conversion_options)

        # Create test metadata
        from cdse_download.models.clms import CLMSMetadata

        # Test categorical data
        categorical_metadata = CLMSMetadata(
            data_category=CLMSDataCategory.LAND_COVER_LAND_USE,
            coverage_type=CLMSCoverageType.PAN_EUROPEAN,
            product_type=CLMSProductType.CORINE_LAND_COVER,
            spatial_resolution=CLMSResolution.RES_100M,
            frequency=CLMSFrequency.YEARLY,
            version="1.0",
        )

        assert converter._is_categorical_data(categorical_metadata) is True

        # Test continuous data
        continuous_metadata = CLMSMetadata(
            data_category=CLMSDataCategory.BIO_GEOPHYSICAL,
            coverage_type=CLMSCoverageType.PAN_EUROPEAN,
            product_type=CLMSProductType.VEGETATION_INDICES,
            spatial_resolution=CLMSResolution.RES_300M,
            frequency=CLMSFrequency.TEN_DAILY,
            version="1.0",
        )

        assert converter._is_categorical_data(continuous_metadata) is False

    def test_band_descriptions(self, conversion_options):
        """Test band description generation."""
        converter = CLMSConverter(conversion_options)

        # Create test metadata
        from cdse_download.models.clms import CLMSMetadata

        # Test CORINE band description
        corine_metadata = CLMSMetadata(
            data_category=CLMSDataCategory.LAND_COVER_LAND_USE,
            coverage_type=CLMSCoverageType.PAN_EUROPEAN,
            product_type=CLMSProductType.CORINE_LAND_COVER,
            spatial_resolution=CLMSResolution.RES_100M,
            frequency=CLMSFrequency.YEARLY,
            version="1.0",
        )

        description = converter._get_band_description(corine_metadata, 1)
        assert "CORINE Land Cover Classification" in description

        # Test NDVI band description
        ndvi_metadata = CLMSMetadata(
            data_category=CLMSDataCategory.BIO_GEOPHYSICAL,
            coverage_type=CLMSCoverageType.PAN_EUROPEAN,
            product_type=CLMSProductType.VEGETATION_INDICES,
            spatial_resolution=CLMSResolution.RES_300M,
            frequency=CLMSFrequency.TEN_DAILY,
            version="1.0",
            variable_units="dimensionless",
        )

        description = converter._get_band_description(ndvi_metadata, 1)
        assert "Vegetation Index" in description
        assert "dimensionless" in description

    @pytest.mark.asyncio
    async def test_error_handling_missing_file(
        self, sample_clms_product_corine, conversion_options, temp_output_dir
    ):
        """Test error handling for missing input file."""
        converter = CLMSConverter(conversion_options)

        # Test with non-existent input file
        input_file = temp_output_dir / "nonexistent.tif"
        output_file = temp_output_dir / "output.tif"

        with pytest.raises(CDSEError) as exc_info:
            await converter.convert_single(
                sample_clms_product_corine, input_file, output_file
            )

        assert "Input file not found" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_error_handling_validation_failure(
        self, sample_clms_product_corine, conversion_options, temp_output_dir
    ):
        """Test error handling for validation failure."""
        converter = CLMSConverter(conversion_options)

        # Test with non-existent output file
        output_file = temp_output_dir / "nonexistent.tif"

        with pytest.raises(CDSEValidationError) as exc_info:
            await converter.validate_converted_output(
                output_file, sample_clms_product_corine
            )

        assert "Output file does not exist" in str(exc_info.value)
