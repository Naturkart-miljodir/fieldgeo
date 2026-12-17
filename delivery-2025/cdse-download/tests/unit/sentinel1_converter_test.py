"""Unit tests for Sentinel-1 converter.

Tests the Sentinel1Converter class with mock SAFE archive structures.
"""

import json
import tempfile
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_bounds

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.sentinel1_converter import Sentinel1Converter
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import CDSEProduct


@pytest.fixture
def sample_s1_product():
    """Create a sample Sentinel-1 product for testing."""
    return CDSEProduct(
        id="S1A_IW_GRDH_1SDV_20240101T120000_20240101T120025_051234_062F0E_1234",
        collection="SENTINEL-1",
        title="Sentinel-1A IW GRDH 1SDV",
        description="Sentinel-1A Level-1 Ground Range Detected High Resolution",
        geometry={
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]],
        },
        properties={"datetime": "2024-01-01T12:00:00Z"},
        assets={
            "safe": CDSEAsset(
                href="test.zip", title="SAFE Archive", media_type="application/zip"
            )
        },
        download_url="https://example.com/test.zip",
        file_size=1024000,
        checksum="abc123",
        processing_level="Level-1",
        platform="Sentinel-1A",
        instrument="C-SAR",
        product_type="GRD",
        sensing_time=datetime(2024, 1, 1, 12, 0, 0),
    )


@pytest.fixture
def conversion_options():
    """Create conversion options for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield ConversionOptions(
            output_format="GeoTIFF",
            output_directory=Path(temp_dir),
            overwrite_existing=True,
            preserve_metadata=True,
            compress_output=True,
            validate_output=True,
            cleanup_intermediate=True,
            max_workers=1,
        )


@pytest.fixture
def mock_safe_archive():
    """Create a mock SAFE archive structure."""
    with tempfile.TemporaryDirectory() as temp_dir:
        safe_dir = Path(temp_dir) / "test.SAFE"
        safe_dir.mkdir()

        # Create manifest.safe
        manifest_content = """<?xml version="1.0" encoding="UTF-8"?>
<xfdu:XFDU xmlns:xfdu="urn:ccsds:schema:xfdu:1"
           xmlns:safe="http://www.esa.int/safe/sentinel-1.0">
    <informationPackageMap>
        <xfdu:contentUnit unitType="SAFE Archive Information Package" textInfo="Sentinel-1 Product">
        </xfdu:contentUnit>
    </informationPackageMap>
    <metadataSection>
        <metadataObject>
            <metadataWrap mimeType="text/xml" vocabularyName="SAFE" textInfo="General Product Information">
                <xmlData>
                    <generalProductInformation xmlns="http://www.esa.int/safe/sentinel-1.0">
                        <mode>IW</mode>
                        <pass>ASCENDING</pass>
                        <relativeOrbitNumber>123</relativeOrbitNumber>
                        <cycleNumber>45</cycleNumber>
                    </generalProductInformation>
                </xmlData>
            </metadataWrap>
        </metadataObject>
    </metadataSection>
</xfdu:XFDU>"""

        with open(safe_dir / "manifest.safe", "w") as f:
            f.write(manifest_content)

        # Create measurement directory and mock GeoTIFF files
        measurement_dir = safe_dir / "measurement"
        measurement_dir.mkdir()

        # Create mock GeoTIFF files for different polarizations
        mock_geotiffs = {
            "s1a-iw-grd-vv-001.tiff": "VV",
            "s1a-iw-grd-vh-001.tiff": "VH",
        }

        for filename, pol in mock_geotiffs.items():
            geotiff_path = measurement_dir / filename

            # Create a simple mock GeoTIFF
            width, height = 100, 100
            transform = from_bounds(0, 0, 10, 10, width, height)
            data = np.random.randint(0, 255, (height, width), dtype=np.uint8)

            with rasterio.open(
                geotiff_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype=data.dtype,
                crs="EPSG:4326",
                transform=transform,
            ) as dst:
                dst.write(data, 1)

        # Create annotation directory
        annotation_dir = safe_dir / "annotation"
        annotation_dir.mkdir()

        yield safe_dir


class TestSentinel1Converter:
    """Test cases for Sentinel-1 converter."""

    def test_converter_initialization(self, conversion_options):
        """Test converter initialization."""
        converter = Sentinel1Converter(conversion_options)

        assert converter.converter_name == "Sentinel1Converter"
        assert "SAFE" in converter.supported_input_formats
        assert "GeoTIFF" in converter.supported_output_formats
        assert "COG" in converter.supported_output_formats

    def test_extract_product_format(self, conversion_options, sample_s1_product):
        """Test product format extraction."""
        converter = Sentinel1Converter(conversion_options)

        format_type = converter._extract_product_format(sample_s1_product)
        assert format_type == "SAFE"

    def test_get_output_extension(self, conversion_options):
        """Test output extension generation."""
        converter = Sentinel1Converter(conversion_options)

        extension = converter._get_output_extension()
        assert extension == ".tif"

    def test_validate_sentinel1_safe_valid(self, conversion_options, mock_safe_archive):
        """Test validation of valid SAFE archive."""
        converter = Sentinel1Converter(conversion_options)

        # Should not raise exception
        converter._validate_sentinel1_safe(mock_safe_archive)

    def test_validate_sentinel1_safe_invalid(self, conversion_options):
        """Test validation of invalid SAFE archive."""
        converter = Sentinel1Converter(conversion_options)

        with tempfile.TemporaryDirectory() as temp_dir:
            invalid_safe = Path(temp_dir) / "invalid.SAFE"
            invalid_safe.mkdir()

            with pytest.raises(CDSEValidationError):
                converter._validate_sentinel1_safe(invalid_safe)

    def test_find_measurement_files(self, conversion_options, mock_safe_archive):
        """Test finding measurement files in SAFE archive."""
        converter = Sentinel1Converter(conversion_options)

        measurement_files = converter._find_measurement_files(mock_safe_archive)
        assert len(measurement_files) == 2
        assert all(f.suffix.lower() in [".tif", ".tiff"] for f in measurement_files)

    def test_analyze_polarizations(self, conversion_options, mock_safe_archive):
        """Test polarization analysis from measurement files."""
        converter = Sentinel1Converter(conversion_options)

        measurement_files = converter._find_measurement_files(mock_safe_archive)
        polarization_info = converter._analyze_polarizations(measurement_files)

        assert "VV" in polarization_info
        assert "VH" in polarization_info
        assert len(polarization_info) == 2

    def test_extract_manifest_metadata(self, conversion_options, mock_safe_archive):
        """Test manifest metadata extraction."""
        converter = Sentinel1Converter(conversion_options)

        metadata = converter._extract_manifest_metadata(mock_safe_archive)

        assert "ACQUISITION_MODE" in metadata
        assert metadata["ACQUISITION_MODE"] == "IW"
        assert "ORBIT_DIRECTION" in metadata
        assert metadata["ORBIT_DIRECTION"] == "ASCENDING"

    def test_create_geotiff_tags(
        self, conversion_options, sample_s1_product, mock_safe_archive
    ):
        """Test GeoTIFF tag creation."""
        converter = Sentinel1Converter(conversion_options)

        polarizations = ["VV", "VH"]
        tags = converter._create_geotiff_tags(
            sample_s1_product, mock_safe_archive, polarizations
        )

        assert tags["PRODUCT_ID"] == sample_s1_product.id
        assert tags["PLATFORM"] == sample_s1_product.platform
        assert tags["POLARIZATIONS"] == "VV,VH"
        assert "ACQUISITION_MODE" in tags

    @pytest.mark.asyncio
    async def test_convert_single_multiband(
        self, conversion_options, sample_s1_product, mock_safe_archive
    ):
        """Test single product conversion to multi-band GeoTIFF."""
        converter = Sentinel1Converter(conversion_options)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "output.tif"

            # Mock the extract_safe_archive method to return our mock
            with patch.object(
                converter, "_extract_safe_archive", return_value=mock_safe_archive
            ):
                result_path = await converter.convert_single(
                    sample_s1_product, mock_safe_archive, output_path
                )

            assert result_path.exists()
            assert result_path.suffix == ".tif"

            # Verify GeoTIFF structure
            with rasterio.open(result_path) as src:
                assert src.count == 2  # VV and VH bands
                assert src.width > 0
                assert src.height > 0
                assert src.crs is not None

    @pytest.mark.asyncio
    async def test_convert_single_singleband(
        self, conversion_options, sample_s1_product
    ):
        """Test single product conversion to single-band GeoTIFF."""
        converter = Sentinel1Converter(conversion_options)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a SAFE archive with only one polarization
            safe_dir = Path(temp_dir) / "test_single.SAFE"
            safe_dir.mkdir()

            # Create manifest.safe
            manifest_content = """<?xml version="1.0" encoding="UTF-8"?>
<xfdu:XFDU xmlns:xfdu="urn:ccsds:schema:xfdu:1">
    <informationPackageMap>
        <xfdu:contentUnit unitType="SAFE Archive Information Package">
        </xfdu:contentUnit>
    </informationPackageMap>
</xfdu:XFDU>"""

            with open(safe_dir / "manifest.safe", "w") as f:
                f.write(manifest_content)

            # Create measurement directory with single polarization
            measurement_dir = safe_dir / "measurement"
            measurement_dir.mkdir()

            geotiff_path = measurement_dir / "s1a-iw-grd-vv-001.tiff"
            width, height = 50, 50
            transform = from_bounds(0, 0, 5, 5, width, height)
            data = np.random.randint(0, 255, (height, width), dtype=np.uint8)

            with rasterio.open(
                geotiff_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype=data.dtype,
                crs="EPSG:4326",
                transform=transform,
            ) as dst:
                dst.write(data, 1)

            output_path = Path(temp_dir) / "output_single.tif"

            with patch.object(
                converter, "_extract_safe_archive", return_value=safe_dir
            ):
                result_path = await converter.convert_single(
                    sample_s1_product, safe_dir, output_path
                )

            assert result_path.exists()

            # Verify single-band GeoTIFF structure
            with rasterio.open(result_path) as src:
                assert src.count == 1  # Only VV band
                assert src.width > 0
                assert src.height > 0

    @pytest.mark.asyncio
    async def test_validate_converted_output_valid(
        self, conversion_options, sample_s1_product
    ):
        """Test validation of valid converted output."""
        converter = Sentinel1Converter(conversion_options)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a valid GeoTIFF
            output_path = Path(temp_dir) / "valid_output.tif"
            width, height = 100, 100
            transform = from_bounds(0, 0, 10, 10, width, height)
            data = np.random.randint(0, 255, (height, width), dtype=np.uint8)

            with rasterio.open(
                output_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype=data.dtype,
                crs="EPSG:4326",
                transform=transform,
                tiled=True,
                blockxsize=256,
                blockysize=256,
                compress="lzw",
            ) as dst:
                dst.write(data, 1)

            # Should pass validation
            is_valid = await converter.validate_converted_output(
                output_path, sample_s1_product
            )
            assert is_valid is True

    @pytest.mark.asyncio
    async def test_validate_converted_output_invalid(
        self, conversion_options, sample_s1_product
    ):
        """Test validation of invalid converted output."""
        converter = Sentinel1Converter(conversion_options)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Test with non-existent file
            non_existent_path = Path(temp_dir) / "does_not_exist.tif"

            with pytest.raises(CDSEValidationError):
                await converter.validate_converted_output(
                    non_existent_path, sample_s1_product
                )

    def test_extract_spatial_metadata(self, conversion_options):
        """Test spatial metadata extraction from GeoTIFF."""
        converter = Sentinel1Converter(conversion_options)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Create a test GeoTIFF
            geotiff_path = Path(temp_dir) / "test_spatial.tif"
            width, height = 200, 150
            transform = from_bounds(10, 20, 30, 40, width, height)
            data = np.random.randint(0, 255, (height, width), dtype=np.uint8)

            with rasterio.open(
                geotiff_path,
                "w",
                driver="GTiff",
                height=height,
                width=width,
                count=1,
                dtype=data.dtype,
                crs="EPSG:4326",
                transform=transform,
            ) as dst:
                dst.write(data, 1)

            metadata = converter._extract_spatial_metadata(geotiff_path)

            assert metadata["width"] == width
            assert metadata["height"] == height
            assert metadata["count"] == 1
            assert metadata["crs"] == "EPSG:4326"
            assert len(metadata["bounds"]) == 4

    @pytest.mark.asyncio
    async def test_cog_format_conversion(
        self, conversion_options, sample_s1_product, mock_safe_archive
    ):
        """Test conversion to COG format."""
        # Update options for COG format
        conversion_options.output_format = "COG"
        converter = Sentinel1Converter(conversion_options)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "output_cog.tif"

            with patch.object(
                converter, "_extract_safe_archive", return_value=mock_safe_archive
            ):
                result_path = await converter.convert_single(
                    sample_s1_product, mock_safe_archive, output_path
                )

            assert result_path.exists()

            # Verify COG characteristics
            with rasterio.open(result_path) as src:
                assert src.profile.get("tiled") is True
                assert src.profile.get("compress") is not None
                # Check for overviews (may not be present for small test images)

    @pytest.mark.asyncio
    async def test_metadata_json_generation(
        self, conversion_options, sample_s1_product, mock_safe_archive
    ):
        """Test JSON metadata generation."""
        converter = Sentinel1Converter(conversion_options)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "output_with_metadata.tif"

            with patch.object(
                converter, "_extract_safe_archive", return_value=mock_safe_archive
            ):
                result_path = await converter.convert_single(
                    sample_s1_product, mock_safe_archive, output_path
                )

            # Check for metadata JSON file
            metadata_path = result_path.with_suffix(".json")
            assert metadata_path.exists()

            # Verify metadata content
            with open(metadata_path) as f:
                metadata = json.load(f)

            assert "conversion_info" in metadata
            assert "product_info" in metadata
            assert "polarizations" in metadata
            assert "spatial_info" in metadata
            assert metadata["product_info"]["id"] == sample_s1_product.id

    @pytest.mark.asyncio
    async def test_error_handling_no_measurement_files(
        self, conversion_options, sample_s1_product
    ):
        """Test error handling when no measurement files are found."""
        converter = Sentinel1Converter(conversion_options)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Create SAFE directory without measurement files
            safe_dir = Path(temp_dir) / "empty.SAFE"
            safe_dir.mkdir()

            with open(safe_dir / "manifest.safe", "w") as f:
                f.write('<?xml version="1.0"?><root/>')

            # Create empty measurement directory
            (safe_dir / "measurement").mkdir()

            output_path = Path(temp_dir) / "output.tif"

            with patch.object(
                converter, "_extract_safe_archive", return_value=safe_dir
            ):
                with pytest.raises(CDSEError, match="No measurement files found"):
                    await converter.convert_single(
                        sample_s1_product, safe_dir, output_path
                    )
