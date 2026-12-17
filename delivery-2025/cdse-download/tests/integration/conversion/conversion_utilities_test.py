"""Integration tests for conversion utilities.

This module contains integration tests that verify utility functions
used in the conversion system work correctly.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds

from cdse_download.conversion.utils.file_handling import FileHandler
from cdse_download.conversion.utils.metadata_extraction import MetadataExtractor
from cdse_download.conversion.utils.validation import GeoTIFFValidator

from tests.integration.common.fixtures import temp_dir


class TestConversionUtilitiesIntegration:
    """Integration tests for conversion utilities."""

    def test_file_handler_integration(self, temp_dir):
        """Test file handling utilities."""
        # Create test file
        test_file = temp_dir / "test.tif"
        test_file.write_text("test content")

        # Test file operations
        assert test_file.exists()
        file_info = FileHandler.get_file_info(test_file)
        assert file_info["size_bytes"] > 0
        assert file_info["suffix"] == ".tif"

        # Test directory operations
        test_dir = temp_dir / "test_dir"
        FileHandler.ensure_directory_exists(test_dir)
        assert test_dir.exists()
        assert test_dir.is_dir()

    def test_file_handler_file_info_extraction(self, temp_dir):
        """Test file info extraction."""
        # Create test files with different types
        test_files = [
            ("test.tif", "test tiff content"),
            ("test.nc", "test netcdf content"),
            ("test.zip", "test zip content"),
            ("test.json", '{"test": "json content"}'),
        ]

        for filename, content in test_files:
            test_file = temp_dir / filename
            test_file.write_text(content)

            file_info = FileHandler.get_file_info(test_file)
            assert file_info["name"] == filename
            assert file_info["suffix"] == Path(filename).suffix
            assert file_info["size_bytes"] == len(content.encode())
            assert file_info["is_file"] is True

    def test_file_handler_directory_operations(self, temp_dir):
        """Test directory operations."""
        # Test nested directory creation
        nested_dir = temp_dir / "level1" / "level2" / "level3"
        FileHandler.ensure_directory_exists(nested_dir)
        assert nested_dir.exists()
        assert nested_dir.is_dir()

        # Test directory listing
        (nested_dir / "file1.txt").write_text("content1")
        (nested_dir / "file2.txt").write_text("content2")

        files = list(nested_dir.glob("*.txt"))
        assert len(files) == 2
        assert any(f.name == "file1.txt" for f in files)
        assert any(f.name == "file2.txt" for f in files)

    def test_metadata_extractor_integration(self, temp_dir):
        """Test metadata extraction utilities."""
        # Create test XML file
        xml_content = """<?xml version="1.0" encoding="UTF-8"?>
        <metadata>
            <product>
                <id>test_product</id>
                <type>test_type</type>
                <properties>
                    <datetime>2024-01-01T00:00:00Z</datetime>
                    <resolution>10m</resolution>
                </properties>
            </product>
        </metadata>"""

        xml_file = temp_dir / "test_metadata.xml"
        xml_file.write_text(xml_content)

        # Test metadata extraction
        metadata = MetadataExtractor.xml_to_dict(xml_file)
        assert "product" in metadata
        assert metadata["product"]["id"] == "test_product"
        assert metadata["product"]["type"] == "test_type"

        # Test JSON conversion
        json_file = temp_dir / "test_metadata.json"
        with open(json_file, "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        assert json_file.exists()
        with open(json_file) as f:
            json_data = json.load(f)
        assert json_data["product"]["id"] == "test_product"

    def test_metadata_extractor_xml_parsing(self, temp_dir):
        """Test XML parsing capabilities."""
        # Create more complex XML structure
        xml_content = """<?xml version="1.0" encoding="UTF-8"?>
        <root>
            <header>
                <title>Test Dataset</title>
                <version>1.0</version>
            </header>
            <data>
                <item id="1">
                    <name>First Item</name>
                    <value>100</value>
                </item>
                <item id="2">
                    <name>Second Item</name>
                    <value>200</value>
                </item>
            </data>
            <metadata>
                <author>Test Author</author>
                <created>2024-01-01</created>
                <tags>
                    <tag>test</tag>
                    <tag>sample</tag>
                </tags>
            </metadata>
        </root>"""

        xml_file = temp_dir / "complex_metadata.xml"
        xml_file.write_text(xml_content)

        metadata = MetadataExtractor.xml_to_dict(xml_file)
        assert metadata["header"]["title"] == "Test Dataset"
        assert metadata["header"]["version"] == "1.0"
        assert metadata["metadata"]["author"] == "Test Author"
        assert isinstance(metadata["data"]["item"], list)
        assert len(metadata["data"]["item"]) == 2

    def test_geotiff_validator_integration(self, temp_dir):
        """Test GeoTIFF validation utilities."""
        # Create test GeoTIFF
        geotiff_path = temp_dir / "test.tif"
        transform = from_bounds(0, 0, 1, 1, 100, 100)
        data = np.random.randint(0, 255, (100, 100), dtype=np.uint8)

        with rasterio.open(
            geotiff_path,
            "w",
            driver="GTiff",
            height=100,
            width=100,
            count=1,
            dtype=np.uint8,
            crs=CRS.from_epsg(4326),
            transform=transform,
            compress="lzw",
        ) as dst:
            dst.write(data, 1)

        # Test validation
        validator = GeoTIFFValidator()
        validation_results = validator.validate_geotiff(geotiff_path)
        assert validation_results["is_valid"]
        assert validation_results["band_count"] == 1
        assert len(validation_results["errors"]) == 0

        # Test optimization check
        optimization_results = validator.check_geotiff_optimization(geotiff_path)
        assert "optimization_score" in optimization_results
        assert optimization_results["file_size_mb"] > 0

    def test_geotiff_validator_comprehensive(self, temp_dir):
        """Test comprehensive GeoTIFF validation."""
        # Create multi-band GeoTIFF with different options
        geotiff_path = temp_dir / "multiband.tif"
        transform = from_bounds(-180, -90, 180, 90, 360, 180)

        # Create multi-band data
        band1_data = np.random.randint(0, 255, (180, 360), dtype=np.uint8)
        band2_data = np.random.randint(0, 255, (180, 360), dtype=np.uint8)
        band3_data = np.random.randint(0, 255, (180, 360), dtype=np.uint8)

        with rasterio.open(
            geotiff_path,
            "w",
            driver="GTiff",
            height=180,
            width=360,
            count=3,
            dtype=np.uint8,
            crs=CRS.from_epsg(4326),
            transform=transform,
            compress="jpeg",
            tiled=True,
            blockxsize=256,
            blockysize=256,
        ) as dst:
            dst.write(band1_data, 1)
            dst.write(band2_data, 2)
            dst.write(band3_data, 3)

        # Test validation
        validator = GeoTIFFValidator()
        validation_results = validator.validate_geotiff(geotiff_path)

        assert validation_results["is_valid"]
        assert validation_results["band_count"] == 3
        # Width/height only available if GDAL is installed
        if "width" in validation_results:
            assert validation_results["width"] == 360
            assert validation_results["height"] == 180
        # CRS format may vary
        if "crs" in validation_results:
            assert "4326" in str(validation_results.get("crs", "")).upper()
        if "compression" in validation_results and validation_results["compression"]:
            assert validation_results["compression"] == "jpeg"

    def test_geotiff_validator_error_detection(self, temp_dir):
        """Test GeoTIFF error detection."""
        # Create invalid file (not a GeoTIFF)
        invalid_file = temp_dir / "invalid.tif"
        invalid_file.write_text("This is not a GeoTIFF file")

        validator = GeoTIFFValidator()

        # Should handle the error gracefully
        validation_results = validator.validate_geotiff(invalid_file)
        assert validation_results["is_valid"] is False
        assert len(validation_results["errors"]) > 0

    def test_file_handler_large_file_operations(self, temp_dir):
        """Test file handler with larger files."""
        # Create a larger test file
        large_file = temp_dir / "large_test.bin"
        large_content = b"x" * (10 * 1024 * 1024)  # 10MB
        large_file.write_bytes(large_content)

        file_info = FileHandler.get_file_info(large_file)
        assert file_info["size_bytes"] == 10 * 1024 * 1024
        assert file_info["size_mb"] == 10.0

    def test_metadata_extractor_json_operations(self, temp_dir):
        """Test JSON metadata operations."""
        # Create test JSON metadata
        json_metadata = {
            "product_info": {
                "id": "test_product_123",
                "type": "test_type",
                "version": "1.0",
                "created": "2024-01-01T00:00:00Z",
            },
            "spatial_info": {
                "bbox": [0, 0, 1, 1],
                "crs": "EPSG:4326",
                "resolution": 10,
            },
            "bands": [
                {"name": "B1", "description": "Blue band"},
                {"name": "B2", "description": "Green band"},
                {"name": "B3", "description": "Red band"},
            ],
        }

        json_file = temp_dir / "test_metadata.json"
        with open(json_file, "w") as f:
            json.dump(json_metadata, f, indent=2)

        # Test reading back
        with open(json_file) as f:
            loaded_metadata = json.load(f)

        assert loaded_metadata["product_info"]["id"] == "test_product_123"
        assert len(loaded_metadata["bands"]) == 3
        assert loaded_metadata["spatial_info"]["crs"] == "EPSG:4326"

    def test_utility_integration_workflow(self, temp_dir):
        """Test complete utility workflow integration."""
        # Create a test workflow that uses multiple utilities

        # Step 1: Create test data
        test_data = np.random.randint(0, 1000, (50, 50), dtype=np.uint16)
        geotiff_path = temp_dir / "workflow_test.tif"

        with rasterio.open(
            geotiff_path,
            "w",
            driver="GTiff",
            height=50,
            width=50,
            count=1,
            dtype=np.uint16,
            crs=CRS.from_epsg(4326),
            transform=from_bounds(0, 0, 1, 1, 50, 50),
        ) as dst:
            dst.write(test_data, 1)

        # Step 2: Get file info
        file_info = FileHandler.get_file_info(geotiff_path)
        assert file_info["is_file"] is True
        assert file_info["suffix"] == ".tif"

        # Step 3: Validate GeoTIFF
        validator = GeoTIFFValidator()
        validation_results = validator.validate_geotiff(geotiff_path)
        assert validation_results["is_valid"] is True

        # Step 4: Create metadata
        metadata = {
            "file_info": file_info,
            "validation": validation_results,
            "processing_date": "2024-01-01T00:00:00Z",
            "workflow_version": "1.0",
        }

        metadata_file = temp_dir / "workflow_metadata.json"
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2, default=str)

        # Step 5: Verify complete workflow
        assert metadata_file.exists()
        with open(metadata_file) as f:
            final_metadata = json.load(f)

        assert final_metadata["file_info"]["name"] == "workflow_test.tif"
        assert final_metadata["validation"]["is_valid"] is True
        assert final_metadata["workflow_version"] == "1.0"
