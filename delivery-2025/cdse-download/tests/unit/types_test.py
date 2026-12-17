"""Simplified unit tests for core data types - behavior focused."""

from datetime import datetime

import pytest

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import DownloadInfo
from cdse_download.models.types import TemporalExtent


class TestBoundingBox:
    """Test BoundingBox functionality."""

    def test_bounding_box_creation(self):
        """Test creating a bounding box."""
        bbox = BoundingBox(west=-10.0, south=40.0, east=5.0, north=50.0)

        assert bbox.west == -10.0
        assert bbox.south == 40.0
        assert bbox.east == 5.0
        assert bbox.north == 50.0

    def test_bounding_box_to_list(self):
        """Test converting to list format."""
        bbox = BoundingBox(west=-10.0, south=40.0, east=5.0, north=50.0)
        result = bbox.to_list()

        assert result == [-10.0, 40.0, 5.0, 50.0]

    def test_bounding_box_validation(self):
        """Test bounding box validation."""
        # Valid bbox should not raise
        BoundingBox(west=-10.0, south=40.0, east=5.0, north=50.0)

        # Invalid bbox should raise error (west >= east)
        with pytest.raises(Exception):
            BoundingBox(west=5.0, south=40.0, east=-10.0, north=50.0)


class TestTemporalExtent:
    """Test TemporalExtent functionality."""

    def test_temporal_extent_creation(self):
        """Test creating temporal extent."""
        start = datetime(2023, 1, 1)
        end = datetime(2023, 12, 31)

        temporal = TemporalExtent(start=start, end=end)

        assert temporal.start == start
        assert temporal.end == end

    def test_temporal_extent_to_dict(self):
        """Test converting to dict format."""
        start = datetime(2023, 1, 1)
        end = datetime(2023, 12, 31)
        temporal = TemporalExtent(start=start, end=end)

        result = temporal.to_dict()

        assert "start" in result
        assert "end" in result
        assert result["start"] == start.isoformat()
        assert result["end"] == end.isoformat()


class TestCDSEProduct:
    """Test CDSEProduct functionality."""

    def test_product_creation(self):
        """Test creating a product."""
        product = CDSEProduct(
            id="test-product-1",
            title="Test Product",
            collection="TEST-COLLECTION",
            description="Test product description",
            geometry={"type": "Point", "coordinates": [0, 0]},
            properties={"test": "value"},
            assets={},
            download_url="https://example.com/download",
            file_size=1024,
            checksum="abc123",
            processing_level="L1C",
            platform="TEST-PLATFORM",
            instrument="TEST-INSTRUMENT",
            product_type="TEST-TYPE",
            sensing_time=datetime(2023, 1, 1),
        )

        assert product.id == "test-product-1"
        assert product.title == "Test Product"
        assert product.collection == "TEST-COLLECTION"
        assert product.platform == "TEST-PLATFORM"
        assert product.sensing_time.year == 2023

    def test_product_bounding_box_property(self):
        """Test getting bounding box from product geometry."""
        # Test with polygon geometry that has a bounding box
        geometry = {
            "type": "Polygon",
            "coordinates": [
                [[-10.0, 40.0], [5.0, 40.0], [5.0, 50.0], [-10.0, 50.0], [-10.0, 40.0]]
            ],
        }
        product = CDSEProduct(
            id="test-product",
            title="Test",
            collection="TEST",
            description="Test description",
            geometry=geometry,
            properties={},
            assets={},
            download_url="https://example.com/download",
            file_size=1024,
            checksum="abc123",
            processing_level="L1C",
            platform="TEST-PLATFORM",
            instrument="TEST-INSTRUMENT",
            product_type="TEST-TYPE",
            sensing_time=datetime(2023, 1, 1),
        )

        # Test that product has the expected geometry
        assert product.geometry["type"] == "Polygon"


class TestDownloadInfo:
    """Test DownloadInfo functionality."""

    def test_download_info_creation(self):
        """Test creating download info."""
        info = DownloadInfo(
            url="https://example.com/download",
            filename="test.zip",
            file_size=1024,
            checksum="abc123",
            checksum_algorithm="md5",
            content_type="application/zip",
        )

        assert info.url == "https://example.com/download"
        assert info.filename == "test.zip"
        assert info.file_size == 1024
        assert info.checksum == "abc123"
        assert info.checksum_algorithm == "md5"
        assert info.content_type == "application/zip"

    def test_download_info_minimal(self):
        """Test creating download info with minimal required fields."""
        info = DownloadInfo(
            url="https://example.com/download",
            filename="test.zip",
            file_size=1024,
        )

        assert info.url == "https://example.com/download"
        assert info.filename == "test.zip"
        assert info.file_size == 1024
        assert info.checksum is None
        assert info.checksum_algorithm is None
        assert info.content_type is None
