"""Unit tests for OData convenience functions."""

from datetime import datetime

import pytest

from cdse_download.models.odata import ODataFilter
from cdse_download.models.odata import create_basic_query
from cdse_download.models.odata import create_paged_query
from cdse_download.models.odata import create_sentinel_filter
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class TestODataConvenienceFunctions:
    """Test OData convenience functions."""

    def test_create_sentinel_filter(self):
        """Test create_sentinel_filter function."""
        start = datetime(2023, 1, 1)
        end = datetime(2023, 12, 31)
        temporal_extent = TemporalExtent(start=start, end=end)
        bbox = BoundingBox(west=0.0, south=0.0, east=1.0, north=1.0)

        filter_obj = create_sentinel_filter(
            platform="SENTINEL-2",
            instrument="MSI",
            product_type="L1C",
            processing_level="L1",
            temporal_extent=temporal_extent,
            bbox=bbox,
            online=True,
        )

        expected_parts = [
            "Platform eq 'SENTINEL-2'",
            "Instrument eq 'MSI'",
            "ProductType eq 'L1C'",
            "ProcessingLevel eq 'L1'",
            "OriginDate ge 2023-01-01T00:00:00.000000Z",
            "OriginDate le 2023-12-31T00:00:00.000000Z",
            "geo.intersects(Footprint, geography'POLYGON((0.0 0.0, 1.0 0.0, 1.0 1.0, 0.0 1.0, 0.0 0.0))')",
            "Online eq true",
        ]

        filter_str = str(filter_obj)
        for part in expected_parts:
            assert part in filter_str

    def test_create_basic_query(self):
        """Test create_basic_query function."""
        filter_obj = ODataFilter().platform("SENTINEL-1")
        query = create_basic_query(
            filter_obj=filter_obj,
            top=10,
            skip=5,
            order_by="OriginDate desc",
            include_count=True,
        )

        assert query.filter == filter_obj
        assert query.top == 10
        assert query.skip == 5
        assert query.orderby == ["OriginDate desc"]
        assert query.count is True

    def test_create_paged_query(self):
        """Test create_paged_query function."""
        filter_obj = ODataFilter().platform("SENTINEL-1")
        query = create_paged_query(
            filter_obj=filter_obj,
            page_size=20,
            page_number=3,
            order_by="Name asc",
        )

        assert query.filter == filter_obj
        assert query.top == 20
        assert query.skip == 40  # (3-1) * 20
        assert query.orderby == ["Name asc"]
