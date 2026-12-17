"""Unit tests for OData filter functionality."""

from datetime import datetime

import pytest

from cdse_download.models.odata import ODataFilter
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import TemporalExtent


class TestODataFilter:
    """Test OData filter functionality."""

    def test_empty_filter(self):
        """Test empty filter creation."""
        filter_obj = ODataFilter()
        assert str(filter_obj) == ""
        assert not filter_obj

    def test_equality_filter(self):
        """Test equality filter."""
        filter_obj = ODataFilter().eq("Platform", "SENTINEL-1")
        assert str(filter_obj) == "Platform eq 'SENTINEL-1'"
        assert filter_obj

    def test_not_equal_filter(self):
        """Test not equal filter."""
        filter_obj = ODataFilter().ne("Online", False)
        assert str(filter_obj) == "Online ne false"

    def test_comparison_filters(self):
        """Test comparison filters."""
        filter_obj = ODataFilter()

        # Greater than
        filter_obj = ODataFilter().gt("ContentLength", 1000)
        assert str(filter_obj) == "ContentLength gt 1000"

        # Greater than or equal
        filter_obj = ODataFilter().ge("ContentLength", 1000)
        assert str(filter_obj) == "ContentLength ge 1000"

        # Less than
        filter_obj = ODataFilter().lt("ContentLength", 1000)
        assert str(filter_obj) == "ContentLength lt 1000"

        # Less than or equal
        filter_obj = ODataFilter().le("ContentLength", 1000)
        assert str(filter_obj) == "ContentLength le 1000"

    def test_string_filters(self):
        """Test string-based filters."""
        filter_obj = ODataFilter()

        # Contains
        filter_obj = ODataFilter().contains("Name", "L1C")
        assert str(filter_obj) == "contains(Name, 'L1C')"

        # Starts with
        filter_obj = ODataFilter().startswith("Name", "S2A")
        assert str(filter_obj) == "startswith(Name, 'S2A')"

        # Ends with
        filter_obj = ODataFilter().endswith("Name", ".zip")
        assert str(filter_obj) == "endswith(Name, '.zip')"

    def test_date_range_filter(self):
        """Test date range filter."""
        start = datetime(2023, 1, 1, 0, 0, 0)
        end = datetime(2023, 12, 31, 23, 59, 59)

        filter_obj = ODataFilter().date_range("OriginDate", start, end)
        expected = "(OriginDate ge 2023-01-01T00:00:00.000000Z and OriginDate le 2023-12-31T23:59:59.000000Z)"
        assert str(filter_obj) == expected

    def test_spatial_filter(self):
        """Test spatial intersects filter."""
        geometry = "POLYGON((0 0, 1 0, 1 1, 0 1, 0 0))"
        filter_obj = ODataFilter().intersects("Footprint", geometry)
        assert str(filter_obj) == f"geo.intersects(Footprint, geography'{geometry}')"

    def test_collection_filter(self):
        """Test collection filter."""
        filter_obj = ODataFilter().collection("SENTINEL-2")
        assert str(filter_obj) == "Collection eq 'SENTINEL-2'"

    def test_platform_filter(self):
        """Test platform filter."""
        filter_obj = ODataFilter().platform("SENTINEL-1")
        assert str(filter_obj) == "Platform eq 'SENTINEL-1'"

    def test_instrument_filter(self):
        """Test instrument filter."""
        filter_obj = ODataFilter().instrument("SAR")
        assert str(filter_obj) == "Instrument eq 'SAR'"

    def test_product_type_filter(self):
        """Test product type filter."""
        filter_obj = ODataFilter().product_type("GRD")
        assert str(filter_obj) == "ProductType eq 'GRD'"

    def test_processing_level_filter(self):
        """Test processing level filter."""
        filter_obj = ODataFilter().processing_level("L1")
        assert str(filter_obj) == "ProcessingLevel eq 'L1'"

    def test_online_filter(self):
        """Test online status filter."""
        filter_obj = ODataFilter().online(True)
        assert str(filter_obj) == "Online eq true"

        filter_obj = ODataFilter().online(False)
        assert str(filter_obj) == "Online eq false"

    def test_bbox_filter(self):
        """Test bounding box filter."""
        bbox = BoundingBox(west=0.0, south=0.0, east=1.0, north=1.0)
        filter_obj = ODataFilter().bbox(bbox)
        expected = "geo.intersects(Footprint, geography'POLYGON((0.0 0.0, 1.0 0.0, 1.0 1.0, 0.0 1.0, 0.0 0.0))')"
        assert str(filter_obj) == expected

    def test_temporal_filter(self):
        """Test temporal extent filter."""
        start = datetime(2023, 1, 1)
        end = datetime(2023, 12, 31)
        temporal_extent = TemporalExtent(start=start, end=end)

        filter_obj = ODataFilter().temporal(temporal_extent)
        expected = "(OriginDate ge 2023-01-01T00:00:00.000000Z and OriginDate le 2023-12-31T00:00:00.000000Z)"
        assert str(filter_obj) == expected

    def test_and_combination(self):
        """Test AND combination of filters."""
        filter1 = ODataFilter().platform("SENTINEL-1")
        filter2 = ODataFilter().product_type("GRD")

        combined = filter1.and_(filter2)
        assert str(combined) == "(Platform eq 'SENTINEL-1') and (ProductType eq 'GRD')"

    def test_or_combination(self):
        """Test OR combination of filters."""
        filter1 = ODataFilter().platform("SENTINEL-1")
        filter2 = ODataFilter().platform("SENTINEL-2")

        combined = filter1.or_(filter2)
        assert (
            str(combined) == "(Platform eq 'SENTINEL-1') or (Platform eq 'SENTINEL-2')"
        )

    def test_not_negation(self):
        """Test NOT negation of filter."""
        filter_obj = ODataFilter().platform("SENTINEL-1")
        negated = filter_obj.not_()
        assert str(negated) == "not (Platform eq 'SENTINEL-1')"

    def test_chained_filters(self):
        """Test chaining multiple filters."""
        filter_obj = (
            ODataFilter()
            .platform("SENTINEL-2")
            .instrument("MSI")
            .product_type("L1C")
            .online(True)
        )
        expected = "Platform eq 'SENTINEL-2' and Instrument eq 'MSI' and ProductType eq 'L1C' and Online eq true"
        assert str(filter_obj) == expected

    def test_string_escaping(self):
        """Test string escaping in filters."""
        filter_obj = ODataFilter().eq("Name", "test's value")
        assert str(filter_obj) == "Name eq 'test''s value'"

    def test_value_formatting(self):
        """Test value formatting for different types."""
        filter_obj = ODataFilter()

        # String
        assert filter_obj._format_value("test") == "'test'"

        # Boolean
        assert filter_obj._format_value(True) == "true"
        assert filter_obj._format_value(False) == "false"

        # Number
        assert filter_obj._format_value(123) == "123"
        assert filter_obj._format_value(123.45) == "123.45"

        # None
        assert filter_obj._format_value(None) == "null"

        # DateTime
        dt = datetime(2023, 1, 1, 12, 0, 0)
        assert filter_obj._format_value(dt) == "2023-01-01T12:00:00.000000Z"
