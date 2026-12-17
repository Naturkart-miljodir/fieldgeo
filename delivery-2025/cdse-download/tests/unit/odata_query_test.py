"""Unit tests for OData query functionality."""

import pytest

from cdse_download.models.odata import ODataFilter
from cdse_download.models.odata import ODataQuery


class TestODataQuery:
    """Test OData query functionality."""

    def test_empty_query(self):
        """Test empty query creation."""
        query = ODataQuery()
        assert query.filter is None
        assert query.select is None
        assert query.expand is None
        assert query.orderby is None
        assert query.top is None
        assert query.skip is None
        assert query.count is False
        assert query.custom_params == {}

    def test_query_with_filter(self):
        """Test query with filter."""
        filter_obj = ODataFilter().platform("SENTINEL-1")
        query = ODataQuery().with_filter(filter_obj)
        assert query.filter == filter_obj

    def test_query_with_select(self):
        """Test query with select fields."""
        query = ODataQuery().with_select("Id", "Name", "Platform")
        assert query.select == ["Id", "Name", "Platform"]

    def test_query_with_expand(self):
        """Test query with expand relations."""
        query = ODataQuery().with_expand("Attributes", "Assets")
        assert query.expand == ["Attributes", "Assets"]

    def test_query_with_orderby(self):
        """Test query with order by."""
        query = ODataQuery().with_orderby("OriginDate desc", "Name asc")
        assert query.orderby == ["OriginDate desc", "Name asc"]

    def test_query_with_pagination(self):
        """Test query with pagination."""
        query = ODataQuery().with_top(100).with_skip(50)
        assert query.top == 100
        assert query.skip == 50

    def test_query_with_count(self):
        """Test query with count."""
        query = ODataQuery().with_count(True)
        assert query.count is True

    def test_query_with_custom_params(self):
        """Test query with custom parameters."""
        query = ODataQuery().with_custom_param("customParam", "value")
        assert query.custom_params == {"customParam": "value"}

    def test_query_chaining(self):
        """Test method chaining."""
        filter_obj = ODataFilter().platform("SENTINEL-1")
        query = (
            ODataQuery()
            .with_filter(filter_obj)
            .with_select("Id", "Name")
            .with_top(10)
            .with_count(True)
        )

        assert query.filter == filter_obj
        assert query.select == ["Id", "Name"]
        assert query.top == 10
        assert query.count is True
