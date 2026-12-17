"""Unit tests for OData response functionality."""

from unittest.mock import MagicMock

import pytest

from cdse_download.models.odata import ProductsResponse


class TestProductsResponse:
    """Test ProductsResponse functionality."""

    def test_products_response_properties(self):
        """Test ProductsResponse properties."""
        response = ProductsResponse(
            products=[MagicMock() for _ in range(5)],
            total_count=10,
            next_link="http://test.com/next",
        )

        assert response.product_count == 5
        assert response.has_products is True
        assert response.has_more is True
        assert response.total_count == 10

    def test_products_response_empty(self):
        """Test empty ProductsResponse."""
        response = ProductsResponse()

        assert response.product_count == 0
        assert response.has_products is False
        assert response.has_more is False
        assert response.total_count is None
