"""Test error handling in S2GLC collection handlers."""

import pytest

from cdse_download.collections.s2glc import S2GLCHandler

from tests.integration.common.error_helpers import ErrorTestMixin


class TestS2GLCErrorHandling(ErrorTestMixin):
    """Test error handling in S2GLC collection handlers."""

    @pytest.fixture
    def handler(self):
        """Create S2GLC handler for testing."""
        return S2GLCHandler()

    @pytest.mark.asyncio
    async def test_search_validation_errors(self):
        """Test search validation errors for invalid parameters."""
        handler = S2GLCHandler()

        # Test invalid geographic scope
        with pytest.raises(ValueError, match="Invalid geographic scope"):
            await handler.search_by_geographic_scope("invalid_scope")

        # Test invalid temporal period
        with pytest.raises(ValueError, match="Invalid temporal period"):
            await handler.search_by_temporal_period("invalid_period")

        # Test invalid land cover classes
        with pytest.raises(ValueError, match="Invalid land cover classes"):
            await handler.search_by_land_cover_classes(["14", "15"])

    @pytest.mark.asyncio
    async def test_empty_search_results_handling(self):
        """Test handling of empty search results."""
        from unittest.mock import AsyncMock, patch
        from tests.integration.common.error_helpers import create_mock_empty_response

        handler = S2GLCHandler()

        with patch.object(
            handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = create_mock_empty_response()

            products = await handler.search_products(product_types=["S2GLC_LC"])

            assert products == []
            mock_search.assert_called_once()
