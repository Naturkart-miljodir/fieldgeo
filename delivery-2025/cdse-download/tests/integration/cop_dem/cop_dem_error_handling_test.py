"""Test error handling in COP-DEM collection handlers."""

import pytest

from cdse_download.collections.cop_dem import COPDEMHandler

from tests.integration.common.cop_dem_fixtures import cop_dem_handler
from tests.integration.common.error_helpers import ErrorTestMixin


class TestCOPDEMErrorHandling(ErrorTestMixin):
    """Test error handling in COP-DEM collection handlers."""

    @pytest.fixture
    def handler(self, cop_dem_handler):
        """Create COP-DEM handler for testing."""
        return cop_dem_handler

    @pytest.mark.asyncio
    async def test_search_validation_errors(self):
        """Test search validation errors for invalid parameters."""
        handler = COPDEMHandler()

        # Test invalid grid IDs
        with pytest.raises(ValueError, match="Invalid grid IDs"):
            handler.search_by_grid_ids(["INVALID_GRID", "N60E010"])

        # Test invalid coordinates
        with pytest.raises(ValueError, match="Invalid latitude"):
            handler.search_by_coordinates(
                latitude=95.0,  # Invalid latitude
                longitude=10.0,
            )

        with pytest.raises(ValueError, match="Invalid longitude"):
            handler.search_by_coordinates(
                latitude=60.0,
                longitude=185.0,  # Invalid longitude
            )

    @pytest.mark.asyncio
    async def test_validation_methods(self):
        """Test COP-DEM validation methods."""
        handler = COPDEMHandler()

        # Test resolution validation
        assert handler.validate_resolution("10m") is True
        assert handler.validate_resolution("30m") is True
        assert handler.validate_resolution("90m") is True
        assert handler.validate_resolution("60m") is False
        assert handler.validate_resolution("invalid") is False

        # Test coverage validation
        assert handler.validate_coverage("europe") is True
        assert handler.validate_coverage("global") is True
        assert handler.validate_coverage("local") is False
        assert handler.validate_coverage("invalid") is False

        # Test format validation
        assert handler.validate_format("dged") is True
        assert handler.validate_format("dted") is True
        assert handler.validate_format("insp") is True
        assert handler.validate_format("geotiff") is False
        assert handler.validate_format("invalid") is False

        # Test grid ID validation
        assert handler.validate_grid_id("N60E010") is True
        assert handler.validate_grid_id("S45W123") is True
        assert handler.validate_grid_id("N00E000") is True
        assert handler.validate_grid_id("N90E180") is True
        assert handler.validate_grid_id("N91E180") is False  # Invalid lat
        assert handler.validate_grid_id("N60E181") is False  # Invalid lon
        assert handler.validate_grid_id("X60E010") is False  # Invalid format
        assert handler.validate_grid_id("N60X010") is False  # Invalid format
        assert handler.validate_grid_id("invalid") is False

    @pytest.mark.asyncio
    async def test_empty_search_results_handling(self):
        """Test handling of empty search results."""
        from unittest.mock import AsyncMock, patch
        from tests.integration.common.error_helpers import create_mock_empty_response

        handler = COPDEMHandler()

        with patch.object(
            handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = create_mock_empty_response()

            products = await handler.search_products(product_types=["EEA_10_DGED"])

            assert products == []
            mock_search.assert_called_once()
