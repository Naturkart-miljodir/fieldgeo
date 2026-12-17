"""Test error handling in CLMS collection handlers."""

from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest

from cdse_download.collections.clms import CLMSHandler
from cdse_download.models.stac import STACItemCollection


class TestCLMSErrorHandling:
    """Test error handling in CLMS collection handlers."""

    @pytest.mark.asyncio
    async def test_authentication_error_handling(self):
        """Test handling of authentication errors in CLMS handler."""
        from cdse_download.exceptions import CDSEAuthenticationError

        # Create handler with invalid auth
        handler = CLMSHandler()

        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSEAuthenticationError("Auth failed"),
            ),
            pytest.raises(CDSEAuthenticationError),
        ):
            await handler.search_products(product_types=["LC_GLOBAL"])

    @pytest.mark.asyncio
    async def test_network_error_handling(self):
        """Test handling of network errors in CLMS handler."""
        from cdse_download.exceptions import CDSESTACError

        handler = CLMSHandler()

        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSESTACError("Network error"),
            ),
            pytest.raises(CDSESTACError),
        ):
            await handler.search_products(product_types=["NDVI_GLOBAL"])

    @pytest.mark.asyncio
    async def test_service_unavailable_handling(self):
        """Test handling of service unavailable errors in CLMS handler."""
        from cdse_download.exceptions import CDSEServiceUnavailableError

        handler = CLMSHandler()

        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSEServiceUnavailableError("Service down"),
            ),
            pytest.raises(CDSEServiceUnavailableError),
        ):
            await handler.search_products(product_types=["LAI_GLOBAL"])

    @pytest.mark.asyncio
    async def test_invalid_product_type_handling(self):
        """Test handling of invalid product types in CLMS handler."""
        handler = CLMSHandler()

        # Test that invalid product types raise ValueError
        with pytest.raises(ValueError, match="Invalid product types"):
            await handler.search_products(product_types=["INVALID_TYPE"])

    @pytest.mark.asyncio
    async def test_empty_search_results_handling(self):
        """Test handling of empty search results in CLMS handler."""
        handler = CLMSHandler()

        with patch.object(
            handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = STACItemCollection(
                type="FeatureCollection", features=[], links=[], context={}
            )

            products = await handler.search_products(product_types=["LC_GLOBAL"])

            assert products == []
            mock_search.assert_called_once()
