"""Test error handling in GLOBAL-MOSAICS collection handlers."""

from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest

from cdse_download.collections.global_mosaics import GlobalMosaicsHandler
from cdse_download.models.stac import STACItemCollection


class TestGlobalMosaicsErrorHandling:
    """Test error handling in GLOBAL-MOSAICS collection handlers."""

    @pytest.mark.asyncio
    async def test_authentication_error_handling(self):
        """Test handling of authentication errors in GLOBAL-MOSAICS handler."""
        from cdse_download.exceptions import CDSEAuthenticationError

        handler = GlobalMosaicsHandler()

        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSEAuthenticationError("Auth failed"),
            ),
            pytest.raises(CDSEAuthenticationError),
        ):
            await handler.search_products(product_types=["S2_CLOUDLESS"])

    @pytest.mark.asyncio
    async def test_network_error_handling(self):
        """Test handling of network errors in GLOBAL-MOSAICS handler."""
        from cdse_download.exceptions import CDSESTACError

        handler = GlobalMosaicsHandler()

        with (
            patch.object(
                handler.stac_client,
                "search_items",
                side_effect=CDSESTACError("Network error"),
            ),
            pytest.raises(CDSESTACError),
        ):
            await handler.search_products(product_types=["S1_BACKSCATTER"])

    @pytest.mark.asyncio
    async def test_empty_search_results_handling(self):
        """Test handling of empty search results in GLOBAL-MOSAICS handler."""
        handler = GlobalMosaicsHandler()

        with patch.object(
            handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = STACItemCollection(
                type="FeatureCollection", features=[], links=[], context={}
            )

            products = await handler.search_products(product_types=["S2_CLOUDLESS"])

            assert products == []
            mock_search.assert_called_once()
