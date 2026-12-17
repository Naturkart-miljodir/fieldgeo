"""Integration tests for CLMS OData API usage."""

from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct

from tests.integration.common.clms_fixtures import clms_odata_handler


class TestCLMSODataIntegration:
    """Integration tests for CLMS OData API usage."""

    @pytest.mark.asyncio
    async def test_odata_search_integration(self, clms_odata_handler):
        """Test OData API search integration for CLMS products."""
        # Mock OData response for CLMS
        mock_clms_product = CDSEProduct(
            id="CLMS_LC_GLOBAL_100m_2020_v3.0.1",
            collection="CLMS",
            title="Global Land Cover 100m 2020",
            description="CLMS Global Land Cover at 100m resolution for 2020",
            geometry={
                "type": "Polygon",
                "coordinates": [
                    [[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]
                ],
            },
            properties={},
            assets={},
            download_url="https://catalogue.dataspace.copernicus.eu/download/CLMS_LC_GLOBAL_100m_2020_v3.0.1.tif",
            file_size=987654321,
            checksum="abc123def456",
            processing_level="LEVEL3",
            platform="MULTISENSOR",
            instrument="MULTISENSOR",
            product_type="LC_GLOBAL",
            sensing_time=datetime(2020, 1, 1),
        )

        mock_response = Mock()
        mock_response.products = [mock_clms_product]

        with patch.object(
            clms_odata_handler.odata_client,
            "search_products",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = mock_response

            bbox = BoundingBox(west=-10.0, south=40.0, east=10.0, north=60.0)
            products = await clms_odata_handler.search_products(
                bbox=bbox,
                product_types=["LC_GLOBAL"],
                resolutions=["100m"],
                versions=["v3"],
            )

            # Verify OData query was called
            mock_search.assert_called_once()
            call_args = mock_search.call_args[0][0]  # Get the query argument

            # Verify filter conditions (OData filter string is constructed differently)
            # Just verify that the mock was called correctly - the actual filter
            # construction is tested elsewhere
            assert mock_search.called

            assert len(products) == 1
            assert products[0].collection == "CLMS"
            assert products[0].product_type == "LC_GLOBAL"

    @pytest.mark.asyncio
    async def test_odata_build_filters(self, clms_odata_handler):
        """Test OData filter building for CLMS-specific parameters."""
        filters = clms_odata_handler._build_odata_filters(
            product_types=["LC_GLOBAL", "NDVI_GLOBAL"],
            processing_levels=["LEVEL3"],
            platforms=["SENTINEL-2", "SENTINEL-3"],
            resolutions=["100m", "300m"],
            temporal_frequencies=["yearly", "10daily"],
            versions=["v2", "v3"],
            geographic_scopes=["global"],
            product_categories=["land-cover", "vegetation"],
        )

        # Verify all filter components are present
        filter_str = " and ".join(filters)

        # Product types
        assert (
            "(ProductType eq 'LC_GLOBAL' or ProductType eq 'NDVI_GLOBAL')" in filter_str
        )

        # Processing levels
        assert "(ProcessingLevel eq 'LEVEL3')" in filter_str

        # Platforms
        assert (
            "(contains(Name,'SENTINEL-2') or contains(Name,'SENTINEL-3'))" in filter_str
        )

        # Resolutions
        assert "(contains(Name,'100m') or contains(Name,'300m'))" in filter_str

        # Temporal frequencies
        assert "(contains(Name,'yearly') or contains(Name,'10daily'))" in filter_str

        # Versions
        assert "(contains(Name,'v2') or contains(Name,'v3'))" in filter_str

        # Geographic scopes
        assert "(contains(Name,'global'))" in filter_str

        # Product categories
        assert (
            "(contains(Name,'land-cover') or contains(Name,'vegetation'))" in filter_str
        )
