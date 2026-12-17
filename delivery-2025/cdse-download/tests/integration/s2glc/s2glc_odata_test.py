"""Integration tests for S2GLC OData API usage."""

from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest

from cdse_download.collections.s2glc import S2GLCHandler
from cdse_download.models.types import BoundingBox

from tests.integration.common.mock_factories import (
    create_mock_s2glc_product,
    create_mock_response,
)


class TestS2GLCODataIntegration:
    """Integration tests for S2GLC OData API usage."""

    @pytest.fixture
    def s2glc_odata_handler(self):
        """Create S2GLC handler using OData API."""
        return S2GLCHandler(use_stac=False)

    @pytest.mark.asyncio
    async def test_odata_search_integration(self, s2glc_odata_handler):
        """Test OData API search integration for S2GLC products."""
        mock_s2glc_product = create_mock_s2glc_product(
            product_id="S2GLC_LC_EUROPE_10m_2017_v1.0.0",
            collection="S2GLC",
            product_type="S2GLC_LC",
            download_url="https://catalogue.dataspace.copernicus.eu/download/S2GLC_LC_EUROPE_10m_2017_v1.0.0.tif",
            file_size=2345678901,
            checksum="s2glc123def456",
            sensing_time=datetime(2017, 7, 1),
        )

        mock_response = create_mock_response([mock_s2glc_product])

        with patch.object(
            s2glc_odata_handler.odata_client,
            "search_products",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = mock_response

            bbox = BoundingBox(west=0.0, south=50.0, east=10.0, north=60.0)
            products = await s2glc_odata_handler.search_products(
                bbox=bbox,
                product_types=["S2GLC_LC"],
                geographic_scopes=["europe"],
                temporal_periods=["2017"],
            )

            # Verify OData query was called
            mock_search.assert_called_once()

            assert len(products) == 1
            assert products[0].collection == "S2GLC"
            assert products[0].product_type == "S2GLC_LC"

    @pytest.mark.asyncio
    async def test_odata_build_filters(self, s2glc_odata_handler):
        """Test OData filter building for S2GLC-specific parameters."""
        filters = s2glc_odata_handler._build_odata_filters(
            product_types=["S2GLC_LC", "LAND_COVER"],
            processing_levels=["LEVEL3"],
            platforms=["SENTINEL-2"],
            instruments=["MSI"],
            geographic_scopes=["europe", "poland"],
            temporal_periods=["2017", "2019-2021"],
            land_cover_classes=["1", "4", "8"],
            resolutions=["10m"],
            coordinate_systems=["EPSG:3035"],
            data_formats=["GeoTIFF"],
        )

        # Verify all filter components are present
        filter_str = " and ".join(filters)

        # Product types
        assert (
            "(ProductType eq 'S2GLC_LC' or ProductType eq 'LAND_COVER')" in filter_str
        )

        # Processing levels
        assert "(ProcessingLevel eq 'LEVEL3')" in filter_str

        # Platforms
        assert "(contains(Name,'SENTINEL-2'))" in filter_str

        # Instruments
        assert "(Instrument eq 'MSI')" in filter_str

        # Geographic scopes
        assert "(contains(Name,'europe') or contains(Name,'poland'))" in filter_str

        # Temporal periods
        assert "(contains(Name,'2017') or contains(Name,'2019-2021'))" in filter_str

        # Land cover classes
        assert (
            "(contains(Name,'class_1') or contains(Name,'class_4') or contains(Name,'class_8'))"
            in filter_str
        )

        # Resolutions
        assert "(contains(Name,'10m'))" in filter_str

        # Coordinate systems
        assert "(contains(Name,'EPSG:3035'))" in filter_str

        # Data formats
        assert "(contains(Name,'GeoTIFF'))" in filter_str
