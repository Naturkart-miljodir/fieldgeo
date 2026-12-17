"""Integration tests for GLOBAL-MOSAICS OData API usage."""

from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct

from tests.integration.common.global_mosaics_fixtures import (
    global_mosaics_odata_handler,
)


class TestGlobalMosaicsODataIntegration:
    """Integration tests for GLOBAL-MOSAICS OData API usage."""

    @pytest.mark.asyncio
    async def test_odata_search_integration(self, global_mosaics_odata_handler):
        """Test OData API search integration for GLOBAL-MOSAICS products."""
        # Mock OData response for GLOBAL-MOSAICS
        mock_global_mosaics_product = CDSEProduct(
            id="Sentinel-2_mosaic_2023_Q3_global_v1.0",
            collection="sentinel-2-global-mosaics",
            title="Sentinel-2 Q3 2023 Global Cloudless Mosaic",
            description="Quarterly cloudless optical mosaic from Sentinel-2",
            geometry={
                "type": "Polygon",
                "coordinates": [
                    [[-180, -90], [180, -90], [180, 90], [-180, 90], [-180, -90]]
                ],
            },
            properties={},
            assets={},
            download_url="https://catalogue.dataspace.copernicus.eu/download/Sentinel-2_mosaic_2023_Q3_global_v1.0.tif",
            file_size=15678901234,
            checksum="mosaics123def456",
            processing_level="LEVEL3",
            platform="SENTINEL-2",
            instrument="MSI",
            product_type="S2_CLOUDLESS",
            sensing_time=datetime(2023, 9, 15),
        )

        mock_response = Mock()
        mock_response.products = [mock_global_mosaics_product]

        with patch.object(
            global_mosaics_odata_handler.odata_client,
            "search_products",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = mock_response

            bbox = BoundingBox(west=-10.0, south=40.0, east=10.0, north=60.0)
            products = await global_mosaics_odata_handler.search_products(
                bbox=bbox,
                product_types=["S2_CLOUDLESS"],
                temporal_frequencies=["quarterly"],
            )

            # Verify OData query was called
            mock_search.assert_called_once()

            assert len(products) == 1
            assert products[0].collection == "sentinel-2-global-mosaics"
            assert products[0].product_type == "S2_CLOUDLESS"

    @pytest.mark.asyncio
    async def test_odata_build_filters(self, global_mosaics_odata_handler):
        """Test OData filter building for GLOBAL-MOSAICS-specific parameters."""
        filters = global_mosaics_odata_handler._build_odata_filters(
            product_types=["S1_BACKSCATTER", "S2_CLOUDLESS"],
            processing_levels=["LEVEL3"],
            platforms=["SENTINEL-1", "SENTINEL-2"],
            instruments=["C-SAR", "MSI"],
            temporal_frequencies=["monthly", "quarterly"],
            mosaic_types=["iw", "cloudless"],
            bands=["VV", "B02"],
            resolutions=["10m", "20m"],
            coordinate_systems=["EPSG:4326"],
            data_formats=["COG"],
        )

        # Verify all filter components are present
        filter_str = " and ".join(filters)

        # Product types
        assert (
            "(ProductType eq 'S1_BACKSCATTER' or ProductType eq 'S2_CLOUDLESS')"
            in filter_str
        )

        # Processing levels
        assert "(ProcessingLevel eq 'LEVEL3')" in filter_str

        # Platforms
        assert (
            "(contains(Name,'SENTINEL-1') or contains(Name,'SENTINEL-2'))" in filter_str
        )

        # Instruments
        assert "(Instrument eq 'C-SAR' or Instrument eq 'MSI')" in filter_str

        # Temporal frequencies
        assert "(contains(Name,'monthly') or contains(Name,'quarterly'))" in filter_str

        # Mosaic types
        assert "(contains(Name,'iw') or contains(Name,'cloudless'))" in filter_str

        # Bands
        assert "(contains(Name,'VV') or contains(Name,'B02'))" in filter_str

        # Resolutions
        assert "(contains(Name,'10m') or contains(Name,'20m'))" in filter_str

        # Coordinate systems
        assert "(contains(Name,'EPSG:4326'))" in filter_str

        # Data formats
        assert "(contains(Name,'COG'))" in filter_str
