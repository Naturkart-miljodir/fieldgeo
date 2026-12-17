"""Integration tests for GLOBAL-MOSAICS collection handlers.

This module contains integration tests that verify GLOBAL-MOSAICS handlers work correctly
with actual CDSE API endpoints (when available) or mock responses that simulate
real API behavior for Sentinel Global Mosaics data products.
"""

from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent

from tests.integration.common.global_mosaics_fixtures import global_mosaics_handler
from tests.integration.common.global_mosaics_fixtures import (
    mock_sentinel_1_monthly_stac_response,
)
from tests.integration.common.global_mosaics_fixtures import (
    mock_sentinel_2_quarterly_stac_response,
)


class TestGlobalMosaicsHandlerIntegration:
    """Integration tests for GLOBAL-MOSAICS handler."""

    @pytest.mark.asyncio
    async def test_search_sentinel_2_quarterly_mosaics(
        self, global_mosaics_handler, mock_sentinel_2_quarterly_stac_response
    ):
        """Test Sentinel-2 quarterly cloudless mosaics search."""
        with patch.object(
            global_mosaics_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_sentinel_2_quarterly_stac_response

            bbox = BoundingBox(west=-10.0, south=40.0, east=10.0, north=60.0)
            start_date = datetime(2023, 7, 1)
            end_date = datetime(2023, 9, 30)
            temporal = TemporalExtent(start=start_date, end=end_date)

            products = await global_mosaics_handler.search_products(
                bbox=bbox,
                temporal_extent=temporal,
                product_types=["S2_CLOUDLESS"],
                temporal_frequencies=["quarterly"],
                bands=["B02", "B03", "B04", "B08"],
                resolutions=["10m"],
            )

            # Verify search was called
            mock_search.assert_called_once()
            call_args = mock_search.call_args[0][0]  # Get the query argument

            # Verify query parameters
            assert call_args.collections == ["sentinel-2-global-mosaics"]
            assert call_args.bbox == [-10.0, 40.0, 10.0, 60.0]
            assert (
                call_args.datetime
                == "2023-07-01T00:00:00+00:00/2023-09-30T00:00:00+00:00"
            )
            assert call_args.query["product_type"]["eq"] == "S2_CLOUDLESS"
            assert call_args.query["mosaics:temporal_frequency"]["eq"] == "quarterly"
            assert call_args.query["eo:bands"]["eq"] == "B02"
            assert call_args.query["gsd"]["eq"] == 10

            # Verify products were returned
            assert len(products) == 1
            assert isinstance(products[0], CDSEProduct)
            assert products[0].product_type == "S2_CLOUDLESS"

    @pytest.mark.asyncio
    async def test_search_sentinel_1_monthly_mosaics(
        self, global_mosaics_handler, mock_sentinel_1_monthly_stac_response
    ):
        """Test Sentinel-1 monthly backscatter mosaics search."""
        with patch.object(
            global_mosaics_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_sentinel_1_monthly_stac_response

            products = await global_mosaics_handler.search_products(
                product_types=["S1_BACKSCATTER"],
                temporal_frequencies=["monthly"],
                mosaic_types=["iw", "dh"],
                bands=["VV", "VH", "HH", "HV"],
                resolutions=["20m"],
                limit=10,
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["product_type"]["eq"] == "S1_BACKSCATTER"
            assert call_args.query["mosaics:temporal_frequency"]["eq"] == "monthly"
            assert call_args.query["mosaics:type"]["eq"] == "iw"
            assert call_args.query["eo:bands"]["eq"] == "VV"
            assert call_args.query["gsd"]["eq"] == 20
            assert call_args.limit == 10

            assert len(products) == 2
            assert all(p.product_type == "S1_BACKSCATTER" for p in products)

    @pytest.mark.asyncio
    async def test_collection_id_for_product_type(self, global_mosaics_handler):
        """Test collection ID determination for different product types."""
        # Test Sentinel-1 products
        assert (
            global_mosaics_handler.get_collection_id_for_product_type("S1_MOSAICS")
            == "sentinel-1-global-mosaics"
        )
        assert (
            global_mosaics_handler.get_collection_id_for_product_type("S1_BACKSCATTER")
            == "sentinel-1-global-mosaics"
        )
        assert (
            global_mosaics_handler.get_collection_id_for_product_type(
                "BACKSCATTER_MOSAICS"
            )
            == "sentinel-1-global-mosaics"
        )

        # Test by temporal frequency
        assert (
            global_mosaics_handler.get_collection_id_for_product_type(
                temporal_frequency="monthly"
            )
            == "sentinel-1-global-mosaics"
        )
        assert (
            global_mosaics_handler.get_collection_id_for_product_type(
                temporal_frequency="quarterly"
            )
            == "sentinel-2-global-mosaics"
        )

        # Test by mission
        assert (
            global_mosaics_handler.get_collection_id_for_product_type(
                mission="sentinel-1"
            )
            == "sentinel-1-global-mosaics"
        )
        assert (
            global_mosaics_handler.get_collection_id_for_product_type(
                mission="sentinel-2"
            )
            == "sentinel-2-global-mosaics"
        )

        # Test Sentinel-2 products (default)
        assert (
            global_mosaics_handler.get_collection_id_for_product_type("S2_CLOUDLESS")
            == "sentinel-2-global-mosaics"
        )
        assert (
            global_mosaics_handler.get_collection_id_for_product_type(None)
            == "sentinel-2-global-mosaics"
        )

    @pytest.mark.asyncio
    async def test_validation_methods(self, global_mosaics_handler):
        """Test GLOBAL-MOSAICS validation methods."""
        # Test temporal frequency validation
        assert global_mosaics_handler.validate_temporal_frequency("monthly") is True
        assert global_mosaics_handler.validate_temporal_frequency("quarterly") is True
        assert global_mosaics_handler.validate_temporal_frequency("seasonal") is True
        assert global_mosaics_handler.validate_temporal_frequency("daily") is False

        # Test mosaic type validation
        assert global_mosaics_handler.validate_mosaic_type("iw") is True
        assert global_mosaics_handler.validate_mosaic_type("dh") is True
        assert global_mosaics_handler.validate_mosaic_type("cloudless") is True
        assert global_mosaics_handler.validate_mosaic_type("invalid") is False

        # Test bands validation
        assert global_mosaics_handler.validate_bands(["VV", "VH"], "sentinel-1") is True
        assert (
            global_mosaics_handler.validate_bands(["B02", "B03"], "sentinel-2") is True
        )
        assert global_mosaics_handler.validate_bands(["invalid"], "sentinel-1") is False
        assert global_mosaics_handler.validate_bands(["VV"], "invalid_mission") is False

        # Test resolution validation
        assert global_mosaics_handler.validate_resolution("10m") is True
        assert global_mosaics_handler.validate_resolution("20m") is True
        assert global_mosaics_handler.validate_resolution("100m") is True
        assert global_mosaics_handler.validate_resolution("5m") is False

    def test_get_mosaic_info(self, global_mosaics_handler):
        """Test mosaic information retrieval."""
        mosaic_info = global_mosaics_handler.get_mosaic_info()

        assert "sentinel-1-monthly" in mosaic_info
        assert "sentinel-2-quarterly" in mosaic_info

        s1_info = mosaic_info["sentinel-1-monthly"]
        assert s1_info["temporal_frequency"] == "monthly"
        assert s1_info["spatial_resolution"] == "20m"
        assert "VV" in s1_info["bands"]
        assert "iw" in s1_info["mosaic_types"]

        s2_info = mosaic_info["sentinel-2-quarterly"]
        assert s2_info["temporal_frequency"] == "quarterly"
        assert s2_info["spatial_resolution"] == "10m"
        assert "B02" in s2_info["bands"]
        assert "cloudless" in s2_info["mosaic_types"]
