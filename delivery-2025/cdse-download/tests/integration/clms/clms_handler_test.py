"""Integration tests for CLMS (Copernicus Land Monitoring Service) collection handlers.

This module contains integration tests that verify CLMS handlers work correctly
with actual CDSE API endpoints (when available) or mock responses that simulate
real API behavior for land monitoring data products.
"""

from datetime import datetime
from unittest.mock import AsyncMock
from unittest.mock import patch

import pytest

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent

from tests.integration.common.clms_fixtures import clms_handler
from tests.integration.common.clms_fixtures import mock_clms_snow_stac_response
from tests.integration.common.clms_fixtures import mock_clms_stac_response
from tests.integration.common.clms_fixtures import mock_clms_vegetation_stac_response


class TestCLMSHandlerIntegration:
    """Integration tests for CLMS handler."""

    @pytest.mark.asyncio
    async def test_search_land_cover_products(
        self, clms_handler, mock_clms_stac_response
    ):
        """Test CLMS land cover product search."""
        with patch.object(
            clms_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_clms_stac_response

            bbox = BoundingBox(west=-10.0, south=40.0, east=10.0, north=60.0)
            start_date = datetime(2020, 1, 1)
            end_date = datetime(2020, 12, 31)
            temporal = TemporalExtent(start=start_date, end=end_date)

            products = await clms_handler.search_products(
                bbox=bbox,
                temporal_extent=temporal,
                product_types=["LC_GLOBAL"],
                resolutions=["100m"],
                versions=["v3"],
                product_categories=["land-cover"],
            )

            # Verify search was called
            mock_search.assert_called_once()
            call_args = mock_search.call_args[0][0]  # Get the query argument

            # Verify query parameters
            assert call_args.collections == ["clms-lc-global-100m-yearly-v3"]
            assert call_args.bbox == [-10.0, 40.0, 10.0, 60.0]
            assert (
                call_args.datetime
                == "2020-01-01T00:00:00+00:00/2020-12-31T00:00:00+00:00"
            )
            assert call_args.query["product_type"]["eq"] == "LC_GLOBAL"
            assert call_args.query["clms:resolution"]["eq"] == "100m"
            assert call_args.query["clms:version"]["eq"] == "v3"
            assert call_args.query["clms:product_category"]["eq"] == "land-cover"

            # Verify products were returned
            assert len(products) == 1
            assert isinstance(products[0], CDSEProduct)
            assert products[0].product_type == "LC_GLOBAL"

    @pytest.mark.asyncio
    async def test_search_vegetation_products(
        self, clms_handler, mock_clms_vegetation_stac_response
    ):
        """Test CLMS vegetation product search with multiple product types."""
        with patch.object(
            clms_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_clms_vegetation_stac_response

            products = await clms_handler.search_products(
                product_types=["NDVI_GLOBAL", "LAI_GLOBAL"],
                resolutions=["300m"],
                temporal_frequencies=["10daily"],
                product_categories=["vegetation"],
                limit=10,
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["product_type"]["in"] == [
                "NDVI_GLOBAL",
                "LAI_GLOBAL",
            ]
            assert call_args.query["clms:resolution"]["eq"] == "300m"
            assert call_args.query["clms:temporal_frequency"]["eq"] == "10daily"
            assert call_args.query["clms:product_category"]["eq"] == "vegetation"
            assert call_args.limit == 10

            assert len(products) == 2
            assert products[0].product_type in ["NDVI_GLOBAL", "LAI_GLOBAL"]
            assert products[1].product_type in ["NDVI_GLOBAL", "LAI_GLOBAL"]

    @pytest.mark.asyncio
    async def test_search_by_resolution(self, clms_handler, mock_clms_stac_response):
        """Test CLMS search by resolution method."""
        with patch.object(
            clms_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_clms_stac_response

            products = await clms_handler.search_by_resolution(
                resolution="100m",
                product_types=["LC_GLOBAL"],
                versions=["v3"],
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["clms:resolution"]["eq"] == "100m"
            assert call_args.query["product_type"]["eq"] == "LC_GLOBAL"
            assert call_args.query["clms:version"]["eq"] == "v3"

            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_search_by_product_category(
        self, clms_handler, mock_clms_vegetation_stac_response
    ):
        """Test CLMS search by product category method."""
        with patch.object(
            clms_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_clms_vegetation_stac_response

            products = await clms_handler.search_by_product_category(
                category="vegetation",
                resolutions=["300m"],
                temporal_frequencies=["10daily"],
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["clms:product_category"]["eq"] == "vegetation"
            assert call_args.query["clms:resolution"]["eq"] == "300m"
            assert call_args.query["clms:temporal_frequency"]["eq"] == "10daily"

            assert len(products) == 2

    @pytest.mark.asyncio
    async def test_search_by_geographic_scope(
        self, clms_handler, mock_clms_snow_stac_response
    ):
        """Test CLMS search by geographic scope method."""
        with patch.object(
            clms_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_clms_snow_stac_response

            products = await clms_handler.search_by_geographic_scope(
                scope="europe",
                product_types=["SCE_EUROPE"],
                resolutions=["500m"],
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["clms:geographic_scope"]["eq"] == "europe"
            assert call_args.query["product_type"]["eq"] == "SCE_EUROPE"
            assert call_args.query["clms:resolution"]["eq"] == "500m"

            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_search_with_cloud_cover(self, clms_handler, mock_clms_stac_response):
        """Test CLMS search with cloud cover filter (for input data validation)."""
        with patch.object(
            clms_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_clms_stac_response

            products = await clms_handler.search_products(
                product_types=["LC_GLOBAL"],
                cloud_cover=(0, 10),
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["eo:cloud_cover"]["gte"] == 0
            assert call_args.query["eo:cloud_cover"]["lte"] == 10

            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_collection_id_for_product_type(self, clms_handler):
        """Test collection ID determination for different product types."""
        # Test land cover products
        assert (
            clms_handler.get_collection_id_for_product_type("LC_GLOBAL")
            == "clms-lc-global-100m-yearly-v3"
        )
        assert (
            clms_handler.get_collection_id_for_product_type("LC_GLOBAL", "10m")
            == "clms-lcm-global-10m-yearly-v1"
        )
        assert (
            clms_handler.get_collection_id_for_product_type("LCM_GLOBAL")
            == "clms-lcm-global-10m-yearly-v1"
        )

        # Test vegetation products
        assert (
            clms_handler.get_collection_id_for_product_type("NDVI_GLOBAL")
            == "clms-ndvi-global-300m-10daily-v2"
        )
        assert (
            clms_handler.get_collection_id_for_product_type("LAI_GLOBAL")
            == "clms-lai-global-300m-10daily-v2"
        )
        assert (
            clms_handler.get_collection_id_for_product_type("FAPAR_GLOBAL")
            == "clms-fapar-global-300m-10daily-v2"
        )

        # Test snow products
        assert (
            clms_handler.get_collection_id_for_product_type("SCE_EUROPE")
            == "clms-sce-europe-500m-daily-v1"
        )
        assert (
            clms_handler.get_collection_id_for_product_type("SCE_NH")
            == "clms-sce-northernhemisphere-1km-daily-v1"
        )

        # Test water products
        assert (
            clms_handler.get_collection_id_for_product_type("WB_GLOBAL")
            == "clms-wb-global-300m-monthly-v2"
        )
        assert (
            clms_handler.get_collection_id_for_product_type("WB_GLOBAL", "100m")
            == "clms-wb-global-100m-monthly-v1"
        )

        # Test temperature products
        assert (
            clms_handler.get_collection_id_for_product_type("LST_GLOBAL")
            == "clms-lst-global-1km-10daily-v2"
        )
        assert (
            clms_handler.get_collection_id_for_product_type("LST_GLOBAL", "hourly")
            == "clms-lst-global-1km-hourly-v2"
        )

        # Test default fallback
        assert (
            clms_handler.get_collection_id_for_product_type("UNKNOWN_TYPE")
            == "clms-global-lc"
        )
        assert clms_handler.get_collection_id_for_product_type(None) == "clms-global-lc"

    @pytest.mark.asyncio
    async def test_validation_methods(self, clms_handler):
        """Test CLMS validation methods."""
        # Test resolution validation
        assert clms_handler.validate_resolution("10m") is True
        assert clms_handler.validate_resolution("100m") is True
        assert clms_handler.validate_resolution("300m") is True
        assert clms_handler.validate_resolution("1km") is True
        assert clms_handler.validate_resolution("invalid") is False

        # Test temporal frequency validation
        assert clms_handler.validate_temporal_frequency("daily") is True
        assert clms_handler.validate_temporal_frequency("10daily") is True
        assert clms_handler.validate_temporal_frequency("monthly") is True
        assert clms_handler.validate_temporal_frequency("yearly") is True
        assert clms_handler.validate_temporal_frequency("invalid") is False

        # Test version validation
        assert clms_handler.validate_version("v1") is True
        assert clms_handler.validate_version("v2") is True
        assert clms_handler.validate_version("v3") is True
        assert clms_handler.validate_version("v4") is False

        # Test geographic scope validation
        assert clms_handler.validate_geographic_scope("global") is True
        assert clms_handler.validate_geographic_scope("europe") is True
        assert clms_handler.validate_geographic_scope("northernhemisphere") is True
        assert clms_handler.validate_geographic_scope("pantropical") is True
        assert clms_handler.validate_geographic_scope("invalid") is False

    @pytest.mark.asyncio
    async def test_search_validation_errors(self, clms_handler):
        """Test search validation errors for invalid parameters."""
        # Test invalid resolution
        with pytest.raises(ValueError, match="Invalid resolution"):
            await clms_handler.search_by_resolution("invalid_resolution")

        # Test invalid product category
        with pytest.raises(ValueError, match="Invalid product category"):
            await clms_handler.search_by_product_category("invalid_category")

        # Test invalid geographic scope
        with pytest.raises(ValueError, match="Invalid geographic scope"):
            await clms_handler.search_by_geographic_scope("invalid_scope")

    def test_synchronous_wrappers(self, clms_handler, mock_clms_stac_response):
        """Test synchronous wrapper methods for CLMS searches."""
        with patch.object(
            clms_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_clms_stac_response

            # Test search_by_resolution_sync
            products = clms_handler.search_by_resolution_sync(
                resolution="100m",
                product_types=["LC_GLOBAL"],
            )
            assert len(products) == 1

            # Test search_by_product_category_sync
            products = clms_handler.search_by_product_category_sync(
                category="land-cover",
                resolutions=["100m"],
            )
            assert len(products) == 1

            # Test search_by_geographic_scope_sync
            products = clms_handler.search_by_geographic_scope_sync(
                scope="global",
                product_types=["LC_GLOBAL"],
            )
            assert len(products) == 1
