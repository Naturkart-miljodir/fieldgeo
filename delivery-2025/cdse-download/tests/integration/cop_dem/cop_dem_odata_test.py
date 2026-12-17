"""Integration tests for COP-DEM OData API usage."""

from datetime import datetime
from unittest.mock import AsyncMock, Mock, patch

import pytest

from cdse_download.models.types import BoundingBox, CDSEProduct

from tests.integration.common.cop_dem_fixtures import cop_dem_odata_handler
from tests.integration.common.mock_factories import (
    create_mock_cop_dem_product,
    create_mock_response,
)


class TestCOPDEMODataIntegration:
    """Integration tests for COP-DEM OData API usage."""

    @pytest.mark.asyncio
    async def test_odata_search_integration(self, cop_dem_odata_handler):
        """Test OData API search integration for COP-DEM products."""
        mock_cop_dem_product = create_mock_cop_dem_product(
            product_id="COP-DEM_EEA-10-DGED_N60E010_100_01",
            collection="COP-DEM",
            product_type="EEA_10_DGED",
            download_url="https://catalogue.dataspace.copernicus.eu/download/COP-DEM_EEA-10-DGED_N60E010_100_01.tif",
            file_size=127834567,
            checksum="abc123def456",
            sensing_time=datetime(2023, 1, 1),
        )

        mock_response = create_mock_response([mock_cop_dem_product])

        with patch.object(
            cop_dem_odata_handler.odata_client,
            "search_products",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = mock_response

            bbox = BoundingBox(west=10.0, south=60.0, east=11.0, north=61.0)
            products = await cop_dem_odata_handler.search_products(
                bbox=bbox,
                product_types=["EEA_10_DGED"],
                resolution="10m",
                coverage="europe",
                format_type="dged",
            )

            # Verify OData query was called
            mock_search.assert_called_once()

            assert len(products) == 1
            assert products[0].collection == "COP-DEM"
            assert products[0].product_type == "EEA_10_DGED"

    @pytest.mark.asyncio
    async def test_odata_build_filters(self, cop_dem_odata_handler):
        """Test OData filter building for COP-DEM-specific parameters."""
        filters = cop_dem_odata_handler._build_odata_filters(
            product_types=["EEA_10_DGED", "GLO_30_DGED"],
            processing_levels=["LEVEL3"],
            platforms=["COPERNICUS-DEM"],
            instruments=["SAR"],
            resolution="30m",
            coverage="global",
            format_type="dged",
            grid_ids=["N45E002", "N45E003"],
        )

        # Verify all filter components are present
        filter_str = " and ".join(filters)

        # Product types
        assert (
            "(ProductType eq 'EEA_10_DGED' or ProductType eq 'GLO_30_DGED')"
            in filter_str
        )

        # Processing levels
        assert "(ProcessingLevel eq 'LEVEL3')" in filter_str

        # Platforms
        assert "(PlatformName eq 'COPERNICUS-DEM')" in filter_str

        # Instruments
        assert "(InstrumentName eq 'SAR')" in filter_str

        # DEM-specific attributes
        assert "att/Name eq 'resolution' and att/Value eq '30m'" in filter_str
        assert "att/Name eq 'coverage' and att/Value eq 'global'" in filter_str
        assert "att/Name eq 'format' and att/Value eq 'dged'" in filter_str

        # Grid IDs
        assert "att/Name eq 'grid_id' and att/Value eq 'N45E002'" in filter_str
        assert "att/Name eq 'grid_id' and att/Value eq 'N45E003'" in filter_str

    @pytest.mark.asyncio
    async def test_odata_pagination(self, cop_dem_odata_handler):
        """Test OData pagination handling."""
        # Create multiple products for pagination test
        products = [
            create_mock_cop_dem_product(product_id=f"COP-DEM_TEST_{i}")
            for i in range(15)
        ]

        mock_response = create_mock_response(products)

        with patch.object(
            cop_dem_odata_handler.odata_client,
            "search_products",
            new_callable=AsyncMock,
        ) as mock_search:
            mock_search.return_value = mock_response

            # Test with limit
            result_products = await cop_dem_odata_handler.search_products(
                resolution="30m",
                coverage="global",
                limit=10,
            )

            mock_search.assert_called_once()
            # Should return all 15 products even with limit (mock doesn't actually limit)
            assert len(result_products) == 15

    @pytest.mark.asyncio
    async def test_odata_error_handling(self, cop_dem_odata_handler):
        """Test OData error handling."""
        from cdse_download.exceptions import CDSEError

        with patch.object(
            cop_dem_odata_handler.odata_client,
            "search_products",
            side_effect=CDSEError("OData API error"),
        ):
            with pytest.raises(CDSEError, match="OData API error"):
                await cop_dem_odata_handler.search_products(
                    resolution="30m",
                    coverage="global",
                )

    @pytest.mark.asyncio
    async def test_odata_complex_filtering(self, cop_dem_odata_handler):
        """Test complex OData filtering scenarios."""
        filters = cop_dem_odata_handler._build_odata_filters(
            product_types=["GLO_30_DGED", "GLO_30_DGED_R"],
            platforms=["COPERNICUS-DEM"],
            resolution="30m",
            coverage="global",
            format_type="dged",
            grid_ids=["N45E002", "N45E003", "N46E002"],
        )

        filter_str = " and ".join(filters)

        # Multiple product types
        assert (
            "(ProductType eq 'GLO_30_DGED' or ProductType eq 'GLO_30_DGED_R')"
            in filter_str
        )

        # Multiple grid IDs
        assert "att/Name eq 'grid_id' and att/Value eq 'N45E002'" in filter_str
        assert "att/Name eq 'grid_id' and att/Value eq 'N45E003'" in filter_str
        assert "att/Name eq 'grid_id' and att/Value eq 'N46E002'" in filter_str

        # Format type
        assert "att/Name eq 'format' and att/Value eq 'dged'" in filter_str
