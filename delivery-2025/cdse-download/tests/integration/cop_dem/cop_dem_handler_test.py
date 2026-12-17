"""Integration tests for COP-DEM handler.

This module contains integration tests that verify COP-DEM handlers work correctly
with actual CDSE API endpoints (when available) or mock responses that simulate
real API behavior for digital elevation model data products.
"""

from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest

from cdse_download.models.types import BoundingBox, TemporalExtent

from tests.integration.common.cop_dem_fixtures import (
    cop_dem_europe_handler,
    cop_dem_global_handler,
    cop_dem_handler,
    mock_cop_dem_europe_stac_response,
    mock_cop_dem_global_30m_stac_response,
    mock_cop_dem_global_90m_stac_response,
    mock_cop_dem_insp_stac_response,
)
from tests.integration.common.fixtures import temp_dir
from tests.integration.common.stac_mocks import (
    create_cop_dem_stac_item,
    create_mock_stac_collection,
)


class TestCOPDEMHandlerIntegration:
    """Integration tests for COP-DEM handler."""

    @pytest.fixture
    def mock_cop_dem_europe_stac_response(self):
        """Mock STAC response for European COP-DEM products (10m resolution)."""
        item = create_cop_dem_stac_item(
            item_id="COP-DEM_EEA-10-DGED_N60E010_100_01",
            resolution="10m",
            coverage="europe",
            format_type="dged",
            grid_id="N60E010",
            geometry={
                "type": "Polygon",
                "coordinates": [[[10, 60], [11, 60], [11, 61], [10, 61], [10, 60]]],
            },
            bbox=[10, 60, 11, 61],
        )
        return create_mock_stac_collection(features=[item])

    @pytest.fixture
    def mock_cop_dem_global_30m_stac_response(self):
        """Mock STAC response for Global COP-DEM products (30m resolution)."""
        item1 = create_cop_dem_stac_item(
            item_id="COP-DEM_GLO-30-DGED_N45E002_100_01",
            resolution="30m",
            coverage="global",
            format_type="dged",
            grid_id="N45E002",
            geometry={
                "type": "Polygon",
                "coordinates": [[[2, 45], [3, 45], [3, 46], [2, 46], [2, 45]]],
            },
            bbox=[2, 45, 3, 46],
        )

        item2 = create_cop_dem_stac_item(
            item_id="COP-DEM_GLO-30-DGED-R_N45E002_100_02",
            resolution="30m",
            coverage="global",
            format_type="dged",
            grid_id="N45E002",
            geometry={
                "type": "Polygon",
                "coordinates": [[[2, 45], [3, 45], [3, 46], [2, 46], [2, 45]]],
            },
            bbox=[2, 45, 3, 46],
        )

        # Update properties for reprocessed version
        item2.properties.update(
            {
                "datetime": "2023-06-01T00:00:00Z",
                "product_type": "GLO_30_DGED_R",
                "cop-dem:version": "v2.0",
                "cop-dem:reprocessed": True,
            }
        )

        return create_mock_stac_collection(features=[item1, item2])

    @pytest.fixture
    def mock_cop_dem_global_90m_stac_response(self):
        """Mock STAC response for Global COP-DEM products (90m resolution)."""
        item = create_cop_dem_stac_item(
            item_id="COP-DEM_GLO-90-DTED_N45E002_100_01",
            resolution="90m",
            coverage="global",
            format_type="dted",
            grid_id="N45E002",
            geometry={
                "type": "Polygon",
                "coordinates": [[[2, 45], [3, 45], [3, 46], [2, 46], [2, 45]]],
            },
            bbox=[2, 45, 3, 46],
        )

        # Update properties for DTED format
        item.properties.update(
            {
                "product_type": "GLO_90_DTED",
                "dem:resolution": "90m",
                "dem:format": "dted",
            }
        )

        return create_mock_stac_collection(features=[item])

    @pytest.fixture
    def mock_cop_dem_insp_stac_response(self):
        """Mock STAC response for European COP-DEM INSP format products."""
        item = create_cop_dem_stac_item(
            item_id="COP-DEM_EEA-10-INSP_N60E010_100_01",
            resolution="10m",
            coverage="europe",
            format_type="insp",
            grid_id="N60E010",
            geometry={
                "type": "Polygon",
                "coordinates": [[[10, 60], [11, 60], [11, 61], [10, 61], [10, 60]]],
            },
            bbox=[10, 60, 11, 61],
        )

        # Update properties for INSP format
        item.properties.update(
            {
                "product_type": "EEA_10_INSP",
                "dem:format": "insp",
            }
        )

        return create_mock_stac_collection(features=[item])

    @pytest.mark.asyncio
    async def test_search_european_products(
        self, cop_dem_europe_handler, mock_cop_dem_europe_stac_response
    ):
        """Test COP-DEM European product search."""
        with patch.object(
            cop_dem_europe_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_europe_stac_response

            bbox = BoundingBox(west=10.0, south=60.0, east=11.0, north=61.0)
            start_date = datetime(2023, 1, 1)
            end_date = datetime(2023, 12, 31)
            temporal = TemporalExtent(start=start_date, end=end_date)

            products = await cop_dem_europe_handler.search_products(
                bbox=bbox,
                temporal_extent=temporal,
                product_types=["EEA_10_DGED"],
                resolution="10m",
                coverage="europe",
                format_type="dged",
                limit=10,
            )

            # Verify search was called
            mock_search.assert_called_once()
            call_args = mock_search.call_args[0][0]  # Get the query argument

            # Verify query parameters
            assert call_args.collections == ["cop-dem-eea-10-dged"]
            assert call_args.bbox == [10.0, 60.0, 11.0, 61.0]
            assert (
                call_args.datetime
                == "2023-01-01T00:00:00+00:00/2023-12-31T00:00:00+00:00"
            )
            assert call_args.limit == 10
            assert call_args.query["product_type"]["eq"] == "EEA_10_DGED"
            assert call_args.query["dem:resolution"]["eq"] == "10m"
            assert call_args.query["dem:coverage"]["eq"] == "europe"
            assert call_args.query["dem:format"]["eq"] == "dged"

            # Verify products were returned
            assert len(products) == 1
            assert products[0].platform == "COPERNICUS-DEM"
            assert products[0].product_type == "EEA_10_DGED"

    @pytest.mark.asyncio
    async def test_search_global_products_30m(
        self, cop_dem_global_handler, mock_cop_dem_global_30m_stac_response
    ):
        """Test COP-DEM global 30m product search."""
        with patch.object(
            cop_dem_global_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_global_30m_stac_response

            products = await cop_dem_global_handler.search_products(
                product_types=["GLO_30_DGED", "GLO_30_DGED_R"],
                resolution="30m",
                coverage="global",
                format_type="dged",
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["product_type"]["eq"] == "GLO_30_DGED"
            assert call_args.query["dem:resolution"]["eq"] == "30m"
            assert call_args.query["dem:coverage"]["eq"] == "global"
            assert call_args.query["dem:format"]["eq"] == "dged"

            assert len(products) == 2
            assert products[0].product_type in ["GLO_30_DGED", "GLO_30_DGED_R"]
            assert products[1].product_type in ["GLO_30_DGED", "GLO_30_DGED_R"]

    @pytest.mark.asyncio
    async def test_search_global_products_90m_dted(
        self, cop_dem_handler, mock_cop_dem_global_90m_stac_response
    ):
        """Test COP-DEM global 90m DTED product search."""
        with patch.object(
            cop_dem_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_global_90m_stac_response

            products = await cop_dem_handler.search_products(
                product_types=["GLO_90_DTED"],
                resolution="90m",
                coverage="global",
                format_type="dted",
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["product_type"]["eq"] == "GLO_90_DTED"
            assert call_args.query["dem:resolution"]["eq"] == "90m"
            assert call_args.query["dem:coverage"]["eq"] == "global"
            assert call_args.query["dem:format"]["eq"] == "dted"

            assert len(products) == 1
            assert products[0].product_type == "GLO_90_DTED"

    @pytest.mark.asyncio
    async def test_search_insp_format_products(
        self, cop_dem_handler, mock_cop_dem_insp_stac_response
    ):
        """Test COP-DEM INSP format product search."""
        with patch.object(
            cop_dem_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_insp_stac_response

            products = await cop_dem_handler.search_products(
                product_types=["EEA_10_INSP"],
                resolution="10m",
                coverage="europe",
                format_type="insp",
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["product_type"]["eq"] == "EEA_10_INSP"
            assert call_args.query["dem:resolution"]["eq"] == "10m"
            assert call_args.query["dem:coverage"]["eq"] == "europe"
            assert call_args.query["dem:format"]["eq"] == "insp"

            assert len(products) == 1
            assert products[0].product_type == "EEA_10_INSP"

    @pytest.mark.asyncio
    async def test_search_by_grid_ids(
        self, cop_dem_handler, mock_cop_dem_europe_stac_response
    ):
        """Test COP-DEM search by grid IDs."""
        with patch.object(
            cop_dem_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_europe_stac_response

            grid_ids = ["N60E010", "N60E011", "N61E010"]
            products = await cop_dem_handler.search_products(
                grid_ids=grid_ids,
                resolution="10m",
                coverage="europe",
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["dem:grid_id"]["in"] == grid_ids
            assert call_args.query["dem:resolution"]["eq"] == "10m"
            assert call_args.query["dem:coverage"]["eq"] == "europe"

            assert len(products) == 1

    def test_search_by_coordinates_method(
        self, cop_dem_handler, mock_cop_dem_europe_stac_response
    ):
        """Test COP-DEM search by coordinates method (synchronous)."""
        with patch.object(
            cop_dem_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_europe_stac_response

            # Test coordinate conversion to grid ID
            products = cop_dem_handler.search_by_coordinates(
                latitude=60.5,
                longitude=10.5,
                resolution="10m",
                coverage="europe",
            )

            # Should convert coordinates (60.5, 10.5) to grid ID "N60E010"
            call_args = mock_search.call_args[0][0]
            assert call_args.query["dem:grid_id"]["eq"] == "N60E010"

            assert len(products) == 1

    def test_search_by_grid_ids_method(
        self, cop_dem_handler, mock_cop_dem_global_30m_stac_response
    ):
        """Test COP-DEM search by grid IDs method (synchronous)."""
        with patch.object(
            cop_dem_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_global_30m_stac_response

            grid_ids = ["N45E002", "N45E003"]
            products = cop_dem_handler.search_by_grid_ids(
                grid_ids=grid_ids,
                resolution="30m",
                coverage="global",
                format_type="dged",
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["dem:grid_id"]["in"] == grid_ids
            assert call_args.query["dem:resolution"]["eq"] == "30m"
            assert call_args.query["dem:coverage"]["eq"] == "global"
            assert call_args.query["dem:format"]["eq"] == "dged"

            assert len(products) == 2

    @pytest.mark.asyncio
    async def test_coordinate_to_grid_conversion(self, cop_dem_handler):
        """Test coordinate to grid ID conversion."""
        # Test positive coordinates
        assert cop_dem_handler._coordinates_to_grid_id(60.5, 10.5) == "N60E010"
        assert cop_dem_handler._coordinates_to_grid_id(45.7, 2.3) == "N45E002"

        # Test negative coordinates
        assert cop_dem_handler._coordinates_to_grid_id(-30.2, -50.8) == "S30W050"
        assert cop_dem_handler._coordinates_to_grid_id(-10.0, 15.0) == "S10E015"

        # Test edge cases
        assert cop_dem_handler._coordinates_to_grid_id(0.0, 0.0) == "N00E000"
        assert cop_dem_handler._coordinates_to_grid_id(90.0, 180.0) == "N90E180"
        assert cop_dem_handler._coordinates_to_grid_id(-90.0, -180.0) == "S90W180"

    @pytest.mark.asyncio
    async def test_available_resolutions_for_area(self, cop_dem_handler):
        """Test getting available resolutions for coverage areas."""
        # European coverage
        europe_resolutions = cop_dem_handler.get_available_resolutions_for_area(
            "europe"
        )
        assert europe_resolutions == ["10m"]

        # Global coverage
        global_resolutions = cop_dem_handler.get_available_resolutions_for_area(
            "global"
        )
        assert set(global_resolutions) == {"30m", "90m"}

    @pytest.mark.asyncio
    async def test_available_formats_for_resolution(self, cop_dem_handler):
        """Test getting available formats for resolution and coverage."""
        # European 10m
        formats_europe_10m = cop_dem_handler.get_available_formats_for_resolution(
            "10m", "europe"
        )
        assert set(formats_europe_10m) == {"dged", "insp"}

        # Global 30m and 90m
        formats_global_30m = cop_dem_handler.get_available_formats_for_resolution(
            "30m", "global"
        )
        assert set(formats_global_30m) == {"dged", "dted"}

        formats_global_90m = cop_dem_handler.get_available_formats_for_resolution(
            "90m", "global"
        )
        assert set(formats_global_90m) == {"dged", "dted"}

    def test_synchronous_wrappers(
        self, cop_dem_handler, mock_cop_dem_europe_stac_response
    ):
        """Test synchronous wrapper methods for COP-DEM searches."""
        with patch.object(
            cop_dem_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_europe_stac_response

            # Test search_by_grid_ids_sync
            products = cop_dem_handler.search_by_grid_ids(
                grid_ids=["N60E010"],
                resolution="10m",
                coverage="europe",
            )
            assert len(products) == 1

            # Test search_by_coordinates (already synchronous)
            products = cop_dem_handler.search_by_coordinates(
                latitude=60.5,
                longitude=10.5,
                resolution="10m",
                coverage="europe",
            )
            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_search_with_temporal_filtering(
        self, cop_dem_handler, mock_cop_dem_global_30m_stac_response
    ):
        """Test COP-DEM search with temporal filtering."""
        with patch.object(
            cop_dem_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_global_30m_stac_response

            start_date = datetime(2023, 1, 1)
            end_date = datetime(2023, 12, 31)
            temporal = TemporalExtent(start=start_date, end=end_date)

            products = await cop_dem_handler.search_products(
                temporal_extent=temporal,
                resolution="30m",
                coverage="global",
                format_type="dged",
            )

            call_args = mock_search.call_args[0][0]
            assert (
                call_args.datetime
                == "2023-01-01T00:00:00+00:00/2023-12-31T00:00:00+00:00"
            )

            assert len(products) == 2

    @pytest.mark.asyncio
    async def test_search_with_multiple_product_types(
        self, cop_dem_handler, mock_cop_dem_global_30m_stac_response
    ):
        """Test COP-DEM search with multiple product types."""
        with patch.object(
            cop_dem_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_cop_dem_global_30m_stac_response

            products = await cop_dem_handler.search_products(
                product_types=["GLO_30_DGED", "GLO_30_DGED_R"],
                resolution="30m",
                coverage="global",
                format_type="dged",
            )

            # Should search for first product type
            call_args = mock_search.call_args[0][0]
            assert call_args.query["product_type"]["eq"] == "GLO_30_DGED"

            assert len(products) == 2

    @pytest.mark.asyncio
    async def test_large_area_search(self, cop_dem_handler):
        """Test COP-DEM search over large geographic area."""
        # Create a mock response with multiple grid tiles
        from tests.integration.common.stac_mocks import create_mock_stac_collection

        # Create items for multiple grid tiles
        items = []
        for lat in range(45, 48):
            for lon in range(2, 5):
                grid_id = f"N{lat:02d}E{lon:03d}"
                item = create_cop_dem_stac_item(
                    item_id=f"COP-DEM_GLO-30-DGED_{grid_id}_100_01",
                    resolution="30m",
                    coverage="global",
                    format_type="dged",
                    grid_id=grid_id,
                    geometry={
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [lon, lat],
                                [lon + 1, lat],
                                [lon + 1, lat + 1],
                                [lon, lat + 1],
                                [lon, lat],
                            ]
                        ],
                    },
                    bbox=[lon, lat, lon + 1, lat + 1],
                )
                items.append(item)

        mock_response = create_mock_stac_collection(features=items)

        with patch.object(
            cop_dem_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_response

            # Search large area
            bbox = BoundingBox(west=2.0, south=45.0, east=5.0, north=48.0)
            products = await cop_dem_handler.search_products(
                bbox=bbox,
                resolution="30m",
                coverage="global",
                format_type="dged",
            )

            # Should return all tiles in the area
            assert len(products) == 9  # 3x3 grid
            assert all(p.product_type == "GLO_30_DGED" for p in products)
