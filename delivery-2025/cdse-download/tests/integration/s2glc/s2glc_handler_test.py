"""Integration tests for S2GLC handler.

This module contains integration tests that verify S2GLC handlers work correctly
with actual CDSE API endpoints (when available) or mock responses that simulate
real API behavior for S2GLC land cover classification data products.
"""

from datetime import datetime
from unittest.mock import AsyncMock, patch

import pytest

from cdse_download.collections.s2glc import S2GLCHandler
from cdse_download.models.types import BoundingBox, TemporalExtent

from tests.integration.common.stac_mocks import (
    create_s2glc_stac_item,
    create_mock_stac_collection,
)


class TestS2GLCHandlerIntegration:
    """Integration tests for S2GLC handler."""

    @pytest.fixture
    def s2glc_handler(self):
        """Create S2GLC handler for testing."""
        return S2GLCHandler(use_stac=True)

    @pytest.fixture
    def mock_s2glc_europe_stac_response(self):
        """Mock STAC response for S2GLC Europe products."""
        item = create_s2glc_stac_item(
            item_id="S2GLC_LC_EUROPE_10m_2017_v1.0.0",
            geographic_scope="europe",
            temporal_period="2017",
            geometry={
                "type": "Polygon",
                "coordinates": [
                    [
                        [-25, 30],
                        [45, 30],
                        [45, 75],
                        [-25, 75],
                        [-25, 30],
                    ]
                ],
            },
            bbox=[-25, 30, 45, 75],
        )
        return create_mock_stac_collection(features=[item])

    @pytest.fixture
    def mock_s2glc_poland_stac_response(self):
        """Mock STAC response for S2GLC Poland products."""
        item1 = create_s2glc_stac_item(
            item_id="S2GLC_LC_POLAND_10m_2019_2021_v1.2.0",
            geographic_scope="poland",
            temporal_period="2019-2021",
            geometry={
                "type": "Polygon",
                "coordinates": [
                    [
                        [14.0, 49.0],
                        [24.0, 49.0],
                        [24.0, 55.0],
                        [14.0, 55.0],
                        [14.0, 49.0],
                    ]
                ],
            },
            bbox=[14.0, 49.0, 24.0, 55.0],
        )

        item2 = create_s2glc_stac_item(
            item_id="S2GLC_LC_POLAND_10m_2020_v1.1.0",
            geographic_scope="poland",
            temporal_period="2020",
            geometry={
                "type": "Polygon",
                "coordinates": [
                    [
                        [14.0, 49.0],
                        [24.0, 49.0],
                        [24.0, 55.0],
                        [14.0, 55.0],
                        [14.0, 49.0],
                    ]
                ],
            },
            bbox=[14.0, 49.0, 24.0, 55.0],
        )

        # Update properties for different temporal periods
        item1.properties.update(
            {
                "datetime": "2020-07-01T00:00:00Z",
                "s2glc:temporal_period": "2019-2021",
                "s2glc:version": "v1.2.0",
                "s2glc:classification_accuracy": 0.87,
            }
        )

        item2.properties.update(
            {
                "datetime": "2020-01-01T00:00:00Z",
                "s2glc:temporal_period": "2020",
                "s2glc:version": "v1.1.0",
                "s2glc:classification_accuracy": 0.86,
            }
        )

        return create_mock_stac_collection(features=[item1, item2])

    @pytest.mark.asyncio
    async def test_search_s2glc_europe_products(
        self, s2glc_handler, mock_s2glc_europe_stac_response
    ):
        """Test S2GLC Europe product search."""
        with patch.object(
            s2glc_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_s2glc_europe_stac_response

            bbox = BoundingBox(west=0.0, south=50.0, east=10.0, north=60.0)
            start_date = datetime(2017, 1, 1)
            end_date = datetime(2017, 12, 31)
            temporal = TemporalExtent(start=start_date, end=end_date)

            products = await s2glc_handler.search_products(
                bbox=bbox,
                temporal_extent=temporal,
                product_types=["S2GLC_LC"],
                geographic_scopes=["europe"],
                temporal_periods=["2017"],
                resolutions=["10m"],
            )

            # Verify search was called
            mock_search.assert_called_once()
            call_args = mock_search.call_args[0][0]  # Get the query argument

            # Verify query parameters
            assert call_args.collections == ["S2GLC"]
            assert call_args.bbox == [0.0, 50.0, 10.0, 60.0]
            assert (
                call_args.datetime
                == "2017-01-01T00:00:00+00:00/2017-12-31T00:00:00+00:00"
            )
            assert call_args.query["product_type"]["eq"] == "S2GLC_LC"
            assert call_args.query["s2glc:geographic_scope"]["eq"] == "europe"
            assert call_args.query["s2glc:temporal_period"]["eq"] == "2017"
            assert call_args.query["gsd"]["eq"] == 10

            # Verify products were returned
            assert len(products) == 1
            assert products[0].product_type == "S2GLC_LC"

    @pytest.mark.asyncio
    async def test_search_s2glc_poland_products(
        self, s2glc_handler, mock_s2glc_poland_stac_response
    ):
        """Test S2GLC Poland product search with multiple temporal periods."""
        with patch.object(
            s2glc_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_s2glc_poland_stac_response

            products = await s2glc_handler.search_products(
                product_types=["S2GLC_LC"],
                geographic_scopes=["poland"],
                temporal_periods=["2019-2021", "2020"],
                land_cover_classes=["1", "2", "4"],  # Urban, Agricultural, Forest
                limit=10,
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["product_type"]["eq"] == "S2GLC_LC"
            assert call_args.query["s2glc:geographic_scope"]["eq"] == "poland"
            assert call_args.query["s2glc:temporal_period"]["eq"] == "2019-2021"
            assert call_args.query["s2glc:land_cover_classes"]["eq"] == "1"
            assert call_args.limit == 10

            assert len(products) == 2
            assert all(p.product_type == "S2GLC_LC" for p in products)

    @pytest.mark.asyncio
    async def test_search_by_geographic_scope(
        self, s2glc_handler, mock_s2glc_europe_stac_response
    ):
        """Test S2GLC search by geographic scope method."""
        with patch.object(
            s2glc_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_s2glc_europe_stac_response

            products = await s2glc_handler.search_by_geographic_scope(
                scope="europe",
                temporal_periods=["2017"],
                land_cover_classes=["1", "4", "8"],  # Urban, Forest, Water
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["s2glc:geographic_scope"]["eq"] == "europe"
            assert call_args.query["s2glc:temporal_period"]["eq"] == "2017"
            assert call_args.query["s2glc:land_cover_classes"]["eq"] == "1"

            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_search_by_temporal_period(
        self, s2glc_handler, mock_s2glc_poland_stac_response
    ):
        """Test S2GLC search by temporal period method."""
        with patch.object(
            s2glc_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_s2glc_poland_stac_response

            products = await s2glc_handler.search_by_temporal_period(
                period="2019-2021",
                geographic_scopes=["poland"],
                land_cover_classes=["2", "3"],  # Agricultural, Pastures
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["s2glc:temporal_period"]["eq"] == "2019-2021"
            assert call_args.query["s2glc:geographic_scope"]["eq"] == "poland"
            assert call_args.query["s2glc:land_cover_classes"]["eq"] == "2"

            assert len(products) == 2

    @pytest.mark.asyncio
    async def test_search_by_land_cover_classes(
        self, s2glc_handler, mock_s2glc_europe_stac_response
    ):
        """Test S2GLC search by land cover classes method."""
        with patch.object(
            s2glc_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_s2glc_europe_stac_response

            products = await s2glc_handler.search_by_land_cover_classes(
                classes=["4", "5", "6"],  # Forest, Shrubland, Sparse vegetation
                geographic_scopes=["europe"],
                temporal_periods=["2017"],
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["s2glc:land_cover_classes"]["eq"] == "4"
            assert call_args.query["s2glc:geographic_scope"]["eq"] == "europe"
            assert call_args.query["s2glc:temporal_period"]["eq"] == "2017"

            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_search_with_cloud_cover(
        self, s2glc_handler, mock_s2glc_europe_stac_response
    ):
        """Test S2GLC search with cloud cover filter (for input data validation)."""
        with patch.object(
            s2glc_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_s2glc_europe_stac_response

            products = await s2glc_handler.search_products(
                product_types=["S2GLC_LC"],
                geographic_scopes=["europe"],
                cloud_cover=(0, 20),
            )

            call_args = mock_search.call_args[0][0]
            assert call_args.query["eo:cloud_cover"]["gte"] == 0
            assert call_args.query["eo:cloud_cover"]["lte"] == 20

            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_validation_methods(self, s2glc_handler):
        """Test S2GLC validation methods."""
        # Test geographic scope validation
        assert s2glc_handler.validate_geographic_scope("europe") is True
        assert s2glc_handler.validate_geographic_scope("poland") is True
        assert s2glc_handler.validate_geographic_scope("european") is True
        assert s2glc_handler.validate_geographic_scope("continental") is True
        assert s2glc_handler.validate_geographic_scope("national") is True
        assert s2glc_handler.validate_geographic_scope("regional") is True
        assert s2glc_handler.validate_geographic_scope("invalid") is False

        # Test temporal period validation
        assert s2glc_handler.validate_temporal_period("2017") is True
        assert s2glc_handler.validate_temporal_period("2019-2021") is True
        assert s2glc_handler.validate_temporal_period("2019") is True
        assert s2glc_handler.validate_temporal_period("2020") is True
        assert s2glc_handler.validate_temporal_period("2021") is True
        assert s2glc_handler.validate_temporal_period("multi-annual") is True
        assert s2glc_handler.validate_temporal_period("annual") is True
        assert s2glc_handler.validate_temporal_period("invalid") is False

        # Test land cover class validation
        assert s2glc_handler.validate_land_cover_class("1") is True
        assert s2glc_handler.validate_land_cover_class("13") is True
        assert s2glc_handler.validate_land_cover_class("14") is False
        assert s2glc_handler.validate_land_cover_class("0") is False

        # Test resolution validation
        assert s2glc_handler.validate_resolution("10m") is True
        assert s2glc_handler.validate_resolution("20m") is False

    def test_get_land_cover_class_description(self, s2glc_handler):
        """Test land cover class description retrieval."""
        # Test valid classes
        assert "Artificial surfaces" in s2glc_handler.get_land_cover_class_description(
            "1"
        )
        assert "Agricultural areas" in s2glc_handler.get_land_cover_class_description(
            "2"
        )
        assert "Forest areas" in s2glc_handler.get_land_cover_class_description("4")
        assert "Water bodies" in s2glc_handler.get_land_cover_class_description("8")
        assert "No data" in s2glc_handler.get_land_cover_class_description("13")

        # Test invalid class
        with pytest.raises(ValueError, match="Invalid land cover class"):
            s2glc_handler.get_land_cover_class_description("14")

    def test_get_available_coverage_info(self, s2glc_handler):
        """Test available coverage information retrieval."""
        coverage_info = s2glc_handler.get_available_coverage_info()

        assert "europe" in coverage_info
        assert "poland" in coverage_info

        europe_info = coverage_info["europe"]
        assert europe_info["temporal_period"] == "2017"
        assert europe_info["coordinate_system"] == "EPSG:3035"
        assert europe_info["spatial_resolution"] == "10m"
        assert europe_info["land_cover_classes"] == 13

        poland_info = coverage_info["poland"]
        assert poland_info["temporal_period"] == "2019-2021"
        assert poland_info["coordinate_system"] == "EPSG:2180"
        assert poland_info["spatial_resolution"] == "10m"
        assert poland_info["land_cover_classes"] == 13

    def test_synchronous_wrappers(self, s2glc_handler, mock_s2glc_europe_stac_response):
        """Test synchronous wrapper methods for S2GLC searches."""
        with patch.object(
            s2glc_handler.stac_client, "search_items", new_callable=AsyncMock
        ) as mock_search:
            mock_search.return_value = mock_s2glc_europe_stac_response

            # Test search_by_geographic_scope_sync
            products = s2glc_handler.search_by_geographic_scope_sync(
                scope="europe",
                temporal_periods=["2017"],
            )
            assert len(products) == 1

            # Test search_by_temporal_period_sync
            products = s2glc_handler.search_by_temporal_period_sync(
                period="2017",
                geographic_scopes=["europe"],
            )
            assert len(products) == 1

            # Test search_by_land_cover_classes_sync
            products = s2glc_handler.search_by_land_cover_classes_sync(
                classes=["1", "4", "8"],
                geographic_scopes=["europe"],
            )
            assert len(products) == 1

    @pytest.mark.asyncio
    async def test_collection_id_for_product_type(self, s2glc_handler):
        """Test collection ID determination for different S2GLC configurations."""
        # Test basic S2GLC collection ID
        assert s2glc_handler.get_collection_id_for_product_type("S2GLC_LC") == "S2GLC"
        assert s2glc_handler.get_collection_id_for_product_type("LAND_COVER") == "S2GLC"
        assert s2glc_handler.get_collection_id_for_product_type("S2GLC") == "S2GLC"

        # Test with geographic scope
        assert (
            s2glc_handler.get_collection_id_for_product_type(
                "S2GLC_LC", geographic_scope="europe"
            )
            == "S2GLC"
        )
        assert (
            s2glc_handler.get_collection_id_for_product_type(
                "S2GLC_LC", geographic_scope="poland"
            )
            == "S2GLC"
        )

        # Test with temporal period
        assert (
            s2glc_handler.get_collection_id_for_product_type(
                "S2GLC_LC", temporal_period="2017"
            )
            == "S2GLC"
        )
        assert (
            s2glc_handler.get_collection_id_for_product_type(
                "S2GLC_LC", temporal_period="2019-2021"
            )
            == "S2GLC"
        )

        # Test default fallback
        assert s2glc_handler.get_collection_id_for_product_type(None) == "S2GLC"
