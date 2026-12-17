"""Test S2GLC collection metadata handling."""

from unittest.mock import AsyncMock, Mock, patch

import pytest

from cdse_download.collections.s2glc import S2GLCHandler


class TestS2GLCCollectionMetadata:
    """Test S2GLC collection metadata handling."""

    @pytest.fixture
    def s2glc_handler(self):
        """Create S2GLC handler for testing."""
        return S2GLCHandler(use_stac=True)

    @pytest.mark.asyncio
    async def test_get_collection_metadata(self, s2glc_handler):
        """Test getting S2GLC collection metadata."""
        mock_collection = Mock()
        mock_collection.id = "S2GLC"
        mock_collection.title = "Sentinel-2 Global Land Cover"
        mock_collection.description = (
            "High-resolution land cover classification maps derived from Sentinel-2 "
            "multispectral imagery with 10m spatial resolution and 13 land cover classes"
        )
        mock_collection.extent = Mock()
        mock_collection.extent.to_dict = Mock(
            return_value={
                "spatial": {"bbox": [[-25, 30, 45, 75]]},  # Europe extent
                "temporal": {
                    "interval": [["2017-01-01T00:00:00Z", "2021-12-31T23:59:59Z"]]
                },
            }
        )
        mock_collection.license = "https://land.copernicus.eu/en/data-policy"
        mock_collection.providers = [
            Mock(name="European Space Agency (ESA)", roles=["producer"])
        ]
        mock_collection.summaries = {
            "product_type": ["S2GLC_LC"],
            "s2glc:geographic_scope": ["europe", "poland"],
            "s2glc:temporal_period": ["2017", "2019-2021"],
            "gsd": [10],
            "s2glc:land_cover_classes": [
                "1",
                "2",
                "3",
                "4",
                "5",
                "6",
                "7",
                "8",
                "9",
                "10",
                "11",
                "12",
                "13",
            ],
        }
        mock_collection.item_count = 3

        with patch.object(
            s2glc_handler.stac_client, "get_collection", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_collection

            metadata = await s2glc_handler.get_collection_metadata()

            assert metadata["id"] == "S2GLC"
            assert metadata["title"] == "Sentinel-2 Global Land Cover"
            assert metadata["item_count"] == 3
            mock_get.assert_called_once_with("S2GLC")
