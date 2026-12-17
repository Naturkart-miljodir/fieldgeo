"""Test CLMS collection metadata handling."""

from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from tests.integration.common.clms_fixtures import clms_handler


class TestCLMSCollectionMetadata:
    """Test CLMS collection metadata handling."""

    @pytest.mark.asyncio
    async def test_get_collection_metadata(self, clms_handler):
        """Test getting CLMS collection metadata."""
        mock_collection = Mock()
        mock_collection.id = "clms-lc-global-100m-yearly-v3"
        mock_collection.title = "CLMS Global Land Cover 100m Yearly v3"
        mock_collection.description = (
            "Global Land Cover at 100m resolution, yearly frequency, version 3"
        )
        mock_collection.extent = Mock()
        mock_collection.extent.to_dict = Mock(
            return_value={
                "spatial": {"bbox": [[-180, -90, 180, 90]]},
                "temporal": {
                    "interval": [["2015-01-01T00:00:00Z", "2023-12-31T23:59:59Z"]]
                },
            }
        )
        mock_collection.license = "https://land.copernicus.eu/en/data-policy"
        mock_collection.providers = [
            Mock(name="Copernicus Land Monitoring Service", roles=["producer"])
        ]
        mock_collection.summaries = {
            "product_type": ["LC_GLOBAL"],
            "clms:resolution": ["100m"],
            "clms:temporal_frequency": ["yearly"],
            "clms:version": ["v3"],
        }
        mock_collection.item_count = 9

        with patch.object(
            clms_handler.stac_client, "get_collection", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_collection

            metadata = await clms_handler.get_collection_metadata()

            assert metadata["id"] == "clms-lc-global-100m-yearly-v3"
            assert metadata["title"] == "CLMS Global Land Cover 100m Yearly v3"
            assert metadata["item_count"] == 9
            mock_get.assert_called_once_with("clms-global-lc")
