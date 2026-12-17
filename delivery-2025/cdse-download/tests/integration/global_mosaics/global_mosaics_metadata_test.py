"""Test GLOBAL-MOSAICS collection metadata handling."""

from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

import pytest

from tests.integration.common.global_mosaics_fixtures import global_mosaics_handler


class TestGlobalMosaicsCollectionMetadata:
    """Test GLOBAL-MOSAICS collection metadata handling."""

    @pytest.mark.asyncio
    async def test_get_collection_metadata(self, global_mosaics_handler):
        """Test getting GLOBAL-MOSAICS collection metadata."""
        mock_collection = Mock()
        mock_collection.id = "sentinel-2-global-mosaics"
        mock_collection.title = "Sentinel-2 Global Mosaics"
        mock_collection.description = (
            "Quarterly cloudless optical mosaics derived from Sentinel-2 "
            "multispectral imagery with global coverage"
        )
        mock_collection.extent = Mock()
        mock_collection.extent.to_dict = Mock(
            return_value={
                "spatial": {"bbox": [[-180, -90, 180, 90]]},  # Global extent
                "temporal": {
                    "interval": [["2023-01-01T00:00:00Z", "2023-12-31T23:59:59Z"]]
                },
            }
        )
        mock_collection.license = "https://dataspace.copernicus.eu/terms-and-conditions"
        mock_collection.providers = [
            Mock(name="Copernicus Data Space Ecosystem", roles=["producer"])
        ]
        mock_collection.summaries = {
            "product_type": ["S2_CLOUDLESS"],
            "mosaics:temporal_frequency": ["quarterly"],
            "mosaics:type": ["cloudless"],
            "eo:bands": ["B02", "B03", "B04", "B08", "observations"],
            "gsd": [10],
        }
        mock_collection.item_count = 4

        with patch.object(
            global_mosaics_handler.stac_client, "get_collection", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_collection

            metadata = await global_mosaics_handler.get_collection_metadata()

            assert metadata["id"] == "sentinel-2-global-mosaics"
            assert metadata["title"] == "Sentinel-2 Global Mosaics"
            assert metadata["item_count"] == 4
            mock_get.assert_called_once_with("sentinel-2-global-mosaics")
