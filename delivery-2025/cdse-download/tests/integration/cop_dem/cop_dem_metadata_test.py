"""Test COP-DEM collection metadata handling."""

from unittest.mock import AsyncMock, patch

import pytest

from tests.integration.common.cop_dem_fixtures import (
    cop_dem_handler,
    mock_cop_dem_collection_metadata,
)


class TestCOPDEMCollectionMetadata:
    """Test COP-DEM collection metadata handling."""

    @pytest.mark.asyncio
    async def test_get_collection_metadata(
        self, cop_dem_handler, mock_cop_dem_collection_metadata
    ):
        """Test getting COP-DEM collection metadata."""
        with patch.object(
            cop_dem_handler.stac_client, "get_collection", new_callable=AsyncMock
        ) as mock_get:
            mock_get.return_value = mock_cop_dem_collection_metadata

            metadata = await cop_dem_handler.get_collection_metadata()

            assert metadata["id"] == "cop-dem-glo-30-dged"
            assert metadata["title"] == "COP-DEM Global 30m DGED"
            assert metadata["item_count"] == 259200
            mock_get.assert_called_once_with("cop-dem-glo-30-dged")

    @pytest.mark.asyncio
    async def test_collection_id_determination(self, cop_dem_handler):
        """Test collection ID determination for different COP-DEM configurations."""
        # Test European products
        assert (
            cop_dem_handler.get_collection_id_for_configuration(
                resolution="10m", coverage="europe", format_type="dged"
            )
            == "cop-dem-eea-10-dged"
        )
        assert (
            cop_dem_handler.get_collection_id_for_configuration(
                resolution="10m", coverage="europe", format_type="insp"
            )
            == "cop-dem-eea-10-insp"
        )

        # Test Global products
        assert (
            cop_dem_handler.get_collection_id_for_configuration(
                resolution="30m", coverage="global", format_type="dged"
            )
            == "cop-dem-glo-30-dged"
        )
        assert (
            cop_dem_handler.get_collection_id_for_configuration(
                resolution="30m", coverage="global", format_type="dted"
            )
            == "cop-dem-glo-30-dted"
        )
        assert (
            cop_dem_handler.get_collection_id_for_configuration(
                resolution="90m", coverage="global", format_type="dged"
            )
            == "cop-dem-glo-90-dged"
        )
        assert (
            cop_dem_handler.get_collection_id_for_configuration(
                resolution="90m", coverage="global", format_type="dted"
            )
            == "cop-dem-glo-90-dted"
        )

        # Test reprocessed versions
        assert (
            cop_dem_handler.get_collection_id_for_configuration(
                resolution="30m",
                coverage="global",
                format_type="dged",
                reprocessed=True,
            )
            == "cop-dem-glo-30-dged-r"
        )

        # Test default fallback
        assert (
            cop_dem_handler.get_collection_id_for_configuration()
            == "cop-dem-glo-30-dged"
        )
