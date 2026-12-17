"""Microsoft Planetary Computer provider with SAS token signing."""

from typing import Any
import planetary_computer as pc

from mspc.providers.base import StacProvider


class PlanetaryComputerProvider(StacProvider):
    """Provider for Microsoft Planetary Computer STAC API.

    Handles SAS token signing required for downloading assets from
    Microsoft Planetary Computer's Azure Blob Storage.
    """

    def sign_items(self, items: Any) -> Any:
        """Sign STAC items with SAS tokens for Microsoft Planetary Computer.

        Uses the planetary_computer package to add SAS tokens to asset URLs
        so they can be accessed from Azure Blob Storage.

        Args:
            items: STAC items to sign (Item, ItemCollection, or list)

        Returns:
            Items with signed asset URLs
        """
        pc.sign_inplace(items)
        return items

    def get_default_endpoint(self) -> str:
        """Return Microsoft Planetary Computer STAC API endpoint.

        Returns:
            Microsoft Planetary Computer STAC API URL
        """
        return "https://planetarycomputer.microsoft.com/api/stac/v1"

    def get_name(self) -> str:
        """Return provider name.

        Returns:
            Provider name string
        """
        return "Microsoft Planetary Computer"
