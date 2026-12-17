"""Base class for STAC providers."""

from abc import ABC, abstractmethod
from typing import Any


class StacProvider(ABC):
    """Abstract base class for STAC providers.

    Each provider implements authentication/signing logic specific to their STAC API.
    """

    @abstractmethod
    def sign_items(self, items: Any) -> Any:
        """Sign STAC items if authentication is needed.

        Args:
            items: STAC items (Item, ItemCollection, or list) to sign

        Returns:
            Signed items (same type as input)
        """
        pass

    @abstractmethod
    def get_default_endpoint(self) -> str:
        """Return the default STAC API endpoint URL for this provider.

        Returns:
            Default endpoint URL string
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Return human-readable name of this provider.

        Returns:
            Provider name string
        """
        pass
