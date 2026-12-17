"""Generic STAC provider for public APIs without authentication."""

from typing import Any

from mspc.providers.base import StacProvider


class GenericProvider(StacProvider):
    """Generic provider for public STAC APIs.

    Used for STAC APIs that don't require authentication or special signing,
    including USGS Astrogeology and other public catalogs.
    """

    def __init__(self, endpoint: str):
        """Initialize generic provider with endpoint.

        Args:
            endpoint: STAC API endpoint URL
        """
        self.endpoint = endpoint

    def sign_items(self, items: Any) -> Any:
        """No-op signing for public APIs.

        Generic provider doesn't modify items since public STAC APIs
        don't require authentication or URL signing.

        Args:
            items: STAC items (unchanged)

        Returns:
            Same items unchanged
        """
        return items

    def get_default_endpoint(self) -> str:
        """Return the configured endpoint.

        Returns:
            Endpoint URL provided during initialization
        """
        return self.endpoint

    def get_name(self) -> str:
        """Return provider name with endpoint.

        Returns:
            Provider name including endpoint URL
        """
        return f"Generic STAC ({self.endpoint})"
