"""STAC response parsing utilities.

This module provides utilities for parsing STAC API responses into
structured data models.
"""

from typing import Any

from cdse_download.exceptions import CDSESTACError
from cdse_download.models.stac import STACAsset
from cdse_download.models.stac import STACCollection
from cdse_download.models.stac import STACCollectionsResponse
from cdse_download.models.stac import STACConformance
from cdse_download.models.stac import STACExtent
from cdse_download.models.stac import STACItem
from cdse_download.models.stac import STACItemCollection
from cdse_download.models.stac import STACLandingPage
from cdse_download.models.stac import STACLink
from cdse_download.models.stac import STACProvider


class STACResponseParser:
    """Parser for STAC API responses."""

    @staticmethod
    def parse_landing_page(data: dict[str, Any]) -> STACLandingPage:
        """Parse STAC landing page response.

        Args:
            data: Raw response data

        Returns:
            Parsed landing page object

        Raises:
            CDSESTACError: If response format is invalid
        """
        try:
            links = [
                STACResponseParser.parse_link(link) for link in data.get("links", [])
            ]
            return STACLandingPage(
                id=data["id"],
                title=data["title"],
                description=data["description"],
                stac_version=data["stac_version"],
                conforms_to=data["conformsTo"],
                links=links,
                stac_extensions=data.get("stac_extensions", []),
            )
        except Exception as e:
            raise CDSESTACError(f"Failed to parse landing page: {e}") from e

    @staticmethod
    def parse_conformance(data: dict[str, Any]) -> STACConformance:
        """Parse STAC conformance response.

        Args:
            data: Raw response data

        Returns:
            Parsed conformance object

        Raises:
            CDSESTACError: If response format is invalid
        """
        try:
            return STACConformance(conforms_to=data["conformsTo"])
        except Exception as e:
            raise CDSESTACError(f"Failed to parse conformance: {e}") from e

    @staticmethod
    def parse_collections_response(data: dict[str, Any]) -> STACCollectionsResponse:
        """Parse STAC collections response.

        Args:
            data: Raw response data

        Returns:
            Parsed collections response

        Raises:
            CDSESTACError: If response format is invalid
        """
        try:
            collections = [
                STACResponseParser.parse_collection(collection)
                for collection in data.get("collections", [])
            ]
            links = [
                STACResponseParser.parse_link(link) for link in data.get("links", [])
            ]
            return STACCollectionsResponse(
                collections=collections,
                links=links,
                context=data.get("context", {}),
            )
        except Exception as e:
            raise CDSESTACError(f"Failed to parse collections response: {e}") from e

    @staticmethod
    def parse_collection(data: dict[str, Any]) -> STACCollection:
        """Parse STAC collection data.

        Args:
            data: Raw collection data

        Returns:
            Parsed collection object

        Raises:
            CDSESTACError: If collection format is invalid
        """
        try:
            # Parse extent
            extent_data = data["extent"]
            extent = STACExtent(
                spatial=extent_data["spatial"],
                temporal=extent_data["temporal"],
            )

            # Parse links
            links = [
                STACResponseParser.parse_link(link) for link in data.get("links", [])
            ]

            # Parse providers
            providers = [
                STACProvider(
                    name=provider["name"],
                    description=provider.get("description"),
                    roles=provider.get("roles", []),
                    url=provider.get("url"),
                )
                for provider in data.get("providers", [])
            ]

            return STACCollection(
                id=data["id"],
                type=data["type"],
                title=data["title"],
                description=data["description"],
                stac_version=data["stac_version"],
                extent=extent,
                license=data["license"],
                links=links,
                providers=providers,
                summaries=data.get("summaries", {}),
                stac_extensions=data.get("stac_extensions", []),
                keywords=data.get("keywords", []),
                item_count=data.get("item_count"),
            )
        except Exception as e:
            raise CDSESTACError(f"Failed to parse collection: {e}") from e

    @staticmethod
    def parse_item_collection(data: dict[str, Any]) -> STACItemCollection:
        """Parse STAC item collection response.

        Args:
            data: Raw response data

        Returns:
            Parsed item collection

        Raises:
            CDSESTACError: If response format is invalid
        """
        try:
            features = [
                STACResponseParser.parse_item(item) for item in data.get("features", [])
            ]
            links = [
                STACResponseParser.parse_link(link) for link in data.get("links", [])
            ]
            return STACItemCollection(
                type=data["type"],
                features=features,
                links=links,
                context=data.get("context", {}),
                bbox=data.get("bbox"),
            )
        except Exception as e:
            raise CDSESTACError(f"Failed to parse item collection: {e}") from e

    @staticmethod
    def parse_item(data: dict[str, Any]) -> STACItem:
        """Parse STAC item data.

        Args:
            data: Raw item data

        Returns:
            Parsed item object

        Raises:
            CDSESTACError: If item format is invalid
        """
        try:
            # Parse assets
            assets = {}
            for key, asset_data in data.get("assets", {}).items():
                assets[key] = STACAsset(
                    href=asset_data["href"],
                    type=asset_data.get("type"),
                    title=asset_data.get("title"),
                    description=asset_data.get("description"),
                    roles=asset_data.get("roles", []),
                    file_size=asset_data.get("file:size"),
                    checksum=asset_data.get("file:checksum"),
                    additional_properties={
                        k: v
                        for k, v in asset_data.items()
                        if k
                        not in [
                            "href",
                            "type",
                            "title",
                            "description",
                            "roles",
                            "file:size",
                            "file:checksum",
                        ]
                    },
                )

            # Parse links
            links = [
                STACResponseParser.parse_link(link) for link in data.get("links", [])
            ]

            return STACItem(
                id=data["id"],
                type=data["type"],
                geometry=data["geometry"],
                bbox=data["bbox"],
                properties=data["properties"],
                assets=assets,
                collection=data.get("collection"),
                links=links,
                stac_version=data.get("stac_version", "1.0.0"),
                stac_extensions=data.get("stac_extensions", []),
            )
        except Exception as e:
            raise CDSESTACError(f"Failed to parse item: {e}") from e

    @staticmethod
    def parse_link(data: dict[str, Any]) -> STACLink:
        """Parse STAC link data.

        Args:
            data: Raw link data

        Returns:
            Parsed link object

        Raises:
            CDSESTACError: If link format is invalid
        """
        try:
            return STACLink(
                href=data["href"],
                rel=data["rel"],
                type=data.get("type"),
                title=data.get("title"),
                templated=data.get("templated", False),
            )
        except Exception as e:
            raise CDSESTACError(f"Failed to parse link: {e}") from e


# Convenience functions for direct parsing
def parse_landing_page(data: dict[str, Any]) -> STACLandingPage:
    """Parse STAC landing page response.

    Args:
        data: Raw response data

    Returns:
        Parsed landing page object

    Raises:
        CDSESTACError: If response format is invalid
    """
    return STACResponseParser.parse_landing_page(data)


def parse_conformance(data: dict[str, Any]) -> STACConformance:
    """Parse STAC conformance response.

    Args:
        data: Raw response data

    Returns:
        Parsed conformance object

    Raises:
        CDSESTACError: If response format is invalid
    """
    return STACResponseParser.parse_conformance(data)


def parse_collections_response(data: dict[str, Any]) -> STACCollectionsResponse:
    """Parse STAC collections response.

    Args:
        data: Raw response data

    Returns:
        Parsed collections response

    Raises:
        CDSESTACError: If response format is invalid
    """
    return STACResponseParser.parse_collections_response(data)


def parse_collection(data: dict[str, Any]) -> STACCollection:
    """Parse STAC collection data.

    Args:
        data: Raw collection data

    Returns:
        Parsed collection object

    Raises:
        CDSESTACError: If collection format is invalid
    """
    return STACResponseParser.parse_collection(data)


def parse_item_collection(data: dict[str, Any]) -> STACItemCollection:
    """Parse STAC item collection response.

    Args:
        data: Raw response data

    Returns:
        Parsed item collection

    Raises:
        CDSESTACError: If response format is invalid
    """
    return STACResponseParser.parse_item_collection(data)


def parse_item(data: dict[str, Any]) -> STACItem:
    """Parse STAC item data.

    Args:
        data: Raw item data

    Returns:
        Parsed item object

    Raises:
        CDSESTACError: If item format is invalid
    """
    return STACResponseParser.parse_item(data)


def parse_link(data: dict[str, Any]) -> STACLink:
    """Parse STAC link data.

    Args:
        data: Raw link data

    Returns:
        Parsed link object

    Raises:
        CDSESTACError: If link format is invalid
    """
    return STACResponseParser.parse_link(data)
