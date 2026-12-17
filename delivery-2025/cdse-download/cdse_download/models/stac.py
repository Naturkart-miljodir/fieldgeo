"""STAC-specific data models for CDSE (Copernicus Data Space Ecosystem) API.

This module provides data models for STAC (SpatioTemporal Asset Catalog) entities
including catalogs, collections, items, and assets. It follows the STAC specification
v1.0+ and integrates with the existing CDSE type system.
"""

from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from typing import Any

from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEAsset
from cdse_download.models.types import TemporalExtent


@dataclass
class STACLink:
    """STAC Link object representing relationships between STAC entities."""

    href: str
    rel: str
    type: str | None = None
    title: str | None = None
    templated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Convert link to dictionary representation."""
        result = {
            "href": self.href,
            "rel": self.rel,
        }
        if self.type:
            result["type"] = self.type
        if self.title:
            result["title"] = self.title
        if self.templated:
            result["templated"] = self.templated
        return result


@dataclass
class STACProvider:
    """STAC Provider object representing data providers."""

    name: str
    description: str | None = None
    roles: list[str] = field(default_factory=list)
    url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert provider to dictionary representation."""
        result = {"name": self.name}
        if self.description:
            result["description"] = self.description
        if self.roles:
            result["roles"] = self.roles
        if self.url:
            result["url"] = self.url
        return result


@dataclass
class STACExtent:
    """STAC Extent object representing spatial and temporal extents."""

    spatial: dict[str, Any]
    temporal: dict[str, Any]

    def get_spatial_extent(self) -> BoundingBox | None:
        """Extract spatial extent as BoundingBox if available."""
        try:
            bbox = self.spatial.get("bbox")
            if bbox and len(bbox) > 0:
                coords = bbox[0]  # First bbox in list
                if len(coords) >= 4:
                    return BoundingBox(
                        west=coords[0],
                        south=coords[1],
                        east=coords[2],
                        north=coords[3],
                    )
        except (KeyError, IndexError, TypeError):
            pass
        return None

    def get_temporal_extent(self) -> TemporalExtent | None:
        """Extract temporal extent as TemporalExtent if available."""
        try:
            interval = self.temporal.get("interval")
            if interval and len(interval) > 0:
                time_range = interval[0]  # First interval in list
                if len(time_range) >= 2 and time_range[0] and time_range[1]:
                    start = datetime.fromisoformat(time_range[0])
                    end = datetime.fromisoformat(time_range[1])
                    return TemporalExtent(start=start, end=end)
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        return None

    def to_dict(self) -> dict[str, Any]:
        """Convert extent to dictionary representation."""
        return {
            "spatial": self.spatial,
            "temporal": self.temporal,
        }


@dataclass
class STACCatalog:
    """STAC Catalog object representing a collection of STAC entities."""

    id: str
    type: str
    title: str
    description: str
    stac_version: str
    links: list[STACLink] = field(default_factory=list)
    stac_extensions: list[str] = field(default_factory=list)
    conforms_to: list[str] = field(default_factory=list)

    def get_child_links(self) -> list[STACLink]:
        """Get all child links from this catalog."""
        return [link for link in self.links if link.rel == "child"]

    def get_item_links(self) -> list[STACLink]:
        """Get all item links from this catalog."""
        return [link for link in self.links if link.rel == "item"]

    def get_collection_links(self) -> list[STACLink]:
        """Get all collection links from this catalog."""
        return [link for link in self.links if link.rel == "collection"]

    def to_dict(self) -> dict[str, Any]:
        """Convert catalog to dictionary representation."""
        result = {
            "id": self.id,
            "type": self.type,
            "title": self.title,
            "description": self.description,
            "stac_version": self.stac_version,
            "links": [link.to_dict() for link in self.links],
        }
        if self.stac_extensions:
            result["stac_extensions"] = self.stac_extensions
        if self.conforms_to:
            result["conformsTo"] = self.conforms_to
        return result


@dataclass
class STACCollection:
    """STAC Collection object representing a collection of STAC items."""

    id: str
    type: str
    title: str
    description: str
    stac_version: str
    extent: STACExtent
    license: str
    links: list[STACLink] = field(default_factory=list)
    providers: list[STACProvider] = field(default_factory=list)
    summaries: dict[str, Any] = field(default_factory=dict)
    stac_extensions: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    item_count: int | None = None

    def get_self_link(self) -> STACLink | None:
        """Get self link for this collection."""
        return next((link for link in self.links if link.rel == "self"), None)

    def get_parent_link(self) -> STACLink | None:
        """Get parent link for this collection."""
        return next((link for link in self.links if link.rel == "parent"), None)

    def get_root_link(self) -> STACLink | None:
        """Get root link for this collection."""
        return next((link for link in self.links if link.rel == "root"), None)

    def get_items_link(self) -> STACLink | None:
        """Get items link for this collection."""
        return next((link for link in self.links if link.rel == "items"), None)

    def to_dict(self) -> dict[str, Any]:
        """Convert collection to dictionary representation."""
        result = {
            "id": self.id,
            "type": self.type,
            "title": self.title,
            "description": self.description,
            "stac_version": self.stac_version,
            "extent": self.extent.to_dict(),
            "license": self.license,
            "links": [link.to_dict() for link in self.links],
            "providers": [provider.to_dict() for provider in self.providers],
            "summaries": self.summaries,
        }
        if self.stac_extensions:
            result["stac_extensions"] = self.stac_extensions
        if self.keywords:
            result["keywords"] = self.keywords
        if self.item_count is not None:
            result["item_count"] = self.item_count
        return result


@dataclass
class STACAsset:
    """STAC Asset object representing a downloadable resource."""

    href: str
    type: str | None = None
    title: str | None = None
    description: str | None = None
    roles: list[str] = field(default_factory=list)
    file_size: int | None = None
    checksum: str | None = None
    additional_properties: dict[str, Any] = field(default_factory=dict)

    def to_cdse_asset(self) -> CDSEAsset:
        """Convert to CDSEAsset for compatibility."""
        return CDSEAsset(
            href=self.href,
            title=self.title or "",
            media_type=self.type or "",
            file_size=self.file_size,
            checksum=self.checksum,
            roles=self.roles,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert asset to dictionary representation."""
        result = {"href": self.href}
        if self.type:
            result["type"] = self.type
        if self.title:
            result["title"] = self.title
        if self.description:
            result["description"] = self.description
        if self.roles:
            result["roles"] = self.roles
        if self.file_size is not None:
            result["file:size"] = self.file_size
        if self.checksum:
            result["file:checksum"] = self.checksum
        # Add additional properties
        result.update(self.additional_properties)
        return result


@dataclass
class STACItem:
    """STAC Item object representing a single spatiotemporal asset."""

    id: str
    type: str
    geometry: dict[str, Any]
    bbox: list[float]
    properties: dict[str, Any]
    assets: dict[str, STACAsset]
    collection: str | None = None
    links: list[STACLink] = field(default_factory=list)
    stac_version: str = "1.0.0"
    stac_extensions: list[str] = field(default_factory=list)

    def get_datetime(self) -> datetime | None:
        """Get the datetime property from the item."""
        dt_str = self.properties.get("datetime")
        if dt_str:
            try:
                return datetime.fromisoformat(dt_str)
            except ValueError:
                pass
        return None

    def get_start_datetime(self) -> datetime | None:
        """Get the start datetime property from the item."""
        dt_str = self.properties.get("start_datetime")
        if dt_str:
            try:
                return datetime.fromisoformat(dt_str)
            except ValueError:
                pass
        return None

    def get_end_datetime(self) -> datetime | None:
        """Get the end datetime property from the item."""
        dt_str = self.properties.get("end_datetime")
        if dt_str:
            try:
                return datetime.fromisoformat(dt_str)
            except ValueError:
                pass
        return None

    def get_bounding_box(self) -> BoundingBox | None:
        """Get the bounding box as a BoundingBox object."""
        if self.bbox and len(self.bbox) >= 4:
            return BoundingBox(
                west=self.bbox[0],
                south=self.bbox[1],
                east=self.bbox[2],
                north=self.bbox[3],
            )
        return None

    def get_assets_by_role(self, role: str) -> list[STACAsset]:
        """Get all assets with a specific role."""
        return [asset for asset in self.assets.values() if role in asset.roles]

    def get_main_asset(self) -> STACAsset | None:
        """Get the main data asset for this item."""
        # Look for common main asset roles
        main_roles = ["data", "overview", "thumbnail"]
        for role in main_roles:
            assets = self.get_assets_by_role(role)
            if assets:
                return assets[0]

        # If no main asset found, return the first asset
        return next(iter(self.assets.values())) if self.assets else None

    def get_self_link(self) -> STACLink | None:
        """Get self link for this item."""
        return next((link for link in self.links if link.rel == "self"), None)

    def get_collection_link(self) -> STACLink | None:
        """Get collection link for this item."""
        return next((link for link in self.links if link.rel == "collection"), None)

    def to_dict(self) -> dict[str, Any]:
        """Convert item to dictionary representation."""
        result = {
            "id": self.id,
            "type": self.type,
            "geometry": self.geometry,
            "bbox": self.bbox,
            "properties": self.properties,
            "assets": {key: asset.to_dict() for key, asset in self.assets.items()},
            "links": [link.to_dict() for link in self.links],
            "stac_version": self.stac_version,
        }
        if self.collection:
            result["collection"] = self.collection
        if self.stac_extensions:
            result["stac_extensions"] = self.stac_extensions
        return result


@dataclass
class STACItemCollection:
    """STAC Item Collection object representing a collection of STAC items."""

    type: str
    features: list[STACItem]
    links: list[STACLink] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)
    bbox: list[float] | None = None

    def get_next_link(self) -> STACLink | None:
        """Get next link for pagination."""
        return next((link for link in self.links if link.rel == "next"), None)

    def get_prev_link(self) -> STACLink | None:
        """Get previous link for pagination."""
        return next((link for link in self.links if link.rel == "prev"), None)

    def get_self_link(self) -> STACLink | None:
        """Get self link for this collection."""
        return next((link for link in self.links if link.rel == "self"), None)

    def to_dict(self) -> dict[str, Any]:
        """Convert item collection to dictionary representation."""
        result = {
            "type": self.type,
            "features": [item.to_dict() for item in self.features],
            "links": [link.to_dict() for link in self.links],
        }
        if self.context:
            result["context"] = self.context
        if self.bbox:
            result["bbox"] = self.bbox
        return result


@dataclass
class STACSearchQuery:
    """STAC API search query parameters."""

    collections: list[str] | None = None
    ids: list[str] | None = None
    bbox: list[float] | None = None
    intersects: dict[str, Any] | None = None
    datetime: str | None = None
    start_datetime: str | None = None
    end_datetime: str | None = None
    query: dict[str, Any] | None = None
    filter: dict[str, Any] | None = None
    sortby: list[dict[str, Any]] | None = None
    fields: dict[str, Any] | None = None
    limit: int | None = None
    offset: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert search query to dictionary representation."""
        result = {}
        if self.collections:
            result["collections"] = self.collections
        if self.ids:
            result["ids"] = self.ids
        if self.bbox:
            result["bbox"] = self.bbox
        if self.intersects:
            result["intersects"] = self.intersects
        if self.datetime:
            result["datetime"] = self.datetime
        if self.start_datetime:
            result["start_datetime"] = self.start_datetime
        if self.end_datetime:
            result["end_datetime"] = self.end_datetime
        if self.query:
            result["query"] = self.query
        if self.filter:
            result["filter"] = self.filter
        if self.sortby:
            result["sortby"] = self.sortby
        if self.fields:
            result["fields"] = self.fields
        if self.limit is not None:
            result["limit"] = self.limit
        if self.offset is not None:
            result["offset"] = self.offset
        return result


@dataclass
class STACCollectionsResponse:
    """STAC Collections response object."""

    collections: list[STACCollection]
    links: list[STACLink] = field(default_factory=list)
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert collections response to dictionary representation."""
        return {
            "collections": [collection.to_dict() for collection in self.collections],
            "links": [link.to_dict() for link in self.links],
            "context": self.context,
        }


@dataclass
class STACConformance:
    """STAC Conformance object representing API conformance."""

    conforms_to: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Convert conformance to dictionary representation."""
        return {"conformsTo": self.conforms_to}


@dataclass
class STACLandingPage:
    """STAC Landing Page object representing the API root."""

    id: str
    title: str
    description: str
    stac_version: str
    conforms_to: list[str]
    links: list[STACLink] = field(default_factory=list)
    stac_extensions: list[str] = field(default_factory=list)

    def get_data_link(self) -> STACLink | None:
        """Get data link for accessing collections."""
        return next((link for link in self.links if link.rel == "data"), None)

    def get_search_link(self) -> STACLink | None:
        """Get search link for STAC API search."""
        return next((link for link in self.links if link.rel == "search"), None)

    def get_conformance_link(self) -> STACLink | None:
        """Get conformance link for API conformance."""
        return next((link for link in self.links if link.rel == "conformance"), None)

    def to_dict(self) -> dict[str, Any]:
        """Convert landing page to dictionary representation."""
        result = {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "stac_version": self.stac_version,
            "conformsTo": self.conforms_to,
            "links": [link.to_dict() for link in self.links],
        }
        if self.stac_extensions:
            result["stac_extensions"] = self.stac_extensions
        return result
