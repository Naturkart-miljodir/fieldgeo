"""Core data types for the CDSE download package.

This module contains all the core data types and models used throughout the
cdse-download package, including credentials, spatial/temporal extents,
products, assets, and collections.
"""

from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timedelta
from typing import Any


@dataclass
class CDSECredentials:
    """CDSE authentication credentials.

    Supports both username/password and OAuth2 client credentials flows.
    """

    username: str
    password: str
    client_id: str | None = None
    client_secret: str | None = None


@dataclass
class CDSETokenInfo:
    """CDSE OAuth2 token information.

    Contains access token and related metadata for API authentication.
    """

    access_token: str
    token_type: str
    expires_in: int
    refresh_token: str | None = None
    scope: str | None = None
    issued_at: datetime = field(default_factory=datetime.now)

    @property
    def is_expired(self) -> bool:
        """Check if the token is expired."""
        if self.expires_in <= 0:
            return True
        # Add safety margin of 5 minutes and enforce maximum cache time of 30 minutes
        effective_expires_in = min(self.expires_in, 1800)  # Max 30 minutes
        expiry_time = self.issued_at + timedelta(
            seconds=effective_expires_in - 300
        )  # 5 min safety margin
        return datetime.now() >= expiry_time

    @property
    def expires_at(self) -> datetime:
        """Get the expiration datetime of the token."""
        return self.issued_at + timedelta(seconds=self.expires_in)

    def to_dict(self) -> dict[str, Any]:
        """Convert token info to dictionary representation."""
        return {
            "access_token": self.access_token,
            "token_type": self.token_type,
            "expires_in": self.expires_in,
            "refresh_token": self.refresh_token,
            "scope": self.scope,
            "issued_at": self.issued_at.isoformat(),
            "is_expired": self.is_expired,
            "expires_at": self.expires_at.isoformat(),
        }


@dataclass
class BoundingBox:
    """Spatial bounding box with coordinate system support.

    Represents a rectangular geographic extent with optional CRS specification.
    Coordinates are in the order: west, south, east, north.
    """

    west: float
    south: float
    east: float
    north: float
    crs: str = "EPSG:4326"

    def __post_init__(self) -> None:
        """Validate bounding box coordinates."""
        if self.west >= self.east:
            raise ValueError("West coordinate must be less than east coordinate")
        if self.south >= self.north:
            raise ValueError("South coordinate must be less than north coordinate")

    def to_list(self) -> list[float]:
        """Convert bounding box to a list of coordinates."""
        return [self.west, self.south, self.east, self.north]

    def to_dict(self) -> dict[str, float]:
        """Convert bounding box to a dictionary."""
        return {
            "west": self.west,
            "south": self.south,
            "east": self.east,
            "north": self.north,
        }

    @classmethod
    def from_geopackage(cls, geopackage_path: str) -> "BoundingBox":
        """Create BoundingBox from geopackage total bounds.

        Args:
            geopackage_path: Path to the geopackage file

        Returns:
            BoundingBox object representing the total bounds

        Raises:
            ImportError: If geopackage utilities are not available
            FileNotFoundError: If geopackage file doesn't exist
            ValueError: If geopackage is empty or has no valid geometry
        """
        try:
            # Import here to avoid circular imports and handle missing dependencies
            from cdse_download.utils.geopackage import extract_bounds_from_geopackage

            return extract_bounds_from_geopackage(geopackage_path)
        except ImportError as e:
            raise ImportError(
                "Geopackage support requires geopandas. "
                "Install with: pip install geopandas"
            ) from e


@dataclass
class TemporalExtent:
    """Temporal extent with start and end datetime.

    Represents a time period for filtering and querying data.
    """

    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        """Validate temporal extent."""
        if self.start >= self.end:
            raise ValueError("Start datetime must be before end datetime")

    def to_dict(self) -> dict[str, str]:
        """Convert temporal extent to dictionary with ISO format strings."""
        return {"start": self.start.isoformat(), "end": self.end.isoformat()}


@dataclass
class CDSEAsset:
    """CDSE data asset representing a downloadable file or resource.

    Assets are individual files or resources associated with a product,
    such as data files, metadata files, or thumbnails.
    """

    href: str
    title: str
    media_type: str
    file_size: int | None = None
    checksum: str | None = None
    roles: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert asset to dictionary representation."""
        return {
            "href": self.href,
            "title": self.title,
            "media_type": self.media_type,
            "file_size": self.file_size,
            "checksum": self.checksum,
            "roles": self.roles,
        }


@dataclass
class CDSEProduct:
    """CDSE data product representing a complete dataset.

    Products are the main data units in CDSE, containing metadata,
    geometry, and associated assets for download.
    """

    id: str
    collection: str
    title: str
    description: str
    geometry: dict[str, Any]
    properties: dict[str, Any]
    assets: dict[str, CDSEAsset]
    download_url: str
    file_size: int
    checksum: str | None
    processing_level: str
    platform: str
    instrument: str
    product_type: str
    sensing_time: datetime

    def get_main_asset(self) -> CDSEAsset | None:
        """Get the main data asset for this product."""
        # Look for common main asset roles
        main_roles = ["data", "overview", "thumbnail"]
        for role in main_roles:
            for asset in self.assets.values():
                if role in asset.roles:
                    return asset

        # If no main asset found, return the first asset
        return next(iter(self.assets.values())) if self.assets else None

    def get_assets_by_role(self, role: str) -> list[CDSEAsset]:
        """Get all assets with a specific role."""
        return [asset for asset in self.assets.values() if role in asset.roles]

    def to_dict(self) -> dict[str, Any]:
        """Convert product to dictionary representation."""
        return {
            "id": self.id,
            "collection": self.collection,
            "title": self.title,
            "description": self.description,
            "geometry": self.geometry,
            "properties": self.properties,
            "assets": {key: asset.to_dict() for key, asset in self.assets.items()},
            "download_url": self.download_url,
            "file_size": self.file_size,
            "checksum": self.checksum,
            "processing_level": self.processing_level,
            "platform": self.platform,
            "instrument": self.instrument,
            "product_type": self.product_type,
            "sensing_time": self.sensing_time.isoformat(),
        }


@dataclass
class CDSECollection:
    """CDSE data collection representing a group of related products.

    Collections define the metadata schema and characteristics of
    a group of related data products, such as Sentinel-2 or Landsat.
    """

    id: str
    title: str
    description: str
    extent: dict[str, Any]
    license: str
    providers: list[dict[str, Any]]
    summaries: dict[str, Any]
    item_count: int | None = None

    def get_spatial_extent(self) -> BoundingBox | None:
        """Extract spatial extent as BoundingBox if available."""
        try:
            spatial = self.extent.get("spatial", {})
            if spatial.get("bbox"):
                bbox = spatial["bbox"][0]  # First bbox in list
                if len(bbox) >= 4:
                    return BoundingBox(
                        west=bbox[0],
                        south=bbox[1],
                        east=bbox[2],
                        north=bbox[3],
                    )
        except (KeyError, IndexError, TypeError):
            pass
        return None

    def get_temporal_extent(self) -> TemporalExtent | None:
        """Extract temporal extent as TemporalExtent if available."""
        try:
            temporal = self.extent.get("temporal", {})
            if temporal.get("interval"):
                interval = temporal["interval"][0]  # First interval in list
                if len(interval) >= 2 and interval[0] and interval[1]:
                    return TemporalExtent(
                        start=datetime.fromisoformat(interval[0]),
                        end=datetime.fromisoformat(interval[1]),
                    )
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        return None

    def to_dict(self) -> dict[str, Any]:
        """Convert collection to dictionary representation."""
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "extent": self.extent,
            "license": self.license,
            "providers": self.providers,
            "summaries": self.summaries,
            "item_count": self.item_count,
        }


@dataclass
class DownloadInfo:
    """Download information for a product or asset.

    Contains metadata needed to download and validate a file.
    """

    url: str
    filename: str
    file_size: int
    checksum: str | None = None
    checksum_algorithm: str | None = None
    content_type: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert download info to dictionary representation."""
        return {
            "url": self.url,
            "filename": self.filename,
            "file_size": self.file_size,
            "checksum": self.checksum,
            "checksum_algorithm": self.checksum_algorithm,
            "content_type": self.content_type,
        }


@dataclass
class StorageConfig:
    """Configuration for data storage and organization.

    Defines how downloaded files should be organized and stored.
    """

    base_path: str
    organize_by: str = "collection"  # collection, date, platform
    filename_pattern: str = (
        "{platform}_{instrument}_{product_type}_{sensing_date}_{processing_level}"
    )
    create_subdirs: bool = True
    verify_checksums: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Convert storage config to dictionary representation."""
        return {
            "base_path": self.base_path,
            "organize_by": self.organize_by,
            "filename_pattern": self.filename_pattern,
            "create_subdirs": self.create_subdirs,
            "verify_checksums": self.verify_checksums,
        }


@dataclass
class DownloadStats:
    """Download session statistics.

    Contains metrics and progress information for download operations.
    """

    session_id: str
    total_products: int
    completed_products: int
    failed_products: int
    total_bytes: int
    downloaded_bytes: int
    start_time: datetime
    end_time: datetime | None = None
    average_speed: float = 0.0  # bytes per second
    estimated_completion: datetime | None = None

    @property
    def progress_percent(self) -> float:
        """Calculate download progress as percentage."""
        if self.total_bytes == 0:
            return 0.0
        return (self.downloaded_bytes / self.total_bytes) * 100

    @property
    def is_complete(self) -> bool:
        """Check if download session is complete."""
        return self.completed_products + self.failed_products == self.total_products

    def to_dict(self) -> dict[str, Any]:
        """Convert stats to dictionary representation."""
        return {
            "session_id": self.session_id,
            "total_products": self.total_products,
            "completed_products": self.completed_products,
            "failed_products": self.failed_products,
            "total_bytes": self.total_bytes,
            "downloaded_bytes": self.downloaded_bytes,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "average_speed": self.average_speed,
            "estimated_completion": self.estimated_completion.isoformat()
            if self.estimated_completion
            else None,
            "progress_percent": self.progress_percent,
            "is_complete": self.is_complete,
        }


@dataclass
class DownloadError:
    """Download error information.

    Represents an error that occurred during download operations.
    """

    product_id: str
    error_type: str
    error_message: str
    timestamp: datetime
    retry_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert error to dictionary representation."""
        return {
            "product_id": self.product_id,
            "error_type": self.error_type,
            "error_message": self.error_message,
            "timestamp": self.timestamp.isoformat(),
            "retry_count": self.retry_count,
        }
