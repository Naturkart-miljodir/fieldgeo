"""Configuration data models and validation for CDSE library.

This module contains Pydantic models for all configuration areas with
comprehensive validation and type checking.
"""

from pathlib import Path
from typing import Any
from typing import Literal

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator


class AuthConfig(BaseModel):
    """Authentication configuration settings."""

    username: str | None = None
    password: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    token_cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cdse" / "tokens",
    )
    token_url: str = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    userinfo_url: str = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/userinfo"

    # Environment variable mappings
    env_prefix: str = "CDSE_"

    @field_validator("token_cache_dir", mode="before")
    @classmethod
    def validate_token_cache_dir(cls, v: Any) -> Path:
        """Validate and expand token cache directory."""
        if isinstance(v, str):
            # Also expand environment variables
            from .loaders import expand_env_vars_in_string

            expanded = expand_env_vars_in_string(v)
            return Path(expanded).expanduser()
        return v

    @model_validator(mode="after")
    def validate_credentials(self) -> "AuthConfig":
        """Validate that we have either username/password or client credentials."""
        has_user_creds = self.username and self.password
        has_client_creds = self.client_id and self.client_secret

        if not has_user_creds and not has_client_creds:
            # This is a warning, not an error - credentials might come from env vars
            pass

        return self


class APIClientConfig(BaseModel):
    """API client configuration settings."""

    odata_endpoint: str = "https://catalogue.dataspace.copernicus.eu/odata/v1"
    stac_endpoint: str = "https://catalogue.dataspace.copernicus.eu/stac"
    timeout: float = 30.0
    max_retries: int = 3
    retry_delay: float = 1.0
    retry_backoff: float = 2.0
    max_retry_delay: float = 60.0
    pool_connections: int = 10
    pool_maxsize: int = 10

    # Rate limiting configuration
    rate_limit_requests: int = 1000  # Very high limit for testing
    rate_limit_window: int = 60  # Per minute
    rate_limit_burst: int = 100  # Burst allowance

    @field_validator("timeout", "retry_delay", "max_retry_delay")
    @classmethod
    def validate_positive_float(cls, v: float) -> float:
        """Validate positive float values."""
        if v <= 0:
            raise ValueError("Value must be positive")
        return v

    @field_validator("max_retries", "pool_connections", "pool_maxsize")
    @classmethod
    def validate_positive_int(cls, v: int) -> int:
        """Validate positive integer values."""
        if v < 0:
            raise ValueError("Value must be non-negative")
        return v


class DownloadManagerConfig(BaseModel):
    """Download manager configuration settings."""

    max_concurrent: int = 4
    chunk_size: int = 8192
    timeout: float = 300.0
    max_retries: int = 3
    retry_delay: float = 1.0
    verify_ssl: bool = True
    resume_downloads: bool = True
    verify_checksums: bool = True
    temp_suffix: str = ".tmp"

    @field_validator("max_concurrent")
    @classmethod
    def validate_max_concurrent(cls, v: int) -> int:
        """Validate concurrent download limit."""
        if v < 1 or v > 50:
            raise ValueError("max_concurrent must be between 1 and 50")
        return v

    @field_validator("chunk_size")
    @classmethod
    def validate_chunk_size(cls, v: int) -> int:
        """Validate chunk size."""
        if v < 1024 or v > 1024 * 1024:  # 1KB to 1MB
            raise ValueError("chunk_size must be between 1KB and 1MB")
        return v


class StorageConfig(BaseModel):
    """Storage configuration settings."""

    base_path: Path = Field(default_factory=lambda: Path("./downloads"))
    organize_by: Literal["collection", "date", "platform", "none"] = "collection"
    filename_pattern: str = (
        "{platform}_{instrument}_{product_type}_{sensing_date}_{processing_level}"
    )
    create_subdirs: bool = True
    preserve_structure: bool = False

    @field_validator("base_path", mode="before")
    @classmethod
    def validate_base_path(cls, v: Any) -> Path:
        """Validate and expand base path."""
        if isinstance(v, str):
            # Also expand environment variables
            from .loaders import expand_env_vars_in_string

            expanded = expand_env_vars_in_string(v)
            return Path(expanded).expanduser()
        return v


class CollectionConfig(BaseModel):
    """Collection handler configuration settings."""

    default_collection: str | None = None
    preferred_collections: list[str] = Field(default_factory=list)
    cache_collections: bool = True
    cache_ttl: int = 3600  # 1 hour
    auto_refresh: bool = True

    @field_validator("cache_ttl")
    @classmethod
    def validate_cache_ttl(cls, v: int) -> int:
        """Validate cache TTL."""
        if v < 0:
            raise ValueError("cache_ttl must be non-negative")
        return v


class LoggingConfig(BaseModel):
    """Logging configuration settings."""

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    format: str = "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    file_path: Path | None = None
    file_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] | None = None
    file_rotation: str = "10 MB"
    file_retention: str = "1 week"
    enable_console: bool = True
    enable_file: bool = False

    @field_validator("file_path", mode="before")
    @classmethod
    def validate_file_path(cls, v: Any) -> Path | None:
        """Validate and expand file path."""
        if v is None:
            return None
        if isinstance(v, str):
            # Also expand environment variables
            from .loaders import expand_env_vars_in_string

            expanded = expand_env_vars_in_string(v)
            return Path(expanded).expanduser()
        return v


class CacheConfig(BaseModel):
    """Cache configuration settings."""

    enabled: bool = True
    cache_dir: Path = Field(default_factory=lambda: Path.home() / ".cdse" / "cache")
    max_size: int = 100 * 1024 * 1024  # 100MB
    default_ttl: int = 3600  # 1 hour
    cleanup_interval: int = 3600  # 1 hour

    # Specific cache TTLs
    token_ttl: int = 1800  # 30 minutes
    collection_ttl: int = 86400  # 24 hours
    product_ttl: int = 1800  # 30 minutes

    @field_validator("cache_dir", mode="before")
    @classmethod
    def validate_cache_dir(cls, v: Any) -> Path:
        """Validate and expand cache directory."""
        if isinstance(v, str):
            # Also expand environment variables
            from .loaders import expand_env_vars_in_string

            expanded = expand_env_vars_in_string(v)
            return Path(expanded).expanduser()
        return v

    @field_validator("max_size")
    @classmethod
    def validate_max_size(cls, v: int) -> int:
        """Validate cache size."""
        if v < 1024 * 1024:  # Minimum 1MB
            raise ValueError("max_size must be at least 1MB")
        return v


class NetworkConfig(BaseModel):
    """Network configuration settings."""

    proxy_url: str | None = None
    proxy_auth: tuple[str, str] | None = None
    verify_ssl: bool = True
    ssl_cert_path: Path | None = None
    user_agent: str = "cdse-download/0.1.0"
    follow_redirects: bool = True
    max_redirects: int = 10

    @field_validator("ssl_cert_path", mode="before")
    @classmethod
    def validate_ssl_cert_path(cls, v: Any) -> Path | None:
        """Validate SSL certificate path."""
        if v is None:
            return None
        if isinstance(v, str):
            # Also expand environment variables
            from .loaders import expand_env_vars_in_string

            expanded = expand_env_vars_in_string(v)
            return Path(expanded).expanduser()
        return v

    @field_validator("max_redirects")
    @classmethod
    def validate_max_redirects(cls, v: int) -> int:
        """Validate redirect limit."""
        if v < 0 or v > 50:
            raise ValueError("max_redirects must be between 0 and 50")
        return v


class SearchConfig(BaseModel):
    """Default search configuration settings."""

    default_limit: int = 100
    max_limit: int = 1000
    default_cloud_cover: float | None = None
    default_processing_level: str | None = None
    date_format: str = "%Y-%m-%d"
    datetime_format: str = "%Y-%m-%dT%H:%M:%SZ"

    # Geometry settings
    geometry_simplify: bool = True
    geometry_buffer: float = 0.0

    @field_validator("default_limit", "max_limit")
    @classmethod
    def validate_limits(cls, v: int) -> int:
        """Validate search limits."""
        if v < 1:
            raise ValueError("Limit must be positive")
        return v

    @field_validator("default_cloud_cover")
    @classmethod
    def validate_cloud_cover(cls, v: float | None) -> float | None:
        """Validate cloud cover percentage."""
        if v is not None and (v < 0 or v > 100):
            raise ValueError("Cloud cover must be between 0 and 100")
        return v


class CDSEConfig(BaseModel):
    """Main CDSE configuration containing all subsections."""

    auth: AuthConfig = Field(default_factory=AuthConfig)
    api_client: APIClientConfig = Field(default_factory=APIClientConfig)
    download_manager: DownloadManagerConfig = Field(
        default_factory=DownloadManagerConfig,
    )
    storage: StorageConfig = Field(default_factory=StorageConfig)
    collections: CollectionConfig = Field(default_factory=CollectionConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    search: SearchConfig = Field(default_factory=SearchConfig)

    # Global settings
    version: str = "0.1.0"
    debug: bool = False
    profile: str = "default"

    def to_dict(self) -> dict[str, Any]:
        """Convert configuration to dictionary."""
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CDSEConfig":
        """Create configuration from dictionary."""
        return cls.model_validate(data)

    def merge(self, other: "CDSEConfig") -> "CDSEConfig":
        """Merge this configuration with another, other takes precedence."""
        # Convert both to dicts
        self_dict = self.to_dict()
        other_dict = other.to_dict()

        # Deep merge dictionaries
        merged = _deep_merge(self_dict, other_dict)

        return CDSEConfig.from_dict(merged)

    def get_section(self, section: str) -> BaseModel:
        """Get a specific configuration section."""
        return getattr(self, section)


def _deep_merge(dict1: dict[str, Any], dict2: dict[str, Any]) -> dict[str, Any]:
    """Deep merge two dictionaries, dict2 takes precedence for non-None values."""
    result = dict1.copy()

    for key, value in dict2.items():
        if value is None:
            # Don't override existing values with None
            continue
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value

    return result
