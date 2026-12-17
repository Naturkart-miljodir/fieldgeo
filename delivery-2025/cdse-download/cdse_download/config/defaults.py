"""Default configuration values for CDSE library.

This module provides default configurations and configuration templates
for different use cases and environments.
"""

from pathlib import Path
import tempfile
from typing import Any

from .settings import CDSEConfig


def get_default_config() -> CDSEConfig:
    """Get the default CDSE configuration.

    Returns:
        Default configuration instance
    """
    return CDSEConfig()


def get_development_config() -> CDSEConfig:
    """Get development environment configuration.

    Returns:
        Development configuration with debug enabled and verbose logging
    """
    config = CDSEConfig()

    # Development-specific overrides
    config.debug = True
    config.profile = "development"

    # More verbose logging
    config.logging.level = "DEBUG"
    config.logging.enable_file = True
    config.logging.file_path = Path("./logs/cdse-debug.log")

    # Smaller cache and more aggressive cleanup
    config.cache.max_size = 50 * 1024 * 1024  # 50MB
    config.cache.cleanup_interval = 1800  # 30 minutes

    # Conservative download settings
    config.download_manager.max_concurrent = 2
    config.download_manager.timeout = 60.0

    # Enable all verification
    config.download_manager.verify_checksums = True
    config.network.verify_ssl = True

    return config


def get_production_config() -> CDSEConfig:
    """Get production environment configuration.

    Returns:
        Production configuration optimized for performance and reliability
    """
    config = CDSEConfig()

    # Production-specific overrides
    config.debug = False
    config.profile = "production"

    # Production logging
    config.logging.level = "INFO"
    config.logging.enable_file = True
    config.logging.file_path = Path("/var/log/cdse/cdse.log")
    config.logging.file_rotation = "50 MB"
    config.logging.file_retention = "30 days"

    # Optimized cache settings
    config.cache.max_size = 500 * 1024 * 1024  # 500MB
    config.cache.cleanup_interval = 7200  # 2 hours

    # Optimized download settings
    config.download_manager.max_concurrent = 8
    config.download_manager.chunk_size = 64 * 1024  # 64KB chunks
    config.download_manager.timeout = 600.0  # 10 minutes

    # Extended retry settings
    config.api_client.max_retries = 5
    config.api_client.max_retry_delay = 120.0
    config.download_manager.max_retries = 5

    return config


def get_minimal_config() -> CDSEConfig:
    """Get minimal configuration for lightweight usage.

    Returns:
        Minimal configuration with caching and logging disabled
    """
    config = CDSEConfig()

    # Minimal overrides
    config.profile = "minimal"

    # Disable caching
    config.cache.enabled = False

    # Minimal logging
    config.logging.level = "WARNING"
    config.logging.enable_file = False

    # Conservative settings
    config.download_manager.max_concurrent = 1
    config.api_client.pool_connections = 1
    config.api_client.pool_maxsize = 1

    return config


def get_testing_config() -> CDSEConfig:
    """Get configuration for testing environments.

    Returns:
        Testing configuration with short timeouts and temp directories
    """
    config = CDSEConfig()

    # Testing-specific overrides
    config.debug = True
    config.profile = "testing"

    # Use secure temporary directories
    temp_dir = Path(tempfile.gettempdir())
    config.storage.base_path = temp_dir / "cdse-test-downloads"
    config.cache.cache_dir = temp_dir / "cdse-test-cache"
    config.auth.token_cache_dir = temp_dir / "cdse-test-tokens"

    # Short timeouts for faster tests
    config.api_client.timeout = 5.0
    config.download_manager.timeout = 10.0

    # Minimal cache
    config.cache.max_size = 10 * 1024 * 1024  # 10MB
    config.cache.default_ttl = 60  # 1 minute
    config.cache.cleanup_interval = 300  # 5 minutes

    # Conservative download settings
    config.download_manager.max_concurrent = 1
    config.download_manager.chunk_size = 4096  # 4KB

    # Disable SSL verification for testing
    config.network.verify_ssl = False

    return config


def get_high_performance_config() -> CDSEConfig:
    """Get high-performance configuration for bulk downloads.

    Returns:
        High-performance configuration optimized for throughput
    """
    config = CDSEConfig()

    # High-performance overrides
    config.profile = "high_performance"

    # Aggressive download settings
    config.download_manager.max_concurrent = 16
    config.download_manager.chunk_size = 256 * 1024  # 256KB chunks
    config.download_manager.timeout = 1800.0  # 30 minutes

    # Large cache
    config.cache.max_size = 2 * 1024 * 1024 * 1024  # 2GB
    config.cache.cleanup_interval = 14400  # 4 hours

    # More connections
    config.api_client.pool_connections = 20
    config.api_client.pool_maxsize = 20

    # Extended timeouts
    config.api_client.timeout = 60.0

    # Minimal logging for performance
    config.logging.level = "WARNING"
    config.logging.enable_file = False

    return config


def get_offline_config() -> CDSEConfig:
    """Get configuration for offline/air-gapped environments.

    Returns:
        Configuration suitable for offline or restricted network environments
    """
    config = CDSEConfig()

    # Offline-specific overrides
    config.profile = "offline"

    # Disable network-dependent features
    config.cache.enabled = False
    config.collections.auto_refresh = False

    # Conservative network settings
    config.api_client.max_retries = 1
    config.api_client.timeout = 10.0
    config.download_manager.max_retries = 1
    config.download_manager.timeout = 30.0

    # No redirects
    config.network.follow_redirects = False

    return config


# Configuration template registry
CONFIG_TEMPLATES: dict[str, CDSEConfig] = {
    "default": get_default_config(),
    "development": get_development_config(),
    "production": get_production_config(),
    "minimal": get_minimal_config(),
    "testing": get_testing_config(),
    "high_performance": get_high_performance_config(),
    "offline": get_offline_config(),
}


def get_config_template(template_name: str) -> CDSEConfig:
    """Get a configuration template by name.

    Args:
        template_name: Name of the configuration template

    Returns:
        Configuration template

    Raises:
        ValueError: If template name is not found
    """
    if template_name not in CONFIG_TEMPLATES:
        available = ", ".join(CONFIG_TEMPLATES.keys())
        raise ValueError(
            f"Unknown configuration template '{template_name}'. "
            f"Available templates: {available}",
        )

    # Return a copy to avoid modifying the template
    template = CONFIG_TEMPLATES[template_name]
    return CDSEConfig.from_dict(template.to_dict())


def list_config_templates() -> list[str]:
    """List available configuration templates.

    Returns:
        List of template names
    """
    return list(CONFIG_TEMPLATES.keys())


def create_config_dict() -> dict[str, Any]:
    """Create a complete configuration dictionary with all settings.

    This is useful for generating configuration file templates.

    Returns:
        Complete configuration dictionary
    """
    return get_default_config().to_dict()


def create_minimal_config_dict() -> dict[str, Any]:
    """Create a minimal configuration dictionary with only essential settings.

    Returns:
        Minimal configuration dictionary for user customization
    """
    return {
        "auth": {
            "username": None,
            "password": None,
            "token_cache_dir": "~/.cdse/tokens",
        },
        "storage": {
            "base_path": "./downloads",
            "organize_by": "collection",
        },
        "download_manager": {
            "max_concurrent": 4,
            "verify_checksums": True,
        },
        "logging": {
            "level": "INFO",
            "enable_file": False,
        },
        "cache": {
            "enabled": True,
            "cache_dir": "~/.cdse/cache",
        },
    }
