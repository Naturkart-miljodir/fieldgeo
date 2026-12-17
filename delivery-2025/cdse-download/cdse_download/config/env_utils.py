"""Environment variable utilities for configuration management.

This module provides utilities for loading and processing environment variables
into configuration data structures.
"""

import os
from typing import Any


def get_env_mappings() -> dict[str, tuple[str, ...]]:
    """Get environment variable to configuration path mappings.

    Returns:
        Dictionary mapping environment variable names to configuration paths
    """
    return {
        # Authentication - Primary variables (unified approach)
        "COPERNICUS_USER": ("auth", "username"),
        "COPERNICUS_PASSWORD": ("auth", "password"),
        "COPERNICUS_CLIENT_ID": ("auth", "client_id"),
        "COPERNICUS_CLIENT_SECRET": ("auth", "client_secret"),
        "CDSE_TOKEN_CACHE_DIR": ("auth", "token_cache_dir"),
        # API Client
        "CDSE_ODATA_ENDPOINT": ("api_client", "odata_endpoint"),
        "CDSE_STAC_ENDPOINT": ("api_client", "stac_endpoint"),
        "CDSE_TIMEOUT": ("api_client", "timeout"),
        # Storage
        "CDSE_DOWNLOAD_DIR": ("storage", "base_path"),
        "CDSE_ORGANIZE_BY": ("storage", "organize_by"),
        # Download Manager
        "CDSE_MAX_CONCURRENT": ("download_manager", "max_concurrent"),
        "CDSE_VERIFY_CHECKSUMS": ("download_manager", "verify_checksums"),
        # Logging
        "CDSE_LOG_LEVEL": ("logging", "level"),
        "CDSE_LOG_FILE": ("logging", "file_path"),
        # Cache
        "CDSE_CACHE_ENABLED": ("cache", "enabled"),
        "CDSE_CACHE_DIR": ("cache", "cache_dir"),
        "CDSE_CACHE_SIZE": ("cache", "max_size"),
        # Network
        "CDSE_PROXY_URL": ("network", "proxy_url"),
        "CDSE_VERIFY_SSL": ("network", "verify_ssl"),
        # Global
        "CDSE_DEBUG": ("debug",),
        "CDSE_PROFILE": ("profile",),
    }


def get_alternative_env_mappings() -> dict[str, tuple[str, ...]]:
    """Get alternative environment variable mappings for backward compatibility.

    Returns:
        Dictionary mapping alternative environment variable names to configuration paths
    """
    return {
        # Backwards compatibility - CDSE_* variables are now fallbacks
        "CDSE_USERNAME": ("auth", "username"),
        "CDSE_PASSWORD": ("auth", "password"),
        "CDSE_CLIENT_ID": ("auth", "client_id"),
        "CDSE_CLIENT_SECRET": ("auth", "client_secret"),
    }


def convert_env_value(value: str) -> Any:
    """Convert environment variable string value to appropriate type.

    Args:
        value: String value from environment variable

    Returns:
        Converted value (bool, int, float, or str)
    """
    # Boolean values
    if value.lower() in ("true", "yes", "1", "on"):
        return True
    if value.lower() in ("false", "no", "0", "off"):
        return False

    # Numeric values
    try:
        if "." in value:
            return float(value)
        return int(value)
    except ValueError:
        pass

    # String value
    return value


def set_nested_value(data: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    """Set a nested value in a dictionary using a path tuple.

    Args:
        data: Dictionary to modify
        path: Tuple of keys representing the path to the value
        value: Value to set
    """
    current = data
    for key in path[:-1]:
        if key not in current:
            current[key] = {}
        current = current[key]
    current[path[-1]] = value


def load_env_config() -> dict[str, Any] | None:
    """Load configuration from environment variables.

    Returns:
        Environment configuration data or None if no variables found
    """
    env_config = {}
    env_vars = {}

    # Process primary environment variables
    for env_var, config_path in get_env_mappings().items():
        value = os.getenv(env_var)
        if value is not None:
            env_vars[env_var] = value
            set_nested_value(env_config, config_path, convert_env_value(value))

    # Process alternative environment variables (for compatibility, lower priority)
    for env_var, config_path in get_alternative_env_mappings().items():
        value = os.getenv(env_var)
        if value is not None:
            # Check if the primary value is already set
            existing_value = env_config
            for key in config_path:
                if isinstance(existing_value, dict) and key in existing_value:
                    existing_value = existing_value[key]
                else:
                    existing_value = None
                    break

            # Only set if not already set by primary env vars
            if existing_value is None:
                env_vars[env_var] = value
                set_nested_value(env_config, config_path, convert_env_value(value))

    return env_config if env_config else None


def get_env_vars() -> dict[str, str]:
    """Get all CDSE-related environment variables that are currently set.

    Returns:
        Dictionary of environment variables that are set
    """
    env_vars = {}

    # Check primary environment variables
    for env_var in get_env_mappings():
        value = os.getenv(env_var)
        if value is not None:
            env_vars[env_var] = value

    # Check alternative environment variables
    for env_var in get_alternative_env_mappings():
        value = os.getenv(env_var)
        if value is not None:
            env_vars[env_var] = value

    return env_vars
