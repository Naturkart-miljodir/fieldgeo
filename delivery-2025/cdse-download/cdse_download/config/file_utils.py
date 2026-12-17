"""File handling utilities for configuration management.

This module provides utilities for saving and managing configuration files
in various formats (YAML, JSON).
"""

import json
from pathlib import Path
from typing import Any

from loguru import logger
from ruamel.yaml import YAML

from .settings import CDSEConfig


def save_yaml(path: Path, data: dict[str, Any]) -> None:
    """Save configuration data as YAML.

    Args:
        path: Path to save the YAML file
        data: Configuration data to save
    """
    yaml = YAML()
    yaml.default_flow_style = False
    yaml.preserve_quotes = True

    with path.open("w", encoding="utf-8") as f:
        yaml.dump(data, f)

    # Set secure permissions
    path.chmod(0o600)


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Save configuration data as JSON.

    Args:
        path: Path to save the JSON file
        data: Configuration data to save
    """
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # Set secure permissions
    path.chmod(0o600)


def save_config_file(
    path: Path, data: dict[str, Any], file_format: str = "yaml"
) -> None:
    """Save configuration data to file in specified format.

    Args:
        path: Path to save the file
        data: Configuration data to save
        file_format: File format ('yaml' or 'json')

    Raises:
        ValueError: If format is unsupported
    """
    # Ensure directory exists
    path.parent.mkdir(parents=True, exist_ok=True)

    if file_format.lower() in ("yaml", "yml"):
        save_yaml(path, data)
    elif file_format.lower() == "json":
        save_json(path, data)
    else:
        raise ValueError(f"Unsupported format: {file_format}")

    logger.info(f"Configuration saved to {path}")


def get_non_default_values(config: CDSEConfig, default: CDSEConfig) -> dict[str, Any]:
    """Get only non-default configuration values.

    Args:
        config: Current configuration
        default: Default configuration to compare against

    Returns:
        Dictionary containing only non-default values
    """
    config_dict = config.to_dict()
    default_dict = default.to_dict()

    def _filter_defaults(
        current: dict[str, Any],
        default_vals: dict[str, Any],
    ) -> dict[str, Any]:
        result = {}
        for key, value in current.items():
            if key not in default_vals:
                result[key] = value
            elif isinstance(value, dict) and isinstance(default_vals[key], dict):
                nested = _filter_defaults(value, default_vals[key])
                if nested:
                    result[key] = nested
            elif value != default_vals[key]:
                result[key] = value
        return result

    return _filter_defaults(config_dict, default_dict)


def create_directories(config: CDSEConfig) -> None:
    """Create necessary directories based on configuration.

    Args:
        config: Configuration instance
    """
    # Create directories that need to exist
    dirs_to_create = [
        config.auth.token_cache_dir,
        config.storage.base_path,
        config.cache.cache_dir,
    ]

    # Add log file directory if logging to file
    if config.logging.file_path:
        dirs_to_create.append(config.logging.file_path.parent)

    for directory in dirs_to_create:
        try:
            Path(directory).mkdir(parents=True, exist_ok=True)
        except Exception as e:
            logger.warning(f"Failed to create directory {directory}: {e}")


def get_default_config_path() -> Path:
    """Get the default configuration file path.

    Returns:
        Default configuration file path
    """
    return Path.home() / ".cdse" / "config.yml"


def ensure_config_dir(config_path: Path) -> None:
    """Ensure the configuration directory exists.

    Args:
        config_path: Path to configuration file
    """
    config_path.parent.mkdir(parents=True, exist_ok=True)
