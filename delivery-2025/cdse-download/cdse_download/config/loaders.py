"""Configuration loaders for various sources.

This module provides functions to load configuration from different sources
including system files, user files, project files, and environment variables.
"""

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from loguru import logger
from ruamel.yaml import YAML


def load_config_file(config_path: Path) -> dict[str, Any]:
    """Load configuration from a file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration data as dictionary

    Raises:
        ValueError: If file cannot be loaded or format is unsupported
    """
    try:
        with config_path.open(encoding="utf-8") as f:
            if config_path.suffix.lower() in [".yml", ".yaml"]:
                yaml = YAML(typ="safe")
                data = yaml.load(f) or {}
            elif config_path.suffix.lower() == ".json":
                data = json.load(f)
            else:
                raise ValueError(
                    f"Unsupported config file format: {config_path.suffix}",
                )

        # Expand environment variables in string values
        return expand_env_vars(data)

    except Exception as e:
        raise ValueError(f"Failed to load config file {config_path}: {e}") from e


def load_system_config() -> dict[str, Any] | None:
    """Load system-wide configuration.

    Returns:
        System configuration data or None if not found
    """
    system_paths = [
        Path("/etc/cdse/config.yml"),
        Path("/etc/cdse/config.yaml"),
    ]

    for path in system_paths:
        if path.exists():
            try:
                return load_config_file(path)
            except Exception as e:
                logger.warning(f"Failed to load system config {path}: {e}")

    return None


def load_user_config() -> dict[str, Any] | None:
    """Load user-specific configuration.

    Returns:
        User configuration data or None if not found
    """
    user_paths = [
        Path.home() / ".cdse" / "config.yml",
        Path.home() / ".cdse" / "config.yaml",
    ]

    for path in user_paths:
        if path.exists():
            try:
                return load_config_file(path)
            except Exception as e:
                logger.warning(f"Failed to load user config {path}: {e}")

    return None


def load_project_config(
    include_explicit_path: bool = True, config_path: Path | None = None
) -> dict[str, Any] | None:
    """Load project-specific configuration.

    Args:
        include_explicit_path: Whether to include explicitly provided config_path
        config_path: Optional explicit configuration path

    Returns:
        Project configuration data or None if not found
    """
    project_paths = [
        Path(".cdse") / "config.yml",
        Path(".cdse") / "config.yaml",
        Path("cdse-config.yml"),
        Path("cdse-config.yaml"),
    ]

    # Add user-specified config path only if requested
    if include_explicit_path and config_path:
        project_paths.append(config_path)

    for path in project_paths:
        if path.exists():
            try:
                return load_config_file(path)
            except Exception as e:
                logger.warning(f"Failed to load project config {path}: {e}")

    return None


def load_explicit_config(config_path: Path) -> dict[str, Any] | None:
    """Load explicitly provided configuration path.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration data or None if not found/loadable
    """
    if config_path.exists():
        try:
            return load_config_file(config_path)
        except Exception as e:
            logger.warning(f"Failed to load explicit config {config_path}: {e}")
    else:
        logger.warning(f"Explicit config path does not exist: {config_path}")

    return None


def expand_env_vars(data: Any) -> Any:
    """Recursively expand environment variables in configuration data.

    Args:
        data: Configuration data to process

    Returns:
        Data with environment variables expanded
    """
    if isinstance(data, dict):
        return {key: expand_env_vars(value) for key, value in data.items()}
    if isinstance(data, list):
        return [expand_env_vars(item) for item in data]
    if isinstance(data, str):
        return expand_env_vars_in_string(data)
    return data


def expand_env_vars_in_string(text: str) -> str:
    """Expand environment variables in a string with support for nested variables.

    Args:
        text: String to process

    Returns:
        String with environment variables expanded
    """
    if not isinstance(text, str):
        return text

    # Handle complex nested environment variables
    max_iterations = 10  # Prevent infinite loops
    iteration = 0

    while "${" in text and iteration < max_iterations:
        iteration += 1
        new_text = text

        # Find all ${...} patterns
        start = 0
        while True:
            start_pos = text.find("${", start)
            if start_pos == -1:
                break

            # Find the matching closing brace
            brace_count = 1
            pos = start_pos + 2
            while pos < len(text) and brace_count > 0:
                if text[pos] == "{":
                    brace_count += 1
                elif text[pos] == "}":
                    brace_count -= 1
                pos += 1

            if brace_count == 0:
                # Found complete ${...} pattern
                var_expr = text[start_pos + 2 : pos - 1]
                replacement = expand_single_env_var(var_expr)
                new_text = new_text.replace(text[start_pos:pos], replacement)
                start = start_pos + len(replacement)
            else:
                # Incomplete pattern, skip
                start = start_pos + 2

        if new_text == text:
            # No more changes, break
            break
        text = new_text

    return text


def expand_single_env_var(var_expr: str) -> str:
    """Expand a single environment variable expression.

    Args:
        var_expr: Environment variable expression (without ${})

    Returns:
        Expanded value or original expression if not found
    """
    if ":" in var_expr:
        var_name, default = var_expr.split(":", 1)
        var_name = var_name.strip()
        default = default.strip()

        # Recursively expand the default value
        expanded_default = expand_env_vars_in_string(default)
        return os.getenv(var_name, expanded_default)
    var_name = var_expr.strip()
    expanded = os.getenv(var_name)
    return expanded if expanded is not None else "${" + var_expr + "}"


def load_dotenv_file(env_file_path: Path | None = None) -> bool:
    """Load environment variables from .env file.
    
    Args:
        env_file_path: Optional path to .env file. If None, searches for .env 
                       in current directory and project root.
                       
    Returns:
        True if .env file was loaded successfully
    """
    env_files_to_try = []
    
    if env_file_path:
        env_files_to_try.append(env_file_path)
    else:
        # Look for .env in current directory and project root
        current_dir = Path.cwd()
        env_files_to_try.extend([
            current_dir / ".env",
            current_dir.parent / ".env",  # In case we're in a subdirectory
        ])
        
        # Look for project root indicators
        for parent in current_dir.parents:
            if any((parent / indicator).exists() for indicator in [
                "pyproject.toml", "setup.py", ".git", "requirements.txt"
            ]):
                env_files_to_try.append(parent / ".env")
                break
    
    # Try to load .env files
    for env_file in env_files_to_try:
        if env_file.exists() and env_file.is_file():
            try:
                # Load .env file, but don't override existing environment variables
                # since we need to handle priority ourselves in the auth system
                load_dotenv(env_file, override=False)
                logger.debug(f"Loaded .env file: {env_file}")
                return True
            except Exception as e:
                logger.warning(f"Failed to load .env file {env_file}: {e}")
    
    logger.debug("No .env file found or loaded")
    return False


def get_config_sources() -> list[Path]:
    """Get all possible configuration file paths in order of priority.

    Returns:
        List of configuration paths from lowest to highest priority
    """
    return [
        Path("/etc/cdse/config.yml"),
        Path("/etc/cdse/config.yaml"),
        Path.home() / ".cdse" / "config.yml",
        Path.home() / ".cdse" / "config.yaml",
        Path(".cdse") / "config.yml",
        Path(".cdse") / "config.yaml",
        Path("cdse-config.yml"),
        Path("cdse-config.yaml"),
    ]
