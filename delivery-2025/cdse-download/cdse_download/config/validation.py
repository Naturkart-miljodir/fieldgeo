"""Configuration validation utilities.

This module provides utilities for validating configuration data
and ensuring configuration integrity.
"""

from typing import Any

from .settings import CDSEConfig


def validate_config_data(config_data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate configuration data.

    Args:
        config_data: Configuration data to validate

    Returns:
        Tuple of (is_valid, error_messages)
    """
    try:
        CDSEConfig.model_validate(config_data)
        return True, []
    except Exception as e:
        return False, [str(e)]


def validate_config_instance(config: CDSEConfig) -> tuple[bool, list[str]]:
    """Validate a configuration instance.

    Args:
        config: Configuration instance to validate

    Returns:
        Tuple of (is_valid, error_messages)
    """
    try:
        # Re-validate the configuration to ensure consistency
        config_data = config.to_dict()
        CDSEConfig.model_validate(config_data)
        return True, []
    except Exception as e:
        return False, [str(e)]


def check_required_fields(config: CDSEConfig) -> list[str]:
    """Check for missing required configuration fields.

    Args:
        config: Configuration instance to check

    Returns:
        List of missing required fields
    """
    warnings = []

    # Check authentication
    if not config.auth.username and not config.auth.client_id:
        warnings.append(
            "No authentication credentials provided (username or client_id)"
        )

    if config.auth.username and not config.auth.password:
        warnings.append("Username provided but password is missing")

    if config.auth.client_id and not config.auth.client_secret:
        warnings.append("Client ID provided but client secret is missing")

    return warnings


def check_path_accessibility(config: CDSEConfig) -> list[str]:
    """Check if configured paths are accessible.

    Args:
        config: Configuration instance to check

    Returns:
        List of path accessibility issues
    """
    issues = []

    # Check if directories are writable
    paths_to_check = [
        ("Token cache directory", config.auth.token_cache_dir),
        ("Download base path", config.storage.base_path),
        ("Cache directory", config.cache.cache_dir),
    ]

    if config.logging.file_path:
        paths_to_check.append(("Log file directory", config.logging.file_path.parent))

    for name, path in paths_to_check:
        try:
            # Try to create the directory to check writability
            path.mkdir(parents=True, exist_ok=True)

            # Try to create and remove a test file
            test_file = path / ".cdse_test"
            test_file.touch()
            test_file.unlink()

        except Exception as e:
            issues.append(f"{name} ({path}) is not writable: {e}")

    return issues


def validate_network_settings(config: CDSEConfig) -> list[str]:
    """Validate network-related configuration settings.

    Args:
        config: Configuration instance to validate

    Returns:
        List of network configuration issues
    """
    issues = []

    # Check timeout values
    if config.api_client.timeout <= 0:
        issues.append("API client timeout must be positive")

    if config.download_manager.timeout <= 0:
        issues.append("Download manager timeout must be positive")

    # Check concurrent download limits
    if config.download_manager.max_concurrent < 1:
        issues.append("Max concurrent downloads must be at least 1")
    elif config.download_manager.max_concurrent > 50:
        issues.append("Max concurrent downloads should not exceed 50")

    # Check SSL settings
    if not config.network.verify_ssl:
        issues.append("SSL verification is disabled (security risk)")

    return issues


def perform_full_validation(config: CDSEConfig) -> tuple[bool, list[str], list[str]]:
    """Perform comprehensive validation of configuration.

    Args:
        config: Configuration instance to validate

    Returns:
        Tuple of (is_valid, errors, warnings)
    """
    # Basic validation
    is_valid, errors = validate_config_instance(config)
    if not is_valid:
        return False, errors, []

    # Additional checks
    warnings = []
    warnings.extend(check_required_fields(config))
    warnings.extend(check_path_accessibility(config))
    warnings.extend(validate_network_settings(config))

    return True, [], warnings
