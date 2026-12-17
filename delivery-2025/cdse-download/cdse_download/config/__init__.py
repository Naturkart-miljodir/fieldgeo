"""Configuration management for CDSE download library.

This package provides centralized configuration management with support for
hierarchical configuration loading, validation, and integration with all
library components.
"""

from .defaults import create_config_dict
from .defaults import create_minimal_config_dict
from .defaults import get_config_template
from .defaults import get_default_config
from .defaults import get_development_config
from .defaults import get_high_performance_config
from .defaults import get_minimal_config
from .defaults import get_offline_config
from .defaults import get_production_config
from .defaults import get_testing_config
from .defaults import list_config_templates
from .env_utils import convert_env_value
from .env_utils import get_env_mappings
from .env_utils import get_env_vars
from .env_utils import load_env_config
from .file_utils import create_directories
from .file_utils import get_default_config_path
from .file_utils import get_non_default_values
from .file_utils import save_config_file
from .loaders import expand_env_vars
from .loaders import get_config_sources
from .loaders import load_config_file
from .loaders import load_explicit_config
from .loaders import load_project_config
from .loaders import load_system_config
from .loaders import load_user_config
from .manager import ConfigManager
from .manager import get_config
from .manager import get_config_manager
from .manager import load_config

# Removed unused imports: SimpleConfigManager, get_simple_config_manager
from .settings import APIClientConfig
from .settings import AuthConfig
from .settings import CacheConfig
from .settings import CDSEConfig
from .settings import CollectionConfig
from .settings import DownloadManagerConfig
from .settings import LoggingConfig
from .settings import NetworkConfig
from .settings import SearchConfig
from .settings import StorageConfig

# Removed unused imports: SimpleConfig, get_simple_config
from .validation import check_path_accessibility
from .validation import check_required_fields
from .validation import perform_full_validation
from .validation import validate_config_data
from .validation import validate_config_instance
from .validation import validate_network_settings

__all__ = [
    # Core configuration classes
    "APIClientConfig",
    "AuthConfig",
    "CDSEConfig",
    "CacheConfig",
    "CollectionConfig",
    "ConfigManager",
    "DownloadManagerConfig",
    "LoggingConfig",
    "NetworkConfig",
    "SearchConfig",
    "StorageConfig",
    # Validation
    "check_path_accessibility",
    "check_required_fields",
    # Environment utilities
    "convert_env_value",
    # Default configurations
    "create_config_dict",
    # File utilities
    "create_directories",
    "create_minimal_config_dict",
    # Loaders
    "expand_env_vars",
    "get_config",
    "get_config_manager",
    "get_config_sources",
    "get_config_template",
    "get_default_config",
    "get_default_config_path",
    "get_development_config",
    "get_env_mappings",
    "get_env_vars",
    "get_high_performance_config",
    "get_minimal_config",
    "get_non_default_values",
    "get_offline_config",
    "get_production_config",
    "get_testing_config",
    "list_config_templates",
    "load_config",
    "load_config_file",
    "load_env_config",
    "load_explicit_config",
    "load_project_config",
    "load_system_config",
    "load_user_config",
    "perform_full_validation",
    "save_config_file",
    "validate_config_data",
    "validate_config_instance",
    "validate_network_settings",
]
