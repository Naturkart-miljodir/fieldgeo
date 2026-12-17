"""Configuration manager for CDSE library.

This module provides the main configuration manager that handles hierarchical
configuration loading, validation, and management.
"""

import asyncio
from pathlib import Path
import threading
from typing import Any

from loguru import logger

from .defaults import get_config_template
from .defaults import get_default_config
from .env_utils import load_env_config
from .file_utils import create_directories
from .file_utils import get_default_config_path
from .file_utils import get_non_default_values
from .file_utils import save_config_file
from .loaders import load_config_file
from .loaders import load_dotenv_file
from .loaders import load_explicit_config
from .loaders import load_project_config
from .loaders import load_system_config
from .loaders import load_user_config
from .settings import CDSEConfig
from .settings import _deep_merge
from .validation import validate_config_data


class ConfigManager:
    """Main configuration manager for CDSE library.

    Handles hierarchical configuration loading from multiple sources with
    priority-based merging, validation, and dynamic updates.
    """

    def __init__(
        self,
        config_path: Path | str | None = None,
        profile: str = "default",
        auto_create_dirs: bool = True,
    ):
        """Initialize configuration manager.

        Args:
            config_path: Path to primary configuration file (optional)
            profile: Configuration profile to use
            auto_create_dirs: Automatically create configuration directories
        """
        self.config_path = Path(config_path) if config_path else None
        self.profile = profile
        self.auto_create_dirs = auto_create_dirs

        # Internal state
        self._config: CDSEConfig | None = None
        self._config_sources: list[Path] = []
        self._env_vars: dict[str, str] = {}
        self._cli_overrides: dict[str, Any] = {}

        # Configuration file discovery paths are handled by loaders module

    def load(self, force_reload: bool = False) -> CDSEConfig:
        """Load configuration from all sources.

        Args:
            force_reload: Force reload even if already loaded

        Returns:
            Loaded and merged configuration

        Raises:
            ValueError: If configuration is invalid
        """
        if self._config and not force_reload:
            return self._config

        logger.debug("Loading configuration from all sources")

        # Load .env file first (before any configuration loading)
        # This ensures .env variables are available for environment variable resolution
        load_dotenv_file()

        # Start with template or default configuration
        try:
            base_config = get_config_template(self.profile)
        except ValueError:
            logger.warning(f"Unknown profile '{self.profile}', using default")
            base_config = get_default_config()

        # Get base configuration as dictionary
        merged_dict = base_config.to_dict()

        # 1. System configuration
        system_config_dict = self._load_system_config_dict()
        if system_config_dict:
            merged_dict = _deep_merge(merged_dict, system_config_dict)

        # 2. User configuration
        user_config_dict = self._load_user_config_dict()
        if user_config_dict:
            merged_dict = _deep_merge(merged_dict, user_config_dict)

        # 3. Project configuration (standard project configs only)
        project_config_dict = self._load_project_config_dict(
            include_explicit_path=False
        )
        if project_config_dict:
            merged_dict = _deep_merge(merged_dict, project_config_dict)

        # 4. Explicitly provided config path (before env vars)
        if self.config_path:
            explicit_config_dict = load_explicit_config(self.config_path)
            if explicit_config_dict:
                merged_dict = _deep_merge(merged_dict, explicit_config_dict)
                self._config_sources.append(self.config_path)

        # 5. Environment variables (highest priority for non-CLI config)
        env_config_dict = load_env_config()
        if env_config_dict:
            merged_dict = _deep_merge(merged_dict, env_config_dict)

        # 6. CLI overrides
        cli_config_dict = self._cli_overrides.copy() if self._cli_overrides else None
        if cli_config_dict:
            merged_dict = _deep_merge(merged_dict, cli_config_dict)

        # Create final config from merged dictionary
        try:
            merged_config = CDSEConfig.from_dict(merged_dict)
            self._config = merged_config
        except Exception as e:
            raise ValueError(f"Configuration validation failed: {e}") from e

        # Create directories if requested
        if self.auto_create_dirs:
            create_directories(self._config)

        logger.info(f"Configuration loaded successfully (profile: {self.profile})")
        return self._config

    async def load_async(self, force_reload: bool = False) -> CDSEConfig:
        """Asynchronously load configuration.

        Args:
            force_reload: Force reload even if already loaded

        Returns:
            Loaded and merged configuration
        """
        return await asyncio.to_thread(self.load, force_reload)

    def get(self) -> CDSEConfig:
        """Get current configuration.

        Returns:
            Current configuration

        Raises:
            RuntimeError: If configuration not loaded
        """
        if self._config is None:
            raise RuntimeError("Configuration not loaded. Call load() first.")
        return self._config

    def get_section(self, section: str) -> Any:
        """Get a specific configuration section.

        Args:
            section: Section name (e.g., 'auth', 'download_manager')

        Returns:
            Configuration section

        Raises:
            RuntimeError: If configuration not loaded
            AttributeError: If section doesn't exist
        """
        config = self.get()
        return getattr(config, section)

    def set_cli_overrides(self, overrides: dict[str, Any]) -> None:
        """Set CLI-provided configuration overrides.

        Args:
            overrides: Dictionary of configuration overrides
        """
        self._cli_overrides = overrides.copy()

    def reload(self) -> CDSEConfig:
        """Reload configuration from all sources.

        Returns:
            Reloaded configuration
        """
        return self.load(force_reload=True)

    def save(
        self,
        config_path: Path | str | None = None,
        file_format: str = "yaml",
        include_defaults: bool = False,
    ) -> None:
        """Save current configuration to file.

        Args:
            config_path: Path to save configuration (optional)
            file_format: File format ('yaml' or 'json')
            include_defaults: Include default values in output

        Raises:
            RuntimeError: If configuration not loaded
            ValueError: If format is unsupported
        """
        if self._config is None:
            raise RuntimeError("No configuration to save. Call load() first.")

        if config_path is None:
            config_path = self.config_path or get_default_config_path()
        else:
            config_path = Path(config_path)

        # Get configuration data
        if include_defaults:
            config_data = self._config.to_dict()
        else:
            # Only include non-default values
            default_config = get_default_config()
            config_data = get_non_default_values(self._config, default_config)

        # Save configuration file
        save_config_file(config_path, config_data, file_format)

    def export_template(
        self,
        template_path: Path | str,
        template_name: str = "default",
        file_format: str = "yaml",
    ) -> None:
        """Export a configuration template to file.

        Args:
            template_path: Path to save template
            template_name: Template name to export
            file_format: File format ('yaml' or 'json')
        """
        template_path = Path(template_path)
        template_path.parent.mkdir(parents=True, exist_ok=True)

        # Get template configuration
        template_config = get_config_template(template_name)
        config_data = template_config.to_dict()

        # Save template
        save_config_file(template_path, config_data, file_format)
        logger.info(
            f"Configuration template '{template_name}' exported to {template_path}",
        )

    def validate(
        self,
        config_data: dict[str, Any] | None = None,
    ) -> tuple[bool, list[str]]:
        """Validate configuration data.

        Args:
            config_data: Configuration data to validate (uses current if None)

        Returns:
            Tuple of (is_valid, error_messages)
        """
        if config_data is None:
            if self._config is None:
                return False, ["No configuration loaded"]
            config_data = self._config.to_dict()

        return validate_config_data(config_data)

    def get_effective_config_paths(self) -> list[Path]:
        """Get list of configuration paths that were actually loaded.

        Returns:
            List of paths that contributed to the current configuration
        """
        return self._config_sources.copy()

    def _get_system_paths(self) -> list[Path]:
        """Get system configuration paths."""
        return [
            Path("/etc/cdse/config.yml"),
            Path("/etc/cdse/config.yaml"),
        ]

    def _get_user_paths(self) -> list[Path]:
        """Get user configuration paths."""
        return [
            Path.home() / ".cdse" / "config.yml",
            Path.home() / ".cdse" / "config.yaml",
        ]

    def _get_project_paths(self) -> list[Path]:
        """Get project configuration paths."""
        return [
            Path(".cdse") / "config.yml",
            Path(".cdse") / "config.yaml",
            Path("cdse-config.yml"),
            Path("cdse-config.yaml"),
        ]

    # Compatibility methods for tests
    def _load_config_file(self, config_path: Path) -> dict[str, Any]:
        """Load configuration from a file (compatibility method)."""
        return load_config_file(config_path)

    def _load_system_config_dict(self) -> dict[str, Any] | None:
        """Load system-wide configuration as dictionary (compatibility method)."""
        return load_system_config()

    def _load_user_config_dict(self) -> dict[str, Any] | None:
        """Load user-specific configuration as dictionary (compatibility method)."""
        return load_user_config()

    def _load_project_config_dict(
        self, include_explicit_path: bool = True
    ) -> dict[str, Any] | None:
        """Load project-specific configuration as dictionary (compatibility method)."""
        return load_project_config(include_explicit_path, self.config_path)


# Global configuration manager instance
_config_manager: ConfigManager | None = None
_config_manager_lock = threading.Lock()


def get_config_manager(
    config_path: Path | str | None = None,
    profile: str = "default",
    auto_create_dirs: bool = True,
) -> ConfigManager:
    """Get or create the global configuration manager.

    Args:
        config_path: Path to primary configuration file (optional)
        profile: Configuration profile to use
        auto_create_dirs: Automatically create configuration directories

    Returns:
        Configuration manager instance
    """
    global _config_manager

    # Double-checked locking pattern for thread safety
    if _config_manager is None:
        with _config_manager_lock:
            # Check again inside the lock
            if _config_manager is None:
                _config_manager = ConfigManager(
                    config_path=config_path,
                    profile=profile,
                    auto_create_dirs=auto_create_dirs,
                )

    return _config_manager


def get_config() -> CDSEConfig:
    """Get the current global configuration.

    Returns:
        Current configuration

    Raises:
        RuntimeError: If configuration not loaded
    """
    manager = get_config_manager()
    if manager._config is None:
        manager.load()
    return manager.get()


def load_config(
    config_path: Path | str | None = None,
    profile: str = "default",
    force_reload: bool = False,
) -> CDSEConfig:
    """Load configuration from all sources.

    Args:
        config_path: Path to primary configuration file (optional)
        profile: Configuration profile to use
        force_reload: Force reload even if already loaded

    Returns:
        Loaded configuration
    """
    manager = get_config_manager(config_path=config_path, profile=profile)
    return manager.load(force_reload=force_reload)
