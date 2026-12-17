"""Simplified unit tests for configuration management - behavior focused."""

import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import pytest

from cdse_download.config import CDSEConfig
from cdse_download.config import ConfigManager


class TestConfigManager:
    """Test configuration manager behavior."""

    def test_default_config_creation(self):
        """Test that default config is created properly."""
        manager = ConfigManager()
        config = manager.load()

        assert config is not None
        assert hasattr(config, "auth")
        assert hasattr(config, "network")
        assert hasattr(config, "cache")

    def test_config_from_environment(self):
        """Test config loading from environment variables."""
        with patch.dict(
            os.environ, {"CDSE_USERNAME": "test_user", "CDSE_PASSWORD": "test_pass"}
        ):
            manager = ConfigManager()
            config = manager.load()

            assert config.auth.username == "test_user"
            assert config.auth.password == "test_pass"

    def test_config_from_file(self):
        """Test config loading from file."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write("""
auth:
  username: file_user
  password: file_pass
api_client:
  timeout: 60.0
""")
            config_path = Path(f.name)

        try:
            # Clear environment variables to avoid conflicts
            with patch.dict(os.environ, {}, clear=True):
                manager = ConfigManager(config_path=config_path)
                config = manager.load()

                assert config.auth.username == "file_user"
                assert config.auth.password == "file_pass"
                assert config.api_client.timeout == 60.0
        finally:
            config_path.unlink()

    def test_environment_overrides_file(self):
        """Test that environment variables override file config."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write("""
auth:
  username: file_user
  password: file_pass
""")
            config_path = Path(f.name)

        try:
            # Start with clean environment and add only what we want to test
            with patch.dict(os.environ, {"CDSE_USERNAME": "env_user"}, clear=True):
                manager = ConfigManager(config_path=config_path)
                config = manager.load()

                # Environment should override file
                assert config.auth.username == "env_user"
                # File value should be preserved where no env override
                assert config.auth.password == "file_pass"
        finally:
            config_path.unlink()


class TestCDSEConfig:
    """Test core config model behavior."""

    def test_config_creation_with_defaults(self):
        """Test config creation uses sensible defaults."""
        config = CDSEConfig()

        # Should have reasonable defaults
        assert config.api_client.timeout > 0
        assert config.api_client.max_retries >= 0
        assert config.cache.enabled in [True, False]

    def test_config_validation(self):
        """Test config validation catches invalid values."""
        # Test that invalid timeout raises validation error
        with pytest.raises(ValueError, match="Value must be positive"):
            from cdse_download.config.settings import APIClientConfig

            APIClientConfig(timeout=-1)
