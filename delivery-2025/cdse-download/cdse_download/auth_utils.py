"""Unified authentication utilities for CDSE download library.

This module provides a unified authentication system that handles credential
resolution with proper priority handling across CLI, .env files, and environment variables.
"""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from loguru import logger


class UnifiedAuthCredentials:
    """Container for unified authentication credentials."""
    
    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
    ):
        """Initialize credentials.
        
        Args:
            username: Username for authentication
            password: Password for authentication
            client_id: OAuth client ID (optional)
            client_secret: OAuth client secret (optional)
        """
        self.username = username
        self.password = password
        self.client_id = client_id
        self.client_secret = client_secret
    
    def is_complete_user_credentials(self) -> bool:
        """Check if username/password credentials are complete."""
        return bool(self.username and self.password)
    
    def is_complete_client_credentials(self) -> bool:
        """Check if client credentials are complete."""
        return bool(self.client_id and self.client_secret)
    
    def has_any_credentials(self) -> bool:
        """Check if any credentials are available."""
        return (
            self.is_complete_user_credentials() or 
            self.is_complete_client_credentials()
        )


class UnifiedAuthManager:
    """Unified authentication manager with priority-based credential resolution.
    
    Priority order: CLI flags > .env file > environment variables
    Primary variable names: COPERNICUS_USER, COPERNICUS_PASSWORD
    Fallback variable names: CDSE_USERNAME, CDSE_PASSWORD (for backwards compatibility)
    """
    
    def __init__(self, env_file_path: str | Path | None = None):
        """Initialize the unified authentication manager.
        
        Args:
            env_file_path: Optional path to .env file. If None, searches for .env 
                         in current directory and project root.
        """
        self._env_loaded = False
        self._env_file_path = env_file_path
        self._env_vars: dict[str, str] = {}
        self._load_env_file()
    
    def _load_env_file(self) -> None:
        """Load environment variables from .env file."""
        if self._env_loaded:
            return
            
        env_files_to_try = []
        
        if self._env_file_path:
            env_files_to_try.append(Path(self._env_file_path))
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
                    # Load .env file but don't override existing environment variables
                    # We'll handle priority ourselves
                    env_vars = {}
                    with env_file.open(encoding="utf-8") as f:
                        for line_num, line in enumerate(f, 1):
                            line = line.strip()
                            if line and not line.startswith("#") and "=" in line:
                                key, value = line.split("=", 1)
                                key = key.strip()
                                value = value.strip().strip('"').strip("'")
                                env_vars[key] = value
                    
                    self._env_vars = env_vars
                    logger.debug(f"Loaded .env file: {env_file}")
                    break
                except Exception as e:
                    logger.warning(f"Failed to load .env file {env_file}: {e}")
        
        self._env_loaded = True
    
    def _get_from_env_file(self, key: str) -> str | None:
        """Get value from loaded .env file."""
        return self._env_vars.get(key)
    
    def _get_from_environment(self, key: str) -> str | None:
        """Get value from environment variables."""
        return os.getenv(key)
    
    def get_credentials(
        self,
        cli_username: str | None = None,
        cli_password: str | None = None,
        cli_client_id: str | None = None,
        cli_client_secret: str | None = None,
    ) -> UnifiedAuthCredentials:
        """Get credentials with proper priority handling.
        
        Priority order: CLI flags > .env file > environment variables
        Primary variables: COPERNICUS_USER/COPERNICUS_PASSWORD
        Fallback variables: CDSE_USERNAME/CDSE_PASSWORD
        
        Args:
            cli_username: Username from CLI flag (highest priority)
            cli_password: Password from CLI flag (highest priority)
            cli_client_id: Client ID from CLI flag (highest priority)
            cli_client_secret: Client secret from CLI flag (highest priority)
            
        Returns:
            UnifiedAuthCredentials instance with resolved credentials
        """
        # Primary variable names (new unified approach)
        primary_username_vars = ["COPERNICUS_USER"]
        primary_password_vars = ["COPERNICUS_PASSWORD"]
        
        # Fallback variable names (backwards compatibility)
        fallback_username_vars = ["CDSE_USERNAME"]
        fallback_password_vars = ["CDSE_PASSWORD"]
        
        # Client credential variables
        client_id_vars = ["COPERNICUS_CLIENT_ID", "CDSE_CLIENT_ID"]
        client_secret_vars = ["COPERNICUS_CLIENT_SECRET", "CDSE_CLIENT_SECRET"]
        
        # Resolve username with priority
        username = cli_username
        if not username:
            # Try primary variables first
            for var in primary_username_vars:
                username = self._get_from_env_file(var)
                if username:
                    break
                username = self._get_from_environment(var)
                if username:
                    break
            
            # Try fallback variables if primary not found
            if not username:
                for var in fallback_username_vars:
                    username = self._get_from_env_file(var)
                    if username:
                        break
                    username = self._get_from_environment(var)
                    if username:
                        break
        
        # Resolve password with priority
        password = cli_password
        if not password:
            # Try primary variables first
            for var in primary_password_vars:
                password = self._get_from_env_file(var)
                if password:
                    break
                password = self._get_from_environment(var)
                if password:
                    break
            
            # Try fallback variables if primary not found
            if not password:
                for var in fallback_password_vars:
                    password = self._get_from_env_file(var)
                    if password:
                        break
                    password = self._get_from_environment(var)
                    if password:
                        break
        
        # Resolve client credentials
        client_id = cli_client_id
        if not client_id:
            for var in client_id_vars:
                client_id = self._get_from_env_file(var)
                if client_id:
                    break
                client_id = self._get_from_environment(var)
                if client_id:
                    break
        
        client_secret = cli_client_secret
        if not client_secret:
            for var in client_secret_vars:
                client_secret = self._get_from_env_file(var)
                if client_secret:
                    break
                client_secret = self._get_from_environment(var)
                if client_secret:
                    break
        
        # Log credential sources for debugging
        if logger.level("DEBUG"):
            sources = []
            if cli_username: sources.append("CLI username")
            if cli_password: sources.append("CLI password")
            if username and not cli_username: sources.append(f"username from env")
            if password and not cli_password: sources.append(f"password from env")
            if sources:
                logger.debug(f"Credentials loaded from: {', '.join(sources)}")
        
        return UnifiedAuthCredentials(
            username=username,
            password=password,
            client_id=client_id,
            client_secret=client_secret,
        )
    
    def validate_credentials(self, credentials: UnifiedAuthCredentials) -> bool:
        """Validate that credentials are sufficient for authentication.
        
        Args:
            credentials: Credentials to validate
            
        Returns:
            True if credentials are sufficient for authentication
        """
        return credentials.has_any_credentials()
    
    def get_credential_status(self) -> dict[str, Any]:
        """Get status information about available credentials.
        
        Returns:
            Dictionary with credential availability status
        """
        creds = self.get_credentials()
        
        return {
            "has_username_password": creds.is_complete_user_credentials(),
            "has_client_credentials": creds.is_complete_client_credentials(),
            "has_any_credentials": creds.has_any_credentials(),
            "env_file_loaded": bool(self._env_vars),
            "env_file_path": str(self._env_file_path) if self._env_file_path else None,
        }
    
    def reload_env_file(self, env_file_path: str | Path | None = None) -> None:
        """Reload .env file, optionally from a different path.
        
        Args:
            env_file_path: Optional new path to .env file
        """
        if env_file_path:
            self._env_file_path = env_file_path
        
        self._env_loaded = False
        self._env_vars.clear()
        self._load_env_file()


# Global instance for convenience
_global_auth_manager: UnifiedAuthManager | None = None


def get_auth_manager(env_file_path: str | Path | None = None) -> UnifiedAuthManager:
    """Get or create global authentication manager instance.
    
    Args:
        env_file_path: Optional path to .env file
        
    Returns:
        UnifiedAuthManager instance
    """
    global _global_auth_manager
    
    if _global_auth_manager is None:
        _global_auth_manager = UnifiedAuthManager(env_file_path)
    elif env_file_path and env_file_path != _global_auth_manager._env_file_path:
        # If a different env file path is requested, reload
        _global_auth_manager.reload_env_file(env_file_path)
    
    return _global_auth_manager


def get_unified_credentials(
    cli_username: str | None = None,
    cli_password: str | None = None,
    cli_client_id: str | None = None,
    cli_client_secret: str | None = None,
    env_file_path: str | Path | None = None,
) -> UnifiedAuthCredentials:
    """Get unified credentials with proper priority handling.
    
    This is a convenience function that uses the global authentication manager.
    
    Priority order: CLI flags > .env file > environment variables
    Primary variables: COPERNICUS_USER/COPERNICUS_PASSWORD  
    Fallback variables: CDSE_USERNAME/CDSE_PASSWORD
    
    Args:
        cli_username: Username from CLI flag (highest priority)
        cli_password: Password from CLI flag (highest priority) 
        cli_client_id: Client ID from CLI flag (highest priority)
        cli_client_secret: Client secret from CLI flag (highest priority)
        env_file_path: Optional path to .env file
        
    Returns:
        UnifiedAuthCredentials instance with resolved credentials
    """
    manager = get_auth_manager(env_file_path)
    return manager.get_credentials(
        cli_username=cli_username,
        cli_password=cli_password,
        cli_client_id=cli_client_id,
        cli_client_secret=cli_client_secret,
    )