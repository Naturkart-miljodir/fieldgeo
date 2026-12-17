"""Authentication module for CDSE (Copernicus Data Space Ecosystem) API.

This module provides OAuth2/Keycloak authentication for accessing the CDSE API.
It supports both username/password and client credentials authentication flows.
Now integrated with the centralized configuration management system.
"""

import asyncio
from datetime import datetime
import json
import netrc
from pathlib import Path
from typing import Any

import httpx
from loguru import logger

from .auth_utils import get_unified_credentials
from .auth_utils import UnifiedAuthCredentials
from .config import get_config_manager
from .exceptions import CDSEAuthenticationError
from .exceptions import CDSEInvalidCredentialsError
from .exceptions import CDSETokenRefreshError
from .models.types import CDSECredentials
from .models.types import CDSETokenInfo


class CDSEAuth:
    """Authentication handler for CDSE API using OAuth2/Keycloak.

    Now integrated with the centralized configuration management system.
    """

    def __init__(
        self,
        config_manager=None,
        auth_config=None,
        config_path=None,
        cli_username=None,
        cli_password=None,
        cli_client_id=None,
        cli_client_secret=None,
    ):
        """Initialize CDSE authentication.

        Args:
            config_manager: Optional config manager instance
            auth_config: Ignored (compatibility)
            config_path: Optional path to config file
            cli_username: Username from CLI (highest priority)
            cli_password: Password from CLI (highest priority)
            cli_client_id: Client ID from CLI (highest priority)
            cli_client_secret: Client secret from CLI (highest priority)
        """
        # Use hierarchical config manager
        self._config_manager = config_manager or get_config_manager(
            config_path=config_path
        )
        self._config = self._config_manager.load()
        self._auth_config = self._config.auth

        # Store CLI credentials for unified auth resolution
        self._cli_username = cli_username
        self._cli_password = cli_password
        self._cli_client_id = cli_client_id
        self._cli_client_secret = cli_client_secret

        # Internal state
        self._token_info: CDSETokenInfo | None = None
        self._credentials: CDSECredentials | None = None
        self._current_cache_identifier: str | None = None

        # Async lock to prevent concurrent token refresh operations
        self._refresh_lock = asyncio.Lock()

        # Ensure token cache directory exists
        self._auth_config.token_cache_dir.mkdir(parents=True, exist_ok=True)

        # Load credentials from unified auth system
        self._load_credentials()

    @property
    def token_url(self) -> str:
        """Get the OAuth2 token endpoint URL."""
        return self._auth_config.token_url

    @property
    def userinfo_url(self) -> str:
        """Get the OAuth2 userinfo endpoint URL."""
        return self._auth_config.userinfo_url

    def _load_credentials(self) -> None:
        """Load credentials using unified auth system with proper priority handling."""
        # Get unified credentials with proper priority:
        # 1. CLI arguments (highest priority)
        # 2. .env file variables  
        # 3. Environment variables
        # 4. Config file values (from auth_config)
        unified_creds = get_unified_credentials(
            cli_username=self._cli_username,
            cli_password=self._cli_password,
            cli_client_id=self._cli_client_id,
            cli_client_secret=self._cli_client_secret,
        )

        # If unified auth didn't find credentials, try config file and .netrc fallback
        username = unified_creds.username or self._auth_config.username
        password = unified_creds.password or self._auth_config.password
        client_id = unified_creds.client_id
        client_secret = unified_creds.client_secret

        # Fallback to .netrc if still no username/password
        if not username or not password:
            netrc_creds = self._load_netrc_credentials()
            if netrc_creds:
                username = username or netrc_creds.get("username")
                password = password or netrc_creds.get("password")

        # Create credentials object if we have enough information
        if username and password:
            self._credentials = CDSECredentials(
                username=username,
                password=password,
                client_id=client_id,
                client_secret=client_secret,
            )
            
            # Log credential sources (without sensitive data)
            sources = []
            if self._cli_username: sources.append("CLI username")
            if self._cli_password: sources.append("CLI password")
            if not self._cli_username and username: sources.append("env/config username")
            if not self._cli_password and password: sources.append("env/config password")
            if sources:
                logger.debug(f"Authentication credentials loaded from: {', '.join(sources)}")

    def _load_netrc_credentials(self) -> dict[str, str] | None:
        """Load credentials from .netrc file."""
        try:
            netrc_auth = netrc.netrc()
            # Try to get credentials for dataspace.copernicus.eu
            for host in ["dataspace.copernicus.eu", "identity.dataspace.copernicus.eu"]:
                try:
                    username, _, password = netrc_auth.authenticators(host)
                    if username and password:
                        return {"username": username, "password": password}
                except TypeError:
                    continue
            return None
        except (FileNotFoundError, netrc.NetrcParseError, Exception):
            return None

    def _get_token_cache_path(self, identifier: str) -> Path:
        """Get the path for token cache file."""
        return self._auth_config.token_cache_dir / f"{identifier}.json"

    def _load_cached_token(self, identifier: str) -> CDSETokenInfo | None:
        """Load cached token from disk."""
        cache_path = self._get_token_cache_path(identifier)

        try:
            if cache_path.exists():
                with cache_path.open(encoding="utf-8") as f:
                    data = json.load(f)

                token_info = CDSETokenInfo(
                    access_token=data["access_token"],
                    token_type=data["token_type"],
                    expires_in=data["expires_in"],
                    refresh_token=data.get("refresh_token"),
                    scope=data.get("scope"),
                    issued_at=datetime.fromisoformat(data["issued_at"]),
                )

                if not token_info.is_expired:
                    return token_info
                # Remove expired token
                cache_path.unlink()

        except Exception as e:
            logger.warning(f"Failed to load cached token: {e}")

        return None

    def _save_token_cache(self, identifier: str, token_info: CDSETokenInfo) -> None:
        """Save token to cache."""
        cache_path = self._get_token_cache_path(identifier)

        try:
            data = {
                "access_token": token_info.access_token,
                "token_type": token_info.token_type,
                "expires_in": token_info.expires_in,
                "refresh_token": token_info.refresh_token,
                "scope": token_info.scope,
                "issued_at": token_info.issued_at.isoformat(),
            }

            with cache_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)

            # Set secure permissions
            cache_path.chmod(0o600)

        except Exception as e:
            logger.warning(f"Failed to save token cache: {e}")

    def _clear_token_cache(self, identifier: str) -> None:
        """Clear cached token."""
        cache_path = self._get_token_cache_path(identifier)
        try:
            if cache_path.exists():
                cache_path.unlink()
        except Exception as e:
            logger.warning(f"Failed to clear token cache: {e}")

    async def _make_token_request(self, data: dict[str, Any]) -> CDSETokenInfo:
        """Make a token request to the CDSE OAuth2 endpoint."""
        headers = {
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        }

        # Get network configuration
        network_config = self._config.network

        async with httpx.AsyncClient(
            verify=network_config.verify_ssl,
            proxy=network_config.proxy_url,
            follow_redirects=network_config.follow_redirects,
        ) as client:
            try:
                # Get timeout from API client config
                timeout = self._config.api_client.timeout

                response = await client.post(
                    self.token_url,
                    data=data,
                    headers=headers,
                    timeout=timeout,
                )

                if response.status_code != 200:
                    error_detail = ""
                    try:
                        error_data = response.json()
                        error_detail = error_data.get(
                            "error_description",
                            error_data.get("error", ""),
                        )
                    except Exception:
                        error_detail = response.text

                    raise CDSEInvalidCredentialsError(
                        f"Token request failed with status {response.status_code}: {error_detail}",
                    )

                token_data = response.json()

                return CDSETokenInfo(
                    access_token=token_data["access_token"],
                    token_type=token_data.get("token_type", "Bearer"),
                    expires_in=token_data.get("expires_in", 3600),
                    refresh_token=token_data.get("refresh_token"),
                    scope=token_data.get("scope"),
                    issued_at=datetime.now(),
                )

            except httpx.RequestError as e:
                raise CDSEAuthenticationError(
                    f"Network error during token request: {e}",
                ) from e
            except json.JSONDecodeError as e:
                raise CDSEAuthenticationError(
                    f"Invalid token response format: {e}",
                ) from e
            except KeyError as e:
                raise CDSEAuthenticationError(
                    f"Invalid token response format: missing {e}",
                ) from e

    async def authenticate(
        self,
        username: str | None = None,
        password: str | None = None,
    ) -> str:
        """Authenticate using username/password flow.

        Args:
            username: Username (optional if configured)
            password: Password (optional if configured)

        Returns:
            Access token

        Raises:
            CDSEAuthenticationError: If authentication fails
        """
        # Use provided credentials or fall back to configured ones
        if username and password:
            credentials = CDSECredentials(username=username, password=password)
        elif self._credentials:
            credentials = self._credentials
        else:
            raise CDSEAuthenticationError("No credentials provided or configured")

        # Check for cached token
        cache_identifier = f"user_{credentials.username}"
        cached_token = self._load_cached_token(cache_identifier)
        if cached_token:
            self._token_info = cached_token
            self._current_cache_identifier = cache_identifier
            return cached_token.access_token

        # Make token request
        token_data = {
            "grant_type": "password",
            "username": credentials.username,
            "password": credentials.password,
        }

        # Add client credentials (required by CDSE API)
        if credentials.client_id and credentials.client_secret:
            token_data["client_id"] = credentials.client_id
            token_data["client_secret"] = credentials.client_secret
        else:
            # Use default CDSE public client credentials for password grant
            token_data["client_id"] = "cdse-public"

        try:
            token_info = await self._make_token_request(token_data)
            self._token_info = token_info
            self._current_cache_identifier = cache_identifier

            # Cache the token
            self._save_token_cache(cache_identifier, token_info)

            logger.info(f"Successfully authenticated user: {credentials.username}")
            return token_info.access_token

        except CDSEAuthenticationError as e:
            # Clear any cached token on auth failure
            self._clear_token_cache(cache_identifier)
            raise CDSEAuthenticationError(f"Authentication failed: {e}") from e

    async def get_client_credentials_token(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
    ) -> str:
        """Get token using client credentials flow.

        Args:
            client_id: OAuth2 client ID (optional if configured)
            client_secret: OAuth2 client secret (optional if configured)

        Returns:
            Access token

        Raises:
            CDSEAuthenticationError: If authentication fails
        """
        # Use provided credentials or fall back to configured ones
        if client_id and client_secret:
            creds = (client_id, client_secret)
        elif (
            self._credentials
            and self._credentials.client_id
            and self._credentials.client_secret
        ):
            creds = (self._credentials.client_id, self._credentials.client_secret)
        else:
            raise CDSEAuthenticationError(
                "No client credentials provided or configured",
            )

        # Check for cached token
        cache_identifier = f"client_{creds[0]}"
        cached_token = self._load_cached_token(cache_identifier)
        if cached_token:
            self._token_info = cached_token
            self._current_cache_identifier = cache_identifier
            return cached_token.access_token

        # Make token request
        token_data = {
            "grant_type": "client_credentials",
            "client_id": creds[0],
            "client_secret": creds[1],
        }

        try:
            token_info = await self._make_token_request(token_data)
            self._token_info = token_info
            self._current_cache_identifier = cache_identifier

            # Cache the token
            self._save_token_cache(cache_identifier, token_info)

            logger.info(f"Successfully authenticated client: {creds[0]}")
            return token_info.access_token

        except CDSEAuthenticationError as e:
            # Clear any cached token on auth failure
            self._clear_token_cache(cache_identifier)
            raise CDSEAuthenticationError(
                f"Client credentials authentication failed: {e}",
            ) from e

    def get_auth_headers(self) -> dict[str, str]:
        """Get authentication headers for API requests.

        Returns:
            Dictionary with Authorization header

        Raises:
            CDSEAuthenticationError: If no valid token is available
        """
        if not self._token_info or self._token_info.is_expired:
            raise CDSEAuthenticationError(
                "No valid token available. Please authenticate first.",
            )

        return {
            "Authorization": f"{self._token_info.token_type} {self._token_info.access_token}",
        }

    async def get_auth_headers_with_refresh(self) -> dict[str, str]:
        """Get authentication headers with automatic token refresh.

        This method automatically refreshes the token if it's expired and
        a refresh token is available. Uses async locking to prevent concurrent
        refresh operations.

        Returns:
            Dictionary with Authorization header

        Raises:
            CDSEAuthenticationError: If no valid token is available and refresh fails
        """
        async with self._refresh_lock:
            # Check if token is expired and we have a refresh token
            if (
                self._token_info
                and self._token_info.is_expired
                and self._token_info.refresh_token
            ):
                try:
                    logger.debug("Token expired, attempting automatic refresh")
                    await self.refresh_token()
                    logger.debug("Token refreshed successfully")
                except CDSETokenRefreshError as e:
                    logger.warning("Token refresh failed, need to re-authenticate")
                    # Clear expired token and raise error
                    self._token_info = None
                    raise CDSEAuthenticationError(
                        "Token expired and refresh failed. Please re-authenticate.",
                    ) from e

            # If we still don't have a valid token, try to re-authenticate
            if not self._token_info or self._token_info.is_expired:
                if self._credentials:
                    try:
                        logger.info(
                            "No valid token, attempting automatic re-authentication"
                        )
                        await self.authenticate()
                        logger.info("Re-authentication successful")
                    except CDSEAuthenticationError as e:
                        logger.error("Automatic re-authentication failed")
                        raise CDSEAuthenticationError(
                            "No valid token available and re-authentication failed.",
                        ) from e
                else:
                    raise CDSEAuthenticationError(
                        "No valid token available. Please authenticate first.",
                    )

        return {
            "Authorization": f"{self._token_info.token_type} {self._token_info.access_token}",
        }

    def is_token_valid(self) -> bool:
        """Check if the current token is valid.

        Returns:
            True if token is valid and not expired
        """
        return self._token_info is not None and not self._token_info.is_expired

    async def refresh_token(self) -> str:
        """Refresh the current token using refresh token.

        Returns:
            New access token

        Raises:
            CDSETokenRefreshError: If refresh fails
        """
        if not self._token_info or not self._token_info.refresh_token:
            raise CDSETokenRefreshError("No refresh token available")

        token_data = {
            "grant_type": "refresh_token",
            "refresh_token": self._token_info.refresh_token,
        }

        try:
            token_info = await self._make_token_request(token_data)

            # Update token info but preserve refresh token if not provided
            if not token_info.refresh_token:
                token_info.refresh_token = self._token_info.refresh_token

            self._token_info = token_info

            # Update cache using the stored cache identifier from original authentication
            if self._current_cache_identifier:
                self._save_token_cache(self._current_cache_identifier, token_info)

            logger.debug("Successfully refreshed token")
            return token_info.access_token

        except CDSEAuthenticationError as e:
            raise CDSETokenRefreshError(f"Token refresh failed: {e}") from e

    async def validate_token(self, token: str | None = None) -> bool:
        """Validate a token by making a request to the userinfo endpoint.

        Args:
            token: Token to validate (optional, uses current token if not provided)

        Returns:
            True if token is valid
        """
        if not token:
            if not self._token_info:
                return False
            token = self._token_info.access_token

        headers = {"Authorization": f"Bearer {token}"}

        # Get network configuration
        network_config = self._config.network
        timeout = self._config.api_client.timeout

        async with httpx.AsyncClient(
            verify=network_config.verify_ssl,
            proxy=network_config.proxy_url,
            follow_redirects=network_config.follow_redirects,
        ) as client:
            try:
                response = await client.get(
                    self.userinfo_url,
                    headers=headers,
                    timeout=timeout,
                )
                return response.status_code == 200

            except httpx.RequestError:
                return False

    def clear_token_cache(self) -> None:
        """Clear all cached tokens."""
        try:
            for cache_file in self._auth_config.token_cache_dir.glob("*.json"):
                cache_file.unlink()
            logger.debug("All cached tokens cleared")
        except Exception as e:
            logger.warning(f"Failed to clear token cache: {e}")

    def update_config(self, config_manager=None) -> None:
        """Update authentication configuration.

        Args:
            config_manager: New configuration manager (optional)
        """
        if config_manager is not None:
            self._config_manager = config_manager

        # Reload configuration
        self._config = self._config_manager.get()
        self._auth_config = self._config.auth

        # Reload credentials
        self._load_credentials()

        # Ensure token cache directory exists
        self._auth_config.token_cache_dir.mkdir(parents=True, exist_ok=True)

    # Synchronous wrappers for backward compatibility
    def authenticate_sync(
        self,
        username: str | None = None,
        password: str | None = None,
    ) -> str:
        """Synchronous wrapper for authenticate method."""
        return asyncio.run(self.authenticate(username, password))

    def get_client_credentials_token_sync(
        self,
        client_id: str | None = None,
        client_secret: str | None = None,
    ) -> str:
        """Synchronous wrapper for get_client_credentials_token method."""
        return asyncio.run(self.get_client_credentials_token(client_id, client_secret))

    def refresh_token_sync(self) -> str:
        """Synchronous wrapper for refresh_token method."""
        return asyncio.run(self.refresh_token())

    def validate_token_sync(self, token: str | None = None) -> bool:
        """Synchronous wrapper for validate_token method."""
        return asyncio.run(self.validate_token(token))

    def get_auth_headers_with_refresh_sync(self) -> dict[str, str]:
        """Synchronous wrapper for get_auth_headers_with_refresh method."""
        return asyncio.run(self.get_auth_headers_with_refresh())

    # Backward compatibility methods
    def save_config(self, config_path: Path | None = None, **kwargs: Any) -> None:
        """Save configuration to file (backward compatibility).

        Args:
            config_path: Path to save configuration (optional)
            **kwargs: Configuration values to save
        """
        logger.warning(
            "CDSEAuth.save_config is deprecated. Use ConfigManager.save() instead.",
        )

        # Update auth configuration with provided kwargs
        for key, value in kwargs.items():
            if hasattr(self._auth_config, key):
                setattr(self._auth_config, key, value)

        # Simplified: don't save config files, just use env vars
        logger.info(
            "Config saving disabled in simplified mode - use environment variables"
        )


# Factory function for backward compatibility
def create_auth(
    config_path: Path | None = None,
    username: str | None = None,
    password: str | None = None,
    client_id: str | None = None,
    client_secret: str | None = None,
) -> CDSEAuth:
    """Create CDSEAuth instance with optional configuration.

    Args:
        config_path: Path to configuration file (ignored for compatibility)
        username: Username for authentication (passed as CLI parameter for highest priority)
        password: Password for authentication (passed as CLI parameter for highest priority)
        client_id: OAuth2 client ID (passed as CLI parameter for highest priority)
        client_secret: OAuth2 client secret (passed as CLI parameter for highest priority)

    Returns:
        Configured CDSEAuth instance
    """
    # Pass provided credentials as CLI parameters to get highest priority
    auth = CDSEAuth(
        config_path=config_path,
        cli_username=username,
        cli_password=password,
        cli_client_id=client_id,
        cli_client_secret=client_secret,
    )

    return auth
