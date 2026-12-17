"""
CLMS authentication module.

This module provides authentication functionality for CLMS API using JWT tokens.
"""

import time
import jwt
from pathlib import Path
from loguru import logger
import httpx
from ruamel.yaml import YAML


class CLMSAuth:
    """Handle CLMS API authentication using JWT tokens."""

    def __init__(self, config_path: Path | None = None):
        """Initialize authentication with config file or environment variables."""
        self.config_path = config_path or Path.home() / ".clms_config.yml"
        self.access_token: str | None = None
        self.token_expires_at: float | None = None
        self.config = self._load_config()

    def _load_config(self) -> dict:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            logger.warning(f"Config file not found at {self.config_path}")
            return {}

        yaml = YAML(typ="safe")
        try:
            with open(self.config_path) as f:
                config = yaml.load(f)
            return config or {}
        except Exception as e:
            logger.error(f"Error loading config: {e}")
            return {}

    def _create_jwt_token(self) -> str:
        """Create JWT token for authentication."""
        if not self.config.get("private_key") or not self.config.get("client_id"):
            raise ValueError("private_key and client_id must be configured")

        # JWT payload
        now = int(time.time())
        payload = {
            "iss": self.config["client_id"],
            "sub": self.config.get(
                "user_id", self.config["client_id"]
            ),  # Use user_id if available, fallback to client_id
            "aud": self.config.get(
                "token_endpoint", "https://land.copernicus.eu/@@oauth2-token"
            ),
            "exp": now + 300,  # 5 minutes
            "iat": now,
            "jti": str(now),  # Unique token ID
        }

        # Create and sign JWT
        token = jwt.encode(payload, self.config["private_key"], algorithm="RS256")

        return token

    def _get_access_token(self) -> str:
        """Get access token using JWT assertion."""
        jwt_token = self._create_jwt_token()

        token_endpoint = self.config.get(
            "token_endpoint", "https://land.copernicus.eu/@@oauth2-token"
        )

        data = {
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": jwt_token,
        }

        try:
            response = httpx.post(token_endpoint, data=data)
            response.raise_for_status()

            token_data = response.json()
            self.access_token = token_data["access_token"]
            expires_in = token_data.get("expires_in", 3600)  # Default 1 hour
            self.token_expires_at = (
                time.time() + expires_in - 60
            )  # Refresh 1 minute early

            logger.debug("Successfully obtained access token")
            return self.access_token

        except httpx.HTTPError as e:
            logger.error(f"Error obtaining access token: {e}")
            raise

    def get_auth_headers(self) -> dict[str, str]:
        """Get authentication headers for API requests."""
        if not self.access_token or (
            self.token_expires_at and time.time() >= self.token_expires_at
        ):
            self._get_access_token()

        return {
            "Authorization": f"Bearer {self.access_token}",
            "Content-Type": "application/json",
        }

    def is_configured(self) -> bool:
        """Check if authentication is properly configured."""
        return bool(self.config.get("private_key") and self.config.get("client_id"))

    def save_config(
        self,
        client_id: str,
        private_key: str,
        token_endpoint: str | None = None,
        user_id: str | None = None,
    ) -> None:
        """Save authentication configuration."""
        config = {
            "client_id": client_id,
            "private_key": private_key,
            "token_endpoint": token_endpoint
            or "https://land.copernicus.eu/@@oauth2-token",
        }

        if user_id:
            config["user_id"] = user_id

        yaml = YAML()
        with open(self.config_path, "w") as f:
            yaml.dump(config, f)

        self.config = config
        logger.info(f"Configuration saved to {self.config_path}")
