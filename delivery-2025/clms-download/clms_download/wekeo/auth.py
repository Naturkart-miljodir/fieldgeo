"""
WEKEO API authentication module.

This module handles authentication for the WEKEO API, including
token management and configuration handling.
"""

import time
from pathlib import Path
from typing import Any
from loguru import logger
import httpx
from ruamel.yaml import YAML


class WEKEOAuth:
    """Handle WEKEO API authentication."""

    def __init__(self, config_path: Path | None = None):
        """Initialize WEKEO authentication with config file."""
        self.config_path = config_path or Path.home() / ".wekeo_config.yml"
        self.access_token: str | None = None
        self.token_expires_at: float | None = None
        self.config = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        """Load configuration from YAML file."""
        if not self.config_path.exists():
            logger.warning(f"WEKEO config file not found at {self.config_path}")
            return {}

        yaml = YAML(typ="safe")
        try:
            with open(self.config_path) as f:
                config = yaml.load(f)
            return config or {}
        except Exception as e:
            logger.error(f"Error loading WEKEO config: {e}")
            return {}

    def _get_access_token(self) -> str:
        """Get access token from WEKEO."""
        if not self.config.get("username") or not self.config.get("password"):
            raise ValueError("WEKEO username and password must be configured")

        base_url = self.config.get("base_url", "https://gateway.prod.wekeo2.eu")
        token_endpoint = f"{base_url}/hda-broker/gettoken"

        data = {
            "username": self.config["username"],
            "password": self.config["password"],
        }

        try:
            with httpx.Client(timeout=30.0) as client:
                # Try JSON format first (as per documentation)
                response = client.post(token_endpoint, json=data)

                # If JSON fails with 400, try form data format
                if response.status_code == 400:
                    logger.debug("JSON format failed, trying form data format...")
                    response = client.post(token_endpoint, data=data)
                response.raise_for_status()

                token_data = response.json()
                self.access_token = token_data["access_token"]
                # WEKEO tokens expire after 1 hour
                self.token_expires_at = time.time() + 3540  # 59 minutes

                logger.debug("Successfully obtained WEKEO access token")
                return self.access_token

        except httpx.HTTPError as e:
            logger.error(f"Error obtaining WEKEO access token: {e}")
            raise

    def get_auth_headers(self) -> dict[str, str]:
        """Get authentication headers for WEKEO API requests."""
        if not self.access_token or (
            self.token_expires_at and time.time() >= self.token_expires_at
        ):
            self._get_access_token()

        return {
            "Authorization": f"Bearer {self.access_token}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        }

    def is_configured(self) -> bool:
        """Check if WEKEO authentication is properly configured."""
        return bool(self.config.get("username") and self.config.get("password"))

    def save_config(
        self,
        username: str,
        password: str,
        base_url: str | None = None,
    ) -> None:
        """Save WEKEO authentication configuration."""
        config = {
            "username": username,
            "password": password,
            "base_url": base_url or "https://gateway.prod.wekeo2.eu",
        }

        yaml = YAML()
        with open(self.config_path, "w") as f:
            yaml.dump(config, f)

        self.config = config
        logger.info(f"WEKEO configuration saved to {self.config_path}")
