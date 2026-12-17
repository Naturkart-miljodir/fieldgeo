"""Authentication handling for CDSE downloads.

Provides authentication management and header preparation for download operations.
"""

from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.exceptions import CDSEAuthenticationError
from cdse_download.exceptions import CDSEDownloadError


class DownloadAuthHandler:
    """Handles authentication for download operations."""

    def __init__(self, auth: CDSEAuth):
        """Initialize authentication handler.

        Args:
            auth: CDSE authentication instance
        """
        self.auth = auth

    async def get_authenticated_headers(self) -> dict[str, str]:
        """Get authentication headers for download requests.

        Returns:
            Dictionary of headers for authenticated requests

        Raises:
            CDSEDownloadError: If authentication fails
        """
        try:
            # Use the automatic refresh/reauthentication method
            return await self.auth.get_auth_headers_with_refresh()

        except CDSEAuthenticationError as e:
            logger.error("Authentication failed after automatic retry")
            raise CDSEDownloadError(f"Authentication failed: {e}") from e

    def is_authenticated(self) -> bool:
        """Check if authentication is currently valid.

        Returns:
            True if authentication is valid
        """
        try:
            # Try to get headers - if this fails, auth is invalid
            self.auth.get_auth_headers()
            return True
        except CDSEAuthenticationError:
            return False

    async def ensure_authenticated(self) -> None:
        """Ensure authentication is valid, refreshing if necessary.

        Raises:
            CDSEDownloadError: If authentication cannot be established
        """
        try:
            # Use the automatic refresh/reauthentication method to ensure valid token
            await self.auth.get_auth_headers_with_refresh()
            logger.debug("Authentication verified and valid")
        except CDSEAuthenticationError as e:
            logger.error("Authentication cannot be established")
            raise CDSEDownloadError(f"Authentication failed: {e}") from e

    def get_auth_status(self) -> dict[str, any]:
        """Get current authentication status information.

        Returns:
            Dictionary with authentication status details
        """
        try:
            is_valid = self.is_authenticated()
            return {
                "is_authenticated": is_valid,
                "auth_type": type(self.auth).__name__,
                "has_token": hasattr(self.auth, "token")
                and self.auth.token is not None,
                "token_expires": getattr(self.auth, "token_expires", None),
            }
        except Exception as e:
            return {
                "is_authenticated": False,
                "auth_type": type(self.auth).__name__,
                "error": str(e),
            }
