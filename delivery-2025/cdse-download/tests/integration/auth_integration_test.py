"""Integration tests for CDSEAuth authentication module.

These tests verify end-to-end authentication scenarios including:
- Real configuration file handling
- Token caching behavior
- Environment variable integration
- Network error handling
- Configuration priority resolution
"""

import os
from unittest.mock import patch

import httpx
import pytest
import respx

from cdse_download.auth import CDSEAuth


class TestCDSEAuthIntegration:
    """Integration tests for CDSEAuth class."""

    @pytest.mark.integration
    def test_environment_variable_only_config(self):
        """Test authentication using only environment variables."""
        with (
            patch.dict(
                os.environ,
                {
                    "CDSE_USERNAME": "env_only_user",
                    "CDSE_PASSWORD": "env_only_pass",
                },
            ),
            respx.mock(
                base_url="https://identity.dataspace.copernicus.eu",
                assert_all_called=False,
            ) as mock,
        ):
            mock.post("/auth/realms/CDSE/protocol/openid-connect/token").mock(
                return_value=httpx.Response(
                    200,
                    json={
                        "access_token": "env_token",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                    },
                )
            )

            auth = CDSEAuth()

            # Verify environment variables loaded
            assert auth._credentials.username == "env_only_user"
            assert auth._credentials.password == "env_only_pass"

            # Authenticate using environment credentials
            token = auth.authenticate_sync()
            assert token == "env_token"


class TestCDSEAuthIntegrationEdgeCases:
    """Integration tests for edge cases and error conditions."""
