#!/usr/bin/env python3
"""
Integration tests for WEKEO authentication using exact curl format.
"""

import pytest
import subprocess
import json
from clms_download.wekeo import WEKEOAuth
from loguru import logger


class TestWEKEOAuthIntegration:
    """Integration tests for WEKEO authentication."""

    def test_with_curl(self):
        """Test authentication using curl command exactly as documented."""
        auth = WEKEOAuth()

        if not auth.is_configured():
            pytest.skip("WEKEO not configured")

        username = auth.config["username"]
        password = auth.config["password"]

        # Use the exact curl command from WEKEO documentation
        curl_cmd = [
            "curl",
            "-X",
            "POST",
            "-H",
            "Content-Type: application/json",
            "-d",
            f'{{"username":"{username}","password":"{password}"}}',
            "https://gateway.prod.wekeo2.eu/hda-broker/gettoken",
        ]

        logger.info("Testing with exact curl command from WEKEO docs...")
        logger.info(
            f'Command: {" ".join(curl_cmd[:6])} \'{{"username":"{username}","password":"***"}}\' {curl_cmd[-1]}'
        )

        try:
            result = subprocess.run(
                curl_cmd, capture_output=True, text=True, timeout=30
            )

            logger.info(f"Exit code: {result.returncode}")
            logger.info(f"stdout: {result.stdout}")
            if result.stderr:
                logger.info(f"stderr: {result.stderr}")

            if result.returncode == 0:
                try:
                    response_data = json.loads(result.stdout)
                    if "access_token" in response_data:
                        logger.info("✅ Authentication successful with curl!")
                        logger.info(
                            f"Token (first 20 chars): {response_data['access_token'][:20]}..."
                        )
                        assert True
                    else:
                        logger.error(f"❌ No access token in response: {response_data}")
                        pytest.fail(f"No access token in response: {response_data}")
                except json.JSONDecodeError:
                    logger.error(f"❌ Invalid JSON response: {result.stdout}")
                    pytest.fail(f"Invalid JSON response: {result.stdout}")
            else:
                logger.error("❌ Curl command failed")
                pytest.fail(f"Curl command failed with exit code {result.returncode}")

        except subprocess.TimeoutExpired:
            logger.error("❌ Request timed out")
            pytest.fail("Request timed out")
        except Exception as e:
            logger.error(f"❌ Error running curl: {e}")
            pytest.fail(f"Error running curl: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
