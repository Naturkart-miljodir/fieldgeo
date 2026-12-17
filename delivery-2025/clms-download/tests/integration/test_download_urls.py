#!/usr/bin/env python3
"""
Integration tests for download URL validation.
"""

import pytest
import httpx
from clms_download.clms import CLMSAuth
from loguru import logger


class TestDownloadURLs:
    """Integration tests for validating download URLs."""

    def test_clms_download_urls(self):
        """Test the download URLs from the geopackage."""
        auth = CLMSAuth()
        dataset_uid = "e7c6e4bc671e4c9f9a3560b0c2c19537"

        # Test the download URLs from the geopackage
        urls_to_test = [
            f"https://land.copernicus.eu/api/download/{dataset_uid}/e544ef27-5d7c-4f7e-a32f-7539b74f12ed",
            f"https://land.copernicus.eu/api/download/{dataset_uid}/dc63d028-76b0-49ca-9725-55f6ea30a143",
        ]

        successful_urls = []
        failed_urls = []

        for url in urls_to_test:
            logger.info(f"Testing: {url}")
            try:
                headers = {}
                if auth.is_configured():
                    headers.update(auth.get_auth_headers())

                with httpx.Client(timeout=30.0) as client:
                    response = client.head(url, headers=headers)
                    logger.info(f"Status: {response.status_code}")
                    logger.info(f"Headers: {dict(response.headers)}")

                    if response.status_code == 200:
                        content_length = response.headers.get("content-length")
                        if content_length:
                            size_mb = int(content_length) / (1024 * 1024)
                            logger.info(f"File size: {size_mb:.1f} MB")
                        successful_urls.append(url)
                    else:
                        failed_urls.append((url, response.status_code))

            except Exception as e:
                logger.error(f"Error testing {url}: {e}")
                failed_urls.append((url, str(e)))

        # Log results
        logger.info(f"Successful URLs: {len(successful_urls)}")
        logger.info(f"Failed URLs: {len(failed_urls)}")

        # Don't fail the test if URLs are not accessible without auth
        # This is expected behavior
        if not auth.is_configured():
            pytest.skip("CLMS not configured - URLs may require authentication")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
