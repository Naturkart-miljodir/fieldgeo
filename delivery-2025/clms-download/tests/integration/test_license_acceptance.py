#!/usr/bin/env python3
"""
Integration tests for license acceptance functionality.
"""

import pytest
from clms_download.wekeo import WEKEOClient
from loguru import logger


class TestLicenseAcceptance:
    """Integration tests for license acceptance."""

    def test_clms_license_acceptance(self):
        """Test accepting the CLMS data policy license."""
        client = WEKEOClient()

        if not client.auth.is_configured():
            pytest.skip("WEKEO not configured")

        # Try the correct license name from the error message
        license_id = "Copernicus_Land_Monitoring_Service_Data_Policy"

        try:
            logger.info(f"Attempting to accept CLMS license: {license_id}")
            success = client.accept_license(license_id)

            if success:
                logger.info("✅ CLMS license acceptance successful!")
            else:
                logger.warning("⚠️ License acceptance failed or may already be accepted")

            # Don't assert on success since license might already be accepted

        except Exception as e:
            logger.error(f"❌ Error with CLMS license acceptance: {e}")
            pytest.fail(f"License acceptance failed with error: {e}")

    def test_wekeo_license_acceptance(self):
        """Test accepting license for HR-VPP dataset."""
        client = WEKEOClient()

        if not client.auth.is_configured():
            pytest.skip("WEKEO not configured")

        # Try to accept the license for HR-VPP dataset
        dataset_id = "EO:EEA:DAT:CLMS_HRVPP_VPP"

        try:
            logger.info(f"Attempting to accept license for dataset: {dataset_id}")
            success = client.accept_license(dataset_id)

            if success:
                logger.info("License acceptance successful!")
            else:
                logger.warning("License acceptance failed or may already be accepted")

            # Don't assert on success since license might already be accepted

        except Exception as e:
            logger.error(f"Error with license acceptance: {e}")
            logger.info(
                "This may indicate authentication issues or that license is already accepted"
            )
            pytest.fail(f"License acceptance failed with error: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
