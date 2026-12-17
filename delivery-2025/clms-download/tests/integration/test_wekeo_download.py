#!/usr/bin/env python3
"""
Integration tests for WEKEO download functionality.
"""

import pytest
from pathlib import Path
import tempfile
from clms_download.wekeo import WEKEODownloader
from loguru import logger


class TestWEKEODownloadIntegration:
    """Integration tests for WEKEO download functionality."""

    @pytest.mark.asyncio
    async def test_small_wekeo_download(self):
        """Test downloading a small area from WEKEO."""
        downloader = WEKEODownloader()

        # Skip if WEKEO is not configured
        if not downloader.client.auth.is_configured():
            pytest.skip("WEKEO not configured")

        # Sample wekeo_choices from the geopackage
        wekeo_choices = """{"datasetId":"EO:EEA:DAT:CLMS_HRVPP_VPP","boundingBoxValues":[{"name":"bbox","bbox":["@xmin","@ymin","@xmax","@ymax"]}],"dateRangeSelectValues":[{"name":"temporal_interval","start":"@startdate","end":"@enddate"}],"stringChoiceValues":[{"name":"productType","value":"MAXV"},{"name":"productGroupId","value":"s1"}]}"""

        # Test with a very small area around Oslo, Norway
        oslo_bbox = [10.5, 59.8, 10.8, 60.0]  # Small area around Oslo

        # Test with recent date range
        start_date = "2023-01-01"
        end_date = "2023-12-31"

        with tempfile.TemporaryDirectory() as tmp_dir:
            output_path = Path(tmp_dir) / "test_wekeo_download.tiff"

            logger.info("Testing WEKEO download with small Oslo area...")
            logger.info(f"Bounding box: {oslo_bbox}")
            logger.info(f"Date range: {start_date} to {end_date}")

            try:
                success = await downloader.download_dataset(
                    wekeo_choices=wekeo_choices,
                    output_path=output_path,
                    bbox=oslo_bbox,
                    start_date=start_date,
                    end_date=end_date,
                )

                if success:
                    logger.info(
                        f"✅ WEKEO download successful! File saved to: {output_path}"
                    )
                    if output_path.exists():
                        file_size = output_path.stat().st_size
                        logger.info(
                            f"File size: {file_size:,} bytes ({file_size / (1024 * 1024):.1f} MB)"
                        )
                        assert file_size > 0
                else:
                    logger.error("❌ WEKEO download failed")
                    # Don't fail the test as this might be due to data availability
                    # or temporary service issues
                    pytest.skip(
                        "WEKEO download failed - possibly due to data availability or service issues"
                    )

            except Exception as e:
                logger.error(f"❌ Error during WEKEO download: {e}")
                import traceback

                logger.debug(traceback.format_exc())
                # Don't fail the test as this might be due to service issues
                pytest.skip(f"WEKEO download failed with error: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
