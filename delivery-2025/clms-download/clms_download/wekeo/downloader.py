"""
WEKEO downloader module.

This module handles downloading of WEKEO-hosted datasets,
including the complete download workflow.
"""

import json
from pathlib import Path
from typing import Any
from loguru import logger
import aiofiles

from .client import WEKEOClient
from .utils import process_wekeo_query, estimate_dataset_size
from .types import WEKEODownloadRequest


class WEKEODownloader:
    """Handle downloading of WEKEO-hosted datasets."""

    def __init__(self, client: WEKEOClient | None = None):
        """Initialize WEKEO downloader."""
        self.client = client or WEKEOClient()

    async def download_dataset(
        self,
        wekeo_choices: str,
        output_path: Path,
        bbox: list[float] | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> bool:
        """
        Download a dataset from WEKEO using the HDA API workflow.

        Args:
            wekeo_choices: JSON string with WEKEO query parameters
            output_path: Path where to save the downloaded file
            bbox: Bounding box [xmin, ymin, xmax, ymax]
            start_date: Start date in YYYY-MM-DD format
            end_date: End date in YYYY-MM-DD format

        Returns:
            True if download succeeded, False otherwise
        """
        try:
            logger.info(f"Starting WEKEO download to {output_path}")

            # Step 1: Parse and build query
            query = process_wekeo_query(
                wekeo_choices, bbox=bbox, start_date=start_date, end_date=end_date
            )
            logger.debug(f"WEKEO query: {json.dumps(query, indent=2)}")

            # Step 2: Accept license (try but don't fail if already accepted)
            dataset_id = query.get("datasetId")
            if dataset_id:
                try:
                    self.client.accept_license(dataset_id)
                except Exception as e:
                    logger.debug(
                        f"License acceptance note: {e} (may already be accepted)"
                    )

            # Step 3: Search for data
            logger.info("Searching for data on WEKEO...")
            search_result = self.client.search_data(query)

            # Check if we got direct results or a job ID
            if "features" in search_result:
                return await self._handle_direct_results(
                    search_result, output_path, query
                )
            elif "jobId" in search_result:
                return await self._handle_job_results(search_result, output_path)
            else:
                logger.error(f"Unexpected search result format: {search_result}")
                return False

        except Exception as e:
            logger.error(f"Error downloading WEKEO dataset: {e}")
            import traceback

            logger.debug(traceback.format_exc())
            return False

    async def _handle_direct_results(
        self, search_result: dict[str, Any], output_path: Path, query: dict[str, Any]
    ) -> bool:
        """Handle direct search results (newer API format)."""
        logger.info("Received direct search results from WEKEO")
        features = search_result.get("features", [])

        if not features:
            logger.error("No files found matching the search criteria")
            return False

        logger.info(f"Found {len(features)} files to download")

        # For now, download the first file
        first_feature = features[0]
        file_props = first_feature.get("properties", {})
        file_location = file_props.get("location", "")
        file_size = file_props.get("size", 0)
        file_id = first_feature.get("id", "unknown")

        if not file_location:
            logger.error(f"No file location found in feature: {first_feature}")
            return False

        logger.info(f"Downloading file: {file_id}")
        logger.info(f"Location: {file_location}")
        logger.info(f"Size: {file_size:,} bytes ({file_size / (1024 * 1024):.1f} MB)")

        # Request download access for this specific file
        download_request = WEKEODownloadRequest(
            dataset_id=query.get("dataset_id") or "",
            product_id=file_id,
            location=file_location,
        )

        try:
            download_result = self.client.initiate_download(dict(download_request))

            if "download_id" in download_result:
                download_id = download_result["download_id"]
                logger.info(f"Download initiated with ID: {download_id}")

                # Download the file content
                logger.info(f"Downloading file content to {output_path}...")
                file_content = self.client.download_file(download_id)

                # Ensure output directory exists
                output_path.parent.mkdir(parents=True, exist_ok=True)

                # Save file
                async with aiofiles.open(output_path, "wb") as f:
                    await f.write(file_content)

                actual_size = len(file_content)
                logger.info(
                    f"Successfully downloaded WEKEO file: {output_path} ({actual_size:,} bytes)"
                )
                return True
            else:
                logger.error(f"No download ID returned: {download_result}")
                return False

        except Exception as e:
            logger.error(f"Error downloading file: {e}")
            return await self._handle_s3_fallback(file_location)

    async def _handle_job_results(
        self, search_result: dict[str, Any], output_path: Path
    ) -> bool:
        """Handle async job results (older API format)."""
        logger.info("Received job ID from WEKEO (async processing)")
        job_id = search_result["jobId"]
        logger.warning("Async job processing not fully implemented yet")
        return False

    async def _handle_s3_fallback(self, file_location: str) -> bool:
        """Handle S3 location fallback."""
        if file_location.startswith("s3://"):
            logger.error(f"S3 location requires special handling: {file_location}")
            logger.info(
                "Note: This file is stored on S3 and may require different access methods"
            )
            return False
        return False

    def estimate_download_time(self, wekeo_choices: str, **kwargs: Any) -> int:
        """
        Estimate download time for a WEKEO dataset.

        Args:
            wekeo_choices: JSON string with WEKEO query parameters
            **kwargs: Additional parameters like bbox, start_date, end_date

        Returns:
            Estimated time in seconds
        """
        # Get estimated size
        estimated_size = estimate_dataset_size(wekeo_choices, **kwargs)

        # Estimate download speed (conservative estimate: 10 MB/s)
        download_speed_mbps = 10 * 1024 * 1024  # 10 MB/s in bytes

        # Calculate time in seconds
        estimated_time = estimated_size / download_speed_mbps

        # Add overhead for processing time
        processing_overhead = 120  # 2 minutes
        estimated_time += processing_overhead

        # Minimum 2 minutes, maximum 2 hours for safety
        return max(120, min(7200, int(estimated_time)))
