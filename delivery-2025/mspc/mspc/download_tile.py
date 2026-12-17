"""Tile-based download manager for Sentinel-2 time series data.

This module provides the TileDownloader class for downloading Sentinel-2 data
organized by MGRS tile with time series folder structure.
"""

import pystac
from pathlib import Path
from loguru import logger
from datetime import datetime
from typing import TYPE_CHECKING
import re
from tqdm import tqdm

from .exceptions import MspcDownloadError
from .download import MspcDownloader

if TYPE_CHECKING:
    from .client import MspcClient


class TileDownloader:
    """Sentinel-2 tile-based download manager with time series organization.

    This class handles downloading Sentinel-2 data for specific MGRS tiles
    with organized folder structure by tile and product date.

    Examples:
        Basic tile download:
        >>> from mspc.client import MspcClient
        >>> from mspc.download_tile import TileDownloader
        >>> client = MspcClient()
        >>> downloader = TileDownloader(client)
        >>> files = downloader.download_tile_timeseries(
        ...     tile_id="31TCJ",
        ...     start_date="2024-11-01",
        ...     end_date="2024-11-15",
        ...     output_dir=Path("./downloads")
        ... )
    """

    def __init__(
        self,
        client: "MspcClient",
        max_workers: int = 4,
        overwrite: bool = False,
        resume: bool = True,
    ):
        """Initialize tile downloader.

        Args:
            client: Initialized MspcClient instance.
            max_workers: Maximum concurrent downloads.
            overwrite: Force redownload of existing files.
            resume: Enable smart resume for partial downloads.
        """
        self.client = client
        self.downloader = MspcDownloader(
            max_workers=max_workers, overwrite=overwrite, resume=resume
        )

    def download_tile_timeseries(
        self,
        tile_id: str,
        start_date: str,
        end_date: str,
        output_dir: Path | str,
        max_cloud_cover: float = 100.0,
        assets: list[str] | None = None,
        naming_scheme: str = "compact",
    ) -> list[Path]:
        """Download Sentinel-2 time series for a specific MGRS tile.

        Args:
            tile_id: MGRS tile identifier (e.g., "31TCJ").
            start_date: Start date in YYYY-MM-DD format.
            end_date: End date in YYYY-MM-DD format.
            output_dir: Base output directory.
            max_cloud_cover: Maximum cloud cover percentage (0-100).
            assets: List of asset names to download (None for all).
            naming_scheme: Folder naming scheme ("compact", "full", "date").

        Returns:
            List of paths to downloaded files.

        Raises:
            MspcDownloadError: If download fails.

        Examples:
            >>> # Download with cloud filtering
            >>> files = downloader.download_tile_timeseries(
            ...     tile_id="31TCJ",
            ...     start_date="2024-11-01",
            ...     end_date="2024-11-15",
            ...     output_dir="./downloads",
            ...     max_cloud_cover=50.0,
            ...     assets=["B04", "B03", "B02"]
            ... )
        """
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Create tile-specific directory
            tile_dir = output_dir / tile_id
            tile_dir.mkdir(exist_ok=True)

            logger.info(
                f"Starting tile download for {tile_id} from {start_date} to {end_date}"
            )

            # Query for Sentinel-2 items
            query = (
                self.client.search_collection("sentinel-2-l2a")
                .filter_by_mgrs_tile(tile_id)
                .filter_by_time(start_date, end_date)
            )

            if max_cloud_cover < 100.0:
                query = query.filter_by_cloud_cover(max_cloud_cover)

            items = query.search()

            if not items:
                logger.warning(
                    f"No items found for tile {tile_id} between {start_date} and {end_date}"
                )
                return []

            logger.info(f"Found {len(items)} items for tile {tile_id}")

            # Filter by cloud cover and organize by date
            valid_items = []
            for item in items:
                cloud_cover = item.properties.get("eo:cloud_cover", 0)
                if cloud_cover <= max_cloud_cover:
                    valid_items.append(item)

            logger.info(
                f"Selected {len(valid_items)} items after cloud filtering (<={max_cloud_cover}%)"
            )

            if not valid_items:
                logger.warning("No items remaining after cloud cover filtering")
                return []

            # Download items organized by product
            all_downloaded_files = []

            with tqdm(
                total=len(valid_items),
                desc=f"Downloading {tile_id} items",
                unit="item",
                leave=False,
            ) as pbar:
                for item in valid_items:
                    # Create product-specific directory
                    product_dir = self._create_product_directory(
                        item, tile_dir, naming_scheme
                    )

                    # Update progress bar with current item info
                    item_date = item.properties["datetime"][
                        :10
                    ]  # Extract date (YYYY-MM-DD)
                    pbar.set_description(f"Downloading {tile_id} items [{item_date}]")

                    # Download this item
                    downloaded_files = self.downloader.download_item(
                        item=item,
                        output_dir=product_dir,
                        assets=assets,
                        location_name=tile_id,
                        naming_convention="{asset}",  # Simple asset name since organized by folders
                    )

                    all_downloaded_files.extend(downloaded_files)
                    pbar.update(1)

            logger.info(
                f"Downloaded {len(all_downloaded_files)} files for tile {tile_id}"
            )
            return all_downloaded_files

        except Exception as e:
            error_msg = f"Failed to download tile {tile_id}: {e}"
            logger.error(error_msg)
            raise MspcDownloadError(error_msg) from e

    def _create_product_directory(
        self, item: pystac.Item, tile_dir: Path, naming_scheme: str
    ) -> Path:
        """Create directory for specific product based on naming scheme.

        Args:
            item: STAC item to process.
            tile_dir: Base tile directory.
            naming_scheme: Directory naming scheme.

        Returns:
            Path to product directory.
        """
        # Extract date from item
        item_date = datetime.fromisoformat(
            item.properties["datetime"].replace("Z", "+00:00")
        )
        date_str = item_date.strftime("%Y%m%d")

        if naming_scheme == "full":
            # Full product URI: S2A_MSIL2A_20241102T104211_N0511_R008_T31TCJ_20241102T151350
            product_uri = item.properties.get("s2:product_uri", item.id)
            # Remove .SAFE extension if present
            if product_uri.endswith(".SAFE"):
                product_uri = product_uri[:-5]
            folder_name = product_uri

        elif naming_scheme == "date":
            # Simple date-based naming: 20241102
            folder_name = date_str

        else:  # compact (default)
            # Compact naming: 20241102_S2A_R008
            platform = "S2A" if "S2A" in item.id else "S2B"

            # Extract relative orbit number from item ID
            # Format: S2A_MSIL2A_20241102T104211_R008_T31TCJ_20241102T151350
            relative_orbit_match = re.search(r"_R(\d{3})_", item.id)
            relative_orbit = (
                relative_orbit_match.group(1) if relative_orbit_match else "000"
            )

            folder_name = f"{date_str}_{platform}_R{relative_orbit}"

        product_dir = tile_dir / folder_name
        product_dir.mkdir(exist_ok=True)

        logger.debug(f"Created product directory: {product_dir}")
        return product_dir
