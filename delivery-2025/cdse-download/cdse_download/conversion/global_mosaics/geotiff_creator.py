"""Global Mosaics GeoTIFF creation utilities.

This module provides functionality to create standardized GeoTIFF files
for Global Mosaics products.
"""

import tempfile
from pathlib import Path
from typing import Any

import rasterio
from loguru import logger
from rasterio.crs import CRS

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.geotiff_generation import (
    create_standardized_geotiff,
)
from cdse_download.models.global_mosaics import (
    GlobalMosaicsCoordinateSystem,
    GlobalMosaicsMetadata,
)
from cdse_download.models.types import CDSEProduct


class GlobalMosaicsGeoTIFFCreator:
    """Creates standardized GeoTIFF files for Global Mosaics products."""

    def __init__(self, options: ConversionOptions):
        """Initialize the GeoTIFF creator.

        Args:
            options: Conversion options
        """
        self.options = options

    async def convert_to_cog(
        self,
        input_path: Path,
        output_path: Path,
        product: CDSEProduct,
        gm_metadata: GlobalMosaicsMetadata,
        band_info_list: list[dict[str, Any]],
        additional_tags: dict[str, str],
    ) -> Path:
        """Convert file to COG-compliant GeoTIFF with optimization.

        Args:
            input_path: Path to input file
            output_path: Path for COG output
            product: Original product information
            gm_metadata: Global Mosaics metadata
            band_info_list: List of band information
            additional_tags: Additional metadata tags

        Returns:
            Path to created COG
        """
        logger.info("Converting to COG-compliant GeoTIFF with optimization")

        # Determine target CRS if not set
        target_crs = None
        with rasterio.open(input_path) as src:
            if src.crs is None:
                logger.warning(
                    "Input file has no CRS, setting default based on coordinate system"
                )
                if (
                    gm_metadata.coordinate_system
                    == GlobalMosaicsCoordinateSystem.EPSG_4326
                ):
                    target_crs = CRS.from_epsg(4326)
                elif (
                    gm_metadata.coordinate_system
                    == GlobalMosaicsCoordinateSystem.EPSG_3857
                ):
                    target_crs = CRS.from_epsg(3857)
                else:
                    target_crs = CRS.from_epsg(4326)  # Default to WGS84

        # For Global Mosaics multi-band files, we need to create a modified approach
        # that preserves the multi-band structure while using standardized utilities
        return await self.create_standardized_multiband_geotiff(
            input_path=input_path,
            output_path=output_path,
            product=product,
            band_info_list=band_info_list,
            target_crs=target_crs,
            additional_tags=additional_tags,
        )

    async def create_standardized_multiband_geotiff(
        self,
        input_path: Path,
        output_path: Path,
        product: CDSEProduct,
        band_info_list: list[dict[str, Any]],
        target_crs: CRS | None,
        additional_tags: dict[str, str],
    ) -> Path:
        """Create standardized GeoTIFF for multi-band Global Mosaics files.

        Args:
            input_path: Path to input multi-band file
            output_path: Path for COG output
            product: Original product information
            band_info_list: List of band information dictionaries
            target_crs: Target CRS (if different from input)
            additional_tags: Additional metadata tags

        Returns:
            Path to created COG
        """
        # For multi-band files, we need to split into individual bands
        # then use create_standardized_geotiff to stack them properly
        temp_dir = Path(tempfile.mkdtemp())
        temp_band_paths = []

        try:
            # Extract individual bands to temporary files
            with rasterio.open(input_path) as src:
                # Use existing CRS if target not specified
                if target_crs is None:
                    target_crs = src.crs

                # Create individual band files
                for i in range(1, src.count + 1):
                    temp_band_path = temp_dir / f"band_{i}.tif"

                    # Copy source profile and update for single band
                    profile = src.profile.copy()
                    profile.update(count=1)

                    # Write single band
                    with rasterio.open(temp_band_path, "w", **profile) as dst:
                        dst.write(src.read(i), 1)

                    temp_band_paths.append(temp_band_path)

            # Use create_standardized_geotiff to create the final output
            return create_standardized_geotiff(
                input_bands=temp_band_paths,
                output_path=output_path,
                product=product,
                band_info=band_info_list,
                target_resolution=None,  # Use native resolution
                target_crs=target_crs,
                compress=self.options.compress_output,
                create_overviews=True,
                validate_output=True,
                collection_type="GLOBAL-MOSAICS",
                converter_version="2.0",
                additional_tags=additional_tags,
            )

        finally:
            # Clean up temporary files
            for temp_path in temp_band_paths:
                if temp_path.exists():
                    temp_path.unlink()
            if temp_dir.exists():
                temp_dir.rmdir()
