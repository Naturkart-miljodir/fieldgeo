"""Global Mosaics band detection utilities.

This module provides functionality to detect bands and their properties
from Global Mosaics files.
"""

from pathlib import Path
from typing import Any

import rasterio
from loguru import logger

from cdse_download.models.global_mosaics import (
    GlobalMosaicsBand,
    GlobalMosaicsMission,
    GlobalMosaicsResolution,
)
from cdse_download.conversion.utils.geotiff_generation import DataType


class GlobalMosaicsBandDetector:
    """Detects bands and their properties from Global Mosaics files."""

    def detect_bands(
        self, file_path: Path, mission: GlobalMosaicsMission
    ) -> list[GlobalMosaicsBand]:
        """Detect available bands from file and mission information.

        Args:
            file_path: Path to mosaic file
            mission: Mission type

        Returns:
            List of detected bands
        """
        bands = []

        try:
            with rasterio.open(file_path) as src:
                band_count = src.count

                # Try to extract band information from descriptions
                band_descriptions = []
                for i in range(1, band_count + 1):
                    try:
                        desc = src.get_band_description(i)
                        if desc:
                            band_descriptions.append(desc.upper())
                    except AttributeError:
                        # Fallback to descriptions property
                        desc = src.descriptions[i - 1]
                        if desc:
                            band_descriptions.append(desc.upper())

                # Detect bands based on mission and descriptions
                if mission == GlobalMosaicsMission.SENTINEL_1:
                    # Sentinel-1 bands (polarizations)
                    for desc in band_descriptions:
                        if "VV" in desc:
                            bands.append(GlobalMosaicsBand.VV)
                        elif "VH" in desc:
                            bands.append(GlobalMosaicsBand.VH)
                        elif "HH" in desc:
                            bands.append(GlobalMosaicsBand.HH)
                        elif "HV" in desc:
                            bands.append(GlobalMosaicsBand.HV)
                        elif "SIGMA0" in desc or "BACKSCATTER" in desc:
                            bands.append(GlobalMosaicsBand.SIGMA0)

                    # If no descriptions, infer from band count
                    if not bands:
                        if band_count == 1:
                            bands.append(
                                GlobalMosaicsBand.VV
                            )  # Common single polarization
                        elif band_count == 2:
                            bands.extend(
                                [GlobalMosaicsBand.VV, GlobalMosaicsBand.VH]
                            )  # Common dual pol
                        elif band_count >= 3:
                            bands.extend(
                                [
                                    GlobalMosaicsBand.VV,
                                    GlobalMosaicsBand.VH,
                                    GlobalMosaicsBand.SIGMA0,
                                ]
                            )

                elif mission == GlobalMosaicsMission.SENTINEL_2:
                    # Sentinel-2 bands
                    for desc in band_descriptions:
                        if "B02" in desc or "BLUE" in desc:
                            bands.append(GlobalMosaicsBand.B02)
                        elif "B03" in desc or "GREEN" in desc:
                            bands.append(GlobalMosaicsBand.B03)
                        elif "B04" in desc or "RED" in desc:
                            bands.append(GlobalMosaicsBand.B04)
                        elif "B08" in desc or "NIR" in desc:
                            bands.append(GlobalMosaicsBand.B08)
                        elif "OBSERVATIONS" in desc or "COUNT" in desc:
                            bands.append(GlobalMosaicsBand.OBSERVATIONS)

                    # If no descriptions, infer from band count
                    if not bands:
                        if band_count == 3:
                            bands.extend(
                                [
                                    GlobalMosaicsBand.B02,
                                    GlobalMosaicsBand.B03,
                                    GlobalMosaicsBand.B04,
                                ]
                            )  # RGB
                        elif band_count == 4:
                            bands.extend(
                                [
                                    GlobalMosaicsBand.B02,
                                    GlobalMosaicsBand.B03,
                                    GlobalMosaicsBand.B04,
                                    GlobalMosaicsBand.B08,
                                ]
                            )  # RGB + NIR
                        elif band_count == 5:
                            bands.extend(
                                [
                                    GlobalMosaicsBand.B02,
                                    GlobalMosaicsBand.B03,
                                    GlobalMosaicsBand.B04,
                                    GlobalMosaicsBand.B08,
                                    GlobalMosaicsBand.OBSERVATIONS,
                                ]
                            )

                # Remove duplicates while preserving order
                bands = list(dict.fromkeys(bands))

        except Exception as e:
            logger.warning(f"Failed to detect bands from file: {e}")
            # Return default bands based on mission
            if mission == GlobalMosaicsMission.SENTINEL_1:
                bands = [GlobalMosaicsBand.VV, GlobalMosaicsBand.VH]
            elif mission == GlobalMosaicsMission.SENTINEL_2:
                bands = [
                    GlobalMosaicsBand.B02,
                    GlobalMosaicsBand.B03,
                    GlobalMosaicsBand.B04,
                    GlobalMosaicsBand.B08,
                ]

        return bands

    def extract_observation_count(self, file_path: Path) -> int | None:
        """Extract observation count from file if available."""
        try:
            with rasterio.open(file_path) as src:
                # Look for observation count in band descriptions or metadata
                for i in range(1, src.count + 1):
                    try:
                        desc = src.get_band_description(i)
                    except AttributeError:
                        desc = src.descriptions[i - 1]

                    if desc and "OBSERVATIONS" in desc.upper():
                        # If there's an observations band, read some statistics
                        data = src.read(i, masked=True)
                        if not data.mask.all():
                            return int(data.compressed().max())

                # Check metadata for observation count
                metadata = src.tags()
                if "OBSERVATION_COUNT" in metadata:
                    return int(metadata["OBSERVATION_COUNT"])

        except Exception as e:
            logger.debug(f"Failed to extract observation count: {e}")

        return None

    def get_band_description(self, band: GlobalMosaicsBand) -> str:
        """Get description for a specific band.

        Args:
            band: Band enum

        Returns:
            Band description string
        """
        descriptions = {
            # Sentinel-1 bands
            GlobalMosaicsBand.VV: "VV polarization backscatter coefficient",
            GlobalMosaicsBand.VH: "VH polarization backscatter coefficient",
            GlobalMosaicsBand.HH: "HH polarization backscatter coefficient",
            GlobalMosaicsBand.HV: "HV polarization backscatter coefficient",
            GlobalMosaicsBand.SIGMA0: "Sigma0 backscatter coefficient",
            # Sentinel-2 bands
            GlobalMosaicsBand.B02: "Blue band (490nm, 10m resolution)",
            GlobalMosaicsBand.B03: "Green band (560nm, 10m resolution)",
            GlobalMosaicsBand.B04: "Red band (665nm, 10m resolution)",
            GlobalMosaicsBand.B08: "Near Infrared band (842nm, 10m resolution)",
            GlobalMosaicsBand.OBSERVATIONS: "Number of observations used in mosaic",
        }
        return descriptions.get(band, f"{band.value} band")

    def get_band_units(
        self, band: GlobalMosaicsBand, mission: GlobalMosaicsMission
    ) -> str:
        """Get units for a specific band.

        Args:
            band: Band enum
            mission: Mission type

        Returns:
            Band units string
        """
        if mission == GlobalMosaicsMission.SENTINEL_1:
            if band in [
                GlobalMosaicsBand.VV,
                GlobalMosaicsBand.VH,
                GlobalMosaicsBand.HH,
                GlobalMosaicsBand.HV,
                GlobalMosaicsBand.SIGMA0,
            ]:
                return "dB"
        elif mission == GlobalMosaicsMission.SENTINEL_2:
            if band in [
                GlobalMosaicsBand.B02,
                GlobalMosaicsBand.B03,
                GlobalMosaicsBand.B04,
                GlobalMosaicsBand.B08,
            ]:
                return "Digital Numbers"
            if band == GlobalMosaicsBand.OBSERVATIONS:
                return "count"

        return "dimensionless"

    def get_band_data_type(self, band: GlobalMosaicsBand) -> str:
        """Get data type for a specific band.

        Args:
            band: Band enum

        Returns:
            Data type string
        """
        if band == GlobalMosaicsBand.OBSERVATIONS:
            return DataType.CATEGORICAL
        return DataType.CONTINUOUS

    def get_band_wavelength(self, band: GlobalMosaicsBand) -> float | None:
        """Get central wavelength for optical bands.

        Args:
            band: Band enum

        Returns:
            Central wavelength in nm or None
        """
        wavelengths = {
            GlobalMosaicsBand.B02: 490.0,  # Blue
            GlobalMosaicsBand.B03: 560.0,  # Green
            GlobalMosaicsBand.B04: 665.0,  # Red
            GlobalMosaicsBand.B08: 842.0,  # Near Infrared
        }
        return wavelengths.get(band)

    def create_band_info_list(
        self,
        bands: list[GlobalMosaicsBand],
        mission: GlobalMosaicsMission,
        spatial_resolution: GlobalMosaicsResolution,
    ) -> list[dict[str, Any]]:
        """Create comprehensive band information list for the standardized GeoTIFF utility.

        Args:
            bands: List of detected bands
            mission: Mission type
            spatial_resolution: Spatial resolution

        Returns:
            List of band information dictionaries
        """
        band_info_list = []

        for i, band in enumerate(bands):
            band_info = {
                "name": band.value,
                "description": self.get_band_description(band),
                "index": i + 1,
                "units": self.get_band_units(band, mission),
                "data_type": self.get_band_data_type(band),
                "is_quality_band": band == GlobalMosaicsBand.OBSERVATIONS,
                "is_mask": False,
            }

            # Add wavelength information for optical bands
            if mission == GlobalMosaicsMission.SENTINEL_2:
                wavelength = self.get_band_wavelength(band)
                if wavelength:
                    band_info["wavelength"] = wavelength

            # Add polarization information for SAR bands
            if mission == GlobalMosaicsMission.SENTINEL_1:
                if band.value in ["VV", "VH", "HH", "HV"]:
                    band_info["polarization"] = band.value

            # Add resolution information
            if spatial_resolution:
                resolution_map = {
                    GlobalMosaicsResolution.RES_10M: 10.0,
                    GlobalMosaicsResolution.RES_20M: 20.0,
                    GlobalMosaicsResolution.RES_100M: 100.0,
                }
                band_info["resolution"] = resolution_map.get(spatial_resolution, 20.0)

            band_info_list.append(band_info)

        return band_info_list
