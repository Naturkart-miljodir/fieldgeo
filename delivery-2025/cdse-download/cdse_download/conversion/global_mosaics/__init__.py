"""Global Mosaics conversion module.

This module provides conversion functionality for GLOBAL-MOSAICS products,
handling COG/GeoTIFF composite imagery from Sentinel-1 and Sentinel-2 global mosaics.
"""

from cdse_download.conversion.global_mosaics.converter import GlobalMosaicsConverter

__all__ = ["GlobalMosaicsConverter"]
