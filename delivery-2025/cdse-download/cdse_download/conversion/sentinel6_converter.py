"""Sentinel-6 NetCDF altimetry data converter.

This module provides conversion functionality for Sentinel-6 NetCDF altimetry files,
handling Jason-CS/Sentinel-6 data format with Poseidon-4 altimeter measurements.
Provides dual output strategy: point data (JSON) and optional gridded raster (GeoTIFF).

DEPRECATED: This module is deprecated. Use cdse_download.conversion.sentinel6.Sentinel6Converter instead.
"""

# Re-export the Sentinel6Converter from the new modular structure for backward compatibility
from cdse_download.conversion.sentinel6 import Sentinel6Converter

__all__ = ["Sentinel6Converter"]
