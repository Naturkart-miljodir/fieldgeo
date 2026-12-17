"""Sentinel-6 conversion module.

This module provides conversion functionality for Sentinel-6 NetCDF altimetry files,
handling Jason-CS/Sentinel-6 data format with Poseidon-4 altimeter measurements.
Provides dual output strategy: point data (JSON) and optional gridded raster (GeoTIFF).
"""

from .converter import Sentinel6Converter

__all__ = ["Sentinel6Converter"]
