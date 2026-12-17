"""Global Mosaics format validation converter.

This module provides conversion functionality for GLOBAL-MOSAICS products,
handling COG/GeoTIFF composite imagery from Sentinel-1 and Sentinel-2 global mosaics.
Focuses on validation, optimization, and comprehensive metadata extraction.

Supports:
- Sentinel-1 monthly terrain-corrected backscatter mosaics
- Sentinel-2 quarterly cloudless optical mosaics
- COG validation and optimization
- Multi-band structure preservation (RGB, multispectral, polarizations)
- Temporal composite metadata extraction
- Global coverage with various UTM/geographic projections
"""

# Import from the new modular structure
from cdse_download.conversion.global_mosaics import GlobalMosaicsConverter

# Re-export for backward compatibility
__all__ = ["GlobalMosaicsConverter"]
