"""CLMS format converter with native resolution/projection preservation.

This module provides conversion functionality for CLMS (Copernicus Land Monitoring Service)
products, handling both raster (GeoTIFF) and vector (Shapefile) formats while preserving
native resolution and projection characteristics.

Supports:
- High Resolution Layers (HRL) - forest, imperviousness, grassland, water/wetness
- CORINE Land Cover (CLC) - 44-class classification at 25ha MMU
- Biophysical parameters - NDVI, LAI, FAPAR, etc.
- Pan-European and Global products
- Seasonal and multi-temporal datasets
- Mixed resolution products (10m, 20m, 100m, 300m, 1km, 5km)
- Native projection preservation (ETRS89, UTM zones, etc.)
- COG optimization for raster data
- GeoPackage conversion for vector data

DEPRECATED: This module has been refactored into smaller, focused modules in the clms/ directory.
Import CLMSConverter from cdse_download.conversion.clms instead.
"""

# Import from the new module structure for backward compatibility
from cdse_download.conversion.clms import CLMSConverter

__all__ = ["CLMSConverter"]
