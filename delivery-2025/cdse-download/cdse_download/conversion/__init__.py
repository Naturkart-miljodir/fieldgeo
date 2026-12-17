"""CDSE data format conversion framework.

This module provides a comprehensive framework for converting CDSE (Copernicus
Data Space Ecosystem) data products between different formats. It includes
abstract base classes, utilities, and specific converter implementations.

Key Components:
- BaseConverter: Abstract base class for all converters
- ConversionOptions: Configuration for conversion operations
- ConversionProgress: Progress tracking for conversions
- Utility modules for metadata extraction, file handling, and validation

Example:
    ```python
    from cdse_download.conversion import ConversionOptions, BaseConverter
    from cdse_download.conversion.utils import MetadataExtractor

    # Configure conversion options
    options = ConversionOptions(
        output_format="GeoTIFF",
        output_directory=Path("./converted"),
        compress_output=True,
        validate_output=True,
    )

    # Extract metadata from SAFE archive
    metadata = MetadataExtractor.extract_safe_metadata(safe_path)
    ```
"""

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.base_converter import ConversionProgress
from cdse_download.conversion.sentinel1_converter import Sentinel1Converter
from cdse_download.conversion.sentinel3_converter import Sentinel3Converter
from cdse_download.conversion.sentinel5p_converter import Sentinel5PConverter
from cdse_download.conversion.sentinel6_converter import Sentinel6Converter
from cdse_download.conversion.cop_dem_converter import COPDEMConverter
from cdse_download.conversion.s2glc_converter import S2GLCConverter
from cdse_download.conversion.global_mosaics_converter import GlobalMosaicsConverter
from cdse_download.conversion.clms_converter import CLMSConverter
from cdse_download.conversion.landsat_converter import LandsatConverter

__all__ = [
    # Core conversion classes
    "BaseConverter",
    "ConversionOptions",
    "ConversionProgress",
    # Specific converters
    "Sentinel1Converter",
    "Sentinel3Converter",
    "Sentinel5PConverter",
    "Sentinel6Converter",
    "COPDEMConverter",
    "S2GLCConverter",
    "GlobalMosaicsConverter",
    "CLMSConverter",
    "LandsatConverter",
]

__version__ = "0.1.0"

# Module metadata
__author__ = "David Volgyes"
__email__ = "david.volgyes@fieldgeo.no"
__description__ = "CDSE data format conversion framework"
