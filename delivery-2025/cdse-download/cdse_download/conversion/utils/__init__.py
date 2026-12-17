"""Conversion utilities for CDSE data format conversions.

This module provides utility functions and classes for various aspects of
CDSE data conversion, including metadata extraction, file handling, GeoTIFF
generation, and validation operations.

Key Modules:
- geotiff_generation: Standardized GeoTIFF creation with modern requirements
- metadata_extraction: XML to JSON metadata conversion and SAFE archive metadata
- file_handling: SAFE archive extraction, file operations, temporary file management
- validation: GeoTIFF validation, COG compliance checking, conversion result validation

Example:
    ```python
    from cdse_download.conversion.utils import (
        create_standardized_geotiff,
        MetadataExtractor,
        FileHandler,
        GeoTIFFValidator,
    )

    # Create standardized GeoTIFF with modern requirements
    output_path = create_standardized_geotiff(
        input_bands=band_paths,
        output_path=output_path,
        product=product,
        band_info=band_info,
        collection_type="SENTINEL-2",
    )

    # Extract metadata from SAFE archive
    metadata = MetadataExtractor.extract_safe_metadata(safe_path)

    # Extract SAFE archive
    extracted_path = FileHandler.extract_safe_archive(zip_path)

    # Validate GeoTIFF output
    validation_results = GeoTIFFValidator.validate_geotiff(geotiff_path, check_cog=True)
    ```
"""

from cdse_download.conversion.utils.file_handling import FileHandler
from cdse_download.conversion.utils.file_handling import TemporaryFileManager
from cdse_download.conversion.utils.file_handling import get_safe_storage_requirements
from cdse_download.conversion.utils.file_handling import iterate_safe_data_files
from cdse_download.conversion.utils.geotiff_generation import BandManager
from cdse_download.conversion.utils.geotiff_generation import GeoTIFFProfile
from cdse_download.conversion.utils.geotiff_generation import OverviewManager
from cdse_download.conversion.utils.geotiff_generation import ResolutionManager
from cdse_download.conversion.utils.geotiff_generation import (
    create_standardized_geotiff,
)
from cdse_download.conversion.utils.metadata_extraction import MetadataExtractor
from cdse_download.conversion.utils.validation import ConversionValidator
from cdse_download.conversion.utils.validation import GeoTIFFValidator
from cdse_download.conversion.utils.validation import create_validation_summary
from cdse_download.conversion.utils.validation import save_validation_report

__all__ = [
    # File handling utilities
    "FileHandler",
    "TemporaryFileManager",
    "get_safe_storage_requirements",
    "iterate_safe_data_files",
    # GeoTIFF generation utilities
    "create_standardized_geotiff",
    "GeoTIFFProfile",
    "BandManager",
    "ResolutionManager",
    "OverviewManager",
    # Metadata extraction utilities
    "MetadataExtractor",
    # Validation utilities
    "GeoTIFFValidator",
    "ConversionValidator",
    "save_validation_report",
    "create_validation_summary",
]
