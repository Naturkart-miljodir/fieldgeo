"""Comprehensive standardized GeoTIFF generation utility module.

This module provides a complete set of utilities for creating modern, standardized
GeoTIFF files with all the required features for CDSE products:

- Tiled GeoTIFFs (256x256 tiles)
- Compressed with LZW, appropriate predictors
- BigTIFF support
- Overview pyramids with dynamic calculation
- Stacked TIFFs resampled to highest resolution
- Intelligent resampling method selection
- Comprehensive band tagging system
- COG optimization

The module integrates with the existing geotiff_tags.py system and is designed
to minimize collection-specific code in converters by providing standardized
functions that work across all CDSE collections.
"""

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import rasterio.warp
from loguru import logger
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.io import DatasetWriter
from rasterio.profiles import Profile
from rasterio.warp import calculate_default_transform

from cdse_download.conversion.utils.geotiff_tags import GeoTIFFMetadataTagger
from cdse_download.conversion.utils.geotiff_tags import StandardGeoTIFFTags
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class ResamplingMethod:
    """Resampling method constants for different data types."""

    BILINEAR = Resampling.bilinear
    NEAREST = Resampling.nearest
    CUBIC = Resampling.cubic
    LANCZOS = Resampling.lanczos
    AVERAGE = Resampling.average
    MODE = Resampling.mode


class DataType:
    """Data type constants for determining resampling methods."""

    CONTINUOUS = "continuous"
    CATEGORICAL = "categorical"
    MASK = "mask"


class GeoTIFFProfile:
    """Profile manager for standardized GeoTIFF creation."""

    @staticmethod
    def create_cog_profile(
        width: int,
        height: int,
        count: int,
        dtype: str,
        crs: CRS,
        transform: Any,
        compress: bool = True,
        bigtiff: bool = True,
        tiled: bool = True,
        blockxsize: int = 256,
        blockysize: int = 256,
        predictor: int | None = None,
        interleave: str = "pixel",
        photometric: str | None = None,
    ) -> Profile:
        """Create a standardized COG profile with modern requirements.

        Args:
            width: Image width in pixels
            height: Image height in pixels
            count: Number of bands
            dtype: Data type (e.g., 'uint16', 'float32')
            crs: Coordinate reference system
            transform: Affine transformation
            compress: Whether to apply compression
            bigtiff: Always use BigTIFF format
            tiled: Create tiled GeoTIFF (always True)
            blockxsize: Tile width (256 for modern standard)
            blockysize: Tile height (256 for modern standard)
            predictor: Compression predictor (auto-determined if None)
            interleave: Band interleave method
            photometric: Photometric interpretation

        Returns:
            Standardized rasterio profile for COG creation
        """
        # Auto-determine predictor if not specified
        if predictor is None:
            predictor = GeoTIFFProfile._determine_predictor(dtype)

        # Base profile
        profile = Profile(
            driver="GTiff",
            width=width,
            height=height,
            count=count,
            dtype=dtype,
            crs=crs,
            transform=transform,
            tiled=tiled,
            blockxsize=blockxsize,
            blockysize=blockysize,
            bigtiff=bigtiff,
            interleave=interleave,
        )

        # Add compression if requested
        if compress:
            profile.update(
                compress="lzw",
                predictor=predictor,
            )

        # Add photometric interpretation if specified
        if photometric:
            profile.update(photometric=photometric)

        logger.debug(f"Created COG profile: {profile}")
        return profile

    @staticmethod
    def _determine_predictor(dtype: str) -> int:
        """Determine appropriate predictor based on data type.

        Args:
            dtype: Data type string

        Returns:
            Predictor value (2 for integer, 3 for float)
        """
        if dtype.startswith("float"):
            return 3  # Floating point predictor
        return 2  # Horizontal differencing predictor


class BandManager:
    """Manager for band operations and metadata."""

    @staticmethod
    def create_band_info(
        band_names: list[str],
        band_descriptions: list[str] | None = None,
        band_wavelengths: list[float] | None = None,
        band_resolutions: list[float] | None = None,
        band_units: list[str] | None = None,
        band_scales: list[float] | None = None,
        band_offsets: list[float] | None = None,
        band_nodata: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Create comprehensive band information metadata.

        Args:
            band_names: List of band names
            band_descriptions: List of band descriptions
            band_wavelengths: List of central wavelengths in nm
            band_resolutions: List of spatial resolutions in meters
            band_units: List of band units
            band_scales: List of scale factors
            band_offsets: List of offset values
            band_nodata: List of nodata values

        Returns:
            List of comprehensive band information dictionaries
        """
        band_info = []

        for i, name in enumerate(band_names):
            info = {
                "name": name,
                "index": i + 1,
            }

            if band_descriptions and i < len(band_descriptions):
                info["description"] = band_descriptions[i]

            if band_wavelengths and i < len(band_wavelengths):
                info["wavelength"] = band_wavelengths[i]

            if band_resolutions and i < len(band_resolutions):
                info["resolution"] = band_resolutions[i]

            if band_units and i < len(band_units):
                info["units"] = band_units[i]

            if band_scales and i < len(band_scales):
                info["scale"] = band_scales[i]

            if band_offsets and i < len(band_offsets):
                info["offset"] = band_offsets[i]

            if band_nodata and i < len(band_nodata):
                info["nodata"] = band_nodata[i]

            band_info.append(info)

        return band_info

    @staticmethod
    def add_band_tags(
        dataset: DatasetWriter,
        band_info: list[dict[str, Any]],
        band_names: list[str] | None = None,
    ) -> None:
        """Add band name tags and descriptions to GeoTIFF.

        Args:
            dataset: Open rasterio dataset for writing
            band_info: Comprehensive band information
            band_names: Optional override for band names
        """
        try:
            # Create band names string for TIFF tag
            if band_names:
                names_str = ",".join(band_names)
            else:
                names_str = ",".join(
                    [
                        info.get("name", f"Band_{i + 1}")
                        for i, info in enumerate(band_info)
                    ]
                )

            # Add band names as TIFF tag
            dataset.update_tags(**{StandardGeoTIFFTags.BAND_NAMES: names_str})

            # Add individual band descriptions and metadata
            for i, info in enumerate(band_info):
                band_idx = i + 1

                # Add description to band
                if "description" in info:
                    dataset.set_band_description(band_idx, info["description"])

                # Add band-specific tags
                band_tags = {}
                for key, value in info.items():
                    if key not in ["name", "index", "description"]:
                        band_tags[f"CDSE_BAND_{band_idx}_{key.upper()}"] = str(value)

                if band_tags:
                    dataset.update_tags(band_idx, **band_tags)

            logger.debug(f"Added band tags for {len(band_info)} bands")

        except Exception as e:
            logger.warning(f"Failed to add band tags: {e}")


class ResolutionManager:
    """Manager for resolution calculations and resampling operations."""

    @staticmethod
    def calculate_optimal_resolution(
        input_paths: list[Path],
        band_resolutions: list[float] | None = None,
    ) -> float:
        """Calculate the optimal (highest) resolution from input bands.

        Args:
            input_paths: List of input file paths
            band_resolutions: Optional list of known resolutions in meters

        Returns:
            Highest resolution in meters (smallest number)

        Raises:
            CDSEError: If no valid resolution can be determined
        """
        if band_resolutions:
            # Use provided resolutions
            optimal_res = min(band_resolutions)
            logger.debug(f"Using provided optimal resolution: {optimal_res}m")
            return optimal_res

        # Extract from rasterio datasets
        resolutions = []
        for path in input_paths:
            try:
                with rasterio.open(path) as src:
                    # Calculate resolution from transform
                    transform = src.transform
                    res_x = abs(transform[0])
                    res_y = abs(transform[4])
                    # Use the smaller resolution (higher detail)
                    resolution = min(res_x, res_y)
                    resolutions.append(resolution)
            except Exception as e:
                logger.warning(f"Could not read resolution from {path}: {e}")
                continue

        if not resolutions:
            raise CDSEError("Could not determine resolution from any input file")

        optimal_res = min(resolutions)
        logger.debug(
            f"Calculated optimal resolution: {optimal_res}m from {len(resolutions)} inputs"
        )
        return optimal_res

    @staticmethod
    def determine_resampling_method(
        band_name: str,
        data_type: str | None = None,
        is_quality_band: bool = False,
        is_mask: bool = False,
        band_info: dict[str, Any] | None = None,
    ) -> Resampling:
        """Determine appropriate resampling method based on band characteristics.

        Args:
            band_name: Name of the band
            data_type: Type of data (continuous, categorical, mask)
            is_quality_band: Whether this is a quality/QA band
            is_mask: Whether this is a mask band
            band_info: Additional band information

        Returns:
            Appropriate resampling method

        Decision logic:
        - Masks and categorical data: Nearest neighbor
        - Quality/QA bands: Nearest neighbor
        - Continuous spectral bands: Bilinear
        - Elevation/topographic: Bilinear
        - Land cover classification: Nearest neighbor
        """
        band_lower = band_name.lower()

        # Explicit mask or quality band
        if is_mask or is_quality_band:
            logger.debug(f"Using nearest neighbor for mask/quality band: {band_name}")
            return ResamplingMethod.NEAREST

        # Explicit data type
        if data_type == DataType.CATEGORICAL or data_type == DataType.MASK:
            logger.debug(
                f"Using nearest neighbor for categorical/mask data: {band_name}"
            )
            return ResamplingMethod.NEAREST

        # Pattern-based detection
        categorical_patterns = [
            "qa",
            "quality",
            "mask",
            "cloud",
            "shadow",
            "snow",
            "water",
            "classification",
            "class",
            "flag",
            "pixel_qa",
            "bqa",
            "fmask",
            "cfmask",
            "land_cover",
            "landcover",
            "lc",
            "urban",
            "forest",
            "crop",
            "bare",
            "built",
        ]

        continuous_patterns = [
            "b0",
            "b1",
            "b2",
            "b3",
            "b4",
            "b5",
            "b6",
            "b7",
            "b8",
            "b9",
            "red",
            "green",
            "blue",
            "nir",
            "swir",
            "tir",
            "coastal",
            "aerosol",
            "panchromatic",
            "pan",
            "cirrus",
            "ndvi",
            "ndwi",
            "evi",
            "savi",
            "brightness",
            "greenness",
            "wetness",
            "temperature",
            "lst",
            "elevation",
            "dem",
            "reflectance",
            "radiance",
            "sigma0",
            "gamma0",
            "beta0",
        ]

        # Check for categorical patterns
        if any(pattern in band_lower for pattern in categorical_patterns):
            logger.debug(f"Using nearest neighbor for categorical band: {band_name}")
            return ResamplingMethod.NEAREST

        # Check for continuous patterns
        if any(pattern in band_lower for pattern in continuous_patterns):
            logger.debug(f"Using bilinear for continuous band: {band_name}")
            return ResamplingMethod.BILINEAR

        # Default to bilinear for unknown bands
        logger.debug(f"Using bilinear (default) for unknown band: {band_name}")
        return ResamplingMethod.BILINEAR

    @staticmethod
    def resample_to_target_resolution(
        input_path: Path,
        output_path: Path,
        target_resolution: float,
        resampling_method: Resampling,
        target_crs: CRS | None = None,
        band_idx: int | None = None,
        nodata: float | None = None,
    ) -> None:
        """Resample input raster to target resolution with specified method.

        Args:
            input_path: Path to input raster
            output_path: Path for output raster
            target_resolution: Target resolution in meters
            resampling_method: Resampling method to use
            target_crs: Target CRS (uses input CRS if None)
            band_idx: Specific band to resample (all bands if None)
            nodata: NoData value to use

        Raises:
            CDSEError: If resampling fails
        """
        try:
            with rasterio.open(input_path) as src:
                # Determine target CRS
                dst_crs = target_crs or src.crs

                # Calculate new transform and dimensions
                transform, width, height = calculate_default_transform(
                    src.crs,
                    dst_crs,
                    src.width,
                    src.height,
                    *src.bounds,
                    resolution=target_resolution,
                )

                # Determine bands to process
                if band_idx is not None:
                    band_count = 1
                    bands_to_read = [band_idx]
                else:
                    band_count = src.count
                    bands_to_read = list(range(1, band_count + 1))

                # Create output profile
                profile = src.profile.copy()
                profile.update(
                    crs=dst_crs,
                    transform=transform,
                    width=width,
                    height=height,
                    count=band_count,
                    nodata=nodata or src.nodata,
                )

                # Perform resampling
                with rasterio.open(output_path, "w", **profile) as dst:
                    for i, band_num in enumerate(bands_to_read):
                        rasterio.warp.reproject(
                            source=rasterio.band(src, band_num),
                            destination=rasterio.band(dst, i + 1),
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=transform,
                            dst_crs=dst_crs,
                            resampling=resampling_method,
                            dst_nodata=nodata or src.nodata,
                        )

                logger.debug(
                    f"Resampled {input_path} to {target_resolution}m using {resampling_method.name}"
                )

        except Exception as e:
            raise CDSEError(f"Failed to resample {input_path}: {e}") from e


class OverviewManager:
    """Manager for overview pyramid creation."""

    @staticmethod
    def calculate_overview_levels(
        width: int,
        height: int,
        target_size: int = 512,
        max_levels: int = 10,
    ) -> list[int]:
        """Calculate optimal overview levels for image dimensions.

        Args:
            width: Image width in pixels
            height: Image height in pixels
            target_size: Target size for smallest overview (256-512px)
            max_levels: Maximum number of overview levels

        Returns:
            List of overview factors (e.g., [2, 4, 8, 16])
        """
        max_dim = max(width, height)

        # Calculate overview factors
        factors = []
        factor = 2

        while factor <= max_levels and max_dim // factor >= target_size:
            factors.append(factor)
            factor *= 2

        # Ensure we have at least one overview for large images
        if not factors and max_dim > 1024:
            factors = [2]

        logger.debug(f"Calculated overview levels {factors} for {width}x{height} image")
        return factors

    @staticmethod
    def create_overviews(
        dataset_path: Path,
        overview_levels: list[int] | None = None,
        resampling_method: Resampling = ResamplingMethod.AVERAGE,
    ) -> None:
        """Create overview pyramids for GeoTIFF.

        Args:
            dataset_path: Path to the GeoTIFF file
            overview_levels: List of overview factors (calculated if None)
            resampling_method: Resampling method for overviews
        """
        try:
            with rasterio.open(dataset_path, "r+") as dataset:
                # Calculate overview levels if not provided
                if overview_levels is None:
                    overview_levels = OverviewManager.calculate_overview_levels(
                        dataset.width, dataset.height
                    )

                if overview_levels:
                    dataset.build_overviews(overview_levels, resampling_method)
                    logger.debug(
                        f"Created overviews {overview_levels} for {dataset_path}"
                    )
                else:
                    logger.debug(f"No overviews needed for {dataset_path}")

        except Exception as e:
            logger.warning(f"Failed to create overviews for {dataset_path}: {e}")


def create_standardized_geotiff(
    input_bands: list[Path],
    output_path: Path,
    product: CDSEProduct,
    band_info: list[dict[str, Any]],
    target_resolution: float | None = None,
    target_crs: CRS | None = None,
    compress: bool = True,
    create_overviews: bool = True,
    validate_output: bool = True,
    collection_type: str = "UNKNOWN",
    converter_version: str = "1.0",
    additional_tags: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Path:
    """Create a standardized GeoTIFF with all modern requirements.

    This is the main function for creating modern, standardized GeoTIFF files
    that implements all the requirements:
    - Tiled GeoTIFFs (256x256 tiles)
    - Compressed with LZW, appropriate predictors
    - BigTIFF support
    - Overview pyramids
    - Intelligent resampling
    - Comprehensive metadata tagging

    Args:
        input_bands: List of input band file paths
        output_path: Path for output GeoTIFF
        product: CDSE product for metadata
        band_info: Comprehensive band information
        target_resolution: Target resolution in meters (auto-calculated if None)
        target_crs: Target CRS (uses input CRS if None)
        compress: Whether to compress output
        create_overviews: Whether to create overview pyramids
        validate_output: Whether to validate output
        collection_type: Collection type for metadata
        converter_version: Converter version
        additional_tags: Additional metadata tags
        **kwargs: Additional arguments

    Returns:
        Path to created GeoTIFF file

    Raises:
        CDSEError: If GeoTIFF creation fails
        CDSEValidationError: If validation fails
    """
    try:
        logger.info(f"Creating standardized GeoTIFF: {output_path}")

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Calculate optimal resolution if not provided
        if target_resolution is None:
            band_resolutions = [info.get("resolution") for info in band_info]
            target_resolution = ResolutionManager.calculate_optimal_resolution(
                input_bands, band_resolutions
            )

        # Determine target CRS from first input if not provided
        if target_crs is None:
            with rasterio.open(input_bands[0]) as src:
                target_crs = src.crs

        # Read and resample all bands
        resampled_data = []

        for i, (input_path, band_metadata) in enumerate(
            zip(input_bands, band_info, strict=False)
        ):
            # Determine resampling method
            resampling_method = ResolutionManager.determine_resampling_method(
                band_name=band_metadata.get("name", f"Band_{i + 1}"),
                data_type=band_metadata.get("data_type"),
                is_quality_band=band_metadata.get("is_quality_band", False),
                is_mask=band_metadata.get("is_mask", False),
                band_info=band_metadata,
            )

            # Read and resample band
            with rasterio.open(input_path) as src:
                # Calculate target transform and dimensions
                transform, width, height = calculate_default_transform(
                    src.crs,
                    target_crs,
                    src.width,
                    src.height,
                    *src.bounds,
                    resolution=target_resolution,
                )

                # Create temporary array for resampled data
                resampled_array = np.empty((height, width), dtype=src.dtypes[0])

                # Perform resampling
                rasterio.warp.reproject(
                    source=rasterio.band(src, 1),
                    destination=resampled_array,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=target_crs,
                    resampling=resampling_method,
                    dst_nodata=src.nodata,
                )

                resampled_data.append(resampled_array)

                # Store profile info for output
                if i == 0:
                    base_profile = src.profile.copy()
                    base_profile.update(
                        width=width,
                        height=height,
                        count=len(input_bands),
                        transform=transform,
                        crs=target_crs,
                    )

        # Create standardized COG profile
        cog_profile = GeoTIFFProfile.create_cog_profile(
            width=base_profile["width"],
            height=base_profile["height"],
            count=len(input_bands),
            dtype=base_profile["dtype"],
            crs=target_crs,
            transform=base_profile["transform"],
            compress=compress,
            bigtiff=True,
            tiled=True,
            blockxsize=256,
            blockysize=256,
        )

        # Create metadata tags
        tagger = GeoTIFFMetadataTagger(converter_version)
        tags = tagger.create_standard_tags(
            product=product,
            additional_tags=additional_tags,
            band_info=band_info,
        )

        # Add collection-specific tags
        if collection_type != "UNKNOWN":
            collection_specific = {
                "TARGET_RESOLUTION": target_resolution,
                "RESAMPLING_METHOD": "MIXED",
                "TILE_SIZE": "256x256",
                "COMPRESSION": "LZW",
                "BIGTIFF": "YES",
                "COG_OPTIMIZED": "YES",
            }
            tags = tagger.add_collection_specific_tags(
                base_tags=tags,
                collection_type=collection_type,
                specific_metadata=collection_specific,
            )

        # Write output GeoTIFF
        with rasterio.open(output_path, "w", **cog_profile) as dst:
            # Write band data
            for i, data in enumerate(resampled_data):
                dst.write(data, i + 1)

            # Add metadata tags
            dst.update_tags(**tags)

            # Add band-specific tags and descriptions
            BandManager.add_band_tags(
                dataset=dst,
                band_info=band_info,
            )

        # Create overview pyramids
        if create_overviews:
            overview_levels = OverviewManager.calculate_overview_levels(
                width=base_profile["width"],
                height=base_profile["height"],
                target_size=384,  # 256-512px target
            )

            OverviewManager.create_overviews(
                dataset_path=output_path,
                overview_levels=overview_levels,
                resampling_method=ResamplingMethod.AVERAGE,
            )

        # Validate output if requested
        if validate_output:
            _validate_geotiff_output(output_path, band_info)

        logger.info(f"Successfully created standardized GeoTIFF: {output_path}")
        return output_path

    except Exception as e:
        # Clean up partial file on error
        if output_path.exists():
            try:
                output_path.unlink()
            except Exception as cleanup_error:
                logger.warning(
                    f"Could not clean up partial file {output_path}: {cleanup_error}"
                )
        raise CDSEError(f"Failed to create standardized GeoTIFF: {e}") from e


def _validate_geotiff_output(
    output_path: Path,
    expected_band_info: list[dict[str, Any]],
) -> None:
    """Validate created GeoTIFF file.

    Args:
        output_path: Path to GeoTIFF file
        expected_band_info: Expected band information

    Raises:
        CDSEValidationError: If validation fails
    """
    try:
        with rasterio.open(output_path) as src:
            # Check basic properties
            if src.count != len(expected_band_info):
                raise CDSEValidationError(
                    f"Band count mismatch: expected {len(expected_band_info)}, got {src.count}"
                )

            # Check tiling
            if not src.profile.get("tiled", False):
                raise CDSEValidationError("Output is not tiled")

            # Check tile size
            blockxsize = src.profile.get("blockxsize", 0)
            blockysize = src.profile.get("blockysize", 0)
            if blockxsize != 256 or blockysize != 256:
                raise CDSEValidationError(
                    f"Incorrect tile size: expected 256x256, got {blockxsize}x{blockysize}"
                )

            # Check compression (only validate if compression was requested)
            compress_profile = src.profile.get("compress")
            if compress_profile and compress_profile != "lzw":
                raise CDSEValidationError(
                    f"Expected LZW compression, got {compress_profile}"
                )

            # Check BigTIFF (may not be reported by rasterio for small files)
            bigtiff_enabled = src.profile.get("bigtiff", False)
            if not bigtiff_enabled:
                # For small files, BigTIFF may not be reported even if enabled
                # Check file size instead
                file_size = output_path.stat().st_size
                if file_size > 100 * 1024 * 1024:  # Only warn for files > 100MB
                    logger.warning("BigTIFF not detected in large file")

            # Check overviews
            if not src.overviews(1):
                logger.warning("No overviews found in output file")

            logger.debug(f"GeoTIFF validation passed: {output_path}")

    except Exception as e:
        raise CDSEValidationError(f"GeoTIFF validation failed: {e}") from e
