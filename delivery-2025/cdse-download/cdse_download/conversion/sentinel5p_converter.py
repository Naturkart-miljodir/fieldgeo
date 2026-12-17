"""Sentinel-5P NetCDF atmospheric data to GeoTIFF converter.

This module provides conversion functionality for Sentinel-5P TROPOMI NetCDF files,
handling atmospheric variables with irregular scanline/ground_pixel coordinate systems,
and generating individual GeoTIFF files for each atmospheric variable.
"""

import json
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import rasterio
from loguru import logger
from rasterio.transform import from_bounds

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.geotiff_generation import BandManager
from cdse_download.conversion.utils.geotiff_generation import (
    create_standardized_geotiff,
)
from cdse_download.conversion.utils.geotiff_generation import DataType
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class Sentinel5PConverter(BaseConverter):
    """Converter for Sentinel-5P NetCDF atmospheric data to GeoTIFF format.

    Supports:
    - L1B products: Radiometrically corrected radiances (8 spectral bands)
    - L2 products: Atmospheric trace gas columns (O3, SO2, NO2, CO, HCHO, CH4)
    - Irregular scanline/ground_pixel coordinate system
    - Individual GeoTIFF files for each atmospheric variable
    - COG-compliant output generation
    """

    def __init__(self, options: ConversionOptions, progress_callback: Any = None):
        """Initialize Sentinel-5P converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        super().__init__(options, progress_callback)

        # Supported atmospheric variables for different product types
        self.l1b_variables = [
            "radiance_355",
            "radiance_388",
            "radiance_405",
            "radiance_425",
            "radiance_436",
            "radiance_463",
            "radiance_494",
            "radiance_670",
        ]

        self.l2_variables = [
            "nitrogendioxide_tropospheric_column",
            "nitrogendioxide_tropospheric_column_precision",
            "carbonmonoxide_total_column",
            "carbonmonoxide_total_column_precision",
            "methane_mixing_ratio",
            "methane_mixing_ratio_precision",
            "ozone_total_column",
            "ozone_total_column_precision",
            "sulfurdioxide_total_column",
            "sulfurdioxide_total_column_precision",
            "formaldehyde_tropospheric_column",
            "formaldehyde_tropospheric_column_precision",
            "qa_value",
            "cloud_fraction",
            "aerosol_index_340_380",
            "aerosol_index_354_388",
        ]

    @property
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""
        return ["NetCDF", "NC"]

    @property
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""
        return ["GeoTIFF", "COG"]

    @property
    def converter_name(self) -> str:
        """Get the converter name/identifier."""
        return "Sentinel5PConverter"

    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """
        # For Sentinel-5P, products are NetCDF format
        if product.platform.upper().startswith("SENTINEL-5"):
            return "NetCDF"
        return "UNKNOWN"

    def _get_output_extension(self) -> str:
        """Get file extension for output format.

        Returns:
            File extension including the dot
        """
        return ".tif"

    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single Sentinel-5P product to GeoTIFF.

        Args:
            product: CDSE product to convert
            input_path: Path to input NetCDF file
            output_path: Path for output directory

        Returns:
            Path to converted output directory

        Raises:
            CDSEError: If conversion fails
        """
        logger.info(f"Converting Sentinel-5P product {product.id}")

        try:
            # Validate input file
            self._validate_netcdf_file(input_path)

            # Create output directory
            output_dir = output_path.parent / product.id
            output_dir.mkdir(parents=True, exist_ok=True)

            # Open NetCDF file using netCDF4 to handle irregular coordinates
            with netCDF4.Dataset(input_path, "r") as nc_file:
                # Validate PRODUCT group exists
                if "PRODUCT" not in nc_file.groups:
                    raise CDSEValidationError(
                        f"PRODUCT group not found in {input_path}"
                    )

                product_group = nc_file.groups["PRODUCT"]

                # Extract coordinate arrays
                coordinates = self._extract_coordinates(product_group)

                # Find available atmospheric variables
                available_vars = self._find_atmospheric_variables(product_group)

                if not available_vars:
                    raise CDSEValidationError(
                        f"No atmospheric variables found in {input_path}"
                    )

                logger.info(
                    f"Found {len(available_vars)} atmospheric variables: {list(available_vars.keys())}"
                )

                # Convert each variable to individual GeoTIFF
                converted_files = []
                for var_name, var_data in available_vars.items():
                    try:
                        geotiff_path = output_dir / f"{var_name}.tif"
                        await self._create_variable_geotiff(
                            var_data, coordinates, geotiff_path, var_name, product
                        )
                        converted_files.append(geotiff_path)
                        logger.debug(f"Created GeoTIFF for {var_name}: {geotiff_path}")
                    except Exception as e:
                        logger.warning(f"Failed to convert variable {var_name}: {e}")

                # Generate metadata files
                if self.options.preserve_metadata:
                    await self._generate_metadata_files(
                        output_dir, product, input_path, available_vars, coordinates
                    )

                logger.info(
                    f"Successfully converted {len(converted_files)} variables to {output_dir}"
                )
                return output_dir

        except Exception as e:
            raise CDSEError(
                f"Failed to convert Sentinel-5P product {product.id}: {e}"
            ) from e

    def _validate_netcdf_file(self, input_path: Path) -> None:
        """Validate NetCDF file structure.

        Args:
            input_path: Path to NetCDF file

        Raises:
            CDSEValidationError: If file is invalid
        """
        if not input_path.exists():
            raise CDSEValidationError(f"Input file does not exist: {input_path}")

        if input_path.suffix.lower() not in [".nc", ".nc4"]:
            raise CDSEValidationError(
                f"Invalid NetCDF file extension: {input_path.suffix}"
            )

        try:
            with netCDF4.Dataset(input_path, "r") as nc_file:
                # Check for required groups
                if "PRODUCT" not in nc_file.groups:
                    raise CDSEValidationError("PRODUCT group not found in NetCDF file")
        except Exception as e:
            raise CDSEValidationError(f"Cannot read NetCDF file: {e}") from e

    def _extract_coordinates(
        self, product_group: netCDF4.Group
    ) -> dict[str, np.ndarray]:
        """Extract latitude and longitude coordinate arrays.

        Args:
            product_group: NetCDF PRODUCT group

        Returns:
            Dictionary containing coordinate arrays

        Raises:
            CDSEValidationError: If coordinates cannot be extracted
        """
        try:
            coordinates = {}

            # Extract latitude and longitude arrays
            if "latitude" in product_group.variables:
                coordinates["latitude"] = product_group.variables["latitude"][:]
            else:
                raise CDSEValidationError("Latitude coordinate not found")

            if "longitude" in product_group.variables:
                coordinates["longitude"] = product_group.variables["longitude"][:]
            else:
                raise CDSEValidationError("Longitude coordinate not found")

            # Extract time dimension if available
            if "time" in product_group.variables:
                coordinates["time"] = product_group.variables["time"][:]

            # Validate coordinate shapes
            lat_shape = coordinates["latitude"].shape
            lon_shape = coordinates["longitude"].shape

            if lat_shape != lon_shape:
                raise CDSEValidationError(
                    f"Latitude and longitude shape mismatch: {lat_shape} != {lon_shape}"
                )

            logger.debug(f"Extracted coordinates with shape: {lat_shape}")
            return coordinates

        except Exception as e:
            raise CDSEValidationError(f"Failed to extract coordinates: {e}") from e

    def _find_atmospheric_variables(
        self, product_group: netCDF4.Group
    ) -> dict[str, dict[str, Any]]:
        """Find available atmospheric variables in the product.

        Args:
            product_group: NetCDF PRODUCT group

        Returns:
            Dictionary of variable names to variable info
        """
        available_vars = {}

        # Combine all possible variables
        all_possible_vars = self.l1b_variables + self.l2_variables

        for var_name in all_possible_vars:
            if var_name in product_group.variables:
                var = product_group.variables[var_name]

                # Extract variable information
                var_info = {
                    "data": var,
                    "shape": var.shape,
                    "dtype": var.dtype,
                    "units": getattr(var, "units", "unknown"),
                    "long_name": getattr(var, "long_name", var_name),
                    "fill_value": getattr(var, "_FillValue", None),
                    "scale_factor": getattr(var, "scale_factor", 1.0),
                    "add_offset": getattr(var, "add_offset", 0.0),
                    "valid_range": getattr(var, "valid_range", None),
                }

                available_vars[var_name] = var_info
                logger.debug(
                    f"Found variable {var_name}: {var_info['shape']}, {var_info['units']}"
                )

        return available_vars

    async def _create_variable_geotiff(
        self,
        var_info: dict[str, Any],
        coordinates: dict[str, np.ndarray],
        output_path: Path,
        var_name: str,
        product: CDSEProduct,
    ) -> None:
        """Create individual GeoTIFF for atmospheric variable.

        Args:
            var_info: Variable information dictionary
            coordinates: Coordinate arrays
            output_path: Path for output GeoTIFF
            var_name: Variable name
            product: Original product information
        """
        try:
            # Create temporary file for data processing
            temp_file = output_path.with_suffix(".temp.tif")

            # Read variable data
            var_data = var_info["data"]
            raw_data = var_data[:]

            # Handle 3D data by extracting 2D slice (typically time=0)
            if raw_data.ndim == 3:
                # Take first time slice: (time, scanline, ground_pixel) -> (scanline, ground_pixel)
                data_2d = raw_data[0, :, :]
                logger.debug(
                    f"Extracted 2D slice from 3D data: {raw_data.shape} -> {data_2d.shape}"
                )
            elif raw_data.ndim == 2:
                data_2d = raw_data
            else:
                raise CDSEValidationError(
                    f"Unsupported data dimensions: {raw_data.ndim}"
                )

            # Apply scale factor and offset
            scale_factor = var_info.get("scale_factor", 1.0)
            add_offset = var_info.get("add_offset", 0.0)

            if scale_factor != 1.0 or add_offset != 0.0:
                data_2d = data_2d * scale_factor + add_offset
                logger.debug(
                    f"Applied scale_factor={scale_factor}, add_offset={add_offset}"
                )

            # Handle fill values
            fill_value = var_info.get("fill_value")
            if fill_value is not None:
                data_2d = np.where(data_2d == fill_value, np.nan, data_2d)

            # Extract corresponding coordinate slices
            if coordinates["latitude"].ndim == 3:
                lat_2d = coordinates["latitude"][0, :, :]
                lon_2d = coordinates["longitude"][0, :, :]
            else:
                lat_2d = coordinates["latitude"]
                lon_2d = coordinates["longitude"]

            # Create georeferencing from coordinate bounds
            transform = self._create_transform_from_coordinates(lat_2d, lon_2d)

            # Determine output data type
            if np.issubdtype(data_2d.dtype, np.integer):
                dtype = rasterio.int32
            else:
                dtype = rasterio.float32

            # Convert data to output type
            data_2d = data_2d.astype(dtype)

            # Create temporary GeoTIFF metadata
            meta = {
                "driver": "GTiff",
                "dtype": dtype,
                "nodata": np.nan if dtype == rasterio.float32 else -9999,
                "width": data_2d.shape[1],
                "height": data_2d.shape[0],
                "count": 1,
                "crs": "EPSG:4326",
                "transform": transform,
            }

            # Write temporary file
            with rasterio.open(temp_file, "w", **meta) as dst:
                dst.write(data_2d, 1)

            # Determine data type for atmospheric variables
            data_type = self._determine_variable_data_type(var_name)

            # Create comprehensive band information
            band_info = BandManager.create_band_info(
                band_names=[var_name],
                band_descriptions=[
                    f"Sentinel-5P {var_info.get('long_name', var_name)}"
                ],
                band_units=[var_info.get("units", "unknown")],
                band_scales=[scale_factor] if scale_factor != 1.0 else None,
                band_offsets=[add_offset] if add_offset != 0.0 else None,
                band_nodata=[np.nan if dtype == rasterio.float32 else -9999],
                band_resolutions=[7000.0],  # Typical Sentinel-5P resolution ~7km
            )

            # Add atmospheric variable-specific metadata
            band_info[0]["data_type"] = data_type
            band_info[0]["is_quality_band"] = self._is_quality_variable(var_name)
            band_info[0]["is_mask"] = False
            band_info[0]["variable_name"] = var_name
            band_info[0]["long_name"] = var_info.get("long_name", var_name)

            # Add valid range if available
            valid_range = var_info.get("valid_range")
            if valid_range is not None:
                band_info[0]["valid_range"] = f"{valid_range[0]},{valid_range[1]}"

            # Prepare additional tags
            additional_tags = {
                "SENSING_TIME": product.sensing_time.isoformat(),
                "PRODUCT_TYPE": product.product_type,
                "PROCESSING_LEVEL": product.processing_level,
                "INSTRUMENT": product.instrument,
                "PLATFORM": product.platform,
                "VARIABLE_NAME": var_name,
                "VARIABLE_LONG_NAME": var_info.get("long_name", var_name),
                "SCALE_FACTOR": str(scale_factor),
                "ADD_OFFSET": str(add_offset),
            }

            # Create standardized GeoTIFF using the new utility
            create_standardized_geotiff(
                input_bands=[temp_file],
                output_path=output_path,
                product=product,
                band_info=band_info,
                target_resolution=None,  # Keep native resolution
                target_crs=None,  # Use input CRS
                compress=self.options.compress_output,
                create_overviews=self.options.output_format.upper() == "COG",
                validate_output=True,
                collection_type="SENTINEL-5P",
                converter_version="2.0",
                additional_tags=additional_tags,
            )

            # Clean up temporary file
            if temp_file.exists():
                temp_file.unlink()

        except Exception as e:
            raise CDSEError(f"Failed to create GeoTIFF for {var_name}: {e}") from e

    def _create_transform_from_coordinates(
        self, lat_2d: np.ndarray, lon_2d: np.ndarray
    ) -> rasterio.transform.Affine:
        """Create georeferencing transform from coordinate arrays.

        Args:
            lat_2d: 2D latitude array
            lon_2d: 2D longitude array

        Returns:
            Rasterio Affine transform
        """
        # Remove NaN values for bounds calculation
        valid_mask = ~(np.isnan(lat_2d) | np.isnan(lon_2d))

        if not np.any(valid_mask):
            logger.warning("No valid coordinates found, using default bounds")
            return from_bounds(-180, -90, 180, 90, lon_2d.shape[1], lat_2d.shape[0])

        valid_lats = lat_2d[valid_mask]
        valid_lons = lon_2d[valid_mask]

        # Calculate bounds
        min_lat, max_lat = np.min(valid_lats), np.max(valid_lats)
        min_lon, max_lon = np.min(valid_lons), np.max(valid_lons)

        logger.debug(
            f"Coordinate bounds: lat=[{min_lat:.3f}, {max_lat:.3f}], lon=[{min_lon:.3f}, {max_lon:.3f}]"
        )

        # Create transform from bounds
        return from_bounds(
            min_lon, min_lat, max_lon, max_lat, lon_2d.shape[1], lat_2d.shape[0]
        )

    def _determine_variable_data_type(self, var_name: str) -> str:
        """Determine data type for atmospheric variable.

        Args:
            var_name: Variable name

        Returns:
            Data type (continuous, categorical, mask)
        """
        var_lower = var_name.lower()

        # Quality and flag variables
        if any(pattern in var_lower for pattern in ["qa", "quality", "flag", "cloud"]):
            return DataType.CATEGORICAL

        # Atmospheric measurements are generally continuous
        return DataType.CONTINUOUS

    def _is_quality_variable(self, var_name: str) -> bool:
        """Check if variable is a quality/QA variable.

        Args:
            var_name: Variable name

        Returns:
            True if this is a quality variable
        """
        var_lower = var_name.lower()
        return any(
            pattern in var_lower for pattern in ["qa", "quality", "flag", "cloud"]
        )

    # Overview creation is now handled by the standardized utility

    async def _generate_metadata_files(
        self,
        output_dir: Path,
        product: CDSEProduct,
        input_path: Path,
        variables: dict[str, dict[str, Any]],
        coordinates: dict[str, np.ndarray],
    ) -> None:
        """Generate comprehensive metadata files.

        Args:
            output_dir: Output directory
            product: Original product information
            input_path: Input NetCDF file path
            variables: Dictionary of variables
            coordinates: Coordinate arrays
        """
        try:
            # Create main metadata JSON
            metadata = {
                "conversion_info": self.get_conversion_metadata(product),
                "product_info": {
                    "id": product.id,
                    "title": product.title,
                    "platform": product.platform,
                    "instrument": product.instrument,
                    "product_type": product.product_type,
                    "processing_level": product.processing_level,
                    "sensing_time": product.sensing_time.isoformat(),
                    "collection": product.collection,
                },
                "atmospheric_variables": {
                    var_name: {
                        "long_name": var_info.get("long_name", var_name),
                        "units": var_info.get("units", "unknown"),
                        "shape": var_info["shape"],
                        "dtype": str(var_info["dtype"]),
                        "fill_value": var_info.get("fill_value"),
                        "scale_factor": var_info.get("scale_factor", 1.0),
                        "add_offset": var_info.get("add_offset", 0.0),
                        "valid_range": var_info.get("valid_range"),
                    }
                    for var_name, var_info in variables.items()
                },
                "coordinate_info": {
                    "latitude_shape": coordinates["latitude"].shape,
                    "longitude_shape": coordinates["longitude"].shape,
                    "coordinate_system": "irregular_scanline_ground_pixel",
                    "crs": "EPSG:4326",
                },
                "spatial_info": self._extract_spatial_info(coordinates),
            }

            # Save main metadata
            metadata_path = output_dir / "metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2, default=str)

            logger.info(f"Generated metadata JSON: {metadata_path}")

            # Save coordinate arrays if they're small enough
            if coordinates["latitude"].size < 1000000:  # Only save if < 1M points
                coords_path = output_dir / "coordinates.json"
                coord_data = {
                    "latitude": coordinates["latitude"].tolist(),
                    "longitude": coordinates["longitude"].tolist(),
                }
                with open(coords_path, "w") as f:
                    json.dump(coord_data, f, indent=2)
                logger.info(f"Generated coordinates JSON: {coords_path}")

        except Exception as e:
            logger.warning(f"Failed to generate metadata files: {e}")

    def _extract_spatial_info(
        self, coordinates: dict[str, np.ndarray]
    ) -> dict[str, Any]:
        """Extract spatial information from coordinates.

        Args:
            coordinates: Coordinate arrays

        Returns:
            Dictionary with spatial information
        """
        try:
            lat_2d = coordinates["latitude"]
            lon_2d = coordinates["longitude"]

            # Handle 3D coordinates
            if lat_2d.ndim == 3:
                lat_2d = lat_2d[0, :, :]
                lon_2d = lon_2d[0, :, :]

            # Remove NaN values for calculations
            valid_mask = ~(np.isnan(lat_2d) | np.isnan(lon_2d))

            if not np.any(valid_mask):
                return {"error": "No valid coordinates found"}

            valid_lats = lat_2d[valid_mask]
            valid_lons = lon_2d[valid_mask]

            return {
                "scanlines": lat_2d.shape[0],
                "ground_pixels": lat_2d.shape[1],
                "bounds": {
                    "min_latitude": float(np.min(valid_lats)),
                    "max_latitude": float(np.max(valid_lats)),
                    "min_longitude": float(np.min(valid_lons)),
                    "max_longitude": float(np.max(valid_lons)),
                },
                "center": {
                    "latitude": float(np.mean(valid_lats)),
                    "longitude": float(np.mean(valid_lons)),
                },
                "valid_pixels": int(np.sum(valid_mask)),
                "total_pixels": int(lat_2d.size),
                "coverage_percentage": float(np.sum(valid_mask) / lat_2d.size * 100),
            }

        except Exception as e:
            logger.warning(f"Failed to extract spatial info: {e}")
            return {"error": str(e)}

    async def validate_converted_output(
        self,
        output_path: Path,
        original_product: CDSEProduct,
    ) -> bool:
        """Validate converted output directory.

        Args:
            output_path: Path to converted output directory
            original_product: Original product for comparison

        Returns:
            True if validation passes

        Raises:
            CDSEValidationError: If validation fails
        """
        try:
            # Check if output directory exists
            if not output_path.exists():
                raise CDSEValidationError(
                    f"Output directory does not exist: {output_path}"
                )

            if not output_path.is_dir():
                raise CDSEValidationError(
                    f"Output path is not a directory: {output_path}"
                )

            # Find GeoTIFF files
            geotiff_files = list(output_path.glob("*.tif"))
            if not geotiff_files:
                raise CDSEValidationError(f"No GeoTIFF files found in {output_path}")

            # Validate each GeoTIFF file
            for geotiff_path in geotiff_files:
                with rasterio.open(geotiff_path) as src:
                    # Basic validation
                    if src.count == 0:
                        raise CDSEValidationError(
                            f"GeoTIFF {geotiff_path} has no bands"
                        )

                    if src.width == 0 or src.height == 0:
                        raise CDSEValidationError(
                            f"GeoTIFF {geotiff_path} has invalid dimensions"
                        )

                    if src.crs is None:
                        raise CDSEValidationError(
                            f"GeoTIFF {geotiff_path} has no CRS information"
                        )

                    # Check for valid data (not all NaN/nodata)
                    sample_data = src.read(1, masked=True)
                    if sample_data.mask.all():
                        raise CDSEValidationError(
                            f"GeoTIFF {geotiff_path} contains only nodata values"
                        )

            logger.info(
                f"Validation passed for {len(geotiff_files)} GeoTIFF files in {output_path}"
            )
            return True

        except Exception as e:
            raise CDSEValidationError(f"Output validation failed: {e}") from e
