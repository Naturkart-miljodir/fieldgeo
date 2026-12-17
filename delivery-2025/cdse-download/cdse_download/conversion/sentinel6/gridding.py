"""Gridded GeoTIFF creation for Sentinel-6 altimetry data."""

from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
import rasterio
from loguru import logger
from rasterio.transform import from_bounds

from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.geotiff_generation import BandManager
from cdse_download.conversion.utils.geotiff_generation import (
    create_standardized_geotiff,
)
from cdse_download.conversion.utils.geotiff_generation import DataType
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class GriddingProcessor:
    """Handles conversion of altimetry data to gridded GeoTIFF format."""

    def __init__(self, options: ConversionOptions):
        """Initialize gridding processor.

        Args:
            options: Conversion configuration options
        """
        self.options = options

    async def convert_to_gridded_geotiff(
        self,
        measurements: dict[str, Any],
        output_dir: Path,
        product: CDSEProduct,
        nc_file: netCDF4.Dataset,
    ) -> Path:
        """Convert altimetry measurements to gridded GeoTIFF using interpolation.

        Args:
            measurements: Extracted measurements
            output_dir: Output directory
            product: Original product information
            nc_file: NetCDF dataset

        Returns:
            Path to main output directory
        """
        try:
            logger.info("Converting altimetry data to gridded GeoTIFF format")

            # Get coordinate data
            coordinates = measurements["coordinates"]
            altimetry_data = measurements["altimetry"]

            lat_data = coordinates.get("latitude", {}).get("data", [])
            lon_data = coordinates.get("longitude", {}).get("data", [])

            if len(lat_data) == 0 or len(lon_data) == 0:
                raise CDSEValidationError("No coordinate data available for gridding")

            # Flatten coordinate arrays if needed
            if hasattr(lat_data, "ndim") and lat_data.ndim > 1:
                lat_data = lat_data.flatten()
            if hasattr(lon_data, "ndim") and lon_data.ndim > 1:
                lon_data = lon_data.flatten()

            # Remove NaN coordinates
            valid_coords = ~(np.isnan(lat_data) | np.isnan(lon_data))
            lat_valid = lat_data[valid_coords]
            lon_valid = lon_data[valid_coords]

            if len(lat_valid) == 0:
                raise CDSEValidationError("No valid coordinates for gridding")

            # Calculate grid bounds and resolution
            min_lat, max_lat = np.min(lat_valid), np.max(lat_valid)
            min_lon, max_lon = np.min(lon_valid), np.max(lon_valid)

            # Use options for grid resolution or calculate automatically
            grid_resolution = self.options.format_specific_options.get(
                "grid_resolution", 0.01
            )  # Default 0.01 degrees

            # Calculate grid dimensions
            grid_height = int((max_lat - min_lat) / grid_resolution) + 1
            grid_width = int((max_lon - min_lon) / grid_resolution) + 1

            # Limit grid size to reasonable bounds
            max_grid_size = self.options.format_specific_options.get(
                "max_grid_size", 1000
            )
            if grid_height > max_grid_size or grid_width > max_grid_size:
                # Adjust resolution to fit within max size
                grid_resolution = max(
                    (max_lat - min_lat) / max_grid_size,
                    (max_lon - min_lon) / max_grid_size,
                )
                grid_height = int((max_lat - min_lat) / grid_resolution) + 1
                grid_width = int((max_lon - min_lon) / grid_resolution) + 1

            logger.info(
                f"Creating grid: {grid_width}x{grid_height} at {grid_resolution:.4f}° resolution"
            )

            # Create output GeoTIFF for each altimetry variable
            for var_name, var_info in altimetry_data.items():
                try:
                    await self._create_gridded_variable(
                        var_name,
                        var_info,
                        lat_valid,
                        lon_valid,
                        valid_coords,
                        min_lon,
                        max_lat,
                        grid_width,
                        grid_height,
                        grid_resolution,
                        output_dir,
                        product,
                    )
                except Exception as e:
                    logger.warning(
                        f"Failed to create gridded output for {var_name}: {e}"
                    )

            return output_dir

        except Exception as e:
            raise CDSEError(f"Failed to create gridded GeoTIFF: {e}") from e

    async def _create_gridded_variable(
        self,
        var_name: str,
        var_info: dict[str, Any],
        lat_valid: np.ndarray,
        lon_valid: np.ndarray,
        valid_coords: np.ndarray,
        min_lon: float,
        max_lat: float,
        grid_width: int,
        grid_height: int,
        grid_resolution: float,
        output_dir: Path,
        product: CDSEProduct,
    ) -> None:
        """Create gridded GeoTIFF for a single variable.

        Args:
            var_name: Variable name
            var_info: Variable information
            lat_valid: Valid latitude coordinates
            lon_valid: Valid longitude coordinates
            valid_coords: Valid coordinate mask
            min_lon: Minimum longitude
            max_lat: Maximum latitude
            grid_width: Grid width
            grid_height: Grid height
            grid_resolution: Grid resolution
            output_dir: Output directory
            product: Original product
        """
        try:
            # Get variable data
            var_data = var_info["data"]
            if hasattr(var_data, "ndim") and var_data.ndim > 1:
                var_data = var_data.flatten()

            # Apply scaling and offset
            scale_factor = var_info.get("scale_factor", 1.0)
            add_offset = var_info.get("add_offset", 0.0)
            fill_value = var_info.get("fill_value")

            # Process data
            valid_data = var_data[valid_coords]

            # Apply scaling
            if scale_factor != 1.0 or add_offset != 0.0:
                valid_data = valid_data * scale_factor + add_offset

            # Handle fill values
            if fill_value is not None:
                valid_data = np.where(valid_data == fill_value, np.nan, valid_data)

            # Remove NaN values
            finite_mask = np.isfinite(valid_data)
            if not np.any(finite_mask):
                logger.warning(f"No valid data for variable {var_name}")
                return

            points_lat = lat_valid[finite_mask]
            points_lon = lon_valid[finite_mask]
            points_data = valid_data[finite_mask]

            # Create simple gridding using nearest neighbor interpolation
            # For more sophisticated interpolation, you could use scipy.interpolate
            grid_data = np.full((grid_height, grid_width), np.nan, dtype=np.float32)

            # Simple binning approach
            for i in range(len(points_lat)):
                # Convert coordinates to grid indices
                grid_x = int((points_lon[i] - min_lon) / grid_resolution)
                grid_y = int((max_lat - points_lat[i]) / grid_resolution)

                # Ensure indices are within bounds
                if 0 <= grid_x < grid_width and 0 <= grid_y < grid_height:
                    if np.isnan(grid_data[grid_y, grid_x]):
                        grid_data[grid_y, grid_x] = points_data[i]
                    else:
                        # Simple averaging if multiple points fall in same cell
                        grid_data[grid_y, grid_x] = (
                            grid_data[grid_y, grid_x] + points_data[i]
                        ) / 2

            # Create rasterio transform
            transform = from_bounds(
                min_lon,
                max_lat - grid_height * grid_resolution,
                min_lon + grid_width * grid_resolution,
                max_lat,
                grid_width,
                grid_height,
            )

            # Create temporary file
            temp_file = output_dir / f"{var_name}_gridded.temp.tif"
            output_file = output_dir / f"{var_name}_gridded.tif"

            # Set up temporary GeoTIFF metadata
            meta = {
                "driver": "GTiff",
                "dtype": rasterio.float32,
                "nodata": np.nan,
                "width": grid_width,
                "height": grid_height,
                "count": 1,
                "crs": "EPSG:4326",
                "transform": transform,
            }

            # Write temporary file
            with rasterio.open(temp_file, "w", **meta) as dst:
                dst.write(grid_data, 1)

            # Determine data type for altimetry variables
            data_type = self._determine_altimetry_data_type(var_name)

            # Create comprehensive band information
            band_info = BandManager.create_band_info(
                band_names=[var_name],
                band_descriptions=[
                    f"Sentinel-6 {var_info.get('long_name', var_name)} (gridded)"
                ],
                band_units=[var_info.get("units", "unknown")],
                band_scales=[scale_factor] if scale_factor != 1.0 else None,
                band_offsets=[add_offset] if add_offset != 0.0 else None,
                band_nodata=[np.nan],
                band_resolutions=[
                    grid_resolution * 111320.0
                ],  # Convert degrees to meters approximately
            )

            # Add altimetry-specific metadata
            band_info[0]["data_type"] = data_type
            band_info[0]["is_quality_band"] = self._is_quality_variable(var_name)
            band_info[0]["is_mask"] = False
            band_info[0]["variable_name"] = var_name
            band_info[0]["long_name"] = var_info.get("long_name", var_name)
            band_info[0]["interpolation_method"] = "nearest_neighbor_binning"
            band_info[0]["grid_resolution"] = str(grid_resolution)

            # Prepare additional tags
            additional_tags = {
                "SENSING_TIME": product.sensing_time.isoformat(),
                "PRODUCT_TYPE": product.product_type,
                "PROCESSING_LEVEL": product.processing_level,
                "INSTRUMENT": product.instrument,
                "PLATFORM": product.platform,
                "VARIABLE_NAME": var_name,
                "VARIABLE_LONG_NAME": var_info.get("long_name", var_name),
                "GRID_RESOLUTION": str(grid_resolution),
                "INTERPOLATION_METHOD": "nearest_neighbor_binning",
                "SCALE_FACTOR": str(scale_factor),
                "ADD_OFFSET": str(add_offset),
            }

            # Create standardized GeoTIFF using the new utility
            create_standardized_geotiff(
                input_bands=[temp_file],
                output_path=output_file,
                product=product,
                band_info=band_info,
                target_resolution=None,  # Keep native resolution
                target_crs=None,  # Use input CRS
                compress=self.options.compress_output,
                create_overviews=self.options.output_format.upper() == "COG",
                validate_output=True,
                collection_type="SENTINEL-6",
                converter_version="2.0",
                additional_tags=additional_tags,
            )

            # Clean up temporary file
            if temp_file.exists():
                temp_file.unlink()

            logger.info(f"Created gridded GeoTIFF for {var_name}: {output_file}")

        except Exception as e:
            raise CDSEError(f"Failed to create gridded variable {var_name}: {e}") from e

    def _determine_altimetry_data_type(self, var_name: str) -> str:
        """Determine data type for altimetry variable.

        Args:
            var_name: Variable name

        Returns:
            Data type (continuous, categorical, mask)
        """
        var_lower = var_name.lower()

        # Quality and flag variables
        if any(pattern in var_lower for pattern in ["quality", "flag", "num_valid"]):
            return DataType.CATEGORICAL

        # Altimetry measurements are generally continuous
        return DataType.CONTINUOUS

    def _is_quality_variable(self, var_name: str) -> bool:
        """Check if variable is a quality/flag variable.

        Args:
            var_name: Variable name

        Returns:
            True if this is a quality variable
        """
        var_lower = var_name.lower()
        return any(pattern in var_lower for pattern in ["quality", "flag", "num_valid"])
