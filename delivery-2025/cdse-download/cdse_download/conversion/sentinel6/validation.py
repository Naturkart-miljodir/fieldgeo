"""Validation and metadata generation for Sentinel-6 data."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from loguru import logger

from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class ValidationProcessor:
    """Handles validation and metadata generation for converted data."""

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

            # Check for output files
            json_files = list(output_path.glob("*.json"))
            geotiff_files = list(output_path.glob("*.tif"))

            if not json_files and not geotiff_files:
                raise CDSEValidationError(f"No output files found in {output_path}")

            # Validate JSON files
            for json_file in json_files:
                if "metadata" not in json_file.name:  # Skip metadata files
                    with json_file.open() as f:
                        data = json.load(f)

                    if "measurements" not in data:
                        raise CDSEValidationError(
                            f"JSON file {json_file} missing measurements"
                        )

                    if len(data["measurements"]) == 0:
                        raise CDSEValidationError(
                            f"JSON file {json_file} has no measurements"
                        )

            # Validate GeoTIFF files
            for geotiff_file in geotiff_files:
                with rasterio.open(geotiff_file) as src:
                    if src.count == 0:
                        raise CDSEValidationError(
                            f"GeoTIFF {geotiff_file} has no bands"
                        )

                    if src.width == 0 or src.height == 0:
                        raise CDSEValidationError(
                            f"GeoTIFF {geotiff_file} has invalid dimensions"
                        )

                    if src.crs is None:
                        raise CDSEValidationError(
                            f"GeoTIFF {geotiff_file} has no CRS information"
                        )

            logger.info(
                f"Validation passed for {len(json_files)} JSON and {len(geotiff_files)} GeoTIFF files"
            )
            return True

        except Exception as e:
            raise CDSEValidationError(f"Output validation failed: {e}") from e

    async def generate_metadata_files(
        self,
        output_dir: Path,
        product: CDSEProduct,
        input_path: Path,
        measurements: dict[str, Any],
        converter: Any,
    ) -> None:
        """Generate comprehensive metadata files.

        Args:
            output_dir: Output directory
            product: Original product information
            input_path: Input NetCDF file path
            measurements: Extracted measurements
            converter: Reference to main converter for metadata
        """
        try:
            # Create main metadata JSON
            metadata = {
                "conversion_info": converter.get_conversion_metadata(product),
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
                "altimetry_info": {
                    "data_type": "along_track_altimetry",
                    "coordinate_system": "WGS84",
                    "measurement_type": "point_measurements",
                },
                "coordinate_variables": {
                    var: {
                        "units": info.get("units", "unknown"),
                        "long_name": info.get("long_name", var),
                        "data_shape": str(info["data"].shape),
                    }
                    for var, info in measurements["coordinates"].items()
                },
                "altimetry_variables": {
                    var: {
                        "units": info.get("units", "unknown"),
                        "long_name": info.get("long_name", var),
                        "data_shape": str(info["data"].shape),
                        "scale_factor": info.get("scale_factor", 1.0),
                        "add_offset": info.get("add_offset", 0.0),
                        "valid_range": info.get("valid_range"),
                    }
                    for var, info in measurements["altimetry"].items()
                },
                "spatial_info": self._extract_spatial_info(measurements),
                "global_attributes": measurements.get("global_attributes", {}),
            }

            # Save main metadata
            metadata_path = output_dir / "metadata.json"
            with metadata_path.open("w") as f:
                json.dump(metadata, f, indent=2, default=str)

            logger.info(f"Generated metadata JSON: {metadata_path}")

        except Exception as e:
            logger.warning(f"Failed to generate metadata files: {e}")

    def _extract_spatial_info(self, measurements: dict[str, Any]) -> dict[str, Any]:
        """Extract spatial information from measurements.

        Args:
            measurements: Extracted measurements

        Returns:
            Dictionary with spatial information
        """
        try:
            coordinates = measurements["coordinates"]

            lat_data = coordinates.get("latitude", {}).get("data", [])
            lon_data = coordinates.get("longitude", {}).get("data", [])

            if len(lat_data) == 0 or len(lon_data) == 0:
                return {"error": "No coordinate data available"}

            # Flatten if needed
            if hasattr(lat_data, "ndim") and lat_data.ndim > 1:
                lat_data = lat_data.flatten()
            if hasattr(lon_data, "ndim") and lon_data.ndim > 1:
                lon_data = lon_data.flatten()

            # Remove NaN values
            valid_mask = ~(np.isnan(lat_data) | np.isnan(lon_data))

            if not np.any(valid_mask):
                return {"error": "No valid coordinates found"}

            valid_lats = lat_data[valid_mask]
            valid_lons = lon_data[valid_mask]

            return {
                "total_points": len(lat_data),
                "valid_points": int(np.sum(valid_mask)),
                "coverage_percentage": float(np.sum(valid_mask) / len(lat_data) * 100),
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
                "track_length_km": self._calculate_track_length(valid_lats, valid_lons),
            }

        except Exception as e:
            logger.warning(f"Failed to extract spatial info: {e}")
            return {"error": str(e)}

    def _calculate_track_length(self, lats: np.ndarray, lons: np.ndarray) -> float:
        """Calculate approximate track length in kilometers.

        Args:
            lats: Latitude array
            lons: Longitude array

        Returns:
            Track length in kilometers
        """
        try:
            if len(lats) < 2:
                return 0.0

            # Simple great circle distance calculation
            from math import radians, sin, cos, sqrt, atan2

            total_distance = 0.0
            earth_radius = 6371.0  # km

            for i in range(1, len(lats)):
                lat1, lon1 = radians(lats[i - 1]), radians(lons[i - 1])
                lat2, lon2 = radians(lats[i]), radians(lons[i])

                dlat = lat2 - lat1
                dlon = lon2 - lon1

                a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
                c = 2 * atan2(sqrt(a), sqrt(1 - a))
                distance = earth_radius * c

                total_distance += distance

            return total_distance

        except Exception:
            return 0.0
