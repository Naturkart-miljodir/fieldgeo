"""JSON export functionality for Sentinel-6 altimetry data."""

import json
from pathlib import Path
from typing import Any

import netCDF4
import numpy as np
from loguru import logger

from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class JSONExporter:
    """Handles conversion of altimetry measurements to JSON format."""

    async def convert_to_json(
        self,
        measurements: dict[str, Any],
        output_file: Path,
        product: CDSEProduct,
        nc_file: netCDF4.Dataset,
        converter: Any,
    ) -> None:
        """Convert altimetry measurements to JSON point data.

        Args:
            measurements: Extracted measurements
            output_file: Path to output JSON file
            product: Original product information
            nc_file: NetCDF dataset
            converter: Reference to main converter for metadata
        """
        try:
            # Process coordinate data
            coordinates = measurements["coordinates"]
            altimetry_data = measurements["altimetry"]

            # Get time, latitude, longitude arrays
            time_data = coordinates.get("time", {}).get("data", [])
            lat_data = coordinates.get("latitude", {}).get("data", [])
            lon_data = coordinates.get("longitude", {}).get("data", [])

            # Ensure arrays are 1D
            if hasattr(time_data, "ndim") and time_data.ndim > 1:
                time_data = time_data.flatten()
            if hasattr(lat_data, "ndim") and lat_data.ndim > 1:
                lat_data = lat_data.flatten()
            if hasattr(lon_data, "ndim") and lon_data.ndim > 1:
                lon_data = lon_data.flatten()

            # Determine the number of measurements
            num_measurements = len(lat_data) if len(lat_data) > 0 else len(time_data)

            if num_measurements == 0:
                raise CDSEValidationError("No valid measurements found")

            # Create point measurements array
            point_measurements = []
            for i in range(num_measurements):
                point = {}

                # Add coordinate information
                if len(time_data) > i:
                    point["time"] = self._convert_netcdf_time(
                        time_data[i], coordinates.get("time", {})
                    )
                if len(lat_data) > i:
                    point["latitude"] = (
                        float(lat_data[i]) if not np.isnan(lat_data[i]) else None
                    )
                if len(lon_data) > i:
                    point["longitude"] = (
                        float(lon_data[i]) if not np.isnan(lon_data[i]) else None
                    )

                # Add altitude if available
                if (
                    "altitude" in coordinates
                    and len(coordinates["altitude"]["data"]) > i
                ):
                    alt_val = coordinates["altitude"]["data"][i]
                    point["altitude"] = (
                        float(alt_val) if not np.isnan(alt_val) else None
                    )

                # Add altimetry measurements
                for var_name, var_info in altimetry_data.items():
                    data_array = var_info["data"]
                    if hasattr(data_array, "ndim") and data_array.ndim > 1:
                        data_array = data_array.flatten()

                    if len(data_array) > i:
                        raw_value = data_array[i]

                        # Apply scale factor and offset
                        scale_factor = var_info.get("scale_factor", 1.0)
                        add_offset = var_info.get("add_offset", 0.0)

                        if not np.isnan(raw_value):
                            if (
                                var_info.get("fill_value") is not None
                                and raw_value == var_info["fill_value"]
                            ):
                                point[var_name] = None
                            else:
                                processed_value = raw_value * scale_factor + add_offset
                                point[var_name] = float(processed_value)
                        else:
                            point[var_name] = None

                point_measurements.append(point)

            # Create JSON structure
            json_data = {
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
                "measurements": point_measurements,
                "metadata": {
                    "total_points": len(point_measurements),
                    "coordinate_variables": {
                        var: {
                            "units": info.get("units", "unknown"),
                            "long_name": info.get("long_name", var),
                        }
                        for var, info in coordinates.items()
                    },
                    "altimetry_variables": {
                        var: {
                            "units": info.get("units", "unknown"),
                            "long_name": info.get("long_name", var),
                            "scale_factor": info.get("scale_factor", 1.0),
                            "add_offset": info.get("add_offset", 0.0),
                            "valid_range": info.get("valid_range"),
                        }
                        for var, info in altimetry_data.items()
                    },
                    "global_attributes": measurements.get("global_attributes", {}),
                    "conversion_info": converter.get_conversion_metadata(product),
                },
            }

            # Write JSON file
            with output_file.open("w", encoding="utf-8") as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)

            logger.info(
                f"Created JSON with {len(point_measurements)} altimetry measurements: {output_file}"
            )

        except Exception as e:
            raise CDSEError(f"Failed to convert altimetry data to JSON: {e}") from e

    def _convert_netcdf_time(self, time_value: Any, time_info: dict[str, Any]) -> str:
        """Convert NetCDF time value to ISO format string.

        Args:
            time_value: Raw time value from NetCDF
            time_info: Time variable information

        Returns:
            ISO format time string
        """
        try:
            # Try to use netCDF4 time conversion if units are available
            time_units = time_info.get("units", "")
            if time_units:
                import netCDF4

                time_obj = netCDF4.num2date(time_value, time_units)
                return time_obj.isoformat()
            # Fallback to direct conversion
            return str(time_value)
        except Exception:
            # If conversion fails, return string representation
            return str(time_value)
