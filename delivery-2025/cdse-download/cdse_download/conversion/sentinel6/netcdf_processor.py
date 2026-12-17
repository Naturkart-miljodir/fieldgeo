"""NetCDF data extraction and validation for Sentinel-6 data."""

from pathlib import Path
from typing import Any

import netCDF4
from loguru import logger

from cdse_download.exceptions import CDSEValidationError


class NetCDFProcessor:
    """Handles NetCDF file validation and data extraction."""

    def __init__(
        self, altimetry_variables: dict[str, str], coordinate_variables: dict[str, str]
    ):
        """Initialize NetCDF processor.

        Args:
            altimetry_variables: Dictionary of altimetry variable names to descriptions
            coordinate_variables: Dictionary of coordinate variable names to descriptions
        """
        self.altimetry_variables = altimetry_variables
        self.coordinate_variables = coordinate_variables

    def validate_netcdf_file(self, input_path: Path) -> None:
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
                # Check for essential coordinate variables
                has_coords = False
                for coord in ["time", "latitude", "longitude"]:
                    if coord in nc_file.variables:
                        has_coords = True
                        break

                if not has_coords:
                    raise CDSEValidationError(
                        "No coordinate variables found in NetCDF file"
                    )

                # Check for at least one altimetry variable
                has_altimetry = False
                for var in self.altimetry_variables:
                    if var in nc_file.variables:
                        has_altimetry = True
                        break

                if not has_altimetry:
                    logger.warning(
                        "No standard altimetry variables found, will extract all available data"
                    )

        except Exception as e:
            raise CDSEValidationError(f"Cannot read NetCDF file: {e}") from e

    def extract_altimetry_measurements(
        self, nc_file: netCDF4.Dataset
    ) -> dict[str, Any]:
        """Extract altimetry measurements from NetCDF file.

        Args:
            nc_file: NetCDF dataset

        Returns:
            Dictionary containing extracted measurements

        Raises:
            CDSEValidationError: If measurements cannot be extracted
        """
        try:
            measurements = {}

            # First, extract coordinate variables
            coordinates = {}
            for coord_var, description in self.coordinate_variables.items():
                if coord_var in nc_file.variables:
                    var_data = nc_file.variables[coord_var]
                    coordinates[coord_var] = {
                        "data": var_data[:],
                        "units": getattr(var_data, "units", "unknown"),
                        "long_name": getattr(var_data, "long_name", description),
                        "fill_value": getattr(var_data, "_FillValue", None),
                        "scale_factor": getattr(var_data, "scale_factor", 1.0),
                        "add_offset": getattr(var_data, "add_offset", 0.0),
                    }
                    logger.debug(
                        f"Extracted coordinate {coord_var}: {coordinates[coord_var]['data'].shape}"
                    )

            if not coordinates:
                raise CDSEValidationError("No coordinate variables found")

            measurements["coordinates"] = coordinates

            # Extract altimetry variables
            altimetry_data = {}
            for var_name, description in self.altimetry_variables.items():
                if var_name in nc_file.variables:
                    var_data = nc_file.variables[var_name]
                    altimetry_data[var_name] = {
                        "data": var_data[:],
                        "units": getattr(var_data, "units", "unknown"),
                        "long_name": getattr(var_data, "long_name", description),
                        "fill_value": getattr(var_data, "_FillValue", None),
                        "scale_factor": getattr(var_data, "scale_factor", 1.0),
                        "add_offset": getattr(var_data, "add_offset", 0.0),
                        "valid_range": getattr(var_data, "valid_range", None),
                    }
                    logger.debug(
                        f"Extracted altimetry variable {var_name}: {altimetry_data[var_name]['data'].shape}"
                    )

            # If no standard variables found, try to extract any available measurement variables
            if not altimetry_data:
                logger.info(
                    "No standard altimetry variables found, extracting all available variables"
                )
                skip_vars = set(self.coordinate_variables.keys()) | {
                    "crs",
                    "time_bounds",
                }

                for var_name in nc_file.variables:
                    if var_name not in skip_vars and var_name not in coordinates:
                        var_data = nc_file.variables[var_name]
                        altimetry_data[var_name] = {
                            "data": var_data[:],
                            "units": getattr(var_data, "units", "unknown"),
                            "long_name": getattr(var_data, "long_name", var_name),
                            "fill_value": getattr(var_data, "_FillValue", None),
                            "scale_factor": getattr(var_data, "scale_factor", 1.0),
                            "add_offset": getattr(var_data, "add_offset", 0.0),
                            "valid_range": getattr(var_data, "valid_range", None),
                        }

            measurements["altimetry"] = altimetry_data

            # Extract global attributes
            measurements["global_attributes"] = {
                attr: str(getattr(nc_file, attr)) for attr in nc_file.ncattrs()
            }

            logger.info(
                f"Extracted {len(coordinates)} coordinate variables and {len(altimetry_data)} altimetry variables"
            )
            return measurements

        except Exception as e:
            raise CDSEValidationError(
                f"Failed to extract altimetry measurements: {e}"
            ) from e
