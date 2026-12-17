"""NetCDF file creation utilities for testing."""

from pathlib import Path
from typing import Any

import netCDF4
import numpy as np


def create_basic_netcdf_file(
    file_path: Path,
    variables: dict[str, Any],
    dimensions: dict[str, int] | None = None,
    global_attributes: dict[str, Any] | None = None,
) -> None:
    """Create a basic NetCDF file for testing."""
    if dimensions is None:
        dimensions = {}

    if global_attributes is None:
        global_attributes = {}

    with netCDF4.Dataset(file_path, "w") as nc:
        # Set global attributes
        for attr_name, attr_value in global_attributes.items():
            setattr(nc, attr_name, attr_value)

        # Create dimensions
        for dim_name, dim_size in dimensions.items():
            nc.createDimension(dim_name, dim_size)

        # Create variables
        for var_name, var_data in variables.items():
            if isinstance(var_data, dict):
                # Variable with metadata
                data = var_data["data"]
                attrs = var_data.get("attributes", {})
                dims = var_data.get("dimensions", None)
            else:
                # Simple data array
                data = var_data
                attrs = {}
                dims = None

            # Auto-detect dimensions if not provided
            if dims is None:
                if data.ndim == 1:
                    dim_name = f"{var_name}_dim"
                    if dim_name not in nc.dimensions:
                        nc.createDimension(dim_name, data.shape[0])
                    dims = (dim_name,)
                elif data.ndim == 2:
                    dim_name_0 = f"{var_name}_dim_0"
                    dim_name_1 = f"{var_name}_dim_1"
                    if dim_name_0 not in nc.dimensions:
                        nc.createDimension(dim_name_0, data.shape[0])
                    if dim_name_1 not in nc.dimensions:
                        nc.createDimension(dim_name_1, data.shape[1])
                    dims = (dim_name_0, dim_name_1)
                else:
                    dims = ()

            # Create variable
            var = nc.createVariable(var_name, data.dtype, dims)
            var[:] = data

            # Add attributes
            for attr_name, attr_value in attrs.items():
                setattr(var, attr_name, attr_value)


def create_sentinel3_olci_netcdf(safe_dir: Path) -> dict[str, Any]:
    """Create mock Sentinel-3 OLCI NetCDF files."""
    netcdf_files = {}

    # Create geodetic coordinates file
    geodetic_path = safe_dir / "geodetic.nc"
    geodetic_data = {
        "latitude": np.random.uniform(-90, 90, (100, 100)),
        "longitude": np.random.uniform(-180, 180, (100, 100)),
    }
    create_basic_netcdf_file(geodetic_path, geodetic_data)
    netcdf_files["geodetic"] = geodetic_path

    # Create band files (Oa01-Oa21)
    for i in range(1, 22):
        band_name = f"Oa{i:02d}"
        band_path = safe_dir / f"{band_name}_radiance.nc"
        band_data = {
            band_name: np.random.randint(0, 4000, (100, 100), dtype=np.uint16),
        }
        create_basic_netcdf_file(band_path, band_data)
        netcdf_files[band_name] = band_path

    return netcdf_files


def create_sentinel3_slstr_netcdf(safe_dir: Path) -> dict[str, Any]:
    """Create mock Sentinel-3 SLSTR NetCDF files."""
    netcdf_files = {}

    # Create geodetic coordinates file
    geodetic_path = safe_dir / "geodetic.nc"
    geodetic_data = {
        "latitude": np.random.uniform(-90, 90, (200, 150)),
        "longitude": np.random.uniform(-180, 180, (200, 150)),
    }
    create_basic_netcdf_file(geodetic_path, geodetic_data)
    netcdf_files["geodetic"] = geodetic_path

    # Create SLSTR band files (S1-S9)
    for i in range(1, 10):
        band_name = f"S{i}"
        band_path = safe_dir / f"{band_name}_radiance.nc"
        band_data = {
            band_name: np.random.randint(0, 4000, (200, 150), dtype=np.uint16),
        }
        create_basic_netcdf_file(band_path, band_data)
        netcdf_files[band_name] = band_path

    # F1 and F2 bands
    for band_name in ["F1", "F2"]:
        band_path = safe_dir / f"{band_name}_BT.nc"
        band_data = {
            band_name: np.random.randint(200, 350, (100, 75), dtype=np.uint16),
        }
        create_basic_netcdf_file(band_path, band_data)
        netcdf_files[band_name] = band_path

    return netcdf_files


def create_sentinel3_sral_netcdf(safe_dir: Path) -> dict[str, Any]:
    """Create mock Sentinel-3 SRAL NetCDF files."""
    netcdf_files = {}

    # Create main measurement file
    measurement_path = safe_dir / "measurement.nc"
    measurement_data = {
        "time": np.arange(0, 1000, 1, dtype=np.float64),
        "latitude": np.random.uniform(-80, 80, 1000),
        "longitude": np.random.uniform(-180, 180, 1000),
        "altitude": np.random.uniform(1330000, 1340000, 1000),
        "range": np.random.uniform(1330000, 1340000, 1000),
        "sigma0": np.random.uniform(0, 30, 1000),
        "swh": np.random.uniform(0, 10, 1000),
        "wind_speed": np.random.uniform(0, 25, 1000),
    }
    create_basic_netcdf_file(measurement_path, measurement_data)
    netcdf_files["measurement"] = measurement_path

    return netcdf_files


def create_sentinel5p_netcdf(file_path: Path) -> None:
    """Create mock Sentinel-5P NetCDF file."""
    with netCDF4.Dataset(file_path, "w") as nc:
        # Create PRODUCT group
        product_group = nc.createGroup("PRODUCT")

        # Create dimensions
        product_group.createDimension("scanline", 450)
        product_group.createDimension("ground_pixel", 215)

        # Create variables
        variables = {
            "latitude": np.random.uniform(-90, 90, (450, 215)),
            "longitude": np.random.uniform(-180, 180, (450, 215)),
            "time": np.arange(0, 450, 1, dtype=np.float64),
            "nitrogendioxide_tropospheric_column": np.random.uniform(
                0, 5e15, (450, 215)
            ),
            "nitrogendioxide_tropospheric_column_precision": np.random.uniform(
                0, 1e15, (450, 215)
            ),
            "qa_value": np.random.uniform(0, 1, (450, 215)),
            "cloud_fraction": np.random.uniform(0, 1, (450, 215)),
            "aerosol_index_340_380": np.random.uniform(-2, 5, (450, 215)),
        }

        for var_name, var_data in variables.items():
            if var_data.ndim == 1:
                dims = (f"{var_name}_dim",)
                product_group.createDimension(dims[0], var_data.shape[0])
            else:
                dims = ("scanline", "ground_pixel")

            var = product_group.createVariable(var_name, var_data.dtype, dims)
            var[:] = var_data
            var.units = "unknown"
            var.long_name = var_name


def create_sentinel6_netcdf(file_path: Path) -> None:
    """Create mock Sentinel-6 NetCDF file."""
    variables = {
        "time": np.arange(0, 1000, 1, dtype=np.float64),
        "latitude": np.random.uniform(-80, 80, 1000),
        "longitude": np.random.uniform(-180, 180, 1000),
        "altitude": np.random.uniform(1330000, 1340000, 1000),
        "sea_surface_height": np.random.uniform(-2, 2, 1000),
        "range_ku": np.random.uniform(1330000, 1340000, 1000),
        "range_c": np.random.uniform(1330000, 1340000, 1000),
        "orbital_altitude": np.random.uniform(1330000, 1340000, 1000),
        "sigma0_ku": np.random.uniform(0, 30, 1000),
        "sigma0_c": np.random.uniform(0, 30, 1000),
        "swh_ku": np.random.uniform(0, 10, 1000),
        "swh_c": np.random.uniform(0, 10, 1000),
        "wind_speed_alt": np.random.uniform(0, 25, 1000),
        "quality_flag": np.random.randint(0, 4, 1000),
    }

    create_basic_netcdf_file(file_path, variables)


def create_safe_manifest(safe_dir: Path, product_type: str) -> Path:
    """Create a mock SAFE manifest file."""
    manifest_path = safe_dir / "manifest.safe"
    manifest_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<xfdu:XFDU version="esa/safe/sentinel-3/1.0">
    <informationPackageMap>
        <xfdu:contentUnit ID="{safe_dir.name}" textInfo="{product_type} Product"/>
    </informationPackageMap>
</xfdu:XFDU>"""
    manifest_path.write_text(manifest_content)
    return manifest_path
