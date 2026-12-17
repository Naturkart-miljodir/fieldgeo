"""Sentinel-3 NetCDF to GeoTIFF converter.

This module provides conversion functionality for Sentinel-3 NetCDF files,
handling different instruments (OLCI, SLSTR, SRAL) and converting each band
to individual GeoTIFF files at native resolution while preserving spatial
characteristics and metadata.
"""

import json
from pathlib import Path
from typing import Any

import netCDF4
import rasterio
from loguru import logger
from rasterio.crs import CRS

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.conversion.utils.file_handling import FileHandler
from cdse_download.conversion.utils.geotiff_generation import BandManager
from cdse_download.conversion.utils.geotiff_generation import (
    create_standardized_geotiff,
)
from cdse_download.conversion.utils.geotiff_generation import DataType
from cdse_download.conversion.utils.metadata_extraction import MetadataExtractor
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class Sentinel3Converter(BaseConverter):
    """Converter for Sentinel-3 NetCDF files to individual GeoTIFF bands.

    Supports:
    - OLCI: 21 spectral bands (Oa01-Oa21) at 300m resolution
    - SLSTR: 11 bands (S1-S9, F1-F2) at native resolutions (500m/1km)
    - SRAL: Altimetry measurements converted to point data JSON
    - Individual band conversion (no VRT creation)
    - Native resolution preservation
    - COG-compliant output generation
    """

    def __init__(self, options: ConversionOptions, progress_callback: Any = None):
        """Initialize Sentinel-3 converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        super().__init__(options, progress_callback)
        self.supported_instruments = ["OLCI", "SLSTR", "SRAL"]
        self.olci_bands = [f"Oa{i:02d}" for i in range(1, 22)]  # Oa01-Oa21
        self.slstr_bands = [f"S{i}" for i in range(1, 10)] + [
            "F1",
            "F2",
        ]  # S1-S9, F1-F2

    @property
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""
        return ["SAFE", "NetCDF"]

    @property
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""
        return ["GeoTIFF", "COG"]

    @property
    def converter_name(self) -> str:
        """Get the converter name/identifier."""
        return "Sentinel3Converter"

    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """
        # For Sentinel-3, products are typically SAFE format containing NetCDF
        if product.platform.upper().startswith("SENTINEL-3"):
            return "SAFE"
        return "UNKNOWN"

    def _get_output_extension(self) -> str:
        """Get file extension for output format.

        Returns:
            File extension including the dot
        """
        return ""  # Individual band files have their own extensions

    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single Sentinel-3 product to individual GeoTIFF bands.

        Args:
            product: CDSE product to convert
            input_path: Path to input SAFE archive
            output_path: Path for output directory

        Returns:
            Path to converted output directory

        Raises:
            CDSEError: If conversion fails
        """
        logger.info(f"Converting Sentinel-3 product {product.id}")

        try:
            # Extract SAFE archive if needed
            safe_path = await self._extract_safe_archive(input_path)

            # Validate SAFE structure
            self._validate_sentinel3_safe(safe_path)

            # Create output directory
            output_dir = output_path.parent / product.id
            output_dir.mkdir(parents=True, exist_ok=True)

            # Find NetCDF files
            netcdf_files = self._find_netcdf_files(safe_path)
            if not netcdf_files:
                raise CDSEValidationError(f"No NetCDF files found in {safe_path}")

            # Determine instrument type
            instrument = self._determine_instrument(product, netcdf_files)
            logger.info(f"Detected instrument: {instrument}")

            # Convert based on instrument type
            if instrument == "OLCI":
                converted_files = await self._convert_olci_bands(
                    netcdf_files, output_dir, product, safe_path
                )
            elif instrument == "SLSTR":
                converted_files = await self._convert_slstr_bands(
                    netcdf_files, output_dir, product, safe_path
                )
            elif instrument == "SRAL":
                converted_files = await self._convert_sral_data(
                    netcdf_files, output_dir, product, safe_path
                )
            else:
                raise CDSEValidationError(f"Unsupported instrument: {instrument}")

            # Generate comprehensive metadata
            if self.options.preserve_metadata:
                await self._generate_metadata_json(
                    output_dir, product, safe_path, converted_files, instrument
                )

            # Clean up intermediate files if requested
            if self.options.cleanup_intermediate and safe_path != input_path:
                await self.cleanup_intermediate_files([safe_path])

            logger.info(f"Successfully converted {product.id} to {output_dir}")
            return output_dir

        except Exception as e:
            raise CDSEError(
                f"Failed to convert Sentinel-3 product {product.id}: {e}"
            ) from e

    async def _extract_safe_archive(self, input_path: Path) -> Path:
        """Extract SAFE archive if it's a ZIP file.

        Args:
            input_path: Path to input file or directory

        Returns:
            Path to SAFE directory
        """
        if input_path.is_dir():
            return input_path
        if input_path.suffix.lower() == ".zip":
            return FileHandler.extract_safe_archive(input_path)
        raise CDSEValidationError(f"Unsupported input format: {input_path}")

    def _validate_sentinel3_safe(self, safe_path: Path) -> None:
        """Validate Sentinel-3 SAFE archive structure.

        Args:
            safe_path: Path to SAFE directory

        Raises:
            CDSEValidationError: If SAFE structure is invalid
        """
        if not FileHandler.is_valid_safe_directory(safe_path):
            raise CDSEValidationError(f"Invalid SAFE directory: {safe_path}")

        # Check for manifest
        manifest_path = safe_path / "manifest.safe"
        if not manifest_path.exists():
            raise CDSEValidationError(f"Missing manifest.safe in {safe_path}")

        # Check for NetCDF files
        netcdf_files = list(safe_path.rglob("*.nc"))
        if not netcdf_files:
            raise CDSEValidationError(f"No NetCDF files found in {safe_path}")

    def _find_netcdf_files(self, safe_path: Path) -> list[Path]:
        """Find NetCDF data files in SAFE archive.

        Args:
            safe_path: Path to SAFE directory

        Returns:
            List of NetCDF file paths
        """
        netcdf_files = []
        for pattern in ["*.nc", "*.NC"]:
            netcdf_files.extend(safe_path.rglob(pattern))

        logger.debug(f"Found {len(netcdf_files)} NetCDF files")
        return sorted(netcdf_files)

    def _determine_instrument(
        self, product: CDSEProduct, netcdf_files: list[Path]
    ) -> str:
        """Determine Sentinel-3 instrument type from product and files.

        Args:
            product: CDSE product
            netcdf_files: List of NetCDF files

        Returns:
            Instrument identifier (OLCI, SLSTR, SRAL)
        """
        # Check instrument from product metadata
        if hasattr(product, "instrument") and product.instrument:
            instrument = product.instrument.upper()
            if instrument in self.supported_instruments:
                return instrument

        # Try to infer from file names
        file_names = [f.name.lower() for f in netcdf_files]

        # OLCI files typically contain band names or "olci" in filename
        if any(
            "olci" in name or any(f"oa{i:02d}" in name for i in range(1, 22))
            for name in file_names
        ):
            return "OLCI"

        # SLSTR files typically contain "slstr" or band names
        if any(
            "slstr" in name or any(f"s{i}" in name for i in range(1, 10))
            for name in file_names
        ):
            return "SLSTR"

        # SRAL files typically contain "sral"
        if any("sral" in name for name in file_names):
            return "SRAL"

        # Default to OLCI if cannot determine
        logger.warning("Could not determine instrument type, defaulting to OLCI")
        return "OLCI"

    async def _convert_olci_bands(
        self,
        netcdf_files: list[Path],
        output_dir: Path,
        product: CDSEProduct,
        safe_path: Path,
    ) -> list[Path]:
        """Convert OLCI bands to individual GeoTIFF files.

        Args:
            netcdf_files: List of NetCDF files
            output_dir: Output directory
            product: Original product
            safe_path: SAFE directory path

        Returns:
            List of converted file paths
        """
        logger.info("Converting OLCI bands")
        converted_files = []

        # Find geodetic file for coordinate information
        geodetic_file = self._find_geodetic_file(safe_path)
        coordinates = (
            self._extract_coordinates(geodetic_file) if geodetic_file else None
        )

        # Process each band
        for band_name in self.olci_bands:
            band_file = self._find_band_file(netcdf_files, band_name)
            if not band_file:
                logger.warning(f"Band {band_name} not found")
                continue

            try:
                output_file = output_dir / f"{band_name}_radiance.tif"
                await self._convert_netcdf_band(
                    band_file, output_file, band_name, coordinates, product
                )
                converted_files.append(output_file)
                logger.debug(f"Converted {band_name} to {output_file}")

            except Exception as e:
                logger.error(f"Failed to convert band {band_name}: {e}")

        return converted_files

    async def _convert_slstr_bands(
        self,
        netcdf_files: list[Path],
        output_dir: Path,
        product: CDSEProduct,
        safe_path: Path,
    ) -> list[Path]:
        """Convert SLSTR bands to individual GeoTIFF files.

        Args:
            netcdf_files: List of NetCDF files
            output_dir: Output directory
            product: Original product
            safe_path: SAFE directory path

        Returns:
            List of converted file paths
        """
        logger.info("Converting SLSTR bands")
        converted_files = []

        # Find geodetic file for coordinate information
        geodetic_file = self._find_geodetic_file(safe_path)
        coordinates = (
            self._extract_coordinates(geodetic_file) if geodetic_file else None
        )

        # Process each band
        for band_name in self.slstr_bands:
            band_file = self._find_band_file(netcdf_files, band_name)
            if not band_file:
                logger.warning(f"Band {band_name} not found")
                continue

            try:
                # Determine output filename based on band type
                if band_name.startswith("S"):
                    output_file = output_dir / f"{band_name}_radiance.tif"
                else:  # F1, F2
                    output_file = output_dir / f"{band_name}_brightness_temperature.tif"

                await self._convert_netcdf_band(
                    band_file, output_file, band_name, coordinates, product
                )
                converted_files.append(output_file)
                logger.debug(f"Converted {band_name} to {output_file}")

            except Exception as e:
                logger.error(f"Failed to convert band {band_name}: {e}")

        return converted_files

    async def _convert_sral_data(
        self,
        netcdf_files: list[Path],
        output_dir: Path,
        product: CDSEProduct,
        safe_path: Path,
    ) -> list[Path]:
        """Convert SRAL altimetry data to point data JSON.

        Args:
            netcdf_files: List of NetCDF files
            output_dir: Output directory
            product: Original product
            safe_path: SAFE directory path

        Returns:
            List of converted file paths
        """
        logger.info("Converting SRAL altimetry data")
        converted_files = []

        # Find main measurement file
        measurement_file = self._find_sral_measurement_file(netcdf_files)
        if not measurement_file:
            raise CDSEValidationError("No SRAL measurement file found")

        try:
            output_file = output_dir / "sral_measurements.json"
            await self._convert_sral_to_json(measurement_file, output_file, product)
            converted_files.append(output_file)
            logger.debug(f"Converted SRAL data to {output_file}")

        except Exception as e:
            logger.error(f"Failed to convert SRAL data: {e}")

        return converted_files

    def _find_geodetic_file(self, safe_path: Path) -> Path | None:
        """Find geodetic coordinate file in SAFE archive.

        Args:
            safe_path: SAFE directory path

        Returns:
            Path to geodetic file or None if not found
        """
        for pattern in ["*geodetic*.nc", "*geo_coordinates*.nc"]:
            geodetic_files = list(safe_path.rglob(pattern))
            if geodetic_files:
                return geodetic_files[0]
        return None

    def _find_band_file(self, netcdf_files: list[Path], band_name: str) -> Path | None:
        """Find NetCDF file containing specific band.

        Args:
            netcdf_files: List of NetCDF files
            band_name: Band name to search for

        Returns:
            Path to file containing band or None if not found
        """
        band_lower = band_name.lower()

        # First try exact match in filename
        for nc_file in netcdf_files:
            if band_lower in nc_file.name.lower():
                return nc_file

        # Then try to find band as variable within files
        for nc_file in netcdf_files:
            try:
                with netCDF4.Dataset(nc_file, "r") as dataset:
                    if band_name in dataset.variables:
                        return nc_file
                    # Also check for variations like band_name_radiance
                    for var_name in dataset.variables:
                        if band_name.lower() in var_name.lower():
                            return nc_file
            except Exception as e:
                logger.warning(f"Could not check variables in {nc_file}: {e}")

        return None

    def _find_sral_measurement_file(self, netcdf_files: list[Path]) -> Path | None:
        """Find SRAL measurement file.

        Args:
            netcdf_files: List of NetCDF files

        Returns:
            Path to SRAL measurement file or None if not found
        """
        for nc_file in netcdf_files:
            if "measurement" in nc_file.name.lower():
                return nc_file
        # If no specific measurement file, return first file
        return netcdf_files[0] if netcdf_files else None

    def _extract_coordinates(self, geodetic_file: Path) -> dict[str, Any] | None:
        """Extract coordinate information from geodetic file.

        Args:
            geodetic_file: Path to geodetic NetCDF file

        Returns:
            Dictionary with coordinate information or None if failed
        """
        try:
            with netCDF4.Dataset(geodetic_file, "r") as dataset:
                coordinates = {}

                # Common coordinate variable names
                coord_vars = ["latitude", "longitude", "lat", "lon"]
                for var_name in coord_vars:
                    if var_name in dataset.variables:
                        coordinates[var_name] = dataset.variables[var_name][:]

                # Also extract CRS information if available
                if hasattr(dataset, "crs") or "crs" in dataset.variables:
                    coordinates["crs"] = getattr(dataset, "crs", None)

                return coordinates if coordinates else None

        except Exception as e:
            logger.warning(f"Failed to extract coordinates from {geodetic_file}: {e}")
            return None

    async def _convert_netcdf_band(
        self,
        netcdf_file: Path,
        output_file: Path,
        band_name: str,
        coordinates: dict[str, Any] | None,
        product: CDSEProduct,
    ) -> None:
        """Convert a single NetCDF band to GeoTIFF.

        Args:
            netcdf_file: Path to NetCDF file
            output_file: Path to output GeoTIFF
            band_name: Band name/variable name
            coordinates: Coordinate information
            product: Original product
        """
        try:
            # Create temporary file for rasterio reading
            temp_file = output_file.with_suffix(".temp.tif")

            # Use rasterio to read NetCDF as raster
            with rasterio.open(f"netcdf:{netcdf_file}:{band_name}") as src:
                # Get data and metadata
                data = src.read(1)
                meta = src.meta.copy()

                # Apply coordinate information if available
                if coordinates:
                    meta = self._apply_coordinate_info(meta, coordinates)

                # Write temporary file
                with rasterio.open(temp_file, "w", **meta) as dst:
                    dst.write(data, 1)

            # Determine data type based on band name
            data_type = self._determine_band_data_type(band_name)

            # Create comprehensive band information
            band_info = BandManager.create_band_info(
                band_names=[band_name],
                band_descriptions=[f"Sentinel-3 {band_name} spectral radiance"],
                band_wavelengths=self._get_band_wavelength(band_name),
                band_units=["W m-2 sr-1 μm-1"],
                band_resolutions=[self._get_band_resolution(band_name)],
            )

            # Add band-specific metadata
            band_info[0]["data_type"] = data_type
            band_info[0]["is_quality_band"] = False
            band_info[0]["is_mask"] = False

            # Prepare additional tags
            additional_tags = {
                "SENSING_TIME": product.sensing_time.isoformat(),
                "PRODUCT_TYPE": product.product_type,
                "PROCESSING_LEVEL": product.processing_level,
                "INSTRUMENT": product.instrument,
                "PLATFORM": product.platform,
                "BAND_NAME": band_name,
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
                collection_type="SENTINEL-3",
                converter_version="2.0",
                additional_tags=additional_tags,
            )

            # Clean up temporary file
            if temp_file.exists():
                temp_file.unlink()

        except Exception as e:
            # Remove fallback path to prevent incorrect georeferencing
            raise CDSEError(
                f"Failed to convert NetCDF band {band_name} to GeoTIFF: {e}. "
                f"Rasterio could not read the NetCDF file with proper georeferencing. "
                f"This may indicate the NetCDF file lacks proper coordinate reference system metadata."
            ) from e

    async def _convert_sral_to_json(
        self,
        netcdf_file: Path,
        output_file: Path,
        product: CDSEProduct,
    ) -> None:
        """Convert SRAL altimetry data to JSON point data.

        Args:
            netcdf_file: Path to NetCDF file
            output_file: Path to output JSON file
            product: Original product
        """
        try:
            with netCDF4.Dataset(netcdf_file, "r") as dataset:
                # Extract key variables
                data = {
                    "product_info": {
                        "id": product.id,
                        "platform": product.platform,
                        "instrument": product.instrument,
                        "sensing_time": product.sensing_time.isoformat(),
                    },
                    "measurements": [],
                }

                # Common SRAL variables
                variables_to_extract = [
                    "time",
                    "latitude",
                    "longitude",
                    "altitude",
                    "range",
                    "sigma0",
                    "swh",
                    "wind_speed",
                ]

                # Extract available variables
                measurements = {}
                for var_name in variables_to_extract:
                    if var_name in dataset.variables:
                        var_data = dataset.variables[var_name][:]
                        # Convert to list for JSON serialization
                        measurements[var_name] = var_data.tolist()

                data["measurements"] = measurements

                # Add metadata
                data["metadata"] = {
                    "variables": list(dataset.variables.keys()),
                    "dimensions": {
                        dim: len(dataset.dimensions[dim]) for dim in dataset.dimensions
                    },
                    "global_attributes": {
                        attr: str(getattr(dataset, attr)) for attr in dataset.ncattrs()
                    },
                }

                # Write JSON
                with output_file.open("w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)

        except Exception as e:
            raise CDSEError(f"Failed to convert SRAL data to JSON: {e}") from e

    def _apply_coordinate_info(
        self, meta: dict[str, Any], coordinates: dict[str, Any]
    ) -> dict[str, Any]:
        """Apply coordinate information to rasterio metadata.

        Args:
            meta: Rasterio metadata dictionary
            coordinates: Coordinate information

        Returns:
            Updated metadata dictionary
        """
        # This is a simplified implementation
        # In practice, you'd need to properly handle the coordinate transformation
        if coordinates.get("crs"):
            try:
                meta["crs"] = CRS.from_string(str(coordinates["crs"]))
            except Exception as e:
                logger.warning(f"Could not parse CRS from coordinates: {e}")

        return meta

    def _determine_band_data_type(self, band_name: str) -> str:
        """Determine data type for band based on band name.

        Args:
            band_name: Band name

        Returns:
            Data type (continuous, categorical, mask)
        """
        band_lower = band_name.lower()

        # Quality and mask bands
        if any(
            pattern in band_lower for pattern in ["quality", "mask", "flag", "cloud"]
        ):
            return DataType.CATEGORICAL

        # Spectral bands are continuous
        if any(
            pattern in band_lower
            for pattern in [
                "oa",
                "radiance",
                "reflectance",
                "s1",
                "s2",
                "s3",
                "s4",
                "s5",
                "s6",
                "s7",
                "s8",
                "s9",
                "f1",
                "f2",
            ]
        ):
            return DataType.CONTINUOUS

        # Default to continuous
        return DataType.CONTINUOUS

    def _get_band_wavelength(self, band_name: str) -> list[float] | None:
        """Get central wavelength for band.

        Args:
            band_name: Band name

        Returns:
            List with central wavelength in nm, or None if not available
        """
        # OLCI band wavelengths (approximate)
        olci_wavelengths = {
            "Oa01": 400.0,
            "Oa02": 412.5,
            "Oa03": 442.5,
            "Oa04": 490.0,
            "Oa05": 510.0,
            "Oa06": 560.0,
            "Oa07": 620.0,
            "Oa08": 665.0,
            "Oa09": 673.75,
            "Oa10": 681.25,
            "Oa11": 708.75,
            "Oa12": 753.75,
            "Oa13": 761.25,
            "Oa14": 764.375,
            "Oa15": 767.5,
            "Oa16": 778.75,
            "Oa17": 865.0,
            "Oa18": 885.0,
            "Oa19": 900.0,
            "Oa20": 940.0,
            "Oa21": 1020.0,
        }

        # SLSTR band wavelengths (approximate)
        slstr_wavelengths = {
            "S1": 554.0,
            "S2": 659.0,
            "S3": 865.0,
            "S4": 1375.0,
            "S5": 1610.0,
            "S6": 2250.0,
            "S7": 3740.0,
            "S8": 10850.0,
            "S9": 12000.0,
            "F1": 3740.0,
            "F2": 10850.0,
        }

        if band_name in olci_wavelengths:
            return [olci_wavelengths[band_name]]
        if band_name in slstr_wavelengths:
            return [slstr_wavelengths[band_name]]

        return None

    def _get_band_resolution(self, band_name: str) -> float:
        """Get spatial resolution for band.

        Args:
            band_name: Band name

        Returns:
            Spatial resolution in meters
        """
        # OLCI bands are 300m
        if band_name.startswith("Oa"):
            return 300.0

        # SLSTR bands: S1-S6 are 500m, S7-S9 and F1-F2 are 1000m
        if band_name in ["S1", "S2", "S3", "S4", "S5", "S6"]:
            return 500.0
        if band_name in ["S7", "S8", "S9", "F1", "F2"]:
            return 1000.0

        # Default resolution
        return 300.0

    # Overview creation is now handled by the standardized utility

    async def _generate_metadata_json(
        self,
        output_dir: Path,
        product: CDSEProduct,
        safe_path: Path,
        converted_files: list[Path],
        instrument: str,
    ) -> None:
        """Generate comprehensive JSON metadata for the converted files.

        Args:
            output_dir: Output directory
            product: Original product information
            safe_path: Path to SAFE directory
            converted_files: List of converted file paths
            instrument: Instrument type
        """
        try:
            # Extract SAFE metadata
            safe_metadata = MetadataExtractor.extract_safe_metadata(safe_path)

            # Create comprehensive metadata
            metadata = {
                "conversion_info": self.get_conversion_metadata(product),
                "product_info": {
                    "id": product.id,
                    "title": product.title,
                    "platform": product.platform,
                    "instrument": instrument,
                    "product_type": product.product_type,
                    "processing_level": product.processing_level,
                    "sensing_time": product.sensing_time.isoformat(),
                    "collection": product.collection,
                },
                "converted_files": {
                    "count": len(converted_files),
                    "files": [
                        {
                            "filename": f.name,
                            "path": str(f.relative_to(output_dir)),
                            "size_bytes": f.stat().st_size if f.exists() else 0,
                        }
                        for f in converted_files
                    ],
                },
                "spatial_info": self._extract_spatial_metadata_from_files(
                    converted_files
                ),
                "safe_metadata": safe_metadata,
            }

            # Save metadata as JSON
            metadata_path = output_dir / "metadata.json"
            MetadataExtractor.save_metadata_as_json(metadata, metadata_path)
            logger.info(f"Generated metadata JSON: {metadata_path}")

        except Exception as e:
            logger.warning(f"Failed to generate metadata JSON: {e}")

    def _extract_spatial_metadata_from_files(
        self, converted_files: list[Path]
    ) -> dict[str, Any]:
        """Extract spatial metadata from converted files.

        Args:
            converted_files: List of converted file paths

        Returns:
            Dictionary with spatial metadata
        """
        spatial_info = {"bands": {}}

        for file_path in converted_files:
            if file_path.suffix.lower() in [".tif", ".tiff"]:
                try:
                    with rasterio.open(file_path) as src:
                        spatial_info["bands"][file_path.stem] = {
                            "width": src.width,
                            "height": src.height,
                            "dtype": str(src.dtypes[0]),
                            "crs": str(src.crs),
                            "transform": list(src.transform),
                            "bounds": list(src.bounds),
                            "resolution": [src.res[0], src.res[1]],
                        }
                except Exception as e:
                    logger.warning(
                        f"Failed to extract spatial metadata from {file_path}: {e}"
                    )

        return spatial_info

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

            # Check for converted files
            geotiff_files = list(output_path.glob("*.tif"))
            json_files = list(output_path.glob("*.json"))

            if not geotiff_files and not json_files:
                raise CDSEValidationError(
                    "No converted files found in output directory"
                )

            # Validate each GeoTIFF file
            for geotiff_file in geotiff_files:
                with rasterio.open(geotiff_file) as src:
                    if src.count == 0:
                        raise CDSEValidationError(
                            f"GeoTIFF has no bands: {geotiff_file}"
                        )

                    if src.width == 0 or src.height == 0:
                        raise CDSEValidationError(
                            f"GeoTIFF has invalid dimensions: {geotiff_file}"
                        )

                    # Check for valid data
                    first_band = src.read(1, masked=True)
                    if first_band.mask.all():
                        raise CDSEValidationError(
                            f"GeoTIFF contains only nodata values: {geotiff_file}"
                        )

            # Validate JSON files
            for json_file in json_files:
                with json_file.open(encoding="utf-8") as f:
                    json.load(f)  # Will raise exception if invalid JSON

            logger.info(f"Validation passed for {output_path}")
            logger.debug(
                f"Found {len(geotiff_files)} GeoTIFF files and {len(json_files)} JSON files"
            )

            return True

        except Exception as e:
            raise CDSEValidationError(f"Output validation failed: {e}") from e
