"""Main Sentinel-6 converter class and core functionality."""

from pathlib import Path
from typing import Any

from loguru import logger

from cdse_download.conversion.base_converter import BaseConverter
from cdse_download.conversion.base_converter import ConversionOptions
from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct

from .netcdf_processor import NetCDFProcessor
from .json_exporter import JSONExporter
from .gridding import GriddingProcessor
from .validation import ValidationProcessor


class Sentinel6Converter(BaseConverter):
    """Converter for Sentinel-6 NetCDF altimetry data.

    Supports:
    - Jason-CS/Sentinel-6 altimetry data format
    - Poseidon-4 altimeter measurements
    - Sea surface height (SSH) measurements
    - Range measurements and orbital altitude data
    - Water vapor content (radiometer)
    - Quality flags and uncertainty estimates
    - Both NRT (Near Real Time) and STC (Short Time Critical) products
    - Dual output: point data (JSON) and optional gridded raster (GeoTIFF)
    """

    def __init__(self, options: ConversionOptions, progress_callback: Any = None):
        """Initialize Sentinel-6 converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        super().__init__(options, progress_callback)

        # Core altimetry variables to extract
        self.altimetry_variables = {
            # Primary measurements
            "sea_surface_height": "Sea Surface Height",
            "range_ku": "Range measurement (Ku-band)",
            "range_c": "Range measurement (C-band)",
            "orbital_altitude": "Orbital altitude",
            # Additional measurements
            "sigma0_ku": "Backscatter coefficient (Ku-band)",
            "sigma0_c": "Backscatter coefficient (C-band)",
            "swh_ku": "Significant wave height (Ku-band)",
            "swh_c": "Significant wave height (C-band)",
            "wind_speed_alt": "Wind speed from altimeter",
            "wind_speed_rad": "Wind speed from radiometer",
            # Radiometer measurements
            "tb_187": "Brightness temperature 18.7 GHz",
            "tb_238": "Brightness temperature 23.8 GHz",
            "tb_340": "Brightness temperature 34.0 GHz",
            "water_vapor_content": "Water vapor content",
            # Quality and uncertainty
            "quality_flag": "Quality flag",
            "num_valid_obs": "Number of valid observations",
            "ssh_uncertainty": "SSH uncertainty",
            "range_uncertainty": "Range uncertainty",
            # Geophysical corrections
            "dry_tropospheric_correction": "Dry tropospheric correction",
            "wet_tropospheric_correction": "Wet tropospheric correction",
            "ionospheric_correction": "Ionospheric correction",
            "sea_state_bias": "Sea state bias correction",
            "solid_earth_tide": "Solid earth tide correction",
            "ocean_tide": "Ocean tide correction",
            "pole_tide": "Pole tide correction",
        }

        # Essential coordinate variables
        self.coordinate_variables = {
            "time": "Time",
            "latitude": "Latitude",
            "longitude": "Longitude",
            "altitude": "Altitude",
        }

        # Initialize processors
        self.netcdf_processor = NetCDFProcessor(
            self.altimetry_variables, self.coordinate_variables
        )
        self.json_exporter = JSONExporter()
        self.gridding_processor = GriddingProcessor(options)
        self.validation_processor = ValidationProcessor()

    @property
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""
        return ["NetCDF", "NC"]

    @property
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""
        return ["JSON", "GeoTIFF", "COG"]

    @property
    def converter_name(self) -> str:
        """Get the converter name/identifier."""
        return "Sentinel6Converter"

    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """
        # For Sentinel-6, products are NetCDF format
        if product.platform.upper().startswith("SENTINEL-6"):
            return "NetCDF"
        return "UNKNOWN"

    def _get_output_extension(self) -> str:
        """Get file extension for output format.

        Returns:
            File extension including the dot
        """
        if self.options.output_format.upper() == "JSON":
            return ".json"
        if self.options.output_format.upper() in ["GEOTIFF", "COG"]:
            return ".tif"
        return ".json"  # Default to JSON (primary output)

    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single Sentinel-6 product to specified format.

        Args:
            product: CDSE product to convert
            input_path: Path to input NetCDF file
            output_path: Path for output file/directory

        Returns:
            Path to converted output

        Raises:
            CDSEError: If conversion fails
        """
        logger.info(f"Converting Sentinel-6 altimetry product {product.id}")

        try:
            # Validate input file
            self.netcdf_processor.validate_netcdf_file(input_path)

            # Create output directory
            output_dir = output_path.parent / product.id
            output_dir.mkdir(parents=True, exist_ok=True)

            # Open NetCDF file and extract data
            import netCDF4

            with netCDF4.Dataset(input_path, "r") as nc_file:
                # Extract altimetry measurements
                measurements = self.netcdf_processor.extract_altimetry_measurements(
                    nc_file
                )

                if not measurements:
                    raise CDSEValidationError(
                        f"No altimetry measurements found in {input_path}"
                    )

                logger.info(f"Extracted {len(measurements)} altimetry measurements")

                # Convert based on output format
                if self.options.output_format.upper() == "JSON":
                    output_file = output_dir / f"{product.id}_altimetry.json"
                    await self.json_exporter.convert_to_json(
                        measurements, output_file, product, nc_file, self
                    )
                elif self.options.output_format.upper() in ["GEOTIFF", "COG"]:
                    # Check if gridded output is requested
                    if self.options.format_specific_options.get(
                        "create_gridded_output", False
                    ):
                        output_file = (
                            await self.gridding_processor.convert_to_gridded_geotiff(
                                measurements, output_dir, product, nc_file
                            )
                        )
                    else:
                        # Default to JSON for point data
                        output_file = output_dir / f"{product.id}_altimetry.json"
                        await self.json_exporter.convert_to_json(
                            measurements, output_file, product, nc_file, self
                        )
                else:
                    raise CDSEValidationError(
                        f"Unsupported output format: {self.options.output_format}"
                    )

                # Generate metadata if requested
                if self.options.preserve_metadata:
                    await self.validation_processor.generate_metadata_files(
                        output_dir, product, input_path, measurements, self
                    )

                logger.info(
                    f"Successfully converted Sentinel-6 altimetry data to {output_dir}"
                )
                return output_dir

        except Exception as e:
            raise CDSEError(
                f"Failed to convert Sentinel-6 product {product.id}: {e}"
            ) from e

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
        return await self.validation_processor.validate_converted_output(
            output_path, original_product
        )

    # Backward compatibility methods for tests
    def _validate_netcdf_file(self, input_path: Path) -> None:
        """Validate NetCDF file structure (backward compatibility method).

        Args:
            input_path: Path to NetCDF file

        Raises:
            CDSEValidationError: If file is invalid
        """
        return self.netcdf_processor.validate_netcdf_file(input_path)

    def _extract_altimetry_measurements(self, nc_file) -> dict[str, Any]:
        """Extract altimetry measurements from NetCDF file (backward compatibility method).

        Args:
            nc_file: NetCDF dataset

        Returns:
            Dictionary containing extracted measurements
        """
        return self.netcdf_processor.extract_altimetry_measurements(nc_file)

    def _extract_spatial_info(self, measurements: dict[str, Any]) -> dict[str, Any]:
        """Extract spatial information from measurements (backward compatibility method).

        Args:
            measurements: Extracted measurements

        Returns:
            Dictionary with spatial information
        """
        return self.validation_processor._extract_spatial_info(measurements)

    def _convert_netcdf_time(self, time_value: Any, time_info: dict[str, Any]) -> str:
        """Convert NetCDF time value to ISO format (backward compatibility method).

        Args:
            time_value: Time value from NetCDF
            time_info: Time variable info with units

        Returns:
            ISO format time string
        """
        return self.json_exporter._convert_netcdf_time(time_value, time_info)

    def _calculate_track_length(self, lats: Any, lons: Any) -> float:
        """Calculate track length from lat/lon arrays (backward compatibility method).

        Args:
            lats: Latitude array
            lons: Longitude array

        Returns:
            Track length in kilometers
        """
        return self.validation_processor._calculate_track_length(lats, lons)

    def _create_gridded_variable(
        self, measurements: dict[str, Any], variable_name: str
    ) -> dict[str, Any]:
        """Create gridded variable from measurements (backward compatibility method).

        Args:
            measurements: Extracted measurements
            variable_name: Name of variable to grid

        Returns:
            Gridded variable data
        """
        return self.gridding_processor._create_gridded_variable(
            measurements, variable_name
        )

    async def _convert_to_json(
        self,
        measurements: dict[str, Any],
        output_path: Path,
        product: Any,
        progress_callback: Any,
    ) -> dict[str, Any]:
        """Convert measurements to JSON format (backward compatibility method).

        Args:
            measurements: Extracted measurements
            output_path: Path to output JSON file
            product: Product information
            progress_callback: Progress callback

        Returns:
            Conversion metadata
        """
        return await self.json_exporter.convert_to_json(
            measurements, output_path, product, progress_callback, self
        )
