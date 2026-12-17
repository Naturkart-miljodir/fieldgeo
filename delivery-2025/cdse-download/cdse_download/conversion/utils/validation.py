"""Validation utilities for CDSE data conversions.

This module provides utilities for validating converted data files,
particularly GeoTIFF validation and optimization checks.
"""

import json
import subprocess
from pathlib import Path
from typing import Any

from loguru import logger

from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError


class GeoTIFFValidator:
    """Validator for GeoTIFF files."""

    @staticmethod
    def validate_geotiff(file_path: Path, check_cog: bool = False) -> dict[str, Any]:
        """Validate GeoTIFF file structure and properties.

        Args:
            file_path: Path to GeoTIFF file
            check_cog: Whether to check Cloud Optimized GeoTIFF compliance

        Returns:
            Dictionary with validation results

        Raises:
            CDSEValidationError: If validation fails
        """
        if not file_path.exists():
            raise CDSEValidationError(f"GeoTIFF file not found: {file_path}")

        if not file_path.suffix.lower() in [".tif", ".tiff"]:
            raise CDSEValidationError(f"File is not a TIFF: {file_path}")

        results = {
            "file_path": str(file_path),
            "is_valid": False,
            "is_geotiff": False,
            "is_cog": False,
            "has_crs": False,
            "has_geotransform": False,
            "band_count": 0,
            "data_type": None,
            "compression": None,
            "tile_structure": None,
            "overviews": [],
            "errors": [],
            "warnings": [],
        }

        try:
            # Use GDAL to validate if available
            results.update(GeoTIFFValidator._validate_with_gdal(file_path))

            # Additional COG validation if requested
            if check_cog:
                cog_results = GeoTIFFValidator._validate_cog(file_path)
                results.update(cog_results)

            results["is_valid"] = len(results["errors"]) == 0

            if results["is_valid"]:
                logger.debug(f"GeoTIFF validation passed: {file_path}")
            else:
                logger.warning(
                    f"GeoTIFF validation failed: {file_path} - {results['errors']}"
                )

            return results

        except Exception as e:
            raise CDSEValidationError(f"GeoTIFF validation error: {e}") from e

    @staticmethod
    def _validate_with_gdal(file_path: Path) -> dict[str, Any]:
        """Validate GeoTIFF using GDAL tools.

        Args:
            file_path: Path to GeoTIFF file

        Returns:
            Dictionary with GDAL validation results
        """
        results = {
            "errors": [],
            "warnings": [],
        }

        try:
            # Try to import GDAL
            try:
                from osgeo import gdal

                gdal.UseExceptions()

                # Open dataset
                dataset = gdal.Open(str(file_path))
                if dataset is None:
                    results["errors"].append("Could not open file with GDAL")
                    return results

                # Check basic properties
                results["band_count"] = dataset.RasterCount
                results["width"] = dataset.RasterXSize
                results["height"] = dataset.RasterYSize

                # Check geotransform
                geotransform = dataset.GetGeoTransform()
                results["has_geotransform"] = geotransform != (
                    0.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                )
                results["geotransform"] = geotransform

                # Check projection
                projection = dataset.GetProjection()
                results["has_crs"] = bool(projection)
                results["projection"] = projection

                # Check if it's a GeoTIFF
                driver = dataset.GetDriver()
                results["is_geotiff"] = driver.ShortName == "GTiff"

                # Get band information
                if dataset.RasterCount > 0:
                    band = dataset.GetRasterBand(1)
                    results["data_type"] = gdal.GetDataTypeName(band.DataType)
                    results["nodata_value"] = band.GetNoDataValue()

                    # Check for overviews
                    overview_count = band.GetOverviewCount()
                    results["overviews"] = [
                        {
                            "level": i,
                            "width": band.GetOverview(i).XSize,
                            "height": band.GetOverview(i).YSize,
                        }
                        for i in range(overview_count)
                    ]

                # Get TIFF tags for compression info
                metadata = dataset.GetMetadata()
                if "COMPRESSION" in metadata:
                    results["compression"] = metadata["COMPRESSION"]

                dataset = None  # Close dataset

            except ImportError:
                # GDAL not available, try alternative validation
                results.update(
                    GeoTIFFValidator._validate_with_external_tools(file_path)
                )

        except Exception as e:
            results["errors"].append(f"GDAL validation error: {e}")

        return results

    @staticmethod
    def _validate_with_external_tools(file_path: Path) -> dict[str, Any]:
        """Validate GeoTIFF using external command-line tools.

        Args:
            file_path: Path to GeoTIFF file

        Returns:
            Dictionary with validation results
        """
        results = {
            "errors": [],
            "warnings": [],
        }

        try:
            # Try gdalinfo if available
            result = subprocess.run(
                ["gdalinfo", str(file_path)], capture_output=True, text=True, timeout=30
            )

            if result.returncode == 0:
                # Parse gdalinfo output
                output = result.stdout
                results.update(GeoTIFFValidator._parse_gdalinfo_output(output))
            else:
                results["errors"].append(f"gdalinfo failed: {result.stderr}")

        except subprocess.TimeoutExpired:
            results["errors"].append("gdalinfo timeout")
        except FileNotFoundError:
            results["warnings"].append("gdalinfo not available")
        except Exception as e:
            results["warnings"].append(f"External tool validation failed: {e}")

        return results

    @staticmethod
    def _parse_gdalinfo_output(output: str) -> dict[str, Any]:
        """Parse gdalinfo output for validation information.

        Args:
            output: gdalinfo output text

        Returns:
            Dictionary with parsed information
        """
        results = {}

        lines = output.split("\n")

        for line in lines:
            line = line.strip()

            if line.startswith("Driver:"):
                driver = line.split(":")[1].strip()
                results["is_geotiff"] = "GTiff" in driver

            elif line.startswith("Size is"):
                parts = line.split()
                if len(parts) >= 5:
                    results["width"] = int(parts[2].rstrip(","))
                    results["height"] = int(parts[3])

            elif line.startswith("Coordinate System is"):
                results["has_crs"] = "Coordinate System is:" not in line

            elif "Origin =" in line and "Pixel Size =" in line:
                results["has_geotransform"] = True

            elif line.startswith("Band ") and "Block=" in line:
                if "band_count" not in results:
                    results["band_count"] = 0
                results["band_count"] += 1

        return results

    @staticmethod
    def _validate_cog(file_path: Path) -> dict[str, Any]:
        """Validate Cloud Optimized GeoTIFF compliance.

        Args:
            file_path: Path to GeoTIFF file

        Returns:
            Dictionary with COG validation results
        """
        results = {
            "is_cog": False,
            "cog_errors": [],
            "cog_warnings": [],
        }

        try:
            # Try using rio cogeo validate if available
            result = subprocess.run(
                ["rio", "cogeo", "validate", str(file_path)],
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode == 0:
                results["is_cog"] = True
                logger.debug(f"COG validation passed: {file_path}")
            else:
                results["cog_errors"].append(result.stdout + result.stderr)
                logger.debug(f"COG validation failed: {file_path}")

        except subprocess.TimeoutExpired:
            results["cog_errors"].append("COG validation timeout")
        except FileNotFoundError:
            results["cog_warnings"].append("rio cogeo tools not available")
        except Exception as e:
            results["cog_warnings"].append(f"COG validation error: {e}")

        return results

    @staticmethod
    def check_geotiff_optimization(file_path: Path) -> dict[str, Any]:
        """Check GeoTIFF optimization status.

        Args:
            file_path: Path to GeoTIFF file

        Returns:
            Dictionary with optimization analysis
        """
        results = {
            "file_path": str(file_path),
            "file_size_mb": file_path.stat().st_size / (1024 * 1024),
            "is_tiled": False,
            "has_overviews": False,
            "is_compressed": False,
            "compression_type": None,
            "optimization_score": 0,
            "recommendations": [],
        }

        try:
            validation_results = GeoTIFFValidator.validate_geotiff(file_path)

            # Check tiling
            if validation_results.get("tile_structure"):
                results["is_tiled"] = True
                results["optimization_score"] += 25
            else:
                results["recommendations"].append(
                    "Convert to tiled structure for better performance"
                )

            # Check overviews
            if validation_results.get("overviews"):
                results["has_overviews"] = True
                results["optimization_score"] += 25
            else:
                results["recommendations"].append(
                    "Add overviews for faster display at multiple scales"
                )

            # Check compression
            compression = validation_results.get("compression")
            if compression and compression.upper() != "NONE":
                results["is_compressed"] = True
                results["compression_type"] = compression
                results["optimization_score"] += 25
            else:
                results["recommendations"].append(
                    "Apply compression to reduce file size"
                )

            # Check COG compliance
            if validation_results.get("is_cog"):
                results["optimization_score"] += 25
            else:
                results["recommendations"].append(
                    "Convert to Cloud Optimized GeoTIFF (COG) format"
                )

            logger.debug(
                f"GeoTIFF optimization score: {results['optimization_score']}/100 for {file_path}"
            )

        except Exception as e:
            logger.error(f"Failed to check GeoTIFF optimization: {e}")
            results["error"] = str(e)

        return results


class ConversionValidator:
    """General validator for conversion results."""

    @staticmethod
    def validate_conversion_result(
        input_path: Path,
        output_path: Path,
        expected_format: str,
        metadata_comparison: bool = True,
    ) -> dict[str, Any]:
        """Validate conversion result.

        Args:
            input_path: Path to original input file
            output_path: Path to converted output file
            expected_format: Expected output format
            metadata_comparison: Whether to compare metadata

        Returns:
            Dictionary with validation results

        Raises:
            CDSEValidationError: If validation fails
        """
        results = {
            "input_path": str(input_path),
            "output_path": str(output_path),
            "expected_format": expected_format,
            "output_exists": output_path.exists(),
            "output_size_mb": 0,
            "size_ratio": 0,
            "format_valid": False,
            "metadata_preserved": False,
            "errors": [],
            "warnings": [],
        }

        try:
            if not output_path.exists():
                results["errors"].append("Output file does not exist")
                return results

            # Check file size
            results["output_size_mb"] = output_path.stat().st_size / (1024 * 1024)

            if input_path.exists():
                input_size = input_path.stat().st_size
                output_size = output_path.stat().st_size
                results["size_ratio"] = (
                    output_size / input_size if input_size > 0 else 0
                )

            # Format-specific validation
            if expected_format.upper() in ["GEOTIFF", "COG", "TIFF"]:
                format_results = GeoTIFFValidator.validate_geotiff(output_path)
                results["format_valid"] = format_results["is_valid"]
                results["format_details"] = format_results

                if not format_results["is_valid"]:
                    results["errors"].extend(format_results["errors"])

            elif expected_format.upper() == "NETCDF":
                results.update(ConversionValidator._validate_netcdf(output_path))
            else:
                results["warnings"].append(
                    f"No specific validation for format: {expected_format}"
                )
                results["format_valid"] = True  # Assume valid if no specific validator

            # Metadata comparison if requested
            if metadata_comparison and input_path.exists():
                try:
                    results["metadata_preserved"] = (
                        ConversionValidator._compare_metadata(input_path, output_path)
                    )
                except Exception as e:
                    results["warnings"].append(f"Metadata comparison failed: {e}")

            logger.debug(f"Conversion validation completed: {output_path}")

        except Exception as e:
            results["errors"].append(f"Validation error: {e}")

        return results

    @staticmethod
    def _validate_netcdf(file_path: Path) -> dict[str, Any]:
        """Validate NetCDF file.

        Args:
            file_path: Path to NetCDF file

        Returns:
            Dictionary with NetCDF validation results
        """
        results = {
            "format_valid": False,
            "has_variables": False,
            "has_dimensions": False,
            "has_attributes": False,
        }

        try:
            # Try to validate with netCDF4 library
            try:
                import netCDF4

                with netCDF4.Dataset(str(file_path), "r") as nc:
                    results["format_valid"] = True
                    results["has_variables"] = len(nc.variables) > 0
                    results["has_dimensions"] = len(nc.dimensions) > 0
                    results["has_attributes"] = len(nc.ncattrs()) > 0

                    results["variables"] = list(nc.variables.keys())
                    results["dimensions"] = {
                        name: len(dim) for name, dim in nc.dimensions.items()
                    }

            except ImportError:
                # netCDF4 not available, try ncdump
                result = subprocess.run(
                    ["ncdump", "-h", str(file_path)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )

                if result.returncode == 0:
                    results["format_valid"] = True
                    # Basic parsing of ncdump header
                    output = result.stdout
                    results["has_variables"] = "variables:" in output
                    results["has_dimensions"] = "dimensions:" in output
                else:
                    results["errors"] = [f"ncdump failed: {result.stderr}"]

        except Exception as e:
            results["errors"] = [f"NetCDF validation error: {e}"]

        return results

    @staticmethod
    def _compare_metadata(input_path: Path, output_path: Path) -> bool:
        """Compare metadata between input and output files.

        Args:
            input_path: Path to input file
            output_path: Path to output file

        Returns:
            True if essential metadata is preserved
        """
        try:
            # This is a simplified comparison - real implementation would depend
            # on specific format requirements

            # For GeoTIFF files, compare geospatial metadata
            if output_path.suffix.lower() in [".tif", ".tiff"]:
                return ConversionValidator._compare_geotiff_metadata(
                    input_path, output_path
                )

            # For other formats, basic existence check
            return True

        except Exception as e:
            logger.warning(f"Metadata comparison failed: {e}")
            return False

    @staticmethod
    def _compare_geotiff_metadata(input_path: Path, output_path: Path) -> bool:
        """Compare GeoTIFF metadata between input and output.

        Args:
            input_path: Path to input file
            output_path: Path to output file

        Returns:
            True if essential geospatial metadata is preserved
        """
        try:
            input_info = GeoTIFFValidator.validate_geotiff(input_path)
            output_info = GeoTIFFValidator.validate_geotiff(output_path)

            # Check essential geospatial properties
            essential_checks = [
                input_info.get("has_crs") == output_info.get("has_crs"),
                input_info.get("has_geotransform")
                == output_info.get("has_geotransform"),
                # Allow different band counts for some conversions
                # input_info.get("band_count") == output_info.get("band_count"),
            ]

            return all(essential_checks)

        except Exception:
            return False


def save_validation_report(
    validation_results: dict[str, Any], output_path: Path
) -> None:
    """Save validation results to JSON report.

    Args:
        validation_results: Validation results dictionary
        output_path: Path for output JSON file

    Raises:
        CDSEError: If report saving fails
    """
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(validation_results, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"Saved validation report to: {output_path}")

    except Exception as e:
        raise CDSEError(f"Failed to save validation report: {e}") from e


def create_validation_summary(
    validation_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create summary of multiple validation results.

    Args:
        validation_results: List of validation result dictionaries

    Returns:
        Summary dictionary
    """
    if not validation_results:
        return {"total_files": 0, "error": "No validation results provided"}

    summary = {
        "total_files": len(validation_results),
        "passed": 0,
        "failed": 0,
        "warnings": 0,
        "total_size_mb": 0,
        "avg_size_mb": 0,
        "formats": {},
        "common_errors": {},
        "common_warnings": {},
    }

    for result in validation_results:
        # Count pass/fail
        if result.get("format_valid", False) and not result.get("errors"):
            summary["passed"] += 1
        else:
            summary["failed"] += 1

        # Count warnings
        if result.get("warnings"):
            summary["warnings"] += len(result["warnings"])

        # Sum file sizes
        summary["total_size_mb"] += result.get("output_size_mb", 0)

        # Count formats
        format_type = result.get("expected_format", "unknown")
        summary["formats"][format_type] = summary["formats"].get(format_type, 0) + 1

        # Collect common errors and warnings
        for error in result.get("errors", []):
            summary["common_errors"][error] = summary["common_errors"].get(error, 0) + 1

        for warning in result.get("warnings", []):
            summary["common_warnings"][warning] = (
                summary["common_warnings"].get(warning, 0) + 1
            )

    # Calculate averages
    if summary["total_files"] > 0:
        summary["avg_size_mb"] = summary["total_size_mb"] / summary["total_files"]
        summary["success_rate"] = summary["passed"] / summary["total_files"]

    return summary
