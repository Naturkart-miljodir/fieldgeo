"""Conversion command-line interface for CDSE Download Tool.

This module provides CLI commands for converting CDSE data products between formats
including auto-detection of product types, batch conversion, and format-specific
optimization options.
"""

import asyncio
import sys
from pathlib import Path
from typing import Any, ClassVar

import click
from loguru import logger

from cdse_download.conversion import (
    BaseConverter,
    CLMSConverter,
    COPDEMConverter,
    ConversionOptions,
    GlobalMosaicsConverter,
    LandsatConverter,
    S2GLCConverter,
    Sentinel1Converter,
    Sentinel3Converter,
    Sentinel5PConverter,
    Sentinel6Converter,
)
from cdse_download.exceptions import CDSEError, CDSEValidationError
from cdse_download.models.types import CDSEProduct, CDSEAsset


class ProductDetector:
    """Utility class for auto-detecting product types from file paths."""

    @staticmethod
    def detect_product_type(input_path: Path) -> str | None:
        """Detect product type from input path patterns.

        Args:
            input_path: Path to input file or directory

        Returns:
            Product type identifier or None if cannot detect
        """
        path_name = input_path.name.upper()

        # Sentinel patterns
        if path_name.startswith("S1") and ".SAFE" in path_name:
            return "SENTINEL-1"
        if path_name.startswith("S2") and ".SAFE" in path_name:
            return "SENTINEL-2"
        if path_name.startswith("S3") and ".SEN3" in path_name:
            return "SENTINEL-3"
        if path_name.startswith("S5P") and ".nc" in path_name.lower():
            return "SENTINEL-5P"
        if path_name.startswith("S6") and ".nc" in path_name.lower():
            return "SENTINEL-6"

        # Landsat patterns
        if any(pattern in path_name for pattern in ["LC08", "LC09", "LE07", "LT05"]):
            return "LANDSAT"

        # CLMS patterns
        if any(pattern in path_name for pattern in ["CORINE", "HRL", "CLC", "CLMS"]):
            return "CLMS"

        # COP-DEM patterns
        if any(pattern in path_name for pattern in ["COP-DEM", "COPDEM", "DEM"]):
            return "COP-DEM"

        # S2GLC patterns
        if any(pattern in path_name for pattern in ["S2GLC", "PROBAV"]):
            return "S2GLC"

        # Global Mosaics patterns
        if (
            any(pattern in path_name for pattern in ["MOSAIC", "S1_", "S2_"])
            and "_V" in path_name
        ):
            return "GLOBAL-MOSAICS"

        return None

    @staticmethod
    def create_mock_product(input_path: Path, product_type: str) -> CDSEProduct:
        """Create a mock CDSEProduct for conversion when metadata is unavailable.

        Args:
            input_path: Path to input file
            product_type: Detected product type

        Returns:
            Mock CDSEProduct for conversion
        """
        return CDSEProduct(
            id=input_path.stem,
            collection=product_type,
            title=f"Local {product_type} product",
            description=f"Locally converted {product_type} data",
            geometry={"type": "Point", "coordinates": [0, 0]},  # Placeholder
            properties={"datetime": "2024-01-01T00:00:00Z"},
            assets={
                "data": CDSEAsset(
                    href=str(input_path),
                    title="Data file",
                    media_type="application/octet-stream",
                )
            },
            download_url=str(input_path),
            file_size=input_path.stat().st_size if input_path.exists() else 0,
            checksum="unknown",
            platform=product_type.split("-")[0],
            instrument="unknown",
            product_type="unknown",
            processing_level="unknown",
            sensing_time=None,
        )


class ConverterFactory:
    """Factory for creating appropriate converters based on product type."""

    _converter_mapping: ClassVar[dict[str, type[BaseConverter]]] = {
        "SENTINEL-1": Sentinel1Converter,
        "SENTINEL-2": Sentinel1Converter,  # Use S1 converter as fallback
        "SENTINEL-3": Sentinel3Converter,
        "SENTINEL-5P": Sentinel5PConverter,
        "SENTINEL-6": Sentinel6Converter,
        "LANDSAT": LandsatConverter,
        "CLMS": CLMSConverter,
        "COP-DEM": COPDEMConverter,
        "S2GLC": S2GLCConverter,
        "GLOBAL-MOSAICS": GlobalMosaicsConverter,
    }

    @classmethod
    def create_converter(
        self,
        product_type: str,
        options: ConversionOptions,
        progress_callback: Any = None,
    ) -> BaseConverter:
        """Create appropriate converter for product type.

        Args:
            product_type: Product type identifier
            options: Conversion options
            progress_callback: Optional progress callback

        Returns:
            Appropriate converter instance

        Raises:
            CDSEError: If no converter available for product type
        """
        converter_class = self._converter_mapping.get(product_type)
        if not converter_class:
            raise CDSEError(
                f"No converter available for product type: {product_type}",
                details={"available_types": list(self._converter_mapping.keys())},
            )

        return converter_class(options, progress_callback)

    @classmethod
    def get_supported_types(cls) -> list[str]:
        """Get list of supported product types."""
        return list(cls._converter_mapping.keys())


class ConversionProgressReporter:
    """Progress reporter for conversion operations."""

    def __init__(self, verbose: bool = False):
        """Initialize progress reporter.

        Args:
            verbose: Whether to show detailed progress
        """
        self.verbose = verbose
        self.last_percentage = 0

    def report_progress(self, progress) -> None:
        """Report conversion progress.

        Args:
            progress: ConversionProgress instance
        """
        if self.verbose or progress.progress_percentage - self.last_percentage >= 10:
            click.echo(
                f"Progress: {progress.completed_items}/{progress.total_items} "
                f"({progress.progress_percentage:.1f}%) - "
                f"Success: {progress.success_items}, Failed: {progress.failed_items}"
            )
            self.last_percentage = progress.progress_percentage

    def report_completion(self, results: dict[str, Path], progress) -> None:
        """Report conversion completion statistics.

        Args:
            results: Conversion results
            progress: Final progress state
        """
        click.echo("\nConversion completed:")
        click.echo(f"  Total processed: {progress.completed_items}")
        click.echo(f"  Successful: {progress.success_items}")
        click.echo(f"  Failed: {progress.failed_items}")
        click.echo(f"  Elapsed time: {progress.elapsed_time:.1f} seconds")

        if progress.errors and self.verbose:
            click.echo("\nErrors encountered:")
            for error in progress.errors:
                click.echo(f"  - {error}")


def validate_input_path(input_path: Path) -> None:
    """Validate input path exists and is accessible.

    Args:
        input_path: Path to validate

    Raises:
        click.ClickException: If path is invalid
    """
    if not input_path.exists():
        raise click.ClickException(f"Input path does not exist: {input_path}")

    if not (input_path.is_file() or input_path.is_dir()):
        raise click.ClickException(
            f"Input path is not a file or directory: {input_path}"
        )


def validate_format_compatibility(product_type: str, output_format: str) -> None:
    """Validate that output format is supported for product type.

    Args:
        product_type: Detected product type
        output_format: Requested output format

    Raises:
        click.ClickException: If format combination is not supported
    """
    try:
        # Create temporary options to test compatibility
        temp_options = ConversionOptions(
            output_format=output_format,
            output_directory=Path.cwd(),  # Use current directory for validation
        )
        converter = ConverterFactory.create_converter(product_type, temp_options)
        converter.validate_output_format()
    except (CDSEError, CDSEValidationError) as e:
        raise click.ClickException(f"Format validation failed: {e}") from e


async def convert_single_file(
    input_path: Path,
    output_path: Path,
    output_format: str,
    product_type: str | None = None,
    overwrite: bool = False,
    compress: bool = True,
    validate_output: bool = True,
    preserve_metadata: bool = True,
    progress_reporter: ConversionProgressReporter | None = None,
    **format_options: Any,
) -> Path:
    """Convert a single file.

    Args:
        input_path: Path to input file
        output_path: Path for output file
        output_format: Target output format
        product_type: Product type (auto-detected if None)
        overwrite: Whether to overwrite existing files
        compress: Whether to compress output
        validate_output: Whether to validate converted output
        preserve_metadata: Whether to preserve metadata
        progress_reporter: Progress reporter instance
        **format_options: Format-specific options

    Returns:
        Path to converted file

    Raises:
        CDSEError: If conversion fails
    """
    # Auto-detect product type if not provided
    if not product_type:
        product_type = ProductDetector.detect_product_type(input_path)
        if not product_type:
            raise CDSEError(f"Cannot auto-detect product type for: {input_path}")

    logger.info(f"Converting {product_type} product: {input_path}")

    # Create conversion options
    options = ConversionOptions(
        output_format=output_format,
        output_directory=output_path.parent,
        overwrite_existing=overwrite,
        preserve_metadata=preserve_metadata,
        compress_output=compress,
        validate_output=validate_output,
        **format_options,
    )

    # Create converter
    progress_callback = progress_reporter.report_progress if progress_reporter else None
    converter = ConverterFactory.create_converter(
        product_type, options, progress_callback
    )

    # Create mock product for conversion
    product = ProductDetector.create_mock_product(input_path, product_type)

    # Perform conversion
    result_path = await converter.convert_single(product, input_path, output_path)

    logger.info(f"Successfully converted to: {result_path}")
    return result_path


async def convert_multiple_files(
    input_paths: list[Path],
    output_dir: Path,
    output_format: str,
    product_type: str | None = None,
    overwrite: bool = False,
    compress: bool = True,
    validate_output: bool = True,
    preserve_metadata: bool = True,
    max_workers: int = 4,
    progress_reporter: ConversionProgressReporter | None = None,
    **format_options: Any,
) -> dict[str, Path]:
    """Convert multiple files.

    Args:
        input_paths: List of input file paths
        output_dir: Output directory
        output_format: Target output format
        product_type: Product type (auto-detected if None)
        overwrite: Whether to overwrite existing files
        compress: Whether to compress output
        validate_output: Whether to validate converted output
        preserve_metadata: Whether to preserve metadata
        max_workers: Maximum concurrent workers
        progress_reporter: Progress reporter instance
        **format_options: Format-specific options

    Returns:
        Dictionary mapping input paths to output paths

    Raises:
        CDSEError: If conversion setup fails
    """
    # Auto-detect product types if not provided
    products = []
    for input_path in input_paths:
        detected_type = product_type or ProductDetector.detect_product_type(input_path)
        if not detected_type:
            logger.warning(f"Cannot detect product type for {input_path}, skipping")
            continue

        product = ProductDetector.create_mock_product(input_path, detected_type)
        products.append(product)

    if not products:
        raise CDSEError("No valid products found for conversion")

    # Group by product type for efficient processing
    type_groups = {}
    for product, input_path in zip(products, input_paths, strict=False):
        product_type = product.collection
        if product_type not in type_groups:
            type_groups[product_type] = {"products": [], "paths": []}
        type_groups[product_type]["products"].append(product)
        type_groups[product_type]["paths"].append(input_path)

    # Convert each group with appropriate converter
    all_results = {}

    for ptype, group in type_groups.items():
        logger.info(f"Converting {len(group['products'])} {ptype} products")

        # Create conversion options
        options = ConversionOptions(
            output_format=output_format,
            output_directory=output_dir,
            overwrite_existing=overwrite,
            preserve_metadata=preserve_metadata,
            compress_output=compress,
            validate_output=validate_output,
            max_workers=max_workers,
            **format_options,
        )

        # Create converter
        progress_callback = (
            progress_reporter.report_progress if progress_reporter else None
        )
        converter = ConverterFactory.create_converter(ptype, options, progress_callback)

        # Convert products
        results = await converter.convert_multiple(group["products"], group["paths"])
        all_results.update(results)

    return all_results


@click.group(name="convert")
@click.pass_context
def convert_cli(ctx: click.Context) -> None:
    """Convert CDSE data products between formats.

    The convert command provides functionality to convert satellite data products
    between different formats with support for auto-detection of product types,
    batch processing, and format-specific optimizations.

    Supported input formats:
    - Sentinel-1/2 SAFE archives
    - Sentinel-3 SEN3 directories
    - Sentinel-5P/6 NetCDF files
    - Landsat Collection 2 data
    - CLMS raster and vector products
    - COP-DEM elevation data
    - S2GLC classification products
    - Global Mosaics products

    Supported output formats:
    - GeoTIFF (standard and COG-compliant)
    - NetCDF (CF-compliant)
    - Format-specific optimized outputs

    Examples:
        cdse convert single input.SAFE output.tif --format GeoTIFF
        cdse convert batch input_dir/ output_dir/ --format COG
        cdse convert single S1A_IW_GRDH_1SDV.SAFE result.tif --type SENTINEL-1
    """


@convert_cli.command("single")
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.argument("output_path", type=click.Path(path_type=Path))
@click.option(
    "--format",
    "-f",
    "output_format",
    type=click.Choice(["GeoTIFF", "COG", "NetCDF"], case_sensitive=False),
    default="GeoTIFF",
    help="Output format",
)
@click.option(
    "--type",
    "-t",
    "product_type",
    type=click.Choice(ConverterFactory.get_supported_types(), case_sensitive=False),
    help="Product type (auto-detected if not specified)",
)
@click.option("--overwrite", "-w", is_flag=True, help="Overwrite existing output files")
@click.option("--no-compress", is_flag=True, help="Disable output compression")
@click.option("--no-validate", is_flag=True, help="Skip output validation")
@click.option("--no-metadata", is_flag=True, help="Don't preserve original metadata")
@click.option(
    "--verbose", "-v", is_flag=True, help="Show detailed progress information"
)
@click.pass_context
def convert_single(
    ctx: click.Context,
    input_path: Path,
    output_path: Path,
    output_format: str,
    product_type: str | None,
    overwrite: bool,
    no_compress: bool,
    no_validate: bool,
    no_metadata: bool,
    verbose: bool,
) -> None:
    """Convert a single product to target format.

    INPUT_PATH is the path to the input product (file or directory).
    OUTPUT_PATH is the path for the converted output file.

    The tool will auto-detect the product type from the input path if not specified.
    Output format will be optimized based on the detected product characteristics.

    Examples:
        # Convert Sentinel-1 SAFE to GeoTIFF
        cdse convert single S1A_IW_GRDH_1SDV.SAFE output.tif

        # Convert with specific format and options
        cdse convert single input.nc output.tif --format COG --overwrite

        # Convert with explicit product type
        cdse convert single data.tif result.tif --type CLMS --format GeoTIFF
    """
    try:
        # Validate inputs
        validate_input_path(input_path)

        # Auto-detect product type if not specified
        if not product_type:
            product_type = ProductDetector.detect_product_type(input_path)
            if not product_type:
                raise click.ClickException(
                    f"Cannot auto-detect product type for {input_path}. "
                    f"Please specify --type. Supported types: {', '.join(ConverterFactory.get_supported_types())}"
                )
            click.echo(f"Auto-detected product type: {product_type}")

        # Validate format compatibility
        validate_format_compatibility(product_type, output_format)

        # Create output directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Check if output exists
        if output_path.exists() and not overwrite:
            raise click.ClickException(
                f"Output file exists: {output_path}. Use --overwrite to replace it."
            )

        # Setup progress reporting
        progress_reporter = ConversionProgressReporter(verbose=verbose)

        click.echo(f"Converting {input_path} -> {output_path}")
        click.echo(f"Product type: {product_type}")
        click.echo(f"Output format: {output_format}")

        # Perform conversion
        result_path = asyncio.run(
            convert_single_file(
                input_path=input_path,
                output_path=output_path,
                output_format=output_format,
                product_type=product_type,
                overwrite=overwrite,
                compress=not no_compress,
                validate_output=not no_validate,
                preserve_metadata=not no_metadata,
                progress_reporter=progress_reporter,
            )
        )

        click.echo(f"✓ Conversion completed: {result_path}")

    except click.ClickException:
        raise
    except (CDSEError, CDSEValidationError) as e:
        logger.error(f"Conversion failed: {e}")
        click.echo(f"Conversion failed: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nConversion interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error during conversion: {e}")
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@convert_cli.command("batch")
@click.argument(
    "input_dir", type=click.Path(exists=True, file_okay=False, path_type=Path)
)
@click.argument("output_dir", type=click.Path(path_type=Path))
@click.option(
    "--format",
    "-f",
    "output_format",
    type=click.Choice(["GeoTIFF", "COG", "NetCDF"], case_sensitive=False),
    default="GeoTIFF",
    help="Output format",
)
@click.option(
    "--type",
    "-t",
    "product_type",
    type=click.Choice(ConverterFactory.get_supported_types(), case_sensitive=False),
    help="Product type (auto-detected if not specified)",
)
@click.option(
    "--pattern",
    "-p",
    default="*",
    help="File pattern to match (e.g., '*.SAFE', '*.nc')",
)
@click.option(
    "--recursive", "-r", is_flag=True, help="Search input directory recursively"
)
@click.option("--overwrite", "-w", is_flag=True, help="Overwrite existing output files")
@click.option("--no-compress", is_flag=True, help="Disable output compression")
@click.option("--no-validate", is_flag=True, help="Skip output validation")
@click.option("--no-metadata", is_flag=True, help="Don't preserve original metadata")
@click.option(
    "--max-workers",
    "-j",
    type=int,
    default=4,
    help="Maximum number of concurrent conversions",
)
@click.option(
    "--verbose", "-v", is_flag=True, help="Show detailed progress information"
)
@click.pass_context
def convert_batch(
    ctx: click.Context,
    input_dir: Path,
    output_dir: Path,
    output_format: str,
    product_type: str | None,
    pattern: str,
    recursive: bool,
    overwrite: bool,
    no_compress: bool,
    no_validate: bool,
    no_metadata: bool,
    max_workers: int,
    verbose: bool,
) -> None:
    """Convert multiple products in batch mode.

    INPUT_DIR is the directory containing input products.
    OUTPUT_DIR is the directory where converted files will be saved.

    The tool will search for matching files in the input directory and convert
    them using the specified format and options. Products will be organized
    in subdirectories by collection and format.

    Examples:
        # Convert all SAFE archives in directory
        cdse convert batch ./input ./output --format COG --pattern "*.SAFE"

        # Batch convert with auto-detection
        cdse convert batch ./products ./converted --recursive

        # Convert specific product type
        cdse convert batch ./clms ./output --type CLMS --format GeoTIFF
    """
    try:
        # Find input files
        if recursive:
            input_files = list(input_dir.rglob(pattern))
        else:
            input_files = list(input_dir.glob(pattern))

        # Filter for files/directories that look like products
        valid_inputs = []
        for path in input_files:
            # Skip hidden files and obvious non-products
            if path.name.startswith("."):
                continue
            if path.is_file() or (
                path.is_dir() and any(ext in path.name for ext in [".SAFE", ".SEN3"])
            ):
                valid_inputs.append(path)

        if not valid_inputs:
            raise click.ClickException(
                f"No matching files found in {input_dir} with pattern '{pattern}'"
            )

        click.echo(f"Found {len(valid_inputs)} products to convert")

        # Validate product types if not auto-detecting
        if product_type:
            validate_format_compatibility(product_type, output_format)
            click.echo(f"Product type: {product_type}")
        else:
            click.echo("Product type: auto-detect")

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Setup progress reporting
        progress_reporter = ConversionProgressReporter(verbose=verbose)

        click.echo(f"Output directory: {output_dir}")
        click.echo(f"Output format: {output_format}")
        click.echo(f"Max workers: {max_workers}")
        click.echo("Starting batch conversion...")

        # Perform batch conversion
        results = asyncio.run(
            convert_multiple_files(
                input_paths=valid_inputs,
                output_dir=output_dir,
                output_format=output_format,
                product_type=product_type,
                overwrite=overwrite,
                compress=not no_compress,
                validate_output=not no_validate,
                preserve_metadata=not no_metadata,
                max_workers=max_workers,
                progress_reporter=progress_reporter,
            )
        )

        # Report results
        progress_reporter.report_completion(results, progress_reporter)

        successful = len([r for r in results.values() if r])
        click.echo(
            f"✓ Batch conversion completed: {successful}/{len(valid_inputs)} successful"
        )

        if successful < len(valid_inputs):
            sys.exit(1)

    except click.ClickException:
        raise
    except (CDSEError, CDSEValidationError) as e:
        logger.error(f"Batch conversion failed: {e}")
        click.echo(f"Batch conversion failed: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nBatch conversion interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error during batch conversion: {e}")
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@convert_cli.command("info")
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option("--verbose", "-v", is_flag=True, help="Show detailed information")
@click.pass_context
def convert_info(
    ctx: click.Context,
    input_path: Path,
    verbose: bool,
) -> None:
    """Show information about a product and conversion options.

    INPUT_PATH is the path to the input product (file or directory).

    This command analyzes the input product and shows:
    - Detected product type
    - Available output formats
    - Recommended conversion options
    - Product metadata (if verbose)

    Examples:
        cdse convert info S1A_IW_GRDH_1SDV.SAFE
        cdse convert info input.nc --verbose
    """
    try:
        # Validate input
        validate_input_path(input_path)

        # Detect product type
        product_type = ProductDetector.detect_product_type(input_path)

        click.echo(f"Product Analysis: {input_path.name}")
        click.echo("=" * 50)

        if product_type:
            click.echo(f"Detected type: {product_type}")

            # Show supported formats for this product type
            try:
                temp_options = ConversionOptions(
                    output_format="GeoTIFF", output_directory=Path.cwd()
                )
                converter = ConverterFactory.create_converter(
                    product_type, temp_options
                )

                click.echo(
                    f"Supported input formats: {', '.join(converter.supported_input_formats)}"
                )
                click.echo(
                    f"Supported output formats: {', '.join(converter.supported_output_formats)}"
                )
                click.echo(f"Converter: {converter.converter_name}")

            except Exception as e:
                click.echo(f"Error analyzing converter capabilities: {e}")

        else:
            click.echo("Type: UNKNOWN (cannot auto-detect)")
            click.echo(
                f"Supported types: {', '.join(ConverterFactory.get_supported_types())}"
            )

        # Show file information
        if input_path.is_file():
            size_mb = input_path.stat().st_size / (1024 * 1024)
            click.echo(f"File size: {size_mb:.1f} MB")
        elif input_path.is_dir():
            # Count files in directory
            file_count = len(list(input_path.rglob("*")))
            click.echo(f"Directory contents: {file_count} files")

        if verbose and product_type:
            click.echo("\nRecommended conversion options:")
            click.echo("- Format: COG (for web-compatible GeoTIFF)")
            click.echo("- Compression: Enabled (reduces file size)")
            click.echo("- Validation: Enabled (ensures data integrity)")
            click.echo("- Metadata: Preserved (maintains product information)")

    except click.ClickException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing product: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    convert_cli()
