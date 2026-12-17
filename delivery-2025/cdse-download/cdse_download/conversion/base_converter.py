"""Abstract base converter for CDSE data format conversions.

This module provides the abstract base class that defines the interface for
format-specific converters. All converter implementations must inherit from this
base class and implement the required abstract methods.
"""

import asyncio
from abc import ABC
from abc import abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any
from collections.abc import Callable

from loguru import logger

from cdse_download.exceptions import CDSEError
from cdse_download.exceptions import CDSEValidationError
from cdse_download.models.types import CDSEProduct


class ConversionProgress:
    """Progress tracking for conversion operations."""

    def __init__(self, total_items: int = 0):
        """Initialize progress tracker.

        Args:
            total_items: Total number of items to convert
        """
        self.total_items = total_items
        self.completed_items = 0
        self.failed_items = 0
        self.start_time = datetime.now()
        self.errors: list[str] = []

    @property
    def success_items(self) -> int:
        """Get number of successfully converted items."""
        return self.completed_items - self.failed_items

    @property
    def progress_percentage(self) -> float:
        """Get progress as percentage."""
        if self.total_items == 0:
            return 0.0
        return (self.completed_items / self.total_items) * 100

    @property
    def elapsed_time(self) -> float:
        """Get elapsed time in seconds."""
        return (datetime.now() - self.start_time).total_seconds()

    def add_success(self) -> None:
        """Mark one item as successfully completed."""
        self.completed_items += 1

    def add_failure(self, error: str) -> None:
        """Mark one item as failed and record error.

        Args:
            error: Error message for the failed item
        """
        self.completed_items += 1
        self.failed_items += 1
        self.errors.append(error)
        logger.error(f"Conversion failure: {error}")

    def log_progress(self) -> None:
        """Log current progress."""
        logger.info(
            f"Conversion progress: {self.completed_items}/{self.total_items} "
            f"({self.progress_percentage:.1f}%) - "
            f"Success: {self.success_items}, Failed: {self.failed_items}"
        )


class ConversionOptions:
    """Configuration options for conversion operations."""

    def __init__(
        self,
        output_format: str,
        output_directory: Path,
        overwrite_existing: bool = False,
        preserve_metadata: bool = True,
        compress_output: bool = True,
        validate_output: bool = True,
        cleanup_intermediate: bool = True,
        max_workers: int = 4,
        chunk_size: int | None = None,
        **format_specific_options: Any,
    ):
        """Initialize conversion options.

        Args:
            output_format: Target output format (e.g., 'GeoTIFF', 'COG', 'NetCDF')
            output_directory: Directory for converted files
            overwrite_existing: Whether to overwrite existing output files
            preserve_metadata: Whether to preserve original metadata
            compress_output: Whether to apply compression to output files
            validate_output: Whether to validate converted files
            cleanup_intermediate: Whether to clean up intermediate files
            max_workers: Maximum number of concurrent workers
            chunk_size: Processing chunk size for large datasets
            **format_specific_options: Additional format-specific options
        """
        self.output_format = output_format
        self.output_directory = Path(output_directory)
        self.overwrite_existing = overwrite_existing
        self.preserve_metadata = preserve_metadata
        self.compress_output = compress_output
        self.validate_output = validate_output
        self.cleanup_intermediate = cleanup_intermediate
        self.max_workers = max_workers
        self.chunk_size = chunk_size
        self.format_specific_options = format_specific_options

        # Ensure output directory exists
        self.output_directory.mkdir(parents=True, exist_ok=True)


class BaseConverter(ABC):
    """Abstract base class for format-specific converters.

    This class provides a common interface and shared functionality for all
    converter implementations, including progress tracking, error handling,
    and validation.
    """

    def __init__(
        self,
        options: ConversionOptions,
        progress_callback: Callable | None = None,
    ):
        """Initialize base converter.

        Args:
            options: Conversion configuration options
            progress_callback: Optional callback for progress updates
        """
        self.options = options
        self.progress_callback = progress_callback
        self.progress = ConversionProgress()

    @property
    @abstractmethod
    def supported_input_formats(self) -> list[str]:
        """Get list of supported input formats."""

    @property
    @abstractmethod
    def supported_output_formats(self) -> list[str]:
        """Get list of supported output formats."""

    @property
    @abstractmethod
    def converter_name(self) -> str:
        """Get the converter name/identifier."""

    def validate_input_format(self, product: CDSEProduct) -> bool:
        """Validate if product format is supported by this converter.

        Args:
            product: CDSE product to validate

        Returns:
            True if product format is supported

        Raises:
            CDSEValidationError: If product format is not supported
        """
        # Extract format from product metadata or file extension
        product_format = self._extract_product_format(product)

        if product_format not in self.supported_input_formats:
            raise CDSEValidationError(
                f"Unsupported input format '{product_format}' for {self.converter_name}. "
                f"Supported formats: {self.supported_input_formats}",
                details={"product_id": product.id, "detected_format": product_format},
            )

        return True

    def validate_output_format(self) -> bool:
        """Validate if output format is supported by this converter.

        Returns:
            True if output format is supported

        Raises:
            CDSEValidationError: If output format is not supported
        """
        if self.options.output_format not in self.supported_output_formats:
            raise CDSEValidationError(
                f"Unsupported output format '{self.options.output_format}' for {self.converter_name}. "
                f"Supported formats: {self.supported_output_formats}",
                details={"requested_format": self.options.output_format},
            )

        return True

    @abstractmethod
    def _extract_product_format(self, product: CDSEProduct) -> str:
        """Extract format information from product.

        Args:
            product: CDSE product

        Returns:
            Format identifier string
        """

    @abstractmethod
    async def convert_single(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Convert a single product to the target format.

        Args:
            product: CDSE product to convert
            input_path: Path to input file/directory
            output_path: Path for output file/directory

        Returns:
            Path to converted output

        Raises:
            CDSEError: If conversion fails
        """

    @abstractmethod
    async def validate_converted_output(
        self,
        output_path: Path,
        original_product: CDSEProduct,
    ) -> bool:
        """Validate converted output file.

        Args:
            output_path: Path to converted file
            original_product: Original product for comparison

        Returns:
            True if validation passes

        Raises:
            CDSEValidationError: If validation fails
        """

    async def convert_multiple(
        self,
        products: list[CDSEProduct],
        input_paths: list[Path],
    ) -> dict[str, Path]:
        """Convert multiple products concurrently.

        Args:
            products: List of CDSE products to convert
            input_paths: List of corresponding input paths

        Returns:
            Dictionary mapping product IDs to output paths

        Raises:
            CDSEError: If conversion setup fails
        """
        if len(products) != len(input_paths):
            raise CDSEError(
                "Number of products must match number of input paths",
                details={"products": len(products), "paths": len(input_paths)},
            )

        # Validate all inputs first
        self.validate_output_format()
        for product in products:
            self.validate_input_format(product)

        # Initialize progress tracking
        self.progress = ConversionProgress(total_items=len(products))
        logger.info(
            f"Starting conversion of {len(products)} products using {self.converter_name}"
        )

        # Create semaphore to limit concurrent conversions
        semaphore = asyncio.Semaphore(self.options.max_workers)
        results = {}

        async def convert_with_semaphore(
            product: CDSEProduct, input_path: Path
        ) -> None:
            """Convert single product with concurrency control."""
            async with semaphore:
                try:
                    output_path = self._generate_output_path(product)

                    # Skip if output exists and overwrite is disabled
                    if output_path.exists() and not self.options.overwrite_existing:
                        logger.info(f"Skipping {product.id}: output already exists")
                        results[product.id] = output_path
                        self.progress.add_success()
                        return

                    converted_path = await self.convert_single(
                        product, input_path, output_path
                    )

                    # Validate output if requested
                    if self.options.validate_output:
                        await self.validate_converted_output(converted_path, product)

                    results[product.id] = converted_path
                    self.progress.add_success()

                    logger.debug(
                        f"Successfully converted {product.id} to {converted_path}"
                    )

                except Exception as e:
                    error_msg = f"Failed to convert {product.id}: {e}"
                    self.progress.add_failure(error_msg)
                    # Don't raise - continue with other conversions

                # Report progress
                if self.progress_callback:
                    self.progress_callback(self.progress)

                # Log progress periodically
                if self.progress.completed_items % max(1, len(products) // 10) == 0:
                    self.progress.log_progress()

        # Execute conversions concurrently
        tasks = [
            convert_with_semaphore(product, input_path)
            for product, input_path in zip(products, input_paths, strict=False)
        ]

        await asyncio.gather(*tasks, return_exceptions=True)

        # Final progress report
        self.progress.log_progress()

        if self.progress.failed_items > 0:
            logger.warning(
                f"Conversion completed with {self.progress.failed_items} failures. "
                f"Check logs for details."
            )

        return results

    def _generate_output_path(self, product: CDSEProduct) -> Path:
        """Generate output path for converted product.

        Args:
            product: CDSE product

        Returns:
            Path for output file
        """
        # Create product-specific subdirectory
        product_dir = (
            self.options.output_directory
            / product.collection
            / self.options.output_format.lower()
        )
        product_dir.mkdir(parents=True, exist_ok=True)

        # Generate filename with appropriate extension
        extension = self._get_output_extension()
        filename = f"{product.id}{extension}"

        return product_dir / filename

    @abstractmethod
    def _get_output_extension(self) -> str:
        """Get file extension for output format.

        Returns:
            File extension including the dot (e.g., '.tif', '.nc')
        """

    async def cleanup_intermediate_files(self, intermediate_paths: list[Path]) -> None:
        """Clean up intermediate files if configured to do so.

        Args:
            intermediate_paths: List of intermediate file paths to clean up
        """
        if not self.options.cleanup_intermediate:
            return

        for path in intermediate_paths:
            try:
                if path.exists():
                    if path.is_file():
                        path.unlink()
                    elif path.is_dir():
                        import shutil

                        shutil.rmtree(path)
                    logger.debug(f"Cleaned up intermediate file: {path}")
            except Exception as e:
                logger.warning(f"Failed to clean up {path}: {e}")

    def get_conversion_metadata(self, product: CDSEProduct) -> dict[str, Any]:
        """Generate metadata for the conversion process.

        Args:
            product: Original CDSE product

        Returns:
            Dictionary containing conversion metadata
        """
        return {
            "converter": self.converter_name,
            "conversion_time": datetime.now().isoformat(),
            "input_format": self._extract_product_format(product),
            "output_format": self.options.output_format,
            "original_product_id": product.id,
            "original_collection": product.collection,
            "conversion_options": {
                "preserve_metadata": self.options.preserve_metadata,
                "compress_output": self.options.compress_output,
                "validate_output": self.options.validate_output,
            },
        }

    # Synchronous wrappers
    def convert_single_sync(
        self,
        product: CDSEProduct,
        input_path: Path,
        output_path: Path,
    ) -> Path:
        """Synchronous wrapper for convert_single method."""
        return asyncio.run(self.convert_single(product, input_path, output_path))

    def convert_multiple_sync(
        self,
        products: list[CDSEProduct],
        input_paths: list[Path],
    ) -> dict[str, Path]:
        """Synchronous wrapper for convert_multiple method."""
        return asyncio.run(self.convert_multiple(products, input_paths))

    def validate_converted_output_sync(
        self,
        output_path: Path,
        original_product: CDSEProduct,
    ) -> bool:
        """Synchronous wrapper for validate_converted_output method."""
        return asyncio.run(
            self.validate_converted_output(output_path, original_product)
        )
