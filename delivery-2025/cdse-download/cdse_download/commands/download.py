"""Download command-line interface for CDSE Download Tool.

This module provides CLI commands for downloading CDSE data products
including single product downloads, batch downloads from files,
and direct downloads from search results.
"""

import asyncio
import re
import sys
from pathlib import Path

import click
from loguru import logger
import magic

from cdse_download.auth import CDSEAuth
from cdse_download.utils.cli_helpers import get_auth_from_context
from cdse_download.core.odata import CDSEODataClient
from cdse_download.download.manager import DownloadManager
from cdse_download.download.sync_manager import SyncDownloadManager
from cdse_download.exceptions import CDSEAuthenticationError
from cdse_download.exceptions import CDSEError


def validate_and_rename_file(file_path: Path) -> Path:
    """Validate file type and rename if extension doesn't match content.

    Args:
        file_path: Path to the downloaded file

    Returns:
        Path: Final path after potential renaming
    """
    try:
        # Get MIME type using python-magic
        mime = magic.Magic(mime=True)
        mime_type = mime.from_file(str(file_path))

        # Map MIME types to extensions
        mime_to_ext = {
            'application/zip': '.zip',
            'application/x-zip': '.zip',
            'application/x-zip-compressed': '.zip',
            'image/tiff': '.tif',
            'image/geotiff': '.tif',
            'application/x-geotiff': '.tif',
            'application/netcdf': '.nc',
            'application/x-netcdf': '.nc',
            'application/x-hdf': '.hdf',
            'application/x-hdf5': '.hdf5',
            'image/jpeg': '.jpg',
            'image/jp2': '.jp2',
            'application/octet-stream': None,  # Binary, keep original
        }

        # Get the correct extension based on MIME type
        correct_ext = mime_to_ext.get(mime_type)

        # If MIME type is unknown or octet-stream, try to detect from content
        if correct_ext is None and mime_type == 'application/octet-stream':
            # Check file magic bytes for specific formats
            with open(file_path, 'rb') as f:
                header = f.read(512)
                if header.startswith(b'PK'):
                    correct_ext = '.zip'
                elif header.startswith(b'II*\x00') or header.startswith(b'MM\x00*'):
                    correct_ext = '.tif'  # TIFF
                elif header.startswith(b'CDF') or header.startswith(b'\x89HDF'):
                    correct_ext = '.nc'  # NetCDF

        # If we found a correct extension and it differs from current
        if correct_ext and file_path.suffix.lower() != correct_ext.lower():
            # Create new filename with correct extension
            new_path = file_path.with_suffix(correct_ext)

            # Rename the file
            file_path.rename(new_path)

            # Log warning about the rename
            logger.warning(
                f"File extension mismatch detected! Renamed: {file_path.name} -> {new_path.name} "
                f"(MIME type: {mime_type})"
            )

            return new_path

        return file_path

    except Exception as e:
        logger.warning(f"Could not validate file type for {file_path}: {e}")
        return file_path


def detect_product_id_type(product_id: str) -> str:
    """Detect the type of product ID.
    
    Args:
        product_id: Product identifier to analyze
        
    Returns:
        String indicating the ID type: 'odata' or 'stac'
        
    Examples:
        >>> detect_product_id_type("b99b7446-6a39-41da-9e58-f7182d40f4c6")
        'odata'
        >>> detect_product_id_type("S2A_MSIL2A_20240715_T32VNM_N0511_R001")
        'stac'
        >>> detect_product_id_type("2b0c2e88-bfbe-466e-a4fc-bb6f7b31749c")
        'stac'
    """
    # OData IDs are UUIDs: 8-4-4-4-12 hex digits with hyphens
    uuid_pattern = r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
    
    if re.match(uuid_pattern, product_id):
        # Additional check: OData UUIDs are typically longer strings
        # STAC IDs that look like UUIDs are usually shorter
        # However, both can be valid UUIDs, so we need another heuristic
        
        # For now, assume all valid UUIDs are OData product IDs
        # This can be refined based on additional patterns if needed
        return "odata"
    # Non-UUID formats are typically STAC item IDs
    return "stac"


class ProgressReporter:
    """Simple progress reporter for downloads."""

    def __init__(self):
        """Initialize progress reporter."""
        self.last_percent = 0

    def report_single_progress(self, downloaded_bytes: int, total_bytes: int) -> None:
        """Report progress for a single download."""
        if total_bytes > 0:
            percent = (downloaded_bytes / total_bytes) * 100
            if percent - self.last_percent >= 10:  # Update every 10%
                click.echo(
                    f"Progress: {percent:.1f}% "
                    f"({downloaded_bytes / (1024**2):.1f} MB / {total_bytes / (1024**2):.1f} MB)"
                )
                self.last_percent = percent

    def report_batch_progress(self, stats) -> None:
        """Report progress for batch downloads."""
        if hasattr(stats, "completed_products") and hasattr(stats, "total_products"):
            completed = stats.completed_products
            total = stats.total_products
            percent = (completed / total) * 100 if total > 0 else 0
            click.echo(f"Batch progress: {completed}/{total} products ({percent:.1f}%)")


def load_product_ids_from_file(file_path: Path) -> list[str]:
    """Load product IDs from a text file.

    Args:
        file_path: Path to file containing product IDs

    Returns:
        List of product IDs

    Raises:
        click.ClickException: If file cannot be read or is empty
    """
    try:
        content = file_path.read_text().strip()
        if not content:
            raise click.ClickException(f"File {file_path} is empty")

        # Split by lines and filter out empty lines and comments
        product_ids = []
        for line in content.splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                product_ids.append(line)

        if not product_ids:
            raise click.ClickException(f"No valid product IDs found in {file_path}")

        return product_ids

    except FileNotFoundError as e:
        raise click.ClickException(f"File not found: {file_path}") from e
    except Exception as e:
        raise click.ClickException(f"Error reading file {file_path}: {e}") from e


def download_single_product_by_api_sync(
    product_id: str,
    download_url: str,
    api_hint: str,
    output_file: Path,
    auth: CDSEAuth,
    download_manager,
    file_size: int = 0,
    product_title: str = "",
) -> bool:
    """Download a single product using specific API information (synchronous).

    Args:
        product_id: Product identifier
        download_url: Direct download URL
        api_hint: API that was used to find this product ("odata", "stac", "auto")
        output_file: Output file path
        auth: Authentication object
        download_manager: Download manager instance

    Returns:
        True if download succeeded, False otherwise
    """
    from cdse_download.models.types import CDSEProduct
    from datetime import datetime

    try:
        # Create a minimal CDSEProduct object for the download
        product = CDSEProduct(
            id=product_id,
            collection="",
            title=product_title or f"Product {product_id}",
            description="",
            geometry={},
            properties={},
            assets={},
            download_url=download_url,
            file_size=file_size,  # Use actual file size for progress bar
            checksum=None,
            processing_level="",
            platform="",
            instrument="",
            product_type="",
            sensing_time=datetime.now(),
        )

        # Try to download directly first
        result = download_manager.download_product(
            product=product,
            destination=output_file,
            show_progress=True,  # Always show progress
        )

        return result is not None

    except Exception as e:
        logger.error(f"Download failed for {product_id} using {api_hint} API: {e}")
        return False


def download_single_product_sync(
    product_id: str,
    output_dir: Path,
    progress_reporter: ProgressReporter,
) -> bool:
    """Download a single product by ID (synchronous).

    Automatically detects product ID type (OData UUID vs STAC item ID)
    and uses the appropriate backend to retrieve and download the product.

    Args:
        product_id: Product identifier (OData UUID or STAC item ID)
        output_dir: Output directory
        progress_reporter: Progress reporter instance

    Returns:
        True if download succeeded, False otherwise
    """
    try:
        # Initialize authentication
        auth = CDSEAuth()
        auth.authenticate_sync()

        # Detect product ID type
        id_type = detect_product_id_type(product_id)
        logger.debug(f"Detected product ID type: {id_type} for {product_id}")

        product = None

        if id_type == "odata":
            # For OData UUIDs, use direct OData client approach
            logger.debug(f"Using OData client to fetch product: {product_id}")
            client = CDSEODataClient(auth=auth)
            # Note: CDSEODataClient.get_product is async - we'll need to handle this
            try:
                product = asyncio.run(client.get_product(product_id))
            except Exception as e:
                logger.error(f"OData client failed: {e}")
                raise CDSEError(f"Failed to retrieve product {product_id} via OData")
        else:
            # For STAC item IDs, try OData first (some STAC IDs might also work with OData)
            logger.debug(f"Attempting OData client first for STAC-like ID: {product_id}")
            try:
                client = CDSEODataClient(auth=auth)
                product = asyncio.run(client.get_product(product_id))
                logger.debug(f"Successfully found product {product_id} via OData")
            except CDSEError as odata_error:
                logger.debug(f"OData lookup failed for {product_id}: {odata_error}")
                logger.debug("Falling back to search-based approach for STAC item ID")

                # Import search functions
                from cdse_download.commands.search import perform_search_sync

                # Try to find the product via search across common collections
                # This is a fallback for STAC items that can't be retrieved directly
                common_collections = [
                    "SENTINEL-1", "SENTINEL-2", "SENTINEL-3", "SENTINEL-5P", "SENTINEL-6",
                    "LANDSAT-5", "LANDSAT-7", "LANDSAT-8", "LANDSAT-9",
                    "CCM", "CLMS", "COP-DEM", "S2GLC", "GLOBAL-MOSAICS"
                ]

                found_product = None
                for collection in common_collections:
                    try:
                        logger.debug(f"Searching in collection {collection} for product {product_id}")
                        # Search with the product ID as a filter
                        # We use a very permissive search and filter by ID afterwards
                        products, _ = perform_search_sync(
                            collection=collection,
                            limit=1000,  # Search broadly
                            api="auto"
                        )

                        # Filter by exact product ID match
                        matching_products = [p for p in products if p.id == product_id]
                        if matching_products:
                            found_product = matching_products[0]
                            logger.debug(f"Found product {product_id} in collection {collection}")
                            break

                    except Exception as search_error:
                        logger.debug(f"Search failed in collection {collection}: {search_error}")
                        continue

                if found_product:
                    product = found_product
                else:
                    raise CDSEError(f"Product {product_id} not found in any collection")

        if not product:
            raise CDSEError(f"Failed to retrieve product {product_id}")

        # Check if product is online
        online = getattr(product, "online", True)
        if not online:
            click.echo(f"Error: Product {product_id} is not online")
            return False

        # Display product information
        click.echo(f"Downloading: {product.title}")
        if hasattr(product, "file_size") and product.file_size:
            size_gb = product.file_size / (1024**3)
            click.echo(f"Size: {size_gb:.2f} GB")

        # Initialize synchronous download manager
        download_manager = SyncDownloadManager(auth=auth)

        # Download product
        result_path = download_manager.download_product(
            product,
            destination=output_dir / f"{product_id}.zip",
            progress_callback=progress_reporter.report_single_progress,
            show_progress=True,  # Always show progress
        )

        # Validate and rename file if needed
        final_path = validate_and_rename_file(result_path)
        click.echo(f"Downloaded: {final_path}")
        return True

    except CDSEError as e:
        logger.error(f"Download failed for {product_id}: {e}")
        click.echo(f"Error downloading {product_id}: {e}", err=True)
        return False
    except Exception as e:
        logger.error(f"Unexpected error downloading {product_id}: {e}")
        click.echo(f"Unexpected error downloading {product_id}: {e}", err=True)
        return False


def download_multiple_products_sync(
    product_ids: list[str],
    output_dir: Path,
    progress_reporter: ProgressReporter,
) -> tuple[int, int]:
    """Download multiple products serially (synchronous).

    Args:
        product_ids: List of product identifiers
        output_dir: Output directory
        progress_reporter: Progress reporter instance

    Returns:
        Tuple of (successful_downloads, failed_downloads)
    """
    successful = 0
    failed = 0

    for i, product_id in enumerate(product_ids, 1):
        click.echo(f"[{i}/{len(product_ids)}] Processing {product_id}")

        success = download_single_product_sync(
            product_id, output_dir, progress_reporter
        )

        if success:
            successful += 1
        else:
            failed += 1

        # Show batch progress
        percent = (i / len(product_ids)) * 100
        click.echo(f"Batch progress: {i}/{len(product_ids)} products ({percent:.1f}%)")

    return successful, failed


def search_and_download_sync(
    collection: str,
    bbox: str | None,
    start_date: str | None,
    end_date: str | None,
    limit: int | None,
    output_dir: Path,
    progress_reporter: ProgressReporter,
) -> tuple[int, int]:
    """Search for products and download them (synchronous).

    Args:
        collection: Collection ID to search
        bbox: Bounding box string (optional)
        start_date: Start date string (optional)
        end_date: End date string (optional)
        limit: Maximum number of products to download
        output_dir: Output directory
        progress_reporter: Progress reporter instance

    Returns:
        Tuple of (successful_downloads, failed_downloads)
    """
    # Import search utilities
    from cdse_download.commands.search import (
        parse_bbox,
        parse_date,
        perform_search_sync,
    )

    try:
        # Parse search parameters
        parsed_bbox = None
        if bbox:
            parsed_bbox = parse_bbox(bbox)

        parsed_start = None
        parsed_end = None
        if start_date:
            parsed_start = parse_date(start_date)
        if end_date:
            parsed_end = parse_date(end_date)

        # Perform search
        click.echo(f"Searching {collection} collection...")
        products, api_used = perform_search_sync(
            collection=collection,
            bbox=parsed_bbox,
            start_date=parsed_start,
            end_date=parsed_end,
            limit=limit,
        )

        if not products:
            click.echo("No products found matching search criteria")
            return 0, 0

        click.echo(f"Found {len(products)} products, starting downloads...")

        # Extract product IDs and download
        product_ids = [product.id for product in products]
        return download_multiple_products_sync(
            product_ids, output_dir, progress_reporter
        )

    except Exception as e:
        logger.error(f"Search and download failed: {e}")
        click.echo(f"Search and download failed: {e}", err=True)
        return 0, 1


@click.group(name="download")
@click.pass_context
def download_cli(ctx: click.Context) -> None:
    """Download CDSE data products.

    The download command provides various ways to download satellite data
    products from the Copernicus Data Space Ecosystem, including single
    product downloads, batch downloads, and direct downloads from search results.

    Examples:
        cdse download product 2b0c2e88-bfbe-466e-a4fc-bb6f7b31749c
        cdse download batch --from-file product_ids.txt
        cdse download search SENTINEL-2 --bbox "10.4,59.7,11.1,60.1" --limit 5
    """


@download_cli.command("product")
@click.argument("product_ids", nargs=-1, required=True)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default="./downloads",
    help="Output directory for downloaded files",
)
@click.pass_context
def download_product(
    ctx: click.Context,
    product_ids: tuple[str, ...],
    output_dir: Path,
) -> None:
    """Download specific products by ID.

    PRODUCT_IDS are one or more product identifiers to download.
    You can provide multiple product IDs separated by spaces.

    Examples:
        cdse download product 2b0c2e88-bfbe-466e-a4fc-bb6f7b31749c
        cdse download product id1 id2 id3 --output-dir ./my-downloads
    """
    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize progress reporter
        progress_reporter = ProgressReporter()

        click.echo(f"Starting download of {len(product_ids)} product(s)")
        click.echo(f"Output directory: {output_dir}")

        # Download products
        successful, failed = download_multiple_products_sync(
            list(product_ids), output_dir, progress_reporter
        )

        # Summary
        click.echo("\nDownload completed:")
        click.echo(f"  Successful: {successful}")
        click.echo(f"  Failed: {failed}")

        if failed > 0:
            sys.exit(1)

    except CDSEAuthenticationError as e:
        logger.error(f"Authentication failed: {e}")
        click.echo(f"Authentication failed: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nDownload interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Download failed: {e}")
        click.echo(f"Download failed: {e}", err=True)
        sys.exit(1)


@download_cli.command("batch")
@click.option(
    "--from-file",
    "-f",
    "input_file",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="File containing product IDs (one per line)",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default="./downloads",
    help="Output directory for downloaded files",
)
@click.pass_context
def download_batch(
    ctx: click.Context,
    input_file: Path,
    output_dir: Path,
) -> None:
    """Batch download from file containing product IDs.

    The input file should contain one product ID per line.
    Lines starting with # are treated as comments and ignored.
    Empty lines are also ignored.

    Example file format:
        # Sentinel-2 products over Oslo
        2b0c2e88-bfbe-466e-a4fc-bb6f7b31749c
        5e8a9b2c-12d3-4ef5-ab67-890123456789
        # Another comment
        1a2b3c4d-5e6f-7890-abcd-ef1234567890

    Examples:
        cdse download batch --from-file product_ids.txt
        cdse download batch -f products.txt --output-dir ./batch-downloads
    """
    try:
        # Load product IDs from file
        product_ids = load_product_ids_from_file(input_file)

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize progress reporter
        progress_reporter = ProgressReporter()

        click.echo(f"Loaded {len(product_ids)} product IDs from {input_file}")
        click.echo(f"Output directory: {output_dir}")

        # Download products
        successful, failed = download_multiple_products_sync(
            product_ids, output_dir, progress_reporter
        )

        # Summary
        click.echo("\nBatch download completed:")
        click.echo(f"  Successful: {successful}")
        click.echo(f"  Failed: {failed}")

        if failed > 0:
            sys.exit(1)

    except click.ClickException:
        # Re-raise click exceptions (they'll be handled by click)
        raise
    except CDSEAuthenticationError as e:
        logger.error(f"Authentication failed: {e}")
        click.echo(f"Authentication failed: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nBatch download interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Batch download failed: {e}")
        click.echo(f"Batch download failed: {e}", err=True)
        sys.exit(1)


@download_cli.command("search")
@click.argument("collection_id", type=str)
@click.option(
    "--bbox",
    "-b",
    type=str,
    help="Spatial bounding box as 'west,south,east,north'",
)
@click.option(
    "--start-date",
    "-s",
    type=str,
    help="Start date for temporal filtering (YYYY-MM-DD)",
)
@click.option(
    "--end-date",
    "-e",
    type=str,
    help="End date for temporal filtering (YYYY-MM-DD)",
)
@click.option(
    "--limit",
    "-n",
    type=int,
    default=10,
    help="Maximum number of products to download",
)
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default="./downloads",
    help="Output directory for downloaded files",
)
@click.pass_context
def download_search(
    ctx: click.Context,
    collection_id: str,
    bbox: str | None,
    start_date: str | None,
    end_date: str | None,
    limit: int,
    output_dir: Path,
) -> None:
    """Download products directly from search results.

    COLLECTION_ID is the identifier for the data collection to search.
    This command will search for products matching the criteria and
    download them automatically.

    Common collection IDs include:
    - SENTINEL-1, SENTINEL-2, SENTINEL-3, SENTINEL-5P
    - LANDSAT-5, LANDSAT-7, LANDSAT-8, LANDSAT-9
    - CLMS, COP-DEM, S2GLC

    Examples:
        # Download 5 Sentinel-2 products over Oslo
        cdse download search SENTINEL-2 \\
            --bbox "10.4,59.7,11.1,60.1" \\
            --start-date 2024-07-01 \\
            --end-date 2024-07-31 \\
            --limit 5

        # Download latest 3 Landsat-8 products globally
        cdse download search LANDSAT-8 --limit 3
    """
    try:
        # Validate arguments
        if start_date and not end_date:
            raise click.UsageError("End date is required when start date is provided")
        if end_date and not start_date:
            raise click.UsageError("Start date is required when end date is provided")

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize progress reporter
        progress_reporter = ProgressReporter()

        click.echo(f"Searching and downloading from {collection_id} collection")
        if bbox:
            click.echo(f"Spatial filter: {bbox}")
        if start_date and end_date:
            click.echo(f"Temporal filter: {start_date} to {end_date}")
        click.echo(f"Limit: {limit} products")
        click.echo(f"Output directory: {output_dir}")

        # Search and download
        successful, failed = search_and_download_sync(
            collection_id,
            bbox,
            start_date,
            end_date,
            limit,
            output_dir,
            progress_reporter,
        )

        # Summary
        click.echo("\nSearch and download completed:")
        click.echo(f"  Successful: {successful}")
        click.echo(f"  Failed: {failed}")

        if failed > 0:
            sys.exit(1)

    except click.UsageError:
        # Re-raise usage errors (they'll be handled by click)
        raise
    except CDSEAuthenticationError as e:
        logger.error(f"Authentication failed: {e}")
        click.echo(f"Authentication failed: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nSearch and download interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Search and download failed: {e}")
        click.echo(f"Search and download failed: {e}", err=True)
        sys.exit(1)


def download_from_gpkg_sync(
    geopackage_file: Path,
    output_dir: Path,
    layer: str | None,
    max_workers: int,
    retry_attempts: int,
    show_progress: bool,
    auth: CDSEAuth,
) -> tuple[int, int]:
    """Download products from a GeoPackage file synchronously.

    Returns:
        Tuple of (successful_downloads, failed_downloads)
    """
    import geopandas as gpd
    from tqdm import tqdm

    # Validate output directory
    output_path = Path(output_dir)
    if not output_path.exists():
        output_path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Created output directory: {output_path}")

    # Read GeoPackage
    logger.debug(f"Reading GeoPackage: {geopackage_file}")
    if layer:
        gdf = gpd.read_file(geopackage_file, layer=layer)
        logger.debug(f"Using layer: {layer}")
    else:
        gdf = gpd.read_file(geopackage_file)
        logger.debug("Using default layer from GeoPackage")

    if gdf.empty:
        raise ValueError("GeoPackage contains no products to download")

    logger.debug(f"Found {len(gdf)} products in GeoPackage")

    # Validate required columns
    required_columns = ["product_id", "download_link"]
    missing_columns = [col for col in required_columns if col not in gdf.columns]
    if missing_columns:
        raise ValueError(f"GeoPackage missing required columns: {missing_columns}")

    # Check if API field is available
    has_api_info = "api" in gdf.columns
    if has_api_info:
        logger.debug("API information found in GeoPackage - will use correct API for downloads")
    else:
        logger.info("No API information in GeoPackage - will use auto detection for downloads")

    # Filter out products without download links
    valid_products = gdf[gdf["download_link"].notna() & (gdf["download_link"] != "")]
    if len(valid_products) < len(gdf):
        skipped = len(gdf) - len(valid_products)
        logger.warning(f"Skipping {skipped} products without valid download links")

    if valid_products.empty:
        raise ValueError("No products with valid download links found")

    # Initialize synchronous download manager
    download_manager = SyncDownloadManager(auth=auth)

    # Always create progress bar for overall progress
    progress_bar = tqdm(
        total=len(valid_products),
        desc="Downloads",
        unit="product",
        leave=False
    )

    # Track download results
    successful = 0
    failed = 0

    # Download each product
    for idx, row in valid_products.iterrows():
        product_id = row["product_id"]
        download_url = row["download_link"]
        api_used = row.get("api", "auto") if has_api_info else "auto"

        try:
            # Determine filename from product metadata or download_url
            # Try to get the actual filename from product title if available
            product_title = row.get("title", "") or row.get("product_title", "")

            if product_title:
                # Use the product title as filename
                filename = product_title
                if not Path(filename).suffix:
                    # Always default to .zip - python-magic will correct it later if needed
                    filename += ".zip"
            elif "/" in download_url:
                # For OData URLs ending in /$value, use product_id as filename
                url_filename = Path(download_url).name
                if url_filename == "$value":
                    filename = f"{product_id}.zip"
                else:
                    filename = url_filename
            else:
                filename = f"{product_id}.zip"

            output_file = output_path / filename

            # Check if file already exists
            if output_file.exists():
                logger.info(f"File already exists, skipping: {output_file}")
                progress_bar.update(1)
                continue

            # Download the product using the API information
            logger.debug(f"Downloading {product_id} (API: {api_used}) -> {output_file}")

            # Get file size from geopackage if available
            file_size = int(row.get("file_size", 0)) if "file_size" in row else 0

            # Use the appropriate download method based on the API
            success = download_single_product_by_api_sync(
                product_id=product_id,
                download_url=download_url,
                api_hint=api_used,
                output_file=output_file,
                auth=auth,
                download_manager=download_manager,
                file_size=file_size,
                product_title=product_title,
            )

            if success:
                successful += 1
                # Validate and rename file if needed
                final_file = validate_and_rename_file(output_file)
                logger.debug(f"Successfully downloaded: {final_file}")
            else:
                failed += 1
                logger.error(f"Failed to download: {product_id}")

        except KeyboardInterrupt:
            # Clean up partial file on interrupt
            if output_file.exists():
                file_size_expected = int(row.get("file_size", 0)) if "file_size" in row else 0
                if file_size_expected > 0:
                    actual_size = output_file.stat().st_size
                    if actual_size != file_size_expected:
                        logger.warning(f"Removing incomplete file after interrupt: {output_file}")
                        output_file.unlink()
            raise  # Re-raise to exit
        except Exception as e:
            failed += 1
            logger.error(f"Download failed for {product_id}: {e}")
            # Clean up partial file on error
            if output_file.exists():
                file_size_expected = int(row.get("file_size", 0)) if "file_size" in row else 0
                if file_size_expected > 0:
                    actual_size = output_file.stat().st_size
                    if actual_size != file_size_expected:
                        logger.warning(f"Removing incomplete file: {output_file}")
                        output_file.unlink()
        finally:
            progress_bar.update(1)

    progress_bar.close()
    return successful, failed


@download_cli.command("from-gpkg")
@click.argument("geopackage_file", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--output-dir",
    "-o",
    type=click.Path(path_type=Path),
    default=".",
    help="Output directory for downloaded files (default: current directory)",
)
@click.option(
    "--layer",
    "-l",
    type=str,
    help="Layer name in GeoPackage (uses first layer if not specified)",
)
@click.option(
    "--max-workers",
    "-w",
    type=int,
    default=4,
    help="Maximum number of concurrent downloads (default: 4)",
)
@click.option(
    "--retry-attempts",
    "-r",
    type=int,
    default=3,
    help="Number of retry attempts for failed downloads (default: 3)",
)
@click.pass_context
def download_from_gpkg(
    ctx: click.Context,
    geopackage_file: Path,
    output_dir: Path,
    layer: str | None,
    max_workers: int,
    retry_attempts: int,
) -> None:
    """Download products from a GeoPackage file created by search results.

    This command reads product information from a GeoPackage file (created by
    'cdse search collection --output-format geopackage') and downloads each
    product listed in the file. The API information from the GeoPackage is used
    to ensure downloads use the correct API backend.

    GEOPACKAGE_FILE is the path to the GeoPackage file containing product metadata.

    Examples:
        # Download all products from a search results GeoPackage
        cdse download from-gpkg search_results.gpkg

        # Download to specific directory
        cdse download from-gpkg results.gpkg --output-dir /data

        # Use specific layer and more workers
        cdse download from-gpkg results.gpkg --layer sentinel2_results --max-workers 8
    """
    try:
        # Get authentication from CLI context
        try:
            auth = get_auth_from_context(ctx)
        except CDSEAuthenticationError as e:
            click.echo(f"Authentication failed: {e}", err=True)
            sys.exit(1)
        except Exception as e:
            click.echo(f"Authentication error: {e}", err=True)
            sys.exit(1)

        click.echo(f"Starting download from GeoPackage: {geopackage_file}")

        # Run sync download
        successful, failed = download_from_gpkg_sync(
            geopackage_file=geopackage_file,
            output_dir=output_dir,
            layer=layer,
            max_workers=max_workers,
            retry_attempts=retry_attempts,
            show_progress=True,  # Always show progress
            auth=auth,
        )

        # Summary
        click.echo("\nBatch download completed:")
        click.echo(f"  Successful: {successful}")
        click.echo(f"  Failed: {failed}")
        click.echo(f"  Downloaded to: {output_dir}")

        if failed > 0:
            sys.exit(1)

    except ValueError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except FileNotFoundError as e:
        logger.error(f"GeoPackage file not found: {e}")
        click.echo(f"GeoPackage file not found: {e}", err=True)
        sys.exit(1)
    except CDSEAuthenticationError as e:
        logger.error(f"Authentication failed: {e}")
        click.echo(f"Authentication failed: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nDownload interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Batch download from GeoPackage failed: {e}")
        click.echo(f"Batch download from GeoPackage failed: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    download_cli()
