"""Search command-line interface for CDSE Download Tool.

This module provides CLI commands for searching CDSE data products
with spatial and temporal filtering, collection-specific filters,
and multiple output formats.
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import click
from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.core.odata import CDSEODataClient
from cdse_download.utils.cli_helpers import get_auth_from_context
from cdse_download.exceptions import CDSEAuthenticationError
from cdse_download.exceptions import CDSEError
from cdse_download.models.types import BoundingBox
from cdse_download.models.types import CDSEProduct
from cdse_download.models.types import TemporalExtent
from cdse_download.utils.geopackage import save_search_results_to_geopackage
from cdse_download.utils.search import search_by_area_and_time
from cdse_download.utils.search import search_by_area_and_time_odata
from cdse_download.utils.search import get_last_estimated_count
from cdse_download.collections.translator import get_translator


def parse_bbox(bbox_str: str) -> BoundingBox:
    """Parse bounding box string into BoundingBox object.

    Supports formats:
    - "west,south,east,north" (comma-separated)
    - "west south east north" (space-separated)

    Args:
        bbox_str: Bounding box string

    Returns:
        BoundingBox object

    Raises:
        ValueError: If bbox format is invalid
    """
    # Try comma-separated first, then space-separated
    if "," in bbox_str:
        parts = bbox_str.split(",")
    else:
        parts = bbox_str.split()

    if len(parts) != 4:
        raise ValueError(
            f"Bounding box must have 4 coordinates (west,south,east,north), got {len(parts)}"
        )

    try:
        west, south, east, north = map(float, parts)
        return BoundingBox(west=west, south=south, east=east, north=north)
    except ValueError as e:
        raise ValueError(f"Invalid bounding box coordinates: {e}") from e


def parse_date(date_str: str) -> datetime:
    """Parse date string into datetime object.

    Supports formats:
    - YYYY-MM-DD
    - YYYY-MM-DDTHH:MM:SS
    - YYYY-MM-DD HH:MM:SS

    Args:
        date_str: Date string

    Returns:
        datetime object

    Raises:
        ValueError: If date format is invalid
    """
    # Common date formats to try
    formats = [
        "%Y-%m-%d",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%fZ",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue

    raise ValueError(f"Unable to parse date: {date_str}")


def parse_cloud_cover(cloud_str: str) -> tuple[float, float]:
    """Parse cloud cover string into min/max range.

    Supports formats:
    - "max" (0 to max)
    - "min,max" or "min-max" (min to max range)

    Args:
        cloud_str: Cloud cover string

    Returns:
        Tuple of (min, max) cloud cover percentages

    Raises:
        ValueError: If cloud cover format is invalid
    """
    if "," in cloud_str:
        parts = cloud_str.split(",")
    elif "-" in cloud_str:
        parts = cloud_str.split("-")
    else:
        # Single value means 0 to max
        try:
            max_val = float(cloud_str)
            return (0.0, max_val)
        except ValueError as e:
            raise ValueError(f"Invalid cloud cover value: {e}") from e

    if len(parts) != 2:
        raise ValueError(
            f"Cloud cover range must have 2 values (min,max), got {len(parts)}"
        )

    try:
        min_val, max_val = map(float, parts)
        if min_val > max_val:
            raise ValueError("Minimum cloud cover cannot be greater than maximum")
        return (min_val, max_val)
    except ValueError as e:
        raise ValueError(f"Invalid cloud cover range: {e}") from e


def format_table_output(
    products: list[CDSEProduct], show_details: bool = False
) -> None:
    """Format products as a table for console output.

    Args:
        products: List of products to display
        show_details: Show additional product details
    """
    if not products:
        click.echo("No products found.")
        return

    # Calculate column widths
    max_title_len = max(len(p.title or "N/A") for p in products)
    max_title_len = min(max_title_len, 60)  # Cap at 60 characters

    # Header
    click.echo()
    click.echo("=" * 100)
    click.echo(f"Found {len(products)} products")
    click.echo("=" * 100)

    if show_details:
        # Detailed format
        for i, product in enumerate(products, 1):
            click.echo(f"\n[{i}] {product.title or 'N/A'}")
            click.echo(f"    ID: {product.id}")
            click.echo(f"    Platform: {product.platform or 'N/A'}")
            click.echo(f"    Product Type: {product.product_type or 'N/A'}")
            click.echo(
                f"    Processing Level: {getattr(product, 'processing_level', 'N/A')}"
            )
            click.echo(f"    Sensing Time: {product.sensing_time or 'N/A'}")

            if (
                hasattr(product, "cloud_coverage")
                and product.cloud_coverage is not None
            ):
                click.echo(f"    Cloud Coverage: {product.cloud_coverage}%")

            if product.file_size:
                size_gb = product.file_size / (1024**3)
                click.echo(f"    File Size: {size_gb:.2f} GB")

            click.echo(f"    Online: {getattr(product, 'online', 'N/A')}")

            if product.download_url:
                url_display = (
                    product.download_url[:80] + "..."
                    if len(product.download_url) > 80
                    else product.download_url
                )
                click.echo(f"    Download URL: {url_display}")

            if i < len(products):
                click.echo("-" * 60)
    else:
        # Compact table format
        click.echo(
            f"{'#':>3} {'Title':<{max_title_len}} {'Platform':<12} {'Type':<10} {'Sensing Time':<20} {'Size (GB)':<10}"
        )
        click.echo("-" * 100)

        for i, product in enumerate(products, 1):
            title = product.title or "N/A"
            if len(title) > max_title_len:
                title = title[: max_title_len - 3] + "..."

            platform = (product.platform or "N/A")[:11]
            product_type = (product.product_type or "N/A")[:9]
            sensing_time = str(product.sensing_time or "N/A")[:19]

            size_gb = ""
            if product.file_size:
                size_gb = f"{product.file_size / (1024**3):.2f}"

            click.echo(
                f"{i:>3} {title:<{max_title_len}} {platform:<12} {product_type:<10} {sensing_time:<20} {size_gb:<10}"
            )

    click.echo("=" * 100)


def format_json_output(products: list[CDSEProduct], indent: int = 2) -> str:
    """Format products as JSON string.

    Args:
        products: List of products to format
        indent: JSON indentation level

    Returns:
        JSON string representation
    """
    # Convert products to dictionaries
    products_dict = []
    for product in products:
        product_dict = {
            "id": product.id,
            "title": product.title,
            "platform": product.platform,
            "product_type": product.product_type,
            "sensing_time": product.sensing_time.isoformat()
            if product.sensing_time
            else None,
            "file_size": product.file_size,
            "download_url": product.download_url,
            "online": getattr(product, "online", None),
        }

        # Add optional attributes if present
        for attr in ["processing_level", "cloud_coverage", "geometry"]:
            if hasattr(product, attr):
                value = getattr(product, attr)
                if value is not None:
                    product_dict[attr] = value

        products_dict.append(product_dict)

    return json.dumps(
        {"total_count": len(products), "products": products_dict}, indent=indent
    )


def detect_output_format_from_file(output_file: Path | None) -> str | None:
    """Detect output format based on file extension.

    Args:
        output_file: Path to output file

    Returns:
        Detected format ('json', 'geopackage') or None if not detectable

    Raises:
        ValueError: If file extension is not supported
    """
    if not output_file:
        return None

    extension = output_file.suffix.lower()

    if extension == '.json':
        return 'json'
    elif extension in ['.gpkg', '.geopackage']:
        return 'geopackage'
    else:
        supported_extensions = ['.json', '.gpkg', '.geopackage']
        raise ValueError(
            f"Unsupported file extension '{extension}'. "
            f"Supported extensions: {', '.join(supported_extensions)}"
        )


def perform_search_sync(
    collection: str,
    bbox: BoundingBox | None = None,
    geometry_file: Path | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    product_types: list[str] | None = None,
    processing_levels: list[str] | None = None,
    platforms: list[str] | None = None,
    instruments: list[str] | None = None,
    cloud_cover: tuple[float, float] | None = None,
    limit: int | None = None,
    demo_mode: bool = False,
    api: str = "auto",
    ctx: click.Context | None = None,
    **kwargs: Any,
) -> tuple[list[CDSEProduct], str]:
    """Perform the actual search operation synchronously.

    Args:
        collection: Collection ID to search
        bbox: Spatial bounding box filter
        geometry_file: Path to geometry file (takes precedence over bbox)
        start_date: Start date for temporal filter
        end_date: End date for temporal filter
        product_types: List of product types
        processing_levels: List of processing levels
        platforms: List of platforms
        instruments: List of instruments
        cloud_cover: Cloud cover range (min, max)
        limit: Maximum number of results
        demo_mode: Use demo mode (no authentication)
        api: API backend to use ('stac', 'odata', or 'auto')
        ctx: Click context for accessing CLI credentials
        **kwargs: Additional search parameters

    Returns:
        Tuple of (list of found products, API used)

    Raises:
        CDSEError: If search fails
    """
    # Translate collection ID to proper CDSE collection ID
    translator = get_translator()
    try:
        translated_collection = translator.translate(collection)
        if translated_collection != collection:
            logger.debug(f"Translated collection '{collection}' to '{translated_collection}'")
            collection = translated_collection
    except ValueError as e:
        logger.warning(f"Collection translation failed: {e}, using original: {collection}")

    # Initialize authentication
    auth = None
    if not demo_mode:
        try:
            # Use CLI context to get auth with CLI credentials if available
            if ctx:
                auth = get_auth_from_context(ctx)
            else:
                auth = CDSEAuth()
            # Try to authenticate synchronously if possible
            logger.info("Authentication initialized")
        except CDSEAuthenticationError:
            logger.warning("Authentication failed, proceeding without authentication")
            auth = None

    # Determine spatial filter
    search_bbox = bbox
    if geometry_file and geometry_file.exists():
        search_bbox = BoundingBox.from_geopackage(str(geometry_file))
        logger.info(f"Using spatial filter from geometry file: {search_bbox}")

    # Determine temporal filter
    temporal_extent = None
    if start_date and end_date:
        temporal_extent = TemporalExtent(start=start_date, end=end_date)

    # Perform search based on API selection
    logger.info(f"Searching collection: {collection} using {api} API")
    if search_bbox:
        logger.info(f"Spatial filter: {search_bbox}")
    if temporal_extent:
        logger.info(
            f"Temporal filter: {temporal_extent.start} to {temporal_extent.end}"
        )

    # Define common search parameters
    search_params = {
        "collection_id": collection,
        "bbox": search_bbox,
        "start_date": start_date,
        "end_date": end_date,
        "temporal_extent": temporal_extent,
        "product_types": product_types,
        "processing_levels": processing_levels,
        "platforms": platforms,
        "instruments": instruments,
        "cloud_cover": cloud_cover,
        "limit": limit,
        "auth": auth,
        **kwargs,
    }

    if api == "stac":
        # Use STAC API only
        logger.info("Using STAC API for search")
        return search_by_area_and_time(**search_params), "stac"

    elif api == "odata":
        # Use OData API only
        logger.info("Using OData API for search")
        return search_by_area_and_time_odata(**search_params), "odata"
    
    elif api == "auto":
        # Try OData first, fallback to STAC if no results
        logger.info("Using auto mode: trying OData first, fallback to STAC")
        try:
            products = search_by_area_and_time_odata(**search_params)
            if products:
                logger.info(f"OData API returned {len(products)} products")
                return products, "odata"
            else:
                logger.info("No results from OData API, trying STAC API")
                products = search_by_area_and_time(**search_params)
                logger.info(f"STAC API returned {len(products)} products")
                return products, "stac"
        except ValueError as e:
            # ValueError indicates validation issues (invalid platforms, etc.) - don't fallback
            raise e
        except Exception as e:
            logger.warning(f"OData API failed: {e}, trying STAC API")
            products = search_by_area_and_time(**search_params)
            logger.info(f"STAC API returned {len(products)} products")
            return products, "stac"
    
    else:
        raise ValueError(f"Invalid API selection: {api}. Must be 'stac', 'odata', or 'auto'")


@click.group(name="search")
@click.pass_context
def search_cli(ctx: click.Context) -> None:
    """Search for CDSE data products with spatial and temporal filters.

    The search command allows you to find satellite data products from various
    collections including Sentinel missions, Landsat, and thematic products.

    Examples:
        cdse search collection SENTINEL-2 --bbox "10.4,59.7,11.1,60.1"
        cdse search collection LANDSAT-8 --start-date 2024-07-01 --end-date 2024-07-31
        cdse search collection SENTINEL-1 --geometry-file oslo.gpkg --cloud-cover 20
    """


@search_cli.command("collection")
@click.argument("collection_id", type=str)
@click.option(
    "--bbox",
    "-b",
    type=str,
    help="Spatial bounding box as 'west,south,east,north' or 'west south east north'",
)
@click.option(
    "--geometry-file",
    "-g",
    type=click.Path(exists=True, path_type=Path),
    help="Path to geometry file (GeoPackage, Shapefile, etc.) for spatial filtering",
)
@click.option(
    "--start-date",
    "-s",
    type=str,
    help="Start date for temporal filtering (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)",
)
@click.option(
    "--end-date",
    "-e",
    type=str,
    help="End date for temporal filtering (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)",
)
@click.option(
    "--product-type",
    "-p",
    multiple=True,
    help="Product types to include (can be used multiple times)",
)
@click.option(
    "--processing-level",
    "-l",
    multiple=True,
    help="Processing levels to include (can be used multiple times)",
)
@click.option(
    "--platform",
    multiple=True,
    help="Platforms to include (can be used multiple times)",
)
@click.option(
    "--instrument",
    multiple=True,
    help="Instruments to include (can be used multiple times)",
)
@click.option(
    "--cloud-cover",
    "-c",
    type=str,
    help="Cloud cover filter as 'max' or 'min,max' percentage",
)
@click.option(
    "--limit",
    "-n",
    type=int,
    help="Maximum number of products to return",
)
@click.option(
    "--api",
    type=click.Choice(["stac", "odata", "auto"], case_sensitive=False),
    default="auto",
    help="API backend to use: 'stac' (STAC API only), 'odata' (OData only), 'auto' (try OData, fallback to STAC)",
)
@click.option(
    "--output-format",
    "-f",
    type=click.Choice(["table", "json", "geopackage"], case_sensitive=False),
    help="Output format for results (auto-detected from file extension if not specified)",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(path_type=Path),
    help="Output file path (required for geopackage format)",
)
@click.option(
    "--details",
    is_flag=True,
    help="Show detailed product information in table format",
)
@click.option(
    "--demo",
    is_flag=True,
    help="Demo mode - search without authentication (limited results)",
)
@click.option(
    "--page-size",
    type=int,
    default=50,
    help="Number of results per page for pagination",
)
@click.pass_context
def search_collection(
    ctx: click.Context,
    collection_id: str,
    bbox: str | None,
    geometry_file: Path | None,
    start_date: str | None,
    end_date: str | None,
    product_type: tuple[str, ...],
    processing_level: tuple[str, ...],
    platform: tuple[str, ...],
    instrument: tuple[str, ...],
    cloud_cover: str | None,
    limit: int | None,
    api: str,
    output_format: str | None,
    output_file: Path | None,
    details: bool,
    demo: bool,
    page_size: int,
) -> None:
    """Search for products in a specific collection.

    COLLECTION_ID is the identifier for the data collection to search.
    Common collection IDs include:
    - SENTINEL-1, SENTINEL-2, SENTINEL-3, SENTINEL-5P
    - LANDSAT-5, LANDSAT-7, LANDSAT-8, LANDSAT-9
    - CLMS, COP-DEM, S2GLC

    Examples:
        # Search Sentinel-2 data over Oslo with cloud cover < 20%
        cdse search collection SENTINEL-2 \\
            --bbox "10.4,59.7,11.1,60.1" \\
            --start-date 2024-07-01 \\
            --end-date 2024-07-31 \\
            --cloud-cover 20

        # Search Landsat-8 data using geometry file
        cdse search collection LANDSAT-8 \\
            --geometry-file oslo.gpkg \\
            --product-type L2SP \\
            --limit 10

        # Save results to GeoPackage
        cdse search collection SENTINEL-1 \\
            --bbox "10,59,11,60" \\
            --output-format geopackage \\
            --output-file results.gpkg
    """
    try:
        # Auto-detect output format from file extension if not specified
        if output_format is None and output_file:
            try:
                output_format = detect_output_format_from_file(output_file)
                logger.info(f"Auto-detected output format: {output_format}")
            except ValueError as e:
                raise click.UsageError(str(e))
        elif output_format is None:
            # Default to table if no format specified and no output file
            output_format = "table"

        # Validate arguments
        if output_format == "geopackage" and not output_file:
            raise click.UsageError(
                "Output file is required when using geopackage format"
            )

        # Handle default dates: use current date for missing end_date, 1970-01-01 for missing start_date
        if start_date and not end_date:
            end_date = datetime.now().strftime("%Y-%m-%d")
            logger.info(f"No end date provided, using current date: {end_date}")

        if end_date and not start_date:
            start_date = "1970-01-01"
            logger.info(f"No start date provided, using default: {start_date}")

        # Parse arguments
        parsed_bbox = None
        if bbox:
            parsed_bbox = parse_bbox(bbox)

        parsed_start = None
        parsed_end = None
        if start_date:
            parsed_start = parse_date(start_date)
        if end_date:
            parsed_end = parse_date(end_date)

        parsed_cloud_cover = None
        if cloud_cover:
            parsed_cloud_cover = parse_cloud_cover(cloud_cover)

        # Convert tuples to lists
        product_types = list(product_type) if product_type else None
        processing_levels = list(processing_level) if processing_level else None
        platforms = list(platform) if platform else None
        instruments = list(instrument) if instrument else None

        # Perform search
        click.echo(f"Searching {collection_id} collection...")
        if demo:
            click.echo("Running in demo mode (no authentication)")

        # Use synchronous search - the utils.search module handles async internally
        products, actual_api = perform_search_sync(
            collection=collection_id,
            bbox=parsed_bbox,
            geometry_file=geometry_file,
            start_date=parsed_start,
            end_date=parsed_end,
            product_types=product_types,
            processing_levels=processing_levels,
            platforms=platforms,
            instruments=instruments,
            cloud_cover=parsed_cloud_cover,
            limit=limit,
            demo_mode=demo,
            api=api,
            ctx=ctx,
        )

        # Output results
        if not products:
            click.echo("No products found matching the search criteria.")
            return

        # Check if results were limited and warn user
        estimated_total = get_last_estimated_count()
        is_limited = limit and estimated_total and len(products) < estimated_total
        
        if is_limited:
            click.echo("\n" + "="*80)
            click.echo(f"⚠️  WARNING: RESULTS LIMITED TO {len(products)} OF ~{estimated_total} TOTAL AVAILABLE")
            click.echo(f"⚠️  You are seeing only a subset of available products!")
            click.echo(f"⚠️  Remove --limit or increase it to see more results.")
            click.echo("="*80 + "\n")

        if output_format == "table":
            format_table_output(products, show_details=details)

        elif output_format == "json":
            json_output = format_json_output(products)
            if output_file:
                output_file.write_text(json_output)
                click.echo(f"Results saved to {output_file}")
            else:
                click.echo(json_output)

        elif output_format == "geopackage":
            if not output_file:
                raise click.UsageError("Output file is required for geopackage format")

            saved_path = save_search_results_to_geopackage(
                products=products,
                output_path=output_file,
                layer_name=f"{collection_id.lower().replace('-', '_')}_results",
                api_source=actual_api,
            )
            click.echo(f"Results saved to {saved_path}")

        # Summary
        click.echo(f"\nSearch completed: {len(products)} products found")
        
        # Enhanced warning for limited results
        if is_limited:
            click.echo("\n" + "="*80)
            click.echo(f"⚠️  WARNING: YOU SAW ONLY {len(products)} OF ~{estimated_total} AVAILABLE PRODUCTS")
            click.echo(f"⚠️  This search was LIMITED. To see all results:")
            click.echo(f"⚠️  Run the same command without --limit {limit}")
            click.echo("="*80)
        elif limit and len(products) >= limit:
            # Keep original message for when we don't have count estimate
            click.echo(f"Results limited to {limit} products (use --limit to adjust)")

    except (ValueError, CDSEError) as e:
        logger.error(f"Search failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nSearch interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@search_cli.command("list-collections")
@click.pass_context
def list_collections(ctx: click.Context) -> None:
    """List available collection IDs and their descriptions.

    This command shows all supported collection identifiers that can be
    used with the search command, along with brief descriptions.
    """
    collections = {
        "Sentinel Missions": {
            "SENTINEL-1": "SAR C-band radar imagery",
            "SENTINEL-2": "Multispectral optical imagery (10-60m resolution)",
            "SENTINEL-3": "Ocean and land monitoring (OLCI/SLSTR)",
            "SENTINEL-5P": "Atmospheric monitoring (TROPOMI)",
        },
        "Landsat Missions": {
            "LANDSAT-5": "Landsat-5 TM imagery (1984-2013)",
            "LANDSAT-7": "Landsat-7 ETM+ imagery (1999-present)",
            "LANDSAT-8": "Landsat-8 OLI/TIRS imagery (2013-present)",
            "LANDSAT-9": "Landsat-9 OLI/TIRS imagery (2021-present)",
        },
        "Thematic Products": {
            "CLMS": "Copernicus Land Monitoring Service",
            "COP-DEM": "Copernicus Digital Elevation Model",
            "S2GLC": "Sentinel-2 Global Land Cover",
        },
    }

    click.echo("\nAvailable Collections:")
    click.echo("=" * 60)

    for category, items in collections.items():
        click.echo(f"\n{category}:")
        click.echo("-" * len(category))
        for collection_id, description in items.items():
            click.echo(f"  {collection_id:<15} - {description}")

    click.echo("\n" + "=" * 60)
    click.echo("Usage: cdse search collection <COLLECTION_ID> [options]")
    click.echo("Example: cdse search collection SENTINEL-2 --bbox '10,59,11,60'")


if __name__ == "__main__":
    search_cli()
