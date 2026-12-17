"""Collections command-line interface for CDSE Download Tool.

This module provides CLI commands for discovering and exploring CDSE collections:
- List available collections with optional filtering
- Show detailed collection information
- Interactive collection discovery by keywords

Features:
- Mission-based filtering (Sentinel, Landsat, etc.)
- Data type filtering (optical, SAR, atmospheric, etc.)
- Keyword search for collection discovery
- Authentication support with demo mode fallback
- Multiple output formats (table, JSON)
"""

import asyncio
import json
import sys
from typing import Any

import click
from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.utils.cli_helpers import get_auth_from_context
from cdse_download.collections import (
    get_validator,
)
from cdse_download.collections.translator import get_translator
from cdse_download.exceptions import CDSEAuthenticationError, CDSEError


def format_collections_table(
    collections: list[dict[str, Any]], show_details: bool = False
) -> None:
    """Format collections as a table for console output.

    Args:
        collections: List of collection dictionaries
        show_details: Show additional collection details
    """
    if not collections:
        click.echo("No collections found.")
        return

    # Header
    click.echo()
    click.echo("=" * 100)
    click.echo(f"Found {len(collections)} collections")
    click.echo("=" * 100)

    if show_details:
        # Detailed format with metadata
        for i, collection in enumerate(collections, 1):
            click.echo(f"\n[{i}] {collection.get('id', 'N/A')}")
            if collection.get("title"):
                click.echo(f"    Title: {collection['title']}")
            if collection.get("description"):
                # Truncate long descriptions
                desc = collection["description"]
                if len(desc) > 200:
                    desc = desc[:200] + "..."
                click.echo(f"    Description: {desc}")
            if collection.get("license"):
                click.echo(f"    License: {collection['license']}")
            if collection.get("keywords"):
                keywords = ", ".join(
                    collection["keywords"][:5]
                )  # Show first 5 keywords
                if len(collection["keywords"]) > 5:
                    keywords += f" (and {len(collection['keywords']) - 5} more)"
                click.echo(f"    Keywords: {keywords}")
            if collection.get("item_count"):
                click.echo(f"    Items: {collection['item_count']:,}")

            # Show temporal extent if available
            extent = collection.get("extent", {})
            temporal = extent.get("temporal", {})
            if temporal and temporal.get("interval"):
                intervals = temporal["interval"]
                if intervals and len(intervals) > 0:
                    start = intervals[0][0] if intervals[0][0] else "Open"
                    end = intervals[0][1] if intervals[0][1] else "Open"
                    click.echo(f"    Temporal Coverage: {start} to {end}")

            if i < len(collections):
                click.echo("-" * 80)
    else:
        # Compact table format
        click.echo(f"{'#':>3} {'Collection ID':<30} {'Title':<40} {'Items':<12}")
        click.echo("-" * 100)

        for i, collection in enumerate(collections, 1):
            collection_id = collection.get("id", "N/A")[:29]
            title = (collection.get("title") or "N/A")[:39]
            item_count = collection.get("item_count", 0)
            item_str = f"{item_count:,}" if item_count else "N/A"

            click.echo(f"{i:>3} {collection_id:<30} {title:<40} {item_str:<12}")

    click.echo("=" * 100)


def filter_collections_by_mission(
    collections: list[dict[str, Any]], mission: str
) -> list[dict[str, Any]]:
    """Filter collections by mission type.

    Args:
        collections: List of collection dictionaries
        mission: Mission filter (sentinel, landsat, etc.)

    Returns:
        Filtered list of collections
    """
    mission_lower = mission.lower()
    filtered = []

    for collection in collections:
        collection_id = collection.get("id", "").lower()

        # Check various mission patterns
        if mission_lower in collection_id or collection_id.startswith(
            (
                mission_lower,
                f"s{mission_lower[1:]}" if mission_lower.startswith("sentinel") else "",
            )
        ):
            filtered.append(collection)

    return filtered


def filter_collections_by_keywords(
    collections: list[dict[str, Any]], keywords: list[str]
) -> list[dict[str, Any]]:
    """Filter collections by keywords.

    Args:
        collections: List of collection dictionaries
        keywords: List of keywords to search for

    Returns:
        Filtered list of collections
    """
    if not keywords:
        return collections

    filtered = []
    keywords_lower = [kw.lower() for kw in keywords]

    for collection in collections:
        # Search in ID, title, description, and keywords
        searchable_text = " ".join(
            [
                collection.get("id", ""),
                collection.get("title", ""),
                collection.get("description", ""),
                " ".join(collection.get("keywords", [])),
            ]
        ).lower()

        # Check if any keyword matches
        if any(keyword in searchable_text for keyword in keywords_lower):
            filtered.append(collection)

    return filtered


async def get_collections_with_metadata(
    auth: CDSEAuth | None = None, demo_mode: bool = False
) -> list[dict[str, Any]]:
    """Fetch collections with their metadata.

    Args:
        auth: Authentication instance
        demo_mode: Use demo mode (no authentication)

    Returns:
        List of collection dictionaries with metadata
    """
    try:
        # Get available collection IDs
        validator = get_validator(auth)
        collection_ids = await validator.fetch_available_collections()

        collections_with_metadata = []

        # Fetch metadata for each collection (limit to avoid overwhelming API)
        for collection_id in sorted(collection_ids):
            try:
                metadata = await validator.get_collection_metadata(collection_id)
                if metadata:
                    collections_with_metadata.append(metadata)
                else:
                    # Fallback with just ID if metadata fetch fails
                    collections_with_metadata.append({"id": collection_id})
            except Exception as e:
                logger.debug(f"Failed to fetch metadata for {collection_id}: {e}")
                # Add basic entry with just ID
                collections_with_metadata.append({"id": collection_id})

        return collections_with_metadata

    except Exception as e:
        logger.error(f"Failed to fetch collections: {e}")
        raise CDSEError(f"Failed to fetch collections: {e}") from e


@click.group(name="collections")
@click.pass_context
def collections_cli(ctx: click.Context) -> None:
    """Discover and explore CDSE data collections.

    The collections command helps you discover what data is available in the
    Copernicus Data Space Ecosystem, including Sentinel missions, Landsat,
    and various thematic products.

    Examples:
        cdse collections list --mission sentinel
        cdse collections info SENTINEL-2
        cdse collections search --keywords "optical land"
    """


@collections_cli.command("list")
@click.option(
    "--mission",
    "-m",
    type=str,
    help="Filter by mission type (e.g., sentinel, landsat, sentinel-1, sentinel-2)",
)
@click.option(
    "--keywords",
    "-k",
    multiple=True,
    help="Filter by keywords (can be used multiple times)",
)
@click.option(
    "--output-format",
    "-f",
    type=click.Choice(["table", "json"], case_sensitive=False),
    default="table",
    help="Output format for results",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(),
    help="Output file path (for JSON format)",
)
@click.option(
    "--details",
    is_flag=True,
    help="Show detailed collection information in table format",
)
@click.option(
    "--demo",
    is_flag=True,
    help="Demo mode - list collections without authentication",
)
@click.pass_context
def list_collections(
    ctx: click.Context,
    mission: str | None,
    keywords: tuple[str, ...],
    output_format: str,
    output_file: str | None,
    details: bool,
    demo: bool,
) -> None:
    """List available collections with optional filtering.

    Display all available data collections from CDSE with support for filtering
    by mission type, keywords, and output format options.

    Examples:
        # List all collections
        cdse collections list

        # Filter by Sentinel missions
        cdse collections list --mission sentinel

        # Filter by specific mission and keywords
        cdse collections list --mission sentinel-2 --keywords optical

        # Get detailed information and save as JSON
        cdse collections list --details --output-format json --output-file collections.json
    """
    try:
        # Initialize authentication
        auth = None
        if not demo:
            try:
                auth = CDSEAuth()
                logger.info("Authentication initialized")
            except CDSEAuthenticationError:
                logger.warning("Authentication failed, proceeding in demo mode")
                demo = True

        if demo:
            click.echo("Running in demo mode (no authentication)")

        # Fetch collections with metadata
        click.echo("Fetching available collections...")
        collections = asyncio.run(
            get_collections_with_metadata(auth=auth, demo_mode=demo)
        )

        # Apply filters
        if mission:
            collections = filter_collections_by_mission(collections, mission)
            logger.info(
                f"Filtered by mission '{mission}': {len(collections)} collections"
            )

        if keywords:
            collections = filter_collections_by_keywords(collections, list(keywords))
            logger.info(
                f"Filtered by keywords {list(keywords)}: {len(collections)} collections"
            )

        # Output results
        if not collections:
            click.echo("No collections found matching the specified criteria.")
            return

        if output_format == "table":
            format_collections_table(collections, show_details=details)
        elif output_format == "json":
            json_output = json.dumps(
                {"total_count": len(collections), "collections": collections}, indent=2
            )
            if output_file:
                with open(output_file, "w") as f:
                    f.write(json_output)
                click.echo(f"Results saved to {output_file}")
            else:
                click.echo(json_output)

        # Summary
        click.echo(f"\nFound {len(collections)} collections")
        if mission:
            click.echo(f"Filtered by mission: {mission}")
        if keywords:
            click.echo(f"Filtered by keywords: {', '.join(keywords)}")

    except (CDSEError, CDSEAuthenticationError) as e:
        logger.error(f"Collections listing failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nOperation interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@collections_cli.command("info")
@click.argument("collection_id", type=str)
@click.option(
    "--output-format",
    "-f",
    type=click.Choice(["table", "json"], case_sensitive=False),
    default="table",
    help="Output format for results",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(),
    help="Output file path (for JSON format)",
)
@click.option(
    "--demo",
    is_flag=True,
    help="Demo mode - get info without authentication",
)
@click.pass_context
def collection_info(
    ctx: click.Context,
    collection_id: str,
    output_format: str,
    output_file: str | None,
    demo: bool,
) -> None:
    """Show detailed information about a specific collection.

    Display comprehensive metadata for a collection including description,
    temporal coverage, spatial extent, available product types, and more.

    COLLECTION_ID is the identifier for the data collection.
    Common collection IDs include:
    - SENTINEL-1, SENTINEL-2, SENTINEL-3, SENTINEL-5P
    - LANDSAT-5, LANDSAT-7, LANDSAT-8, LANDSAT-9
    - CLMS, COP-DEM, S2GLC

    Examples:
        # Get detailed info about Sentinel-2
        cdse collections info SENTINEL-2

        # Get info and save as JSON
        cdse collections info LANDSAT-8 --output-format json --output-file landsat8.json

        # Get info in demo mode
        cdse collections info SENTINEL-1 --demo
    """
    try:
        # Initialize authentication
        auth = None
        if not demo:
            try:
                auth = CDSEAuth()
                logger.info("Authentication initialized")
            except CDSEAuthenticationError:
                logger.warning("Authentication failed, proceeding in demo mode")
                demo = True

        if demo:
            click.echo("Running in demo mode (no authentication)")

        # Fetch collection metadata
        click.echo(f"Fetching information for collection: {collection_id}")

        # Try to translate collection name if it's not a direct collection ID
        translator = get_translator()
        try:
            translated_id = translator.translate(collection_id)
            if translated_id != collection_id:
                click.echo(f"Translated '{collection_id}' to '{translated_id}'")
                collection_id = translated_id
        except ValueError:
            # Use original collection_id if translation fails
            pass

        validator = get_validator(auth)
        metadata = asyncio.run(validator.get_collection_metadata(collection_id))

        if not metadata:
            click.echo(
                f"Collection '{collection_id}' not found or metadata unavailable."
            )
            return

        # Output results
        if output_format == "table":
            click.echo()
            click.echo("=" * 80)
            click.echo(f"Collection Information: {collection_id}")
            click.echo("=" * 80)

            click.echo(f"ID: {metadata.get('id', 'N/A')}")
            if metadata.get("title"):
                click.echo(f"Title: {metadata['title']}")
            if metadata.get("description"):
                click.echo(f"Description: {metadata['description']}")
            if metadata.get("license"):
                click.echo(f"License: {metadata['license']}")
            if metadata.get("item_count"):
                click.echo(f"Total Items: {metadata['item_count']:,}")

            # Keywords
            if metadata.get("keywords"):
                click.echo(f"Keywords: {', '.join(metadata['keywords'])}")

            # Temporal extent
            extent = metadata.get("extent", {})
            temporal = extent.get("temporal", {})
            if temporal and temporal.get("interval"):
                intervals = temporal["interval"]
                if intervals and len(intervals) > 0:
                    start = intervals[0][0] if intervals[0][0] else "Open"
                    end = intervals[0][1] if intervals[0][1] else "Open"
                    click.echo(f"Temporal Coverage: {start} to {end}")

            # Spatial extent
            spatial = extent.get("spatial", {})
            if spatial and spatial.get("bbox"):
                bbox = spatial["bbox"]
                if bbox and len(bbox) > 0:
                    west, south, east, north = bbox[0]
                    click.echo(f"Spatial Coverage: [{west}, {south}, {east}, {north}]")

            # Providers
            if metadata.get("providers"):
                click.echo("\nProviders:")
                for provider in metadata["providers"]:
                    name = provider.get("name", "Unknown")
                    roles = provider.get("roles", [])
                    click.echo(f"  - {name} ({', '.join(roles)})")

            # Summaries (product types, platforms, etc.)
            if metadata.get("summaries"):
                click.echo("\nSummaries:")
                summaries = metadata["summaries"]
                for key, value in summaries.items():
                    if isinstance(value, list) and len(value) <= 10:
                        click.echo(f"  {key}: {', '.join(map(str, value))}")
                    elif isinstance(value, dict):
                        click.echo(f"  {key}: {value}")
                    else:
                        click.echo(f"  {key}: {value}")

            click.echo("=" * 80)

        elif output_format == "json":
            json_output = json.dumps(metadata, indent=2)
            if output_file:
                with open(output_file, "w") as f:
                    f.write(json_output)
                click.echo(f"Collection information saved to {output_file}")
            else:
                click.echo(json_output)

    except (CDSEError, CDSEAuthenticationError) as e:
        logger.error(f"Collection info failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nOperation interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@collections_cli.command("search")
@click.option(
    "--keywords",
    "-k",
    multiple=True,
    required=True,
    help="Keywords to search for in collection metadata (required, can be used multiple times)",
)
@click.option(
    "--mission",
    "-m",
    type=str,
    help="Limit search to specific mission (e.g., sentinel, landsat)",
)
@click.option(
    "--output-format",
    "-f",
    type=click.Choice(["table", "json"], case_sensitive=False),
    default="table",
    help="Output format for results",
)
@click.option(
    "--output-file",
    "-o",
    type=click.Path(),
    help="Output file path (for JSON format)",
)
@click.option(
    "--limit",
    "-n",
    type=int,
    default=20,
    help="Maximum number of results to show (default: 20)",
)
@click.option(
    "--demo",
    is_flag=True,
    help="Demo mode - search without authentication",
)
@click.pass_context
def search_collections(
    ctx: click.Context,
    keywords: tuple[str, ...],
    mission: str | None,
    output_format: str,
    output_file: str | None,
    limit: int,
    demo: bool,
) -> None:
    """Interactive collection discovery by keywords.

    Search through available collections using keywords to find relevant
    data products. Searches collection titles, descriptions, and keywords.

    Examples:
        # Search for optical data
        cdse collections search --keywords optical

        # Search for SAR data from Sentinel missions
        cdse collections search --keywords SAR radar --mission sentinel

        # Search for atmospheric data with limit
        cdse collections search --keywords atmospheric "air quality" --limit 10

        # Search and save results
        cdse collections search --keywords land cover --output-format json --output-file land_cover.json
    """
    try:
        # Initialize authentication
        auth = None
        if not demo:
            try:
                auth = CDSEAuth()
                logger.info("Authentication initialized")
            except CDSEAuthenticationError:
                logger.warning("Authentication failed, proceeding in demo mode")
                demo = True

        if demo:
            click.echo("Running in demo mode (no authentication)")

        # Fetch collections with metadata
        click.echo(f"Searching collections for keywords: {', '.join(keywords)}")
        collections = asyncio.run(
            get_collections_with_metadata(auth=auth, demo_mode=demo)
        )

        # Apply keyword filter
        filtered_collections = filter_collections_by_keywords(
            collections, list(keywords)
        )

        # Apply mission filter if specified
        if mission:
            filtered_collections = filter_collections_by_mission(
                filtered_collections, mission
            )
            click.echo(f"Limited to mission: {mission}")

        # Apply limit
        if limit and len(filtered_collections) > limit:
            filtered_collections = filtered_collections[:limit]
            click.echo(f"Showing top {limit} results")

        # Output results
        if not filtered_collections:
            click.echo("No collections found matching the search criteria.")
            click.echo("Try different keywords or remove mission filter.")
            return

        if output_format == "table":
            click.echo(f"\nSearch Results ({len(filtered_collections)} found):")
            format_collections_table(filtered_collections, show_details=True)

            if len(collections) > len(filtered_collections):
                click.echo(
                    f"\nNote: Showing {len(filtered_collections)} of {len(collections)} total collections"
                )

        elif output_format == "json":
            search_results = {
                "search_keywords": list(keywords),
                "mission_filter": mission,
                "total_found": len(filtered_collections),
                "total_available": len(collections),
                "collections": filtered_collections,
            }
            json_output = json.dumps(search_results, indent=2)
            if output_file:
                with open(output_file, "w") as f:
                    f.write(json_output)
                click.echo(f"Search results saved to {output_file}")
            else:
                click.echo(json_output)

        # Summary
        click.echo(f"\nSearch completed: {len(filtered_collections)} collections found")
        click.echo(f"Keywords: {', '.join(keywords)}")
        if mission:
            click.echo(f"Mission filter: {mission}")

    except (CDSEError, CDSEAuthenticationError) as e:
        logger.error(f"Collection search failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except KeyboardInterrupt:
        click.echo("\nSearch interrupted by user", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        click.echo(f"Unexpected error: {e}", err=True)
        sys.exit(1)


@collections_cli.command("platforms")
@click.argument("collection_id")
@click.option(
    "--sample-size",
    "-n", 
    type=int,
    default=500,
    help="Number of products to sample for platform detection (default: 500)",
)
@click.option(
    "--api",
    type=click.Choice(["odata", "stac", "auto"]),
    default="auto",
    help="API to use for platform discovery (default: auto)",
)
@click.option(
    "--output-format",
    type=click.Choice(["table", "json"]),
    default="table",
    help="Output format (default: table)",
)
@click.option(
    "--output-file",
    type=click.Path(),
    help="Output file for JSON format",
)
@click.pass_context
def discover_platforms(
    ctx: click.Context,
    collection_id: str,
    sample_size: int,
    api: str,
    output_format: str,
    output_file: str | None,
) -> None:
    """Discover available satellite platforms in a collection.
    
    This command samples products from the specified collection and extracts
    satellite platform information to show what platforms are available.
    Useful for understanding what satellites contribute to a collection.
    
    COLLECTION_ID is the collection to analyze (e.g., ccm-optical, SENTINEL-2).
    
    Examples:
        # Discover platforms in CCM optical collection
        cdse collections platforms ccm-optical
        
        # Sample more products for comprehensive discovery
        cdse collections platforms ccm-optical --sample-size 1000
        
        # Output to JSON file
        cdse collections platforms SENTINEL-2 --output-format json --output-file platforms.json
    """
    try:
        from cdse_download.utils.search import search_by_area_and_time
        from cdse_download.utils.geopackage import _extract_platform_from_product
        from collections import Counter
        
        # Get authentication
        try:
            auth = get_auth_from_context(ctx)
        except CDSEAuthenticationError as e:
            click.echo(f"Authentication failed: {e}", err=True)
            sys.exit(1)
        except Exception as e:
            click.echo(f"Authentication error: {e}", err=True)
            sys.exit(1)
        
        click.echo(f"Discovering platforms in collection: {collection_id}")
        click.echo(f"Sampling {sample_size} products using {api} API...")
        
        # Search for sample products from the collection
        # Use a broad search to get diverse results
        products = search_by_area_and_time(
            collection_id=collection_id,
            bbox=None,  # Global search
            start_date=None,
            end_date=None,
            limit=sample_size,
            api=api,
            auth=auth,
        )
        
        if not products:
            click.echo(f"No products found in collection '{collection_id}'")
            sys.exit(0)
            
        click.echo(f"Found {len(products)} products, analyzing platforms...")
        
        # Extract platforms from all products
        platform_counts = Counter()
        platform_examples = {}  # Store example product names for each platform
        
        for product in products:
            platform = _extract_platform_from_product(product)
            platform_counts[platform] += 1
            
            # Store first example for each platform
            if platform not in platform_examples:
                platform_examples[platform] = product.title or product.id or "N/A"
        
        # Sort platforms by count (most common first)
        sorted_platforms = platform_counts.most_common()
        
        if output_format == "table":
            # Display results in table format
            click.echo(f"\n{'='*80}")
            click.echo(f"Found {len(sorted_platforms)} platforms in collection '{collection_id}'")
            click.echo(f"{'='*80}")
            click.echo(f"{'Platform':<20} {'Count':<8} {'%':<6} {'Example Product'}")
            click.echo(f"{'-'*80}")
            
            total_products = len(products)
            for platform, count in sorted_platforms:
                percentage = (count / total_products) * 100
                example = platform_examples[platform]
                # Truncate long examples
                if len(example) > 45:
                    example = example[:42] + "..."
                click.echo(f"{platform:<20} {count:<8} {percentage:>5.1f}% {example}")
            
            click.echo(f"{'-'*80}")
            click.echo(f"Total: {total_products} products sampled")
            
            # Helpful information
            if collection_id.lower().startswith(("ccm", "vhr")):
                click.echo("\nNote: CCM/VHR collections contain commercial satellite data.")
                click.echo("Platform names are extracted from product names and metadata.")
                
        elif output_format == "json":
            # Prepare JSON output
            platforms_data = []
            total_products = len(products)
            
            for platform, count in sorted_platforms:
                percentage = (count / total_products) * 100
                platforms_data.append({
                    "platform": platform,
                    "count": count,
                    "percentage": round(percentage, 2),
                    "example_product": platform_examples[platform]
                })
            
            result = {
                "collection_id": collection_id,
                "api_used": api,
                "sample_size": sample_size,
                "total_sampled": total_products,
                "platforms_found": len(sorted_platforms),
                "platforms": platforms_data
            }
            
            json_output = json.dumps(result, indent=2)
            if output_file:
                with open(output_file, "w") as f:
                    f.write(json_output)
                click.echo(f"Platform discovery results saved to {output_file}")
            else:
                click.echo(json_output)
        
    except Exception as e:
        logger.error(f"Platform discovery failed: {e}")
        click.echo(f"Error discovering platforms: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    collections_cli()
