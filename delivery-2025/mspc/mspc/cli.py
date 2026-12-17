"""Command-line interface for the MSPC tool.

This module implements the complete CLI interface based on sections 4.1-4.2.7
and 13.5 of the specification, providing 7 commands: login, info, query,
download, status, search, metadata.
"""

import click
import sys
from pathlib import Path
from loguru import logger

from .client import MspcClient
from .search import MspcDatasetSearch
from .download import MspcDownloader
from .download_tile import TileDownloader
from .utils import setup_logging, load_geopackage
from .exceptions import MspcConnectionError, MspcQueryError, MspcDownloadError
from .catalog import detect_download_availability
from .endpoint_aliases import resolve_endpoint


@click.group()
@click.option("--logfile", type=click.Path(), help="Log file path")
@click.option(
    "--loglevel", default="INFO", help="Log level (DEBUG, INFO, WARNING, ERROR)"
)
@click.pass_context
def cli(ctx: click.Context, logfile: str, loglevel: str) -> None:
    """Microsoft Planetary Computer data access tool.

    This CLI provides comprehensive access to Microsoft Planetary Computer
    data through a STAC-based interface. All commands support global options
    for logging configuration.

    Examples:
        mspc --loglevel DEBUG search --keyword sentinel --endpoint gee
        mspc info --collection landsat-c2-l2 --endpoint landsat
        mspc --logfile mspc.log download --collection sentinel-2-l2a --point 10.75 59.91
    """
    ctx.ensure_object(dict)

    try:
        setup_logging(logfile, loglevel)  # Uses loguru (REQUIRED)
        logger.debug("CLI initialized")
    except Exception as e:
        click.echo(f"Error: Failed to setup logging: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--clear", is_flag=True, help="Clear stored authentication")
@click.option(
    "--endpoint", default="mspc", help="STAC endpoint (alias or URL, default: mspc)"
)
@click.pass_context
def login(ctx: click.Context, clear: bool, endpoint: str) -> None:
    """Optional authentication for future private collections.

    Currently, most Microsoft Planetary Computer data is publicly accessible
    without authentication. This command is provided for future compatibility
    when private collections may require authentication.

    Examples:
        mspc login
        mspc login --clear
        mspc login --endpoint gee
        mspc login --endpoint https://custom-stac.example.com/v1
    """
    try:
        used_endpoint = resolve_endpoint(endpoint)

        if clear:
            click.echo("Authentication cleared (no stored credentials to remove)")
            logger.info("Login cleared")
        else:
            click.echo("Microsoft Planetary Computer Login")
            click.echo("=" * 40)
            click.echo(f"Endpoint: {used_endpoint}")
            click.echo("")
            click.echo(
                "ℹ️  Most Microsoft Planetary Computer data is publicly accessible"
            )
            click.echo("   and does not require authentication.")
            click.echo("")
            click.echo("✅ Ready to access public collections!")
            click.echo("   Use 'mspc search' to discover available datasets")
            click.echo("   Use 'mspc info --collection <id>' for collection details")

            logger.info(f"Login information displayed for endpoint: {used_endpoint}")

    except Exception as e:
        logger.error(f"Login command failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--collection", help="Collection ID to get information about")
@click.option(
    "--endpoint", default="mspc", help="STAC endpoint (alias or URL, default: mspc)"
)
@click.option(
    "--sample-items",
    type=int,
    default=0,
    help="Number of sample items to include (0 for none, default: 0)",
)
@click.option(
    "--export",
    "export_format",
    type=click.Choice(["json", "yaml", "csv"]),
    help="Export format for metadata",
)
@click.pass_context
def info(
    ctx: click.Context,
    collection: str | None,
    endpoint: str,
    sample_items: int,
    export_format: str | None,
) -> None:
    """Display collection information and verify connectivity.

    Shows collection metadata including title, description, temporal and spatial
    extents, and available assets. Verifies connectivity to the STAC API endpoint.
    Use --sample-items to include example STAC item properties (slower for large collections).

    Examples:
        mspc info --collection sentinel-2-l2a
        mspc info --collection esa-worldcover  # Fast - no sample items
        mspc info --collection sentinel-2-l2a --sample-items  # Include examples
        mspc info  # Show general endpoint information
        mspc info --endpoint gee --collection landsat-c2-l2
    """
    try:
        used_endpoint = resolve_endpoint(endpoint)
        client = MspcClient(endpoint=used_endpoint)

        if collection:
            # Get detailed collection information
            search = MspcDatasetSearch(endpoint=used_endpoint)
            info_data = search.get_collection_info(
                collection, include_sample_items=sample_items > 0
            )

            click.echo(f"Collection Information: {collection}")
            click.echo("=" * 50)
            click.echo(f"Title: {info_data['title']}")
            click.echo(f"Description: {info_data['description'][:200]}...")
            click.echo("")

            # License information
            license_info = info_data.get("license_info", {})
            access_icon = {"public": "🌐", "login_required": "🔐", "unknown": "⚠️"}.get(
                license_info.get("access_type"), "❓"
            )

            click.echo(
                f"License: {access_icon} {license_info.get('license', 'Unknown')}"
            )
            click.echo(f"Access: {license_info.get('access_type', 'unknown').title()}")

            # Download availability
            click.echo("")
            download_type, download_explanation = detect_download_availability(
                info_data, used_endpoint
            )

            # Determine download icon based on new emoji system
            if download_type == "downloadable":
                download_icon = "💾"  # Direct download
            elif download_type == "mpc":
                download_icon = "🌍"  # Microsoft Planetary Computer
            elif download_type == "gee_only":
                download_icon = "⚙️"  # Google Earth Engine only
            elif download_type == "hybrid":
                if "planetarycomputer" in used_endpoint:
                    download_icon = "🌍⚙️"  # Both MPC and GEE
                else:
                    download_icon = "💾⚙️"  # Both direct and GEE
            else:
                download_icon = "❓"

            click.echo(f"Download: {download_icon} {download_explanation}")

            # Show access links
            access_links = search._extract_access_links(info_data)
            if access_links:
                click.echo("Access Links:")
                for link in access_links[:3]:  # Show max 3 links
                    click.echo(f"  • {link}")
                if len(access_links) > 3:
                    click.echo(f"  ... and {len(access_links) - 3} more")

            # Temporal extent
            if info_data.get("temporal_extent"):
                temp_ext = info_data["temporal_extent"]
                click.echo(
                    f"Time Range: {temp_ext.get('start', 'unknown')} to {temp_ext.get('end', 'unknown')}"
                )

            # Spatial extent
            if info_data.get("spatial_extent"):
                spat_ext = info_data["spatial_extent"]
                click.echo(
                    f"Spatial Extent: [{spat_ext.get('west', 0):.2f}, {spat_ext.get('south', 0):.2f}, "
                    f"{spat_ext.get('east', 0):.2f}, {spat_ext.get('north', 0):.2f}]"
                )

            # Available assets
            assets = info_data.get("assets", {})
            if assets:
                click.echo(f"\nAvailable Assets ({len(assets)}):")
                for asset_name, asset_info in list(assets.items())[:5]:  # Show first 5
                    title = asset_info.get("title", asset_name)
                    click.echo(f"  • {asset_name}: {title}")
                if len(assets) > 5:
                    click.echo(f"  ... and {len(assets) - 5} more")

            # Sample items
            sample_items_list = info_data.get("sample_items", [])
            if isinstance(sample_items_list, list) and len(sample_items_list) > 0:
                first_item = sample_items_list[0]
                click.echo(f"\nExample Item: {first_item['id']}")
                click.echo(f"  Date: {first_item.get('datetime', 'unknown')}")
                assets_list = first_item.get("assets", [])
                click.echo(f"  Assets: {len(assets_list)} available")

            logger.info(f"Displayed collection info for: {collection}")

        else:
            # Show general endpoint information
            collections = client.get_collections()

            click.echo("Microsoft Planetary Computer Information")
            click.echo("=" * 40)
            click.echo(f"Endpoint: {used_endpoint}")
            click.echo(f"Available Collections: {len(collections)}")
            click.echo("")
            click.echo("Popular Collections:")

            search = MspcDatasetSearch(endpoint=used_endpoint)
            popular = search.list_popular_collections()[:5]  # Show top 5

            for i, col in enumerate(popular, 1):
                license_info = col.get("license_info", {})
                access_icon = {
                    "public": "🌐",
                    "login_required": "🔐",
                    "unknown": "⚠️",
                }.get(license_info.get("access_type"), "❓")

                click.echo(f"  {i}. {col['id']} {access_icon}")
                click.echo(f"     {col['title']}")

            click.echo("")
            click.echo("Use 'mspc search' to discover more collections")
            click.echo("Use 'mspc info --collection <id>' for detailed information")

            logger.info(
                f"Displayed general endpoint info: {len(collections)} collections"
            )

    except (MspcConnectionError, MspcQueryError) as e:
        logger.error(f"Info command failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Info command failed with unexpected error: {e}")
        click.echo(f"Error: Unexpected error occurred: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--collection", required=True, help="Collection ID to search")
@click.option(
    "--geometry",
    type=click.Path(exists=True),
    help="Path to geometry file (GeoPackage, Shapefile, GeoJSON)",
)
@click.option(
    "--point", nargs=2, type=float, help="Longitude and latitude for point query"
)
@click.option("--start-date", help="Start date (YYYY-MM-DD)")
@click.option("--end-date", help="End date (YYYY-MM-DD)")
@click.option("--date", help="Single date (YYYY-MM-DD)")
@click.option("--cloud-cover", type=float, help="Maximum cloud cover percentage")
@click.option("--limit", type=int, default=10, help="Maximum number of items to show")
@click.option("--verbose", is_flag=True, help="Show detailed item information")
@click.option("--location-name", help="Location name for display")
@click.option(
    "--endpoint", default="mspc", help="STAC endpoint (alias or URL, default: mspc)"
)
@click.pass_context
def query(
    ctx: click.Context,
    collection: str,
    geometry: str | None,
    point: tuple[float, float] | None,
    start_date: str | None,
    end_date: str | None,
    date: str | None,
    cloud_cover: float | None,
    limit: int,
    verbose: bool,
    location_name: str | None,
    endpoint: str,
) -> None:
    """Search and preview available data without downloading.

    This command allows you to search for data based on collection, location,
    and time range, then preview the results without downloading. Use this to
    understand what data is available before committing to a download.

    Examples:
        mspc query --collection sentinel-2-l2a --point 10.75 59.91 --limit 5
        mspc query --collection landsat-c2-l2 --geometry study_area.gpkg --start-date 2024-01-01 --end-date 2024-12-31
        mspc query --collection modis-13q1-061 --date 2024-06-15 --verbose
    """
    try:
        # Validation
        if not geometry and not point:
            click.echo("Error: Must specify either --geometry or --point", err=True)
            sys.exit(1)

        if date and (start_date or end_date):
            click.echo(
                "Error: --date is mutually exclusive with --start-date/--end-date",
                err=True,
            )
            sys.exit(1)

        # Initialize client and build query
        used_endpoint = resolve_endpoint(endpoint)
        client = MspcClient(endpoint=used_endpoint)
        query_obj = client.search_collection(collection)

        # Add spatial filter
        if geometry:
            gdf = load_geopackage(geometry)
            query_obj = query_obj.filter_by_geometry(gdf)
            location_display = location_name or Path(geometry).stem
        else:
            query_obj = query_obj.filter_by_geometry(list(point) if point else [])
            location_display = location_name or (
                f"Point({point[0]:.3f}, {point[1]:.3f})" if point else "Point(unknown)"
            )

        # Add temporal filter
        if date:
            query_obj = query_obj.filter_by_time(
                f"{date}T00:00:00Z", f"{date}T23:59:59Z"
            )
            time_display = date
        elif start_date or end_date:
            start = start_date or "1900-01-01"
            end = end_date or "2100-12-31"
            query_obj = query_obj.filter_by_time(
                f"{start}T00:00:00Z", f"{end}T23:59:59Z"
            )
            time_display = f"{start} to {end}"
        else:
            time_display = "Any time"

        # Add optional filters
        if cloud_cover is not None:
            query_obj = query_obj.filter_by_cloud_cover(cloud_cover)

        # Execute search
        items = query_obj.search(limit=limit)

        # Display results
        click.echo("Query Results")
        click.echo("=" * 30)
        click.echo(f"Collection: {collection}")
        click.echo(f"Location: {location_display}")
        click.echo(f"Time Range: {time_display}")
        if cloud_cover is not None:
            click.echo(f"Max Cloud Cover: {cloud_cover}%")
        click.echo(f"Found: {len(items)} items")
        click.echo("")

        if not items:
            click.echo("No items found matching the criteria.")
            click.echo("Try adjusting your search parameters:")
            click.echo("  • Expand the date range")
            click.echo("  • Increase cloud cover threshold")
            click.echo("  • Check geometry covers data area")
            return

        # Show item summaries
        for i, item in enumerate(items, 1):
            item_date = "unknown"
            if item.datetime:
                item_date = item.datetime.strftime("%Y-%m-%d")
            elif "datetime" in item.properties:
                item_date = item.properties["datetime"][:10]

            click.echo(f"{i}. {item.id}")
            click.echo(f"   Date: {item_date}")

            if verbose:
                # Show detailed information
                assets = list(item.assets.keys())
                click.echo(
                    f"   Assets: {len(assets)} available - {', '.join(assets[:5])}"
                )
                if len(assets) > 5:
                    click.echo(f"           ... and {len(assets) - 5} more")

                # Cloud cover if available
                cloud_pct = item.properties.get("eo:cloud_cover")
                if cloud_pct is not None:
                    click.echo(f"   Cloud Cover: {cloud_pct:.1f}%")

                # Geometry info
                if item.bbox:
                    bbox = item.bbox
                    click.echo(
                        f"   Bounds: [{bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f}]"
                    )

            else:
                assets_count = len(item.assets)
                cloud_pct = item.properties.get("eo:cloud_cover")
                cloud_str = (
                    f", {cloud_pct:.1f}% clouds" if cloud_pct is not None else ""
                )
                click.echo(f"   {assets_count} assets{cloud_str}")

        click.echo("")
        click.echo("Use 'mspc download' with the same parameters to download this data")
        if not verbose and len(items) > 0:
            click.echo("Add --verbose for detailed item information")

        logger.info(
            f"Query completed: {len(items)} items found for collection {collection}"
        )

    except (MspcConnectionError, MspcQueryError, FileNotFoundError, ValueError) as e:
        logger.error(f"Query command failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Query command failed with unexpected error: {e}")
        click.echo(f"Error: Unexpected error occurred: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--collection", required=True, help="Collection ID to download from")
@click.option(
    "--geometry",
    type=click.Path(exists=True),
    help="Path to geometry file (GeoPackage, Shapefile, GeoJSON)",
)
@click.option(
    "--point", nargs=2, type=float, help="Longitude and latitude for point query"
)
@click.option("--start-date", help="Start date (YYYY-MM-DD)")
@click.option("--end-date", help="End date (YYYY-MM-DD)")
@click.option("--date", help="Single date (YYYY-MM-DD)")
@click.option(
    "--output-dir", type=click.Path(), default="./downloads", help="Output directory"
)
@click.option("--prefix", default="mspc", help="Filename prefix (legacy)")
@click.option(
    "--format",
    "output_format",
    default="geotiff",
    type=click.Choice(["geotiff", "zarr", "netcdf"]),
    help="Output format",
)
@click.option("--assets", help="Comma-separated list of assets to download")
@click.option("--cloud-cover", type=float, help="Maximum cloud cover percentage")
@click.option("--limit", type=int, help="Maximum number of items to download")
@click.option("--parallel", type=int, default=4, help="Number of parallel downloads")
@click.option("--dry-run", is_flag=True, help="Preview without downloading")
@click.option("--location-name", help="Location name for filename generation")
@click.option(
    "--naming-convention",
    default="{collection}_{date}_{location}_{item_id}_{asset}",
    help="Custom filename pattern",
)
@click.option("--overwrite", is_flag=True, help="Force redownload of existing files")
@click.option(
    "--resume/--no-resume",
    default=True,
    help="Enable smart resume for partial downloads (default: enabled)",
)
@click.option(
    "--skip-existing", is_flag=True, help="Skip existing files with size verification"
)
@click.option(
    "--endpoint", default="mspc", help="STAC endpoint (alias or URL, default: mspc)"
)
@click.pass_context
def download(
    ctx: click.Context,
    collection: str,
    geometry: str | None,
    point: tuple[float, float] | None,
    start_date: str | None,
    end_date: str | None,
    date: str | None,
    output_dir: str,
    prefix: str,
    output_format: str,
    assets: str | None,
    cloud_cover: float | None,
    limit: int | None,
    parallel: int,
    dry_run: bool,
    location_name: str | None,
    naming_convention: str,
    overwrite: bool,
    resume: bool,
    skip_existing: bool,
    endpoint: str,
) -> None:
    """Download data from Planetary Computer with standardized naming.

    This command downloads satellite data directly to your local filesystem
    with comprehensive filtering options and standardized naming conventions.
    Supports parallel downloads with progress tracking.

    Examples:
        mspc download --collection sentinel-2-l2a --point 10.75 59.91 --date 2024-06-15
        mspc download --collection landsat-c2-l2 --geometry study_area.gpkg --start-date 2024-01-01 --end-date 2024-12-31 --assets B04,B03,B02
        mspc download --collection modis-13q1-061 --point -122.4 37.8 --cloud-cover 20 --parallel 8 --location-name san_francisco
    """
    try:
        # Comprehensive validation logic from section 13.5.2
        if not geometry and not point:
            click.echo("Error: Must specify either --geometry or --point", err=True)
            sys.exit(1)

        if date and (start_date or end_date):
            click.echo(
                "Error: --date is mutually exclusive with --start-date/--end-date",
                err=True,
            )
            sys.exit(1)

        # Validate download mode options
        download_modes = [overwrite, skip_existing]
        if sum(download_modes) > 1:
            click.echo(
                "Error: --overwrite and --skip-existing are mutually exclusive",
                err=True,
            )
            sys.exit(1)

        if skip_existing and resume:
            click.echo(
                "Error: --skip-existing and --resume are mutually exclusive",
                err=True,
            )
            sys.exit(1)

        # Initialize client and build query
        used_endpoint = resolve_endpoint(endpoint)
        client = MspcClient(endpoint=used_endpoint)
        query_obj = client.search_collection(collection)

        # Add spatial filter
        if geometry:
            gdf = load_geopackage(geometry)
            query_obj = query_obj.filter_by_geometry(gdf)
            location_display = location_name or Path(geometry).stem
        else:
            query_obj = query_obj.filter_by_geometry(list(point) if point else [])
            location_display = location_name or (
                f"point_{point[0]:.3f}_{point[1]:.3f}" if point else "point_unknown"
            )

        # Add temporal filter
        if date:
            query_obj = query_obj.filter_by_time(
                f"{date}T00:00:00Z", f"{date}T23:59:59Z"
            )
        elif start_date or end_date:
            start = start_date or "1900-01-01"
            end = end_date or "2100-12-31"
            query_obj = query_obj.filter_by_time(
                f"{start}T00:00:00Z", f"{end}T23:59:59Z"
            )

        # Add optional filters
        if cloud_cover is not None:
            query_obj = query_obj.filter_by_cloud_cover(cloud_cover)

        # Execute query
        items = query_obj.search(limit=limit)

        if not items:
            click.echo("No items found matching the criteria.")
            click.echo(
                "Use 'mspc query' with the same parameters to preview available data"
            )
            return

        # Parse assets list
        assets_list = None
        if assets:
            assets_list = [a.strip() for a in assets.split(",")]

        # Show download plan
        click.echo("Download Plan")
        click.echo("=" * 20)
        click.echo(f"Collection: {collection}")
        click.echo(f"Items: {len(items)}")
        click.echo(f"Output Directory: {output_dir}")
        click.echo(f"Format: {output_format}")
        if assets_list:
            click.echo(f"Assets: {', '.join(assets_list)}")
        else:
            # Estimate total assets from first item
            if items:
                total_assets = len(items[0].assets) * len(items)
                click.echo(f"Assets: All available (~{total_assets} files)")
        click.echo(f"Parallel Workers: {parallel}")
        click.echo("")

        if dry_run:
            click.echo("DRY RUN - Preview only (no files will be downloaded)")
            click.echo("")
            for i, item in enumerate(items[:5], 1):  # Show first 5 items
                item_date = "unknown"
                if item.datetime:
                    item_date = item.datetime.strftime("%Y-%m-%d")

                click.echo(f"{i}. {item.id} ({item_date})")
                if assets_list:
                    available = [a for a in assets_list if a in item.assets]
                    click.echo(f"   Would download: {', '.join(available)}")
                else:
                    click.echo(f"   Would download: {len(item.assets)} assets")

            if len(items) > 5:
                click.echo(f"... and {len(items) - 5} more items")

            click.echo("")
            click.echo("Remove --dry-run to proceed with actual download")
            return

        # Proceed with actual download
        output_path = Path(output_dir)

        # Use MspcDownloader for direct downloads
        downloader = MspcDownloader(
            max_workers=parallel,
            overwrite=overwrite,
            resume=resume,
            skip_existing=skip_existing,
        )

        try:
            downloaded_files = downloader.download_collection(
                items,
                output_path,
                assets=assets_list,
                filename_prefix=prefix,
                format=output_format,
                location_name=location_name,
                naming_convention=naming_convention,
            )

            # Summary
            click.echo("")
            click.echo("Download Complete!")
            click.echo("=" * 20)
            click.echo(f"Downloaded: {len(downloaded_files)} files")
            click.echo(f"Location: {output_path.absolute()}")

            # Show a few example files
            if downloaded_files:
                click.echo("Sample files:")
                for file_path in downloaded_files[:3]:
                    click.echo(f"  • {file_path.name}")
                if len(downloaded_files) > 3:
                    click.echo(f"  ... and {len(downloaded_files) - 3} more")

            logger.info(
                f"Download completed: {len(downloaded_files)} files for collection {collection}"
            )

        except MspcDownloadError as e:
            logger.error(f"Download failed: {e}")
            click.echo(f"Error: Download failed: {e}", err=True)
            sys.exit(1)

    except (MspcConnectionError, MspcQueryError, FileNotFoundError, ValueError) as e:
        logger.error(f"Download command failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Download command failed with unexpected error: {e}")
        click.echo(f"Error: Unexpected error occurred: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--keyword", help="Search term to match against collection metadata")
@click.option("--provider", help="Filter by data provider (e.g., ESA, NASA, USGS)")
@click.option(
    "--type",
    "collection_type",
    help="Filter by collection type (optical, sar, climate, elevation)",
)
@click.option("--temporal-extent", help="Filter by temporal coverage (not implemented)")
@click.option(
    "--spatial-extent", help="Filter by spatial coverage as BBOX (not implemented)"
)
@click.option("--limit", type=int, default=999, help="Maximum number of results")
@click.option("--show-license", is_flag=True, help="Include license information")
@click.option(
    "--short-desc",
    is_flag=True,
    help="Show abbreviated description (100 chars vs full)",
)
@click.option(
    "--endpoint", default="mspc", help="STAC endpoint (alias or URL, default: mspc)"
)
@click.pass_context
def search(
    ctx: click.Context,
    keyword: str | None,
    provider: str | None,
    collection_type: str | None,
    temporal_extent: str | None,
    spatial_extent: str | None,
    limit: int,
    show_license: bool,
    short_desc: bool,
    endpoint: str,
) -> None:
    """Discover available collections.

    This command enables discovery of available collections in the Microsoft
    Planetary Computer catalog using keyword search, provider filtering, and
    collection type classification.

    Examples:
        mspc search --keyword sentinel
        mspc search --type optical --limit 10
        mspc search --provider nasa --show-license
        mspc search --keyword "land surface" --type climate
    """
    try:
        used_endpoint = resolve_endpoint(endpoint)
        search_client = MspcDatasetSearch(endpoint=used_endpoint)

        click.echo("Searching Collections")
        click.echo("=" * 25)
        if keyword:
            click.echo(f"Keyword: {keyword}")
        if provider:
            click.echo(f"Provider: {provider}")
        if collection_type:
            click.echo(f"Type: {collection_type}")
        click.echo(f"Limit: {limit}")
        click.echo("")

        # Execute search
        results = search_client.search_collections(
            keyword=keyword,
            collection_type=collection_type,
            max_results=limit,
            show_license=show_license,
        )

        # Filter by provider if specified (post-processing)
        if provider:
            provider_lower = provider.lower()
            filtered_results = []
            for result in results:
                providers = result.get("providers", [])
                if any(provider_lower in prov.lower() for prov in providers):
                    filtered_results.append(result)
            results = filtered_results

        if not results:
            click.echo("No collections found matching the criteria.")
            click.echo("Try adjusting your search terms:")
            click.echo("  • Use broader keywords")
            click.echo("  • Remove type filter")
            click.echo("  • Check provider name spelling")
            return

        click.echo(f"Found {len(results)} collections:")
        click.echo("")

        for i, collection in enumerate(results, 1):
            # License icon for access type
            if show_license:
                license_info = collection.get("license_info", {})
                access_icon = {
                    "public": "🌐",
                    "login_required": "🔐",
                    "unknown": "⚠️",
                }.get(license_info.get("access_type"), "❓")
                license_text = (
                    f" {access_icon} {license_info.get('license', 'Unknown')}"
                )
            else:
                license_text = ""

            click.echo(f"{i:2d}. {collection['id']}{license_text}")
            click.echo(f"    {collection['title']}")

            # Show description (truncated or full based on flag)
            description = collection.get("description", "")
            if description:
                if short_desc:
                    desc_short = (
                        description[:100] + "..."
                        if len(description) > 100
                        else description
                    )
                else:
                    # Show full description by default
                    desc_short = description
                click.echo(f"    {desc_short}")

            # Show providers and keywords
            providers = collection.get("providers", [])
            keywords = collection.get("keywords", [])
            if providers:
                click.echo(f"    Provider: {', '.join(providers[:2])}")
            if keywords:
                keyword_list = ", ".join(keywords[:3])
                if len(keywords) > 3:
                    keyword_list += "..."
                click.echo(f"    Keywords: {keyword_list}")

            # Show temporal extent if available
            temp_ext = collection.get("temporal_extent")
            if temp_ext and temp_ext.get("start") and temp_ext.get("end"):
                start_year = temp_ext["start"][:4] if temp_ext["start"] else "unknown"
                end_year = temp_ext["end"][:4] if temp_ext["end"] else "present"
                click.echo(f"    Time Range: {start_year} - {end_year}")

            if show_license and license_info:
                if license_info.get("attribution_required"):
                    click.echo("    Attribution: Required")
                if license_info.get("usage_restrictions"):
                    restrictions = license_info["usage_restrictions"]
                    if len(restrictions) > 60:
                        restrictions = restrictions[:60] + "..."
                    click.echo(f"    Restrictions: {restrictions}")

            click.echo("")

        click.echo("Use 'mspc info --collection <id>' for detailed information")
        click.echo("Use 'mspc query --collection <id>' to search for data")

        logger.info(f"Search completed: {len(results)} collections found")

    except (MspcConnectionError, MspcQueryError) as e:
        logger.error(f"Search command failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Search command failed with unexpected error: {e}")
        click.echo(f"Error: Unexpected error occurred: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--keyword", help="Search term to match against collection metadata")
@click.option(
    "--limit", type=int, help="Maximum number of results (default: unlimited)"
)
@click.option("--show-structure", is_flag=True, help="Show full catalog structure")
@click.option(
    "--endpoint", default="mspc", help="STAC endpoint (alias or URL, default: mspc)"
)
@click.pass_context
def discover(
    ctx: click.Context,
    keyword: str | None,
    limit: int | None,
    show_structure: bool,
    endpoint: str,
) -> None:
    """Discover collections in nested STAC catalogs.

    This command uses recursive catalog discovery to find collections in nested
    catalog structures that may not be accessible via the /collections API endpoint.
    Useful for catalogs like Google Earth Engine that organize collections hierarchically.

    Examples:
        mspc discover --keyword spain
        mspc discover --show-structure
        mspc discover --endpoint https://gee-stac.earthengine.google.com
    """
    try:
        used_endpoint = resolve_endpoint(endpoint)
        search_client = MspcDatasetSearch(endpoint=used_endpoint)

        if show_structure:
            click.echo("🔍 Discovering Catalog Structure...")
            click.echo("=" * 50)

            structure = search_client.discover_catalog_structure()

            click.echo(f"📊 Root URL: {structure['root_url']}")
            click.echo(f"🔍 Discovery Method: {structure['discovery_method']}")
            click.echo(f"📚 Total Collections: {structure['total_collections']}")
            if structure.get("deprecated_collections", 0) > 0:
                click.echo(
                    f"⚠️  Deprecated Collections: {structure['deprecated_collections']}"
                )
            click.echo(f"🌳 Maximum Depth: {structure['max_depth']}")
            click.echo(f"🗂️  Catalogs: {len(structure['catalogs'])}")
            click.echo("")
            click.echo("📖 Legend:")
            click.echo("  💾 = Direct download available")
            click.echo("  🌍 = Microsoft Planetary Computer")
            click.echo("  ⚙️ = Google Earth Engine access only")
            click.echo("  💾⚙️ = Both direct download and GEE access")
            click.echo("  🌍⚙️ = Both MPC and GEE access")
            click.echo("  ❓ = Download availability unknown")
            click.echo("  ⚠️ = Deprecated collection")
            click.echo("")

            # Show collections grouped by catalog path
            collections = structure["collections"]
            if collections:
                collections_to_show = (
                    collections if limit is None else collections[:limit]
                )

                if limit is None:
                    click.echo(f"📋 Collections ({len(collections)}):")
                else:
                    click.echo(
                        f"📋 Collections (showing first {min(limit, len(collections))}):"
                    )

                # Group by catalog path
                from collections import defaultdict

                collections_by_path = defaultdict(list)
                for col in collections_to_show:
                    path = " → ".join(col["catalog_path"])
                    collections_by_path[path].append(col)

                for path, cols in collections_by_path.items():
                    click.echo(f"\n📁 {path}")

                    # Show catalog URL for non-root catalogs
                    if cols and len(cols[0]["catalog_path"]) > 1:  # Not root level
                        catalog_path_urls = cols[0].get("catalog_path_urls", [])
                        if catalog_path_urls and len(catalog_path_urls) > 1:
                            # Show the URL of the direct parent catalog (last non-root URL)
                            parent_catalog_url = catalog_path_urls[-1]
                            click.echo(f"    🔗 Catalog: {parent_catalog_url}")

                    for col in cols:
                        deprecated_marker = (
                            " ⚠️ [DEPRECATED]" if col.get("deprecated", False) else ""
                        )

                        # Add download availability indicator using new emoji system
                        download_type = col.get("download_availability", "unknown")
                        if download_type == "downloadable":
                            download_icon = "💾"  # Direct download
                        elif download_type == "mpc":
                            download_icon = "🌍"  # Microsoft Planetary Computer
                        elif download_type == "gee_only":
                            download_icon = "⚙️"  # Google Earth Engine only
                        elif download_type == "hybrid":
                            if "planetarycomputer" in ctx.obj["endpoint"]:
                                download_icon = "🌍⚙️"  # Both MPC and GEE
                            else:
                                download_icon = "💾⚙️"  # Both direct and GEE
                        else:
                            download_icon = "❓"

                        status_icon = "⚠️" if col.get("deprecated", False) else "📖"
                        click.echo(
                            f"  {status_icon} {download_icon} {col['id']}: {col['title']}{deprecated_marker}"
                        )

                        # Show access links if available
                        access_links = search_client._extract_access_links(
                            col.get("_full_metadata", {})
                        )
                        if access_links:
                            for link in access_links[
                                :2
                            ]:  # Show max 2 links to avoid clutter
                                click.echo(f"          {link}")
            else:
                click.echo("❌ No collections found")
        else:
            # Regular nested search
            click.echo("🔍 Searching Nested Collections...")
            click.echo("=" * 40)

            if keyword:
                click.echo(f"Keyword: {keyword}")
            limit_display = "unlimited" if limit is None else str(limit)
            click.echo(f"Limit: {limit_display}")
            click.echo("")

            results = search_client.search_nested_collections(
                keyword=keyword, max_results=limit, show_hierarchy=True
            )

            if results:
                click.echo(f"Found {len(results)} collections:")
                click.echo("")

                for result in results:
                    deprecated_marker = (
                        " ⚠️ [DEPRECATED]" if result.get("deprecated", False) else ""
                    )

                    # Add download availability indicator using new emoji system
                    download_type = result.get("download_availability", "unknown")
                    if download_type == "downloadable":
                        download_icon = " 💾"  # Direct download
                    elif download_type == "mpc":
                        download_icon = " 🌍"  # Microsoft Planetary Computer
                    elif download_type == "gee_only":
                        download_icon = " ⚙️"  # Google Earth Engine only
                    elif download_type == "hybrid":
                        if "planetarycomputer" in ctx.obj["endpoint"]:
                            download_icon = " 🌍⚙️"  # Both MPC and GEE
                        else:
                            download_icon = " 💾⚙️"  # Both direct and GEE
                    else:
                        download_icon = " ❓"

                    status_icon = "⚠️" if result.get("deprecated", False) else "📖"
                    click.echo(
                        f"{status_icon}{download_icon} {result['id']}{deprecated_marker}"
                    )
                    click.echo(f"   Title: {result['title']}")
                    if result.get("deprecated", False) and result.get(
                        "deprecation_message"
                    ):
                        click.echo(
                            f"   ⚠️  Deprecation: {result['deprecation_message']}"
                        )
                    if result.get("download_explanation"):
                        click.echo(f"   💾 Download: {result['download_explanation']}")

                    # Show access links if available
                    access_links = search_client._extract_access_links(
                        result.get("_full_metadata", {})
                    )
                    if access_links:
                        for link in access_links[
                            :2
                        ]:  # Show max 2 links to avoid clutter
                            click.echo(f"          {link}")

                    if "hierarchy_display" in result:
                        click.echo(f"   Path: {result['hierarchy_display']}")
                        # Show catalog URL for non-root catalogs
                        if result.get("depth", 0) > 0 and "catalog_path_urls" in result:
                            catalog_path_urls = result["catalog_path_urls"]
                            if catalog_path_urls and len(catalog_path_urls) > 1:
                                # Show the URL of the direct parent catalog
                                parent_catalog_url = catalog_path_urls[-1]
                                click.echo(f"   🔗 Catalog: {parent_catalog_url}")
                    if "depth" in result:
                        click.echo(f"   Depth: {result['depth']}")
                    elif "catalog_url" in result:
                        click.echo(f"   Catalog: {result['catalog_url']}")
                    click.echo("")
            else:
                click.echo("❌ No collections found")

        logger.info("Discover command completed")

    except (MspcConnectionError, MspcQueryError) as e:
        logger.error(f"Discover command failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Discover command failed with unexpected error: {e}")
        click.echo(f"Error: Unexpected error occurred: {e}", err=True)
        sys.exit(1)


@cli.command("download-tile")
@click.option("--tile", required=True, help="MGRS tile identifier (e.g., 31TCJ)")
@click.option("--start-date", required=True, help="Start date (YYYY-MM-DD)")
@click.option("--end-date", required=True, help="End date (YYYY-MM-DD)")
@click.option(
    "--cloud", default=100.0, help="Maximum cloud cover percentage (default: 100)"
)
@click.option(
    "--output-dir",
    default="./downloads",
    help="Output directory (default: ./downloads)",
)
@click.option(
    "--assets", help="Comma-separated list of assets to download (default: all)"
)
@click.option("--parallel", default=4, help="Number of parallel downloads (default: 4)")
@click.option(
    "--naming",
    default="compact",
    type=click.Choice(["compact", "full", "date"]),
    help="Folder naming scheme (default: compact)",
)
@click.option("--overwrite", is_flag=True, help="Force redownload of existing files")
@click.option(
    "--no-resume", is_flag=True, help="Disable smart resume for partial downloads"
)
@click.option(
    "--endpoint",
    default="",
    help="STAC API endpoint (default: Microsoft Planetary Computer)",
)
def download_tile(
    tile: str,
    start_date: str,
    end_date: str,
    cloud: float,
    output_dir: str,
    assets: str | None,
    parallel: int,
    naming: str,
    overwrite: bool,
    no_resume: bool,
    endpoint: str,
) -> None:
    """Download Sentinel-2 time series for a specific MGRS tile.

    This command downloads Sentinel-2 data organized by MGRS tile with
    structured folder hierarchy. Each acquisition is stored in a separate
    subfolder based on the selected naming scheme.

    Examples:
        # Download all data for tile 31TCJ with cloud filtering
        mspc download-tile --tile 31TCJ --start-date 2024-11-01 --end-date 2024-11-30 --cloud 50

        # Download specific bands only
        mspc download-tile --tile 31TCJ --start-date 2024-11-01 --end-date 2024-11-15 --assets B04,B03,B02

        # Use full product naming
        mspc download-tile --tile 31TCJ --start-date 2024-11-01 --end-date 2024-11-15 --naming full

    Directory Structure:
        output_dir/
        └── 31TCJ/
            ├── 20241102_S2A_R008/
            │   ├── B02.tif
            │   ├── B03.tif
            │   └── B04.tif
            └── 20241107_S2B_R008/
                └── ...
    """
    try:
        # Parse assets list if provided
        assets_list = None
        if assets:
            assets_list = [asset.strip() for asset in assets.split(",")]

        # Initialize client and tile downloader
        used_endpoint = resolve_endpoint(endpoint)
        client = MspcClient(endpoint=used_endpoint)

        tile_downloader = TileDownloader(
            client=client,
            max_workers=parallel,
            overwrite=overwrite,
            resume=not no_resume,
        )

        logger.info(
            f"Starting tile download for {tile} from {start_date} to {end_date}"
        )
        logger.info(
            f"Cloud cover limit: {cloud}%, Output: {output_dir}, Naming: {naming}"
        )

        # Download tile time series
        downloaded_files = tile_downloader.download_tile_timeseries(
            tile_id=tile,
            start_date=start_date,
            end_date=end_date,
            output_dir=Path(output_dir),
            max_cloud_cover=cloud,
            assets=assets_list,
            naming_scheme=naming,
        )

        if downloaded_files:
            click.echo(
                f"✅ Successfully downloaded {len(downloaded_files)} files for tile {tile}"
            )
            click.echo(f"Files saved to: {Path(output_dir) / tile}")
        else:
            click.echo("ℹ️ No files were downloaded (no data found or all filtered out)")

    except KeyboardInterrupt:
        logger.warning("Download interrupted by user (Ctrl+C)")
        click.echo("\n⚠️  Download interrupted by user", err=True)
        sys.exit(130)  # Standard exit code for SIGINT
    except (MspcConnectionError, MspcQueryError, MspcDownloadError) as e:
        logger.error(f"Tile download failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"Tile download failed with unexpected error: {e}")
        click.echo(f"Error: Unexpected error occurred: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    cli()
