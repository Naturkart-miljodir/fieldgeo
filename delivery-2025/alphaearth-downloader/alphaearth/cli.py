"""Command-line interface for AlphaEarth dataset tool."""

import click
from pathlib import Path
from loguru import logger
import sys
from datetime import datetime

from .core import AlphaEarthClient
from .utils import (
    load_geopackage,
    setup_logging,
    parse_year_range,
    year_to_date_range,
    save_credentials,
    clear_credentials,
    load_credentials,
)


@click.group()
@click.option("--logfile", type=click.Path(), help="Log file path")
@click.option(
    "--loglevel", default="INFO", help="Log level (DEBUG, INFO, WARNING, ERROR)"
)
@click.pass_context
def cli(ctx: click.Context, logfile: str | None, loglevel: str) -> None:
    """AlphaEarth Satellite Embedding V1 Dataset Query and Download Tool."""
    ctx.ensure_object(dict)
    setup_logging(logfile, loglevel)


@cli.command()
@click.option("--project-id", help="Google Cloud project ID for Earth Engine")
@click.option(
    "--geometry",
    type=click.Path(exists=True),
    help="Path to geopackage file with geometries",
)
@click.option(
    "--point", nargs=2, type=float, help="Longitude and latitude for point query"
)
@click.option("--date", help="Single year (YYYY) - mutually exclusive with start/end")
@click.option(
    "--start-year", help="Start year (YYYY), defaults to 2017 if not specified"
)
@click.option("--end-year", help="End year (YYYY), defaults to 2024 if not specified")
@click.option(
    "--output-dir",
    type=click.Path(),
    default="./downloads",
    help="Output directory for downloads",
)
@click.option(
    "--prefix", default="alphaearth", help="Filename prefix for downloaded files"
)
@click.option(
    "--s2-grids/--numerical-grids",
    default=True,
    help="Use Sentinel-2 MGRS tile IDs when applicable (default) or always use numerical grid identifiers",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Simulate download without enqueueing to Google Drive",
)
def download(
    project_id: str | None,
    geometry: str | None,
    point: tuple[float, float] | None,
    date: str | None,
    start_year: str | None,
    end_year: str | None,
    output_dir: str,
    prefix: str,
    s2_grids: bool,
    dry_run: bool,
) -> None:
    """Download AlphaEarth satellite embeddings for specified area and time period."""

    if not geometry and not point:
        click.echo("Error: Must specify either --geometry or --point", err=True)
        sys.exit(1)

    # Validate year options
    if date and (start_year or end_year):
        click.echo(
            "Error: --date is mutually exclusive with --start-year and --end-year",
            err=True,
        )
        sys.exit(1)

    if not date and not start_year and not end_year:
        click.echo(
            "Error: Must specify --date or year range (--start-year and/or --end-year)",
            err=True,
        )
        sys.exit(1)

    try:
        # Parse year range
        if date:
            from .utils import validate_year_format

            if not validate_year_format(date):
                click.echo(
                    f"Error: Invalid year format: {date}. Must be 2017-2025", err=True
                )
                sys.exit(1)
            start_year_int = end_year_int = int(date)
        else:
            start_year_int, end_year_int = parse_year_range(start_year, end_year)

        logger.info(f"Querying years {start_year_int} to {end_year_int} (inclusive)")

        # Initialize client
        client = AlphaEarthClient(project_id)
        client.authenticate()

        # Build query
        if geometry:
            logger.info(f"Loading geometry from {geometry}")
            gdf = load_geopackage(geometry)
            query = client.filter_by_geometry(gdf)
        else:
            logger.info(f"Using point geometry: {point}")
            query = client.filter_by_geometry(list(point) if point else [])

        # Apply time filter using full year range
        start_date, end_date = year_to_date_range(start_year_int)
        if start_year_int != end_year_int:
            # Multi-year range
            _, end_date = year_to_date_range(end_year_int)

        query = query.filter_by_time(start_date, end_date)

        # Download
        output_path = Path(output_dir)
        if dry_run:
            logger.info(f"DRY-RUN: Starting download simulation to {output_path}")
        else:
            logger.info(f"Starting download to {output_path}")
        downloaded_files = query.download(output_path, prefix, s2_grids, dry_run)

        if downloaded_files:
            if dry_run:
                click.echo(
                    f"DRY-RUN: {len(downloaded_files)} files would be downloaded"
                )
                click.echo(
                    "Note: No tasks were enqueued to Google Drive (dry-run mode)"
                )
            else:
                click.echo(
                    f"Successfully initiated download of {len(downloaded_files)} files"
                )
                click.echo(
                    "Note: Files will be exported to Google Drive and require manual download"
                )
            for file_path in downloaded_files:
                click.echo(f"  - {file_path.name}")
        else:
            if dry_run:
                click.echo("DRY-RUN: No files found matching the query criteria")
            else:
                click.echo("No files found matching the query criteria")

    except Exception as e:
        logger.error(f"Download failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--project-id", help="Google Cloud project ID for Earth Engine")
def info(project_id: str | None) -> None:
    """Display information about the AlphaEarth dataset."""

    try:
        client = AlphaEarthClient(project_id)
        client.authenticate()

        click.echo("AlphaEarth Satellite Embedding V1 Dataset Information")
        click.echo("=" * 50)
        click.echo(f"Collection ID: {client.COLLECTION_ID}")
        click.echo("Spatial Resolution: 10 meters")
        click.echo("Embedding Dimensions: 64 (bands A00-A63)")
        click.echo("Temporal Coverage: 2017-2025 (annual)")
        click.echo("Global Coverage: Terrestrial land and shallow waters")
        click.echo("\nAuthentication: ✓ Connected to Google Earth Engine")

    except Exception as e:
        logger.error(f"Failed to get dataset info: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--project-id", help="Google Cloud project ID for Earth Engine")
@click.option(
    "--geometry",
    type=click.Path(exists=True),
    help="Path to geopackage file with geometries",
)
@click.option(
    "--point", nargs=2, type=float, help="Longitude and latitude for point query"
)
@click.option("--date", help="Single year (YYYY) - mutually exclusive with start/end")
@click.option(
    "--start-year", help="Start year (YYYY), defaults to 2017 if not specified"
)
@click.option("--end-year", help="End year (YYYY), defaults to 2024 if not specified")
@click.option(
    "--verbose",
    is_flag=True,
    help="Show detailed metadata including spatial extent and projection info",
)
@click.option(
    "--s2-grids/--numerical-grids",
    default=True,
    help="Use Sentinel-2 MGRS tile IDs when applicable (default) or always use numerical grid identifiers",
)
def query(
    project_id: str | None,
    geometry: str | None,
    point: tuple[float, float] | None,
    date: str | None,
    start_year: str | None,
    end_year: str | None,
    verbose: bool,
    s2_grids: bool,
) -> None:
    """Query AlphaEarth dataset and show available images without downloading."""

    if not geometry and not point:
        click.echo("Error: Must specify either --geometry or --point", err=True)
        sys.exit(1)

    # Validate year options
    if date and (start_year or end_year):
        click.echo(
            "Error: --date is mutually exclusive with --start-year and --end-year",
            err=True,
        )
        sys.exit(1)

    if not date and not start_year and not end_year:
        click.echo(
            "Error: Must specify --date or year range (--start-year and/or --end-year)",
            err=True,
        )
        sys.exit(1)

    try:
        # Parse year range
        if date:
            from .utils import validate_year_format

            if not validate_year_format(date):
                click.echo(
                    f"Error: Invalid year format: {date}. Must be 2017-2025", err=True
                )
                sys.exit(1)
            start_year_int = end_year_int = int(date)
        else:
            start_year_int, end_year_int = parse_year_range(start_year, end_year)

        logger.info(f"Querying years {start_year_int} to {end_year_int} (inclusive)")

        # Initialize client
        client = AlphaEarthClient(project_id)
        client.authenticate()

        # Build query
        if geometry:
            logger.info(f"Loading geometry from {geometry}")
            gdf = load_geopackage(geometry)
            query = client.filter_by_geometry(gdf)
        else:
            logger.info(f"Using point geometry: {point}")
            query = client.filter_by_geometry(list(point) if point else [])

        # Apply time filter using full year range
        start_date, end_date = year_to_date_range(start_year_int)
        if start_year_int != end_year_int:
            # Multi-year range
            _, end_date = year_to_date_range(end_year_int)

        query = query.filter_by_time(start_date, end_date)

        # Get collection info
        collection_info = query.collection.getInfo()
        images = collection_info.get("features", [])

        click.echo(f"Query Results: {len(images)} images found")
        click.echo("=" * 40)

        for i, feature in enumerate(images):
            image_id = feature["id"]
            props = feature.get("properties", {})

            # Extract date info
            time_start = props.get("system:time_start")
            if time_start:
                date_str = datetime.fromtimestamp(time_start / 1000).strftime(
                    "%Y-%m-%d"
                )
            else:
                date_str = "Unknown"

            click.echo(f"{i + 1:2d}. {image_id}")
            click.echo(f"    Date: {date_str}")

            if verbose:
                # Get detailed metadata for this image
                try:
                    detailed_metadata = query.get_detailed_metadata(image_id)
                    formatted_metadata = query.format_verbose_metadata(
                        detailed_metadata, s2_grids
                    )
                    click.echo(formatted_metadata)
                except Exception as e:
                    logger.warning(
                        f"Could not retrieve detailed metadata for {image_id}: {e}"
                    )
                    click.echo(f"    Metadata Error: {e}")
            else:
                # Show embedding bands info (current behavior)
                bands = props.get("system:band_names", [])
                if bands:
                    click.echo(f"    Bands: {len(bands)} embedding dimensions")

            click.echo()

    except Exception as e:
        logger.error(f"Query failed: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--project-id", help="Google Cloud project ID for Earth Engine")
@click.option(
    "--service-account-email", help="Service account email for authentication"
)
@click.option(
    "--private-key-file",
    type=click.Path(exists=True),
    help="Path to service account private key JSON file",
)
@click.option(
    "--oauth", is_flag=True, help="Use OAuth authentication instead of service account"
)
@click.option("--clear", is_flag=True, help="Clear existing credentials")
def login(
    project_id: str | None,
    service_account_email: str | None,
    private_key_file: str | None,
    oauth: bool,
    clear: bool,
) -> None:
    """Configure Google Earth Engine authentication credentials."""

    if clear:
        clear_credentials()
        click.echo("Credentials cleared successfully")
        return

    # Check existing credentials
    existing_creds = load_credentials()

    try:
        if oauth or (not service_account_email and not private_key_file):
            # OAuth authentication flow
            import ee

            # Prompt for project ID if not provided
            if not project_id and not existing_creds.get("project_id"):
                project_id = click.prompt("Enter your Google Cloud project ID")
            elif not project_id:
                project_id = existing_creds["project_id"]

            click.echo("Starting OAuth authentication...")
            click.echo("This will open a browser window for authentication.")

            # Trigger OAuth flow
            ee.Authenticate()
            ee.Initialize(project=project_id)

            # Save project ID
            save_credentials(project_id=project_id)

            click.echo("✓ OAuth authentication successful")
            click.echo(f"✓ Project ID saved: {project_id}")

        else:
            # Service account authentication
            if not service_account_email:
                service_account_email = click.prompt("Enter service account email")

            if not private_key_file:
                private_key_file = click.prompt(
                    "Enter path to private key JSON file", type=click.Path(exists=True)
                )

            if not project_id and not existing_creds.get("project_id"):
                project_id = click.prompt("Enter Google Cloud project ID")
            elif not project_id:
                project_id = existing_creds["project_id"]

            # Test authentication
            import ee

            credentials_obj = ee.ServiceAccountCredentials(
                service_account_email, private_key_file
            )
            ee.Initialize(credentials=credentials_obj, project=project_id)

            # Save credentials
            save_credentials(
                project_id=project_id,
                service_account_email=service_account_email,
                private_key_file=private_key_file,
            )

            click.echo("✓ Service account authentication successful")
            click.echo(f"✓ Project ID saved: {project_id}")
            click.echo(f"✓ Service account saved: {service_account_email}")
            click.echo(f"✓ Private key file saved: {private_key_file}")

    except Exception as e:
        logger.error(f"Authentication failed: {e}")
        click.echo(f"Error: Authentication failed - {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--project-id", help="Google Cloud project ID for Earth Engine")
@click.option("--running", is_flag=True, help="Show only running export tasks")
@click.option("--completed", is_flag=True, help="Show only completed export tasks")
@click.option(
    "--all", "show_all", is_flag=True, help="Show all recent export tasks (default)"
)
@click.option(
    "--limit", default=10, help="Maximum number of tasks to show (default: 10)"
)
def status(
    project_id: str | None,
    running: bool,
    completed: bool,
    show_all: bool,
    limit: int,
) -> None:
    """Check status of Google Earth Engine export tasks."""

    # Default to --all if no specific filter is provided
    if not running and not completed:
        show_all = True

    try:
        # Initialize client
        client = AlphaEarthClient(project_id)
        client.authenticate()

        # Import ee here since we need authentication first
        import ee

        # Get task list
        logger.info("Fetching export task status...")
        tasks = ee.batch.Task.list()

        if not tasks:
            click.echo("No export tasks found.")
            return

        # Filter tasks based on options
        filtered_tasks = []
        for task in tasks[: limit * 3]:  # Get more to account for filtering
            task_info = task.status()
            state = task_info.get("state", "UNKNOWN")

            # Check if this is an alphaearth export
            description = task_info.get("description", "")
            if "alphaearth_export" not in description:
                continue

            if show_all:
                filtered_tasks.append((task, task_info))
            elif running and state in ["READY", "RUNNING"]:
                filtered_tasks.append((task, task_info))
            elif completed and state in ["COMPLETED", "FAILED", "CANCELLED"]:
                filtered_tasks.append((task, task_info))

            if len(filtered_tasks) >= limit:
                break

        if not filtered_tasks:
            filter_desc = (
                "running" if running else "completed" if completed else "recent"
            )
            click.echo(f"No {filter_desc} AlphaEarth export tasks found.")
            return

        # Display results
        click.echo(f"AlphaEarth Export Tasks ({len(filtered_tasks)} found)")
        click.echo("=" * 60)

        for i, (task, task_info) in enumerate(filtered_tasks, 1):
            state = task_info.get("state", "UNKNOWN")
            description = task_info.get("description", "Unknown")
            creation_time = task_info.get("creation_timestamp_ms", 0)
            update_time = task_info.get("update_timestamp_ms", 0)

            # Format timestamps
            if creation_time:
                from datetime import datetime

                creation_dt = datetime.fromtimestamp(creation_time / 1000)
                creation_str = creation_dt.strftime("%Y-%m-%d %H:%M:%S")
            else:
                creation_str = "Unknown"

            if update_time and update_time != creation_time:
                update_dt = datetime.fromtimestamp(update_time / 1000)
                update_str = update_dt.strftime("%Y-%m-%d %H:%M:%S")
            else:
                update_str = creation_str

            # Status emoji
            status_emoji = {
                "READY": "⏸️ ",
                "RUNNING": "🟡",
                "COMPLETED": "✅",
                "FAILED": "❌",
                "CANCELLED": "⏹️ ",
            }.get(state, "❓")

            click.echo(f"\n{i:2d}. {description}")
            click.echo(f"    Status: {status_emoji} {state}")
            click.echo(f"    Created: {creation_str}")
            if update_str != creation_str:
                click.echo(f"    Updated: {update_str}")

            # Show additional info for running tasks
            if state == "RUNNING":
                progress = task_info.get("progress", 0)
                if progress > 0:
                    click.echo(f"    Progress: {progress:.1f}%")

            # Show error for failed tasks
            elif state == "FAILED":
                error_message = task_info.get("error_message", "Unknown error")
                click.echo(f"    Error: {error_message}")

            # Show destination for completed tasks
            elif state == "COMPLETED":
                click.echo(
                    "    ✓ Ready for download from Google Drive folder 'alphaearth_exports'"
                )

        # Summary
        click.echo(f"\n{'─' * 60}")
        if running:
            click.echo(
                "💡 Tip: Check Google Drive 'alphaearth_exports' folder when tasks complete"
            )
        elif completed:
            click.echo(
                "💡 Tip: Download files from Google Drive 'alphaearth_exports' folder"
            )
        else:
            running_count = sum(
                1
                for _, info in filtered_tasks
                if info.get("state") in ["READY", "RUNNING"]
            )
            completed_count = sum(
                1 for _, info in filtered_tasks if info.get("state") == "COMPLETED"
            )
            if running_count > 0:
                click.echo(f"📊 {running_count} running, {completed_count} completed")
                click.echo("💡 Use --running or --completed to filter results")
            else:
                click.echo(
                    "💡 All tasks completed. Check Google Drive 'alphaearth_exports' folder"
                )

    except Exception as e:
        logger.error(f"Failed to get task status: {e}")
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    cli()
