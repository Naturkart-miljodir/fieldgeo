"""
Query-related CLI commands.
"""

import click
from pathlib import Path
from loguru import logger

from ...clms import CLMSClient
from ..utils import configure_logging, display_dataset_info


@click.group()
@click.option("--logfile", type=click.Path(), help="Log file path")
@click.option(
    "--loglevel", default="INFO", help="Log level (DEBUG, INFO, WARNING, ERROR)"
)
@click.pass_context
def query_cli(ctx: click.Context, logfile: str | None, loglevel: str) -> None:
    """Query CLMS datasets and prepare download metadata."""
    # Configure logging
    configure_logging(logfile, loglevel)

    # Store common options in context
    ctx.ensure_object(dict)
    ctx.obj["loglevel"] = loglevel


@query_cli.command()
@click.option("--search", "-s", help="Search term for datasets")
@click.option("--country", "-c", help="Country code (e.g., NO for Norway)")
@click.option(
    "--display-urls",
    default=5,
    type=int,
    help="Number of direct download URLs to display per dataset (default: 0, disabled)",
)
@click.pass_context
def find(
    ctx: click.Context, search: str | None, country: str | None, display_urls: int
) -> None:
    """Find available datasets."""
    logger.info("Searching for CLMS datasets...")

    client = CLMSClient()

    try:
        datasets = client.search_datasets(search_term=search, country=country)

        if not datasets:
            logger.warning("No datasets found matching your criteria")
            return

        logger.info(f"Found {len(datasets)} datasets:")
        for i, dataset in enumerate(datasets, 1):
            # Add extra spacing before each dataset except the first one
            if i > 1:
                click.echo()
                click.echo()
            display_dataset_info(i, dataset)

            # Display direct download URLs if requested
            if display_urls > 0:
                try:
                    # Query features for this dataset to get download URLs
                    features_result = client.query_dataset(dataset_uid=dataset["uid"])
                    if features_result:
                        from ..utils import display_feature_urls

                        # query_dataset returns list[dict] when return_details=False (default)
                        features = (
                            features_result
                            if isinstance(features_result, list)
                            else features_result[0]
                        )
                        display_feature_urls(features, display_urls)
                except Exception as e:
                    logger.debug(
                        f"Could not retrieve URLs for dataset {dataset['uid']}: {e}"
                    )

    except Exception as e:
        logger.error(f"Error searching datasets: {e}")
        raise click.ClickException(str(e))


@query_cli.command()
@click.argument("dataset_uid")
@click.option(
    "--output", "-o", required=True, type=click.Path(), help="Output geopackage file"
)
@click.option("--country", "-c", help="Country code (e.g., NO for Norway)")
@click.option("--bbox", help='Bounding box as "minx,miny,maxx,maxy"')
@click.option("--start-date", help="Start date (YYYY-MM-DD)")
@click.option("--end-date", help="End date (YYYY-MM-DD)")
@click.option(
    "--display-urls",
    default=10,
    type=int,
    help="Number of direct download URLs to display (default: 10, 0 to disable)",
)
@click.pass_context
def query(
    ctx: click.Context,
    dataset_uid: str,
    output: str,
    country: str | None,
    bbox: str | None,
    start_date: str | None,
    end_date: str | None,
    display_urls: int,
) -> None:
    """Query specific dataset and save metadata to geopackage."""
    logger.info(f"Querying dataset {dataset_uid}...")

    client = CLMSClient()

    try:
        # Parse bounding box if provided
        bbox_coords = None
        if bbox:
            bbox_coords = [float(x) for x in bbox.split(",")]
            if len(bbox_coords) != 4:
                raise ValueError(
                    "Bounding box must have 4 coordinates: minx,miny,maxx,maxy"
                )

        # Get dataset information and display it
        dataset_info = client.get_dataset_info(dataset_uid)
        display_dataset_info(1, dataset_info)

        # Query dataset features
        features_result = client.query_dataset(
            dataset_uid=dataset_uid,
            country=country,
            bbox=bbox_coords,
            start_date=start_date,
            end_date=end_date,
        )

        if not features_result:
            logger.warning("No features found for the specified dataset and filters")
            return

        # query_dataset returns list[dict] when return_details=False (default)
        features = (
            features_result if isinstance(features_result, list) else features_result[0]
        )

        # Display direct download URLs if requested
        if display_urls > 0:
            from ..utils import display_feature_urls

            display_feature_urls(features, display_urls)

        # Save to geopackage
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        client.save_to_geopackage(features, output_path)

    except Exception as e:
        logger.error(f"Error querying dataset: {e}")
        raise click.ClickException(str(e))
