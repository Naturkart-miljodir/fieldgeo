"""
Download-related CLI commands.
"""

import click
from pathlib import Path
from loguru import logger

from ...download import CLMSDownloader
from ..utils import configure_logging


@click.command()
@click.argument("geopackage_path", type=click.Path(exists=True))
@click.option(
    "--output", "-o", required=True, type=click.Path(), help="Output directory"
)
@click.option("--logfile", type=click.Path(), help="Log file path")
@click.option(
    "--loglevel", default="INFO", help="Log level (DEBUG, INFO, WARNING, ERROR)"
)
@click.option(
    "--max-concurrent", default=3, type=int, help="Maximum concurrent downloads"
)
def download_cli(
    geopackage_path: str,
    output: str,
    logfile: str | None,
    loglevel: str,
    max_concurrent: int,
) -> None:
    """Download datasets from geopackage metadata."""
    # Configure logging
    configure_logging(logfile, loglevel)

    logger.info(f"Starting download from {geopackage_path} to {output}")

    try:
        output_path = Path(output)
        output_path.mkdir(parents=True, exist_ok=True)

        downloader = CLMSDownloader(max_concurrent=max_concurrent)
        downloader.download_from_geopackage(
            geopackage_path=Path(geopackage_path), output_dir=output_path
        )

        logger.info("Download completed successfully")

    except Exception as e:
        logger.error(f"Error during download: {e}")
        raise click.ClickException(str(e))
