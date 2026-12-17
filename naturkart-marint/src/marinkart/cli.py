"""marinkart command line: one group per product, each with predict and postprocess."""

import sys

import click
from loguru import logger
from tqdm import tqdm

from marinkart.greenlidar.cli import greenlidar
from marinkart.helofytt.cli import helofytt
from marinkart.littoralbasseng.cli import littoralbasseng
from marinkart.postprocess.cli import main as polygons
from marinkart.sat.cli import sat


def _setup_logging(verbose: bool) -> None:
    logger.remove()
    logger.add(lambda m: tqdm.write(m, end="", file=sys.stderr), level="DEBUG" if verbose else "INFO")


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Debug logging.")
@click.version_option()
def cli(verbose: bool) -> None:
    """Marint naturkart: the marine habitat maps (airborne green lidar, Sentinel-2), helofytter and littoral basins."""
    _setup_logging(verbose)


cli.add_command(greenlidar)
cli.add_command(sat)
cli.add_command(helofytt)
cli.add_command(littoralbasseng)
cli.add_command(polygons, name="polygons")
