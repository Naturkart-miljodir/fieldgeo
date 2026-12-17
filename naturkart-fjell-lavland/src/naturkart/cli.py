"""naturkart command line: one subcommand per pipeline step."""

import sys

import click
from loguru import logger
from tqdm import tqdm

from naturkart.nin.cli import nin
from naturkart.postprocess.cli import run as postprocess
from naturkart.postprocess.lm_cli import lm as postprocess_lm


def _setup_logging(verbose: bool) -> None:
    logger.remove()
    logger.add(lambda m: tqdm.write(m, end="", file=sys.stderr), level="DEBUG" if verbose else "INFO")


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Debug logging.")
@click.version_option()
def cli(verbose: bool) -> None:
    """NiN hovedtype mapping pipeline for fjell and lavland."""
    _setup_logging(verbose)


cli.add_command(nin)


@cli.command()
@click.option(
    "--model",
    "model_dir",
    required=True,
    type=click.Path(exists=True, file_okay=False),
    help="Model folder (model.json + head weights), e.g. models/fjell/hovedtype.",
)
@click.option(
    "--inputs",
    "inputs_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="inputs.yaml: raster path(s) per model input, main raster first, then variants.",
)
@click.option("--aoi", required=True, type=click.Path(exists=True), help="Area to predict (vector file).")
@click.option("--output-dir", required=True, type=click.Path(file_okay=False), help="Folder for the rasters.")
@click.option("--prefix", default=None, help="File name prefix [default: built from the input names].")
@click.option("--device", default="cpu", show_default=True, help="torch device, e.g. cpu or cuda.")
@click.option("--batch-size", default=1, show_default=True, help="Windows per batch.")
@click.option("--threads", type=int, default=None, help="CPU threads for torch [default: torch's choice].")
def predict(model_dir, inputs_path, aoi, output_dir, prefix, device, batch_size, threads) -> None:
    """Run a model ensemble on the input rasters of an area (1024 px windows, blended)."""
    import torch

    from naturkart.inference import run_predict

    if threads:
        torch.set_num_threads(threads)
    run_predict(model_dir, inputs_path, aoi, output_dir, device=device, batch_size=batch_size, prefix=prefix)


cli.add_command(postprocess, name="postprocess")
cli.add_command(postprocess_lm, name="postprocess-lm")
