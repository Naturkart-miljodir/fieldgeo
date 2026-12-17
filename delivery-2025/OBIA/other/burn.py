from pathlib import Path

import click
import rasterio as rio
import yaml
from loguru import logger
from nested_lookup import nested_lookup
from tqdm import tqdm

from fjelz.config_parser import get_dataloader


@click.command()
@click.option(
    "-c",
    "--config-path",
    default="configs/burn_config.yaml",
    help="Path to the burn config file (default: configs/burn_config.yaml).",
)
@click.option(
    "-o",
    "--output-path",
    required=True,
    help="Path to save the burned prediction raster.",
)
def burn(config_path, output_path):
    """Burn infrastructure values into prediction raster.

    Burns infrastructure classes into the first band of predictions:
    - Infrastructure value 1 -> pred band 1 value 98
    - Infrastructure value 2 -> pred band 1 value 99
    """
    # Load config
    with open(config_path) as file:
        config = yaml.safe_load(file)

    # Get dataloader
    dataloader = get_dataloader(config_path, mode="pred")

    # Get pred raster path from config using nested_lookup
    pred_raster_path = nested_lookup("raster_path", config["pred_dataset"])[0]

    # Open the prediction raster to get profile
    with rio.open(pred_raster_path) as src:
        profile = src.profile.copy()
        transform = src.transform
        width = src.width
        height = src.height
        descriptions = src.descriptions

    # Create output raster with same profile
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create empty output raster
    logger.info(f"Creating output raster at {output_path}")
    profile["BIGTIFF"] = "YES"
    with rio.open(output_path, "w", **profile) as dst:
        dst.descriptions = descriptions

    # Process batches
    logger.info("Processing batches and burning infrastructure into predictions")
    for batch in tqdm(dataloader, desc="Burning batches"):
        # Get pred and infra tensors from batch
        pred = batch["pred"]  # Shape: (batch_size, bands, height, width)
        infra = batch["infra"]  # Shape: (batch_size, bands, height, width)

        # Burn infrastructure into first band of predictions
        # Where infra == 1, set pred band 0 to 98
        # Where infra == 2, set pred band 0 to 99
        # Only update where pred band 0 is not 255
        not_255 = pred[:, 0] != 255
        mask_1 = (infra[:, 0] == 1) & not_255
        mask_2 = (infra[:, 0] == 2) & not_255
        pred[:, 0][mask_1] = 98
        pred[:, 0][mask_2] = 99

        # Unpack batch and write each sample
        for i, index in enumerate(batch["index"]):
            window = dataloader.sampler.windows[index]

            # Get the window bounds from the polygon geometry
            bounds = window["poly"].bounds
            rio_window = rio.windows.from_bounds(*bounds, transform=transform)
            rio_window = rio_window.round_lengths()

            # Clip window to raster bounds
            dataset_window = rio.windows.Window(0, 0, width, height)
            try:
                rio_window = rio_window.intersection(dataset_window)
            except rio.errors.WindowError:
                logger.warning(f"Window {index} outside raster bounds, skipping...")
                continue

            # Convert tensor to numpy and write to raster
            pred_sample = pred[i].cpu().numpy().astype(profile["dtype"])

            # Write to output raster
            with rio.open(output_path, "r+") as dst:
                dst.write(pred_sample, window=rio_window)

    logger.success(f"Burned predictions saved to {output_path}")


if __name__ == "__main__":
    burn()
