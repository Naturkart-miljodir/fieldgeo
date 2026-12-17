"""The ``predict`` command of the raster products (sat, helofytt, littoralbasseng): one model folder, one area."""

from pathlib import Path

import click


def predict_command(product: str, model: str, area: str) -> click.Command:
    """``marinkart <product> predict``; ``model`` and ``area`` name the delivered model and example in the help."""

    @click.command(name="predict")
    @click.option("--model", "model_dir", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path),
                  help=f"Model folder (model.json + weights), e.g. {model}.")
    @click.option("--inputs", "inputs_path", required=True,
                  type=click.Path(exists=True, dir_okay=False, path_type=Path),
                  help="inputs.yaml: one raster per model input, relative to the file (the first sets the CRS).")
    @click.option("--aoi", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
                  help="Area to predict (vector file).")
    @click.option("--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path),
                  help="Folder for the prediction rasters.")
    @click.option("--prefix", default=None, help="File name prefix [default: the model's name].")
    @click.option("--device", default="cpu", show_default=True, help="torch device, e.g. cpu or cuda.")
    @click.option("--batch-size", default=1, show_default=True, help="Windows per batch.")
    @click.option("--threads", type=int, default=None, help="CPU threads for torch [default: torch's choice].")
    def predict(model_dir, inputs_path, aoi, output_dir, prefix, device, batch_size, threads) -> None:
        import torch

        from marinkart.inference.predict import run_predict

        if threads:
            torch.set_num_threads(threads)
        with torch.inference_mode():
            run_predict(model_dir, inputs_path, aoi, output_dir, device=device, batch_size=batch_size, prefix=prefix)

    predict.help = (
        f"Run the {product} model on the input rasters of an area: windows on the model's lattice, the members "
        f"averaged, one set of rasters per output head.\n\nExample:\n\n\b\n"
        f"    marinkart {product} predict --model {model} \\\n"
        f"        --inputs {area}/inputs/inputs.yaml --aoi {area}/aoi_predict.gpkg \\\n"
        f"        --output-dir outputs/{product}/{Path(area).name}/predict"
    )
    return predict


def parse_overlaps(values: tuple[str, ...]) -> dict[str, str]:
    """NAME=PATH[:LAYER] pairs of ``--overlap`` -> {name: 'path[:layer]'}."""
    from marinkart.detections import split_layer

    out = {}
    for v in values:
        name, sep, path = v.partition("=")
        if not sep or not name or not path:
            raise click.BadParameter(f"{v!r}: expected NAME=PATH[:LAYER]", param_hint="--overlap")
        try:
            split_layer(path)
        except FileNotFoundError:
            raise click.BadParameter(f"{path} does not exist", param_hint="--overlap") from None
        out[name] = path
    return out
