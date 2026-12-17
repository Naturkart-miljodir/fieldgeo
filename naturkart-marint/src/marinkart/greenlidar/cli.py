"""marinkart greenlidar: prepare, predict and postprocess (habitat maps) from classified airborne green lidar."""

from pathlib import Path

import click

# The delivered habitat rule (marinkart.greenlidar.habitat.RULE); repeated here so --help needs no heavy import.
RULE = {"habitat_depth": 8.0, "no_signal_depth": 10.0, "sediment_depth": 15.0, "max_depth": 30.0,
        "eelgrass_min_veg": 0.7, "sigma": 2.0, "despeckle": 25}


def read_inputs(path: Path) -> dict:
    """inputs.yaml with its file entries resolved against its folder; ``clouds`` may hold glob patterns."""
    import yaml

    spec = yaml.safe_load(path.read_text())
    base = path.parent
    files = []
    for entry in spec["clouds"]:
        hits = sorted(base.glob(entry)) if any(c in entry for c in "*?[") else [base / entry]
        if not hits or not all(h.exists() for h in hits):
            raise click.ClickException(f"{path}: no point cloud for {entry!r}")
        files += hits
    spec["clouds"] = files
    for key in ("intensity_table", "depth"):
        if spec.get(key):
            spec[key] = base / spec[key]
    return spec


@click.group()
def greenlidar() -> None:
    """Substrate and vegetation from classified airborne green lidar (model marine_v5_final), and habitat maps."""


@greenlidar.command()
@click.option("--inputs", "inputs_path", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="inputs.yaml: clouds, bottom_classes, and optionally epsg, rgb_bits, intensity_table, "
                   "seabed_classes + surface_class (for depth.tif), window_origin.")
@click.option("--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path),
              help="New folder for the prepared points.")
@click.option("--margin", default=20.0, show_default=True, help="Points kept within this distance of a bottom cell (m).")
def prepare(inputs_path: Path, output_dir: Path, margin: float) -> None:
    """The model's input from the point clouds: bottom cells, features, 500 m tiles in EPSG:25833.

    Example:

    \b
        marinkart greenlidar prepare --inputs data/greenlidar/runde/inputs/inputs.yaml \\
            --output-dir outputs/greenlidar/runde/prepared
    """
    import json

    from marinkart.greenlidar.points import prepare as run

    spec = read_inputs(inputs_path)
    table = json.loads(spec["intensity_table"].read_text()) if spec.get("intensity_table") else None
    run(spec["clouds"], output_dir, [int(c) for c in spec["bottom_classes"]], epsg=spec.get("epsg"), margin=margin,
        table=table, rgb_bits=spec.get("rgb_bits"), seabed=spec.get("seabed_classes"),
        surface=spec.get("surface_class"), window_origin=spec.get("window_origin"))


@greenlidar.command()
@click.option("--model", "model_dir", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="The model folder (model.json + weights).")
@click.option("--prepared", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Output folder of greenlidar prepare.")
@click.option("--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path),
              help="Folder for the probability and class rasters.")
@click.option("--aoi", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              help="Predict only the bottom cells in this area (vector file) [default: all].")
@click.option("--origin", type=float, nargs=2, default=None,
              help="Window lattice origin x y (EPSG:25833) [default: prepare's window_origin, else from the cells].")
@click.option("--device", default="cpu", show_default=True, help="torch device, e.g. cpu or cuda.")
@click.option("--threads", type=int, default=None, help="CPU threads for torch [default: torch's choice].")
def predict(model_dir: Path, prepared: Path, output_dir: Path, aoi: Path | None, origin, device: str,
            threads: int | None) -> None:
    """1 m substrate and vegetation probabilities (32 m windows, blended).

    Example:

    \b
        marinkart greenlidar predict --model models/greenlidar/marine_v5_final \\
            --prepared outputs/greenlidar/runde/prepared --aoi data/greenlidar/runde/aoi_predict.gpkg \\
            --output-dir outputs/greenlidar/runde/maps
    """
    import torch

    from marinkart.greenlidar.predict import predict as run

    if threads:
        torch.set_num_threads(threads)
    with torch.inference_mode():
        run(prepared, model_dir, output_dir, origin=tuple(origin) if origin else None, device=device, aoi=aoi)


@greenlidar.command()
@click.option("--maps", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Output folder of greenlidar predict.")
@click.option("--depth", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="Water depth raster (m, positive down): the survey's own, or prepare's depth.tif.")
@click.option("--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path),
              help="Folder for the habitat rasters and polygons.")
@click.option("--aoi", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=None,
              help="Map only inside this area (vector file) [default: everywhere the maps and depth reach].")
@click.option("--habitat-depth", default=RULE["habitat_depth"], show_default=True,
              help="Every habitat class to this depth (m, 9 m mean).")
@click.option("--no-signal-depth", default=RULE["no_signal_depth"], show_default=True,
              help="NO_SIGNAL from this depth where not sediment; nothing but sediment in between (m).")
@click.option("--sediment-depth", default=RULE["sediment_depth"], show_default=True,
              help="SEDIMENT to this depth, NO_SIGNAL everywhere beyond (m).")
@click.option("--max-depth", default=RULE["max_depth"], show_default=True, help="Nothing mapped deeper (m).")
@click.option("--eelgrass-min-veg", default=RULE["eelgrass_min_veg"], show_default=True,
              help="Eelgrass only where P(vegetation) is at least this; below, its share goes to SEDIMENT.")
@click.option("--sigma", default=RULE["sigma"], show_default=True,
              help="Gaussian smoothing of the probabilities (cells).")
@click.option("--despeckle", default=RULE["despeckle"], show_default=True,
              help="Smallest region (cells): smaller ones merge into a neighbour or, if they cannot, get no class.")
def postprocess(maps: Path, depth: Path, output_dir: Path, aoi: Path | None, habitat_depth: float,
                no_signal_depth: float, sediment_depth: float, max_depth: float, eelgrass_min_veg: float,
                sigma: float, despeckle: int) -> None:
    """Habitat classes (sediment, eelgrass, brown algae, no recoverable signal) as rasters and polygons, and the same
    split by substrate.

    Example:

    \b
        marinkart greenlidar postprocess --maps outputs/greenlidar/runde/maps \\
            --depth data/greenlidar/runde/inputs/depth.tif --aoi data/greenlidar/runde/aoi_predict.gpkg \\
            --output-dir outputs/greenlidar/runde/habitat
    """
    from marinkart.greenlidar.habitat import postprocess as run

    rule = {"habitat_depth": habitat_depth, "no_signal_depth": no_signal_depth, "sediment_depth": sediment_depth,
            "max_depth": max_depth, "eelgrass_min_veg": eelgrass_min_veg, "sigma": sigma, "despeckle": despeckle}
    run(maps, depth, output_dir, rule=rule, aoi=aoi)
