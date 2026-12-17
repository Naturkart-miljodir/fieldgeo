"""marinkart sat: predict and postprocess."""

from pathlib import Path

import click
from loguru import logger

from marinkart.inference.command import predict_command

FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group()
def sat() -> None:
    """Satellite habitat map: substrate and vegetation from Sentinel-2, AlphaEarth and bathymetry, 10 m."""


sat.add_command(predict_command("sat", "models/sat/subveg_ensemble", "data/sat/hamaroy"))


@sat.command()
@click.option("--predictions", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path),
              help="Output folder of sat predict.")
@click.option("--prefix", default="sat_subveg", show_default=True, help="File name prefix of the predictions.")
@click.option("--rule", type=click.Choice(["B", "C"]), default="C", show_default=True,
              help="Merge rule: C (delivered) counts eelgrass predicted on hard bottom as brown algae, B keeps it.")
@click.option("--aoi", required=True, type=FILE, help="The sea to map (vector file): the polygons are clipped to it.")
@click.option("--tiles", required=True, type=FILE,
              help="Processing tiles (vector file): one tile over the area, or a grid such as SSB 5 km.")
@click.option("--tile-id-column", default="tile_id", show_default=True, help="Id column of --tiles.")
@click.option("--burn-layer", type=FILE, default=None,
              help="Polygons burned in as their class_id after the smoothing. The delivery burned FKB floating "
              "docks in as ANTHRO; FKB is not part of this repository, so the examples have none. Without it ANTHRO "
              "is never mapped.")
@click.option("--burn-where", default=None, help="OGR SQL filter on --burn-layer, e.g. \"role = 'burn'\".")
@click.option("--config", "config", default="configs/postprocess/sat_t19.yaml", show_default=True, type=FILE,
              help="marinkart polygons options (the delivered scenario T19).")
@click.option("--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path),
              help="Folder for habitat_raw.tif, habitat_polygons.gpkg and the per-tile work files.")
@click.option("--workers", default=4, show_default=True, help="Parallel tiles.")
def postprocess(predictions, prefix, rule, aoi, tiles, tile_id_column, burn_layer, burn_where, config, output_dir,
                workers) -> None:
    """Merge the substrate and vegetation heads into the habitat raster (habitat_raw.tif, the ``marint`` classes)
    and turn it into polygons with ``marinkart polygons run --config <config>`` (habitat_polygons.gpkg).

    Example:

    \b
        marinkart sat postprocess --predictions outputs/sat/hamaroy/predict \\
            --aoi data/sat/hamaroy/postprocess/sea.gpkg --tiles data/sat/hamaroy/postprocess/tile.gpkg \\
            --output-dir outputs/sat/hamaroy/postprocess
    """
    from marinkart.postprocess.cli import main as polygons
    from marinkart.sat.habitat import habitat_raw

    raw = habitat_raw(predictions / f"{prefix}_substrate_raw.tif", predictions / f"{prefix}_vegetation_raw.tif",
                      output_dir / "habitat_raw.tif", rule)
    args = ["run", "--config", str(config), "--raster", str(raw), "--aoi", str(aoi), "--tiles", str(tiles),
            "--tile-id-column", tile_id_column, "--output-dir", str(output_dir / "polygons_work"),
            "--output", str(output_dir / "habitat_polygons.gpkg"), "--workers", str(workers)]
    if burn_layer:
        args += ["--burn-layer", str(burn_layer)] + (["--burn-where", burn_where] if burn_where else [])
    logger.info("marinkart polygons " + " ".join(args))
    polygons.main(args=args, standalone_mode=False)
