"""marinkart helofytt: predict and postprocess."""

from pathlib import Path

import click

from marinkart.helofytt.postprocess import DELIVERED
from marinkart.inference.command import parse_overlaps, predict_command

FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group()
def helofytt() -> None:
    """Helofytter (reed beds) from the orthophoto and the terrain models, 0.5 m."""


helofytt.add_command(predict_command("helofytt", "models/helofytt/v2", "data/helofytt/lindesnes"))


@helofytt.command()
@click.option("--prediction", required=True, type=FILE, help="The predict step's helofytt_helofytt_raw.tif.")
@click.option("--aoi", required=True, type=FILE,
              help="Area of interest: windows outside it are skipped; in_aoi records whether a polygon touches it.")
@click.option("--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path),
              help="Folder for the GeoPackages.")
@click.option("--water-mask", required=True, type=FILE,
              help="Sea polygons (one layer); their boundary is the shoreline of dist_shore.")
@click.option("--overlap", "overlap_layers", multiple=True, metavar="NAME=PATH[:LAYER]",
              help="A layer of surfaces no reed bed lies on (buildings, roads), repeatable; touching polygons get "
                   "NAME in fkb_overlap and leave the filtered product. A file with several layers needs :LAYER.")
@click.option("--chm", required=True, type=FILE, help="Canopy height model (m): chm_p50.")
@click.option("--dtm", type=FILE, default=None, help="Terrain model (m): dtm_median and the --max-elevation drop.")
@click.option("--name", default="helofytt", show_default=True, help="Stem of the output files.")
@click.option("--threshold", default=DELIVERED["threshold"], show_default=True,
              help="Smoothed probability (x100) a pixel must reach.")
@click.option("--sigma", default=DELIVERED["sigma"], show_default=True, help="Probability smoothing (px).")
@click.option("--min-pixels", default=DELIVERED["min_pixels"], show_default=True,
              help="Sieve regions (and holes) smaller than this.")
@click.option("--max-elevation", default=DELIVERED["max_elevation"], show_default=True,
              help="Drop polygons whose median DTM is above this (m). Needs --dtm.")
@click.option("--shore-max", default=DELIVERED["shore_max"], show_default=True,
              help="Filtered: greatest |dist_shore| (m).")
@click.option("--area-max", default=DELIVERED["area_max"], show_default=True, help="Filtered: greatest area (m2).")
@click.option("--chm-max", default=DELIVERED["chm_max"], show_default=True, help="Filtered: greatest chm_p50 (m).")
def postprocess(prediction, aoi, output_dir, water_mask, overlap_layers, chm, dtm, name, **options) -> None:
    """Helofytt polygons with their attributes (<name>_ge<T>.gpkg) and the likely reed beds among them
    (<name>_ge<T>_filtered.gpkg). The defaults are the delivered run's.

    Example:

    \b
        marinkart helofytt postprocess --prediction outputs/helofytt/lindesnes/predict/helofytt_helofytt_raw.tif \\
        --aoi data/helofytt/lindesnes/inputs/coast_band_50m.gpkg --output-dir outputs/helofytt/lindesnes/postprocess \\
        --water-mask data/helofytt/lindesnes/inputs/water_mask.gpkg \\
        --overlap bygning=data/helofytt/lindesnes/inputs/buildings.gpkg \\
        --overlap veg=data/helofytt/lindesnes/inputs/roads.gpkg \\
        --chm data/helofytt/lindesnes/inputs/chm.tif --dtm data/helofytt/lindesnes/inputs/dtm.tif
    """
    from marinkart.helofytt.postprocess import postprocess as run

    run(prediction, aoi, output_dir, water_mask, parse_overlaps(overlap_layers), chm, dtm, name, **options)
