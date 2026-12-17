"""marinkart littoralbasseng: predict and postprocess."""

from pathlib import Path

import click

from marinkart.inference.command import parse_overlaps, predict_command
from marinkart.littoralbasseng.postprocess import DELIVERED

FILE = click.Path(exists=True, dir_okay=False, path_type=Path)


@click.group()
def littoralbasseng() -> None:
    """Littoral basins (rock pools) from the orthophoto and the terrain model, 0.5 m."""


littoralbasseng.add_command(
    predict_command("littoralbasseng", "models/littoralbasseng/50cm_v1", "data/littoralbasseng/fjoloy")
)


@littoralbasseng.command()
@click.option("--prediction", required=True, type=FILE,
              help="The predict step's littoralbasseng_littoralbasseng_raw.tif.")
@click.option("--aoi", required=True, type=FILE,
              help="Area of interest, the coastline band on land: with --clip-aoi nothing is detected outside it.")
@click.option("--output-dir", required=True, type=click.Path(file_okay=False, path_type=Path),
              help="Folder for the GeoPackages.")
@click.option("--water-mask", required=True, type=FILE,
              help="Sea polygons (one layer): never detected; their boundary is the shoreline of dist_shore.")
@click.option("--overlap", "overlap_layers", multiple=True, metavar="NAME=PATH[:LAYER]",
              help="A layer of surfaces no basin lies on (buildings, roads), repeatable; touching polygons get NAME "
                   "in fkb_overlap and leave the filtered product. A file with several layers needs :LAYER.")
@click.option("--chm", required=True, type=FILE, help="Canopy height model (m): chm_p90.")
@click.option("--dtm", type=FILE, default=None, help="Terrain model (m): dtm_median (an attribute, not a filter).")
@click.option("--strandberg", type=FILE, default=None,
              help="Strandberg (NA-TC01) polygons of the lavland map: in_strandberg.")
@click.option("--filter-strandberg/--no-filter-strandberg", default=DELIVERED["filter_strandberg"],
              show_default=True, help="Filtered: only the polygons with in_strandberg (needs --strandberg).")
@click.option("--name", default="littoralbasseng", show_default=True, help="Stem of the output files.")
@click.option("--thresholds", default=",".join(map(str, DELIVERED["thresholds"])), show_default=True,
              help="Probability thresholds (x100), comma-separated; one pair of products each.")
@click.option("--core", default=DELIVERED["core"], show_default=True,
              help="Threshold whose polygons define the core products of the lower thresholds.")
@click.option("--sigma", default=DELIVERED["sigma"], show_default=True, help="Probability smoothing (px).")
@click.option("--min-pixels", default=DELIVERED["min_pixels"], show_default=True,
              help="Sieve regions (and holes) smaller than this.")
@click.option("--clip-aoi/--no-clip-aoi", default=DELIVERED["clip_aoi"], show_default=True,
              help="Detect inside the AOI only; a polygon ends at its edge.")
@click.option("--shore-min", default=DELIVERED["shore_min"], show_default=True,
              help="Filtered: least dist_shore (m).")
@click.option("--shore-max", default=DELIVERED["shore_max"], show_default=True,
              help="Filtered: greatest dist_shore (m).")
@click.option("--chm-max", default=DELIVERED["chm_max"], show_default=True, help="Filtered: greatest chm_p90 (m).")
def postprocess(prediction, aoi, output_dir, water_mask, overlap_layers, chm, dtm, strandberg, name, thresholds,
                **options) -> None:
    """Littoral basin polygons with their attributes (<name>_ge<T>.gpkg) and the review product of the likely
    basins (<name>_ge<T>_filtered.gpkg). The defaults are the delivered run's.

    Example:

    \b
        marinkart littoralbasseng postprocess \\
        --prediction outputs/littoralbasseng/fjoloy/predict/littoralbasseng_littoralbasseng_raw.tif \\
        --aoi data/littoralbasseng/fjoloy/inputs/coast_band_50m.gpkg --output-dir outputs/littoralbasseng/fjoloy/postprocess \\
        --water-mask data/littoralbasseng/fjoloy/inputs/water_mask.gpkg \\
        --overlap bygning=data/littoralbasseng/fjoloy/inputs/buildings.gpkg \\
        --overlap veg=data/littoralbasseng/fjoloy/inputs/roads.gpkg \\
        --chm data/littoralbasseng/fjoloy/inputs/chm.tif --dtm data/littoralbasseng/fjoloy/inputs/dtm.tif \\
        --strandberg data/littoralbasseng/fjoloy/inputs/strandberg.gpkg
    """
    from marinkart.littoralbasseng.postprocess import postprocess as run

    if options["filter_strandberg"] and not strandberg:
        raise click.UsageError("--filter-strandberg needs --strandberg (or pass --no-filter-strandberg)")
    options["thresholds"] = tuple(int(t) for t in thresholds.split(","))
    run(prediction, aoi, output_dir, water_mask, parse_overlaps(overlap_layers), chm, dtm, strandberg, name,
        **options)
