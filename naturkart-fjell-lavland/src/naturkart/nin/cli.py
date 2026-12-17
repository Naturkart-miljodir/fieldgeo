"""`naturkart nin`: NiN mapping data -> training labels (harmonize, combine, ml-dataset), expert reviews."""

from __future__ import annotations

from pathlib import Path

import click
import yaml
from loguru import logger

from naturkart.nin.combine import combine_datasets
from naturkart.nin.config_validator import ConfigValidator
from naturkart.nin.file_utils import save_geodataframe
from naturkart.nin.harmonizer import DatasetHarmonizer, save_report
from naturkart.nin.ml_dataset import create_ml_dataset
from naturkart.nin.negative_labels import harmonize_negative_labels
from naturkart.nin.raw_sources import load_raw_sources, parse_raw_sources
from naturkart.nin.review_create import create_review
from naturkart.nin.review_ingest import ingest_review


def _verbose() -> bool:
    """The top-level -v/--verbose flag."""
    return bool(click.get_current_context().find_root().params.get("verbose", False))


@click.group()
def nin() -> None:
    """NiN mapping data -> training labels, in three steps.

    \b
    Run the steps in this order:
      1. harmonize   once per source config (configs/nin/datasets/)
      2. combine     all harmonized datasets into one
      3. ml-dataset  training labels from a recipe: one-hot hovedtyper (configs/nin/ml_datasets/) or ordinal
                     LM levels (data/fjell/lm/lm_recipe.yaml)

    Expert reviews (nin review create / ingest) are made from the harmonized
    data; combine applies them (--reviews-dir).

    Paths in the configs are relative to the directory you run from (the repo root).
    """


@nin.command("harmonize")
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Write to this directory instead of the config's processed_save_path directory.",
)
@click.option("--validate-only", is_flag=True, help="Only validate the config, process nothing.")
def dataset(config_path: Path, output_dir: Path | None, validate_only: bool) -> None:
    """Harmonize one raw source dataset described by CONFIG_PATH.

    Reads the raw files the config lists, maps columns, filters, converts NiN 2.3
    codes to NiN 3.0 and resolves codes to hovedtype level. Writes a GeoParquet
    file in the common output schema and a JSON report of every step next to it.
    A config with `label_type: negative` (expert-rejected model predictions) is
    harmonized into the same schema, without a report.
    """
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    negative = config.get("label_type") == "negative"
    if negative:
        missing = [k for k in ("dataset_id", "input_files", "processed_save_path") if k not in config]
        if missing:
            raise click.ClickException(f"Config {config_path} misses required fields: {missing}")
    else:
        result = ConfigValidator().validate_config(config, config_path)
        for warning in result.warnings:
            logger.warning(warning)
        if not result.is_valid:
            raise click.ClickException(
                f"Config validation failed for {config_path}:\n" + "\n".join(f"  - {e}" for e in result.errors)
            )
    if validate_only:
        logger.info(f"{config_path}: configuration is valid")
        return

    output_path = Path(config["processed_save_path"])
    if output_dir is not None:
        output_path = output_dir / output_path.name

    if negative:
        save_geodataframe(harmonize_negative_labels(config), output_path)
        return
    gdf = load_raw_sources(parse_raw_sources(config), verbose=True)
    harmonizer = DatasetHarmonizer()
    result_gdf = harmonizer.harmonize_dataset_from_config(gdf=gdf, config=config, verbose=_verbose())
    save_geodataframe(result_gdf, output_path)
    save_report(harmonizer.report, output_path.with_name(f"{output_path.stem}_report.json"))


@nin.command("combine")
@click.option(
    "--harmonized-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=Path("outputs/nin/harmonized"),
    show_default=True,
    help="Directory searched recursively for harmonized .parquet files.",
)
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("outputs/nin/combined/nin_combined.parquet"),
    show_default=True,
    help="Combined dataset to write.",
)
@click.option(
    "--reviews-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=None,
    help="Expert review verdicts to apply (<dir>/<review>/verdicts.parquet). Without it no verdicts "
    "are applied and batches flagged requires_review are left out.",
)
def combine(harmonized_dir: Path, output_path: Path, reviews_dir: Path | None) -> None:
    """Combine all harmonized datasets into one dataset."""
    combined = combine_datasets(harmonized_dir, output_path, reviews_dir)
    logger.info(f"Combined dataset: {len(combined):,} rows -> {output_path}")


@nin.command("ml-dataset")
@click.argument("recipe_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--source",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Combined dataset to read instead of the recipe's source.",
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory to write to instead of the recipe's output_dir.",
)
@click.option("--dry-run", is_flag=True, help="Show what would be created without writing files.")
def ml_dataset(recipe_path: Path, source: Path | None, output_dir: Path | None, dry_run: bool) -> None:
    """Create training labels (one-hot hovedtyper or ordinal LM levels) from the combined dataset.

    RECIPE_PATH names the source datasets and batches to use, the class
    vocabulary (target.classes), the minimum coverage, and the dataset priority
    that decides overlapping polygons. Writes <output_dir>/<name>_<version>.parquet
    with an enriched recipe copy and a target report next to it.
    """
    create_ml_dataset(
        recipe_path,
        dry_run=dry_run,
        verbose=_verbose(),
        override_source=source,
        override_output_dir=output_dir,
    )


@nin.group("review")
def review() -> None:
    """Expert review round trip: an HTML deck to the reviewer, verdicts back.

    \b
      1. review create   select polygons by a review config (configs/nin/reviews/), build the deck
      2. the reviewer chooses a verdict per slide in the browser and exports a CSV
      3. review ingest   validate the CSV against the review, write verdicts.parquet
    `nin combine --reviews-dir` then applies every review in the reviews folder.
    """


@review.command("create")
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--source",
    type=click.Path(exists=True, path_type=Path),
    default=Path("outputs/nin/harmonized"),
    show_default=True,
    help="Folder searched recursively for harmonized .parquet files, or one combined .parquet.",
)
@click.option(
    "--reviews-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("outputs/nin/reviews"),
    show_default=True,
    help="Reviews folder: the review goes to <dir>/<name>/; polygons with a verdict in a review there are not "
    "sent again.",
)
def review_create(config_path: Path, source: Path, reviews_dir: Path) -> None:
    """Select the polygons of review CONFIG_PATH and write the review folder.

    Writes sent.gpkg (what the reviewer gets, one row per polygon), the HTML
    deck(s) with the orthophoto, DTM hillshade and canopy height of every
    slide, README.md for the reviewer and review.yaml (the config).
    """
    create_review(config_path, source, reviews_dir)


@review.command("ingest")
@click.argument("review_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("returned", type=click.Path(exists=True, path_type=Path))
def review_ingest(review_dir: Path, returned: Path) -> None:
    """Validate the deck export(s) RETURNED (a CSV or a folder) and write REVIEW_DIR/verdicts.parquet.

    The exports are kept in REVIEW_DIR/returned/ and every export there
    counts, so partial returns can be ingested as they arrive.
    """
    ingest_review(review_dir, returned)
