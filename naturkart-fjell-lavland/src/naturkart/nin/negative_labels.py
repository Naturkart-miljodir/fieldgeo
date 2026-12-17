"""Negative labels: expert-rejected model predictions from FiftyOne reviews.

A FiftyOne review session exports the model's predicted polygons for one
hovedtype with the reviewer's tags. Polygons tagged with a negative tag
(``no``) say "this is not <class>". They are harmonized into the common output
schema with the rejected code in ``rejected_nin3_hovedtype`` (';'-joined when
several classes were rejected for one polygon) and the ``nin3_*`` columns
empty. A dataset config with ``label_type: negative`` is routed here by
``naturkart nin harmonize``.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import pandas as pd
from loguru import logger
from shapely.validation import make_valid

from naturkart.nin.codes.code_validator import NiNCodeValidator
from naturkart.nin.file_utils import load_geodataframe
from naturkart.nin.metadata import conform_to_output_schema
from naturkart.nin.raw_sources import DERIVED_FROM_COLUMN, SOURCE_BATCH_COLUMN, parse_raw_sources, stamp_source
from naturkart.nin.utils import config_hash, geometry_hash_column

TARGET_CRS = "EPSG:25833"


def _parse_tags(value: Any) -> set[str]:
    """A tag cell as a set of tags ("lowland, no" -> {"lowland", "no"})."""
    if value is None or pd.isna(value):
        return set()
    return {t.strip() for t in str(value).split(",") if t.strip()}


def harmonize_negative_labels(config: dict[str, Any]) -> gpd.GeoDataFrame:
    """Harmonize the FiftyOne exports a negative-label config lists.

    Keeps only polygons with a negative tag (unreviewed and accepted ones
    carry no signal), maps their ``class_column`` value to a NiN code with
    ``class_mapping``, and merges identical polygons from different files
    into one row whose rejected codes and source batches are unioned.
    """
    dataset_id = config["dataset_id"]
    class_column = config.get("class_column", "class_name")
    tag_column = config.get("tag_column", "sample_tags")
    negative_tags = set(config.get("negative_tags", ["no"]))
    class_mapping: dict[str, str] = config.get("class_mapping") or {}

    # A mapped code outside the hierarchy is kept, but worth a warning
    accepted_extra_codes = list(config.get("accepted_extra_codes", []))
    validator = NiNCodeValidator(code_aliases=config.get("code_aliases", {}), accepted_extra_codes=accepted_extra_codes)
    for name, code in class_mapping.items():
        if code not in accepted_extra_codes and not validator.is_valid_code(code):
            logger.warning(f"class_mapping: '{name}' -> '{code}' is not a NiN 3.0 hovedtype")

    frames = []
    target_crs = None
    for source in parse_raw_sources(config):
        gdf = stamp_source(load_geodataframe(source.path), source)
        target_crs = target_crs or gdf.crs
        if gdf.crs != target_crs:
            gdf = gdf.to_crs(target_crs)
        tags = gdf.get(tag_column, pd.Series(None, index=gdf.index)).map(_parse_tags)
        negative = tags.map(lambda t: bool(t & negative_tags)).to_numpy()
        classes = gdf.loc[negative, class_column]
        gdf = gdf[negative].assign(rejected_nin3_hovedtype=classes.map(lambda c: class_mapping.get(c, c)))
        logger.info(f"  {source.path.name}: {len(gdf):,} rejected of {len(negative):,} polygons")
        frames.append(gdf)
    combined = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=target_crs)
    if combined.empty:
        raise ValueError(f"{dataset_id}: no polygon carries a negative tag {sorted(negative_tags)}")

    if config.get("preprocessing", {}).get("fix_geometries", True):
        invalid = ~combined.geometry.is_valid
        combined.loc[invalid, "geometry"] = combined.loc[invalid, "geometry"].apply(make_valid)
    if combined.crs is None or combined.crs.to_epsg() != 25833:
        combined = combined.to_crs(TARGET_CRS)

    # One row per polygon: a geometry rejected in several files (one deck
    # reviewed twice, or for two classes) unions its codes and batches
    combined["geometry_hash"] = geometry_hash_column(combined.geometry)
    n_rows = len(combined)

    def union(values: pd.Series) -> str:
        return ";".join(sorted({part for value in values.dropna() for part in str(value).split(";")}))

    combined = gpd.GeoDataFrame(
        pd.DataFrame(combined)  # a GeoDataFrame cannot aggregate its own geometry column
        .groupby("geometry_hash", sort=False)
        .agg(
            geometry=("geometry", "first"),
            rejected_nin3_hovedtype=("rejected_nin3_hovedtype", union),
            source_batch=(SOURCE_BATCH_COLUMN, union),
            derived_from=(DERIVED_FROM_COLUMN, "first"),
        )
        .reset_index(),
        geometry="geometry",
        crs=combined.crs,
    )
    if len(combined) < n_rows:
        logger.info(f"  Merged {n_rows - len(combined):,} polygons rejected in more than one file")

    combined["dataset_id"] = dataset_id
    combined["config_hash"] = config_hash(config)
    combined["harmonize_date"] = pd.Timestamp.now().isoformat(timespec="seconds")
    combined["label_type"] = "negative"
    combined["geometry_type"] = combined.geometry.geom_type.map(
        lambda g: "point" if g in ("Point", "MultiPoint") else "polygon"
    )
    # One id per distinct polygon; no registration_id, as FiftyOne restarts
    # its ids per export and a row may stand for several source rows
    combined["polygon_id"] = dataset_id + "_" + combined["geometry_hash"]
    result = conform_to_output_schema(combined)

    counts = result["rejected_nin3_hovedtype"].str.split(";").explode().value_counts()
    logger.info(f"{dataset_id}: {len(result):,} polygons, rejected " + ", ".join(f"{c} {n}" for c, n in counts.items()))
    return result
