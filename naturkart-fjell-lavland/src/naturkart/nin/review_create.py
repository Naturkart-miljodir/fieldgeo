"""Create an expert review: select NiN polygons and write the review folder the reviewer gets.

The folder ``<reviews dir>/<name>/`` holds ``review.yaml`` (the config, read again by ingest and combine),
``sent.gpkg`` (layer ``review``: one row per polygon with its review unit, deck and slide), ``README.md`` (the
reviewer's instructions) and the HTML deck(s) of :mod:`naturkart.nin.review_deck`. Touching polygons of one dataset,
batch and hovedtype form one review unit, shown on one slide. Polygons with a verdict in any review of the reviews
directory are not sent again, unless the config names them (``polygon_list``, ``from_reviews``). A config with a
``question`` block (:func:`naturkart.nin.review.review_question`) asks about one LM variabel instead of the class:
the slides show the registered trinn and offer the answers as buttons.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import yaml
from loguru import logger
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from naturkart.nin.codes.lookup_tables import load_nin3_variabel_definitions
from naturkart.nin.codes.variabel_moves import type_trinn
from naturkart.nin.codes.variabeltrinn import decode as decode_variabeltrinn
from naturkart.nin.file_utils import load_geodataframe, save_geodataframe
from naturkart.nin.review import load_verdicts, review_question, suggestion_policy
from naturkart.nin.review_deck import build_deck, deck_options, nin3_names

CONFIG_KEYS = (
    "name",
    "reviewer",
    "title",
    "purpose",
    "background",
    "on_suggestion",
    "select",
    "sample",
    "columns",
    "question",
)
SELECT_KEYS = ("datasets", "batches", "hovedtyper", "polygon_list", "aoi", "from_reviews")
# shown on every slide and kept in sent.gpkg
DEFAULT_COLUMNS = (
    "dataset_id",
    "source_batch",
    "registration_id",
    "nin3_hovedtype",
    "nin3_hovedtype_name",
    "nin3_kle",
    "survey_date",
    "original_uncertainty",
    "original_comment",
)
UNIT_KEYS = ("dataset_id", "source_batch", "nin3_hovedtype")
# question reviews: the registered code and trinn of the variabel asked about, e.g. "TC08-M005-04 (LM-SV cd)"
REGISTERED_COLUMN = "registered"

README_TEMPLATE = """# NiN polygon review: {name}

Reviewer: {reviewer}
Purpose: {purpose}
{background}
Open the HTML deck(s) in a browser (Chrome, Firefox or Edge; no internet needed). Each slide shows one polygon, or
several touching polygons of the same dataset, batch and hovedtype, over the orthophoto, a hillshade of the terrain
with contour lines and the canopy height.

1. Type your name in the "reviewer" box at the bottom.
2. {choose}
3. Click "export" and send back the CSV file(s). The choices stay in this browser between sessions, but only the
   exported CSV leaves it.

{units} slides covering {polygons} polygons in {decks} deck file(s).
"""
CHOOSE_CLASS = (
    "For each slide choose the class the polygon really is: its own class means keep, another class "
    '(or "other" with\n   the dropdown) means discard with that class as the suggestion, "unsure" when the images '
    'do not tell, "discard"\n   when the polygon is no one clear class (e.g. too mixed). Keys 1-9 choose a class, '
    "u unsure, d discard; the arrow\n   keys move between slides; o toggles the outline, c the contour lines; scroll "
    "on a panel to zoom."
)
CHOOSE_ANSWER = (
    "For each slide answer the question on the bar: the polygon's {variabel} ({name}).\n"
    '   Each answer keeps the polygon with that level{discards}. "other" with the dropdown means it is not its\n'
    '   hovedtype (discard, with that hovedtype as the suggestion), "unsure" when the images do not tell, "discard"\n'
    "   when the polygon is no one clear type (e.g. too mixed). Keys 1-9 choose an answer, u unsure, d discard; the\n"
    "   arrow keys move between slides; o toggles the outline, c the contour lines; scroll on a panel to zoom."
)


def load_source(source: Path) -> gpd.GeoDataFrame:
    """A combined parquet, or every parquet under a directory (the harmonized data, so batches that need a review
    before they enter the combined dataset can be selected)."""
    if source.is_file():
        return load_geodataframe(source)
    files = sorted(source.rglob("*.parquet"))
    if not files:
        raise click.ClickException(f"No .parquet files under {source}")
    return gpd.GeoDataFrame(pd.concat([load_geodataframe(f) for f in files], ignore_index=True))


def read_polygon_list(path: Path) -> pd.Series:
    """``select.polygon_list``: a CSV with a ``polygon_id`` column and an optional ``list_order`` (default: file
    order); returns list_order by polygon_id."""
    if not path.exists():
        raise click.ClickException(f"polygon_list {path} not found")
    df = pd.read_csv(path, dtype={"polygon_id": str})
    if "polygon_id" not in df.columns:
        raise click.ClickException(f"polygon_list {path} has no polygon_id column")
    if df["polygon_id"].duplicated().any():
        raise click.ClickException(f"polygon_list {path} lists polygons twice")
    order = df["list_order"] if "list_order" in df.columns else pd.Series(range(len(df)))
    return pd.Series(order.to_numpy(), index=df["polygon_id"], name="list_order")


def polygons_from_reviews(reviews_dir: Path, specs: list[dict[str, Any]]) -> set[str]:
    """``select.from_reviews``: the polygons of earlier reviews in ``reviews_dir``, narrowed to the given
    ``verdicts`` (e.g. a second look at everything one review marked unsure)."""
    ids: set[str] = set()
    for spec in specs:
        path = reviews_dir / spec["review"] / "verdicts.parquet"
        if not path.exists():
            raise click.ClickException(f"from_reviews: no verdicts.parquet in {path.parent}")
        verdicts = pd.read_parquet(path, columns=["polygon_id", "qa_verdict"])
        if wanted := spec.get("verdicts"):
            verdicts = verdicts[verdicts["qa_verdict"].isin(wanted)]
        logger.info(f"from_reviews {spec}: {verdicts['polygon_id'].nunique():,} polygons")
        ids |= set(verdicts["polygon_id"])
    return ids


def _aoi(path: Path, crs) -> shapely.Geometry:
    """A vector file's union, or a raster's footprint (its bounds)."""
    if path.suffix.lower() in (".tif", ".tiff", ".vrt"):
        with rasterio.open(path) as src:
            return gpd.GeoSeries([shapely.box(*src.bounds)], crs=src.crs.to_wkt()).to_crs(crs).iloc[0]
    return load_geodataframe(path).to_crs(crs).union_all()


def _member(gdf: gpd.GeoDataFrame, column: str, values: list[str] | None, label: str) -> gpd.GeoDataFrame:
    if not values:
        return gdf
    unknown = sorted(set(values) - set(gdf[column].dropna().unique()))
    if unknown:
        raise click.ClickException(f"select.{label} not in the source data: {unknown}")
    return gdf[gdf[column].isin(values)]


def select_polygons(gdf: gpd.GeoDataFrame, select: dict[str, Any], reviews_dir: Path) -> gpd.GeoDataFrame:
    """Apply a config's ``select`` block (its keys are AND-ed) and return one row per polygon.

    Only positive labels with one registration count: a mosaic of several types has no single class to keep.
    Polygons that already have a verdict in ``reviews_dir`` are left out unless ``polygon_list`` or
    ``from_reviews`` names them. ``list_order`` holds the polygon list's order, if one is given."""
    unknown = sorted(set(select) - set(SELECT_KEYS))
    if unknown:
        raise click.ClickException(f"Unknown select keys {unknown}. Valid: {', '.join(SELECT_KEYS)}")
    if "label_type" in gdf.columns:
        gdf = gdf[gdf["label_type"] == "positive"]
    gdf = gdf[gdf["nin3_hovedtype"].notna()]
    registrations = gdf.groupby("polygon_id").size()
    explicit: set[str] = set()
    if specs := select.get("from_reviews"):
        explicit |= polygons_from_reviews(reviews_dir, specs)
        gdf = gdf[gdf["polygon_id"].isin(explicit)]
    order = None
    if list_path := select.get("polygon_list"):
        order = read_polygon_list(Path(list_path))
        missing = set(order.index) - set(gdf["polygon_id"])
        if missing:
            logger.warning(f"polygon_list: {len(missing):,} of {len(order):,} polygons not in the source")
        explicit |= set(order.index)
        gdf = gdf[gdf["polygon_id"].isin(order.index)]
    gdf = _member(gdf, "dataset_id", select.get("datasets"), "datasets")
    gdf = _member(gdf, "source_batch", select.get("batches"), "batches")
    if wanted := set(select.get("hovedtyper") or []):
        gdf = gdf[gdf["nin3_hovedtype"].map(lambda v: bool(wanted & set(str(v).split("|"))))]
    if aoi := select.get("aoi"):
        gdf = gdf[gdf.within(_aoi(Path(aoi), gdf.crs))]

    mosaic = gdf["polygon_id"].map(registrations) > 1
    if mosaic.any():
        logger.info(f"Skipping {gdf.loc[mosaic, 'polygon_id'].nunique():,} mosaic polygons (several registrations)")
    gdf = gdf[~mosaic]
    reviewed = gdf["polygon_id"].isin(load_verdicts(reviews_dir)["polygon_id"]) & ~gdf["polygon_id"].isin(explicit)
    if reviewed.any():
        logger.info(f"Skipping {int(reviewed.sum()):,} polygons already reviewed in {reviews_dir}")
    gdf = gdf[~reviewed]
    if gdf.empty:
        raise click.ClickException("The selection matched no polygons")
    return gdf.assign(list_order=gdf["polygon_id"].map(order) if order is not None else np.nan).reset_index(drop=True)


def registered_trinn(polygons: pd.DataFrame, variabel: str) -> pd.Series:
    """Each polygon's registered trinn of ``variabel``, from the strongest source that has any, as the LM labels
    read them (recorded ``nin3_variabeltrinn`` > grunntype > KLE): ``"TC08-M005-04 (LM-SV cd)"``, or None."""
    domain = [t["verdi"] for t in load_nin3_variabel_definitions()[variabel]["trinn"]]

    def describe(row: pd.Series) -> str | None:
        recorded = decode_variabeltrinn(row.get("nin3_variabeltrinn")).get(variabel)
        sources = [("recorded", {c.rsplit("_", 1)[1] for c in recorded or []})]
        for column in ("nin3_grunntype", "nin3_kle"):
            code = row.get(column)
            if isinstance(code, str) and code:
                sources.append((code, set(type_trinn(code).get(variabel, ()))))
        code, verdier = next(((c, v) for c, v in sources if v), (None, None))
        return f"{code} ({variabel} {''.join(v for v in domain if v in verdier)})" if code else None

    return polygons.apply(describe, axis=1)


def sample_polygons(gdf: gpd.GeoDataFrame, sample: dict[str, Any] | None) -> gpd.GeoDataFrame:
    """A random sample of ``n`` polygons (``seed``, default 0), in random order."""
    if not sample:
        return gdf
    rng = np.random.default_rng(sample.get("seed", 0))
    return gdf.iloc[rng.permutation(len(gdf))[: int(sample["n"])]].reset_index(drop=True)


def assign_review_units(polygons: gpd.GeoDataFrame, keys: tuple[str, ...] = UNIT_KEYS) -> pd.Series:
    """Review unit per polygon: touching polygons form one unit, but only within one dataset, batch and hovedtype
    (and registration, in a question review), so one verdict never spans polygons of different provenance or type.
    Numbered in row order from 1."""
    key = pd.Series(list(zip(*(polygons[k] for k in keys), strict=True)), index=polygons.index).to_numpy()
    geoms = polygons.geometry.values
    left, right = shapely.STRtree(geoms).query(geoms, predicate="intersects")
    same = key[left] == key[right]
    n = len(polygons)
    graph = coo_matrix((np.ones(int(same.sum()), dtype=bool), (left[same], right[same])), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    _, first = np.unique(labels, return_index=True)
    rank = np.empty(len(first), dtype=int)
    rank[np.argsort(first)] = np.arange(1, len(first) + 1)
    return pd.Series(rank[labels], index=polygons.index, name="review_unit")


def _units(sent: gpd.GeoDataFrame, info_columns: list[str]) -> gpd.GeoDataFrame:
    """One row per review unit: the dissolved outline, its class, polygon ids and the info columns joined."""
    grouped = sent.groupby("review_unit", sort=True)
    names = nin3_names()
    units = gpd.GeoDataFrame(
        {
            "class": grouped["nin3_hovedtype"].first(),
            "polygon_ids": grouped["polygon_id"].agg(lambda s: ";".join(sorted(s))),
            "dataset_id": grouped["dataset_id"].first(),
            "source_batch": grouped["source_batch"].first(),
            "n_polygons": grouped.size(),
            "list_order": grouped["list_order"].min(),
        },
        geometry=grouped["geometry"].agg(lambda g: shapely.union_all(g.to_numpy())),
        crs=sent.crs,
    ).reset_index()
    units["class_name"] = [" / ".join(names.get(c, "") for c in code.split("|")) for code in units["class"]]
    for col in info_columns:
        units[col] = grouped[col].agg(lambda s: "; ".join(sorted({str(v) for v in s.dropna()}))).to_numpy()
    return units


def create_review(config_path: Path, source: Path, reviews_dir: Path) -> Path:
    """Select the polygons of the review config, build its deck(s) and write the review folder; returns it."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    unknown = sorted(set(config) - {*CONFIG_KEYS, "deck"})
    if unknown:
        raise click.ClickException(f"Unknown review config keys {unknown}. Valid: {', '.join(CONFIG_KEYS)}, deck")
    for key in ("name", "reviewer", "select"):
        if not config.get(key):
            raise click.ClickException(f"The review config needs '{key}'")
    suggestion_policy(config)
    question = review_question(config)
    options = deck_options(config.get("deck"))
    name = str(config["name"])
    out_dir = reviews_dir / name
    if (out_dir / "sent.gpkg").exists():
        raise click.ClickException(f"{out_dir / 'sent.gpkg'} exists: a sent review is not rebuilt, use a new name")

    polygons = sample_polygons(
        select_polygons(load_source(source), config["select"], reviews_dir), config.get("sample")
    )
    if polygons["list_order"].isna().all():  # no polygon list: the order of the sample (random) or of the source
        polygons["list_order"] = np.arange(len(polygons))
    keys, defaults = UNIT_KEYS, [c for c in DEFAULT_COLUMNS if c in polygons.columns]
    if question:
        variabel = question["variabel"]
        polygons[REGISTERED_COLUMN] = registered_trinn(polygons, variabel)
        none = polygons[REGISTERED_COLUMN].isna()
        if none.any():
            logger.warning(
                f"Skipping {int(none.sum()):,} polygons that register no {variabel} (no recorded trinn, grunntype or "
                f"KLE with it), e.g. {polygons.loc[none, 'polygon_id'].head(3).tolist()}"
            )
            polygons = polygons[~none]
            if polygons.empty:
                raise click.ClickException(f"No selected polygon registers {variabel}")
        keys, defaults = (*UNIT_KEYS, REGISTERED_COLUMN), [REGISTERED_COLUMN, *defaults]
    columns = list(config.get("columns") or defaults)
    missing = sorted({*columns, *keys} - set(polygons.columns))
    if missing:
        raise click.ClickException(f"Columns not in the source data: {missing}")
    sent = polygons[["polygon_id", *dict.fromkeys([*keys, *columns]), "list_order", "geometry"]].copy()
    for col in sent.columns:
        if pd.api.types.is_datetime64_any_dtype(sent[col]):
            sent[col] = sent[col].dt.strftime("%Y-%m-%d")
    sent = sent.sort_values("polygon_id").reset_index(drop=True)
    sent["review_unit"] = assign_review_units(sent, keys)

    info = [c for c in columns if c not in (*UNIT_KEYS, "nin3_hovedtype_name")]
    units = _units(sent, info)
    if options["sort"] == "area":
        units = units.assign(_area=units.area).sort_values("_area", ascending=False, kind="stable")
    else:
        units = units.sort_values("list_order", kind="stable")
    chunk = int(options["chunk"])
    parts = [units.iloc[i : i + chunk] for i in range(0, len(units), chunk)]
    slide_of, deck_of, decks = {}, {}, []
    for p, part in enumerate(parts, start=1):
        deck = name if len(parts) == 1 else f"{name}_part{p}of{len(parts)}"
        title = str(config.get("title") or name) + ("" if len(parts) == 1 else f" ({p}/{len(parts)})")
        size = build_deck(part, deck, title, info, options, out_dir / f"{deck}.html", question)
        logger.info(f"Deck {out_dir / f'{deck}.html'}: {len(part):,} slides, {size / 1e6:.1f} MB")
        decks.append(deck)
        for slide, unit in enumerate(part["review_unit"], start=1):
            slide_of[unit], deck_of[unit] = slide, deck
    sent["deck"] = sent["review_unit"].map(deck_of)
    sent["slide"] = sent["review_unit"].map(slide_of)

    save_geodataframe(sent, out_dir / "sent.gpkg", layer="review")
    shutil.copyfile(config_path, out_dir / "review.yaml")
    background = str(config.get("background") or "").strip()
    if question:
        variabel = question["variabel"]
        discards = question["discard_answers"]
        choose = CHOOSE_ANSWER.format(
            variabel=variabel,
            name=load_nin3_variabel_definitions()[variabel].get("navn", ""),
            discards=f", except {', '.join(discards)}, which discards it" if discards else "",
        )
    else:
        choose = CHOOSE_CLASS
    (out_dir / "README.md").write_text(
        README_TEMPLATE.format(
            name=name,
            reviewer=config["reviewer"],
            purpose=config.get("purpose", ""),
            background=f"\n{background}\n" if background else "",
            choose=choose,
            units=len(units),
            polygons=len(sent),
            decks=len(decks),
        ),
        encoding="utf-8",
    )
    click.echo(f"Review '{name}': {len(sent):,} polygons on {len(units):,} slides -> {out_dir}")
    return out_dir
