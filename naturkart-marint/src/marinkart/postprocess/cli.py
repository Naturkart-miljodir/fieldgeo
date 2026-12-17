"""``marinkart postprocess`` - turn a prediction raster into map polygons, tile by tile.

    marinkart postprocess --raster pred_raw.tif --tiles ssb_5km.gpkg \\
        --aoi oslo.gpkg --output-dir out/oslo --output out/oslo.gpkg \\
        --burn-layer grunnkart_burn.gpkg --burn-where "role = 'burn'" \\
        --min-area 1000 --workers 16

Each tile is processed with a buffer and written as its own GeoParquet, which
keeps the run parallel-write-safe at any tile count; the tiles are then
consolidated into the single delivery file named by ``--output``.

Every ``run`` option can also come from a YAML file (``--config``, e.g.
configs/postprocess/lavland.yaml); options on the command line override it, and
the options a run used are written to OUTPUT_DIR/options.yaml.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
import yaml
from loguru import logger
from tqdm import tqdm

from marinkart.class_systems import (
    ClassEntry,
    available_class_systems,
    load_class_system,
)
from marinkart.postprocess.burn import SOURCE_BURN, SOURCE_COL
from marinkart.postprocess.io import read_aoi, read_tiles, write_parquet, write_vector
from marinkart.postprocess.lineage import BURN_CODE_COL, LINEAGE_COLS
from marinkart.postprocess.parents import BURN_ID_COL, PARENT_COL, parent_ids, seam_records
from marinkart.postprocess.pipeline import TileConfig, run_tile
from marinkart.postprocess.qml import build_raster_qml, build_vector_qml
from marinkart.postprocess.raster import halo_pixels
from marinkart.postprocess.rules import OPS, Rule
from marinkart.postprocess.vectorize import CLASS_COL
from marinkart.postprocess.zonal import grid_offset, whole_polygon_stats

# columns holding class codes (besides class_2..N) that --class-code-sep rewrites
CLASS_CODE_COLS = ("class_name", "mmu_classes", "burn_replaced_classes")
# what pieces of one polygon share across a tile seam (marinkart.postprocess.parents)
PARENT_KEY = (CLASS_COL, SOURCE_COL, BURN_CODE_COL, BURN_ID_COL)
# zero-padded running ids in --extra-attr templates, e.g. {pid:010d}
ID_FIELD = re.compile(r"\{(fid|pid|part):0(\d+)d\}")


def _int_list(value: str | None) -> tuple[int, ...]:
    if not value:
        return ()
    return tuple(int(v) for v in value.split(",") if v.strip())


def _pairs(value: str | None, cast) -> dict:
    """Comma-separated KEY:VALUE items as {int(KEY): cast(VALUE)}."""
    out = {}
    for item in (value or "").split(","):
        if item.strip():
            a, sep, b = item.partition(":")
            if not sep:
                raise click.BadParameter(f"expected KEY:VALUE, got {item!r}")
            out[int(a)] = cast(b)
    return out


def _kv(ctx, param, value: tuple[str, ...]) -> dict[str, str]:
    out = {}
    for item in value:
        if "=" not in item:
            raise click.BadParameter(f"expected name=value, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def _recode_map(items: dict[str, str]) -> dict[str, dict[str, str]]:
    """--recode column:old=new items as {column: {old: new}}."""
    out: dict[str, dict[str, str]] = {}
    for key, new in items.items():
        col, sep, old = key.partition(":")
        if not sep or not col.strip():
            raise click.UsageError(f"--recode: expected column:old=new, got {key}={new}")
        out.setdefault(col.strip(), {})[old.strip()] = new
    return out


def _load_config(ctx, param, value: str | None) -> None:
    """Take option defaults from a YAML mapping; the command line still wins.

    Keys are option names with or without dashes (``min-area``, ``min_area``,
    ``buffer``). A mapping goes in as name=value items for repeatable options
    (``extra-attr``, ``rename``, ``recode``, ``polygon-mean``) and as from:to
    pairs otherwise (``burn-class-map``); a list is comma-joined unless the option
    is repeatable.
    """
    if value is None:
        return
    with Path(value).open() as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise click.BadParameter("expected a mapping of option names to values")
    params = {}
    for p in ctx.command.params:
        for name in (p.name, *p.opts):
            params[name.lstrip("-").replace("-", "_")] = p
    unknown = [k for k in cfg if str(k).replace("-", "_") not in params]
    if unknown:
        raise click.BadParameter(f"unknown options {unknown} in {value}")
    defaults = {}
    for key, v in cfg.items():
        p = params[str(key).replace("-", "_")]
        if isinstance(v, dict):
            v = [f"{a}={b}" for a, b in v.items()] if p.multiple else ",".join(f"{a}:{b}" for a, b in v.items())
        elif isinstance(v, list) and not p.multiple:
            v = ",".join(map(str, v))
        defaults[p.name] = v
    ctx.default_map = {**(ctx.default_map or {}), **defaults}
    ctx.meta["postprocess_config"] = value


def _plain(value):
    """Options as plain YAML values (paths as text, tuples as lists)."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    return str(value) if isinstance(value, Path) else value


def _rule_raster(token: str) -> tuple[str, float | None]:
    """Path and slope sigma (None for a plain raster) of a --rule RASTER item."""
    path, sigma = token, None
    if token.startswith("slope:"):
        parts = token.split(":", 2)
        try:
            sigma = float(parts[1])
            path = parts[2]
        except (IndexError, ValueError):
            raise click.BadParameter(f"--rule: expected slope:SIGMA:DEM, got {token!r}") from None
    if not Path(path).is_file():
        raise click.BadParameter(f"--rule: {path} is not a file")
    return str(Path(path).resolve()), sigma


def _rule_source(token: str) -> dict:
    """What a --rule RASTER item reads: a file (``path``, ``slope`` sigma for a
    slope:, also ``slopestd`` sigma for a slopestd:, ``cover`` sigma and height for
    a cover:), or a class's own probability
    (``prob`` = class token, sigma); with a near: in front also ``near`` = class
    token, D0, D1, near value."""
    out = {
        "path": "",
        "slope": None,
        "prob": None,
        "near": None,
        "cover": None,
        "slopestd": None,
    }
    if token.startswith("near:"):
        parts = token.split(":", 5)
        try:
            out["near"] = (parts[1], float(parts[2]), float(parts[3]), float(parts[4]))
            token = parts[5]
        except (IndexError, ValueError):
            raise click.BadParameter(f"--rule: expected near:CLASS:D0:D1:VALUE:RASTER, got {token!r}") from None
        if not 0 <= out["near"][1] <= out["near"][2]:
            raise click.BadParameter(f"--rule: near: needs 0 <= D0 <= D1, got {token!r}")
    if token.startswith("slopestd:"):
        parts = token.split(":", 3)
        try:
            out["slope"], out["slopestd"] = float(parts[1]), float(parts[2])
            out["path"], _ = _rule_raster(parts[3])
        except (IndexError, ValueError):
            raise click.BadParameter(f"--rule: expected slopestd:SIGMA:STD:DEM, got {token!r}") from None
        if out["slopestd"] <= 0:
            raise click.BadParameter(f"--rule: slopestd: needs STD > 0, got {token!r}")
    elif token.startswith("cover:"):
        parts = token.split(":", 3)
        try:
            out["cover"] = (float(parts[1]), float(parts[2]))
            out["path"], _ = _rule_raster(parts[3])
        except (IndexError, ValueError):
            raise click.BadParameter(f"--rule: expected cover:SIGMA:HEIGHT:RASTER, got {token!r}") from None
        if out["cover"][0] <= 0:
            raise click.BadParameter(f"--rule: cover: needs SIGMA > 0, got {token!r}")
    elif token.startswith("prob:"):
        parts = token.split(":", 2)
        try:
            out["prob"] = (parts[2], float(parts[1]))
        except (IndexError, ValueError):
            raise click.BadParameter(f"--rule: expected prob:SIGMA:CLASS, got {token!r}") from None
    else:
        out["path"], out["slope"] = _rule_raster(token)
    return out


def _rule_classes(token: str, names: list[str] | None, n_bands: int | None) -> tuple[int, ...]:
    """Band indices of a --rule CLASSES item: class codes or indices, comma-separated.
    With ``n_bands`` None a class needs no band (a burn class)."""
    out = []
    for t in (t.strip() for t in token.split(",")):
        if t.isdigit():
            i = int(t)
        elif names and t in names:
            i = names.index(t)
        else:
            raise click.BadParameter(f"--rule: unknown class {t!r} (a code of --class-system or a class index)")
        if n_bands is not None and i >= n_bands:
            raise click.BadParameter(f"--rule: class {t!r} has no band in the raster")
        out.append(i)
    return tuple(out)


def _one_class(token: str, names: list[str] | None, n_bands: int | None) -> int:
    """The class of a prob: or near: item."""
    classes = _rule_classes(token, names, n_bands)
    if len(classes) != 1:
        raise click.BadParameter(f"--rule: prob: and near: take one class, got {token!r}")
    return classes[0]


def _code_label(token: str) -> tuple[str, str]:
    code, sep, label = token.partition("|")
    if not sep or not code.strip():
        raise click.BadParameter(f"--split-class: expected 'CODE|label', got {token!r}")
    return code.strip(), label.strip()


def _split_specs(
    specs: tuple[tuple[str, Path, str, str], ...],
    names: list[str] | None,
    n_bands: int,
) -> tuple[tuple[tuple[int, str, int], ...], dict[int, tuple[str, str]]]:
    """(class, layer, inside id) per --split-class and the delivered code and label
    per id. The inside parts take the ids after the class system's (burn-only
    classes included)."""
    out, labels = [], {}
    next_id = max(len(names or ()), n_bands)
    for cls_token, layer, inside, outside in specs:
        cls = _rule_classes(cls_token, names, None)
        if len(cls) != 1:
            raise click.BadParameter(f"--split-class: one class, got {cls_token!r}")
        if cls[0] in labels or cls[0] in {c for c, _, _ in out}:
            raise click.BadParameter(f"--split-class: class {cls_token!r} given twice")
        out.append((cls[0], str(Path(layer).resolve()), next_id))
        labels[next_id] = _code_label(inside)
        labels[cls[0]] = _code_label(outside)
        logger.info(
            f"split class {cls[0]} by {layer}: inside {labels[next_id]} (class {next_id}), outside {labels[cls[0]]}"
        )
        next_id += 1
    return tuple(out), labels


def _tile_job(args) -> tuple[str, dict]:
    """Worker entry point: run one tile and write its parquet and seam records."""
    tile_id, core_wkb, clip_wkb, cfg, out_dir = args
    core = shapely.from_wkb(core_wkb)
    clip = shapely.from_wkb(clip_wkb) if clip_wkb is not None else None
    gdf, stats = run_tile(tile_id, core, cfg, clip)
    tile = Path(out_dir) / f"tile_{tile_id}.parquet"
    seams = tile.with_name(f"seams_{tile_id}.parquet")
    # a reused output dir must not keep a tile that now comes out empty
    tile.unlink(missing_ok=True)
    seams.unlink(missing_ok=True)
    if not gdf.empty:
        write_parquet(gdf, tile)
        keys = [c for c in PARENT_KEY if c in gdf.columns]
        seam_records(gdf, core, keys, cfg.precision).to_parquet(seams)
    return tile_id, stats


@click.group()
def main() -> None:
    """Post-process prediction rasters into map polygons."""


@main.command()
@click.option(
    "--config",
    type=click.Path(exists=True, dir_okay=False),
    callback=_load_config,
    is_eager=True,
    expose_value=False,
    help="YAML file with option defaults (e.g. configs/postprocess/lavland.yaml); "
    "options on the command line override it.",
)
@click.option("--raster", required=True, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--tiles",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="Tiling layer defining the processing units (e.g. the SSB 5 km grid).",
)
@click.option("--tile-id-column", default=None, help="Column to take tile ids from.")
@click.option(
    "--aoi",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="Only tiles meeting this AOI are processed, and output is clipped to it.",
)
@click.option("--output-dir", required=True, type=click.Path(file_okay=False))
@click.option("--buffer", "buffer_m", default=256.0, show_default=True, help="Tile buffer (m).")
@click.option(
    "--rule",
    "rules",
    multiple=True,
    type=(str, str, click.Choice(list(OPS)), float),
    help="Classes impossible where a single-band raster on the --raster grid compares "
    "true to a value, as CLASSES RASTER OP VALUE in the raster's units (repeatable), "
    "e.g. --rule NA-F dtw.tif '>=' 40. CLASSES: comma-separated codes of "
    "--class-system or class indices. RASTER may be slope:SIGMA:DEM, the slope of a "
    "DEM on the --raster grid in degrees, Gaussian-smoothed with SIGMA px, or "
    "slopestd:SIGMA:STD:DEM, the standard deviation of that slope around the pixel, "
    "Gaussian-weighted with STD px (an even scree slope vs stepped bedrock), or "
    "prob:SIGMA:CLASS, the probability (%) of one class smoothed with its own "
    "SIGMA px, or cover:SIGMA:HEIGHT:RASTER, the cover (%) of RASTER values >= "
    "HEIGHT around the pixel, Gaussian-weighted with SIGMA px (e.g. canopy cover "
    "from a canopy height model). near:CLASS:D0:D1:VALUE:RASTER changes the threshold with the "
    "distance to the burn polygons of CLASS: VALUE up to D0 m, the rule's own "
    "value from D1 m on and on the polygons, linear in between (needs "
    "--burn-layer). Applied after the smoothing, on the smoothed probabilities; "
    "nodata never triggers a rule (see marinkart.postprocess.rules).",
)
@click.option(
    "--rule-ramp",
    "rule_ramps",
    multiple=True,
    type=(str, str, float, str),
    help="Classes lowered (or raised) over a raster range, as CLASSES RASTER LOW "
    "HIGH[:WEIGHT] (repeatable; CLASSES and RASTER as for --rule): after the --rule's "
    "their probability is multiplied by a weight that is 1 at LOW (and on LOW's side) "
    "and changes linearly to WEIGHT (default 0) at HIGH, staying there beyond; LOW may "
    "be above HIGH, so the weight can fall with a falling raster, and WEIGHT above 1 "
    "raises the classes. Each touched pixel is scaled back to its total. With WEIGHT 0 "
    "pair it with a --rule at HIGH, which also handles the pixels with nothing else.",
)
@click.option(
    "--rule-donor-radius",
    default=200.0,
    show_default=True,
    help="Max distance (m) to the pixel whose allowed classes a pixel takes when the "
    "--rule's left it nothing; at most --buffer.",
)
@click.option(
    "--calibration-weights",
    default="",
    help="One positive weight per band, comma-separated (a list in --config): after "
    "the --rule's each class's smoothed probability is multiplied by its weight and "
    "every pixel scaled back to its total, before the burn rules, the argmax and the "
    "polygon statistics, so confidence_k and p_<class> report the "
    "calibrated probabilities. Only the ratios matter; empty = no calibration.",
)
@click.option("--sigma", default=5.0, show_default=True, help="Smoothing sigma (px).")
@click.option(
    "--fill-radius",
    default=200.0,
    show_default=True,
    help="Max distance (m) to search for a replacement class where a burn rule left "
    "a pixel no class; 0 disables the fill.",
)
@click.option("--despeckle", "despeckle_px", default=10, show_default=True)
@click.option("--tolerance", default=1.0, show_default=True, help="coverage_simplify tolerance.")
@click.option(
    "--smooth-iterations",
    default=8,
    show_default=True,
    help="Taubin smoothing iterations on shared borders; 0 skips the smoothing.",
)
@click.option(
    "--final-tolerance",
    default=0.5,
    show_default=True,
    help="Coverage-preserving simplify after the smoothing; 0 disables.",
)
@click.option(
    "--precision",
    default=0.01,
    show_default=True,
    help="Snap coordinates to this grid (m); 0 disables.",
)
@click.option("--burn-layer", default=None, type=click.Path(exists=True))
@click.option("--burn-where", default=None, help="OGR SQL filter on the burn layer.")
@click.option(
    "--burn-class-map",
    default="",
    help="Map burn-layer class ids to this product's, as from:to pairs, e.g. "
    "26:0,23:15 to burn lavland's grunnkart classes into fjell.",
)
@click.option(
    "--burn-code-column",
    default=None,
    help="Burn-layer column carried to the burn rows as burn_code, as text so "
    "leading zeros stay (e.g. okosystemtype_kode).",
)
@click.option(
    "--burn-id-column",
    default=None,
    help="Feature id column of --burn-layer: burn pieces of different features "
    "then never share an --extra-attr '{pid}' (marinkart.postprocess.parents).",
)
@click.option(
    "--burn-hole-exclude",
    default="",
    help="Burned class ids the model may not give inside the holes of their own "
    "burn polygons (e.g. no water on an island in a burned lake).",
)
@click.option(
    "--burn-hole-max-area",
    default=10000.0,
    show_default=True,
    help="Only holes up to this area (m2) refuse their class; 0 = every hole.",
)
@click.option(
    "--burn-only",
    default="",
    help="Class ids the model may not give outside the burn polygons, so in the "
    "output they come from the burn layer alone (e.g. urban). Their probability "
    "there goes to the other classes; under the burn the model's view stays, for "
    "the lineage.",
)
@click.option(
    "--burn-no-touch",
    default="",
    help="Class ids the model may give outside the burn only apart from the burn "
    "polygons of the same class: a predicted region of one (as polygonised) that "
    "touches such a polygon, or comes closer to it than a pixel plus --tolerance "
    "and --final-tolerance, is refused as a whole, its probability going to the "
    "other classes (e.g. water spilling over a burned lake's outline). The MMU may "
    "not bring a region back into contact.",
)
@click.option(
    "--burn-no-touch-far",
    default="",
    help="CLASS:METRES pairs (comma-separated) of --burn-no-touch classes: a region "
    "whose pixels lie on average more than METRES from the burn polygons of its "
    "class stays, contact or not (e.g. a stream flowing into a burned lake).",
)
@click.option(
    "--burn-yield",
    default="",
    help="CLASS:CODE pairs (comma-separated): inside burn polygons whose "
    "--burn-code-column is CODE, the model's polygons of CLASS win over the burn "
    "(e.g. 15:1200, strandeng in grunnkart's sea). The other burn rules still see "
    "the whole burn layer.",
)
@click.option("--min-area", default=0.0, show_default=True, help="MMU in m2.")
@click.option(
    "--min-area-class",
    default="",
    help="CLASS:M2 pairs (comma-separated): a class's own MMU, e.g. 3:500 for eelgrass; the other classes use "
    "--min-area.",
)
@click.option(
    "--polygon-stats/--no-polygon-stats",
    default=False,
    show_default=True,
    help="Add p_<class>, the mean probability of every class over the whole polygon "
    "(all pieces the tiles, --region-layer and --delivery-tiles cut it into). Under a "
    "burn polygon the burned class gets probability 100 and each pixel is "
    "renormalised (marinkart.postprocess.zonal).",
)
@click.option(
    "--top-classes",
    default=0,
    show_default=True,
    help="Add confidence_1, the mean probability of the polygon's own class, and "
    "class_2..N/confidence_2..N, the next classes by mean probability, over the whole "
    "polygon as for --polygon-stats.",
)
@click.option(
    "--polygon-mean",
    multiple=True,
    callback=_kv,
    help="Mean of a single-band raster on the --raster grid per whole polygon, as "
    "name=raster (repeatable), e.g. model_agreement=pred_normalized_mi.tif.",
)
@click.option(
    "--lineage/--no-lineage",
    default=False,
    show_default=True,
    help="Record what the burn and the MMU changed: mmu_m2/mmu_share/mmu_classes, "
    "burn_codes and burn_kept_share on prediction rows, "
    "burn_replaced_m2/burn_replaced_classes on "
    "burn rows (see marinkart.postprocess.lineage).",
)
@click.option(
    "--class-system",
    type=click.Choice(available_class_systems()),
    default=None,
    help="Named class system (marinkart/class_systems.yaml) giving class_name and class_description per class index.",
)
@click.option(
    "--delivery-tiles",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Finer grid to cut the output on (e.g. SSB 1 km); adds rute_fkid.",
)
@click.option("--delivery-id-column", default=None, help="Id column of --delivery-tiles.")
@click.option(
    "--region-layer",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Polygon layer to cut the output on (e.g. the fylker): every piece gets the "
    "--region-id-column of the region it lies in, under that name, and a piece in "
    "no region the nearest region's. Read per tile, so a layer cut on the tiling "
    "grid reads fastest.",
)
@click.option("--region-id-column", default=None, help="Id column of --region-layer.")
@click.option(
    "--split-class",
    "split_classes",
    multiple=True,
    type=(str, click.Path(exists=True, dir_okay=False, path_type=Path), str, str),
    help="Split a class by a polygon layer, as CLASS LAYER INSIDE OUTSIDE "
    "(repeatable): after the MMU the polygons of CLASS (a --class-system code or an "
    "index) are cut along the layer's outline; the parts inside become a class of "
    "their own, with the next free class id, and INSIDE and OUTSIDE give the "
    "delivered code and label of the two parts as 'CODE|label'. The polygon "
    "statistics and the lineage still describe the model's combined class.",
)
@click.option(
    "--output",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Delivery file (.gpkg / .parquet) the merged tiles are written to.",
)
@click.option(
    "-a",
    "--extra-attr",
    multiple=True,
    callback=_kv,
    help="Constant attributes as name=value. '{fid}' expands to a running id, "
    "'{pid}' to the id of the polygon the row is a piece of across the tiles and "
    "the --delivery-tiles cut, '{part}' to the piece's number within it "
    "(marinkart.postprocess.parents).",
)
@click.option(
    "-c",
    "--rename",
    multiple=True,
    callback=_kv,
    help="Rename a column for delivery, as internal=delivered (repeatable), e.g. -c class_name=nin_kode.",
)
@click.option(
    "--recode",
    multiple=True,
    callback=_kv,
    help="Replace a value of a column for delivery, as column:old=new "
    "(repeatable), e.g. source:burn=brent. Applied before --rename, so column is "
    "the internal name; other values stay as they are.",
)
@click.option(
    "--class-code-sep",
    default=None,
    help="Join the codes of a merged class with this separator in the delivered "
    "class columns (class_name, class_1..N, mmu_classes, burn_replaced_classes): "
    "'A + B' or 'A+B' in the class system becomes 'A|B' for '|'. The p_<class> "
    "column names keep the class system's names.",
)
@click.option("--layer", default="polygons", show_default=True)
@click.option("--workers", default=8, show_default=True)
@click.option("--limit", default=0, help="Process only the first N tiles (testing).")
@click.option(
    "--debug-tile",
    default=None,
    help="Run only this tile id and dump every intermediate stage.",
)
def run(
    raster: str,
    tiles: str,
    tile_id_column: str | None,
    aoi: str | None,
    output_dir: str,
    buffer_m: float,
    rules: tuple[tuple[str, str, str, float], ...],
    rule_ramps: tuple[tuple[str, str, float, str], ...],
    rule_donor_radius: float,
    calibration_weights: str,
    sigma: float,
    fill_radius: float,
    despeckle_px: int,
    tolerance: float,
    smooth_iterations: int,
    final_tolerance: float,
    precision: float,
    burn_layer: str | None,
    burn_where: str | None,
    burn_class_map: str,
    burn_code_column: str | None,
    burn_id_column: str | None,
    burn_hole_exclude: str,
    burn_hole_max_area: float,
    burn_only: str,
    burn_no_touch: str,
    burn_no_touch_far: str,
    burn_yield: str,
    min_area: float,
    min_area_class: str,
    polygon_stats: bool,
    top_classes: int,
    polygon_mean: dict[str, str],
    lineage: bool,
    class_system: str | None,
    delivery_tiles: Path | None,
    delivery_id_column: str | None,
    region_layer: Path | None,
    region_id_column: str | None,
    split_classes: tuple[tuple[str, Path, str, str], ...],
    output: Path,
    extra_attr: dict[str, str],
    rename: dict[str, str],
    recode: dict[str, str],
    class_code_sep: str | None,
    layer: str,
    workers: int,
    limit: int,
    debug_tile: str | None,
) -> None:
    """Run the full chain over every tile meeting the AOI and merge the result."""
    if (delivery_tiles is None) != (delivery_id_column is None):
        raise click.UsageError("--delivery-tiles and --delivery-id-column go together.")
    if (region_layer is None) != (region_id_column is None):
        raise click.UsageError("--region-layer and --region-id-column go together.")
    if region_layer and region_id_column not in pyogrio.read_info(region_layer)["fields"]:
        raise click.UsageError(f"--region-id-column {region_id_column} not in {region_layer}")
    if burn_hole_exclude and not burn_layer:
        raise click.UsageError("--burn-hole-exclude needs --burn-layer.")
    only_ids, no_touch_ids = _int_list(burn_only), _int_list(burn_no_touch)
    if (only_ids or no_touch_ids) and not burn_layer:
        raise click.UsageError("--burn-only and --burn-no-touch need --burn-layer.")
    if both := sorted(set(only_ids) & set(no_touch_ids)):
        raise click.UsageError(
            f"classes {both} are in both --burn-only and --burn-no-touch; "
            "burn-only already keeps a class away from the burn polygons"
        )
    rule_ids = (*_int_list(burn_hole_exclude), *only_ids, *no_touch_ids)
    if big := sorted(c for c in rule_ids if c >= 64):
        # refused classes are tracked as bits of a uint64 (raster.ban)
        raise click.UsageError(f"burn rules work on class ids 0-63, got {big}")
    no_touch_far = _pairs(burn_no_touch_far, float)
    if other := sorted(set(no_touch_far) - set(no_touch_ids)):
        raise click.UsageError(f"--burn-no-touch-far: classes {other} are not no-touch")
    if burn_code_column and not burn_layer:
        raise click.UsageError("--burn-code-column needs --burn-layer.")
    if burn_id_column and not burn_layer:
        raise click.UsageError("--burn-id-column needs --burn-layer.")
    yields = []
    for item in (burn_yield or "").split(","):
        if item.strip():
            c, sep, code = item.strip().partition(":")
            if not sep or not c.strip().isdigit() or not code.strip():
                raise click.UsageError(f"--burn-yield: expected CLASS:CODE, got {item!r}")
            yields.append((int(c), code.strip()))
    if yields and not burn_code_column:
        raise click.UsageError("--burn-yield needs --burn-code-column.")
    if burn_class_map and not burn_layer:
        raise click.UsageError("--burn-class-map needs --burn-layer.")
    if lineage and not (burn_layer or min_area > 0 or min_area_class):
        raise click.UsageError("--lineage needs --burn-layer or --min-area > 0.")
    rule_sources = [_rule_source(p) for _, p, _, _ in rules]
    ramp_sources = [_rule_source(p) for _, p, _, _ in rule_ramps]
    ramp_ends = []
    for c, p, lo, hi in rule_ramps:
        h, _, w = str(hi).partition(":")
        try:
            h, w = float(h), float(w) if w else 0.0
        except ValueError:
            raise click.UsageError(f"--rule-ramp {c} {p}: expected HIGH or HIGH:WEIGHT, got {hi!r}") from None
        if lo == h or not 0 <= w != 1:
            raise click.UsageError(f"--rule-ramp {c} {p}: needs LOW != HIGH, WEIGHT >= 0 and != 1")
        ramp_ends.append((h, w))
    if any(s["near"] for s in rule_sources + ramp_sources) and not burn_layer:
        raise click.UsageError("--rule near: needs --burn-layer.")
    try:
        weights = tuple(float(v) for v in (calibration_weights or "").split(",") if v.strip())
    except ValueError:
        raise click.UsageError(f"--calibration-weights: expected numbers, got {calibration_weights!r}") from None
    if not all(0 < w < float("inf") for w in weights):
        raise click.UsageError(f"--calibration-weights: every weight must be positive, got {weights}")
    for name, path in polygon_mean.items():
        if not Path(path).is_file():
            raise click.UsageError(f"--polygon-mean {name}: no such raster {path}")
    # checked again at the merge, but a clash found there costs the whole tile pass
    generated = {CLASS_COL, SOURCE_COL, BURN_CODE_COL, *LINEAGE_COLS}
    generated |= {PARENT_COL, BURN_ID_COL}
    generated |= {"tile_id", "area_m2", "rute_fkid", "grense_tile"}
    generated |= {"class_name", "class_description"}
    generated |= {f"confidence_{k}" for k in range(1, top_classes + 1)}
    generated |= {f"class_{k}" for k in range(2, top_classes + 1)}
    if region_id_column and (region_id_column in generated | set(polygon_mean) or region_id_column.startswith("p_")):
        raise click.UsageError(f"--region-id-column {region_id_column} is a column of its own")
    generated |= {region_id_column} - {None}
    if clash := sorted(n for n in polygon_mean if n in generated or n.startswith("p_")):
        raise click.UsageError(f"--polygon-mean names generated columns: {clash}")
    if clash := sorted((generated | set(polygon_mean)) & set(extra_attr)):
        raise click.UsageError(f"--extra-attr would overwrite existing columns: {clash}")
    recodes = _recode_map(recode)
    known = generated | set(polygon_mean) | set(extra_attr)
    # checked again at the merge, but a miss there costs the whole tile pass
    if absent := sorted(c for c in {*recodes, *rename} if c not in known and not c.startswith("p_")):
        raise click.UsageError(f"--recode/--rename name columns the run does not make: {absent}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logger.add(out / "postprocess.log", enqueue=True, level="INFO")
    t_all = time.time()
    ctx = click.get_current_context()
    (out / "options.yaml").write_text(yaml.safe_dump(_plain(ctx.params), sort_keys=False, allow_unicode=True))
    config = ctx.meta.get("postprocess_config")
    logger.info(f"options in {out / 'options.yaml'}" + (f" (defaults from {config})" if config else ""))

    with rasterio.open(raster) as src:
        crs = src.crs
        n_bands = src.count
        if weights and len(weights) != n_bands:
            raise click.UsageError(f"--calibration-weights: {len(weights)} weights for the {n_bands} bands of {raster}")
        if no_band := sorted(c for c in (*only_ids, *no_touch_ids) if c >= n_bands):
            raise click.UsageError(
                f"--burn-only/--burn-no-touch: classes {no_band} have no band in "
                f"{raster}; a class the model cannot give needs no rule"
            )
        for name, path in polygon_mean.items():
            with rasterio.open(path) as mean_src:
                try:
                    grid_offset(mean_src, src.transform, crs)
                except ValueError as e:
                    raise click.UsageError(f"--polygon-mean {name}: {e}") from None
        for s in rule_sources + ramp_sources:
            if not s["path"]:
                continue
            with rasterio.open(s["path"]) as rule_src:
                try:
                    grid_offset(rule_src, src.transform, crs)
                except ValueError as e:
                    raise click.UsageError(f"--rule: {e}") from None
        # the smoothed stack is off in the outer 4 * sigma of the buffered window,
        # a slope in the outer 4 * SIGMA + 1 px, a prob: in 4 * its SIGMA; a near:
        # distance needs the burn polygons up to D1 away
        both = rule_sources + ramp_sources
        px = [halo_pixels(sigma)]
        px += [
            4 * s["slope"] + 1 + (halo_pixels(s["slopestd"]) if s["slopestd"] else 0)
            for s in both
            if s["slope"] is not None
        ]
        px += [halo_pixels(s["prob"][1]) for s in both if s["prob"]]
        px += [halo_pixels(s["cover"][0]) for s in both if s["cover"]]
        margin = max(px) * abs(src.transform.a)
        margin = max([margin] + [s["near"][2] for s in both if s["near"]])
        if rules and rule_donor_radius + margin > buffer_m:
            raise click.UsageError(
                "--rule-donor-radius plus 4 * --sigma (or the margin a rule raster "
                "needs, if more: 4 * SIGMA + 1 px for slope: (plus 4 * STD for "
                "slopestd:), 4 * SIGMA for prob: and "
                "cover:, D1 for near:) may not exceed --buffer."
            )
    aoi_geom = read_aoi(Path(aoi), crs) if aoi else None
    tile_gdf = read_tiles(Path(tiles), tile_id_column, aoi_geom, crs)
    if debug_tile:
        tile_gdf = tile_gdf[tile_gdf.tile_id == debug_tile]
        if tile_gdf.empty:
            raise click.UsageError(f"tile {debug_tile!r} not in the selection")
    if limit:
        tile_gdf = tile_gdf.head(limit)
    if tile_gdf.empty:
        raise click.UsageError("no tiles selected")

    names = descriptions = None
    if class_system:
        # burn-only classes have no band, but burn polygons can carry them
        entries = load_class_system(class_system, burn_only=True)
        names = [e.code for e in entries]
        descriptions = [e.label for e in entries]
        n_model = sum(not e.burn_only for e in entries)
        logger.info(
            f"class system {class_system!r}: {n_model} classes"
            + (f" + {len(names) - n_model} burn-only" if len(names) > n_model else "")
        )
        if n_bands != n_model:
            raise click.UsageError(
                f"{raster} has {n_bands} bands but class system {class_system!r} has {n_model} classes"
            )

    def make_rule(c, s, op, v):
        kw = {}
        if s["prob"]:
            kw |= {
                "prob_class": _one_class(s["prob"][0], names, n_bands),
                "prob_sigma": s["prob"][1],
            }
        if s["near"]:
            kw |= {
                "near_class": _one_class(s["near"][0], names, None),
                "near_d0": s["near"][1],
                "near_d1": s["near"][2],
                "near_value": s["near"][3],
            }
        if s["cover"]:
            kw |= {"cover_sigma": s["cover"][0], "cover_height": s["cover"][1]}
        if s["slopestd"]:
            kw |= {"slope_std_sigma": s["slopestd"]}
        return Rule(_rule_classes(c, names, n_bands), s["path"], op, v, s["slope"], **kw)

    rule_list = tuple(make_rule(c, s, op, v) for (c, _, op, v), s in zip(rules, rule_sources, strict=True))
    ramp_list = tuple(
        (make_rule(c, s, ">=", h), lo, w)
        for (c, _, lo, _), s, (h, w) in zip(rule_ramps, ramp_sources, ramp_ends, strict=True)
    )
    split_list, split_names = _split_specs(split_classes, names, n_bands)

    def describe(r):
        if r.prob_class is not None:
            return f"the probability (sigma {r.prob_sigma:g} px) of class {r.prob_class}"
        if r.slope_std_sigma is not None:
            return (
                f"the variation (std, sigma {r.slope_std_sigma:g} px) of the slope "
                f"(sigma {r.slope_sigma:g} px) of {r.raster}"
            )
        if r.slope_sigma is not None:
            return f"the slope (sigma {r.slope_sigma:g} px) of {r.raster}"
        if r.cover_sigma is not None:
            return f"the cover (sigma {r.cover_sigma:g} px) of {r.raster} >= {r.cover_height:g}"
        return r.raster

    for r in rule_list:
        what = describe(r)
        threshold = f"{r.value:g}"
        if r.near_class is not None:
            threshold = (
                f"{r.near_value:g} up to {r.near_d0:g} m from the burn polygons of "
                f"class {r.near_class}, {r.value:g} from {r.near_d1:g} m"
            )
        logger.info(f"rule: classes {r.classes} impossible where {what} {r.op} {threshold}")
    for r, lo, w in ramp_list:
        logger.info(
            f"ramp: classes {r.classes} times 1 where {describe(r)} "
            f"{'<=' if lo < r.value else '>='} {lo:g}, "
            f"changing linearly to {w:g} at {r.value:g}"
        )
    if weights:
        logger.info(
            "calibration weights: " + ", ".join(f"{names[i] if names else i} {w:g}" for i, w in enumerate(weights))
        )
    cfg = TileConfig(
        raster=str(Path(raster).resolve()),
        buffer_m=buffer_m,
        rules=rule_list,
        rule_ramps=ramp_list,
        rule_donor_radius_m=rule_donor_radius,
        calibration_weights=weights,
        sigma=sigma,
        fill_radius_m=fill_radius,
        despeckle_pixels=despeckle_px,
        tolerance=tolerance,
        smooth_iterations=smooth_iterations,
        final_tolerance=final_tolerance,
        burn_layer=str(Path(burn_layer).resolve()) if burn_layer else None,
        burn_where=burn_where,
        burn_class_map=_pairs(burn_class_map, int),
        burn_code_column=burn_code_column,
        burn_id_column=burn_id_column,
        burn_hole_exclude=_int_list(burn_hole_exclude),
        burn_hole_max_area=burn_hole_max_area,
        burn_only=only_ids,
        burn_no_touch=no_touch_ids,
        burn_no_touch_far=no_touch_far,
        burn_yield=tuple(yields),
        min_area=min_area,
        class_min_area=_pairs(min_area_class, float),
        precision=precision,
        polygon_stats=polygon_stats,
        top_classes=top_classes,
        polygon_means={k: str(Path(v).resolve()) for k, v in polygon_mean.items()},
        lineage=lineage,
        class_names=names,
        class_descriptions=descriptions,
        delivery_tiles=str(delivery_tiles.resolve()) if delivery_tiles else None,
        delivery_id_column=delivery_id_column,
        region_layer=str(region_layer.resolve()) if region_layer else None,
        region_id_column=region_id_column,
        split_classes=split_list,
        split_names=split_names,
        intermediates_dir=str(out / "intermediates") if debug_tile else None,
    )
    logger.info(
        f"{len(tile_gdf)} tiles, buffer {buffer_m:g} m, sigma {sigma:g}, "
        f"mmu {min_area:g} m2, workers {workers}"
        + (
            f", burn-hole exclude {cfg.burn_hole_exclude} (holes <= {burn_hole_max_area:g} m2)"
            if cfg.burn_hole_exclude
            else ""
        )
        + (f", burn-only {cfg.burn_only}" if cfg.burn_only else "")
        + (f", burn no-touch {cfg.burn_no_touch}" if cfg.burn_no_touch else "")
        + (f" (kept on average further than {cfg.burn_no_touch_far} m)" if cfg.burn_no_touch_far else "")
    )

    jobs = []
    for _, row in tile_gdf.iterrows():
        core = row.geometry
        clip = shapely.intersection(core, aoi_geom).wkb if aoi_geom is not None else None
        jobs.append((row.tile_id, core.wkb, clip, cfg, str(out / "tiles")))

    results: list[dict] = []
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(_tile_job, j) for j in jobs]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="tiles", unit="tile"):
                results.append(fut.result()[1])
    else:
        for j in tqdm(jobs, desc="tiles", unit="tile"):
            results.append(_tile_job(j)[1])

    class_rows = [r for s in results for r in s.pop("classes", [])]
    df = pd.DataFrame(results)
    df.to_csv(out / "tile_stats.csv", index=False)
    if class_rows:
        classes = pd.DataFrame(class_rows)
        classes.to_csv(out / "class_stats.csv", index=False)
        totals = (
            classes.groupby(CLASS_COL)
            .agg(polygons=("polygons", "sum"), area_ha=("area_ha", "sum"))
            .sort_values("area_ha", ascending=False)
        )
        logger.info(f"\n{totals.round(1).to_string()}")

    logger.info(
        f"{len(jobs)} tiles in {time.time() - t_all:.0f}s; "
        f"{int(df.get('polygons_out', pd.Series(dtype=int)).sum()):,} polygons; "
        f"{float(df.get('area_ha_out', pd.Series(dtype=float)).sum()):,.1f} ha; "
        f"{int(df.get('invalid', pd.Series(dtype=int)).sum())} invalid"
    )
    if cfg.burn_only or cfg.burn_no_touch:
        total = {
            k: df[k].sum() if k in df else 0
            for k in (
                "burn_only_px",
                "burn_touch_px",
                "burn_touch_open_px",
                "burn_only_left",
                "burn_only_left_m2",
                "burn_touch_left",
                "burn_touch_left_m2",
            )
        }
        logger.info(
            f"burn rules: {total['burn_only_px']:,.0f} px refused burn-only, "
            f"{total['burn_touch_px']:,.0f} px refused no-touch "
            f"({total['burn_touch_open_px']:,.0f} core px in regions that leave "
            f"their tile window); left over: {total['burn_only_left']:.0f} burn-only "
            f"polygons ({total['burn_only_left_m2']:,.1f} m2), "
            f"{total['burn_touch_left']:.0f} touching ({total['burn_touch_left_m2']:,.1f} m2)"
        )
    logger.info(f"tile parquets kept in {out / 'tiles'}")
    _merge_tiles(
        out / "tiles",
        output,
        extra_attr,
        rename,
        layer,
        recode=recodes,
        class_code_sep=class_code_sep,
        polygon_stats=polygon_stats,
        top_classes=top_classes,
        polygon_means=tuple(polygon_mean),
        split_pairs=tuple((split_names[cls][0], split_names[inside][0]) for cls, _, inside in split_list),
    )
    if class_system:  # the QGIS style next to the output, as the qml command writes it
        config = click.get_current_context().meta.get("postprocess_config")
        qml.callback(
            class_system=class_system,
            raster=None,
            vector=Path(output),
            config_path=Path(config) if config else None,
        )
    logger.info(f"total {time.time() - t_all:.0f}s")


def _merge_tiles(
    tiles_dir: Path,
    output: Path,
    extra_attr: dict[str, str],
    rename: dict[str, str],
    layer: str,
    recode: dict[str, dict[str, str]] | None = None,
    class_code_sep: str | None = None,
    polygon_stats: bool = False,
    top_classes: int = 0,
    polygon_means: tuple[str, ...] = (),
    split_pairs: tuple[tuple[str, str], ...] = (),
) -> None:
    """Consolidate per-tile parquets into one .gpkg / .parquet.

    Running ids and column renaming happen here rather than per tile, because a
    ``{fid}`` template has to be numbered once across the whole output. So do the
    polygon statistics: every piece gets those of its whole polygon (its parent id;
    zonal.whole_polygon_stats, with the split classes' (outside, inside) codes in
    ``split_pairs``). The --class-code-sep and --recode values change here too, on
    the internal column names, before the renaming.
    """
    parts = sorted(tiles_dir.glob("tile_*.parquet"))
    if not parts:
        raise click.UsageError(f"no tile_*.parquet under {tiles_dir}")
    logger.info(f"merging {len(parts)} tile files")
    frames = [gpd.read_parquet(p) for p in tqdm(parts, desc="read", unit="file")]
    sizes = [len(f) for f in frames]
    gdf = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    del frames
    logger.info(f"{len(gdf):,} polygons, {gdf.area.sum() / 1e4:,.1f} ha")
    stats = polygon_stats or top_classes > 0 or bool(polygon_means)
    use_pid = stats or any("{pid" in t or "{part" in t for t in extra_attr.values())
    clash = [name for name in extra_attr if name in gdf.columns]
    if clash:
        raise click.UsageError(
            f"--extra-attr would overwrite existing columns: {clash} "
            "(e.g. source, which tells prediction rows from burn rows)"
        )
    ids = {"fid": np.arange(1, len(gdf) + 1)}
    if use_pid:
        if PARENT_COL not in gdf.columns:
            raise click.UsageError(f"'{{pid}}' and the polygon statistics need tile parquets with {PARENT_COL}")
        seam_files = [p.with_name("seams_" + p.name[len("tile_") :]) for p in parts]
        if missing := [p.name for p in seam_files if not p.is_file()]:
            raise click.UsageError(f"'{{pid}}': no seam records {missing[:5]}")
        keys = [c for c in PARENT_KEY if c in gdf.columns]
        ids["pid"], ids["part"], s = parent_ids(
            gdf,
            np.repeat(np.arange(len(parts)), sizes),
            [pd.read_parquet(p) for p in seam_files],
            keys,
        )
        logger.info(
            f"{ids['pid'].max():,} parent ids, at most {ids['part'].max():,} pieces; "
            f"seams {s['seam_m'] / 1e3:,.1f} km, {s['linked_m'] / 1e3:,.1f} km linked "
            f"by {s['links']:,} links ({s['links_skipped']} refused as same-key "
            f"neighbours)"
        )
    if stats:
        own = gdf["class_name"] if "class_name" in gdf.columns else gdf[CLASS_COL]
        columns = whole_polygon_stats(
            gdf,
            ids["pid"],
            gdf.geometry.area.to_numpy(),
            own.astype(str).to_numpy(),
            (gdf[SOURCE_COL] == SOURCE_BURN).to_numpy(),
            top_classes,
            polygon_means,
            split_pairs,
        )
        at = gdf.columns.get_loc(CLASS_COL) + 1
        for name, values in columns.items():
            if name in gdf.columns:
                gdf[name] = values
            else:  # the top classes, after the class
                gdf.insert(at, name, values)
                at += 1
        if not polygon_stats:
            gdf = gdf.drop(columns=[c for c in columns if c.startswith("p_")])
        logger.info(f"polygon statistics of {ids['pid'].max():,} polygons")
    for name, template in extra_attr.items():
        for field, width in ID_FIELD.findall(template):
            if field in ids and ids[field].max() >= 10 ** int(width):
                raise click.UsageError(
                    f"--extra-attr {name}: {field} up to {ids[field].max():,} does not fit {width} digits"
                )
        used = [k for k in ids if "{" + k in template]
        if used:
            values = zip(*(ids[k].tolist() for k in used), strict=True)
            gdf[name] = [template.format(**dict(zip(used, v, strict=True))) for v in values]
        else:
            gdf[name] = template
    gdf = gdf.drop(columns=[c for c in (PARENT_COL, BURN_ID_COL) if c in gdf.columns])
    if class_code_sep is not None:
        cols = [c for c in gdf.columns if c in CLASS_CODE_COLS or re.fullmatch(r"class_\d+", str(c))]
        for c in cols:
            has = gdf[c].notna()
            gdf.loc[has, c] = gdf.loc[has, c].str.replace(r"\s*\+\s*", class_code_sep, regex=True)
        logger.info(f"merged class codes joined with {class_code_sep!r} in {cols}")
    for col, mapping in (recode or {}).items():
        if col not in gdf.columns:
            raise click.UsageError(f"--recode names an absent column: {col}")
        gdf[col] = gdf[col].map(lambda v, m=mapping: m.get(str(v), v))
        logger.info(f"recoded {col}: {mapping}")
    if rename:
        missing = [c for c in rename if c not in gdf.columns]
        if missing:
            raise click.UsageError(f"--rename names absent columns: {missing}")
        taken = [v for k, v in rename.items() if v in gdf.columns and v != k]
        if taken:
            raise click.UsageError(
                f"--rename targets columns that already exist: {taken} (e.g. rute_fkid is added by --delivery-tiles)"
            )
        gdf = gdf.rename(columns=rename)
        logger.info(f"renamed {len(rename)} columns: {rename}")
    write_vector(gdf, output, layer=layer)


@main.command()
@click.option(
    "--class-system",
    type=click.Choice(available_class_systems()),
    required=True,
    help="Named class system (marinkart/class_systems.yaml) to style with.",
)
@click.option(
    "--raster",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Paletted-raster style, written as '<raster>.qml' next to it.",
)
@click.option(
    "--vector",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Categorized style for a polygon layer, written as '<vector>.qml'.",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="The run's --config: its split-class entries add their inside classes "
    "(in a darker shade of the split class's colour) and relabel the split class, "
    "and the vector style keys on the name its rename gives class_id.",
)
def qml(
    class_system: str,
    raster: Path | None,
    vector: Path | None,
    config_path: Path | None,
) -> None:
    """Write a QGIS .qml sidecar for a class raster or a polygon layer."""
    if (raster is None) == (vector is None):
        raise click.UsageError("Provide exactly one of --raster or --vector.")
    kind = "raster" if raster is not None else "vector"
    out_path = (raster or vector).with_suffix(".qml")

    entries = load_class_system(class_system, burn_only=True)
    attribute = CLASS_COL
    if config_path is not None:
        run_cfg = yaml.safe_load(config_path.read_text()) or {}
        attribute = (run_cfg.get("rename") or {}).get(CLASS_COL, CLASS_COL)
        specs = run_cfg.get("split-class", run_cfg.get("split_class")) or []
        if specs:
            names = [e.code for e in entries]
            n_model = sum(not e.burn_only for e in entries)
            split, labels = _split_specs(tuple(tuple(s) for s in specs), names, n_model)
            by_idx = {e.idx: e for e in entries}
            for cls, _, inside in split:
                base = by_idx[cls]
                darker = (*(int(c * 0.65) for c in base.color[:3]), base.color[3])
                by_idx[cls] = ClassEntry(cls, *labels[cls], base.color, base.burn_only)
                by_idx[inside] = ClassEntry(inside, *labels[inside], darker)
            entries = [by_idx[k] for k in sorted(by_idx)]
    text = build_raster_qml(entries) if kind == "raster" else build_vector_qml(entries, attribute)
    out_path.write_text(text)
    logger.info(f"wrote {out_path} ({kind}, {len(entries)} classes, {class_system!r})")


if __name__ == "__main__":
    main()
