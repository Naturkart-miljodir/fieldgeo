"""Rule-based NiN candidate labels: polygons where a rule over map layers holds, and their check against fieldwork.

generate: reads the inputs of a rule config (configs/) on one window, derives the layers of the config's domain
(domains/), evaluates each rule cell by cell and writes the 8-connected regions where it holds (holes below
fill_holes_below_m2 filled, at least the class's minimum area) to a GeoPackage with the columns nin_code and area_m2.
evaluate: precision and recall per class against field-observed NiN polygons.

    python scripts/rule_labels/rule_labels.py generate --config scripts/rule_labels/configs/kilde.yaml \\
        --input pred=outputs/fjell/predict/fjell_nin_pred_raw.tif --input dtm=data/fjell/inputs/dtm.tif \\
        --input fjell_aoi=data/fjell/postprocess/zones/fjell_overgangssone.gpkg \\
        --bounds 510750 7381250 513250 7383750 --output kilde.gpkg
    python scripts/rule_labels/rule_labels.py evaluate --labels kilde.gpkg \\
        --field outputs/nin/harmonized/naturkart_fjell_fieldwork.parquet --report-dir kilde_evaluation
"""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
import yaml
from engine import CRS, Window
from loguru import logger
from rasterio.features import shapes

BATCH = 200_000  # output polygons overlaid on the field polygons at a time


@click.group()
def cli() -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")


def domain_inputs(domain) -> set[str]:
    return set(domain.RASTERS) | set(domain.VECTORS)


def read_config(path: Path, bindings: tuple[str, ...]) -> tuple[dict, object, SimpleNamespace, dict[str, str]]:
    """The config, its domain module, its parameters and its inputs with the --input files in place."""
    cfg = yaml.safe_load(path.read_text())
    domain = importlib.import_module(f"domains.{cfg['domain']}")
    params = cfg.get("params") or {}
    missing, unknown = set(domain.PARAMS) - set(params), set(params) - set(domain.PARAMS)
    if missing or unknown:
        raise click.ClickException(f"params: missing {sorted(missing)}, unknown {sorted(unknown)}")
    inputs = {name: str(value) for name, value in cfg["inputs"].items()}
    for binding in bindings:
        name, sep, value = binding.partition("=")
        if not sep or name not in inputs:
            raise click.ClickException(f"--input {binding}: expected NAME=PATH with NAME one of {sorted(inputs)}")
        inputs[name] = value
    if unknown := set(inputs) - domain_inputs(domain):
        raise click.ClickException(f"inputs {sorted(unknown)} are not read by domain {cfg['domain']}")
    if missing := domain_inputs(domain) - getattr(domain, "OPTIONAL", set()) - set(inputs):
        raise click.ClickException(f"domain {cfg['domain']} needs the inputs {sorted(missing)}")
    if unset := sorted(name for name, value in inputs.items() if value.startswith("<")):
        raise click.ClickException(f"inputs without a file: {unset}; give --input NAME=PATH")
    return cfg, domain, SimpleNamespace(**params), inputs


def polygonize(mask: np.ndarray, transform) -> np.ndarray:
    """Polygons of the 8-connected regions of ``mask``, split where a region touches itself at a corner."""
    if not mask.any():
        return np.empty(0, object)
    geoms = [
        shapely.geometry.shape(g) for g, _ in shapes(mask.astype(np.uint8), mask, connectivity=8, transform=transform)
    ]
    parts = shapely.get_parts(shapely.make_valid(np.array(geoms, object), method="structure", keep_collapsed=False))
    return parts[shapely.get_type_id(parts) == shapely.GeometryType.POLYGON]


def fill_holes(polys: np.ndarray, below_m2: float) -> np.ndarray:
    """The polygons without their holes smaller than ``below_m2``."""
    out = []
    for poly in polys:
        keep = [ring for ring in poly.interiors if shapely.Polygon(ring).area >= below_m2]
        out.append(shapely.Polygon(poly.exterior, keep) if len(keep) < len(poly.interiors) else poly)
    return np.array(out, object)


@cli.command()
@click.option("--config", "config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--input", "bindings", multiple=True, metavar="NAME=PATH", help="File of a config input (repeatable).")
@click.option("--bounds", type=float, nargs=4, required=True, help="Area to label: west south east north.")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True, help="GeoPackage.")
def generate(config_path: Path, bindings: tuple[str, ...], bounds: tuple[float, ...], output: Path) -> None:
    """Candidate polygons of every rule of a config inside --bounds (EPSG:25833)."""
    cfg, domain, params, inputs = read_config(config_path, bindings)
    rules = {str(code): compile(str(expr), str(code), "eval") for code, expr in cfg["rules"].items()}
    for code, rule in rules.items():
        if unknown := set(rule.co_names) - set(domain.LAYERS):
            raise click.ClickException(f"rule {code}: unknown layers {sorted(unknown)}; see domains/{cfg['domain']}.py")

    res = float(cfg["res_m"])
    window = Window(bounds, res, domain.buffer_m(params, res), inputs, domain.RASTERS)
    logger.info(f"{cfg['name']}: {window.shape[1]} x {window.shape[0]} cells of {res:g} m with the buffer")
    layers = domain.derive(window, params)
    if layers is None:
        logger.info("no candidates: the window lacks what every rule needs")
        rules = {}

    min_area = cfg.get("min_area_m2_by_class") or {}
    codes, geoms = [], []
    for code, rule in rules.items():
        if missing := set(rule.co_names) - set(layers):
            raise click.ClickException(f"rule {code} needs {sorted(missing)}: add the inputs they are derived from")
        holds = np.asarray(eval(rule, {"__builtins__": {}}, layers), bool)[window.inner]
        polys = polygonize(holds, window.inner_transform)
        if cfg.get("fill_holes_below_m2"):
            polys = fill_holes(polys, float(cfg["fill_holes_below_m2"]))
        polys = polys[shapely.area(polys) >= float(min_area.get(code, cfg["min_area_m2"]))]
        logger.info(f"{code}: {len(polys)} polygons, {shapely.area(polys).sum() / 1e4:.2f} ha")
        codes += [code] * len(polys)
        geoms += list(polys)

    gdf = gpd.GeoDataFrame(
        {"nin_code": pd.Series(codes, dtype=object), "area_m2": shapely.area(geoms)}, geometry=geoms, crs=CRS
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output, layer=cfg["name"], driver="GPKG", engine="pyogrio", geometry_type="Polygon")
    logger.info(f"wrote {len(gdf)} polygons to {output}")


def field_polygons(paths: tuple[Path, ...]) -> gpd.GeoDataFrame:
    """Positive field polygons with a hovedtype, one row per geometry and dataset with its types joined by ';'."""
    cols = ["dataset_id", "source_batch", "nin3_hovedtype", "geometry_hash", "label_type", "geometry"]
    frames = [gpd.read_parquet(p, columns=cols).to_crs(CRS) for p in paths]
    g = pd.concat(frames, ignore_index=True)
    g = g[(g.label_type == "positive") & g.nin3_hovedtype.notna()]
    field = (
        g.groupby(["dataset_id", "geometry_hash"], sort=False)
        .agg(
            source_batch=("source_batch", "first"),
            field_types=("nin3_hovedtype", lambda s: ";".join(sorted(set(s)))),
            geometry=("geometry", "first"),
        )
        .reset_index()
    )
    return gpd.GeoDataFrame(field, geometry="geometry", crs=CRS)


def class_cover(field: gpd.GeoDataFrame, labels: Path, layer: str | None) -> pd.DataFrame:
    """Share of each field polygon covered by each candidate class (polygons of one class never overlap)."""
    geoms = field.geometry.values
    tree = shapely.STRtree(geoms)
    parts = []
    n = pyogrio.read_info(labels, layer=layer)["features"]
    for start in range(0, n, BATCH):
        out = pyogrio.read_dataframe(labels, layer=layer, columns=["nin_code"], skip_features=start, max_features=BATCH)
        out = out.to_crs(CRS)
        o, f = tree.query(out.geometry.values, predicate="intersects")
        area = shapely.area(shapely.intersection(out.geometry.values[o], geoms[f]))
        parts.append(pd.DataFrame({"field": f, "nin_code": out.nin_code.values[o], "area": area}))
    if not parts or not sum(len(p) for p in parts):
        return pd.DataFrame(index=field.index)
    cover = pd.concat(parts).groupby(["field", "nin_code"]).area.sum().unstack(fill_value=0.0)
    cover = cover.div(shapely.area(geoms)[cover.index], axis=0)
    return cover.reindex(field.index, fill_value=0.0)


def hovedtyper(code: str) -> set[str]:
    """Hovedtyper of a code: 'NA-TI01|NA-TM06' -> both, a KLE or grunntype such as 'VC04-M020-01' -> 'NA-VC04'."""
    return {part if part.startswith("NA-") else f"NA-{part.split('-')[0]}" for part in code.split("|")}


def scores(field: pd.DataFrame, code: str, min_cover: float) -> dict:
    hit = field[code] >= min_cover
    match = field.field_types.map(lambda t: bool(hovedtyper(code) & {c for p in t.split(";") for c in p.split("|")}))
    n_hit, n_true, tp = int(hit.sum()), int(match.sum()), int((hit & match).sum())
    return {
        "nin_code": code,
        "field_polygons_of_class": n_true,
        "hits": n_hit,
        "true_hits": tp,
        "precision_pct": round(100 * tp / n_hit, 1) if n_hit else np.nan,
        "recall_pct": round(100 * tp / n_true, 1) if n_true else np.nan,
    }


@cli.command()
@click.option("--labels", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--layer", help="Layer of --labels (default: the first).")
@click.option(
    "--field",
    "field_paths",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    multiple=True,
    required=True,
    help="Harmonized NiN parquet of field-observed polygons (repeatable).",
)
@click.option("--min-cover", default=0.5, show_default=True, help="Share of a field polygon a class must cover.")
@click.option("--report-dir", type=click.Path(file_okay=False, path_type=Path), required=True)
def evaluate(
    labels: Path, layer: str | None, field_paths: tuple[Path, ...], min_cover: float, report_dir: Path
) -> None:
    """Precision and recall per candidate class against field polygons, at hovedtype level.

    A field polygon is hit by a class when the class covers at least --min-cover of it. Precision: share of the hit
    polygons whose field type is the class; recall: share of the field polygons of the class that are hit. Field
    sampling is not representative of the landscape, so precision is relative to the sampled class mix.
    """
    field = field_polygons(field_paths)
    logger.info(f"{len(field)} field polygons from {', '.join(sorted(field.dataset_id.unique()))}")
    cover = class_cover(field, labels, layer)
    codes = sorted(cover.columns)
    field = pd.concat([field.drop(columns="geometry"), cover], axis=1)

    summary = pd.DataFrame([scores(field, c, min_cover) for c in codes])
    confusion = pd.DataFrame({c: field.field_types[field[c] >= min_cover].value_counts() for c in codes})
    by_batch = pd.DataFrame(
        [{"source_batch": b, **scores(sub, c, min_cover)} for b, sub in field.groupby("source_batch") for c in codes]
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(report_dir / "summary.csv", index=False)
    confusion.fillna(0).astype(int).to_csv(report_dir / "confusion.csv")
    if len(by_batch):
        by_batch[by_batch.hits > 0].to_csv(report_dir / "by_batch.csv", index=False)
    logger.info(f"per class (hit = cover >= {min_cover:.0%}):\n{summary.to_string(index=False)}")
    logger.info(f"wrote the tables to {report_dir}")


if __name__ == "__main__":
    cli()
