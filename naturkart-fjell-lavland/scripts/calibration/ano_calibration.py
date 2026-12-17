"""Calibration weights for `naturkart postprocess`, fitted against ANO circles.

ANO (Arealrepresentativ naturovervåking, Miljødirektoratet) records a NiN hovedtype in 250 m2 circles laid out as an
area-representative sample. The weights move the class shares of the map inside the circles towards the recorded ones.

extract: the probabilities the postprocess multiplies by the weights (smoothed, rules and ramps of the config applied)
for every pixel inside an ANO circle, next to the class ANO recorded.
fit: the `calibration-weights` block of the config from that table, and the class shares before and after.

    uv run python scripts/calibration/ano_calibration.py extract --raster PREFIX_nin_pred_raw.tif \\
        --config configs/postprocess/fjell.yaml --ano ano_250m2.parquet -o pixels.parquet
    uv run python scripts/calibration/ano_calibration.py fit --table pixels.parquet --class-system fjell \\
        -o weights.yaml --summary summary.csv
"""

import sys
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
import yaml
from loguru import logger
from rasterio.features import rasterize
from scipy.optimize import minimize
from tqdm import tqdm

from naturkart.class_systems import load_class_system
from naturkart.postprocess.cli import _one_class, _rule_classes, _rule_source
from naturkart.postprocess.pipeline import TileConfig, _read_burn_layer, _read_window, _rule_bands
from naturkart.postprocess.raster import smooth_probabilities, valid_mask
from naturkart.postprocess.rules import Rule, apply_ramps, apply_rules

CELL = 1000.0  # m; the circles of one grid cell share a window
RIDGE = 10.0  # penalty on the squared log factors
EPS = 1e-3  # added to a circle's probability before the log
MIN_CIRCLES = 20  # a class with fewer ANO circles keeps weight 1
STRENGTH = 0.5  # share of the fitted log factor that goes into the weight
CAP = (0.5, 2.0)  # limits of a weight


def read_vector(path: str, crs: rasterio.CRS) -> gpd.GeoDataFrame:
    gdf = gpd.read_parquet(path) if path.endswith(".parquet") else gpd.read_file(path)
    return gdf.to_crs(crs)


def read_circles(
    ano: str, aoi: str | None, labels: str | None, classes: dict[str, int], crs: rasterio.CRS
) -> gpd.GeoDataFrame:
    """The latest visit of every ANO circle whose hovedtype falls in one class, inside ``aoi`` and off ``labels``."""
    gdf = read_vector(ano, crs).sort_values("survey_date").drop_duplicates("polygon_id", keep="last")
    ids = [{classes.get(part, -1) for part in str(code).split("|")} for code in gdf.nin3_hovedtype]
    gdf["ano_class"] = [i.pop() if len(i) == 1 else -1 for i in ids]
    gdf = gdf[(gdf.ano_class >= 0) & (gdf.nin_coverage_pct > 0)]
    if aoi:
        centres = shapely.STRtree(gdf.centroid.to_numpy())
        gdf = gdf.iloc[np.unique(centres.query(read_vector(aoi, crs).geometry.to_numpy(), predicate="contains")[1])]
    if labels:
        tree = shapely.STRtree(read_vector(labels, crs).geometry.to_numpy())
        gdf = gdf.drop(gdf.index[np.unique(tree.query(gdf.geometry.to_numpy(), predicate="intersects")[0])])
    return gdf


def tile_config(cfg: dict, raster: str, names: list[str], n_bands: int) -> TileConfig:
    """The options of a postprocess config that act before the calibration, as `naturkart postprocess` reads them."""

    def rule(classes: str, token: str, op: str, value: float) -> Rule:
        s = _rule_source(str(token))
        kw = {}
        if s["prob"]:
            kw |= {"prob_class": _one_class(s["prob"][0], names, n_bands), "prob_sigma": s["prob"][1]}
        if s["near"]:
            kw |= {"near_class": _one_class(s["near"][0], names, None)}
            kw |= dict(zip(("near_d0", "near_d1", "near_value"), s["near"][1:], strict=True))
        if s["cover"]:
            kw |= {"cover_sigma": s["cover"][0], "cover_height": s["cover"][1]}
        if s["slopestd"]:
            kw |= {"slope_std_sigma": s["slopestd"]}
        return Rule(_rule_classes(str(classes), names, n_bands), s["path"], op, float(value), s["slope"], **kw)

    ramps = []
    for classes, token, low, high in cfg.get("rule_ramp", []):
        high, _, end = str(high).partition(":")
        ramps.append((rule(classes, token, ">=", high), float(low), float(end or 0)))
    burn_map = cfg.get("burn_class_map") or {}
    if isinstance(burn_map, str):
        burn_map = dict(pair.split(":") for pair in burn_map.split(","))
    return TileConfig(
        raster=raster,
        buffer_m=float(cfg.get("buffer", 256)),
        rules=tuple(rule(*r) for r in cfg.get("rule", [])),
        rule_donor_radius_m=float(cfg.get("rule_donor_radius", 200)),
        rule_ramps=tuple(ramps),
        sigma=float(cfg.get("sigma", 5)),
        burn_layer=cfg.get("burn_layer"),
        burn_where=cfg.get("burn_where"),
        burn_class_map={int(a): int(b) for a, b in burn_map.items()},
    )


def probabilities(
    tile: TileConfig, raw: np.ndarray, transform: rasterio.Affine, crs: rasterio.CRS, bounds: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """The smoothed probabilities with the rules and ramps applied, and the pixels inside a burn polygon."""
    pixel = abs(transform.a)
    valid = valid_mask(raw, tile.nodata)
    layer = _read_burn_layer(tile, bounds, crs) if tile.burn_layer else None
    probs = smooth_probabilities(raw, tile.sigma, tile.nodata)
    burn_dist: dict[int, np.ndarray] = {}
    if tile.rules:
        bands = _rule_bands(tile.rules, raw, layer, transform, crs, pixel, tile.nodata, burn_dist)
        apply_rules(probs, valid, tile.rules, bands, pixel, tile.rule_donor_radius_m)
    if tile.rule_ramps:
        ramp_rules = tuple(r for r, _, _ in tile.rule_ramps)
        bands = _rule_bands(ramp_rules, raw, layer, transform, crs, pixel, tile.nodata, burn_dist)
        apply_ramps(probs, valid, tile.rule_ramps, bands)
    burn = np.zeros(valid.shape, bool)
    if layer is not None and len(layer):
        burn = rasterize(layer.geometry, valid.shape, transform=transform, dtype="uint8").astype(bool)
    return probs, burn


def pixels_inside(
    circles: gpd.GeoSeries, transform: rasterio.Affine, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row, column and circle number of every pixel whose centre lies inside a circle."""
    out = []
    for i, circle in enumerate(circles):
        x0, y0, x1, y1 = circle.bounds
        c0, r0 = (int(v) for v in ~transform * (x0, y1))
        c1, r1 = (int(v) + 1 for v in ~transform * (x1, y0))
        rows, cols = np.mgrid[max(r0, 0) : min(r1, shape[0]), max(c0, 0) : min(c1, shape[1])]
        xs, ys = transform * (cols + 0.5, rows + 0.5)
        inside = shapely.contains_xy(circle, xs, ys)
        out.append((rows[inside], cols[inside], np.full(inside.sum(), i)))
    rows, cols, which = (np.concatenate(part) for part in zip(*out, strict=True))
    return rows, cols, which


def log_factors(p: np.ndarray, circle: np.ndarray, hit: np.ndarray, lead: np.ndarray, free: list[int]) -> np.ndarray:
    """Log factor per class: the highest summed log of the circles' mean probability of their ANO class, with a ridge.

    ``p`` (pixels, classes) probabilities, ``circle`` (pixels) circle number, ``hit`` (pixels, classes) the ANO class.
    """
    spread = (lead[:, None] == np.array(free)).astype(float)  # class -> its free parameter
    n_px = np.bincount(circle)

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        q = p * np.exp(spread @ theta)
        q /= q.sum(axis=1, keepdims=True)
        own = np.einsum("nk,nk->n", q, hit)
        mean = np.bincount(circle, weights=own) / n_px
        w = (1 / ((mean + EPS) * n_px))[circle]
        grad = (w * own) @ q - np.einsum("n,nk,nk->k", w, q, hit)
        return -np.log(mean + EPS).sum() + RIDGE * (theta**2).sum(), spread.T @ grad + 2 * RIDGE * theta

    res = minimize(loss, np.zeros(len(free)), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    logger.info(f"{len(free)} factors fitted on {len(n_px)} circles: {res.nit} iterations, {res.message}")
    return spread @ res.x


def class_shares(p: np.ndarray, circle: np.ndarray) -> np.ndarray:
    """Share of each class among the pixels of each circle, a pixel's class being its largest probability."""
    counts = np.zeros((circle.max() + 1, p.shape[1]))
    np.add.at(counts, (circle, p.argmax(axis=1)), 1)
    return counts / counts.sum(axis=1, keepdims=True)


@click.group()
def cli() -> None:
    logger.remove()
    logger.add(lambda m: tqdm.write(m, end="", file=sys.stderr), level="INFO")


@cli.command()
@click.option("--raster", required=True, type=click.Path(exists=True, dir_okay=False), help="Raw probabilities.")
@click.option("--config", required=True, type=click.Path(exists=True, dir_okay=False), help="Postprocess config.")
@click.option("--ano", required=True, type=click.Path(exists=True), help="Harmonized ANO circles.")
@click.option("--aoi", type=click.Path(exists=True), help="Polygons that must hold the centre of a circle.")
@click.option("--labels", type=click.Path(exists=True), help="Label polygons: circles that meet one are left out.")
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False), help="Pixel table (Parquet).")
def extract(raster: str, config: str, ano: str, aoi: str | None, labels: str | None, output: str) -> None:
    """The class probabilities after the rules for every pixel inside an ANO circle."""
    cfg = {str(k).replace("-", "_"): v for k, v in yaml.safe_load(Path(config).read_text()).items()}
    entries = load_class_system(cfg["class_system"], burn_only=True)
    classes = {part.strip(): e.idx for e in entries if not e.burn_only for part in e.code.split("+")}
    frames = []
    with rasterio.open(raster) as src:
        tile = tile_config(cfg, raster, [e.code for e in entries], src.count)
        circles = read_circles(ano, aoi, labels, classes, src.crs)
        logger.info(f"{len(circles)} ANO circles with a class of {cfg['class_system']}")
        centre = circles.centroid
        for _, group in tqdm(circles.groupby([centre.x // CELL, centre.y // CELL]), desc="windows"):
            x0, y0, x1, y1 = group.total_bounds
            bounds = (x0 - tile.buffer_m, y0 - tile.buffer_m, x1 + tile.buffer_m, y1 + tile.buffer_m)
            read = _read_window(src, bounds)
            if read is None:
                continue
            raw, _, transform = read
            probs, burn = probabilities(tile, raw, transform, src.crs, bounds)
            rows, cols, which = pixels_inside(group.geometry, transform, raw.shape[1:])
            xs, ys = transform * (cols + 0.5, rows + 0.5)
            frame = pd.DataFrame(
                {
                    "circle": group.polygon_id.to_numpy()[which],
                    "ano_class": group.ano_class.to_numpy()[which],
                    "coverage": group.nin_coverage_pct.to_numpy()[which],
                    "x": xs,
                    "y": ys,
                    "burn": burn[rows, cols],
                }
                | {f"p{k}": band[rows, cols] for k, band in enumerate(probs)}
            )
            frames.append(frame[probs[0, rows, cols] != tile.nodata])
    if not frames:
        raise click.UsageError("no ANO circle with a class on the raster")
    table = pd.concat(frames, ignore_index=True)
    table.to_parquet(output)
    logger.info(f"{output}: {len(table)} pixels of {table.circle.nunique()} circles")


@cli.command()
@click.option("--table", required=True, type=click.Path(exists=True, dir_okay=False), help="Pixel table of extract.")
@click.option("--class-system", required=True, help="Class system of the domain.")
@click.option("--fixed", default="", help="Classes that keep weight 1 (band indices, comma-separated).")
@click.option("--tie", default="", help="A:B pairs: class A takes the weight of class B and shares its ANO circles.")
@click.option("--exclude", default="", help="Classes left out with their circles (the classes of the burn layer).")
@click.option("-o", "--output", required=True, type=click.Path(dir_okay=False), help="Weights block (YAML).")
@click.option("--summary", required=True, type=click.Path(dir_okay=False), help="Class shares before, after (CSV).")
def fit(table: str, class_system: str, fixed: str, tie: str, exclude: str, output: str, summary: str) -> None:
    """The calibration weights from the pixel table of extract."""
    entries = load_class_system(class_system)
    k = len(entries)
    lead = np.arange(k)  # a tied class counts as its lead class
    for pair in filter(None, tie.split(",")):
        a, b = map(int, pair.split(":"))
        lead[a] = b
    left_out = {int(c) for c in exclude.split(",") if c}
    px = pd.read_parquet(table)
    n = np.bincount(lead[px.groupby("circle").ano_class.first()], minlength=k)
    left_out |= {c for c in range(k) if n[lead[c]] == 0}
    keep_one = left_out | {int(c) for c in fixed.split(",") if c}
    free = [c for c in range(k) if lead[c] == c and n[c] >= MIN_CIRCLES and c not in keep_one]
    if not free:
        raise click.UsageError(f"no class has {MIN_CIRCLES} ANO circles")

    # burn pixels take their class from the burn layer; a class left out has no probability
    px = px[~px.burn & ~px.ano_class.isin(left_out)]
    p = px[[f"p{c}" for c in range(k)]].to_numpy(np.float64)
    p[:, sorted(left_out)] = 0
    px, p = px[p.any(axis=1)], p[p.any(axis=1)]
    circle, _ = pd.factorize(px.circle)
    target = lead[px.ano_class.to_numpy()]
    b = log_factors(p, circle, lead == target[:, None], lead, free)
    weights = np.clip(np.round(np.exp(STRENGTH * b), 1), *CAP)
    lines = [f"  - {w:.1f}  # {e.idx} {e.code} {e.label}" for e, w in zip(entries, weights, strict=True)]
    Path(output).write_text("calibration-weights:\n" + "\n".join(lines) + "\n")

    first = np.unique(circle, return_index=True)[1]
    ano, target = px.ano_class.to_numpy()[first], target[first]
    cover = np.minimum(px.coverage.to_numpy()[first] / 100, 1)
    shares = {"before": class_shares(p, circle), "after": class_shares(p * weights, circle)}
    per_class = pd.DataFrame(
        {
            "class": [e.idx for e in entries],
            "code": [e.code for e in entries],
            "name": [e.label for e in entries],
            "weight": weights,
            "circles": np.bincount(ano, minlength=k),
            "ano_share_pct": 100 * np.bincount(ano, weights=cover, minlength=k) / cover.sum(),
        }
        | {f"map_share_{name}_pct": 100 * s.mean(axis=0) for name, s in shares.items()}
    )
    per_class.round(3).to_csv(summary, index=False)
    for name, s in shares.items():
        s = s @ (lead[:, None] == np.arange(k))  # tied classes count as one
        agreement = np.minimum(s[np.arange(len(ano)), target], cover) / cover
        match = s.argmax(axis=1) == target
        logger.info(f"{name}: agreement with ANO {agreement.mean():.3f}, largest class right in {match.mean():.3f}")
    logger.info(f"{output}: weights {' '.join(f'{w:.1f}' for w in weights)}")


if __name__ == "__main__":
    cli()
