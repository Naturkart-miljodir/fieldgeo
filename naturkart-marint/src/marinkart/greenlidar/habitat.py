"""Habitat maps and polygons from the greenlidar model's 1 m substrate and vegetation probabilities.

**Habitat per cell.** The two heads combine into four habitat classes by which pairs exist:

  0 SEDIMENT         no vegetation on soft or mixed substrate
  1 ANGIO            eelgrass on soft or mixed substrate
  2 BROWN_ALGAE      brown algae, on any substrate
  3 UNDERWATER_ROCK  no vegetation on stones/boulders or bedrock
  4 NO_SIGNAL        no recoverable signal (a depth rule, below)

P(class) is the sum of P(substrate) x P(vegetation) over the class's pairs, renormalised over the allowed pairs
(eelgrass on stones/boulders or bedrock is not one). Where the vegetation head's P(vegetation) = 1 - P(none) is below
``eelgrass_min_veg``, the eelgrass share goes to SEDIMENT: sparse vegetation on sand is not called eelgrass.

**Depth.** The zones use the 9 m mean depth (on flat seabed near a threshold the 1 m depth flickers across it); empty
depth cells are first filled with the mean of their 15 m window. Every class to ``habitat_depth``, SEDIMENT also to
``sediment_depth``; between ``habitat_depth`` and ``no_signal_depth`` a cell that is not SEDIMENT is left empty (the
signal fades over a range, not at a line); NO_SIGNAL from ``no_signal_depth`` where not SEDIMENT, and everywhere
from ``sediment_depth`` (with or without a prediction) to ``max_depth``; deeper cells (by their own depth) are empty.

**Post-processing.** The four habitat probabilities are smoothed (Gaussian, ``sigma`` cells, normalised over the
cells with a prediction); UNDERWATER_ROCK is refused (the cell takes the likeliest other class of its unsmoothed
probabilities, or the class of the nearest cell within 200 m); regions under ``despeckle`` cells are merged into
their largest neighbour; the depth rules are applied again.

**Small regions (fix).** A region the merge cannot reach (enclosed by cells without a class: gaps in the seabed
points, the depth ribbon, the survey edge) or that the depth rules cut out again after the merge stayed in the
delivered 2026-11-13 maps, so most of their polygons were a few square metres (Runde: 3,422 of 4,398 under 25 m²).
Here every region still under ``despeckle`` cells after the depth rules is left without a class; nothing else
changes, so every region of the class raster has at least ``despeckle`` cells. The outline smoothing still makes some
polygons smaller than their region, narrow ones most (all of Runde: 101 of 1,080 polygons under 25 m², 3 under 5 m²;
the delivered map had 3,422 of 4,398 under 25 m², 2,895 under 5 m²).

**Polygons.** The class raster is vectorised in one pass (4-connected), outlines smoothed as in the other products
(densify to the cell, Visvalingam-Whyatt 1 cell, 8 Taubin iterations, final VW 0.5 m, 1 cm precision), with each
polygon's mean smoothed probability per class.

**Substrate x vegetation.** The habitat classes split by the substrate head: SEDIMENT and ANGIO into soft / mixed,
BROWN_ALGAE into all four substrates, each cell the likeliest allowed substrate of the smoothed substrate
probabilities; substrate patches under ``despeckle`` cells merge within their habitat class, so the habitat outlines
stay as they are.
"""

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from loguru import logger
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from scipy import ndimage

from marinkart.greenlidar.points import aoi_mask
from marinkart.inference.writer import write_cog
from marinkart.postprocess.coverage import coverage_vw, resolve_overlaps, smooth_coverage
from marinkart.postprocess.io import write_vector
from marinkart.postprocess.mmu import best_neighbours
from marinkart.postprocess.raster import despeckle, smooth_probabilities
from marinkart.postprocess.vectorize import CLASS_COL, vectorize

NODATA = 255
CLASSES = ["SEDIMENT", "ANGIO", "BROWN_ALGAE", "UNDERWATER_ROCK", "NO_SIGNAL"]
LEVELS = [
    {"index": 0, "code": "SEDIMENT", "label": "sediment, no vegetation", "color": [232, 207, 128]},
    {"index": 1, "code": "ANGIO", "label": "eelgrass", "color": [64, 163, 77]},
    {"index": 2, "code": "BROWN_ALGAE", "label": "brown algae", "color": [140, 90, 40]},
    {"index": 3, "code": "UNDERWATER_ROCK", "label": "bare rock (stones/boulders or bedrock)", "color": [150, 150, 150]},
    {"index": 4, "code": "NO_SIGNAL", "label": "no recoverable signal", "color": [31, 58, 104]},
]
ROCK, NO_SIGNAL = 3, 4
HABITAT, RIBBON, NO_SIGNAL_ZONE, SEDIMENT_ZONE = 1, 2, 3, 4  # zone codes; 0 = no class
FILL_M, ZONE_WINDOW_M = 15, 9
DROP_FILL_RADIUS_PX = 200.0
SUBSTRATE = ["soft", "mixed", "stones_boulders", "bedrock"]
VEGETATION = {0: "none", 1: "eelgrass", 2: "brown_algae"}
ALLOWED_SUBSTRATE = {0: (0, 1), 1: (0, 1), 2: (0, 1, 2, 3)}  # habitat class -> substrates it may sit on
JOINT_NO_SIGNAL = 12  # joint code: habitat * 4 + substrate (0-11), NO_SIGNAL 12
REGION = "region"

RULE = {"habitat_depth": 8.0, "no_signal_depth": 10.0, "sediment_depth": 15.0, "max_depth": 30.0,
        "eelgrass_min_veg": 0.7, "sigma": 2.0, "despeckle": 25}


def nan_mean_window(a: np.ndarray, size: int, keep_gaps: bool = True) -> np.ndarray:
    """Mean over a size x size window ignoring NaN; NaN where the cell itself is NaN unless ``keep_gaps`` is False,
    and where the window holds no finite cell."""
    finite = np.isfinite(a)
    total = ndimage.uniform_filter(np.where(finite, a, 0.0).astype(np.float64), size=size, mode="constant")
    count = ndimage.uniform_filter(finite.astype(np.float64), size=size, mode="constant")
    # running sums leave a ~1e-17 residue where a window has no finite cell; one finite cell is 1 / size**2
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(count * size * size > 0.5, total / count, np.nan)
    return np.where(finite | (not keep_gaps), out, np.nan).astype(np.float32)


def habitat_probabilities(sub: np.ndarray, veg: np.ndarray, min_veg: float) -> np.ndarray:
    """(4, H, W) P(SEDIMENT, ANGIO, BROWN_ALGAE, UNDERWATER_ROCK) from the two heads' probabilities."""
    soft, mixed, stones, bedrock = np.clip(sub, 0, 1)
    none, eelgrass, brown = np.clip(veg, 0, 1)
    p = np.stack([none * (soft + mixed), eelgrass * (soft + mixed), brown * (soft + mixed + stones + bedrock),
                  none * (stones + bedrock)])
    p /= np.maximum(p.sum(axis=0), 1e-6)
    weak = (1 - none) < min_veg
    p[0] = np.where(weak, p[0] + p[1], p[0])
    p[1] = np.where(weak, 0, p[1])
    return p


def depth_zones(depth: np.ndarray, predicted: np.ndarray, rule: dict) -> np.ndarray:
    zd = nan_mean_window(depth, ZONE_WINDOW_M, keep_gaps=True)
    zone = np.zeros(depth.shape, np.uint8)
    zone[predicted & (zd <= rule["habitat_depth"])] = HABITAT
    zone[predicted & (zd > rule["habitat_depth"]) & (zd < rule["no_signal_depth"])] = RIBBON
    zone[np.isfinite(depth) & (zd >= rule["no_signal_depth"])] = NO_SIGNAL_ZONE
    zone[predicted & (zd >= rule["no_signal_depth"]) & (zd < rule["sediment_depth"])] = SEDIMENT_ZONE
    zone[~(depth <= rule["max_depth"])] = 0
    return zone


def depth_limits(cls: np.ndarray, zone: np.ndarray) -> None:
    """In place: in the ribbon only SEDIMENT keeps a class, in the sediment-only zone the rest is NO_SIGNAL."""
    cls[(zone == RIBBON) & (cls != 0)] = NODATA
    cls[(zone == SEDIMENT_ZONE) & (cls != 0)] = NO_SIGNAL


def argmax_without(smoothed: np.ndarray, unsmoothed: np.ndarray, refused: int) -> np.ndarray:
    """Most likely class of the smoothed stack; where that is ``refused``, the likeliest other class of the
    unsmoothed stack, else (all others 0) the class of the nearest such cell within DROP_FILL_RADIUS_PX."""
    valid = smoothed[0] != NODATA
    top = smoothed.argmax(axis=0).astype(np.uint8)
    others = np.array([b for b in range(smoothed.shape[0]) if b != refused])
    target = valid & (top == refused)
    alt = others[unsmoothed[others].argmax(axis=0)].astype(np.uint8)
    found = unsmoothed[others].max(axis=0) > 0
    top[target & found] = alt[target & found]
    stuck = target & ~found
    if stuck.any():
        source = valid & (top != refused)
        idx = ndimage.distance_transform_edt(~source, return_distances=False, return_indices=True)
        r, c = np.nonzero(stuck)
        sr, sc = idx[0][r, c], idx[1][r, c]
        near = np.hypot(sr - r, sc - c) <= DROP_FILL_RADIUS_PX
        top[r[near], c[near]] = top[sr[near], sc[near]]
    top[~valid] = NODATA
    return top


def drop_small_regions(cls: np.ndarray, min_pixels: int) -> int:
    """In place: every 4-connected region under ``min_pixels`` loses its class. Returns the cells changed."""
    mask = small_patches(cls, min_pixels)
    cls[mask] = NODATA
    return int(mask.sum())


def read_on(path: Path, bounds, shape: tuple[int, int]) -> np.ndarray:
    """Band 1 of ``path`` on the map's 1 m lattice, NaN outside and on nodata."""
    with rasterio.open(path) as ds:
        a = ds.read(1, window=from_bounds(*bounds, transform=ds.transform), boundless=True, masked=True,
                    out_shape=shape)
    return a.astype(np.float32).filled(np.nan)


def classify(sub: np.ndarray, veg: np.ndarray, depth: np.ndarray, rule: dict, inside: np.ndarray | None = None) -> dict:
    """Habitat raster stages; returns the arrays and counts for the outputs. Cells outside ``inside`` get no class."""
    predicted = (sub[0] >= 0) & (veg[0] >= 0)
    filled = np.where(np.isfinite(depth), depth, nan_mean_window(depth, FILL_M, keep_gaps=False))
    zone = depth_zones(filled, predicted, rule)
    if inside is not None:
        zone[~inside] = 0
    mapped = np.isin(zone, (HABITAT, RIBBON, SEDIMENT_ZONE))
    p = habitat_probabilities(sub, veg, rule["eelgrass_min_veg"])
    raw = np.full((5, *zone.shape), NODATA, np.uint8)
    raw[:4, mapped] = np.rint(p[:, mapped] * 100).astype(np.uint8)
    raw[4, mapped] = 0
    raw[:, zone == NO_SIGNAL_ZONE] = np.array([0, 0, 0, 0, 100], np.uint8)[:, None]
    probs = np.where(mapped[None], raw[:4], NODATA).astype(np.uint8)
    smoothed = smooth_probabilities(probs, rule["sigma"], nodata=NODATA)
    cls = np.full(zone.shape, NODATA, np.uint8)
    cls[mapped] = argmax_without(smoothed, probs, ROCK)[mapped]
    depth_limits(cls, zone)
    cls[zone == NO_SIGNAL_ZONE] = NO_SIGNAL
    cls, merged = despeckle(cls, int(rule["despeckle"]), nodata=NODATA)
    depth_limits(cls, zone)
    cls[zone == NO_SIGNAL_ZONE] = NO_SIGNAL
    removed = drop_small_regions(cls, int(rule["despeckle"]))
    stack = np.full((5, *zone.shape), NODATA, np.uint8)
    stack[:4, mapped] = smoothed[:, mapped]
    stack[4, mapped] = 0
    stack[:, cls == NODATA] = NODATA
    stack[:, cls == NO_SIGNAL] = np.array([0, 0, 0, 0, 100], np.uint8)[:, None]
    return {"raw": raw, "class": cls, "stack": stack, "despeckled_cells": merged,
            "small_region_cells_removed": removed}


def small_patches(cls: np.ndarray, min_pixels: int) -> np.ndarray:
    """Mask of the 4-connected regions under ``min_pixels``."""
    out = np.zeros(cls.shape, bool)
    for k in np.unique(cls[cls != NODATA]):
        labels, _ = ndimage.label(cls == k)
        small = np.bincount(labels.ravel()) < min_pixels
        small[0] = False
        out |= small[labels]
    return out


def merge_substrate_patches(within: np.ndarray, region: np.ndarray, smoothed: np.ndarray, allowed: np.ndarray,
                            min_pixels: int) -> np.ndarray:
    """Substrate patches of one habitat class under ``min_pixels`` merge into their largest neighbour of the same
    habitat class. The sieve leaves a patch whose neighbours are all small, so it is repeated until nothing changes
    (a chain of small patches then reaches a large one); a habitat region with no large patch at all takes its
    likeliest substrate (highest mean smoothed probability over the region) as a whole."""
    while True:
        within, changed = despeckle(within, min_pixels, nodata=NODATA)  # other classes are nodata: outlines kept
        if changed == 0:
            break
    small = small_patches(within, min_pixels)
    if small.any():
        labels, n = ndimage.label(region)
        count = np.bincount(labels[region], minlength=n + 1)
        means = np.stack([np.bincount(labels[region], weights=smoothed[s][region].astype(np.float64), minlength=n + 1)
                          for s in allowed]) / np.maximum(count, 1)
        best = allowed[means.argmax(axis=0)].astype(np.uint8)
        within[small] = best[labels[small]]
    return within


def substrate_split(cls: np.ndarray, sub: np.ndarray, rule: dict) -> tuple[np.ndarray, np.ndarray]:
    """(joint habitat x substrate codes, smoothed substrate percent stack)."""
    cells = np.isin(cls, list(ALLOWED_SUBSTRATE))
    pct = np.full(sub.shape, NODATA, np.uint8)
    pct[:, cells] = np.rint(np.clip(sub[:, cells], 0, 1) * 100).astype(np.uint8)
    smoothed = smooth_probabilities(pct, rule["sigma"], nodata=NODATA)
    joint = np.full(cls.shape, NODATA, np.uint8)
    for h, allowed in ALLOWED_SUBSTRATE.items():
        m = cls == h
        if not m.any():
            continue
        idx = np.array(allowed)
        within = np.full(cls.shape, NODATA, np.uint8)
        within[m] = idx[smoothed[idx][:, m].argmax(axis=0)]
        within = merge_substrate_patches(within, m, smoothed, idx, int(rule["despeckle"]))
        joint[m] = h * 4 + within[m]
    joint[cls == NO_SIGNAL] = JOINT_NO_SIGNAL
    return joint, smoothed


def joint_name(code: int) -> tuple[str, str, str]:
    """(habitat, vegetation, substrate) of a joint code."""
    if code == JOINT_NO_SIGNAL:
        return "NO_SIGNAL", "", ""
    return CLASSES[code // 4], VEGETATION[code // 4], SUBSTRATE[code % 4]


def one_polygon_per_region(parts: gpd.GeoDataFrame) -> tuple[gpd.GeoDataFrame, int]:
    """The outline smoothing can pinch a region's narrow neck into separate parts: the largest part stays the
    region's polygon, every other part joins the polygon it shares the longest border with. Returns the polygons
    and the number of parts merged."""
    area = parts.geometry.area.to_numpy()
    order = pd.DataFrame({"region": parts[REGION].to_numpy(), "area": -area}).sort_values(["region", "area"])
    main = np.zeros(len(parts), bool)
    main[order.drop_duplicates("region").index.to_numpy()] = True
    pinched = np.flatnonzero(~main)
    best = best_neighbours(np.asarray(parts.geometry.values), pinched, main)
    found = best >= 0
    geoms = parts.geometry.values.copy()
    for target, members in pd.Series(pinched[found]).groupby(best[found]):
        geoms[target] = shapely.union_all(geoms[[target, *members.to_list()]])
    keep = np.ones(len(parts), bool)
    keep[pinched[found]] = False
    out = parts.set_geometry(gpd.array.from_shapely(geoms, crs=parts.crs))[keep]
    return out.drop(columns=REGION).reset_index(drop=True), int(found.sum())


def polygons(cls: np.ndarray, transform, crs) -> gpd.GeoDataFrame:
    """Class raster to smoothed polygons, one per 4-connected region, in one pass."""
    gdf = vectorize(cls, transform, crs, nodata=NODATA)
    if gdf.empty:
        return gdf
    gdf[REGION] = np.arange(len(gdf))
    gdf, _ = smooth_coverage(gdf, abs(transform.a), 1.0, 8)
    gdf = coverage_vw(gdf, 0.5)
    gdf = gdf.set_geometry(gpd.array.from_shapely(shapely.set_precision(gdf.geometry.values, 0.01), crs=crs))
    gdf = gdf.explode(index_parts=False, ignore_index=True)
    gdf = gdf[gdf.geom_type.eq("Polygon") & (gdf.geometry.area > 1e-3)].reset_index(drop=True)
    gdf, _ = resolve_overlaps(gdf, np.zeros(len(gdf), np.int8), 0.01, sliver_m2=1e-3)
    gdf, merged = one_polygon_per_region(gdf)
    logger.debug(f"polygons: {len(gdf):,}, {merged} pinched parts merged into a neighbour")
    return gdf


def polygon_means(gdf: gpd.GeoDataFrame, stack: np.ndarray, transform) -> np.ndarray:
    """(polygons, bands) mean of each band over the cells whose centre lies in the polygon."""
    ids = rasterize(((g, k + 1) for k, g in enumerate(gdf.geometry.values)), out_shape=stack.shape[1:],
                    transform=transform, fill=0, dtype="uint32")
    ok = (ids > 0) & (stack[0] != NODATA)
    n = np.bincount(ids[ok], minlength=len(gdf) + 1)[1:]
    means = np.full((len(gdf), stack.shape[0]), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        for b in range(stack.shape[0]):
            means[:, b] = np.bincount(ids[ok], weights=stack[b][ok].astype(np.float64), minlength=len(gdf) + 1)[1:] / n
    return means


def postprocess(maps: Path, depth_path: Path, out: Path, rule: dict | None = None, aoi: Path | None = None) -> dict:
    """Habitat and substrate x vegetation rasters and polygons from a ``predict`` folder and a depth raster; with an
    area (``aoi``) nothing is mapped outside it (NO_SIGNAL included, which needs no prediction)."""
    rule = {**RULE, **(rule or {})}
    with rasterio.open(maps / "substrate_probs.tif") as ds:
        sub, transform, crs, bounds = ds.read(), ds.transform, ds.crs, ds.bounds
    with rasterio.open(maps / "vegetation_probs.tif") as ds:
        veg = ds.read()
    depth = read_on(depth_path, bounds, sub.shape[1:])
    inside = None if aoi is None else aoi_mask(aoi, transform, depth.shape)
    r = classify(sub, veg, depth, rule, inside)
    out.mkdir(parents=True, exist_ok=True)
    write_cog(out / "habitat_raw.tif", r["raw"], transform, crs, names=CLASSES, resampling=Resampling.average)
    write_cog(out / "habitat_class.tif", r["class"][None], transform, crs, levels=LEVELS)
    hab = polygons(r["class"], transform, crs)
    means = polygon_means(hab, r["stack"], transform)
    for b, c in enumerate(CLASSES):
        hab[f"p_{c}"] = np.round(means[:, b]).astype("float32")
    hab["class_name"] = [CLASSES[i] for i in hab[CLASS_COL]]
    hab["class_label"] = [LEVELS[i]["label"] for i in hab[CLASS_COL]]
    hab["area_m2"] = hab.geometry.area.round(1)
    write_vector(hab, out / "habitat_polygons.gpkg", layer="habitat")

    joint, sub_smoothed = substrate_split(r["class"], sub, rule)
    legend = {str(k): "/".join(x for x in joint_name(k) if x) for k in [*range(12), JOINT_NO_SIGNAL]}
    write_cog(out / "substrate_vegetation_class.tif", joint[None], transform, crs, names=["habitat x substrate"],
              tags={"LEGEND": json.dumps(legend)})
    sv = polygons(joint, transform, crs)
    names = [joint_name(int(k)) for k in sv[CLASS_COL]]
    sv["habitat"], sv["vegetation"], sv["substrate"] = ([n[i] for n in names] for i in range(3))
    sub_means = polygon_means(sv, sub_smoothed, transform)
    for b, s in enumerate(SUBSTRATE):
        sv[f"p_sub_{s}"] = np.where(sv[CLASS_COL] == JOINT_NO_SIGNAL, np.nan, np.round(sub_means[:, b])).astype(
            "float32")
    sv["area_m2"] = sv.geometry.area.round(1)
    write_vector(sv, out / "substrate_vegetation_polygons.gpkg", layer="substrate_vegetation")

    summary = {"rule": rule, "cells_per_class": {c: int((r["class"] == i).sum()) for i, c in enumerate(CLASSES)},
               "despeckled_cells": r["despeckled_cells"], "small_region_cells_removed": r["small_region_cells_removed"],
               "habitat_polygons": len(hab), "habitat_polygons_under_despeckle_m2": int(
                   (hab.geometry.area < rule["despeckle"]).sum()),
               "substrate_vegetation_polygons": len(sv),
               "coverage_valid": bool(shapely.coverage_is_valid(hab.geometry.values))}
    (out / "habitat.json").write_text(json.dumps(summary, indent=1) + "\n")
    logger.info(f"habitat: {len(hab):,} polygons, substrate x vegetation: {len(sv):,} -> {out}")
    return summary
