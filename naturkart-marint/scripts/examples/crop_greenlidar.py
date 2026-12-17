"""Cut a greenlidar example area: point cloud, depth raster and intensity table, with the 30 m depth limit applied.

- ``cloud.laz``: every point of the source tiles inside the example box plus ``--margin`` (EPSG:25833 box, tiles in
  their own CRS), with the standard LAS dimensions only (extra bytes dropped), in the source CRS and point format.
  Points more than 30 m below the water surface are removed (graded depth data); the surface is taken high, at the
  95th percentile of the surface class's z in the area, so no kept point lies deeper than 30 m below it.
- ``depth.tif``: the survey's 1 m depth raster (water surface minus seabed, metres, positive down) on the same area;
  cells deeper than 30 m are left empty.
- ``intensity_table.json``: intensity -> intensity_n as the delivered prediction had it (the survey's training
  table), read from the delivered prediction input for the intensities in this area.
- ``inputs.yaml``, ``SOURCES.json``, and ``../aoi_predict.gpkg`` (the example box).

Example:
    uv run python scripts/examples/crop_greenlidar.py --tiles <tiles> --glob '*.las' --epsg 25832 \\
        --box 18068 6948645 18468 6949045 --bottom 40,46 --surface 41 --depth <survey_depth.tif> \\
        --prediction-input <runde.copc.laz> --window-origin 10125.871 6945995.356 --rgb-bits 8 \\
        --source "..." --out data/greenlidar/runde
"""

import json
import shutil
import tempfile
from pathlib import Path

import click
import geopandas as gpd
import laspy
import numpy as np
import rasterio
import rasterio.shutil
import yaml
from loguru import logger
from pyproj import CRS, Transformer
from rasterio.windows import from_bounds
from shapely.geometry import box

MAX_DEPTH_M = 30.0


def tiles_under(folder: Path, pattern: str, crs: CRS, bounds: tuple) -> list[Path]:
    to_src = Transformer.from_crs("EPSG:25833", crs, always_xy=True)
    x0, y0, x1, y1 = to_src.transform_bounds(*bounds)
    hits = []
    for p in sorted(folder.glob(pattern)):
        if p.name.endswith(".copc.laz"):
            continue
        with laspy.open(p) as r:
            h = r.header
        if h.maxs[0] >= x0 and h.mins[0] <= x1 and h.maxs[1] >= y0 and h.mins[1] <= y1:
            hits.append(p)
    return hits


def cut_cloud(tiles: list[Path], crs: CRS, bounds: tuple, surface: int, out: Path) -> dict:
    """The points in ``bounds`` (EPSG:25833), standard dimensions only, minus those > 30 m below the surface."""
    to_33 = Transformer.from_crs(crs, "EPSG:25833", always_xy=True)
    parts, header = [], None
    for p in tiles:
        las = laspy.read(p)
        x, y = to_33.transform(np.asarray(las.x), np.asarray(las.y))
        inside = (x >= bounds[0]) & (x < bounds[2]) & (y >= bounds[1]) & (y < bounds[3])
        if inside.any():
            parts.append(las.points[inside])
            header = header or las.header
    fmt = laspy.PointFormat(header.point_format.id)
    cloud = laspy.LasData(laspy.LasHeader(version=header.version, point_format=fmt))
    cloud.header.offsets, cloud.header.scales = header.offsets, header.scales
    cloud.header.add_crs(crs)
    n = sum(len(p) for p in parts)
    cloud.points = laspy.ScaleAwarePointRecord.zeros(n, header=cloud.header)
    for name in fmt.dimension_names:
        cloud.points[name] = np.concatenate([np.asarray(p[name]) for p in parts])
    z = np.asarray(cloud.z)
    surface_z = z[np.asarray(cloud.classification) == surface]
    if surface_z.size == 0:
        raise click.ClickException(f"no point of the surface class {surface} in the area")
    level = float(np.percentile(surface_z, 95))
    keep = z >= level - MAX_DEPTH_M
    cloud.points = cloud.points[keep]
    cloud.write(out)
    return {"points": int(keep.sum()), "removed_deeper_than_30_m": int((~keep).sum()),
            "surface_p95_z": round(level, 2), "min_z": round(float(np.asarray(cloud.z).min()), 2),
            "tiles": [p.name for p in tiles]}


def cut_depth(src: Path, bounds: tuple, out: Path) -> dict:
    with rasterio.open(src) as ds:
        win = from_bounds(*bounds, transform=ds.transform).round_offsets().round_lengths()
        a = ds.read(1, window=win, masked=True).astype(np.float32).filled(np.nan)
        transform, crs = ds.window_transform(win), ds.crs
    deep = a > MAX_DEPTH_M
    a[deep] = np.nan
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp) / "depth.tif"
        with rasterio.open(t, "w", driver="GTiff", width=a.shape[1], height=a.shape[0], count=1, dtype="float32",
                           crs=crs, transform=transform, nodata=np.nan, compress="zstd", predictor=3) as dst:
            dst.write(a, 1)
        rasterio.shutil.copy(t, out, driver="COG", COMPRESS="ZSTD", PREDICTOR="YES", OVERVIEWS="NONE")
    return {"cells": int(np.isfinite(a).sum()), "cells_deeper_than_30_m_emptied": int(deep.sum()),
            "max_depth": round(float(np.nanmax(a)), 2), "bounds": [transform.c, transform.f - a.shape[0],
                                                                  transform.c + a.shape[1], transform.f]}


def intensity_lookup(copc: Path, bounds: tuple) -> dict:
    """Every (intensity, intensity_n) pair of the delivered prediction input in ``bounds``: one value per intensity."""
    with laspy.CopcReader.open(str(copc)) as reader:
        pts = reader.query(laspy.copc.Bounds(mins=np.array(bounds[:2]), maxs=np.array(bounds[2:])))
    it, n = np.asarray(pts.intensity), np.asarray(pts["intensity_n"])
    pairs = np.unique(np.column_stack([it, n.astype(np.float64)]), axis=0)
    if len(np.unique(pairs[:, 0])) != len(pairs):
        raise click.ClickException("an intensity maps to two intensity_n values")
    if np.any(np.diff(pairs[:, 1]) < 0):
        raise click.ClickException("intensity_n does not grow with intensity")
    return {"x": pairs[:, 0].tolist(), "y": pairs[:, 1].astype(np.float32).tolist(),
            "source": f"intensity -> intensity_n of the delivered prediction input, {len(pairs)} intensities"}


@click.command()
@click.option("--tiles", type=click.Path(exists=True, file_okay=False, path_type=Path), required=True)
@click.option("--glob", "pattern", default="*.la[sz]", show_default=True)
@click.option("--epsg", type=int, required=True, help="CRS of the tiles.")
@click.option("--box", "aoi", type=float, nargs=4, required=True, help="Example box, EPSG:25833.")
@click.option("--margin", type=float, default=48.0, show_default=True, help="Context around the box (m).")
@click.option("--bottom", required=True, help="Bottom classes, e.g. 40,46.")
@click.option("--surface", type=int, required=True, help="Water surface class.")
@click.option("--depth", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--prediction-input", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--window-origin", type=float, nargs=2, required=True, help="Window lattice of the delivered run.")
@click.option("--rgb-bits", type=click.Choice(["8", "16"]), required=True)
@click.option("--source", required=True, help="SOURCES.json text for the point cloud.")
@click.option("--depth-source", required=True, help="SOURCES.json text for the depth raster.")
@click.option("--out", type=click.Path(file_okay=False, path_type=Path), required=True)
def main(tiles, pattern, epsg, aoi, margin, bottom, surface, depth, prediction_input, window_origin, rgb_bits, source,
         depth_source, out):
    crs = CRS.from_epsg(epsg)
    bounds = (aoi[0] - margin, aoi[1] - margin, aoi[2] + margin, aoi[3] + margin)
    inputs = out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    hits = tiles_under(tiles, pattern, crs, bounds)
    logger.info(f"{len(hits)} tiles under {bounds}")
    cloud = cut_cloud(hits, crs, bounds, surface, inputs / "cloud.laz")
    dep = cut_depth(depth, bounds, inputs / "depth.tif")
    table = intensity_lookup(prediction_input, bounds)
    (inputs / "intensity_table.json").write_text(json.dumps(table) + "\n")
    spec = {"clouds": ["cloud.laz"], "epsg": epsg, "bottom_classes": [int(c) for c in bottom.split(",")],
            "rgb_bits": int(rgb_bits), "intensity_table": "intensity_table.json", "depth": "depth.tif",
            "window_origin": list(window_origin)}
    (inputs / "inputs.yaml").write_text(
        "# Inputs of models/greenlidar for this area, relative to this file. window_origin repeats the delivered\n"
        "# run's window lattice; intensity_table is the survey's training table (without one, the table is built\n"
        "# from the cloud's own bottom points).\n" + yaml.safe_dump(spec, sort_keys=False))
    box_text = f"({bounds[0]:.0f}, {bounds[1]:.0f}, {bounds[2]:.0f}, {bounds[3]:.0f}) EPSG:25833"
    sources = [
        {"file": "cloud.laz", "source": source,
         "how": f"points in {box_text}, standard LAS dimensions only; {cloud['removed_deeper_than_30_m']:,} points "
                f"more than {MAX_DEPTH_M:g} m below the water surface removed (surface at the 95th percentile of "
                f"class {surface}, z {cloud['surface_p95_z']} m)"},
        {"file": "depth.tif", "source": depth_source,
         "how": f"cut to {box_text} on the source's 1 m grid; {dep['cells_deeper_than_30_m_emptied']} cells deeper "
                f"than {MAX_DEPTH_M:g} m left empty"},
        {"file": "intensity_table.json", "source": "the survey's intensity table of the delivered prediction",
         "how": table["source"]},
    ]
    (inputs / "SOURCES.json").write_text(json.dumps(sources, indent=1, ensure_ascii=False) + "\n")
    local = Path(tempfile.mkdtemp()) / "aoi_predict.gpkg"
    gpd.GeoDataFrame({"name": [out.name]}, geometry=[box(*aoi)], crs="EPSG:25833").to_file(local, driver="GPKG")
    shutil.copyfile(local, out / "aoi_predict.gpkg")
    logger.info(f"{out}: cloud {cloud}, depth {dep}")


if __name__ == "__main__":
    main()
