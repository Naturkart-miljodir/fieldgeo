"""Prediction input from classified airborne green lidar point clouds: the points and features the model was trained on.

Two passes over the LAS/LAZ files:

1. **Bottom cells.** Every 1 m cell (EPSG:25833, whole-metre lattice) holding a point of the bottom classes (seabed
   and marine vegetation, e.g. 40 and 46), withheld points left out. The cells are the prediction's windows and output
   mask. Every 7th bottom point's intensity goes into a sample, and its 1001 quantiles become the intensity table
   unless one is given.
2. **Points.** Every non-withheld point within ``margin`` metres of a bottom cell (the column above the seabed, the
   shore next to it), reprojected to EPSG:25833, with the features: ``intensity_n`` (the intensity's percentile
   among the survey's bottom points, through the table), red, green, blue in 16 bit (8-bit sources x 257), return
   number and number of returns clipped to 7. Written as LAZ (point format 7, 1 mm, extra dimension intensity_n) in
   500 m tiles: ``points/<col>_<row>/<source>.laz``.

Writes into ``out``: ``bottom.tif`` (COG, 1 = bottom cell), ``intensity_table.json``, ``points/`` and
``prepare.json``. With seabed and surface classes also ``depth.tif`` for the habitat step, for a survey without a
depth product of its own: one water level for the whole input (the median z of the surface class) minus the mean z
of the seabed points in each 1 m cell, metres, positive down, NaN without a seabed point. The delivered maps used the
surveys' own depth rasters (a water surface raster minus the cleaned seabed); the habitat step only compares the
depth's 9 m mean with 8, 10, 15 and 30 m, where the difference is small (tides over a survey move the level by
decimetres).
"""

import json
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import rasterio
from loguru import logger
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from scipy import ndimage

from marinkart.inference.writer import write_cog

TARGET_CRS = "EPSG:25833"
TILE_M = 500.0
CHUNK = 5_000_000
SAMPLE_EVERY = 7


def source_crs(path: Path, epsg: int | None) -> CRS:
    """The file's CRS from its header, or ``epsg`` when given (required when the header has none)."""
    if epsg is not None:
        return CRS.from_epsg(epsg)
    with laspy.open(path) as reader:
        crs = reader.header.parse_crs()
    if crs is None:
        raise ValueError(f"{path}: no CRS in the header; give the EPSG code")
    return crs


def chunks(path: Path, crs: CRS):
    """(chunk, kept, x, y): each chunk of the file, its non-withheld points and their EPSG:25833 x, y."""
    to_target = Transformer.from_crs(crs, TARGET_CRS, always_xy=True)
    with laspy.open(path) as reader:
        for chunk in reader.chunk_iterator(CHUNK):
            kept = ~np.asarray(chunk.withheld, bool)
            x, y = to_target.transform(np.asarray(chunk.x)[kept], np.asarray(chunk.y)[kept])
            yield chunk, kept, np.asarray(x), np.asarray(y)


def lattice(files: list[Path], crs: dict[Path, CRS], margin: float) -> tuple[float, float, int, int]:
    """(x0, y1, width, height) of the 1 m lattice over every file's extent plus ``margin``."""
    bounds = []
    for p in files:
        with laspy.open(p) as reader:
            h = reader.header
        to_target = Transformer.from_crs(crs[p], TARGET_CRS, always_xy=True)
        bounds.append(to_target.transform_bounds(h.mins[0], h.mins[1], h.maxs[0], h.maxs[1]))
    b = np.array(bounds)
    x0, y1 = np.floor(b[:, 0].min()) - margin, np.ceil(b[:, 3].max()) + margin
    return float(x0), float(y1), int(np.ceil(b[:, 2].max() + margin - x0)), int(np.ceil(y1 - (b[:, 1].min() - margin)))


def bottom_pass(files: list[Path], crs: dict[Path, CRS], bottom: list[int], grid: tuple,
                seabed: list[int] | None = None, surface: int | None = None) -> dict:
    """Bottom cell mask, intensity sample of every 7th bottom point, largest red value; with ``seabed`` and
    ``surface`` also the seabed z sum and count per cell and a sample of the surface z."""
    x0, y1, w, h = grid
    mask = np.zeros((h, w), bool)
    depth = seabed is not None and surface is not None
    zsum = np.zeros((h, w)) if depth else None
    zcount = np.zeros((h, w), np.int32) if depth else None
    sample, surface_z, red_max = [], [], 0
    for p in files:
        for chunk, kept, x, y in chunks(p, crs[p]):
            cls = np.asarray(chunk.classification)[kept]
            row, col = np.floor(y1 - y).astype(np.int64), np.floor(x - x0).astype(np.int64)
            is_bottom = np.isin(cls, bottom)
            mask[row[is_bottom], col[is_bottom]] = True
            sample.append(np.asarray(chunk.intensity)[kept][is_bottom][::SAMPLE_EVERY])
            if kept.any():
                red_max = max(red_max, int(np.asarray(chunk.red)[kept].max()))
            if depth:
                z = np.asarray(chunk.z)[kept]
                s = np.isin(cls, seabed)
                np.add.at(zsum, (row[s], col[s]), z[s])
                np.add.at(zcount, (row[s], col[s]), 1)
                surface_z.append(z[cls == surface][::SAMPLE_EVERY])
        logger.info(f"bottom cells: {p.name} read, {int(mask.sum()):,} cells so far")
    out = {"mask": mask, "sample": np.concatenate(sample), "red_max": red_max}
    if depth:
        level = np.concatenate(surface_z)
        if level.size == 0:
            raise ValueError(f"no point of the surface class {surface}")
        out["level"] = float(np.median(level))
        with np.errstate(invalid="ignore", divide="ignore"):
            out["depth"] = np.where(zcount > 0, out["level"] - zsum / zcount, np.nan).astype(np.float32)
    return out


def quantile_table(sample: np.ndarray) -> dict:
    """intensity -> intensity_n as 1001 quantiles of the sample against 0..1."""
    if sample.size == 0:
        raise ValueError("no bottom points: check the bottom classes")
    return {"x": np.percentile(sample, np.linspace(0, 100, 1001)).tolist(), "y": np.linspace(0, 1, 1001).tolist(),
            "source": f"1001 quantiles of {sample.size:,} bottom-point intensities (every {SAMPLE_EVERY}th)"}


def tile_header(col: int, row: int) -> laspy.LasHeader:
    header = laspy.LasHeader(version="1.4", point_format=7)
    header.offsets = np.array([col * TILE_M, row * TILE_M, 0.0])
    header.scales = np.array([0.001, 0.001, 0.001])
    header.add_extra_dims([laspy.ExtraBytesParams(name="intensity_n", type=np.float32)])
    header.add_crs(CRS.from_string(TARGET_CRS))
    return header


def write_tiles(out: Path, name: str, chunk, kept: np.ndarray, x: np.ndarray, y: np.ndarray, ok: np.ndarray,
                table: dict, rgb16: bool, writers: dict) -> int:
    """Append the kept points of a chunk to their 500 m tiles' LAZ files (writers stay open per source file)."""
    if not ok.any():
        return 0
    x, y = x[ok], y[ok]
    cols, rows = np.floor(x / TILE_M).astype(np.int64), np.floor(y / TILE_M).astype(np.int64)
    intensity = np.asarray(chunk.intensity)[kept][ok]
    attrs = {
        "z": np.asarray(chunk.z)[kept][ok],
        "intensity": intensity,
        "intensity_n": np.interp(intensity, table["x"], table["y"]).astype(np.float32),
        "return_number": np.clip(np.asarray(chunk.return_number)[kept][ok], 0, 7),
        "number_of_returns": np.clip(np.asarray(chunk.number_of_returns)[kept][ok], 0, 7),
        "classification": np.asarray(chunk.classification)[kept][ok],
    }
    for band in ("red", "green", "blue"):
        v = np.asarray(chunk[band])[kept][ok].astype(np.uint32)
        attrs[band] = (v if rgb16 else v * 257).astype(np.uint16)
    for col, row in set(zip(cols.tolist(), rows.tolist(), strict=True)):
        sel = (cols == col) & (rows == row)
        key = (col, row)
        if key not in writers:
            folder = out / "points" / f"{col}_{row}"
            folder.mkdir(parents=True, exist_ok=True)
            header = tile_header(col, row)
            writers[key] = (laspy.open(folder / f"{name}.laz", mode="w", header=header, do_compress=True), header)
        writer, header = writers[key]
        rec = laspy.ScaleAwarePointRecord.zeros(int(sel.sum()), header=header)
        rec.x, rec.y = x[sel], y[sel]
        for k, v in attrs.items():
            rec[k] = v[sel]
        writer.write_points(rec)
    return int(ok.sum())


def prepare(files: list[Path], out: Path, bottom: list[int], epsg: int | None = None, margin: float = 20.0,
            table: dict | None = None, rgb_bits: int | None = None, seabed: list[int] | None = None,
            surface: int | None = None, window_origin: list[float] | None = None) -> dict:
    """Both passes; returns a summary (also written to ``out/prepare.json``, with ``window_origin`` for predict)."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "points").exists():
        raise FileExistsError(f"{out / 'points'} exists; use a new output folder")
    crs = {p: source_crs(p, epsg) for p in files}
    grid = lattice(files, crs, margin)
    x0, y1, w, h = grid
    logger.info(f"{len(files)} files, lattice {w} x {h} m from ({x0:.0f}, {y1:.0f}), bottom classes {bottom}")
    first = bottom_pass(files, crs, bottom, grid, seabed, surface)
    mask = first["mask"]
    if table is None:
        table = quantile_table(first["sample"])
    rgb16 = first["red_max"] > 255 if rgb_bits is None else rgb_bits == 16
    near = ndimage.distance_transform_edt(~mask) <= margin
    transform = from_origin(x0, y1, 1.0, 1.0)
    write_cog(out / "bottom.tif", mask.astype(np.uint8)[None], transform, TARGET_CRS, nodata=0)
    if "depth" in first:
        write_cog(out / "depth.tif", first["depth"][None], transform, TARGET_CRS, nodata=np.nan,
                  resampling=Resampling.average, names=["depth_m"])
    (out / "intensity_table.json").write_text(json.dumps(table) + "\n")
    n_points = 0
    for p in files:
        writers: dict = {}
        for chunk, kept, x, y in chunks(p, crs[p]):
            row, col = np.floor(y1 - y).astype(np.int64), np.floor(x - x0).astype(np.int64)
            ok = (row >= 0) & (row < h) & (col >= 0) & (col < w)
            ok[ok] = near[row[ok], col[ok]]
            n_points += write_tiles(out, p.stem, chunk, kept, x, y, ok, table, rgb16, writers)
        for writer, _ in writers.values():
            writer.close()
        logger.info(f"points: {p.name} done, {n_points:,} points so far")
    summary = {"files": [p.name for p in files], "bottom_classes": bottom, "margin_m": margin,
               "lattice": {"x0": x0, "y1": y1, "width": w, "height": h}, "bottom_cells": int(mask.sum()),
               "points": n_points, "rgb_bits": 16 if rgb16 else 8, "intensity_table": table["source"],
               "window_origin": window_origin}
    if "level" in first:
        summary["depth"] = {"seabed_classes": seabed, "surface_class": surface, "water_level_z": first["level"]}
    (out / "prepare.json").write_text(json.dumps(summary, indent=1) + "\n")
    logger.info(f"{n_points:,} points near {int(mask.sum()):,} bottom cells -> {out}")
    return summary


def read_bottom(path: Path) -> tuple[np.ndarray, rasterio.Affine, object]:
    with rasterio.open(path) as ds:
        return ds.read(1) > 0, ds.transform, ds.crs


def aoi_mask(path: Path, transform, shape: tuple[int, int]) -> np.ndarray:
    """Cells of the 1 m lattice whose centre lies in the area (a vector file, any CRS)."""
    aoi = gpd.read_file(path).to_crs(TARGET_CRS)
    return rasterize(((g, 1) for g in aoi.geometry.values if g is not None), out_shape=shape, transform=transform,
                     fill=0, dtype="uint8").astype(bool)
