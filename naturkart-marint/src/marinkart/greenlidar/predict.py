"""1 m substrate and vegetation maps from the prepared points (marinkart.greenlidar.points).

Windows of ``window.size`` metres on a lattice of ``window.stride`` metres, kept where they hold a bottom cell. Each
window's points (all within its square, edges included at the 1 mm coordinate grid; at most ``max_points``, drawn at
random with the window's index as seed) are centred on their mean and run through the network. Every 1 m cell of
the window takes the softmax of its point nearest the cell centre (the delivered run took the first point in file
order, which in about one cell in a thousand was a point on the cell's edge carrying the neighbouring cell's
values), and the cell's maps average those of all windows that saw it, weighted by a tent (1 at the window centre, ``tent_floor`` at the edge), so a cell trusts the windows that saw it
with the most context. Only bottom cells are written.

The lattice is anchored at ``origin`` (default: the ``window_origin`` recorded by prepare, else 8 m south-west of the
first bottom cell); give the origin of an earlier run to repeat it. With an area (``aoi``) only its bottom cells are
predicted and written; the points around it still give the windows their context.

Writes, on the lattice of ``bottom.tif`` (EPSG:25833, 1 m), as COGs:
  substrate_probs.tif   float32, one band per substrate class (soft, mixed, stones/boulders, bedrock), nodata -1
  vegetation_probs.tif  float32, one band per vegetation class (none, eelgrass, brown algae), nodata -1
  class.tif             uint8, band 1 substrate (1-4: the most likely), band 2 vegetation (1 none, 2 eelgrass,
                        3 brown algae: vegetation where P(none) < 0.5, then the likelier type), nodata 0
"""

import json
import time
from pathlib import Path

import laspy
import numpy as np
import torch
from loguru import logger
from rasterio.enums import Resampling
from safetensors.torch import load_file
from tqdm import tqdm

from marinkart.greenlidar.network import forward
from marinkart.greenlidar.points import TARGET_CRS, TILE_M, aoi_mask, read_bottom
from marinkart.inference.model import sha256
from marinkart.inference.writer import write_cog


def load_model(folder: Path, device: str) -> tuple[dict, dict]:
    """(model.json, weights on ``device``) after the sha256 check."""
    spec = json.loads((folder / "model.json").read_text())
    member = spec["members"][0]
    path = folder / member["weights"]
    if sha256(path) != member["sha256"]:
        raise ValueError(f"{path}: sha256 does not match model.json")
    return spec, {k: v.to(device) for k, v in load_file(path).items()}


def windows(bottom: np.ndarray, transform, origin: tuple[float, float] | None, size: float,
            stride: float) -> list[tuple[float, float]]:
    """Lower-left corners of the lattice windows that hold a bottom cell."""
    rows, cols = np.nonzero(bottom)
    x_cells, y_cells = transform.c + cols, transform.f - rows - 1  # lower-left corners of the bottom cells
    if origin is None:
        origin = (float(x_cells.min()) - (size - stride) / 2, float(y_cells.min()) - (size - stride) / 2)
    ox, oy = origin
    # a cell [x, x+1) lies in the windows starting in (x - size, x + 1)
    first_i = np.floor((x_cells - size - ox) / stride).astype(np.int64) + 1
    last_i = np.ceil((x_cells + 1 - ox) / stride).astype(np.int64) - 1
    first_j = np.floor((y_cells - size - oy) / stride).astype(np.int64) + 1
    last_j = np.ceil((y_cells + 1 - oy) / stride).astype(np.int64) - 1
    pairs = []
    for di in range(int((last_i - first_i).max()) + 1):
        for dj in range(int((last_j - first_j).max()) + 1):
            ok = (first_i + di <= last_i) & (first_j + dj <= last_j)
            pairs.append(np.column_stack([(first_i + di)[ok], (first_j + dj)[ok]]))
    ij = np.unique(np.concatenate(pairs), axis=0)
    return [(ox + i * stride, oy + j * stride) for i, j in ij.tolist()]


BIN_MM = 16_000  # point index columns, 16 m


def column_index(mm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points ordered by 16 m column of x, then by y: (order, column of each ordered point, y of each, in mm)."""
    column = np.floor_divide(mm[:, 0], BIN_MM)
    order = np.lexsort((mm[:, 1], column))
    return order, column[order], mm[order, 1]


def in_box(index: tuple, mm: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Rows of the points with lo <= (x, y) <= hi (mm, edges included)."""
    order, column, y = index
    parts = []
    for c in range(int(lo[0] // BIN_MM), int(hi[0] // BIN_MM) + 1):
        a, b = np.searchsorted(column, [c, c + 1])
        ya = a + np.searchsorted(y[a:b], lo[1])
        yb = a + np.searchsorted(y[a:b], hi[1], side="right")
        parts.append(order[ya:yb])
    rows = np.concatenate(parts)
    x = mm[rows, 0]
    return np.sort(rows[(x >= lo[0]) & (x <= hi[0])])


def load_points(folder: Path, tiles: set[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """(x, y, z float64 [N, 3]; features float32 [N, 6]) of the prepared points in ``tiles``."""
    xyz, feats = [], []
    for col, row in tiles:
        for path in sorted((folder / "points" / f"{col}_{row}").glob("*.laz")):
            las = laspy.read(path)
            xyz.append(np.column_stack([las.x, las.y, las.z]))
            feats.append(np.column_stack([las.intensity_n, las.red, las.green, las.blue, las.return_number,
                                          las.number_of_returns]).astype(np.float32))
    if not xyz:
        return np.zeros((0, 3)), np.zeros((0, 6), np.float32)
    return np.concatenate(xyz), np.concatenate(feats)


def predict(prepared: Path, model_dir: Path, out: Path, origin: tuple[float, float] | None = None,
            device: str = "cpu", aoi: Path | None = None) -> dict:
    spec, weights = load_model(model_dir, device)
    win = spec["window"]
    size, stride, floor = win["size"], win["stride"], win["tent_floor"]
    bottom, t, crs = read_bottom(prepared / "bottom.tif")
    h, w = bottom.shape
    if origin is None:
        origin = json.loads((prepared / "prepare.json").read_text()).get("window_origin")
    if aoi is not None:
        bottom &= aoi_mask(aoi, t, bottom.shape)
        if not bottom.any():
            raise ValueError(f"{aoi}: no bottom cell inside the area")
    corners = windows(bottom, t, origin, size, stride)
    heads = {o["name"]: (o["head"], len(o["levels"])) for o in spec["outputs"]}
    acc = {name: np.zeros((k, h, w), np.float32) for name, (_, k) in heads.items()}
    wsum = np.zeros((h, w), np.float32)
    logger.info(f"{len(corners):,} windows of {size:g} m (stride {stride:g} m), {int(bottom.sum()):,} bottom cells, "
                f"device {device}")
    groups: dict[tuple[int, int], list[tuple[int, float, float]]] = {}
    for index, (x0, y0) in enumerate(corners):
        groups.setdefault((int(np.floor(x0 / TILE_M)), int(np.floor(y0 / TILE_M))), []).append((index, x0, y0))
    start, empty = time.time(), 0
    bar = tqdm(total=len(corners), desc="windows", mininterval=10)
    for (col, row), members in sorted(groups.items()):
        # windows starting in this tile reach at most ``size`` metres into the tiles east and north of it
        xyz, feats = load_points(prepared, {(col + a, row + b) for a in (0, 1) for b in (0, 1)})
        mm = np.rint(xyz[:, :2] * 1000).astype(np.int64)
        index_of_points = column_index(mm)
        for index, x0, y0 in members:
            lo = np.rint(np.array([x0, y0]) * 1000).astype(np.int64)
            hi = np.rint(np.array([x0 + size, y0 + size]) * 1000).astype(np.int64)
            sel = in_box(index_of_points, mm, lo, hi)
            bar.update()
            if sel.size == 0:
                empty += 1
                continue
            if sel.size > win["max_points"]:
                sel = np.sort(np.random.default_rng(index).choice(sel, win["max_points"], replace=False))
            center = xyz[sel].mean(axis=0)
            points = np.column_stack([(xyz[sel] - center).astype(np.float32), feats[sel]])
            logits = forward(torch.from_numpy(points).to(device), torch.from_numpy(center).to(device), weights, spec)
            px = points[:, :2].astype(np.float64) + center[:2]
            r, c = np.floor(t.f - px[:, 1]).astype(np.int64), np.floor(px[:, 0] - t.c).astype(np.int64)
            inside = (r >= 0) & (r < h) & (c >= 0) & (c < w)
            # every point of a cell carries its cell's logits, except a point exactly on the cell's edge, which the
            # network can place in the neighbouring cell: take the point nearest the cell centre
            cell = np.where(inside, r * w + c, -1)
            d2 = (px[:, 0] - (t.c + c + 0.5)) ** 2 + (px[:, 1] - (t.f - r - 0.5)) ** 2
            order = np.lexsort((d2, cell))
            _, at = np.unique(cell[order], return_index=True)
            first = order[at]
            first = first[inside[first]]
            r, c = r[first], c[first]
            ex = np.abs(t.c + c + 0.5 - (x0 + size / 2)) / (size / 2)
            ey = np.abs(t.f - r - 0.5 - (y0 + size / 2)) / (size / 2)
            weight = (np.clip(1 - ex, floor, 1) * np.clip(1 - ey, floor, 1)).astype(np.float32)
            np.add.at(wsum, (r, c), weight)
            for name, (head, k) in heads.items():
                p = torch.softmax(logits[head].float(), dim=-1)[torch.from_numpy(first).to(device)].cpu().numpy()
                for i in range(k):
                    np.add.at(acc[name][i], (r, c), weight * p[:, i])
    bar.close()
    seen = (wsum > 0) & bottom
    norm = np.maximum(wsum, 1e-6)
    probs = {name: np.where(seen, a / norm, -1).astype(np.float32) for name, a in acc.items()}
    out.mkdir(parents=True, exist_ok=True)
    for name, p in probs.items():
        codes = [lv["code"] for lv in next(o for o in spec["outputs"] if o["name"] == name)["levels"]]
        write_cog(out / f"{name}_probs.tif", p, t, crs, names=codes, nodata=-1, resampling=Resampling.average)
    sub, veg = probs["substrate"], probs["vegetation"]
    substrate = np.where(seen, sub.argmax(axis=0) + 1, 0)
    vtype = np.where(veg[1] >= veg[2], 2, 3)
    vegetation = np.where(seen, np.where(veg[0] <= 0.5, vtype, 1), 0)
    write_cog(out / "class.tif", np.stack([substrate, vegetation]).astype(np.uint8), t, crs, nodata=0,
              names=["substrate", "vegetation"])
    summary = {"windows": len(corners), "empty_windows": empty, "cells": int(seen.sum()),
               "bottom_cells": int(bottom.sum()), "origin": list(origin) if origin else None,
               "model": spec["members"][0]["weights"], "device": device, "seconds": round(time.time() - start, 1),
               "crs": TARGET_CRS}
    (out / "predict.json").write_text(json.dumps(summary, indent=1) + "\n")
    logger.info(f"{summary['cells']:,} cells predicted in {summary['seconds']:.0f} s -> {out}")
    return summary
