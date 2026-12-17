"""Run a model folder on the input rasters of an area: windows -> ensemble -> blended rasters."""

import resource
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rasterio
import shapely
import torch
import yaml
from loguru import logger
from tqdm import tqdm

from naturkart.inference.ensemble import Ensemble
from naturkart.inference.model import load_model
from naturkart.inference.rasters import RasterInput, make_windows, output_grid, read_aoi
from naturkart.inference.writer import BlendWriter


def load_inputs(path: str | Path, spec: dict) -> dict[str, list[RasterInput]]:
    """inputs.yaml: {input key: raster path or list of paths (main first, then variants)}, relative to the file.

    The windows (and so the outputs) are in the CRS of the first input's main raster."""
    path = Path(path)
    table = yaml.safe_load(path.read_text())
    missing = set(spec) - set(table)
    if missing:
        raise ValueError(f"{path}: no rasters for the model inputs {sorted(missing)}")
    paths = {k: [path.parent / p for p in ([table[k]] if isinstance(table[k], str) else table[k])] for k in spec}
    with rasterio.open(paths[next(iter(spec))][0]) as src:
        crs = src.crs
    return {
        k: [RasterInput(str(p), crs, spec[k].get("read_scale", 1), spec[k].get("upsample", False)) for p in ps]
        for k, ps in paths.items()
    }


def input_name(inputs: dict[str, list]) -> str:
    """Name built from the input keys, e.g. rgb-dtm-chm-ae-rgb_alt1-ae_alt1-ae_alt2 (embedding inputs left out)."""
    keys = [k for k in inputs if not k.endswith("_dino")]
    return "-".join(keys + [f"{k}_alt{i}" for k in keys for i in range(1, len(inputs[k]))])


def run_predict(
    model_dir: str | Path,
    inputs_path: str | Path,
    aoi_path: str | Path,
    output_dir: str | Path,
    device: str = "cpu",
    batch_size: int = 1,
    prefix: str | None = None,
) -> list[Path]:
    """Predict the area in ``aoi_path`` and write the output rasters to ``output_dir``; returns their paths."""
    t0 = time.time()
    model = load_model(model_dir, device)
    spec = model.spec
    inputs = load_inputs(inputs_path, spec["inputs"])
    ref = inputs[next(iter(spec["inputs"]))][0]
    crs = ref.crs
    area = read_aoi(str(aoi_path), crs)
    for rasters in inputs.values():
        for r in rasters:
            area = area.intersection(shapely.box(*r.bounds(crs)))
    if area.is_empty:
        raise ValueError("the area does not overlap all inputs")
    size, stride = spec["window"]["size"], spec["window"]["stride"]
    grid = next((r.transform for rs in inputs.values() for r in rs if r.fixed_grid), None)
    windows = make_windows(area, ref.transform, size, stride, grid)
    transform, width, height = output_grid(windows, area.bounds, spec["window"]["resolution"])
    ensemble = Ensemble(model, {k: len(v) for k, v in inputs.items()}, uncertainty=spec.get("uncertainty", True))
    logger.info(
        f"{len(windows)} windows of {size} px, output {width} x {height} px; {len(model.heads)} heads x "
        f"{len(ensemble) // len(model.heads)} input combinations = {len(ensemble)} members"
    )

    prefix = prefix or input_name(inputs)
    writer = BlendWriter(
        Path(output_dir),
        prefix,
        transform,
        width,
        height,
        crs,
        spec["outputs"],
        overlap=(size - stride) // 2,
        uncertainty=ensemble.uncertainty,
        stack=spec.get("stack_raw"),
    )

    def read(batch_windows):
        items = [{k: [r.read(b, size) for r in rs] for k, rs in inputs.items()} for b in batch_windows]
        return {
            k: [
                tuple(torch.stack([it[k][v][j] for it in items]).to(device) for j in (0, 1))
                for v in range(len(inputs[k]))
            ]
            for k in inputs
        }

    batches = [windows[i : i + batch_size] for i in range(0, len(windows), batch_size)]
    with ThreadPoolExecutor(1) as pool:  # read the next batch while the current one runs
        future = pool.submit(read, batches[0])
        for i, batch_windows in enumerate(tqdm(batches, desc="predict", leave=False)):
            batch = future.result()
            if i + 1 < len(batches):
                future = pool.submit(read, batches[i + 1])
            result = ensemble(batch)
            for j, bounds in enumerate(batch_windows):
                writer.add(bounds, {k: v[j].float().cpu().numpy() for k, v in result.items()})
    written = writer.finalize()
    for rasters in inputs.values():
        for r in rasters:
            r.close()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    logger.info(f"wrote {len(written)} files to {output_dir} in {time.time() - t0:.0f} s (peak RAM {rss:.1f} GB)")
    return written
