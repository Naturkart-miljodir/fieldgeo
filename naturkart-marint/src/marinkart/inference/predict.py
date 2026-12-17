"""Run a model folder on the input rasters of an area: windows -> members -> prediction rasters."""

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

from marinkart.inference.ensemble import Ensemble
from marinkart.inference.model import load_model
from marinkart.inference.rasters import RasterInput, make_windows, output_grid, read_aoi
from marinkart.inference.writer import BlendWriter, CutWriter


def load_inputs(path: str | Path, spec: dict) -> dict[str, RasterInput]:
    """inputs.yaml: {input key: raster path}, relative to the file. The windows (and so the outputs) are in the
    CRS of the first input."""
    path = Path(path)
    table = yaml.safe_load(path.read_text())
    missing = set(spec) - set(table)
    if missing:
        raise ValueError(f"{path}: no rasters for the model inputs {sorted(missing)}")
    with rasterio.open(path.parent / table[next(iter(spec))]) as src:
        crs = src.crs
    return {k: RasterInput(str(path.parent / table[k]), crs) for k in spec}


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
    ref = next(iter(inputs.values()))
    crs = ref.crs
    area = read_aoi(str(aoi_path), crs)
    for r in inputs.values():
        area = area.intersection(shapely.box(*r.bounds(crs)))
    if area.is_empty:
        raise ValueError("the area does not overlap all inputs")
    win = spec["window"]
    size, stride, overlap = win["size"], win["stride"], win["overlap"]
    origin = win.get("origin")
    if origin is not None and rasterio.crs.CRS.from_user_input(win["origin_crs"]) != crs:
        raise ValueError(f"the window lattice is in {win['origin_crs']}; the first input is in {crs}")
    windows = make_windows(area, ref.transform, size, stride, origin)
    transform, width, height = output_grid(windows, area.bounds, win["resolution"])
    blend = win["writer"] == "blend"
    ensemble = Ensemble(model, uncertainty=blend and len(model.members) > 1)
    logger.info(
        f"{spec['name']}: {len(windows)} windows of {size} px, output {width} x {height} px, "
        f"{len(model.members)} member(s), {win['writer']} writer"
    )

    prefix = prefix or spec["name"]
    if blend:
        writer = BlendWriter(
            Path(output_dir), prefix, transform, width, height, crs, spec["outputs"], overlap, ensemble.uncertainty,
            flat_edges=origin is None,
        )
    else:
        writer = CutWriter(Path(output_dir), prefix, transform, width, height, crs, spec["outputs"], overlap)

    def read(batch_windows):
        items = [{k: r.read(b, size) for k, r in inputs.items()} for b in batch_windows]
        return {k: tuple(torch.stack([it[k][j] for it in items]).to(device) for j in (0, 1)) for k in inputs}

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
    for r in inputs.values():
        r.close()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    logger.info(f"wrote {len(written)} files to {output_dir} in {time.time() - t0:.0f} s (peak RAM {rss:.1f} GB)")
    return written
