"""Make the DINOv3 embedding rasters that `naturkart predict` reads in place of the frozen DINOv3 encoders.

For every prediction window (the same 1024 px windows, every 768 px, as `naturkart predict` makes over the area)
the stock DINOv3 ViT-L/16 SAT-493M (facebook/dinov3-vitl16-pretrain-sat493m, gated on Hugging Face: accept the
licence and log in first) encodes the preprocessed window: the normalised orthophoto for each ortho variant (its
nodata filled from the main ortho) and the normalised VAT render of the DTM. The output of block 23 (1024 channels,
64 x 64 px of 16 m) goes into one raster per embedding input over the windows' union. Where windows overlap (256 m)
their feature maps are blended with the cosine ramp the predictions are blended with (8 px of 16 m per side, none on
the outer edge). Stored as uint8 per channel between the channel's minimum and maximum, with GDAL's scale and offset
per band (255 = nodata; ZSTD, 256 px tiles).

The output paths are the `*_dino` entries of the inputs file. Run with the optional dependency group:

    uv run --group embeddings python scripts/embeddings/make_dino_embeddings.py \\
        --model models/fjell/hovedtype --inputs data/fjell/inputs/inputs.yaml --aoi data/fjell/aoi_predict.gpkg

`--precision auto` uses bfloat16 autocast on CUDA and on CPUs with AVX512-BF16 or AMX, float32 otherwise.
"""

import json
import sys
import time
from pathlib import Path

import click
import numpy as np
import rasterio
import shapely
import torch
import yaml
from loguru import logger
from tqdm import tqdm

from naturkart.inference.predict import load_inputs
from naturkart.inference.preprocess import make_steps
from naturkart.inference.rasters import make_windows, read_aoi
from naturkart.inference.writer import blend_weights


def cpu_has_bf16() -> bool:
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return " avx512_bf16" in flags or " amx_bf16" in flags


class DinoEncoder:
    """Frozen DINOv3: x -> feature map of block ``out_index`` (float32)."""

    def __init__(self, name: str, revision: str, out_index: int, device: str, bf16: bool):
        from transformers import AutoBackbone

        self.model = (
            AutoBackbone.from_pretrained(name, revision=revision, out_indices=[out_index], reshape_hidden_states=True)
            .to(device)
            .eval()
        )
        self.device, self.bf16 = device, bf16

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16, enabled=self.bf16):
            return self.model(x.float()).feature_maps[0].float()


def write_embedding(path: Path, data: np.ndarray, transform, crs, tags: dict) -> None:
    """(channels, h, w) float -> uint8 GeoTIFF: 0-254 between each channel's min and max, scale and offset per band."""
    lo, hi = data.min(axis=(1, 2)), data.max(axis=(1, 2))
    scale = np.where(hi > lo, (hi - lo) / 254, 1).astype(np.float64)
    profile = {
        "driver": "GTiff",
        "width": data.shape[2],
        "height": data.shape[1],
        "count": data.shape[0],
        "dtype": "uint8",
        "crs": crs,
        "nodata": 255,
        "transform": transform,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "zstd",
        "zstd_level": 9,
        "predictor": 2,
        "interleave": "band",
        "BIGTIFF": "IF_SAFER",
        "num_threads": "ALL_CPUS",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(np.rint((data - lo[:, None, None]) / scale[:, None, None]).astype(np.uint8))
        dst.scales, dst.offsets = scale.tolist(), lo.astype(np.float64).tolist()
        dst.update_tags(**tags)


class Mosaic:
    """Feature mosaic over the windows' union: overlapping windows blended with a cosine ramp of ``ramp_px``."""

    def __init__(self, windows: list[tuple], channels: int, scale: float, size_px: int, ramp_px: int):
        self.x0, self.y1 = min(w[0] for w in windows), max(w[3] for w in windows)
        width = round((max(w[2] for w in windows) - self.x0) / scale)
        height = round((self.y1 - min(w[1] for w in windows)) / scale)
        self.scale, self.n, self.ramp = scale, size_px, ramp_px
        self.data = np.zeros((channels, height, width), dtype=np.float32)
        self.weight = np.zeros((height, width), dtype=np.float32)

    def add(self, bounds: tuple, feat: np.ndarray) -> None:
        col, row = round((bounds[0] - self.x0) / self.scale), round((self.y1 - bounds[3]) / self.scale)
        h, w = self.weight.shape
        flat = (row == 0, row + self.n >= h, col == 0, col + self.n >= w)  # no ramp on the outer edge
        weights = blend_weights(self.n, self.n, self.ramp, flat)
        self.data[:, row : row + self.n, col : col + self.n] += feat * weights
        self.weight[row : row + self.n, col : col + self.n] += weights

    def write(self, path: Path, crs, tags: dict) -> None:
        assert (self.weight > 0).all(), "the windows do not cover their union"
        transform = rasterio.transform.from_origin(self.x0, self.y1, self.scale, self.scale)
        write_embedding(path, self.data / self.weight, transform, crs, tags)


@click.command()
@click.option(
    "--model",
    "model_dir",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Model folder whose model.json gives the windows, preprocessing and encoder.",
)
@click.option(
    "--inputs",
    "inputs_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="inputs.yaml; its *_dino entries are the output paths.",
)
@click.option("--aoi", required=True, type=click.Path(exists=True), help="Prediction area (vector file).")
@click.option("--device", default="cpu", show_default=True)
@click.option("--precision", type=click.Choice(["auto", "bf16", "fp32"]), default="auto", show_default=True)
@click.option("--threads", type=int, default=None, help="CPU threads for torch.")
@click.option(
    "--save-windows",
    type=click.Path(path_type=Path),
    default=None,
    help="Also save every window's full feature map (float32 .npy), for validation.",
)
def main(model_dir, inputs_path, aoi, device, precision, threads, save_windows):
    """Encode the windows of an area with DINOv3 and write one embedding raster per *_dino input."""
    logger.remove()
    logger.add(lambda m: tqdm.write(m, end="", file=sys.stderr), level="INFO")
    if threads:
        torch.set_num_threads(threads)
    spec = json.loads((model_dir / "model.json").read_text())
    enc = spec["embeddings"]
    sources = {k: spec["inputs"][k]["variant_of"] for k in enc["inputs"]}  # embedding input -> encoded input
    raw_spec = {k: v for k, v in spec["inputs"].items() if k not in sources}
    inputs = load_inputs(inputs_path, raw_spec)
    table = yaml.safe_load(inputs_path.read_text())
    outputs = {
        k: [inputs_path.parent / p for p in ([table[k]] if isinstance(table[k], str) else table[k])] for k in sources
    }
    ref = inputs[next(iter(raw_spec))][0]
    area = read_aoi(aoi, ref.crs)
    for rasters in inputs.values():
        for r in rasters:
            area = area.intersection(shapely.box(*r.bounds(ref.crs)))
    size, stride = spec["window"]["size"], spec["window"]["stride"]
    windows = make_windows(area, ref.transform, size, stride)
    bf16 = precision == "bf16" or (precision == "auto" and (device.startswith("cuda") or cpu_has_bf16()))
    logger.info(
        f"{len(windows)} windows; DINOv3 {enc['model']}@{enc['revision'][:8]} on {device}, "
        f"{'bfloat16 autocast' if bf16 else 'float32'}"
    )
    model = DinoEncoder(enc["model"], enc["revision"], enc["out_index"], device, bf16)
    steps = {k: make_steps(spec["preprocessing"].get(k, [])) for k in set(sources.values())}
    n_px, scale = size // enc["patch_size"], (windows[0][2] - windows[0][0]) / (size // enc["patch_size"])
    border = (size - stride) // 2 // enc["patch_size"]
    mosaics = {
        (k, v): Mosaic(windows, enc["channels"], scale, n_px, border) for k in sources for v in range(len(outputs[k]))
    }
    if save_windows:
        save_windows.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, bounds in enumerate(tqdm(windows, desc="encode", leave=False)):
        for key, src in sources.items():
            base, _ = inputs[src][0].read(bounds, size)
            for v in range(len(outputs[key])):
                x, mask = inputs[src][v].read(bounds, size)
                x = base if v == 0 else torch.where(mask, x, base)
                feat = model(steps[src](x[None].to(device)))[0].cpu().numpy()
                mosaics[(key, v)].add(bounds, feat)
                if save_windows:
                    np.save(save_windows / f"{key}_{v}_{i:04d}.npy", feat)
    if save_windows:
        (save_windows / "windows.json").write_text(json.dumps(windows))
    tags = {
        "model": enc["model"],
        "revision": enc["revision"],
        "block": enc["out_index"],
        "precision": "bfloat16 autocast" if bf16 else "float32",
        "window_px": size,
        "stride_px": stride,
        "mosaic": "window feature maps blended over their 256 m overlap with a cosine ramp of 128 m",
    }
    for (key, v), mosaic in mosaics.items():
        mosaic.write(outputs[key][v], ref.crs, {**tags, "source": Path(inputs[sources[key]][v].path).name})
        logger.info(f"wrote {outputs[key][v]} ({outputs[key][v].stat().st_size / 1e6:.0f} MB)")
    logger.info(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
