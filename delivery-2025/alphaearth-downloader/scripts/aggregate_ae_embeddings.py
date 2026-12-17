"""Aggregate multi-year AlphaEarth embeddings into temporal summary statistics.

Motivation
----------
AlphaEarth Foundation (AEF) embeddings are 64-dimensional, L2-normalized vectors
that lie on the unit hypersphere S^63. Each annual embedding summarises a full
year of multi-source Earth Observation data (Sentinel-1/2, Landsat, ERA5, DEM,
etc.) for every ~10 m pixel.

Using only a single year captures average conditions but discards information
about interannual variability — information that is ecologically meaningful.
For instance, a pixel that is consistently alpine heath will have nearly
identical embeddings across years (high temporal agreement), whereas a pixel
undergoing land-cover change will show large year-to-year shifts.

This script computes three complementary temporal features per pixel:

1. **Temporal mean (re-normalized)** — 64 bands.
   The element-wise mean of the annual embeddings, projected back onto the unit
   hypersphere via L2 re-normalization. This approximates the Fréchet mean on
   S^63 and represents the "average" environmental state.

2. **Temporal standard deviation** — 64 bands.
   The element-wise standard deviation across years. This captures *which*
   embedding dimensions vary over time, encoding the nature (not just the
   magnitude) of interannual variability.

3. **Norm of the raw mean** — 1 band.
   The L2 norm of the element-wise mean *before* re-normalization. Because the
   inputs are unit vectors, this scalar lies in (0, 1] and directly measures
   temporal agreement: ~1.0 means the pixel is stable across years, lower
   values indicate change. This is derived from the identity
   ||mean(e_i)||^2 = 1 - (average pairwise angular spread), making it a
   principled summary of temporal consistency on the hypersphere.

Output: a single GeoTIFF with 129 float32 bands (64 + 64 + 1).

Error handling
--------------
If a TIFF tile is corrupt / unreadable for a given year, the read for that year
is replaced by a copy of the first successfully-read year in the same block.
This keeps the output gap-free while having minimal impact on the statistics
(one duplicated year out of many). All such substitutions are logged to both
the console and a timestamped log file.

Parallelism
-----------
Block-level computation is parallelised across threads. Each worker thread
maintains its own set of rasterio file handles (via thread-local storage) to
avoid sharing GDAL dataset objects across threads. Numpy operations release the
GIL, so the compute-heavy parts (mean, std, norm) run in true parallel.

Memory usage per in-flight block:
    input stack : n_years * 64 * block_size^2 * 4 bytes
    output array: 129 * block_size^2 * 4 bytes
    Example (5 years, 1024 block): ~1.25 GB + ~0.5 GB = ~1.75 GB per block
    With 8 workers: ~14 GB peak

Usage
-----
    uv run python scripts/aggregate_ae_embeddings.py \
        --output /mnt/s/External_data/AlphaEarth/AE-multiyear-2020-2024.tif \
        /mnt/s/External_data/AlphaEarth/AE-2020.tif \
        /mnt/s/External_data/AlphaEarth/AE-2021.tif \
        /mnt/s/External_data/AlphaEarth/AE-2022.tif \
        /mnt/s/External_data/AlphaEarth/AE-2023.tif \
        /mnt/s/External_data/AlphaEarth/AE-2024.tif

    # Tune parallelism and block size to fit available memory
    uv run python scripts/aggregate_ae_embeddings.py \
        --output output.tif --workers 4 --block-size 512 \
        AE-2022.tif AE-2023.tif AE-2024.tif
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import rasterio as rio
from loguru import logger
from rasterio.enums import Resampling
from rasterio.windows import Window
from tqdm import tqdm

# Give GDAL a generous block cache (1 GB) for reading large multi-band TIFFs.
os.environ.setdefault("GDAL_CACHEMAX", "1024")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
AE_EMBEDDING_DIM = 64
NODATA_VALUE = np.float32(np.nan)

# Band naming scheme: mean_00..mean_63, std_00..std_63, norm_of_mean
BAND_DESCRIPTIONS = (
    [f"mean_{i:02d}" for i in range(AE_EMBEDDING_DIM)]
    + [f"std_{i:02d}" for i in range(AE_EMBEDDING_DIM)]
    + ["norm_of_mean"]
)
N_OUTPUT_BANDS = len(BAND_DESCRIPTIONS)  # 129

# Thread-local storage for per-thread rasterio file handles.
# Each thread lazily opens its own set of DatasetReader objects on first use,
# avoiding the GDAL thread-safety limitation while reusing handles across blocks.
_thread_local = threading.local()


def setup_logging() -> Path:
    """Configure loguru to log to both stderr and a timestamped file.

    Returns the path to the log file.
    """
    # Remove default handler (we'll add our own)
    logger.remove()

    # Console: INFO level, concise format
    logger.add(sys.stderr, level="INFO", format="{level.icon} {message}")

    # File: DEBUG level, full format with timestamps
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = Path(f"aggregate_ae_{timestamp}.log")
    logger.add(log_path, level="DEBUG", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")

    return log_path


def validate_inputs(paths: list[Path]) -> rio.profiles.Profile:
    """Verify that all input rasters share the same grid and return the profile.

    Checks CRS, transform, shape, band count, and dtype. Raises ValueError
    on any mismatch.
    """
    if len(paths) < 2:
        raise ValueError("Need at least 2 input files to compute temporal statistics.")

    ref = rio.open(paths[0])
    ref_meta = {
        "crs": ref.crs,
        "transform": ref.transform,
        "shape": (ref.height, ref.width),
        "count": ref.count,
    }
    ref.close()

    if ref_meta["count"] != AE_EMBEDDING_DIM:
        raise ValueError(
            f"{paths[0].name} has {ref_meta['count']} bands, expected {AE_EMBEDDING_DIM}."
        )

    for p in paths[1:]:
        with rio.open(p) as src:
            if src.crs != ref_meta["crs"]:
                raise ValueError(f"CRS mismatch: {paths[0].name} vs {p.name}")
            if src.transform != ref_meta["transform"]:
                raise ValueError(f"Transform mismatch: {paths[0].name} vs {p.name}")
            if (src.height, src.width) != ref_meta["shape"]:
                raise ValueError(f"Shape mismatch: {paths[0].name} vs {p.name}")
            if src.count != AE_EMBEDDING_DIM:
                raise ValueError(
                    f"{p.name} has {src.count} bands, expected {AE_EMBEDDING_DIM}."
                )

    with rio.open(paths[0]) as src:
        profile = src.profile.copy()

    return profile


def _get_thread_sources(paths: list[Path]) -> list[rio.DatasetReader]:
    """Return per-thread rasterio DatasetReader handles, opening lazily."""
    if not hasattr(_thread_local, "sources"):
        _thread_local.sources = [rio.open(p) for p in paths]
    return _thread_local.sources


def compute_block(
    paths: list[Path], window: Window
) -> tuple[Window, np.ndarray]:
    """Read and compute temporal statistics for a single spatial block.

    Opens per-thread file handles via thread-local storage so this function
    is safe to call from multiple threads concurrently.

    If a year's tile is corrupt/unreadable, it is replaced by a copy of the
    first successfully-read year in the same block. This keeps the output
    gap-free. All substitutions are logged.

    Parameters
    ----------
    paths : Paths to the annual AE embedding GeoTIFFs.
    window : rasterio Window defining the spatial block.

    Returns
    -------
    (window, result) where result is np.ndarray of shape (129, h, w), float32.
    Pixels that are nodata in *any* year are set to NaN across all output bands.
    """
    sources = _get_thread_sources(paths)
    n_years = len(sources)
    h = window.height
    w = window.width

    # Read all years, tracking which ones failed
    stack = np.empty((n_years, AE_EMBEDDING_DIM, h, w), dtype=np.float32)
    failed = []
    first_good = None

    for i, src in enumerate(sources):
        try:
            stack[i] = src.read(window=window).astype(np.float32)
            if first_good is None:
                first_good = i
        except Exception as e:
            logger.warning(
                f"Corrupt tile in {paths[i].name} at "
                f"row={window.row_off}, col={window.col_off}: {e}"
            )
            failed.append(i)

    # If ALL years failed, return nodata
    if first_good is None:
        out = np.full((N_OUTPUT_BANDS, h, w), NODATA_VALUE, dtype=np.float32)
        return window, out

    # Replace failed years with a copy of the first good year
    for i in failed:
        logger.info(
            f"Substituting {paths[i].name} with {paths[first_good].name} "
            f"at row={window.row_off}, col={window.col_off}"
        )
        stack[i] = stack[first_good]

    # Build a valid-data mask. A pixel is valid only if it has data in every
    # year. AE nodata can be NaN or the sentinel value -10.0.
    valid = np.ones((h, w), dtype=bool)
    for i in range(n_years):
        band0 = stack[i, 0]
        valid &= ~np.isnan(band0) & (band0 != -10.0)

    # Allocate output
    out = np.full((N_OUTPUT_BANDS, h, w), NODATA_VALUE, dtype=np.float32)

    if not valid.any():
        return window, out

    # Extract valid pixels: (n_years, 64, n_valid)
    valid_stack = stack[:, :, valid]

    # --- Temporal mean (Euclidean) ---
    mean_raw = valid_stack.mean(axis=0)  # (64, n_valid)

    # --- Norm of the raw mean (temporal agreement score) ---
    norm_of_mean = np.linalg.norm(mean_raw, axis=0, keepdims=True)  # (1, n_valid)

    # --- Re-normalize mean back onto the hypersphere ---
    # Guard against zero-norm edge case (astronomically unlikely for real data)
    safe_norm = np.where(norm_of_mean > 0, norm_of_mean, 1.0)
    mean_normalized = mean_raw / safe_norm  # (64, n_valid)

    # --- Per-dimension temporal standard deviation ---
    std = valid_stack.std(axis=0, ddof=0)  # (64, n_valid) — population std

    # Write valid pixels into output
    out[:AE_EMBEDDING_DIM, valid] = mean_normalized
    out[AE_EMBEDDING_DIM : 2 * AE_EMBEDDING_DIM, valid] = std
    out[2 * AE_EMBEDDING_DIM, valid] = norm_of_mean[0]

    return window, out


def aggregate(
    input_paths: list[Path],
    output_path: Path,
    block_size: int = 1024,
    workers: int | None = None,
) -> None:
    """Aggregate multi-year AE embeddings and write the output GeoTIFF.

    Parameters
    ----------
    input_paths : Paths to annual AE embedding GeoTIFFs.
    output_path : Path for the output 129-band GeoTIFF.
    block_size : Spatial block size (pixels) for chunked processing.
    workers : Number of parallel worker threads. Defaults to min(cpu_count, 8).
    """
    profile = validate_inputs(input_paths)

    height = profile["height"]
    width = profile["width"]
    n_years = len(input_paths)

    if workers is None:
        workers = min(os.cpu_count() or 1, 8)

    # Memory estimation
    bytes_per_block_input = n_years * AE_EMBEDDING_DIM * block_size * block_size * 4
    bytes_per_block_output = N_OUTPUT_BANDS * block_size * block_size * 4
    bytes_per_block = bytes_per_block_input + bytes_per_block_output
    peak_memory_gb = (bytes_per_block * workers) / (1024**3)

    # Update profile for output.
    # BIGTIFF=YES is required — 129 bands × 155k×124k × float32 > 4 GB.
    # NUM_THREADS=ALL_CPUS enables multi-threaded DEFLATE compression in GDAL.
    profile.update(
        driver="GTiff",
        count=N_OUTPUT_BANDS,
        dtype="float32",
        nodata=float("nan"),
        compress="deflate",
        predictor=2,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        bigtiff="yes",
        num_threads="all_cpus",
    )

    # Remove driver-specific keys inherited from the input that might conflict
    for key in ("interleave",):
        profile.pop(key, None)

    years_str = ", ".join(p.stem for p in input_paths)
    logger.info(f"Aggregating {n_years} years: {years_str}")
    logger.info(f"Grid: {width} x {height} pixels")
    logger.info(f"Output: {output_path} ({N_OUTPUT_BANDS} bands)")
    logger.info(f"Workers: {workers}, block size: {block_size}")
    logger.info(f"Estimated peak memory: ~{peak_memory_gb:.1f} GB")

    # Build list of all windows
    windows = []
    for row_off in range(0, height, block_size):
        block_h = min(block_size, height - row_off)
        for col_off in range(0, width, block_size):
            block_w = min(block_size, width - col_off)
            windows.append(Window(col_off, row_off, block_w, block_h))

    with rio.open(output_path, "w", **profile) as dst:
        # Set band descriptions
        for i, desc in enumerate(BAND_DESCRIPTIONS, start=1):
            dst.set_band_description(i, desc)

        with ThreadPoolExecutor(max_workers=workers) as executor:
            # Submit blocks in a bounded fashion: keep at most 2*workers blocks
            # in flight to prevent unbounded memory growth from buffered results.
            max_in_flight = workers * 2
            futures = {}
            window_iter = iter(enumerate(windows))
            submitted = 0
            completed = 0

            def submit_next():
                """Submit the next block if any remain."""
                nonlocal submitted
                try:
                    _, w = next(window_iter)
                    future = executor.submit(compute_block, input_paths, w)
                    futures[future] = w
                    submitted += 1
                except StopIteration:
                    pass

            # Seed the pipeline
            for _ in range(min(max_in_flight, len(windows))):
                submit_next()

            with tqdm(total=len(windows), desc="Processing", unit="block") as pbar:
                while futures:
                    # Wait for any block to complete
                    done = next(as_completed(futures))
                    window, result = done.result()
                    del futures[done]
                    completed += 1

                    # Write result (single-threaded — rasterio writing is not
                    # thread-safe)
                    dst.write(result, window=window)
                    pbar.update(1)

                    # Submit another block to keep the pipeline full
                    submit_next()

    # Build overviews for efficient visualisation
    logger.info("Building overviews...")
    with rio.open(output_path, "r+") as dst:
        dst.build_overviews([4, 16, 64], Resampling.average)
        dst.update_tags(ns="rio_overview", resampling="average")

    logger.info("Done.")


def main():
    log_path = setup_logging()
    logger.info(f"Log file: {log_path}")

    parser = argparse.ArgumentParser(
        description="Aggregate multi-year AlphaEarth embeddings into temporal statistics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage\n-----\n")[1] if "Usage" in (__doc__ or "") else None,
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Paths to annual AE embedding GeoTIFFs (at least 2).",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        required=True,
        help="Output path for the aggregated GeoTIFF.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=1024,
        help="Spatial block size in pixels for chunked I/O (default: 1024).",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=None,
        help="Number of parallel worker threads (default: min(cpu_count, 8)).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the output file if it already exists.",
    )
    args = parser.parse_args()

    # Validate inputs exist
    for p in args.inputs:
        if not p.exists():
            parser.error(f"Input file not found: {p}")

    if args.output.exists() and not args.overwrite:
        parser.error(
            f"Output file already exists: {args.output}\n"
            f"Use --overwrite to replace it."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    aggregate(args.inputs, args.output, args.block_size, args.workers)


if __name__ == "__main__":
    main()
