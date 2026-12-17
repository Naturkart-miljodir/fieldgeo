"""Cut the example input rasters out of the countrywide sources.

Each raster is cut to ``bounds`` snapped outwards to its pixel grid (no resampling), written as a COG (ZSTD,
predictor 2 for integers / 3 for floats) and recorded in ``SOURCES.json`` next to it. With ``--read-as CRS,RES``
the raster is instead read the way the model reads a raster in another CRS or at another resolution (nearest
neighbour onto a grid anchored at the source's upper-left corner, window snapped to whole pixels, as geoml) and
written on the grid of ``bounds`` (in that CRS): the bathymetry of the sat examples, so that the example repeats
the delivered map (a cut of the 50 m source would move the warped grid). With ``--min-depth`` the raster holds
depths (negative below sea level, after its scale/offset) and every value deeper than that is clamped to it, so no
graded depth is shared.

Example:
    uv run python scripts/examples/crop_example.py data/helofytt/grimstad/inputs/rgb.tif \\
        /mnt/g/.../norway_ortho_50cm_25833.tif --bounds=131864.5,6487928,133896.5,6490956 --source "Norge i bilder ..."
"""

import json
import math
import subprocess
from pathlib import Path

import click
import numpy as np
import rasterio
from affine import Affine
from loguru import logger
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.windows import Window, from_bounds


def record_source(out: Path, entry: dict) -> None:
    sources_path = out.parent / "SOURCES.json"
    sources = json.loads(sources_path.read_text()) if sources_path.exists() else []
    sources = [s for s in sources if s["file"] != out.name] + [entry]
    sources_path.write_text(json.dumps(sorted(sources, key=lambda s: s["file"]), indent=1, ensure_ascii=False) + "\n")


def cut(src, bounds: tuple) -> tuple[np.ndarray, Affine]:
    """``bounds`` snapped outwards to the source's pixel grid, read boundless."""
    w = from_bounds(*bounds, transform=src.transform)
    col0, row0 = int(np.floor(w.col_off + 1e-6)), int(np.floor(w.row_off + 1e-6))
    col1 = int(np.ceil(w.col_off + w.width - 1e-6))
    row1 = int(np.ceil(w.row_off + w.height - 1e-6))
    win = Window(col0, row0, col1 - col0, row1 - row0)
    return src.read(window=win, boundless=True, fill_value=src.nodata), src.window_transform(win)


def read_as_model(src, bounds: tuple, crs: str, res: float) -> tuple[np.ndarray, Affine]:
    """``bounds`` (in ``crs``, on a ``res`` grid) read as marinkart/geoml read it: nearest-neighbour WarpedVRT on
    the grid that calculate_default_transform anchors at the source's corner, window snapped to whole pixels."""
    transform, width, height = calculate_default_transform(
        src.crs, crs, src.width, src.height, *src.bounds, resolution=(res, res)
    )
    ncol, nrow = round((bounds[2] - bounds[0]) / res), round((bounds[3] - bounds[1]) / res)
    out = np.full((src.count, nrow, ncol), src.nodata, dtype=src.dtypes[0])
    with WarpedVRT(src, crs=crs, transform=transform, width=width, height=height) as vrt:
        w = from_bounds(*bounds, transform=vrt.transform)
        col, row = math.floor(w.col_off + 0.5), math.floor(w.row_off + 0.5)
        c0, r0, c1, r1 = max(col, 0), max(row, 0), min(col + ncol, vrt.width), min(row + nrow, vrt.height)
        if c1 > c0 and r1 > r0:
            out[:, r0 - row : r1 - row, c0 - col : c1 - col] = vrt.read(window=Window(c0, r0, c1 - c0, r1 - r0))
    return out, Affine(res, 0, bounds[0], 0, -res, bounds[3])


@click.command()
@click.argument("out", type=click.Path(path_type=Path))
@click.argument("src_path", type=click.Path(exists=True, path_type=Path))
@click.option("--bounds", required=True, help="xmin,ymin,xmax,ymax in the source CRS (in CRS with --read-as).")
@click.option("--read-as", default=None, help="CRS,RES: read as the model reads it onto that grid, e.g. EPSG:32633,10.")
@click.option("--source", required=True, help="Dataset name and owner for SOURCES.json.")
@click.option("--min-depth", type=float, default=None, help="Clamp values below this (m, after scale/offset).")
@click.option("--note", default="", help="Free text for SOURCES.json.")
@click.option("--overviews/--no-overviews", default=True, show_default=True, help="COG overviews (none for embeddings).")
def main(
    out: Path,
    src_path: Path,
    bounds: str,
    read_as: str | None,
    source: str,
    min_depth: float | None,
    note: str,
    overviews: bool,
) -> None:
    bounds = tuple(float(v) for v in bounds.split(","))
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src_path) as src:
        if read_as:
            crs, res = read_as.split(",")
            data, transform = read_as_model(src, bounds, crs, float(res))
            how = (
                f"read as the model reads it (nearest neighbour, {res} m, {crs}; geoml's warp grid on the whole "
                f"source) on {tuple(round(v, 3) for v in bounds)}"
            )
        else:
            crs = src.crs
            data, transform = cut(src, bounds)
            how = f"cut to {tuple(round(v, 3) for v in bounds)} on the source's pixel grid"
        profile = src.profile | {
            "driver": "GTiff",
            "crs": crs,
            "width": data.shape[2],
            "height": data.shape[1],
            "transform": transform,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "zstd",
        }
        scales, offsets = src.scales, src.offsets
        clamped = 0
        if min_depth is not None:
            valid = data != src.nodata
            raw_min = (min_depth - offsets[0]) / scales[0]  # raw value of min_depth
            deep = valid & (data < raw_min)
            clamped = int(deep.sum())
            data[deep] = np.ceil(raw_min) if np.issubdtype(data.dtype, np.integer) else raw_min
        tmp = out.with_suffix(".tmp.tif")
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.write(data)
            dst.scales, dst.offsets = scales, offsets
            for i in range(src.count):
                if src.descriptions[i]:
                    dst.set_band_description(i + 1, src.descriptions[i])
    predictor = "3" if np.issubdtype(data.dtype, np.floating) else "2"
    subprocess.run(
        [
            "gdal_translate",
            "-q",
            "-of",
            "COG",
            "-co",
            "COMPRESS=ZSTD",
            "-co",
            f"PREDICTOR={predictor}",
            "-co",
            "RESAMPLING=NEAREST",
            "-co",
            "NUM_THREADS=ALL_CPUS",
            "-co",
            "BIGTIFF=IF_SAFER",
            *([] if overviews else ["-co", "OVERVIEWS=NONE"]),
            str(tmp),
            str(out),
        ],
        check=True,
    )
    tmp.unlink()
    how += f", {data.shape[2]} x {data.shape[1]} px"
    if min_depth is not None:
        how += f"; {clamped} pixels deeper than {min_depth} m set to {min_depth} m (no graded depth shared)"
    entry = {"file": out.name, "source": source, "how": how} | ({"note": note} if note else {})
    record_source(out, entry)
    logger.info(
        f"{out}: {data.shape[2]} x {data.shape[1]} px, {out.stat().st_size / 1e6:.1f} MB"
        + (f", {clamped} pixels clamped to {min_depth} m" if min_depth is not None else "")
    )


if __name__ == "__main__":
    main()
