"""The satellite habitat raster: the substrate and vegetation heads merged per pixel into the habitat classes.

The two ``_raw`` rasters of ``marinkart sat predict`` (percent per class, EPSG:32633) become one 6-band raster in the
band order of the ``marint`` class system, the input of ``marinkart polygons run``:

    ROCK      bare hard bottom: P(stones/boulders or bedrock) x P(no vegetation)
    SEDIMENT  bare soft bottom: P(soft or mixed) x P(no vegetation)
    ALGAE     brown algae on any substrate; with rule C also eelgrass predicted on hard bottom
    ANGIO     eelgrass on soft/mixed bottom; with rule B also on hard bottom
    DEEP      no recoverable bottom signal: the vegetation head's no_signal
    ANTHRO    0 everywhere: man-made structures come only from a burn layer (the delivery burned FKB floating docks)

renormalised to sum to 1 and stored as uint8 0-100, nodata 255 where either head has none. The delivered map used rule
C. The raster is tagged EPSG:25833 without resampling: PROJ's transformation EPSG:32633 -> 25833 is the identity (WGS
84 = ETRS89 at this accuracy), so this is what a reprojection would do; the true offset is under 1 m.

Ported from the delivery's ``habitat_raw_tile.py`` / ``habitat_rules_test.prob_stack`` (marint_geoml_local).
"""

import subprocess
from pathlib import Path

import numpy as np
import rasterio
from loguru import logger
from rasterio.windows import Window

SOFT, MIXED, STONES, BEDROCK, SUB_NO_SIGNAL = range(5)  # substrate head channels
NONE, EELGRASS, BROWN, VEG_NO_SIGNAL = range(4)  # vegetation head channels
BANDS = ["ROCK", "SEDIMENT", "ALGAE", "ANGIO", "DEEP", "ANTHRO"]  # the marint class system
OUT_CRS = "EPSG:25833"
ROWS = 1024


def prob_stack(ps: np.ndarray, pv: np.ndarray, rule: str = "C") -> np.ndarray:
    """Habitat probabilities (5, n) in BANDS order (without ANTHRO) from percent stacks ps (5, n) and pv (4, n)."""
    if rule not in ("B", "C"):
        raise ValueError(f"rule {rule!r}: expected B or C")
    ps, pv = ps / 100.0, pv / 100.0
    soft, hard = ps[SOFT] + ps[MIXED], ps[STONES] + ps[BEDROCK]
    eel_on_hard = hard * pv[EELGRASS]
    p_sed = soft * pv[NONE]
    p_eel = soft * pv[EELGRASS] + (0 if rule == "C" else eel_on_hard)
    p_brown = (soft + hard) * pv[BROWN] + (eel_on_hard if rule == "C" else 0)
    p_rock = hard * pv[NONE]
    st = np.stack([p_rock, p_sed, p_brown, p_eel, pv[VEG_NO_SIGNAL]])
    return st / np.clip(st.sum(0), 1e-9, None)


def habitat_raw(substrate: Path, vegetation: Path, out: Path, rule: str = "C") -> Path:
    """Write the habitat raster of the module docstring as a COG; returns ``out``."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(substrate) as s, rasterio.open(vegetation) as v:
        if s.transform != v.transform or s.shape != v.shape:
            raise ValueError(f"{substrate} and {vegetation} are not on one grid")
        if (s.count, v.count) != (5, 4):
            raise ValueError(f"expected 5 substrate and 4 vegetation bands, got {s.count} and {v.count}")
        profile = {"driver": "GTiff", "width": s.width, "height": s.height, "count": 6, "dtype": "uint8",
                   "nodata": 255, "crs": OUT_CRS, "transform": s.transform, "tiled": True, "blockxsize": 512,
                   "blockysize": 512, "compress": "zstd", "BIGTIFF": "IF_SAFER"}
        tmp = out.with_suffix(".tmp.tif")
        n_valid = 0
        with rasterio.open(tmp, "w", **profile) as dst:
            for r0 in range(0, s.height, ROWS):
                h = min(ROWS, s.height - r0)
                w = Window(0, r0, s.width, h)
                ps = s.read(window=w).reshape(5, -1).astype(np.float32)
                pv = v.read(window=w).reshape(4, -1).astype(np.float32)
                valid = (ps[0] != s.nodata) & (pv[0] != v.nodata)
                block = np.full((6, h * s.width), 255, np.uint8)
                if valid.any():
                    block[:5, valid] = np.rint(prob_stack(ps[:, valid], pv[:, valid], rule) * 100).astype(np.uint8)
                    block[5, valid] = 0
                n_valid += int(valid.sum())
                dst.write(block.reshape(6, h, s.width), window=w)
            for i, name in enumerate(BANDS, 1):
                dst.set_band_description(i, name)
            dst.update_tags(rule=rule, source_crs=str(s.crs), substrate=Path(substrate).name,
                            vegetation=Path(vegetation).name)
    subprocess.run(["gdal_translate", "-q", "-of", "COG", "-co", "COMPRESS=ZSTD", "-co", "PREDICTOR=YES",
                    "-co", "RESAMPLING=NEAREST", "-co", "NUM_THREADS=ALL_CPUS", "-co", "BIGTIFF=IF_SAFER",
                    str(tmp), str(out)], check=True)
    tmp.unlink()
    logger.info(f"rule {rule}: {out} ({s.width} x {s.height} px, {n_valid:,} px with a prediction)")
    return out
