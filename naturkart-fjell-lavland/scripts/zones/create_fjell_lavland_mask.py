#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "click>=8.1",
#     "geopandas>=1.0",
#     "loguru>=0.7",
#     "numpy>=2.0",
#     "pyogrio>=0.9",
#     "rasterio>=1.4",
#     "scipy>=1.14",
#     "tqdm>=4.66",
# ]
# ///
"""
Fjell / lavland mask for mainland Norway, 50 m, in one pass.

Inputs: NIBIO SR16 tree height, Copernicus HR-WSI snow cover duration (SCD),
Kartverket DTM 50 and seNorge summer (JJA) temperature. The stages, in order:

1. **Treeline surface, lowered.** The share of ground that is forest per
   25 m elevation band, in 10, 25 and 50 km Gaussian windows; the treeline is
   where it falls through ``--treeline-forest-fraction``, read from the top
   down. Ground below the surface lowered by ``--treeline-offset`` is lavland.

2. **Snow profile.** The mean SCD per 25 m elevation band over treeless,
   non-water, non-glacier ground in 10, 25 and 50 km Gaussian windows. Outside
   the sampled bands a local-linear regression of logit(SCD / 365) on
   elevation extrapolates, its slope shrunk toward the wider windows
   (``--slope-stiffness-m``).

3. **Snow-day thresholds from the forest isotherms.** The summer temperature
   is regressed on elevation and inverted at ``--isotherm-upper`` and
   ``--isotherm-lower``; the snow profile read at those elevations gives the
   two snow-day thresholds, smoothed over ``--threshold-smoothing-km``.

4. **Snow surfaces.** Each window's profile is crossed at the two thresholds
   and the crossings are blended fine to coarse by their standard errors: the
   lower snow surface (lavland ceiling candidate) and the upper snow surface
   (fjell floor).

5. **Combine.** The lavland ceiling is the higher of the lowered treeline and
   the lower snow surface; the fjell floor is the higher of the treeline
   raised by ``FLOOR_OFFSET_M`` and the upper snow surface. Between the two
   is overgangssone.

6. **Smoothing.** A Gaussian-weighted ordinal median (``--smooth-sigma-m``),
   then patches below ``--mmu-ha`` are absorbed into the class of their outer
   ring; patches touching nodata or the raster edge are kept. Both the raw
   and the smoothed mask are written.

Outputs (EPSG:25833, all in ``--out-dir``, written locally first and copied):

    fjell_lavland_50m_treeline-snow-tempcal_<tag>.tif   1 lavland,
        2 overgangssone, 3 fjell, 255 nodata (+ .qml)
    fjell_lavland_50m_treeline-snow-tempcal_<tag>_smooth.tif
        the same after stage 6 (+ .qml) -- the product to use
    surfaces_100m_treeline-snow-tempcal_<tag>.tif       float32 bands:
        treeline, treeline_lowered, snow_lower, snow_upper, lavland_ceiling,
        fjell_floor (m a.s.l.)
    snow_profile_1km_treeline-snow-tempcal_<tag>.tif    diagnostics per
        threshold (crossing z_*, standard error se_*, slope in days / 100 m,
        direct_*, extrap_* in m, weight_*, source_*), the isotherm elevations
        and snow-day thresholds, the treeline's 10 km estimate and source

Standalone: the dependencies are declared inline (PEP 723), so ``uv run``
resolves them without touching any project. ``gdaladdo`` must be on PATH.

Usage:
    uv run scripts/zones/create_fjell_lavland_mask.py --dtm DTM --scd SCD --forest SR16 --outline OUTLINE \\
        --temperature TEMPERATURE --water WATER --out-dir DIR                 # national
    uv run scripts/zones/create_fjell_lavland_mask.py <same inputs> \\
        --bbox -28000 6655000 32000 6712000 --tag folgefonna                  # a region

A ``--bbox`` run fits the surfaces with a 30 km context buffer and writes only
the requested extent.
"""

# ruff: noqa: E402
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from datetime import date
from pathlib import Path

# The rasterio and pyproj wheels ship their own PROJ and GDAL data: the
# variables of a system GDAL are dropped before the geospatial imports.
for _var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_var, None)

import click
import geopandas as gpd
import numpy as np
import rasterio
from loguru import logger
from rasterio import features
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds
from scipy import ndimage
from tqdm import tqdm

# --- Inputs ---------------------------------------------------------------
WATER_CLASSES = (1, 2, 3, 4, 5)  # Elv, Innsjo, Havflate, Kanal, SnoIsbre
WATER_RES = 10  # resolution the water layer is sampled at, m
WATER_MIN_FRACTION = 0.25  # a working-grid pixel with this much water is not ground

CRS = "EPSG:25833"
RES = 50  # working grid, m (the DTM 50 grid)
CELL = 1000  # aggregation cell for both surfaces, m
TREELINE_SIGMAS = (10_000, 25_000, 50_000)  # treeline windows, fine to coarse, m
TREELINE_BAND = 25  # elevation band of the forest-fraction profile, m
TREELINE_TOP = 2600  # highest band edge, m
TREELINE_MIN_GROUND = 400  # px (1 km2) a band needs in the window to be read
FOREST_RES = 10  # resolution the SR16 height raster (16 m) is sampled at, m
FOREST_FRACTION = 0.5  # a 50 m pixel is forest if >= this fraction is
FLOOR_OFFSET_M = 100  # the fjell floor candidate is the treeline raised by this, m
SNOW_SIGMAS = (10_000, 25_000, 50_000)  # profile-fit windows, fine to coarse, m
SNOW_SE_TOLERANCE = 30.0  # m; a window's crossing keeps full weight below this error
SNOW_MIN_BAND_PX = 400  # px (1 km2) of sample a band needs in the window to be read
SNOW_MIN_FRACTION = 0.05  # window must be >= 5 % usable treeless ground
SNOW_MIN_SLOPE = 1.0  # days / 100 m at the threshold, else ill-conditioned
TEMP_SIGMA = 25_000  # Gaussian window of the temperature profile fit, m
THRESHOLD_RANGE = (30.0, 350.0)  # snow days a calibrated threshold may take
STEM = "treeline-snow-tempcal"  # product family name in the output files
SURFACE_SMOOTH_CELLS = 2  # final Gaussian smoothing of the 1 km surfaces
BBOX_BUFFER = 30_000  # context around a --bbox, m
SMOOTH_CORE = 4096  # px; the smoothing runs on blocks of this size ...
SMOOTH_HALO = 64  # ... with this much context (> 3 sigma + the MMU patch size)
NODATA_MASK = 255
NODATA_FLOAT = -9999.0
LAVLAND, OVERGANG, FJELL = 1, 2, 3
COLORMAP = {
    LAVLAND: (210, 232, 200, 255),
    OVERGANG: (232, 216, 160, 255),
    FJELL: (166, 206, 227, 255),
    NODATA_MASK: (0, 0, 0, 0),
}
QML = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.34">
  <pipe>
    <rasterrenderer type="paletted" band="1" opacity="1">
      <colorPalette>
        <paletteEntry value="1" color="#d2e8c8" alpha="255" label="lavland"/>
        <paletteEntry value="2" color="#e8d8a0" alpha="255" label="overgangssone"/>
        <paletteEntry value="3" color="#a6cee3" alpha="255" label="fjell"/>
        <paletteEntry value="255" color="#000000" alpha="0" label="no data"/>
      </colorPalette>
    </rasterrenderer>
  </pipe>
</qgis>
"""
GTIFF_OPTS = dict(
    driver="GTiff",
    tiled=True,
    blockxsize=512,
    blockysize=512,
    compress="ZSTD",
    zstd_level=1,
    bigtiff="YES",
)


# --- Grid -----------------------------------------------------------------
class Grid:
    """A window of the DTM 50 grid: the working grid of one run."""

    def __init__(self, transform: Affine, width: int, height: int):
        self.transform, self.width, self.height = transform, width, height

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        left, top = self.transform * (0, 0)
        right, bottom = self.transform * (self.width, self.height)
        return left, bottom, right, top

    def window_of(self, bounds: tuple[float, float, float, float]) -> Window:
        win = from_bounds(*bounds, self.transform).round_offsets().round_lengths()
        return win.intersection(Window(0, 0, self.width, self.height))

    def sub(self, win: Window) -> Grid:
        return Grid(
            self.transform * Affine.translation(win.col_off, win.row_off),
            int(win.width),
            int(win.height),
        )

    def coarse(self, factor: int) -> Grid:
        """The grid of factor x factor blocks, covering this grid fully."""
        t = self.transform * Affine.scale(factor)
        return Grid(t, math.ceil(self.width / factor), math.ceil(self.height / factor))


def open_grid(dtm: Path) -> Grid:
    with rasterio.open(dtm) as src:
        if abs(src.transform.a) != RES:
            raise ValueError(f"{dtm} is not a {RES} m raster")
        return Grid(src.transform, src.width, src.height)


def read_on_grid(
    path: Path, grid: Grid, resampling: Resampling, band: int = 1
) -> np.ndarray:
    """Read a raster warped onto the working grid (nodata -> NaN)."""
    with rasterio.open(path) as src:
        with WarpedVRT(
            src,
            crs=CRS,
            transform=grid.transform,
            width=grid.width,
            height=grid.height,
            resampling=resampling,
            dtype="float32",
        ) as vrt:
            arr = vrt.read(band).astype(np.float32)
            nodata = src.nodata
    if nodata is not None:
        arr[arr == nodata] = np.nan
    return arr


def resample_to(arr: np.ndarray, src_grid: Grid, dst_grid: Grid) -> np.ndarray:
    """Bilinear resampling of a (NaN-free) coarse field onto another grid."""
    out = np.full(dst_grid.shape, np.nan, np.float32)
    reproject(
        arr.astype(np.float32),
        out,
        src_transform=src_grid.transform,
        src_crs=CRS,
        dst_transform=dst_grid.transform,
        dst_crs=CRS,
        src_nodata=np.nan,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return out


# --- Helpers on the 1 km grid --------------------------------------------
def nearest_fill(a: np.ndarray) -> np.ndarray:
    """Fill NaN cells with the value of the nearest finite cell."""
    if not np.isnan(a).any():
        return a
    if not np.isfinite(a).any():
        raise ValueError("nothing to fill from: the field is empty")
    idx = ndimage.distance_transform_edt(
        np.isnan(a), return_distances=False, return_indices=True
    )
    return a[tuple(idx)]


def logit(p: np.ndarray | float) -> np.ndarray | float:
    return np.log(p / (1.0 - p))


def expit(y: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-y))


# --- Stage 1: treeline surface -------------------------------------------
def forest_histograms(
    dem: np.ndarray, forest: np.ndarray, grid: Grid, grid1k: Grid
) -> tuple[np.ndarray, np.ndarray]:
    """Per 1 km cell: pixel counts of all ground and of forest per elevation
    band (TREELINE_BAND m, up to TREELINE_TOP m). Shape (rows, cols, bands)."""
    f = CELL // RES
    ch, cw = grid1k.shape
    nb = TREELINE_TOP // TREELINE_BAND
    h_all = np.zeros((ch, cw, nb), np.float32)
    h_for = np.zeros((ch, cw, nb), np.float32)
    for i in tqdm(range(ch), desc="forest histograms", leave=False):
        rows = slice(i * f, min((i + 1) * f, grid.height))
        z = dem[rows]
        ok = np.isfinite(z)
        band = np.clip((np.nan_to_num(z) // TREELINE_BAND).astype(np.int64), 0, nb - 1)
        cell = (np.arange(z.shape[1]) // f)[None, :].repeat(z.shape[0], 0)
        key = cell * nb + band
        h_all[i] = np.bincount(key[ok], minlength=cw * nb).reshape(cw, nb)
        sel = ok & forest[rows]
        h_for[i] = np.bincount(key[sel], minlength=cw * nb).reshape(cw, nb)
    return h_all, h_for


def forest_fraction_crossing(
    h_all: np.ndarray, h_for: np.ndarray, sigma_m: float, threshold: float
) -> np.ndarray:
    """Elevation where the share of ground that is forest falls through
    ``threshold``, per node, from Gaussian-window sums of the histograms.

    Read from the top down and interpolated linearly between bands; bands with
    less than TREELINE_MIN_GROUND pixels of ground in the window are not read.
    NaN where the window's ground does not reach the treeline.
    """
    sigma = sigma_m / CELL
    ga = ndimage.gaussian_filter(
        h_all, (sigma, sigma, 0), mode="constant", truncate=3.0
    )
    gf = ndimage.gaussian_filter(
        h_for, (sigma, sigma, 0), mode="constant", truncate=3.0
    )
    # the filter is normalised, so ga is a per-cell average; the window total
    # is ga times the kernel's cell count, 2 pi sigma^2
    readable = ga * 2 * math.pi * sigma**2 >= TREELINE_MIN_GROUND
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(readable, gf / ga, np.nan)
    # a light [1 2 1] smoothing along elevation so one thin band cannot decide
    padded = np.pad(frac, ((0, 0), (0, 0), (1, 1)), mode="edge")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frac = np.nanmean(
            np.stack(
                [
                    padded[..., :-2],
                    padded[..., 1:-1],
                    padded[..., 1:-1],
                    padded[..., 2:],
                ]
            ),
            axis=0,
        )
    frac = np.where(readable, frac, np.nan)
    nb = frac.shape[-1]
    centres = (np.arange(nb) + 0.5) * TREELINE_BAND
    ge = np.nan_to_num(frac, nan=-1.0) >= threshold
    has = ge.any(axis=-1)
    top = nb - 1 - np.argmax(ge[..., ::-1], axis=-1)  # highest band at/above threshold
    idx = np.arange(nb)[None, None, :]
    above = readable & (idx > top[..., None])
    has_above = above.any(axis=-1)
    nxt = np.argmax(above, axis=-1)  # first readable band above it (below threshold)
    f_top = np.take_along_axis(frac, top[..., None], axis=-1)[..., 0]
    f_nxt = np.take_along_axis(frac, nxt[..., None], axis=-1)[..., 0]
    z_top, z_nxt = centres[top], centres[nxt]
    with np.errstate(invalid="ignore", divide="ignore"):
        z = z_top + (f_top - threshold) / (f_top - f_nxt) * (z_nxt - z_top)
    return np.where(has & has_above, z, np.nan).astype(np.float32)


def treeline_surface(
    dem: np.ndarray,
    forest: np.ndarray,
    grid: Grid,
    grid1k: Grid,
    threshold: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The elevation where forest stops covering ``threshold`` of the ground.

    Read in a 10 km Gaussian window; where its ground never reaches the line,
    the 25 km and then the 50 km window take over, then nearest fill, then a
    2 km smoothing.

    Returns the finished 1 km surface and diagnostics: the unfilled 10 km
    estimate and which window supplied each cell (1, 2, 3; 4 = filled).
    """
    h_all, h_for = forest_histograms(dem, forest, grid, grid1k)
    surface = np.full(grid1k.shape, np.nan, np.float32)
    source = np.full(grid1k.shape, 4, np.uint8)
    diagnostics: dict[str, np.ndarray] = {}
    for k, sigma_m in enumerate(TREELINE_SIGMAS, start=1):
        z = forest_fraction_crossing(h_all, h_for, sigma_m, threshold)
        take = np.isnan(surface) & np.isfinite(z)
        surface[take] = z[take]
        source[take] = k
        if k == 1:
            diagnostics["treeline_local_10km"] = z
        logger.info(
            f"treeline: {np.isfinite(z).sum():,} cells with a crossing at "
            f"{sigma_m / 1000:.0f} km ({take.sum():,} new)"
        )
    del h_all, h_for
    diagnostics["treeline_source"] = source
    surface = ndimage.gaussian_filter(
        nearest_fill(surface.astype(np.float64)), SURFACE_SMOOTH_CELLS
    )
    return surface.astype(np.float32), diagnostics


# --- Stage 2: snow elevation surfaces ------------------------------------
def snow_sufficient_statistics(
    dem: np.ndarray,
    scd: np.ndarray,
    forest: np.ndarray,
    water: np.ndarray,
    grid: Grid,
    grid1k: Grid,
) -> dict[str, np.ndarray]:
    """Per 1 km cell: the sums a local-linear fit of logit(SCD) on z needs.

    Sample = treeless, non-water pixels with valid elevation and a seasonal
    SCD (0 <= SCD < 365; 365 is the 'snow, ice or water all year' sentinel and
    carries no gradient information).
    """
    f = CELL // RES
    ch, cw = grid1k.shape
    keys = ("n", "z", "zz", "y", "zy", "yy", "nall", "zall")
    S = {k: np.zeros((ch, cw), np.float64) for k in keys}
    nb = TREELINE_TOP // TREELINE_BAND
    S["band_n"] = np.zeros((ch, cw, nb), np.float32)
    S["band_s"] = np.zeros((ch, cw, nb), np.float32)
    S["band_ss"] = np.zeros((ch, cw, nb), np.float32)

    for i in tqdm(range(ch), desc="snow profile sums", leave=False):
        rows = slice(i * f, min((i + 1) * f, grid.height))
        z = dem[rows].astype(np.float64)
        s = scd[rows].astype(np.float64)
        ok = (
            np.isfinite(z)
            & np.isfinite(s)
            & (s >= 0)
            & (s < 365)
            & ~forest[rows]
            & ~water[rows]
        )
        y = logit(np.clip(s, 0.5, 364.5) / 365.0)

        def blocks(a: np.ndarray) -> np.ndarray:
            a = np.pad(a, ((0, f - a.shape[0]), (0, cw * f - a.shape[1])))
            return a.reshape(f, cw, f).sum(axis=(0, 2))

        w = ok.astype(np.float64)
        zw, yw = np.where(ok, z, 0.0), np.where(ok, y, 0.0)
        S["n"][i] = blocks(w)
        S["z"][i] = blocks(zw)
        S["zz"][i] = blocks(zw * zw)
        S["y"][i] = blocks(yw)
        S["zy"][i] = blocks(zw * yw)
        S["yy"][i] = blocks(yw * yw)
        zok = np.isfinite(z)
        S["nall"][i] = blocks(zok.astype(np.float64))
        S["zall"][i] = blocks(np.where(zok, z, 0.0))
        # the same sample binned by elevation, for the nonparametric profile
        band = np.clip((np.nan_to_num(z) // TREELINE_BAND).astype(np.int64), 0, nb - 1)
        cell = (np.arange(z.shape[1]) // f)[None, :].repeat(z.shape[0], 0)
        key = (cell * nb + band)[ok]
        sv = s[ok]
        S["band_n"][i] = np.bincount(key, minlength=cw * nb).reshape(cw, nb)
        S["band_s"][i] = np.bincount(key, weights=sv, minlength=cw * nb).reshape(cw, nb)
        S["band_ss"][i] = np.bincount(key, weights=sv * sv, minlength=cw * nb).reshape(
            cw, nb
        )
    return S


def gaussian_sum(a: np.ndarray, sigma_cells: float) -> np.ndarray:
    return ndimage.gaussian_filter(
        a, sigma_cells, mode="constant", cval=0.0, truncate=3.0
    )


def window_moments(
    S: dict[str, np.ndarray],
    sigma_m: float,
    px_per_cell: float,
    prior_slope: float | np.ndarray | None = None,
    stiffness: float = 0.0,
) -> dict[str, np.ndarray]:
    """Gaussian-weighted local-linear regression of y on z from cell sums.

    With a ``prior_slope`` and a ``stiffness`` (an elevation variance, m²) the
    slope is the ridge estimate (cov + stiffness * prior) / (var_z + stiffness).
    ``slope_weight`` is the share the data got, var_z / (var_z + stiffness).
    """
    sigma = sigma_m / CELL
    n = gaussian_sum(S["n"], sigma)
    with np.errstate(all="ignore"):
        zbar, ybar = gaussian_sum(S["z"], sigma) / n, gaussian_sum(S["y"], sigma) / n
        var_z = np.maximum(gaussian_sum(S["zz"], sigma) / n - zbar**2, 0.0)
        var_y = np.maximum(gaussian_sum(S["yy"], sigma) / n - ybar**2, 0.0)
        cov = gaussian_sum(S["zy"], sigma) / n - zbar * ybar
        if prior_slope is None or stiffness <= 0:
            a = cov / var_z
            slope_weight = np.ones_like(var_z)
        else:
            a = (cov + stiffness * prior_slope) / (var_z + stiffness)
            slope_weight = var_z / (var_z + stiffness)
        resid_var = np.maximum(var_y - 2 * a * cov + a**2 * var_z, 0.0)
        fraction = n / px_per_cell
        n_eff = fraction * 2 * math.pi * sigma**2
    return dict(
        zbar=zbar,
        ybar=ybar,
        a=a,
        var_z=var_z,
        std_z=np.sqrt(var_z),
        resid_var=resid_var,
        fraction=fraction,
        n_eff=n_eff,
        slope_weight=slope_weight,
    )


def pooled_slope(m: dict[str, np.ndarray]) -> float:
    """The national rule: the slope pooled over all windows, weighting each by
    its sample and its elevation spread (a within-window estimator)."""
    ok = (m["fraction"] >= SNOW_MIN_FRACTION) & np.isfinite(m["a"])
    w = m["fraction"][ok] * m["var_z"][ok]
    return float(np.sum(w * m["a"][ok]) / np.sum(w))


def hierarchical_moments(
    S: dict[str, np.ndarray], px_per_cell: float, stiffness: float
) -> tuple[dict[float, dict[str, np.ndarray]], float]:
    """Window moments at every scale in SNOW_SIGMAS, each slope shrunk toward
    the next coarser one and the coarsest toward the pooled national rule."""
    coarsest = max(SNOW_SIGMAS)
    a_nat = pooled_slope(window_moments(S, coarsest, px_per_cell))
    prior: float | np.ndarray = a_nat
    moments: dict[float, dict[str, np.ndarray]] = {}
    for sigma_m in sorted(SNOW_SIGMAS, reverse=True):
        moments[sigma_m] = window_moments(S, sigma_m, px_per_cell, prior, stiffness)
        prior = moments[sigma_m]["a"]
    return moments, a_nat


def band_profile(
    S: dict[str, np.ndarray], sigma_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """E[SCD | z] read directly per elevation band in a Gaussian window.

    Returns (mean, se, readable) of shape (rows, cols, bands): the weighted
    mean snow duration of the sample in each 25 m band, its standard error
    (sample spread over the window's cell-equivalents in the band) and
    whether the band holds at least SNOW_MIN_BAND_PX of sample. A 1-2-1
    smoothing along elevation keeps one thin band from deciding.
    """
    sigma = sigma_m / CELL
    cells = 2 * math.pi * sigma**2
    gn = ndimage.gaussian_filter(
        S["band_n"], (sigma, sigma, 0), mode="constant", truncate=3.0
    )
    gs = ndimage.gaussian_filter(
        S["band_s"], (sigma, sigma, 0), mode="constant", truncate=3.0
    )
    gss = ndimage.gaussian_filter(
        S["band_ss"], (sigma, sigma, 0), mode="constant", truncate=3.0
    )
    readable = gn * cells >= SNOW_MIN_BAND_PX
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(readable, gs / gn, np.nan)
        var = np.maximum(gss / gn - (gs / gn) ** 2, 0.0)
        n_eff = gn * cells / (CELL // RES) ** 2  # full-cell equivalents in the band
        se = np.where(readable, np.sqrt(var / np.maximum(n_eff, 0.25)), np.nan)
    padded = np.pad(mean, ((0, 0), (0, 0), (1, 1)), mode="edge")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean = np.nanmean(
            np.stack(
                [
                    padded[..., :-2],
                    padded[..., 1:-1],
                    padded[..., 1:-1],
                    padded[..., 2:],
                ]
            ),
            axis=0,
        )
    mean = np.where(readable, mean, np.nan)
    return mean, se, readable


def band_crossing(
    mean: np.ndarray, se: np.ndarray, readable: np.ndarray, threshold: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Lowest elevation where the band profile reaches ``threshold`` (per
    node), interpolated between the last readable band below it and the
    first at or above it; NaN where the readable bands do not bracket it.
    The error is the bands' standard error divided by the local slope."""
    nb = mean.shape[-1]
    centres = (np.arange(nb) + 0.5) * TREELINE_BAND
    thr = np.asarray(threshold, dtype=np.float64)[..., None]
    ge = readable & (np.nan_to_num(mean, nan=-np.inf) >= thr)
    has = ge.any(axis=-1)
    up = np.argmax(ge, axis=-1)  # lowest band at/above the threshold
    idx = np.arange(nb)[None, None, :]
    below = readable & (idx < up[..., None]) & ~ge
    has_below = below.any(axis=-1)
    lo = nb - 1 - np.argmax(below[..., ::-1], axis=-1)  # highest readable band below
    m_up = np.take_along_axis(mean, up[..., None], axis=-1)[..., 0]
    m_lo = np.take_along_axis(mean, lo[..., None], axis=-1)[..., 0]
    s_up = np.take_along_axis(se, up[..., None], axis=-1)[..., 0]
    s_lo = np.take_along_axis(se, lo[..., None], axis=-1)[..., 0]
    z_up, z_lo = centres[up], centres[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = (m_up - m_lo) / (z_up - z_lo)  # days per metre
        z = z_lo + (thr[..., 0] - m_lo) / (m_up - m_lo) * (z_up - z_lo)
        se_z = np.sqrt((s_up**2 + s_lo**2) / 2) / slope
    ok = has & has_below & (slope > 0)
    return (
        np.where(ok, z, np.nan).astype(np.float32),
        np.where(ok, se_z, np.nan).astype(np.float32),
    )


def band_value_at(mean: np.ndarray, readable: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The band profile read at elevation ``z`` per node (linear between band
    centres), NaN where the bands around ``z`` are not readable."""
    nb = mean.shape[-1]
    pos = np.clip(z / TREELINE_BAND - 0.5, 0, nb - 1.001)
    i0 = np.floor(np.nan_to_num(pos)).astype(int)
    frac = np.nan_to_num(pos) - i0
    m0 = np.take_along_axis(mean, i0[..., None], axis=-1)[..., 0]
    m1 = np.take_along_axis(mean, (i0 + 1)[..., None], axis=-1)[..., 0]
    r0 = np.take_along_axis(readable, i0[..., None], axis=-1)[..., 0]
    r1 = np.take_along_axis(readable, (i0 + 1)[..., None], axis=-1)[..., 0]
    out = (1 - frac) * m0 + frac * m1
    return np.where(r0 & r1 & np.isfinite(z), out, np.nan)


def fit_snow_profile(
    thresholds: dict[str, np.ndarray], m: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Invert a fitted logit(SCD)-on-elevation profile at the thresholds.

    Returns, per threshold name, the inverted elevation ``z_<name>``, its
    standard error ``se_<name>``, the slope in days per 100 m at the threshold
    ``slope_<name>`` and the extrapolation distance ``extrap_<name>`` (m
    outside the window's sampled elevation range, taken as mean +- 2 sd of
    the weighted sample, above or below; negative means the crossing lies
    inside sampled ground).
    """
    zbar, ybar, a, var_z = m["zbar"], m["ybar"], m["a"], m["var_z"]
    resid_var, fraction, n_eff = m["resid_var"], m["fraction"], m["n_eff"]
    out: dict[str, np.ndarray] = {
        "fraction": fraction.astype(np.float32),
        "std_z": m["std_z"].astype(np.float32),
        "slope_weight": m["slope_weight"].astype(np.float32),
    }
    for name, days in thresholds.items():
        p = np.asarray(days, dtype=np.float64) / 365.0
        y_t = logit(p)
        with np.errstate(all="ignore"):
            z_t = zbar + (y_t - ybar) / a
            slope_days = 365.0 * p * (1 - p) * a * 100.0  # days per 100 m
            se_y = np.sqrt(
                resid_var
                * (1 / n_eff + (z_t - zbar) ** 2 / (n_eff * np.maximum(var_z, 1.0)))
            )
            se_z = se_y / a
            ok = (
                (fraction >= SNOW_MIN_FRACTION)
                & (slope_days >= SNOW_MIN_SLOPE)
                & np.isfinite(z_t)
            )
        z_t = np.where(ok, np.clip(z_t, -1000, 4000), np.nan)
        out[f"z_{name}"] = z_t.astype(np.float32)
        out[f"se_{name}"] = np.where(ok, se_z, np.nan).astype(np.float32)
        out[f"slope_{name}"] = np.where(ok, slope_days, np.nan).astype(np.float32)
        # metres outside the sampled elevation range (mean +- 2 sd of the
        # weighted sample), above or below; negative: inside sampled ground
        spread = 2 * np.sqrt(var_z)
        extrap = np.maximum(z_t - (zbar + spread), (zbar - spread) - z_t)
        out[f"extrap_{name}"] = np.where(ok, extrap, np.nan).astype(np.float32)
    return out


def snow_surfaces(
    thresholds: dict[str, np.ndarray],
    moments: dict[float, dict[str, np.ndarray]],
    profiles: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Cross each window's band profile, fall back to its logit fit where the
    bands do not reach the threshold, blend the windows by precision, fill,
    smooth.

    Every window's crossing is combined from fine to coarse with a soft gate
    w = tau^2 / (tau^2 + se^2), tau = SNOW_SE_TOLERANCE.

    Returns (surfaces, diagnostics): ``surfaces[name]`` is the finished 1 km
    elevation field; the diagnostics carry the blended crossing and its
    error, the dominant window's slope and extrapolation, ``weight_<name>``
    (share of the finest window) and ``source_<name>`` (1..n dominant
    window, n+1 filled).
    """
    fits = [fit_snow_profile(thresholds, moments[sig]) for sig in SNOW_SIGMAS]
    for fit, sig in zip(fits, SNOW_SIGMAS):
        # the nonparametric crossing replaces the logit one wherever the
        # sampled bands bracket the threshold; the logit fit only extrapolates
        mean, se_b, readable = profiles[sig]
        for name, thr in thresholds.items():
            zb, seb = band_crossing(mean, se_b, readable, thr)
            direct = np.isfinite(zb) & np.isfinite(seb)
            fit[f"direct_{name}"] = direct.astype(np.float32)
            fit[f"z_{name}"] = np.where(direct, zb, fit[f"z_{name}"])
            fit[f"se_{name}"] = np.where(direct, seb, fit[f"se_{name}"])
            fit[f"extrap_{name}"] = np.where(direct, -1.0, fit[f"extrap_{name}"])
        del mean, se_b, readable
    diagnostics: dict[str, np.ndarray] = {
        "fraction": fits[0]["fraction"],
        "std_z": fits[0]["std_z"],
        "slope_weight": fits[0]["slope_weight"],
    }
    surfaces: dict[str, np.ndarray] = {}
    tau2 = SNOW_SE_TOLERANCE**2
    for name in thresholds:
        z = np.full(fits[0][f"z_{name}"].shape, np.nan, np.float64)
        var = np.zeros_like(z)
        remaining = np.ones_like(z)  # weight not yet assigned to a finer window
        shares = []
        for fit in fits:
            zk, sek = (
                fit[f"z_{name}"].astype(np.float64),
                fit[f"se_{name}"].astype(np.float64),
            )
            valid = np.isfinite(zk) & np.isfinite(sek)
            with np.errstate(invalid="ignore"):
                gate = np.where(valid, tau2 / (tau2 + sek**2), 0.0)
            w = remaining * gate
            z = np.where(valid, np.nan_to_num(z) + w * zk, z)
            var = var + w * np.nan_to_num(sek) ** 2
            remaining = remaining - w
            shares.append(w)
        used = 1.0 - remaining
        with np.errstate(invalid="ignore", divide="ignore"):
            blended = np.where(used > 1e-6, z / used, np.nan)
            se = np.where(used > 1e-6, np.sqrt(var / used), np.nan)
        stack = np.stack(shares)
        dominant = np.argmax(stack, axis=0)
        source = np.where(used > 1e-6, dominant + 1, len(fits) + 1).astype(np.uint8)
        diagnostics[f"z_{name}"] = blended.astype(np.float32)
        diagnostics[f"se_{name}"] = se.astype(np.float32)
        diagnostics[f"weight_{name}"] = np.where(
            used > 1e-6, shares[0] / used, np.nan
        ).astype(np.float32)
        for key in ("slope", "extrap", "direct"):
            arr = np.stack([f[f"{key}_{name}"] for f in fits])
            diagnostics[f"{key}_{name}"] = np.take_along_axis(
                arr, dominant[None], axis=0
            )[0]
        diagnostics[f"source_{name}"] = source
        counts = ", ".join(
            f"{(source == k + 1).sum():,} led by {sig / 1000:.0f} km"
            for k, sig in enumerate(SNOW_SIGMAS)
        )
        logger.info(
            f"snow {name}: {counts}, {(source == len(fits) + 1).sum():,} filled"
        )
        surf = ndimage.gaussian_filter(nearest_fill(blended), SURFACE_SMOOTH_CELLS)
        surfaces[name] = surf.astype(np.float32)
    return surfaces, diagnostics


def temperature_thresholds(
    S: dict[str, np.ndarray],
    t1k: np.ndarray,
    isotherms: dict[str, float],
    smooth_m: float,
    moments: dict[float, dict[str, np.ndarray]],
    profiles: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]],
    stiffness: float,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Snow-day thresholds read off the snow profile at the forest isotherms.

    At every 1 km node the summer temperature is regressed on the 1 km mean
    elevation (Gaussian window, 25 km, lapse shrunk toward the national lapse)
    and inverted at each isotherm; the snow profile is then read at that
    elevation: the band profile of the finest window whose bands are readable
    there, else the finest valid logit fit. The resulting snow-day field is
    smoothed by normalised convolution over ``smooth_m``.

    Returns (thresholds, diagnostics): per name a 1 km snow-day field, and
    ``z_isotherm_<name>`` / ``scd_threshold_<name>`` for inspection.
    """
    with np.errstate(all="ignore"):
        z1 = S["zall"] / S["nall"]
    ok_t = np.isfinite(t1k) & np.isfinite(z1)
    T = {
        "n": ok_t.astype(np.float64),
        "z": np.where(ok_t, z1, 0.0),
        "zz": np.where(ok_t, z1 * z1, 0.0),
        "y": np.where(ok_t, t1k, 0.0),
        "zy": np.where(ok_t, z1 * t1k, 0.0),
        "yy": np.where(ok_t, t1k * t1k, 0.0),
    }
    lapse_nat = pooled_slope(window_moments(T, TEMP_SIGMA, 1.0))
    mt = window_moments(T, TEMP_SIGMA, 1.0, lapse_nat, stiffness)
    lapse_ok = (mt["fraction"] >= SNOW_MIN_FRACTION) & (mt["a"] < 0)
    logger.info(
        f"temperature profile: national lapse {-lapse_nat * 100:.2f} °C/100 m, "
        f"median local lapse {np.nanmedian(-mt['a'][lapse_ok]) * 100:.2f} °C/100 m "
        f"over {lapse_ok.sum():,} cells"
    )
    snow_fits = [moments[sig] for sig in SNOW_SIGMAS]
    snow_ok = [(m["fraction"] >= SNOW_MIN_FRACTION) & (m["a"] > 0) for m in snow_fits]
    sigma_smooth = smooth_m / CELL
    thresholds: dict[str, np.ndarray] = {}
    diagnostics: dict[str, np.ndarray] = {}
    for name, t_iso in isotherms.items():
        with np.errstate(all="ignore"):
            z_iso = mt["zbar"] + (t_iso - mt["ybar"]) / mt["a"]
            z_iso = np.where(lapse_ok, z_iso, np.nan)
            days = np.full(z_iso.shape, np.nan)
            for sig in SNOW_SIGMAS:
                mean, _, readable = profiles[sig]
                v = band_value_at(mean, readable, z_iso)
                take = np.isnan(days) & np.isfinite(v)
                days[take] = v[take]
            for m, ok in zip(snow_fits, snow_ok):
                take = np.isnan(days) & ok & np.isfinite(z_iso)
                y_star = m["ybar"] + m["a"] * (z_iso - m["zbar"])
                days[take] = 365.0 * expit(y_star[take])
            days = np.clip(days, *THRESHOLD_RANGE)
            valid = np.isfinite(days)
            if valid.sum() < 10:
                raise ValueError(f"temperature calibration of '{name}': no valid nodes")
            smooth = gaussian_sum(np.where(valid, days, 0.0), sigma_smooth)
            weight = gaussian_sum(valid.astype(np.float64), sigma_smooth)
            field = np.where(weight > 1e-3, smooth / weight, np.nan)
        field = nearest_fill(field)
        logger.info(
            f"threshold {name} ({t_iso:.2f} °C): {np.nanmedian(days[valid]):.0f} snow days "
            f"(p5-p95 {np.nanpercentile(days[valid], 5):.0f}-{np.nanpercentile(days[valid], 95):.0f}) "
            f"over {valid.sum():,} nodes"
        )
        thresholds[name] = field.astype(np.float32)
        diagnostics[f"z_isotherm_{name}"] = z_iso.astype(np.float32)
        diagnostics[f"scd_threshold_{name}"] = field.astype(np.float32)
    diagnostics["lapse_weight"] = mt["slope_weight"].astype(np.float32)
    if "lower" in thresholds and "upper" in thresholds:
        thresholds["upper"] = np.maximum(thresholds["upper"], thresholds["lower"] + 5)
        diagnostics["scd_threshold_upper"] = thresholds["upper"]
    return thresholds, diagnostics


# --- Output ---------------------------------------------------------------
def build_overviews(
    raster_path: Path,
    resampling: str,
    predictor: int,
    levels: tuple[int, ...] = (2, 4, 8, 16, 32, 64),
) -> None:
    """ZSTD-compressed overview pyramid in place with gdaladdo ('nearest' for
    categorical rasters, 'average' for continuous; predictor 2 for integers,
    3 for floats). The file must be closed and should sit on local disk."""
    subprocess.run(
        [
            "gdaladdo",
            "-r",
            resampling,
            "--config",
            "COMPRESS_OVERVIEW",
            "ZSTD",
            "--config",
            "PREDICTOR_OVERVIEW",
            str(predictor),
            "--config",
            "GDAL_NUM_THREADS",
            "ALL_CPUS",
            str(raster_path),
            *(str(level) for level in levels),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def write_raster(
    path: Path,
    bands: list[np.ndarray],
    grid: Grid,
    dtype: str,
    nodata: float | int,
    descriptions: list[str] | None = None,
    colormap: dict[int, tuple[int, int, int, int]] | None = None,
    predictor: int | None = None,
) -> None:
    opts = dict(GTIFF_OPTS)
    if predictor is not None:
        opts["predictor"] = predictor
    with rasterio.open(
        path,
        "w",
        height=grid.height,
        width=grid.width,
        count=len(bands),
        dtype=dtype,
        crs=CRS,
        transform=grid.transform,
        nodata=nodata,
        **opts,
    ) as dst:
        for i, band in enumerate(bands, start=1):
            dst.write(band.astype(dtype), i)
            if descriptions:
                dst.set_band_description(i, descriptions[i - 1])
        if colormap:
            dst.write_colormap(1, colormap)


def water_fraction(water: Path, grid: Grid, rows_per_block: int = 512) -> np.ndarray:
    """Share of each working-grid pixel covered by water, 0 where there is none.

    Accepts the national FKB-Vann 10 m class raster (0 not water, 1 Elv,
    2 Innsjo, 3 Havflate, 4 Kanal, 5 SnoIsbre) or any polygon layer, which is
    rasterised at 10 m on the fly. Built one band of ``rows_per_block``
    working rows at a time.
    """
    sub = RES // WATER_RES
    out = np.zeros(grid.shape, np.float32)
    is_raster = water.suffix.lower() in (".tif", ".tiff", ".vrt")
    src = rasterio.open(water) if is_raster else None
    gdf = None
    if not is_raster:
        gdf = gpd.read_file(water, bbox=grid.bounds).to_crs(CRS)
        if gdf.empty:
            return out
    try:
        for r0 in tqdm(
            range(0, grid.height, rows_per_block), desc="water fraction", leave=False
        ):
            r1 = min(r0 + rows_per_block, grid.height)
            band = Grid(grid.transform * Affine.translation(0, r0), grid.width, r1 - r0)
            fine = Grid(
                band.transform * Affine.scale(1 / sub),
                band.width * sub,
                band.height * sub,
            )
            if is_raster:
                with WarpedVRT(
                    src,
                    crs=CRS,
                    transform=fine.transform,
                    width=fine.width,
                    height=fine.height,
                    resampling=Resampling.nearest,
                ) as vrt:
                    wet = np.isin(vrt.read(1), WATER_CLASSES)
            else:
                wet = features.rasterize(
                    ((geom, 1) for geom in gdf.geometry),
                    out_shape=fine.shape,
                    transform=fine.transform,
                    fill=0,
                    dtype="uint8",
                ).astype(bool)
            out[r0:r1] = wet.reshape(band.height, sub, band.width, sub).mean(
                axis=(1, 3)
            )
    finally:
        if src is not None:
            src.close()
    return out


def forest_fraction(
    sr16: Path, grid: Grid, min_height: float, rows_per_block: int = 512
) -> np.ndarray:
    """Share of each working-grid pixel with SR16 mean tree height >= ``min_height``.

    Reads NIBIO's SR16 raster directly (``SRRMHOYDE.tif``: 16 m, decimetres,
    band 1 = estimate, bands 2-3 = its confidence bounds; nodata where there
    is no forest and outside the mapped area). The height is thresholded at
    ``FOREST_RES`` and then averaged, so the fraction is the share of ground
    that carries forest of that height, not the height of the ground's mean.
    """
    sub = RES // FOREST_RES
    threshold_dm = int(round(min_height * 10))
    out = np.zeros(grid.shape, np.float32)
    with rasterio.open(sr16) as src:
        nodata = src.nodata
        for r0 in tqdm(
            range(0, grid.height, rows_per_block), desc="forest fraction", leave=False
        ):
            r1 = min(r0 + rows_per_block, grid.height)
            band = Grid(grid.transform * Affine.translation(0, r0), grid.width, r1 - r0)
            fine = Grid(
                band.transform * Affine.scale(1 / sub),
                band.width * sub,
                band.height * sub,
            )
            with WarpedVRT(
                src,
                crs=CRS,
                transform=fine.transform,
                width=fine.width,
                height=fine.height,
                resampling=Resampling.nearest,
            ) as vrt:
                h = vrt.read(1)
            forest = (
                (h >= threshold_dm)
                if nodata is None
                else (h != nodata) & (h >= threshold_dm)
            )
            out[r0:r1] = forest.reshape(band.height, sub, band.width, sub).mean(
                axis=(1, 3)
            )
    return out


def outline_mask(outline: Path, grid: Grid) -> np.ndarray:
    """True inside mainland Norway, on the working grid."""
    gdf = gpd.read_file(outline, bbox=grid.bounds).to_crs(CRS)
    if gdf.empty:
        return np.zeros(grid.shape, bool)
    return features.rasterize(
        ((geom, 1) for geom in gdf.geometry),
        out_shape=grid.shape,
        transform=grid.transform,
        fill=0,
        dtype="uint8",
        all_touched=True,
    ).astype(bool)


# --- Stage 6: smoothing ----------------------------------------------------
CLASSES = (LAVLAND, OVERGANG, FJELL)  # ordinal order: the zone sits between
CROSS = ndimage.generate_binary_structure(2, 1)  # 4-connectivity


def class_weights(mask: np.ndarray, sigma_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian-weighted share of each class around every pixel, and the
    weight of valid ground; nodata weighs nothing."""
    weights = np.empty((len(CLASSES),) + mask.shape, np.float32)
    for i, c in enumerate(CLASSES):
        weights[i] = ndimage.gaussian_filter(
            (mask == c).astype(np.float32), sigma_px, mode="constant", truncate=3.0
        )
    valid = ndimage.gaussian_filter(
        (mask != NODATA_MASK).astype(np.float32),
        sigma_px,
        mode="constant",
        truncate=3.0,
    )
    return weights, valid


def ordinal_median(mask: np.ndarray, sigma_px: float) -> np.ndarray:
    """Each pixel becomes the class at the middle of its weighted
    neighbourhood: lavland if lavland holds more than half the valid weight,
    fjell likewise, else overgangssone. Unlike a plurality vote this never
    removes a zone band between lavland and fjell unless one side truly
    dominates."""
    if sigma_px <= 0:
        return mask.copy()
    weights, valid = class_weights(mask, sigma_px)
    cum = np.cumsum(weights, axis=0)
    idx = (cum <= valid / 2).sum(axis=0)  # first class past half
    idx = np.minimum(idx, len(CLASSES) - 1)
    out = np.asarray(CLASSES, np.uint8)[idx]
    out[mask == NODATA_MASK] = NODATA_MASK
    return out


def absorb_small(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Absorb patches smaller than min_px into the majority class of their
    outer ring (ties go to the ordinally nearer class). Never a patch that
    touches nodata or the array edge: a small island is lavland surrounded
    by sea, not by fjell. Targets are decided on the mask as it was, then
    applied at once."""
    if min_px <= 1:
        return mask
    out = mask.copy()
    near_nodata = ndimage.binary_dilation(out == NODATA_MASK, CROSS)
    changes = []
    for ci, c in enumerate(CLASSES):
        lab, n = ndimage.label(out == c, CROSS)
        if n == 0:
            continue
        sizes = np.bincount(lab.ravel())
        keep = np.unique(
            np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1], lab[near_nodata]])
        )
        small = np.flatnonzero(sizes < min_px)
        small = np.setdiff1d(small[small > 0], keep)
        if not small.size:
            continue
        objs = ndimage.find_objects(lab)
        for i in small:
            sl = objs[i - 1]
            sl = (
                slice(max(sl[0].start - 1, 0), sl[0].stop + 1),
                slice(max(sl[1].start - 1, 0), sl[1].stop + 1),
            )
            patch = lab[sl] == i
            ring = ndimage.binary_dilation(patch, CROSS) & ~patch
            vals = out[sl][ring]
            vals = vals[vals != NODATA_MASK]
            if not vals.size:
                continue
            cnt = np.array([(vals == t).sum() for t in CLASSES])
            best = [int(j) for j in np.flatnonzero(cnt == cnt.max())]
            target = CLASSES[min(best, key=lambda j: abs(j - ci))]
            changes.append((sl, patch, target))
    for sl, patch, target in changes:
        out[sl][patch] = target
    return out


def smooth_mask(mask: np.ndarray, sigma_px: float, min_px: int) -> np.ndarray:
    """Stage 6 over the whole array in blocks with a halo, so the peak memory
    of the per-class weight stack stays a few GB whatever the extent. A
    patch cut by a block edge is kept (the edge rule of absorb_small), which
    only ever errs on the side of leaving the raw class in place."""
    out = mask.copy()
    H, W = mask.shape
    for r0 in range(0, H, SMOOTH_CORE):
        for c0 in range(0, W, SMOOTH_CORE):
            r1, c1 = min(r0 + SMOOTH_CORE, H), min(c0 + SMOOTH_CORE, W)
            rh0, ch0 = max(r0 - SMOOTH_HALO, 0), max(c0 - SMOOTH_HALO, 0)
            rh1, ch1 = min(r1 + SMOOTH_HALO, H), min(c1 + SMOOTH_HALO, W)
            block = mask[rh0:rh1, ch0:ch1]
            if (block == NODATA_MASK).all():
                continue
            block = absorb_small(ordinal_median(block, sigma_px), min_px)
            out[r0:r1, c0:c1] = block[r0 - rh0 : r1 - rh0, c0 - ch0 : c1 - ch0]
    return out


def patch_stats(mask: np.ndarray) -> dict[str, float]:
    """Patch count per class and the share of class boundaries where lavland
    touches fjell directly (4-adjacent pairs), to see what smoothing did."""
    stats: dict[str, float] = {}
    for c, name in zip(CLASSES, ("lavland", "overgangssone", "fjell")):
        _, n = ndimage.label(mask == c, CROSS)
        stats[f"patches_{name}"] = n
    a, b = mask[:, :-1], mask[:, 1:]
    c_, d = mask[:-1, :], mask[1:, :]
    ok_h = (a != NODATA_MASK) & (b != NODATA_MASK) & (a != b)
    ok_v = (c_ != NODATA_MASK) & (d != NODATA_MASK) & (c_ != d)
    direct = (ok_h & (np.minimum(a, b) == LAVLAND) & (np.maximum(a, b) == FJELL)).sum()
    direct += (
        ok_v & (np.minimum(c_, d) == LAVLAND) & (np.maximum(c_, d) == FJELL)
    ).sum()
    edges = ok_h.sum() + ok_v.sum()
    stats["direct_contact_share"] = float(direct / edges) if edges else 0.0
    return stats


# --- Main -----------------------------------------------------------------
@click.command(help=__doc__, context_settings={"max_content_width": 100})
@click.option(
    "--dtm",
    type=click.Path(exists=True, path_type=Path),
    required=True,
)
@click.option(
    "--scd",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="20 m median snow cover duration (days)",
)
@click.option(
    "--forest",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="SR16 mean tree height raster, dm (NIBIO SRRMHOYDE.tif)",
)
@click.option(
    "--forest-min-height",
    type=float,
    default=2.5,
    show_default=True,
    help="mean tree height (m) from which an SR16 pixel counts as forest",
)
@click.option(
    "--outline",
    type=click.Path(exists=True, path_type=Path),
    required=True,
)
@click.option(
    "--out-dir",
    type=click.Path(path_type=Path),
    required=True,
)
@click.option(
    "--tag",
    default=date.today().strftime("%Y%m%d"),
    show_default=True,
    help="suffix of the output names",
)
@click.option(
    "--bbox",
    type=float,
    nargs=4,
    default=None,
    metavar="XMIN YMIN XMAX YMAX",
    help="EPSG:25833 extent to build instead of the whole country",
)
@click.option(
    "--treeline-forest-fraction",
    type=float,
    default=0.10,
    show_default=True,
    help="the treeline is where forest covers less than this share of the ground",
)
@click.option(
    "--treeline-offset",
    type=float,
    default=-100.0,
    show_default=True,
    help="m added to the treeline surface before it becomes the lavland ceiling",
)
@click.option(
    "--temperature",
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help="1 km median summer (JJA) temperature, °C",
)
@click.option(
    "--isotherm-lower",
    type=float,
    default=12.0,
    show_default=True,
    help="°C of the lavland ceiling (sets the lower snow threshold); 12.5 °C is "
    "where forest reaches full density, 12.0 °C shrinks the zone by ~90 m",
)
@click.option(
    "--isotherm-upper",
    type=float,
    default=9.75,
    show_default=True,
    help="°C where forest has collapsed (sets the upper snow threshold)",
)
@click.option(
    "--threshold-smoothing-km",
    type=float,
    default=100.0,
    show_default=True,
    help="Gaussian sigma of the calibrated threshold fields",
)
@click.option(
    "--water",
    type=click.Path(exists=True, path_type=Path),
    default=None,
    help="FKB-Vann 10 m class raster, or a polygon layer, dropped from the snow sample (required without --no-water)",
)
@click.option(
    "--no-water",
    is_flag=True,
    default=False,
    help="keep water pixels (filled copies of land in the repaired SCD) in the snow sample",
)
@click.option(
    "--slope-stiffness-m",
    type=float,
    default=100.0,
    show_default=True,
    help="elevation spread (m) at which local data and the prior lapse weigh equal; 0 disables",
)
@click.option(
    "--smooth-sigma-m",
    type=float,
    default=100.0,
    show_default=True,
    help="Gaussian sigma (m) of the ordinal-median smoothing of the mask; 0 disables",
)
@click.option(
    "--mmu-ha",
    type=float,
    default=2.5,
    show_default=True,
    help="patches smaller than this (ha) are absorbed into their surroundings; 0 disables",
)
@click.option(
    "--local-work-dir",
    type=click.Path(path_type=Path),
    default=Path(tempfile.gettempdir()) / "nin_fjell_lavland",
    show_default=True,
    help="local disk where rasters are built before the copy to --out-dir",
)
def main(
    dtm: Path,
    scd: Path,
    forest: Path,
    forest_min_height: float,
    outline: Path,
    out_dir: Path,
    tag: str,
    bbox: tuple[float, float, float, float] | None,
    treeline_forest_fraction: float,
    treeline_offset: float,
    temperature: Path,
    isotherm_lower: float,
    isotherm_upper: float,
    threshold_smoothing_km: float,
    water: Path | None,
    no_water: bool,
    slope_stiffness_m: float,
    smooth_sigma_m: float,
    mmu_ha: float,
    local_work_dir: Path,
) -> None:
    logger.remove()
    logger.add(
        lambda msg: tqdm.write(msg, end="", file=sys.stderr),
        level="INFO",
        format="<level>{level: <8}</level> | {message}",
        colorize=True,
    )
    if isotherm_upper >= isotherm_lower:
        raise click.BadParameter(
            "--isotherm-upper must be colder than --isotherm-lower"
        )
    if no_water:
        water = None
    elif water is None:
        raise click.UsageError("give --water or --no-water")
    stem = f"{STEM}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    local_work_dir.mkdir(parents=True, exist_ok=True)

    national = open_grid(dtm)
    if bbox is None:
        grid, out_win = national, Window(0, 0, national.width, national.height)
    else:
        xmin, ymin, xmax, ymax = bbox
        fit_win = national.window_of(
            (
                xmin - BBOX_BUFFER,
                ymin - BBOX_BUFFER,
                xmax + BBOX_BUFFER,
                ymax + BBOX_BUFFER,
            )
        )
        grid = national.sub(fit_win)
        out_win = grid.window_of((xmin, ymin, xmax, ymax))
    grid1k = grid.coarse(CELL // RES)
    logger.info(
        f"working grid {grid.width} x {grid.height} @ {RES} m, {grid1k.width} x {grid1k.height} @ {CELL} m"
    )

    logger.info("read DTM")
    dem = read_on_grid(dtm, grid, Resampling.nearest)
    logger.info(
        f"read SR16 forest (share of each 50 m cell with tree height >= {forest_min_height:g} m)"
    )
    is_forest = forest_fraction(forest, grid, forest_min_height) >= FOREST_FRACTION
    logger.info("read snow cover duration (mean of 20 m pixels per 50 m cell)")
    scd_arr = read_on_grid(scd, grid, Resampling.average)
    if water is None:
        is_water = np.zeros(grid.shape, bool)
        logger.warning("no water layer: lake and river ice will bias the snow profile")
    else:
        logger.info("read water (FKB-Vann) and drop it from the snow sample")
        is_water = water_fraction(water, grid) >= WATER_MIN_FRACTION
        logger.info(
            f"  water excludes {is_water.mean() * 100:.1f} % of the working grid "
            f"at >= {WATER_MIN_FRACTION:.0%} cover"
        )

    logger.info("stage 1: treeline surface")
    treeline_1k, treeline_diag = treeline_surface(
        dem, is_forest, grid, grid1k, treeline_forest_fraction
    )

    logger.info("stage 2: snow elevation surfaces (E[SCD | z] inverted)")
    S = snow_sufficient_statistics(dem, scd_arr, is_forest, is_water, grid, grid1k)
    del scd_arr, is_water
    moments, a_nat = hierarchical_moments(S, (CELL // RES) ** 2, slope_stiffness_m**2)
    profiles = {sig: band_profile(S, sig) for sig in SNOW_SIGMAS}
    del S["band_n"], S["band_s"], S["band_ss"]
    logger.info(
        f"snow profile: national slope {365 * 0.25 * a_nat * 100:.1f} d/100 m at 50 % "
        f"(the prior rule), stiffness {slope_stiffness_m:.0f} m"
    )

    logger.info("stage 3: snow-day thresholds from the forest isotherms")
    t1k = read_on_grid(temperature, grid1k, Resampling.bilinear)
    thresholds, threshold_diag = temperature_thresholds(
        S,
        t1k,
        {"lower": isotherm_lower, "upper": isotherm_upper},
        threshold_smoothing_km * 1000,
        moments,
        profiles,
        slope_stiffness_m**2,
    )
    del S

    logger.info("stage 4: snow surfaces")
    snow_1k, diagnostics = snow_surfaces(thresholds, moments, profiles)
    del profiles
    diagnostics.update(threshold_diag)
    diagnostics.update(treeline_diag)
    for name, days in thresholds.items():
        z = snow_1k[name]
        logger.info(
            f"snow {name} ({np.nanmedian(days):.0f} d): elevation {np.nanpercentile(z, 5):.0f} - "
            f"{np.nanpercentile(z, 95):.0f} m (p5-p95), median {np.nanmedian(z):.0f} m; "
            f"median se {np.nanmedian(diagnostics[f'se_{name}']):.0f} m, "
            f"median slope {np.nanmedian(diagnostics[f'slope_{name}']):.1f} d/100 m"
        )

    logger.info("stage 5: combine the surfaces and classify")
    lowered_1k = treeline_1k + treeline_offset
    ceiling_1k = np.maximum(lowered_1k, snow_1k["lower"])
    # the treeline raised by FLOOR_OFFSET_M, not the lowered one: the ground
    # from 100 m below to 100 m above the treeline is zone unless snow says fjell
    floor_1k = np.maximum(snow_1k["upper"], treeline_1k + FLOOR_OFFSET_M)
    both = np.isfinite(ceiling_1k) & np.isfinite(floor_1k)
    assert np.all(floor_1k[both] >= ceiling_1k[both]), "fjell floor below the ceiling"
    ceiling = resample_to(ceiling_1k, grid1k, grid)
    floor = resample_to(floor_1k, grid1k, grid)
    logger.info("clip to the Norway outline")
    inside = outline_mask(outline, grid)
    valid = np.isfinite(dem) & inside & np.isfinite(ceiling) & np.isfinite(floor)
    mask = np.full(grid.shape, NODATA_MASK, np.uint8)
    mask[valid] = OVERGANG
    mask[valid & (dem <= ceiling)] = LAVLAND
    mask[valid & (dem > floor)] = FJELL
    # No per-pixel forest override: SR16 reports trees on bare high ground
    # (lidar over rough terrain). Forest acts only through the treeline surface.
    km2 = RES * RES / 1e6
    logger.info(
        f"  SR16 forest classed as overgangssone {(valid & is_forest & (mask == OVERGANG)).sum() * km2:,.0f} km2, "
        f"as fjell {(valid & is_forest & (mask == FJELL)).sum() * km2:,.0f} km2 "
        "(no per-pixel override)"
    )
    del ceiling, floor, dem, is_forest, inside, valid

    # crop to the requested extent
    r0, c0 = int(out_win.row_off), int(out_win.col_off)
    r1, c1 = r0 + int(out_win.height), c0 + int(out_win.width)
    out_grid = grid.sub(out_win)
    mask = mask[r0:r1, c0:c1]
    class_names = ((LAVLAND, "lavland"), (OVERGANG, "overgangssone"), (FJELL, "fjell"))
    for cls, name in class_names:
        logger.info(f"  {name:14s}{(mask == cls).sum() * km2:>12,.0f} km2")

    logger.info(f"stage 6: smoothing (sigma {smooth_sigma_m:.0f} m, MMU {mmu_ha:g} ha)")
    min_px = int(round(mmu_ha * 1e4 / (RES * RES)))
    smoothed = smooth_mask(mask, smooth_sigma_m / RES, min_px)
    before, after = patch_stats(mask), patch_stats(smoothed)
    changed = (mask != smoothed).sum()
    logger.info(
        f"  changed {changed * km2:,.0f} km2 ({changed / max((mask != NODATA_MASK).sum(), 1):.2%} of land)"
    )
    for cls, name in class_names:
        delta = int((smoothed == cls).sum()) - int((mask == cls).sum())
        logger.info(
            f"  {name:14s}{(smoothed == cls).sum() * km2:>12,.0f} km2 ({delta * km2:+,.0f}), "
            f"patches {before[f'patches_{name}']:,.0f} -> {after[f'patches_{name}']:,.0f}"
        )
    logger.info(
        f"  direct lavland/fjell contacts {before['direct_contact_share']:.2%} -> "
        f"{after['direct_contact_share']:.2%} of class boundaries"
    )
    assert np.array_equal(mask == NODATA_MASK, smoothed == NODATA_MASK)

    logger.info("write outputs")
    outputs: list[tuple[Path, str, int]] = []
    for arr, suffix in ((mask, ""), (smoothed, "_smooth")):
        mask_p = local_work_dir / f"fjell_lavland_50m_{stem}{suffix}.tif"
        write_raster(
            mask_p,
            [arr],
            out_grid,
            "uint8",
            NODATA_MASK,
            ["class"],
            COLORMAP,
            predictor=2,
        )
        outputs.append((mask_p, "nearest", 2))
        mask_p.with_suffix(".qml").write_text(QML)
    del smoothed

    grid100 = Grid(
        out_grid.transform * Affine.scale(2),
        math.ceil(out_grid.width / 2),
        math.ceil(out_grid.height / 2),
    )
    surface_fields = {
        "treeline": treeline_1k,
        "treeline_lowered": lowered_1k,
        "snow_lower": snow_1k["lower"],
        "snow_upper": snow_1k["upper"],
        "lavland_ceiling": ceiling_1k,
        "fjell_floor": floor_1k,
    }
    surf_p = local_work_dir / f"surfaces_100m_{stem}.tif"
    inside100 = outline_mask(outline, grid100)  # the surfaces are filled everywhere
    bands = [
        np.where(inside100, resample_to(a, grid1k, grid100), np.nan)
        for a in surface_fields.values()
    ]
    bands = [np.nan_to_num(b, nan=NODATA_FLOAT) for b in bands]
    write_raster(
        surf_p,
        bands,
        grid100,
        "float32",
        NODATA_FLOAT,
        list(surface_fields),
        predictor=3,
    )
    outputs.append((surf_p, "average", 3))

    diag_names = list(diagnostics)
    diag_p = local_work_dir / f"snow_profile_1km_{stem}.tif"
    f = CELL // RES
    win1k = Window(
        c0 // f, r0 // f, math.ceil(c1 / f) - c0 // f, math.ceil(r1 / f) - r0 // f
    )
    sl = (slice(r0 // f, math.ceil(r1 / f)), slice(c0 // f, math.ceil(c1 / f)))
    bands = [
        np.nan_to_num(diagnostics[k][sl].astype(np.float32), nan=NODATA_FLOAT)
        for k in diag_names
    ]
    write_raster(
        diag_p,
        bands,
        grid1k.sub(win1k),
        "float32",
        NODATA_FLOAT,
        diag_names,
        predictor=3,
    )
    outputs.append((diag_p, "average", 3))

    for path, resampling, predictor in outputs:
        build_overviews(path, resampling=resampling, predictor=predictor)
        dest = out_dir / path.name
        shutil.copyfile(path, dest)
        logger.success(f"wrote {dest}")
        qml = path.with_suffix(".qml")
        if qml.exists():
            shutil.copyfile(qml, dest.with_suffix(".qml"))


if __name__ == "__main__":
    main()
