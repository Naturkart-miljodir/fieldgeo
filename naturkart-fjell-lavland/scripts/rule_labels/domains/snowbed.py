"""Snowbed candidates by snow-bed level (LM-SV) for NA-TC08 snøleie and NA-VC04 våt- og kildesnøleie, in the fjell area.

NiN measures LM-SV against nearby ground without snow delay, in practice leside. Leside is no model class, so the
reference (SV 0) melt-out day of a cell is a late percentile (ref_percentile) of the melt-out of the cells the model
calls NA-TA03 arktisk-alpin hei og leside within ref_radius_m and ref_max_dz_m of elevation, plus ref_shift_days.
Above the highest heath, with pred_band_ta04 set, an early percentile (ref_ta04_percentile) of the melt-out of model
NA-TA04 arktisk-alpin grasmark plus ref_ta04_offset_days takes its place. The pools are sampled at 20 m every 200 m;
the reference is looked up per 200 m cell and 10 m elevation bin. melt_delta needs the dtm input, ndvi the cir input.
"""

from types import SimpleNamespace

import numpy as np
from engine import Window
from rasterio.enums import Resampling
from scipy.spatial import cKDTree

RASTERS = {
    "pred": Resampling.bilinear,
    "melt": Resampling.bilinear,
    "dtm": Resampling.bilinear,
    "cir": Resampling.bilinear,
}
VECTORS = ("fjell_aoi",)
OPTIONAL = {"dtm", "cir"}
PARAMS = (
    "pred_band_tc08",
    "pred_band_vc04",
    "pred_band_te02",
    "pred_band_ta03",
    "pred_band_ta04",
    "delta_min_p_snowbed",
    "ref_min_p_ta03",
    "ref_radius_m",
    "ref_max_dz_m",
    "ref_percentile",
    "ref_shift_days",
    "ref_min_n",
    "ref_min_p_ta04",
    "ref_ta04_percentile",
    "ref_ta04_offset_days",
)
LAYERS = {
    "melt_out": "snow melt-out day (median of the seasons, days from 1 September; 365 = snow all year)",
    "melt_delta": "days melt_out is later than the SV 0 reference, where p_snowbed >= delta_min_p_snowbed",
    "p_snowbed": "hovedtype model probability of NA-TC08 + NA-VC04, 0-100",
    "p_te02": "hovedtype model probability of NA-TE02 aktiv skredmark, 0-100",
    "ndvi": "(NIR - red) / (NIR + red) of the colour-infrared orthophoto",
    "fjell": "inside the fjell area",
}
SAMPLE_M, LATTICE_M, ELEV_BIN_M = 20, 200, 10


def buffer_m(p: SimpleNamespace, res: float) -> float:
    return res


def window_percentile(
    x: np.ndarray, y: np.ndarray, elev: np.ndarray, pool: tuple[np.ndarray, ...], percentile: float, p: SimpleNamespace
) -> np.ndarray:
    """``percentile`` of the pool melt-outs within ref_radius_m and ref_max_dz_m of each point, per 200 m cell and
    10 m elevation bin; NaN with fewer than ref_min_n of them."""
    ref_x, ref_y, ref_elev, ref_melt = pool
    out = np.full(x.shape, np.nan)
    if x.size == 0 or ref_x.size == 0:
        return out
    keys, inverse = np.unique(
        np.c_[np.floor(x / LATTICE_M), np.floor(y / LATTICE_M), np.floor(elev / ELEV_BIN_M)],
        axis=0,
        return_inverse=True,
    )
    cells, cell_of_key = np.unique(keys[:, :2], axis=0, return_inverse=True)
    near = cKDTree(np.c_[ref_x, ref_y]).query_ball_point((cells + 0.5) * LATTICE_M, p.ref_radius_m)
    value = np.full(len(keys), np.nan)
    for k, (cell, b) in enumerate(zip(cell_of_key.ravel(), keys[:, 2], strict=True)):
        nb = np.asarray(near[cell], dtype=int)
        nb = nb[np.abs(ref_elev[nb] - (b + 0.5) * ELEV_BIN_M) <= p.ref_max_dz_m]
        if len(nb) >= p.ref_min_n:
            value[k] = np.percentile(ref_melt[nb], percentile)
    out[:] = value[inverse.ravel()]
    return out


def reference_pools(win: Window, p: SimpleNamespace) -> tuple[tuple, tuple | None]:
    """x, y, elevation and melt-out of the model heath (and grasmark) cells on the 200 m lattice near the window."""
    pad = p.ref_radius_m + LATTICE_M
    west, south, east, north = win.bounds
    bounds = (
        np.floor((west - pad) / LATTICE_M) * LATTICE_M,
        np.floor((south - pad) / LATTICE_M) * LATTICE_M,
        np.ceil((east + pad) / LATTICE_M) * LATTICE_M,
        np.ceil((north + pad) / LATTICE_M) * LATTICE_M,
    )
    melt, transform = win.source("melt", bounds, SAMPLE_M)
    elev, _ = win.source("dtm", bounds, SAMPLE_M, resampling=Resampling.bilinear)
    k = LATTICE_M // SAMPLE_M
    lattice = np.s_[k // 2 :: k, k // 2 :: k]
    melt, elev = melt[lattice], elev[lattice]
    usable = (melt > 0) & (melt < 365) & np.isfinite(elev)

    def pool(band: int, min_p: float) -> tuple[np.ndarray, ...]:
        prob, _ = win.source("pred", bounds, SAMPLE_M, band=band, resampling=Resampling.average)
        rows, cols = np.nonzero(usable & (prob[lattice] >= min_p))
        x = transform.c + (cols * k + k // 2 + 0.5) * SAMPLE_M
        y = transform.f - (rows * k + k // 2 + 0.5) * SAMPLE_M
        return x, y, elev[rows, cols], melt[rows, cols]

    heath = pool(p.pred_band_ta03, p.ref_min_p_ta03)
    return heath, None if p.pred_band_ta04 is None else pool(p.pred_band_ta04, p.ref_min_p_ta04)


def derive(win: Window, p: SimpleNamespace) -> dict[str, np.ndarray]:
    p_snowbed = win.raster("pred", p.pred_band_tc08) + win.raster("pred", p.pred_band_vc04)
    fjell = win.burn(win.vector("fjell_aoi").geometry)
    melt = win.raster("melt")
    melt[melt < 0] = np.nan
    layers = {"melt_out": melt, "p_snowbed": p_snowbed, "p_te02": win.raster("pred", p.pred_band_te02), "fjell": fjell}

    if win.has("cir"):
        nir, red = win.raster("cir", 1), win.raster("cir", 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            layers["ndvi"] = (nir - red) / (nir + red)

    if win.has("dtm"):
        delta = np.full(melt.shape, np.nan, "float32")
        elev = win.raster("dtm")
        rows, cols = np.nonzero(fjell & (p_snowbed >= p.delta_min_p_snowbed) & (melt < 365) & np.isfinite(elev))
        if rows.size:
            x = win.transform.c + (cols + 0.5) * win.res
            y = win.transform.f - (rows + 0.5) * win.res
            heath, grass = reference_pools(win, p)
            ref = window_percentile(x, y, elev[rows, cols], heath, p.ref_percentile, p)
            if grass is not None:
                gap = np.isnan(ref)
                ref[gap] = (
                    window_percentile(x[gap], y[gap], elev[rows, cols][gap], grass, p.ref_ta04_percentile, p)
                    + p.ref_ta04_offset_days
                )
            delta[rows, cols] = melt[rows, cols] - (ref + p.ref_shift_days)
        layers["melt_delta"] = delta
    return layers
