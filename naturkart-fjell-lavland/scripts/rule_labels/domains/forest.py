"""Forest and mire candidates from ditch density, terrain, canopy and land cover.

Grunnkart: layer grunnkartflate of Nasjonalt grunnkart for arealanalyse, classes by its text columns arealdekkekode
and grunnforholdkode. NGU Løsmasser: layer LosmasseFlate, column losmassetype. NVE flood zones: layer
FlomAktsomhetOmr. Fylker: layer fylke, text column fylkesnummer.
"""

from types import SimpleNamespace

import numpy as np
from engine import Window, coarse_median
from rasterio.enums import Resampling
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter

RASTERS = {
    "ditch": Resampling.bilinear,
    "dtm": Resampling.bilinear,
    "chm": Resampling.bilinear,
    "dtw": Resampling.bilinear,
    "naturskog": Resampling.nearest,
}
VECTORS = ("grunnkart", "losmasser", "flood", "fylker")
PARAMS = (
    "ditch_smooth_m",
    "ditch_density_scale",
    "ditch_mask_threshold",
    "ditch_mask_dilate_px",
    "slope_median_px",
    "canopy_height_min_m",
    "canopy_smooth_m",
    "canopy_height_window_px",
    "dtw_nodata",
    "naturskog_nodata",
    "lake_min_area_m2",
    "lake_buffer_m",
    "lake_max_height_above_m",
    "myr_buffer_m",
    "open_bog_min_area_m2",
    "open_bog_buffer_m",
    "farmland_buffer_m",
    "ferskvann_buffer_m",
    "gran_outside_range_fylkesnummer",
    "grunnkart_skog_codes",
    "grunnkart_skog_gran_codes",
    "grunnkart_skog_lauv_codes",
    "grunnkart_myr_codes",
    "grunnkart_myr_conifer_codes",
    "grunnkart_open_myr_codes",
    "grunnkart_organisk_codes",
    "grunnkart_farmland_codes",
    "grunnkart_ferskvann_codes",
    "grunnkart_lake_codes",
    "fluvial_losmasse_codes",
)
LAYERS = {
    "ditch_density": "ditch prediction smoothed over ditch_smooth_m, times ditch_density_scale, 0-1",
    "slope": "slope (degrees) with ditches set to 0, median over slope_median_px",
    "canopy_fraction": "share of cells with canopy (CHM above canopy_height_min_m) around a cell, 0-1",
    "canopy_height": "largest CHM (m) within canopy_height_window_px",
    "naturskog_prob": "naturskog probability, 0-100",
    "dtw": "depth to water (m)",
    "grunnkart_skog": "grunnkart skog (grunnkart_skog_codes)",
    "grunnkart_skog_gran": "grunnkart spruce forest",
    "grunnkart_skog_lauv": "grunnkart deciduous forest",
    "grunnkart_myr": "grunnkart myr, open and treed",
    "grunnkart_myr_conifer": "grunnkart treed myr with pine or mixed conifers",
    "grunnkart_organisk": "grunnkart grunnforhold organic soil (peat)",
    "near_myr": "within myr_buffer_m of grunnkart myr",
    "near_open_bog": "within open_bog_buffer_m of an open grunnkart myr of at least open_bog_min_area_m2",
    "near_ferskvann": "within ferskvann_buffer_m of grunnkart fresh water",
    "near_large_lake": "within lake_buffer_m of a lake of at least lake_min_area_m2, at most lake_max_height_above_m "
    "above its level (10th percentile of the DTM inside the large lakes of the window)",
    "near_farmland": "within farmland_buffer_m of grunnkart farmland",
    "fluvial_deposit": "NGU fluvial deposits (fluvial_losmasse_codes)",
    "flood_zone": "inside an NVE flood zone",
    "outside_gran_range": "inside a fylke of gran_outside_range_fylkesnummer (spruce planted, not native)",
}


def buffer_m(p: SimpleNamespace, res: float) -> float:
    gauss = np.ceil(3 * max(p.ditch_smooth_m, p.canopy_smooth_m) / res)
    median = p.slope_median_px // 2 + p.ditch_mask_dilate_px + 1
    return (max(gauss, median, p.canopy_height_window_px // 2) + 2) * res


def derive(win: Window, p: SimpleNamespace) -> dict[str, np.ndarray]:
    def grunnkart(codes: list, pad: float = 0.0, column: str = "arealdekkekode"):
        return win.vector("grunnkart", "grunnkartflate", column, codes, quote=True, pad=pad)

    def subset(gdf, codes: list) -> np.ndarray:
        return win.burn(gdf.geometry[gdf.arealdekkekode.astype(str).isin({str(c) for c in codes})])

    skog = grunnkart(p.grunnkart_skog_codes)
    myr = grunnkart(p.grunnkart_myr_codes, pad=max(p.myr_buffer_m, p.open_bog_buffer_m))
    lakes = grunnkart(p.grunnkart_lake_codes, pad=p.lake_buffer_m)
    farmland = grunnkart(p.grunnkart_farmland_codes, pad=p.farmland_buffer_m)
    ferskvann = grunnkart(p.grunnkart_ferskvann_codes, pad=p.ferskvann_buffer_m)
    # area of the whole grunnkart feature: bounding-box reads return whole features
    open_bog = myr[myr.arealdekkekode.astype(str).isin({str(c) for c in p.grunnkart_open_myr_codes})]
    open_bog = open_bog[open_bog.geometry.area >= p.open_bog_min_area_m2]
    fylker = win.vector("fylker", "fylke", "fylkesnummer", p.gran_outside_range_fylkesnummer, quote=True)

    ditch = win.raster("ditch", fill=0.0)
    dtm = win.raster("dtm")
    chm = win.raster("chm", fill=0.0)
    dtw = win.raster("dtw")
    dtw = np.where(dtw == p.dtw_nodata, np.nan, dtw / 100.0).astype("float32")
    naturskog = win.raster("naturskog")
    naturskog[naturskog == p.naturskog_nodata] = np.nan

    near_large_lake = np.zeros(win.shape, bool)
    large = lakes[lakes.area >= p.lake_min_area_m2]
    if len(large):
        inside = dtm[win.burn(large.geometry)]
        inside = inside[np.isfinite(inside)]
        if inside.size:
            level = float(np.percentile(inside, 10))
            near = win.burn([large.geometry.buffer(p.lake_buffer_m).union_all()])
            near_large_lake = near & (dtm <= level + p.lake_max_height_above_m)

    ditch_density = gaussian_filter(ditch / 100.0, sigma=p.ditch_smooth_m / win.res, mode="nearest")
    ditch_density = np.clip(ditch_density * p.ditch_density_scale, 0.0, 1.0)

    dy, dx = np.gradient(np.where(np.isnan(dtm), 0.0, dtm).astype("float32"), win.res)
    slope = np.degrees(np.arctan(np.hypot(dx, dy)))
    ditches = ditch >= p.ditch_mask_threshold
    if p.ditch_mask_dilate_px > 0:
        ditches = binary_dilation(ditches, iterations=p.ditch_mask_dilate_px)
    slope = coarse_median(np.where(ditches, 0.0, slope), p.slope_median_px)
    slope = np.where(np.isnan(dtm), np.nan, slope)

    canopy = (chm > p.canopy_height_min_m).astype("float32")
    canopy_fraction = gaussian_filter(canopy, sigma=p.canopy_smooth_m / win.res, mode="nearest")

    return {
        "ditch_density": ditch_density,
        "slope": slope,
        "canopy_fraction": canopy_fraction,
        "canopy_height": maximum_filter(chm, size=p.canopy_height_window_px, mode="nearest"),
        "naturskog_prob": naturskog,
        "dtw": dtw,
        "grunnkart_skog": win.burn(skog.geometry),
        "grunnkart_skog_gran": subset(skog, p.grunnkart_skog_gran_codes),
        "grunnkart_skog_lauv": subset(skog, p.grunnkart_skog_lauv_codes),
        "grunnkart_myr": win.burn(myr.geometry),
        "grunnkart_myr_conifer": subset(myr, p.grunnkart_myr_conifer_codes),
        "grunnkart_organisk": win.burn(grunnkart(p.grunnkart_organisk_codes, column="grunnforholdkode").geometry),
        "near_myr": win.burn(myr.geometry.buffer(p.myr_buffer_m)),
        "near_open_bog": win.burn(open_bog.geometry.buffer(p.open_bog_buffer_m)),
        "near_ferskvann": win.burn(ferskvann.geometry.buffer(p.ferskvann_buffer_m)),
        "near_large_lake": near_large_lake,
        "near_farmland": win.burn(farmland.geometry.buffer(p.farmland_buffer_m)),
        "fluvial_deposit": win.burn(
            win.vector("losmasser", "LosmasseFlate", "losmassetype", p.fluvial_losmasse_codes).geometry
        ),
        "flood_zone": win.burn(win.vector("flood", "FlomAktsomhetOmr").geometry),
        "outside_gran_range": win.burn(fylker.geometry),
    }
