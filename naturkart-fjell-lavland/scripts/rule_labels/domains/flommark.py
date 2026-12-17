"""Open flood-plain candidates along rivers: NA-TE03 åpen flomfastmark and NA-TE08 flommarkseng.

Grunnkart: layer grunnkartflate of Nasjonalt grunnkart for arealanalyse, classes by its text column arealdekkekode.
NGU Løsmasser: layer LosmasseFlate, column losmassetype. NVE flood zones: layer FlomAktsomhetOmr. A window with less
than skip_below_water_m2 of river and large-lake polygon gets no candidates.
"""

from types import SimpleNamespace

import numpy as np
from engine import Window, coarse_median
from rasterio.enums import Resampling
from scipy.ndimage import binary_dilation, binary_opening, distance_transform_edt, gaussian_filter, maximum_filter

RASTERS = {"dtm": Resampling.bilinear, "chm": Resampling.bilinear, "rgb": Resampling.average, "cir": Resampling.average}
VECTORS = ("grunnkart", "losmasser", "flood")
PARAMS = (
    "grunnkart_river_codes",
    "grunnkart_lake_codes",
    "grunnkart_sea_codes",
    "grunnkart_farmland_codes",
    "grunnkart_builtup_codes",
    "grunnkart_myr_codes",
    "grunnkart_skog_codes",
    "fluvial_losmasse_codes",
    "lake_min_area_m2",
    "skip_below_water_m2",
    "water_search_m",
    "water_brightness_max",
    "water_blue_excess_min",
    "water_nir_max",
    "water_level_smooth_m",
    "slope_median_m",
    "canopy_height_min_m",
    "canopy_smooth_m",
    "tree_max_window_m",
    "farmland_buffer_m",
    "builtup_buffer_m",
    "skog_dense_canopy",
)
LAYERS = {
    "river_dist": "distance (m) to the nearest river or large-lake cell",
    "hand": "height (m) above the water level of the nearest river or large-lake cell (level: DTM of those cells, "
    "Gaussian-weighted over water_level_smooth_m)",
    "slope": "slope (degrees), median over slope_median_m",
    "canopy_fraction": "share of cells with canopy (CHM above canopy_height_min_m) around a cell, 0-1",
    "tree_max": "largest CHM (m) within tree_max_window_m",
    "ndvi": "(NIR - red) / (NIR + red) of the colour-infrared orthophoto",
    "brightness": "mean of the RGB orthophoto bands, 0-255",
    "water_px": "water on the orthophotos (dark, blue or NIR-absorbing) within water_search_m of grunnkart water",
    "sea": "grunnkart sea",
    "near_farmland": "within farmland_buffer_m of grunnkart farmland",
    "near_builtup": "within builtup_buffer_m of grunnkart built-up land, roads or constructed bare ground",
    "myr": "grunnkart myr, open and treed",
    "skog_dense": "grunnkart skog with canopy_fraction of at least skog_dense_canopy",
    "fluvial_deposit": "NGU fluvial and flood deposits (fluvial_losmasse_codes)",
    "flood_zone": "inside an NVE flood zone",
}


def buffer_m(p: SimpleNamespace, res: float) -> float:
    reach = max(
        3 * p.water_level_smooth_m, p.farmland_buffer_m, p.builtup_buffer_m, 3 * p.canopy_smooth_m, p.slope_median_m
    )
    return (np.ceil(reach / res) + 2) * res


def derive(win: Window, p: SimpleNamespace) -> dict[str, np.ndarray] | None:
    def grunnkart(codes: list, pad: float = 0.0):
        return win.vector("grunnkart", "grunnkartflate", "arealdekkekode", codes, quote=True, pad=pad)

    res = win.res
    lakes = grunnkart(p.grunnkart_lake_codes)
    river = win.burn(grunnkart(p.grunnkart_river_codes).geometry)
    river |= win.burn(lakes.geometry[lakes.geometry.area >= p.lake_min_area_m2])
    if river.sum() * res * res < p.skip_below_water_m2:
        return None

    dtm = win.raster("dtm")
    chm = np.nan_to_num(win.raster("chm", fill=0.0))
    r, g, b = (win.raster("rgb", band, fill=0.0) for band in (1, 2, 3))
    nir, red = win.raster("cir", 1, fill=0.0), win.raster("cir", 2, fill=0.0)
    brightness = (r + g + b) / 3.0
    with np.errstate(invalid="ignore", divide="ignore"):
        blue_excess = (b - r) / (brightness + 1e-3)
        ndvi = (nir - red) / (nir + red)
    ndvi = np.where(nir + red == 0, np.nan, ndvi).astype("float32")

    sea = win.burn(grunnkart(p.grunnkart_sea_codes).geometry)
    near_water = binary_dilation(
        river | win.burn(lakes.geometry) | sea, iterations=max(1, round(p.water_search_m / res))
    )
    water_px = near_water & (
        (brightness < p.water_brightness_max) | (blue_excess > p.water_blue_excess_min) | (nir < p.water_nir_max)
    )
    water_px = binary_opening(water_px, iterations=1)

    fill = float(np.nanmean(dtm)) if np.isfinite(np.nanmean(dtm)) else 0.0
    dtm_f = np.where(np.isnan(dtm), fill, dtm).astype("float32")
    sigma = p.water_level_smooth_m / res
    level = gaussian_filter(np.where(river, dtm_f, 0.0), sigma) / np.maximum(
        gaussian_filter(river.astype("float32"), sigma), 1e-6
    )
    river_dist, nearest = distance_transform_edt(~river, sampling=res, return_indices=True)
    hand = np.where(np.isnan(dtm), np.nan, dtm_f - level[nearest[0], nearest[1]]).astype("float32")

    dy, dx = np.gradient(dtm_f, res)
    slope = coarse_median(np.degrees(np.arctan(np.hypot(dx, dy))), max(1, round(p.slope_median_m / res)))
    slope = np.where(np.isnan(dtm), np.nan, slope).astype("float32")
    canopy_fraction = gaussian_filter((chm > p.canopy_height_min_m).astype("float32"), sigma=p.canopy_smooth_m / res)

    farmland = grunnkart(p.grunnkart_farmland_codes, pad=p.farmland_buffer_m)
    builtup = grunnkart(p.grunnkart_builtup_codes, pad=p.builtup_buffer_m)
    skog = win.burn(grunnkart(p.grunnkart_skog_codes).geometry)
    fluvial = win.vector("losmasser", "LosmasseFlate", "losmassetype", p.fluvial_losmasse_codes)
    return {
        "river_dist": river_dist.astype("float32"),
        "hand": hand,
        "slope": slope,
        "canopy_fraction": canopy_fraction,
        "tree_max": maximum_filter(chm, size=max(3, round(p.tree_max_window_m / res))),
        "ndvi": ndvi,
        "brightness": brightness,
        "water_px": water_px,
        "sea": sea,
        "near_farmland": win.burn(farmland.geometry.buffer(p.farmland_buffer_m)),
        "near_builtup": win.burn(builtup.geometry.buffer(p.builtup_buffer_m)),
        "myr": win.burn(grunnkart(p.grunnkart_myr_codes).geometry),
        "skog_dense": skog & (canopy_fraction >= p.skog_dense_canopy),
        "fluvial_deposit": win.burn(fluvial.geometry),
        "flood_zone": win.burn(win.vector("flood", "FlomAktsomhetOmr").geometry),
    }
