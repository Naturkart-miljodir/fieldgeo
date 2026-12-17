"""NA-TE02 aktiv skredmark candidates: bare, treeless scarps on loose deposits next to water.

NA-TE02 is bare, unstable clay-to-gravel ground on steep slopes kept open by repeated small slides: eroding river
banks and ravine sides. Grunnkart: layer grunnkartflate of Nasjonalt grunnkart for arealanalyse, classes by its text
column arealdekkekode. NGU Løsmasser: layer LosmasseFlate, column losmassetype. Streams: FKB-Vann ElvBekk centre
lines, layer lines.
"""

from types import SimpleNamespace

import numpy as np
from engine import Window, coarse_median
from rasterio.enums import Resampling
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter, minimum_filter, uniform_filter

RASTERS = {"dtm": Resampling.bilinear, "chm": Resampling.bilinear, "rgb": Resampling.average, "cir": Resampling.average}
VECTORS = ("streams", "grunnkart", "losmasser")
PARAMS = (
    "grunnkart_water_codes",
    "grunnkart_farmland_codes",
    "grunnkart_builtup_codes",
    "rock_or_talus_codes",
    "thin_cover_codes",
    "slope_median_m",
    "relief_radius_m",
    "water_reach_m",
    "canopy_height_min_m",
    "canopy_smooth_m",
    "brightness_smooth_m",
    "snow_brightness_min",
    "snow_spread_max",
    "builtup_buffer_m",
)
LAYERS = {
    "slope": "slope (degrees), median over slope_median_m",
    "relief": "elevation range (m) within relief_radius_m: the scarp height",
    "water_dist": "distance (m) to the nearest stream line or grunnkart river, lake or sea polygon",
    "canopy_fraction": "share of cells with canopy (CHM above canopy_height_min_m) around a cell, 0-1",
    "ndvi": "(NIR - red) / (NIR + red) of the colour-infrared orthophoto, mean over 3 x 3 cells",
    "brightness_5m": "mean of the RGB orthophoto bands (0-255), averaged over brightness_smooth_m",
    "loose_deposit": "not mapped by NGU as rock, block field, talus, rock glacier, peat, thin organic cover or fill "
    "(rock_or_talus_codes); unmapped ground counts as loose",
    "thin_cover": "NGU thin or discontinuous cover over bedrock (thin_cover_codes)",
    "snow": "bright, colourless cells on the RGB orthophoto",
    "near_builtup": "within builtup_buffer_m of grunnkart built-up land, roads or constructed bare ground",
    "farmland": "grunnkart farmland",
}


def buffer_m(p: SimpleNamespace, res: float) -> float:
    reach = max(
        p.water_reach_m,
        p.relief_radius_m,
        3 * p.canopy_smooth_m,
        p.builtup_buffer_m,
        p.slope_median_m,
        p.brightness_smooth_m,
    )
    return (np.ceil(reach / res) + 2) * res


def derive(win: Window, p: SimpleNamespace) -> dict[str, np.ndarray] | None:
    def grunnkart(codes: list, pad: float = 0.0):
        return win.vector("grunnkart", "grunnkartflate", "arealdekkekode", codes, quote=True, pad=pad)

    res = win.res
    dtm = win.raster("dtm")
    if np.isnan(dtm).all():
        return None
    dtm_f = np.where(np.isnan(dtm), float(np.nanmean(dtm)), dtm).astype("float32")
    dy, dx = np.gradient(dtm_f, res)
    slope = coarse_median(np.degrees(np.arctan(np.hypot(dx, dy))), max(1, round(p.slope_median_m / res)))
    slope = np.where(np.isnan(dtm), np.nan, slope).astype("float32")

    water = win.burn(win.vector("streams", "lines").geometry) | win.burn(grunnkart(p.grunnkart_water_codes).geometry)
    water_dist = distance_transform_edt(~water, sampling=res) if water.any() else np.full(win.shape, np.inf)

    k = 2 * max(1, round(p.relief_radius_m / res)) + 1
    relief = np.where(np.isnan(dtm), np.nan, maximum_filter(dtm_f, size=k) - minimum_filter(dtm_f, size=k))

    chm = np.nan_to_num(win.raster("chm", fill=0.0))
    canopy_fraction = gaussian_filter((chm > p.canopy_height_min_m).astype("float32"), sigma=p.canopy_smooth_m / res)
    r, g, b = (win.raster("rgb", band, fill=0.0) for band in (1, 2, 3))
    nir = uniform_filter(win.raster("cir", 1, fill=0.0), 3)
    red = uniform_filter(win.raster("cir", 2, fill=0.0), 3)
    brightness = (r + g + b) / 3.0
    spread = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (nir - red) / (nir + red)

    deposits = win.vector("losmasser", "LosmasseFlate", "losmassetype", p.rock_or_talus_codes + p.thin_cover_codes)
    rock = deposits.losmassetype.astype(int).isin(p.rock_or_talus_codes).to_numpy()
    builtup = grunnkart(p.grunnkart_builtup_codes, pad=p.builtup_buffer_m)
    return {
        "slope": slope,
        "relief": relief.astype("float32"),
        "water_dist": water_dist.astype("float32"),
        "canopy_fraction": canopy_fraction,
        "ndvi": np.where(nir + red == 0, np.nan, ndvi).astype("float32"),
        "brightness_5m": uniform_filter(brightness, max(1, round(p.brightness_smooth_m / res))),
        "loose_deposit": ~win.burn(deposits.geometry[rock]),
        "thin_cover": win.burn(deposits.geometry[~rock]),
        "snow": (brightness > p.snow_brightness_min) & (spread < p.snow_spread_max),
        "near_builtup": win.burn(builtup.geometry.buffer(p.builtup_buffer_m)),
        "farmland": win.burn(grunnkart(p.grunnkart_farmland_codes).geometry),
    }
