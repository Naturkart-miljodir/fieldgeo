"""Spring candidates: NA-VC04 våt- og kildesnøleie in concave hollows on slopes, inside the fjell area.

In fjell fieldwork, springs lie in small concave hollows on slopes of about 10 degrees, which sets them apart from
mires (flat) and most snowbeds; the model's NA-VC04 probability carries most of the signal.
"""

from types import SimpleNamespace

import numpy as np
from engine import Window
from rasterio.enums import Resampling
from scipy import ndimage as ndi

RASTERS = {"pred": Resampling.bilinear, "dtm": Resampling.bilinear}
VECTORS = ("fjell_aoi",)
PARAMS = ("pred_band_vc04", "curv_sigma_m", "slope_sigma_m")
LAYERS = {
    "p_vc04": "hovedtype model probability of NA-VC04 våt- og kildesnøleie, 0-100",
    "curv": "Laplacian of the DTM smoothed over curv_sigma_m; positive = concave (compare with 0 only)",
    "slope": "slope (degrees) of the DTM smoothed over slope_sigma_m",
    "fjell": "inside the fjell area",
}


def buffer_m(p: SimpleNamespace, res: float) -> float:
    return 3 * max(p.curv_sigma_m, p.slope_sigma_m)


def derive(win: Window, p: SimpleNamespace) -> dict[str, np.ndarray]:
    dtm = win.raster("dtm")
    valid = np.isfinite(dtm)
    mean = np.nanmean(dtm) if valid.any() else 0.0
    # demeaned: the truncated Gaussian-Laplacian kernel does not sum to zero
    z = np.where(valid, dtm, mean) - mean
    curv = ndi.gaussian_laplace(z, p.curv_sigma_m / win.res, mode="nearest")
    gy, gx = np.gradient(ndi.gaussian_filter(z, p.slope_sigma_m / win.res, mode="nearest"), win.res)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    curv[~valid] = np.nan
    slope[~valid] = np.nan
    return {
        "p_vc04": win.raster("pred", p.pred_band_vc04),
        "curv": curv,
        "slope": slope,
        "fjell": win.burn(win.vector("fjell_aoi").geometry),
    }
