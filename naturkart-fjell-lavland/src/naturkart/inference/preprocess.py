"""Input preprocessing, as in the training configs: normalisation, the VAT terrain render, log scaling.

Each model input has a list of steps in model.json, e.g. for the DTM::

    [{"op": "vat", ...}, {"op": "repeat", "times": 3}, {"op": "normalize", "mean": [...], "std": [...]}]

All steps work on float32 tensors of shape (batch, channels, height, width).
"""

import math

import torch
import torch.nn.functional as F


def _stretch(x, lo, hi):
    return torch.clamp((x - lo) / (hi - lo), 0, 1)


def _overlay(active, background):
    return torch.where(background > 0.5, 1 - (1 - 2 * (background - 0.5)) * (1 - active), 2 * background * active)


def _gradient(f, spacing):
    """Central differences inside, one-sided at the edges (bitwise equal to ``torch.gradient``)."""
    out = []
    for d in (-2, -1):
        n = f.shape[d]
        center = (f.narrow(d, 2, n - 2) - f.narrow(d, 0, n - 2)) / spacing / 2
        first = (f.narrow(d, 1, 1) - f.narrow(d, 0, 1)) / spacing
        last = (f.narrow(d, n - 1, 1) - f.narrow(d, n - 2, 1)) / spacing
        out.append(torch.cat([first, center, last], dim=d))
    return tuple(out)


class VATBlend:
    """Grey terrain render of a DTM in [0, 1] (VAT, Kokalj & Somrak 2019).

    Blended bottom to top as in the Relief Visualization Toolbox: a hillshade with part of it replaced by sky
    light, the inverted slope (luminosity, 50 %), positive openness (overlay, 50 %) and the sky-view factor
    (multiply, 25 %). Openness and sky-view factor come from a horizon scan in ``num_directions`` directions out
    to ``max_radius`` pixels that only sees pixels inside the window. ``azimuth`` is the direction the light
    comes from (clockwise from north), ``altitude`` the sun's elevation; rows run north to south.
    """

    def __init__(
        self,
        azimuth=225.0,
        altitude=45.0,
        sky_light=0.3,
        slope_max=70.0,
        openness_range=(68.0, 93.0),
        svf_min=0.7,
        num_directions=16,
        max_radius=10,
        pixel_size=1.0,
    ):
        self.azimuth = math.radians(azimuth)
        self.altitude = math.radians(altitude)
        self.sky_light = sky_light
        self.slope_max = slope_max
        self.openness_range = tuple(openness_range)
        self.svf_min = svf_min
        self.max_radius = max_radius
        self.pixel_size = pixel_size
        # Pixel offsets (rows, cols) and their distance in metres per direction, sampled every quarter pixel
        # along the ray and deduplicated.
        self._offsets = []
        for k in range(num_directions):
            a = 2 * math.pi * k / num_directions
            steps = {
                (round(r * math.sin(a)), round(r * math.cos(a)))
                for r in torch.arange(1, max_radius + 0.01, 0.25).tolist()
            }
            self._offsets.append(
                [
                    (dy, dx, math.hypot(dy, dx) * pixel_size)
                    for dy, dx in sorted(steps)
                    if 0 < math.hypot(dy, dx) <= max_radius
                ]
            )

    def hillshade(self, dtm):
        d_row, d_col = _gradient(dtm, self.pixel_size)
        east, north = d_col, -d_row
        sin_az, cos_az = math.sin(self.azimuth), math.cos(self.azimuth)
        cos_i = (math.sin(self.altitude) - math.cos(self.altitude) * (east * sin_az + north * cos_az)) / torch.sqrt(
            1 + east**2 + north**2
        )
        return torch.clamp(cos_i, 0, 1)

    def slope(self, dtm):
        d_row, d_col = _gradient(dtm, self.pixel_size)
        return torch.rad2deg(torch.atan(torch.sqrt(d_row**2 + d_col**2)))

    def horizon(self, dtm):
        """Sky-view factor in [0, 1] and positive openness in degrees."""
        r = self.max_radius
        h, w = dtm.shape[-2:]
        padded = F.pad(dtm, (r, r, r, r), value=float("nan"))
        svf = torch.zeros_like(dtm)
        openness = torch.zeros_like(dtm)
        for offsets in self._offsets:
            best = torch.full_like(dtm, -math.inf)  # tangent of the highest elevation angle; fmax skips the NaN pad
            for dy, dx, dist in offsets:
                target = padded[..., r + dy : r + dy + h, r + dx : r + dx + w]
                best = torch.fmax(best, (target - dtm) / dist)
            angle = torch.atan(torch.where(torch.isinf(best), 0.0, best))
            svf += 1 - torch.sin(torch.clamp(angle, min=0))
            openness += math.pi / 2 - angle
        n = len(self._offsets)
        return svf / n, torch.rad2deg(openness / n)

    def __call__(self, dtm):
        svf, openness = self.horizon(dtm)
        out = (1 - self.sky_light) * self.hillshade(dtm) + self.sky_light * svf
        out = 0.5 * (1 - _stretch(self.slope(dtm), 0, self.slope_max)) + 0.5 * out  # luminosity of a grey layer
        out = 0.5 * _overlay(_stretch(openness, *self.openness_range), out) + 0.5 * out
        return 0.25 * _stretch(svf, self.svf_min, 1) * out + 0.75 * out


def normalize(x: torch.Tensor, mean: list[float], std: list[float]) -> torch.Tensor:
    """(x - mean) / std per channel, as torchvision's Normalize."""
    mean_t = torch.as_tensor(mean, dtype=x.dtype, device=x.device).view(-1, 1, 1)
    std_t = torch.as_tensor(std, dtype=x.dtype, device=x.device).view(-1, 1, 1)
    return x.sub(mean_t).div_(std_t)


def log1p_normalize(x: torch.Tensor, max: float) -> torch.Tensor:
    """Clip to [0, max] and map to [0, 1] as log1p(x) / log1p(max)."""
    return torch.log1p(torch.clamp(x, 0.0, float(max))) / math.log1p(float(max))


def make_steps(specs: list[dict]):
    """Turn the model.json step list of one input into a function tensor -> tensor."""
    funcs = []
    for spec in specs:
        args = {k: v for k, v in spec.items() if k != "op"}
        if spec["op"] == "normalize":
            funcs.append(lambda x, a=args: normalize(x, a["mean"], a["std"]))
        elif spec["op"] == "vat":
            funcs.append(VATBlend(**args))
        elif spec["op"] == "repeat":
            funcs.append(lambda x, a=args: torch.cat([x] * a["times"], dim=1))
        elif spec["op"] == "log1p":
            funcs.append(lambda x, a=args: log1p_normalize(x, a["max"]))
        else:
            raise ValueError(f"unknown preprocessing step {spec['op']!r}")

    def apply(x: torch.Tensor) -> torch.Tensor:
        for f in funcs:
            x = f(x)
        return x

    return apply
