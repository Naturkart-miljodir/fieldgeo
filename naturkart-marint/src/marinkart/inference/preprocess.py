"""Input preprocessing, as in the training configs: normalisation, hillshade, local relief model.

Each model input has a list of steps in model.json, e.g. for the littoral DTM::

    [{"op": "local_relief", "sigma": 20, "pixel_size": 0.5, "scale": 0.5, "masked": true}]

All steps work on float32 tensors of shape (batch, channels, height, width); ``mask`` is the (batch, 1, h, w)
validity mask of the read (nodata pixels are already 0). The terrain steps are line-for-line ports of geoml's
``Hillshade`` and ``LocalReliefModel``.
"""

import torch
import torch.nn.functional as F


def normalize(x: torch.Tensor, mean: list[float], std: list[float]) -> torch.Tensor:
    """(x - mean) / std per channel, as torchvision's Normalize (a single value applies to every channel)."""
    mean_t = torch.as_tensor(mean, dtype=x.dtype, device=x.device).view(-1, 1, 1)
    std_t = torch.as_tensor(std, dtype=x.dtype, device=x.device).view(-1, 1, 1)
    return (x - mean_t) / std_t


def hillshade(dtm: torch.Tensor, azimuth: float = 315.0, altitude: float = 45.0) -> torch.Tensor:
    """Hillshade in [0, 1]: gradients per pixel (no pixel size), one-sided at the edges."""
    dx = (dtm[..., :, 2:] - dtm[..., :, :-2]) / 2
    dx = torch.cat([dtm[..., :, 1:2] - dtm[..., :, 0:1], dx, dtm[..., :, -1:] - dtm[..., :, -2:-1]], dim=-1)
    dy = (dtm[..., 2:, :] - dtm[..., :-2, :]) / 2
    dy = torch.cat([dtm[..., 1:2, :] - dtm[..., 0:1, :], dy, dtm[..., -1:, :] - dtm[..., -2:-1, :]], dim=-2)
    slope = torch.atan(torch.sqrt(dx**2 + dy**2))
    aspect = torch.atan2(dy, dx)
    az = torch.deg2rad(torch.tensor(float(azimuth), dtype=dtm.dtype, device=dtm.device))
    alt = torch.deg2rad(torch.tensor(float(altitude), dtype=dtm.dtype, device=dtm.device))
    out = torch.cos(alt) * torch.cos(slope) + torch.sin(alt) * torch.sin(slope) * torch.cos(az - aspect)
    return torch.clamp(out, 0, 1)


def local_relief(
    dtm: torch.Tensor,
    mask: torch.Tensor | None = None,
    sigma: float = 20.0,
    pixel_size: float = 1.0,
    scale: float = 1.0,
    truncate: float = 3.0,
) -> torch.Tensor:
    """Local relief model: ``scale * (dtm - gaussian(dtm, sigma))``, sigma in map units.

    With ``mask`` the trend is a normalized convolution over valid pixels and nodata pixels come out 0.
    Borders use replicate padding."""
    sigma_px = sigma / pixel_size
    r = max(1, int(truncate * sigma_px + 0.5))
    t = torch.arange(-r, r + 1, dtype=torch.float32)
    kernel = torch.exp(-(t**2) / (2.0 * sigma_px**2))
    kernel = (kernel / kernel.sum()).to(dtm)
    kx, ky = kernel.view(1, 1, 1, -1), kernel.view(1, 1, -1, 1)

    def blur(v):
        v = F.pad(v, (r, r, r, r), mode="replicate")
        return F.conv2d(F.conv2d(v, kx), ky)

    b, c, h, w = dtm.shape
    x = dtm.reshape(b * c, 1, h, w)
    if mask is None:
        return ((x - blur(x)) * scale).reshape(b, c, h, w)
    m = mask.expand_as(dtm).reshape(b * c, 1, h, w).to(x.dtype)
    smoothed = blur(x * m) / blur(m).clamp_min(1e-6)
    return ((x - smoothed) * scale * m).reshape(b, c, h, w)


def make_steps(specs: list[dict]):
    """Turn the model.json step list of one input into a function (tensor, mask) -> tensor."""
    funcs = []
    for spec in specs:
        args = {k: v for k, v in spec.items() if k not in ("op", "masked")}
        op = spec["op"]
        if op == "normalize":
            funcs.append(lambda x, m, a=args: normalize(x, a["mean"], a["std"]))
        elif op == "hillshade":
            funcs.append(lambda x, m, a=args: hillshade(x, **a))
        elif op == "local_relief":
            masked = spec.get("masked", False)
            funcs.append(lambda x, m, a=args, k=masked: local_relief(x, m if k else None, **a))
        else:
            raise ValueError(f"unknown preprocessing step {op!r}")

    def apply(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for f in funcs:
            x = f(x, mask)
        return x

    return apply
