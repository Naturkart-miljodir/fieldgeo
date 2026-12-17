"""Class rules: a class is impossible where another raster crosses a threshold.

    --rule NA-F dtw_uint8cm.tif ">=" 40    # no water where the depth to water is >= 40 cm
    --rule NA-VA01 slope:2:dtm.tif ">=" 30 # no mire where the slope is >= 30 degrees
    --rule NA-F prob:2:NA-F "<" 50         # no water where its own probability < 50 %
    --rule NA-F near:NA-F:10:50:10:dtw.tif ">=" 40  # 10 cm next to burned water
    --rule NA-TE01 cover:10:2:chm.tif ">=" 30    # no dunes under >= 30 % canopy >= 2 m
    --rule-ramp NA-TD03 slopestd:2:6:dtm.tif 4 8  # scree slopes are even, not stepped
    --rule-ramp NA-VF02 hand.tif 2 4       # swamp forest fades out from 2 to 4 m
    --rule-ramp NA-TE01 lat.tif 68.5 69.5:0.5  # dunes halved from 69.5 deg N on

A rule names one or more classes, a single-band raster on the probability grid, a
comparison and a value in that raster's own units. ``slope:SIGMA:DEM`` instead
compares the slope of a DEM in degrees, computed per tile and Gaussian-smoothed with
SIGMA px, so a short steep step stays below a threshold that a sustained slope
crosses (see ``slope_degrees``). ``slopestd:SIGMA:STD:DEM`` compares how much that
slope varies around the pixel, its standard deviation in degrees Gaussian-weighted
with STD px (see ``local_std``): low on an even slope of loose material, high where
bedrock steps. ``cover:SIGMA:HEIGHT:RASTER`` compares the cover (%)
of RASTER values >= HEIGHT around the pixel, Gaussian-weighted with SIGMA px (e.g.
the canopy cover of trees and shrubs from a canopy height model, see
``cover_percent``). ``prob:SIGMA:CLASS`` compares the probability (%)
of one class, smoothed from the raw stack with its own SIGMA px: a class that wins
the argmax only because the other classes split the rest needs this to be decided
against all of them together. ``near:CLASS:D0:D1:VALUE:RASTER`` (RASTER any of the
above) makes the threshold depend on the distance to the pixels the burn polygons
of CLASS touch: VALUE up to D0 m, the rule's own value from D1 m on and on those
pixels, linear in between (the example: water needs a depth to water below 10 cm
up to 10 m from burned water, below 40 cm from 50 m). Where the comparison holds, the
classes get probability 0. Each pixel collects every class a rule rules out there,
whatever the order of the rules, and the classes left share its total in proportion
to their probabilities. A pixel with nothing left takes, from its donor, the classes
allowed at it, renormalised: the nearest valid pixel within the donor radius that
kept some probability and whose top class is allowed at the pixel. Without one in
reach it keeps its own values. Nodata in the rule raster, or outside it, never
triggers a rule. Pixels a rule does not touch keep their values; touched ones are
rounded back to integer percent.

A ramp (``apply_ramps``) lowers a class instead of ruling it out: its probability is
multiplied by a weight that is 1 where the raster is at LOW (and beyond it, away from
HIGH) and changes linearly to an end weight (default 0) at HIGH, staying there beyond;
LOW may lie above HIGH, so the weight can fall with a rising or a falling raster. An
end weight above 1 raises the class instead. Each pixel it touches is scaled back to
its total. It runs after the rules; with end weight
0 and a rule at HIGH, the class fades out between LOW and HIGH and is gone beyond.

Rules run on each buffered tile after the smoothing, on the smoothed probabilities,
so the smoothing cannot carry a class back over a rule's edge; a rule that needs a
smoother edge smooths its own raster, as slope:SIGMA does. A donor search is cut
off at the window edge, and the outer 4 * sigma of the smoothed stack and
4 * SIGMA + 1 px of a slope differ from those of a larger window. Inside the core
that changes nothing as long as the donor radius plus the larger margin stays
within the tile buffer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, sobel

OPS = {">=": np.greater_equal, ">": np.greater, "<=": np.less_equal, "<": np.less}
CHUNK = 2_000_000  # touched pixels per step, so a large rule area stays cheap in memory


@dataclass(frozen=True)
class Rule:
    """``classes`` (band indices) are impossible where ``raster`` ``op`` ``value`` holds.

    With ``slope_sigma`` set, ``raster`` is a DEM and the rule compares its slope
    (``slope_degrees`` with that sigma) instead of the raster's own values, or with
    ``slope_std_sigma`` also set, ``local_std`` of that slope. With
    ``cover_sigma`` set, it compares ``cover_percent`` of the raster's values >=
    ``cover_height`` with that sigma. With
    ``prob_class`` set, it compares that band's probability, smoothed with
    ``prob_sigma`` px, and ``raster`` is empty. With ``near_class`` set, the
    threshold is ``near_value`` up to ``near_d0`` m from the burn polygons of that
    class, ``value`` from ``near_d1`` m on and on the polygons, linear in between.
    """

    classes: tuple[int, ...]
    raster: str
    op: str
    value: float
    slope_sigma: float | None = None
    prob_class: int | None = None
    prob_sigma: float = 0.0
    near_class: int | None = None
    near_d0: float = 0.0
    near_d1: float = 0.0
    near_value: float = 0.0
    cover_sigma: float | None = None
    cover_height: float = 0.0
    slope_std_sigma: float | None = None


def slope_degrees(dem: np.ndarray, pixel_m: float, sigma: float) -> np.ndarray:
    """Slope in degrees of ``dem`` (NaN = nodata), Gaussian-smoothed with ``sigma`` px.

    The Sobel gradient of the unsmoothed DEM is turned into degrees first and those
    are smoothed, so the result is the mean slope around a pixel. Nodata is filled
    with the nearest height before the filters and is NaN again in the result. The
    outer 4 * sigma + 1 px differ from the slope of a larger window.
    """
    bad = np.isnan(dem)
    if bad.all():
        return dem
    if bad.any():
        idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
        dem = dem[idx[0], idx[1]]
        del idx
    gx, gy = sobel(dem, axis=1), sobel(dem, axis=0)
    slope = np.degrees(np.arctan(np.hypot(gx, gy) / (8 * pixel_m)))
    del gx, gy
    if sigma > 0:
        slope = gaussian_filter(slope, sigma)
    slope[bad] = np.nan
    return slope


def local_std(values: np.ndarray, sigma: float) -> np.ndarray:
    """Standard deviation of ``values`` around each pixel, Gaussian-weighted with
    ``sigma`` px (NaN = nodata, which carries weight 0; NaN where none is near).

    The outer 4 * sigma px differ from those of a larger window.
    """
    ok = np.isfinite(values)
    v = np.where(ok, values, 0).astype(np.float32)
    w = gaussian_filter(ok.astype(np.float32), sigma, mode="constant")
    mean = gaussian_filter(v, sigma, mode="constant")
    sq = gaussian_filter(v * v, sigma, mode="constant")
    out = np.full(values.shape, np.nan, np.float32)
    has = w > 1e-3
    m = mean[has] / w[has]
    out[has] = np.sqrt(np.maximum(sq[has] / w[has] - m * m, 0))
    out[~ok] = np.nan
    return out


def cover_percent(values: np.ndarray, height: float, sigma: float) -> np.ndarray:
    """Share (%) of the valid pixels with ``values >= height`` around each pixel,
    Gaussian-weighted with ``sigma`` px (NaN = nodata, which carries weight 0).

    NaN where no valid pixel is near. The outer 4 * sigma px differ from the cover of
    a larger window.
    """
    ok = np.isfinite(values)
    w = gaussian_filter(ok.astype(np.float32), sigma, mode="constant")
    with np.errstate(invalid="ignore"):
        hit = gaussian_filter((ok & (values >= height)).astype(np.float32), sigma, mode="constant")
    out = np.full(values.shape, np.nan, np.float32)
    has = w > 1e-3
    out[has] = 100 * hit[has] / w[has]
    return out


def ramp_weight(band: np.ndarray, low: float, high: float, end: float = 0.0) -> np.ndarray:
    """1 at ``low`` and on its side, linear to ``end`` at ``high``, ``end`` beyond;
    ``low`` may be above ``high``. 1 where NaN."""
    frac = np.clip((band - low) / (high - low), 0, 1)
    w = (1 - (1 - end) * frac).astype(np.float32)
    w[np.isnan(band)] = 1
    return w


def apply_ramps(
    raw: np.ndarray,
    valid: np.ndarray,
    ramps: tuple[tuple[Rule, float, float], ...],
    bands: list[np.ndarray],
    count: np.ndarray | None = None,
) -> dict[str, int]:
    """Apply ramps in place to ``raw`` (bands first, 0-100): each ramp ``(rule, low,
    end)``'s classes times ``ramp_weight(band, low, rule.value, end)``, every touched
    pixel scaled back to its
    total and rounded to integer percent. A pixel whose weighted classes held all its
    probability keeps its values (pair the ramp with a --rule at HIGH for those).
    Returns per ramp the pixels it changed, counted where ``count`` is True.
    """
    count = np.ones(valid.shape, bool) if count is None else count
    weights: dict[int, np.ndarray] = {}
    stats: dict[str, int] = {}
    for i, ((rule, low, end), band) in enumerate(zip(ramps, bands, strict=True)):
        w = ramp_weight(band, low, rule.value, end)
        cls = list(rule.classes)
        touched = (w != 1) & valid & (raw[cls].sum(axis=0, dtype=np.uint16) > 0)
        stats[f"ramp{i}_px"] = int((touched & count).sum())
        for c in cls:
            weights[c] = weights[c] * w if c in weights else w.copy()
    if not weights:
        return stats
    m = valid & np.logical_or.reduce([w != 1 for w in weights.values()])
    rr, cc = np.nonzero(m)
    for s0 in range(0, len(rr), CHUNK):
        r, c = rr[s0 : s0 + CHUNK], cc[s0 : s0 + CHUNK]
        sub = raw[:, r, c].astype(np.float32)
        total = sub.sum(axis=0)
        for k, w in weights.items():
            sub[k] *= w[r, c]
        new = sub.sum(axis=0)
        ok = new > 0
        sub[:, ok] *= total[ok] / new[ok]
        sub[:, ~ok] = raw[:, r[~ok], c[~ok]]
        raw[:, r, c] = np.clip(np.rint(sub), 0, 100).astype(raw.dtype)
    return stats


def apply_rules(
    raw: np.ndarray,
    valid: np.ndarray,
    rules: tuple[Rule, ...],
    bands: list[np.ndarray],
    pixel_m: float,
    donor_radius_m: float,
    count: np.ndarray | None = None,
) -> dict[str, int]:
    """Apply ``rules`` in place to ``raw`` (bands first, 0-100); ``bands[i]`` is rule i's raster.

    Returns per rule the pixels where it took probability and those where one of its
    classes was dominant, and the pixels left with nothing, of which those that took
    their donor's classes and those that kept their own, counted where ``count`` is
    True (default: everywhere).
    """
    n = raw.shape[0]
    if n > 64:
        raise ValueError(f"rules handle at most 64 classes, not {n}")
    count = np.ones(valid.shape, bool) if count is None else count
    top0 = raw.argmax(axis=0).astype(np.uint8)
    out = np.zeros(valid.shape, np.uint64)  # one bit per class ruled out at the pixel
    hit = np.zeros(valid.shape, bool)  # where a ruled-out class has probability
    stats: dict[str, int] = {}
    for i, (rule, band) in enumerate(zip(rules, bands, strict=True)):
        forb = list(rule.classes)
        cond = OPS[rule.op](band, rule.value) & valid  # NaN compares False
        out[cond] |= np.uint64(sum(1 << c for c in forb))
        took = cond & (raw[forb].sum(axis=0, dtype=np.uint16) > 0)
        del cond
        hit |= took
        took &= count
        stats[f"rule{i}_px"] = int(took.sum())
        stats[f"rule{i}_dominant_px"] = int((took & np.isin(top0, forb)).sum())
        del took
    stats |= {"rules_empty_px": 0, "rules_donor_px": 0, "rules_kept_px": 0}
    bit = np.uint64(1) << np.arange(n, dtype=np.uint64)
    rr_all, cc_all = np.nonzero(hit)
    del hit
    empty = np.zeros(valid.shape, bool)
    for s0 in range(0, len(rr_all), CHUNK):
        rr, cc = rr_all[s0 : s0 + CHUNK], cc_all[s0 : s0 + CHUNK]
        p = raw[:, rr, cc].astype(np.float32)
        rest = np.where((out[rr, cc] & bit[:, None]) != 0, 0.0, p)
        s = rest.sum(axis=0)
        ok = s > 0
        new = rest[:, ok] * (p[:, ok].sum(axis=0) / s[ok])
        raw[:, rr[ok], cc[ok]] = np.clip(np.rint(new), 0, 100).astype(raw.dtype)
        empty[rr[~ok], cc[~ok]] = True
    del rr_all, cc_all
    if not empty.any():
        return stats
    # nothing left: the classes allowed here from the nearest pixel that kept some
    # probability and whose top class is allowed here, one search per set of
    # ruled-out classes; the empty pixels themselves are no donor
    top = raw.argmax(axis=0).astype(np.uint64)
    can = valid & ~empty & (raw.max(axis=0) > 0)
    radius = donor_radius_m / pixel_m
    pad = int(np.ceil(radius)) + 1
    h, w = valid.shape
    for b in np.unique(out[empty]):
        rr, cc = np.nonzero(empty & (out == b))
        r0, r1 = max(rr.min() - pad, 0), min(rr.max() + pad + 1, h)
        c0, c1 = max(cc.min() - pad, 0), min(cc.max() + pad + 1, w)
        sub = (slice(r0, r1), slice(c0, c1))
        donor = can[sub] & (((b >> top[sub]) & np.uint64(1)) == 0)
        near = np.zeros(len(rr), bool)
        if donor.any():
            dist, idx = distance_transform_edt(~donor, return_indices=True)
            near = dist[rr - r0, cc - c0] <= radius
            dr, dc = idx[0][rr - r0, cc - c0] + r0, idx[1][rr - r0, cc - c0] + c0
            del dist, idx
            rn, cn = rr[near], cc[near]
            q = raw[:, dr[near], dc[near]].astype(np.float32)
            q[(b & bit) != 0] = 0.0
            total = raw[:, rn, cn].astype(np.float32).sum(axis=0)
            new = q * (total / q.sum(axis=0))
            raw[:, rn, cn] = np.clip(np.rint(new), 0, 100).astype(raw.dtype)
        c = count[rr, cc]
        stats["rules_empty_px"] += int(c.sum())
        stats["rules_donor_px"] += int((c & near).sum())
        stats["rules_kept_px"] += int((c & ~near).sum())
    return stats
