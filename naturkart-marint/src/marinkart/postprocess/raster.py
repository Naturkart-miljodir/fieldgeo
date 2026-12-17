"""Raster stages: probability smoothing, per-class calibration, class exclusion and
its fill, argmax, despeckle.

They work on numpy arrays (calibration and exclusion in place), so a tile runner
can chain them without touching disk. Probabilities are ``(n_classes, H, W)``;
``nodata`` marks invalid pixels in every band, matching the predict writer's output.
"""

from __future__ import annotations

import numpy as np
from rasterio.features import sieve
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

NODATA = 255
CHUNK_PX = 1 << 20  # pixels per float32 working copy in exclude_classes


def halo_pixels(sigma: float) -> int:
    """Pixels of context the smoothing needs on each side to be seamless (scipy's
    Gaussian kernel reaches 4 sigma)."""
    return int(np.ceil(4 * sigma))


def valid_mask(data: np.ndarray, nodata: int = NODATA) -> np.ndarray:
    """Pixels with real data. Nodata is written to every band, so band 0 decides."""
    return data[0] != nodata


def smooth_probabilities(
    data: np.ndarray,
    sigma: float,
    nodata: int = NODATA,
    dtype: np.dtype | type = np.uint8,
) -> np.ndarray:
    """Gaussian-smooth each probability band by normalized convolution.

    Nodata pixels carry weight 0, so they neither contribute to nor are filled by
    their neighbours; the array edge is treated the same way. ``sigma <= 0`` is a
    no-op cast.

    Only one band is held as float32 at a time, and the result is accumulated in
    ``dtype``. ``uint8`` keeps the memory low and matches the probability
    quantisation the predict writer already applies;
    ``float32`` keeps full precision where memory allows.
    """
    valid = valid_mask(data, nodata)
    out = np.zeros(data.shape, dtype)
    integer = np.issubdtype(np.dtype(dtype), np.integer)

    if sigma <= 0:
        out[:, valid] = data[:, valid].astype(dtype)
        out[:, ~valid] = nodata
        return out

    weight = gaussian_filter(valid.astype(np.float32), sigma, mode="constant", cval=0.0)
    weight = np.maximum(weight, 1e-6)
    for b in range(data.shape[0]):
        band = np.where(valid, data[b], 0).astype(np.float32)
        band = gaussian_filter(band, sigma, mode="constant", cval=0.0) / weight
        if integer:
            info = np.iinfo(np.dtype(dtype))
            band = np.clip(np.rint(band), info.min, info.max)
        out[b] = band.astype(dtype)
    # Nodata stays marked in every band, so any later stage can recover the mask
    # with valid_mask(). Probabilities are 0-100, so the sentinel cannot collide.
    out[:, ~valid] = nodata
    return out


def _fill_nearest(
    cls: np.ndarray,
    todo: np.ndarray,
    valid: np.ndarray,
    excluded: tuple[int, ...],
    max_radius_px: float,
    blocked: np.ndarray | None = None,
) -> tuple[int, int]:
    """Give pixels in ``todo`` the class of the nearest allowed pixel within a radius.

    Pixels whose nearest allowed neighbour is further than ``max_radius_px`` keep
    their class: a whole-raster search is not affordable at national scale, and a
    class from kilometres away says little about the pixel.

    ``blocked`` pixels never serve as a source (they await a fill of their own).

    Returns (n_filled, n_beyond_radius).
    """
    if not todo.any():
        return 0, 0
    # Only the box around the pixels to fill, grown by the radius, can hold a
    # source within reach; views, so the fill below writes through to ``cls``.
    rows_any, cols_any = (
        np.flatnonzero(todo.any(axis=1)),
        np.flatnonzero(todo.any(axis=0)),
    )
    pad = int(np.ceil(max_radius_px)) + 1
    r0, r1 = max(0, rows_any[0] - pad), min(cls.shape[0], rows_any[-1] + 1 + pad)
    c0, c1 = max(0, cols_any[0] - pad), min(cls.shape[1], cols_any[-1] + 1 + pad)
    cls, todo, valid = cls[r0:r1, c0:c1], todo[r0:r1, c0:c1], valid[r0:r1, c0:c1]
    source = valid & ~np.isin(cls, excluded)
    if blocked is not None:
        source &= ~blocked[r0:r1, c0:c1]
    if not source.any():
        return 0, int(todo.sum())

    # Indices only: the distance array is float64 over the whole box, and
    # distances are needed only for the pixels to fill.
    idx = distance_transform_edt(~source, return_distances=False, return_indices=True)
    rows, cols = np.nonzero(todo)
    src_r, src_c = idx[0][rows, cols], idx[1][rows, cols]
    dist = np.hypot(src_r.astype(np.float64) - rows, src_c.astype(np.float64) - cols)
    within = dist <= max_radius_px

    cls[rows[within], cols[within]] = cls[src_r[within], src_c[within]]
    return int(within.sum()), int((~within).sum())


def argmax(data: np.ndarray, nodata: int = NODATA) -> np.ndarray:
    """Most probable class per pixel, ``nodata`` outside the valid pixels."""
    top = data.argmax(axis=0).astype(np.uint8)
    top[~valid_mask(data, nodata)] = nodata
    return top


def calibrate_probabilities(data: np.ndarray, weights: tuple[float, ...], nodata: int = NODATA) -> None:
    """Multiply each class's probability by its weight, keeping every pixel's total.

    In place: a per-class prior shift (e.g. towards the class shares of an
    independent sample), so the argmax moves towards the classes with the larger
    weights while the stack keeps its sum, for the polygon statistics. Only the
    ratios between the weights matter. An integer stack is rounded back to 0-100.
    Handled in blocks of rows, as in :func:`exclude_classes`.
    """
    if len(weights) != data.shape[0]:
        raise ValueError(f"{len(weights)} weights for {data.shape[0]} bands")
    w = np.asarray(weights, np.float32)[:, None]
    integer = np.issubdtype(data.dtype, np.integer)
    step = max(1, CHUNK_PX // max(data.shape[2], 1))
    for r0 in range(0, data.shape[1], step):
        # a view, so the assignment below writes through to ``data``
        block = data[:, r0 : r0 + step]
        m = valid_mask(block, nodata)
        if not m.any():
            continue
        sub = block[:, m].astype(np.float32)
        total = sub.sum(axis=0)
        sub *= w
        new = sub.sum(axis=0)
        ok = new > 0
        sub[:, ok] *= total[ok] / new[ok]
        if integer:
            sub = np.clip(np.rint(sub), 0, 100)  # probabilities are 0-100
        block[:, m] = sub.astype(data.dtype)


def exclude_classes(
    data: np.ndarray,
    masks: list[tuple[int, np.ndarray]],
    nodata: int = NODATA,
) -> list[tuple[int, np.ndarray]]:
    """Refuse class ``c`` where its mask is set and give its share to the others.

    In place. Within each mask the class drops to 0 and the other classes are
    scaled up to the pixel's former total, so the stack keeps its sum and polygon
    statistics describe the classes the pixel may have. Returns, per class, the
    pixels where no other class had any probability: they still need a class,
    see :func:`fill_excluded`.

    Only pixels that give the class some probability change. They are handled in
    blocks of rows, so a mask over most of a tile (a class refused everywhere
    outside the burn) needs no float32 copy of the whole stack.
    """
    valid = valid_mask(data, nodata)
    integer = np.issubdtype(data.dtype, np.integer)
    step = max(1, CHUNK_PX // max(data.shape[2], 1))
    stuck = []
    for c, mask in masks:
        m = mask & valid & (data[c] > 0)
        if not m.any():
            continue
        s = np.zeros_like(m)
        rows = np.flatnonzero(m.any(axis=1))
        for r0 in range(rows[0], rows[-1] + 1, step):
            mm = m[r0 : r0 + step]
            if not mm.any():
                continue
            # a view, so the assignment below writes through to ``data``
            block = data[:, r0 : r0 + step]
            sub = block[:, mm].astype(np.float32)
            total = sub.sum(axis=0)
            rest = total - sub[c]
            sub[c] = 0
            ok = rest > 0
            sub[:, ok] *= total[ok] / rest[ok]
            if integer:
                sub = np.clip(np.rint(sub), 0, 100)  # probabilities are 0-100
            block[:, mm] = sub.astype(data.dtype)
            s[r0 : r0 + step][mm] = ~ok
        stuck.append((c, s))
    return stuck


def regions_meeting(mask: np.ndarray, near: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """The 4-connected regions of ``mask`` that have a pixel in ``near``.

    4-connected like the polygons :func:`marinkart.postprocess.vectorize.vectorize`
    makes, so a region is one polygon. Returns their pixels, their number, and
    the pixels of the other regions that reach the array edge: whether those meet
    ``near`` beyond the edge is unknown.
    """
    labels, n = label(mask)  # scipy's default structure is 4-connectivity
    if n == 0:
        return np.zeros(mask.shape, bool), 0, np.zeros(mask.shape, bool)
    hit = np.zeros(n + 1, bool)
    hit[labels[near & mask]] = True
    hit[0] = False
    edge = np.zeros(n + 1, bool)
    edge[labels[0]] = edge[labels[-1]] = True
    edge[labels[:, 0]] = edge[labels[:, -1]] = True
    edge[0] = False
    return hit[labels], int(hit.sum()), (edge & ~hit)[labels]


def far_regions(regions: np.ndarray, distance: np.ndarray, metres: float) -> tuple[np.ndarray, int]:
    """The 4-connected regions of ``regions`` whose pixels lie on average more than
    ``metres`` away by ``distance``, and their number."""
    labels, n = label(regions)
    if n == 0:
        return np.zeros(regions.shape, bool), 0
    total = np.bincount(labels.ravel(), weights=distance.ravel(), minlength=n + 1)
    count = np.bincount(labels.ravel(), minlength=n + 1)
    far = total / np.maximum(count, 1) > metres
    far[0] = False
    return far[labels], int(far.sum())


def fill_excluded(
    cls: np.ndarray,
    stuck: list[tuple[int, np.ndarray]],
    valid: np.ndarray,
    never: tuple[int, ...],
    max_radius_px: float,
    banned: np.ndarray,
    blocked: np.ndarray | None = None,
) -> tuple[int, int]:
    """Class the pixels :func:`exclude_classes` left with no probability at all.

    Each takes the class of the nearest pixel within ``max_radius_px`` whose
    class is in neither ``never`` nor ``banned`` at the pixel (one bit per class,
    see :func:`ban`: every class refused there, the pixel's own among them);
    beyond the radius it keeps the refused class, i.e. the result without the
    exclusion. ``blocked`` pixels (the stuck pixels of every stage, see the
    pipeline) are no source. Returns (n_filled, n_kept).
    """
    filled = kept = 0
    # one fill per set of refused classes
    todo = np.zeros(cls.shape, bool)
    for c, s in stuck:
        part = s & valid
        cls[part] = c
        todo |= part
    for b in np.unique(banned[todo]):
        excluded = tuple(sorted(set(never) | set(banned_classes(b))))
        n_filled, n_beyond = _fill_nearest(cls, todo & (banned == b), valid, excluded, max_radius_px, blocked)
        filled += n_filled
        kept += n_beyond
    return filled, kept


def ban(banned: np.ndarray, pairs: list[tuple[int, np.ndarray]]) -> None:
    """Note in ``banned`` (uint64, one bit per class) each class refused where its mask is set."""
    for c, mask in pairs:
        if not 0 <= c < 64:
            raise ValueError(f"class {c}: refusals are tracked for class ids 0-63 only")
        banned[mask] |= np.uint64(1) << np.uint64(c)


def banned_classes(bits) -> tuple[int, ...]:
    """The class ids set in one ``banned`` value."""
    bits = int(bits)
    return tuple(c for c in range(64) if bits >> c & 1)


def despeckle(cls: np.ndarray, min_pixels: int, nodata: int = NODATA) -> tuple[np.ndarray, int]:
    """Merge every connected region below ``min_pixels`` into its largest neighbour.

    A despeckle only, to spare the vector stages tens of thousands of one-pixel
    polygons; the real minimum mappable unit is applied on the polygons. Regions
    only ever take the class of an existing neighbour, so a class missing from
    the argmax cannot reappear. ``min_pixels <= 1`` is a no-op.
    """
    if min_pixels <= 1:
        return cls, 0
    valid = cls != nodata
    out = sieve(cls, size=min_pixels, mask=valid, connectivity=4)
    out[~valid] = nodata
    return out, int(((out != cls) & valid).sum())
