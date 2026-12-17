"""Greenlidar habitat raster: the combination of the heads, the depth zones and the small-region fix."""

import numpy as np
import pytest
from scipy import ndimage

from marinkart.greenlidar.habitat import NO_SIGNAL, NODATA, RULE, classify, habitat_probabilities

SEDIMENT, ANGIO, BROWN_ALGAE, ROCK = range(4)


def heads(shape, substrate: int, vegetation: int) -> tuple[np.ndarray, np.ndarray]:
    sub, veg = np.zeros((4, *shape), np.float32), np.zeros((3, *shape), np.float32)
    sub[substrate], veg[vegetation] = 1, 1
    return sub, veg


@pytest.mark.parametrize("substrate, vegetation, expected", [
    (0, 0, SEDIMENT), (1, 1, ANGIO), (3, 2, BROWN_ALGAE), (2, 0, ROCK),
])
def test_pairs(substrate, vegetation, expected):
    sub, veg = heads((1, 1), substrate, vegetation)
    assert habitat_probabilities(sub, veg, 0.7)[:, 0, 0].argmax() == expected


def test_eelgrass_on_hard_bottom_is_not_a_pair():
    sub, veg = heads((1, 1), 3, 1)
    sub[0] = 0.01  # a trace of soft bottom: the only allowed pair with eelgrass
    p = habitat_probabilities(sub, veg, 0.0)[:, 0, 0]
    assert p.argmax() == ANGIO and p.sum() == pytest.approx(1)


def test_weak_vegetation_is_not_eelgrass():
    sub, _ = heads((1, 1), 0, 0)
    veg = np.array([0.4, 0.6, 0.0], np.float32).reshape(3, 1, 1)  # P(vegetation) 0.6 < 0.7
    assert habitat_probabilities(sub, veg, 0.7)[:, 0, 0].argmax() == SEDIMENT


def regions(cls):
    """Sizes of every 4-connected single-class region."""
    sizes = []
    for k in np.unique(cls[cls != NODATA]):
        labels, _ = ndimage.label(cls == k)
        sizes += np.bincount(labels.ravel())[1:].tolist()
    return sizes


def test_no_region_smaller_than_despeckle():
    # sediment at 3 m, with a 3 x 3 island of brown algae walled in by cells without a prediction (a gap in the
    # seabed points): despeckle cannot merge it, so it must lose its class instead of becoming a tiny polygon
    shape = (60, 60)
    sub, veg = heads(shape, 0, 0)
    sub[:, 9:14, 9:14] = -1
    veg[:, 9:14, 9:14] = -1
    sub[:, 10:13, 10:13] = np.array([0, 0, 0, 1], np.float32)[:, None, None]
    veg[:, 10:13, 10:13] = np.array([0, 0, 1], np.float32)[:, None, None]
    depth = np.full(shape, 3.0, np.float32)
    out = classify(sub, veg, depth, RULE)
    cls = out["class"]
    assert (cls[10:13, 10:13] == NODATA).all()
    assert out["small_region_cells_removed"] == 9
    assert min(regions(cls)) >= RULE["despeckle"]
    assert (cls[30:, 30:] == SEDIMENT).all()


def test_depth_zones():
    shape = (40, 120)
    sub, veg = heads(shape, 3, 2)  # brown algae on bedrock everywhere
    depth = np.repeat(np.linspace(0, 40, shape[1], dtype=np.float32)[None], shape[0], axis=0)
    cls = classify(sub, veg, depth, RULE)["class"]
    row = cls[20]
    assert (row[depth[20] < 7] == BROWN_ALGAE).all()                      # habitat to 8 m
    assert (row[(depth[20] > 11) & (depth[20] < 29)] == NO_SIGNAL).all()  # not sediment: no signal from 10 m
    assert (row[depth[20] > RULE["max_depth"]] == NODATA).all()           # nothing deeper than 30 m
