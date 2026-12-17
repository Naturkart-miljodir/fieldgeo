"""Satellite habitat raster: merge rules B and C on hand-made head probabilities, and the written COG."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from marinkart.sat.habitat import BANDS, habitat_raw, prob_stack

# habitat rows of prob_stack: ROCK, SEDIMENT, ALGAE, ANGIO, DEEP
ROCK, SEDIMENT, ALGAE, ANGIO, DEEP = range(5)


def heads(substrate: int, vegetation: int) -> tuple[np.ndarray, np.ndarray]:
    """Percent stacks (5, 1) and (4, 1) certain of one substrate and one vegetation class."""
    ps, pv = np.zeros((5, 1)), np.zeros((4, 1))
    ps[substrate], pv[vegetation] = 100, 100
    return ps, pv


@pytest.mark.parametrize("substrate, vegetation, expected_c, expected_b", [
    (0, 0, SEDIMENT, SEDIMENT),  # soft, no vegetation
    (1, 1, ANGIO, ANGIO),        # mixed, eelgrass
    (3, 1, ALGAE, ANGIO),        # bedrock, eelgrass: rule C calls it brown algae
    (2, 2, ALGAE, ALGAE),        # stones/boulders, brown algae
    (3, 0, ROCK, ROCK),          # bedrock, no vegetation
    (0, 3, DEEP, DEEP),          # the vegetation head's no signal
])
def test_rules(substrate, vegetation, expected_c, expected_b):
    ps, pv = heads(substrate, vegetation)
    assert prob_stack(ps, pv, "C")[:, 0].argmax() == expected_c
    assert prob_stack(ps, pv, "B")[:, 0].argmax() == expected_b


def test_rule_c_sums_to_one_and_only_moves_eelgrass_on_hard_bottom():
    rng = np.random.default_rng(0)
    ps, pv = rng.dirichlet(np.ones(5), 1000).T * 100, rng.dirichlet(np.ones(4), 1000).T * 100
    c, b = prob_stack(ps, pv, "C"), prob_stack(ps, pv, "B")
    np.testing.assert_allclose(c.sum(0), 1, atol=1e-9)
    np.testing.assert_allclose(c[[ROCK, SEDIMENT, DEEP]], b[[ROCK, SEDIMENT, DEEP]])
    np.testing.assert_allclose(c[ALGAE] + c[ANGIO], b[ALGAE] + b[ANGIO])
    assert (c[ANGIO] <= b[ANGIO] + 1e-12).all()


def test_unknown_rule():
    with pytest.raises(ValueError):
        prob_stack(*heads(0, 0), rule="A")


def write(path, a):
    profile = {"driver": "GTiff", "dtype": "uint8", "count": a.shape[0], "height": a.shape[1], "width": a.shape[2],
               "crs": "EPSG:32633", "transform": from_origin(500000, 7000000, 10, 10), "nodata": 255}
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(a)


def test_habitat_raw(tmp_path):
    ps = np.zeros((5, 4, 4), np.uint8)
    pv = np.zeros((4, 4, 4), np.uint8)
    ps[0], pv[1] = 100, 100  # soft, eelgrass everywhere
    ps[:, 0, 0] = pv[:, 0, 0] = 255  # one pixel without a prediction
    write(tmp_path / "sub.tif", ps)
    write(tmp_path / "veg.tif", pv)
    out = habitat_raw(tmp_path / "sub.tif", tmp_path / "veg.tif", tmp_path / "habitat_raw.tif")
    with rasterio.open(out) as ds:
        a = ds.read()
        assert ds.crs.to_epsg() == 25833
        assert ds.transform == from_origin(500000, 7000000, 10, 10)  # tagged, not resampled
        assert ds.count == len(BANDS) == 6
        assert ds.nodata == 255
    assert (a[:, 0, 0] == 255).all()
    assert (a[3, 1:, :] == 100).all() and (a[5, 1:, :] == 0).all()  # ANGIO 100 %, ANTHRO 0
