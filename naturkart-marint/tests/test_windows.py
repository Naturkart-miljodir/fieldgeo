"""The window lattice of the raster models: with an origin every window lies on it, whatever the area."""

import pytest
import shapely
from affine import Affine

from marinkart.inference.rasters import make_windows

RES, SIZE, STRIDE = 10.0, 1024, 768
GRID = Affine(RES, 0, 0, 0, -RES, 0)
ORIGIN = (7230.0, 6550.0)  # models/sat/subveg_ensemble: one window's upper-left corner


@pytest.mark.parametrize("area", [
    shapely.box(516670, 7541630, 521790, 7545135),
    shapely.box(195225, 6549910, 199230, 6555030),
    shapely.box(0, 0, 50_000, 30_000),
])
def test_windows_on_the_lattice(area):
    windows = make_windows(area, GRID, SIZE, STRIDE, ORIGIN)
    step = STRIDE * RES
    for left, bottom, right, top in windows:
        assert ((left - ORIGIN[0]) / step).is_integer()
        assert ((top - ORIGIN[1]) / step).is_integer()
        assert right - left == top - bottom == SIZE * RES
    covered = shapely.union_all([shapely.box(*w) for w in windows])
    assert covered.contains(area)


def test_one_window_holds_an_example_box():
    # the example boxes lie in the part of one window no other window reaches
    assert len(make_windows(shapely.box(516670, 7541630, 521790, 7545135), GRID, SIZE, STRIDE, ORIGIN)) == 1


def test_origin_off_the_pixel_grid():
    with pytest.raises(ValueError):
        make_windows(shapely.box(0, 0, 100, 100), GRID, SIZE, STRIDE, (7235.0, 6550.0))
