"""The example data in data/: no depth deeper than 30 m anywhere, every file named in a SOURCES.json, no internal
paths."""

import json
from pathlib import Path

import laspy
import numpy as np
import pytest
import rasterio

DATA = Path(__file__).parents[1] / "data"
MAX_DEPTH_M = 30.0
# water surface class of each greenlidar example (crop_greenlidar.py --surface)
SURFACE_CLASS = {"runde": 41, "fjoloy": 27}
NOT_LISTED = {"inputs.yaml", "SOURCES.json", "aoi_predict.gpkg", "README.md"}


@pytest.mark.parametrize("area", sorted(SURFACE_CLASS))
def test_greenlidar_depth_raster_within_30_m(area):
    with rasterio.open(DATA / "greenlidar" / area / "inputs" / "depth.tif") as ds:
        depth = ds.read(1, masked=True)
    assert depth.count() > 0
    assert float(depth.max()) <= MAX_DEPTH_M


@pytest.mark.parametrize("area", sorted(SURFACE_CLASS))
def test_greenlidar_cloud_within_30_m_of_the_surface(area):
    las = laspy.read(DATA / "greenlidar" / area / "inputs" / "cloud.laz")
    z = np.asarray(las.z)
    surface = np.percentile(z[np.asarray(las.classification) == SURFACE_CLASS[area]], 95)
    assert z.min() >= surface - MAX_DEPTH_M


@pytest.mark.parametrize("area", ["hamaroy", "langesund"])
def test_sat_bathymetry_clamped_at_30_m(area):
    with rasterio.open(DATA / "sat" / area / "inputs" / "bathy.tif") as ds:
        raw = ds.read(1, masked=True)
        depth = raw.astype("float64") * ds.scales[0] + ds.offsets[0]
    assert ds.scales[0] != 1.0  # the file carries the source's scale/offset
    assert float(depth.min()) >= -MAX_DEPTH_M - 0.03  # one uint16 step is 0.024 m


@pytest.mark.parametrize("path", sorted(DATA.glob("*/*/inputs/dtm.tif")), ids=lambda p: p.parts[-4])
def test_terrain_models_hold_no_bathymetry(path):
    with rasterio.open(path) as ds:
        dtm = ds.read(1, masked=True)
    assert float(dtm.min()) > -MAX_DEPTH_M


def data_files():
    return sorted(p for p in DATA.rglob("*") if p.is_file() and p.name not in NOT_LISTED)


@pytest.mark.parametrize("path", data_files(), ids=lambda p: str(p.relative_to(DATA)))
def test_every_file_has_a_source(path):
    sources = path.parent / "SOURCES.json"
    assert sources.exists(), f"no SOURCES.json next to {path}"
    entries = json.loads(sources.read_text())
    assert path.name in {e["file"] for e in entries}
    entry = next(e for e in entries if e["file"] == path.name)
    assert entry["source"] and entry["how"]


@pytest.mark.parametrize("path", sorted(DATA.rglob("SOURCES.json")) + sorted(DATA.rglob("inputs.yaml")),
                         ids=lambda p: str(p.relative_to(DATA)))
def test_no_internal_paths(path):
    text = path.read_text()
    for internal in ("/mnt/", "/home/", "08_RSA_Proc", "07_ALS_Proc"):
        assert internal not in text
