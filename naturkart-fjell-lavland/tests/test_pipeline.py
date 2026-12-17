"""pipeline.sh on a 700 m square of each example area: every step but training, with the shipped configs, models and
data, written into a temporary folder.

The fjell square's north-west corner is off the 16 m grid of the DINOv3 embedding rasters on purpose (predict moves
its windows onto it); lavland's is on it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import rasterio
import shapely

ROOT = Path(__file__).resolve().parents[1]
SQUARES = {  # EPSG:25833, inside the crop boxes of data/README.md
    "fjell": (511665, 7382152, 512365, 7382849),
    "lavland": (250908, 6595004, 251608, 6595704),  # coast at Jeløy: about 40 % sea
}
LM_LAYERS = ["lm_vm", "lm_ki", "lm_uf", "lm_sv"]

pytestmark = pytest.mark.skipif(
    not all((ROOT / p).is_dir() for p in ("models/fjell/lm", "models/lavland/hovedtype", "data/lavland/inputs")),
    reason="models or data missing",
)


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> Path:
    """Run pipeline.sh once on the squares, with this environment's naturkart and Python."""
    out = tmp_path_factory.mktemp("pipeline")
    env = os.environ | {
        "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        "NATURKART": "naturkart",
        "PYTHON": "python",
        "THREADS": "8",
        "WORKERS": "2",
    }
    for domain, square in SQUARES.items():
        aoi = out / f"aoi_{domain}.gpkg"
        gpd.GeoDataFrame(geometry=[shapely.box(*square)], crs=25833).to_file(aoi)
        env[f"AOI_{domain.upper()}"] = str(aoi)
    done = subprocess.run(
        ["bash", "pipeline.sh", str(out)], cwd=ROOT, env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return out


def test_harmonize_makes_the_training_labels(run):
    ml = gpd.read_parquet(run / "nin" / "ml_datasets" / "fjell_lavland_onehot_20261028.parquet")
    assert len(ml) > 0 and any(c.startswith("NA-") for c in ml.columns)
    lm = gpd.read_parquet(run / "nin" / "ml_datasets" / "fjell_lm_ordinal_20261103.parquet")
    assert len(lm) > 0 and {"LM-VM", "LM-KI", "LM-UF", "LM-SV"} <= set(lm.columns)


def test_review_round_trip(run):
    for name in ("example_fjell", "example_fjell_snowbed"):
        review = run / "nin" / "reviews" / name
        assert (review / f"{name}.html").stat().st_size > 0
        assert len(pd.read_parquet(review / "verdicts.parquet")) > 0
    verdicts = pd.read_parquet(run / "nin" / "reviews" / "example_fjell" / "verdicts.parquet")
    assert set(verdicts.qa_verdict.dropna()) == {"keep", "discard", "unsure"}
    combined = gpd.read_parquet(run / "nin" / "combined" / "nin_combined.parquet")
    assert combined.kle_changed_by_review.sum() == 2  # the snow-bed answers move two polygons along LM-SV


@pytest.mark.parametrize("domain", SQUARES)
def test_predict_writes_the_ensemble_rasters(run, domain):
    levels = json.loads((ROOT / f"models/{domain}/hovedtype/model.json").read_text())["outputs"][0]["levels"]
    pred = run / domain / "predict" / f"{domain}_nin_pred"
    with rasterio.open(f"{pred}_raw.tif") as src:
        raw = src.read()
        assert src.crs.to_epsg() == 25833 and src.count == len(levels)
        assert shapely.box(*src.bounds).buffer(1.01).contains(shapely.box(*SQUARES[domain]))
    with rasterio.open(f"{pred}_class.tif") as src:
        assert (src.read(1) == raw.argmax(0)).all()
    assert (raw != 255).all() and (np.abs(raw.sum(0, dtype=int) - 100) <= 10).all()  # % per class, rounded
    with rasterio.open(f"{pred}_scaled_mi.vrt") as src:
        assert src.shape == raw.shape[1:]


@pytest.mark.parametrize("domain", SQUARES)
def test_postprocess_maps_the_square(run, domain):
    with rasterio.open(run / domain / "predict" / f"{domain}_nin_pred_raw.tif") as src:
        footprint = shapely.box(*src.bounds)
    aoi = shapely.union_all(
        gpd.read_file(f"{ROOT}/data/{domain}/postprocess/zones/{domain}_overgangssone.gpkg").geometry
    )
    gdf = gpd.read_file(run / domain / f"{domain}.gpkg")
    assert gdf.crs.to_epsg() == 25833 and len(gdf) > 0
    assert gdf.area.sum() == pytest.approx(footprint.intersection(aoi).area, rel=1e-5)  # no gaps, no overlaps
    burned = gdf.metode_klassifisering == "brent"
    assert (gdf.metode_klassifisering[~burned] == "predikert").all()
    assert (gdf.nin_kode_fkid[burned] == "NA-F").all()  # the shipped burn layer holds only the sea (lavland)
    assert gdf.nk_fragment_fid.is_unique and gdf.usikkerhet.between(0, 100).all()
    assert (run / domain / f"{domain}.qml").exists()


@pytest.mark.parametrize("domain", SQUARES)
def test_after_steps_write_the_delivery_files(run, domain):
    final = gpd.read_file(run / domain / "delivery" / f"{domain}_nosea_zonemask.gpkg")
    assert 0 < len(final) <= len(gpd.read_file(run / domain / f"{domain}.gpkg"))
    land = gpd.read_file(f"{ROOT}/data/{domain}/postprocess/land_mask_osm.gpkg").union_all()
    # the burned sea is removed, the map ends at the coast (up to the 1 m pixel edges along it)
    assert final.difference(land).area.sum() < 1e-4 * final.area.sum()
    assert list((run / domain / "delivery" / "fylker").glob(f"{domain}_nosea_zonemask_*.gpkg"))


def test_postprocess_lm_splits_the_fjell_map(run):
    hovedtype = gpd.read_file(run / "fjell" / "fjell.gpkg")
    for name in ("fjell_lm", "fjell_lm_konservativ"):
        path = run / "fjell" / f"{name}.gpkg"
        assert [layer for layer, _ in pyogrio.list_layers(path) if layer != "layer_styles"] == LM_LAYERS
        for layer in LM_LAYERS:
            lm = gpd.read_file(path, layer=layer)
            assert len(lm) > 0 and set(lm.nk_fid) <= set(hovedtype.nk_fid)
            assert lm.area.sum() == pytest.approx(hovedtype.area.sum(), rel=1e-4)
