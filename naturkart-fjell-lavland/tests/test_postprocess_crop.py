"""The fjell postprocess runs end to end on the crop in data/fjell/postprocess with configs/postprocess/fjell.yaml.

A small synthetic probability raster on the crop's 1 m grid stands in for the `naturkart predict` output, so no
model is needed; everything else (rule rasters, burn layer, 5 km tiles, 1 km grid, fylker, AOI) is read from the
crop as the delivered run read the countrywide layers, and the output carries the delivered map's columns.
"""

from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
import rasterio
import shapely
from click.testing import CliRunner
from rasterio.transform import from_origin

from naturkart.cli import cli

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "configs/postprocess/fjell.yaml"
BOX = (510750, 7381250, 513250, 7383750)  # the crop, EPSG:25833
# the delivered fjell map's columns, in order
COLUMNS = [
    "band_id",
    "sannsynlighet",
    "kandidat-2_kode_fkid",
    "kandidat-2_sannsynlighet",
    "kandidat-3_kode_fkid",
    "kandidat-3_sannsynlighet",
    "p_NA-F",
    "p_NA-IA01",
    "p_NA-TA01",
    "p_NA-TA03",
    "p_NA-TA04",
    "p_NA-TC08",
    "p_NA-TD01",
    "p_NA-TD03",
    "p_NA-TD06",
    "p_NA-TE02",
    "p_NA-TE03+NA-TE08",
    "p_NA-TE05+NA-VE01",
    "p_NA-TG01",
    "p_NA-VA01",
    "p_NA-VC04",
    "usikkerhet",
    "metode_klassifisering",
    "grunnkart_kode",
    "nin_kode_fkid",
    "nin_type",
    "fylkesnummer",
    "rute_fkid",
    "rute_grense",
    "sammensatt",
    "sammensatt_areal",
    "sammensatt_andel",
    "sammensatt_typer",
    "sammensatt_antall",
    "modell_avvik_areal",
    "modell_avvik_klasser",
    "redusert_grunnkart_typer",
    "redusert",
    "redusert_andel",
    "tile_id",
    "area_m2",
    "opphav_kode",
    "nk_fid",
    "nk_fragment_fid",
    "metode_sannsynlighet",
    "metode_usikkerhet",
]


def _write(path: Path, data: np.ndarray, x0: float, y1: float) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[2],
        height=data.shape[1],
        count=data.shape[0],
        dtype="uint8",
        crs="EPSG:25833",
        transform=from_origin(x0, y1, 1, 1),
        nodata=255,
    ) as dst:
        dst.write(data)


@pytest.mark.skipif(not (ROOT / "data/fjell/postprocess").is_dir(), reason="no fjell crop in data/")
def test_postprocess_runs_on_the_fjell_crop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)  # the config's paths are relative to the repository root
    x0, y1, n = 511600, 7382800, 400  # 400 m square inside the box, on its 1 m grid
    probs = np.zeros((15, n, n), np.uint8)  # band order = the fjell class system
    probs[5, :, : n // 2], probs[3, :, : n // 2] = 70, 30  # west: NA-TC08 snøleie over NA-TA03 hei
    probs[12, :, n // 2 :], probs[14, :, n // 2 :] = 80, 20  # east: NA-TG01 nakne løsmasser over NA-VC04
    probs[:, 150:250, 150:250] = 0
    probs[2, 150:250, 150:250] = 100  # a 1 ha block of NA-TA01 nakent berg across the middle
    _write(tmp_path / "pred_raw.tif", probs, x0, y1)
    _write(tmp_path / "pred_scaled_mi.tif", np.full((1, n, n), 10, np.uint8), x0, y1)

    out = tmp_path / "fjell.gpkg"
    args = ["postprocess", "--config", CONFIG, "--raster", str(tmp_path / "pred_raw.tif")]
    args += ["--output-dir", str(tmp_path / "pp"), "--output", str(out), "--workers", "1"]
    args += ["--polygon-mean", f"usikkerhet={tmp_path / 'pred_scaled_mi.tif'}"]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output

    info = pyogrio.read_info(out)
    assert list(info["fields"]) == COLUMNS
    assert pyogrio.list_layers(out)[0][0] == "polygons"
    gdf = gpd.read_file(out)
    assert gdf.crs.to_epsg() == 25833 and len(gdf) > 0
    assert shapely.box(x0, y1 - n, x0 + n, y1).buffer(1e-6).contains(gdf.union_all())
    assert gdf.area.sum() == pytest.approx(n * n, rel=1e-6)  # every pixel lies in the AOI
    assert {"NA-TC08", "NA-TG01", "NA-TA01"} <= set(gdf.nin_kode_fkid)
    assert set(gdf.metode_klassifisering) <= {"predikert", "brent"}
    assert (gdf.opphav_kode == "NKF").all() and gdf.nk_fid.str.fullmatch(r"NKF-\d{10}").all()
    assert all(re.fullmatch(rf"{f}-\d{{5}}", p) for f, p in zip(gdf.nk_fid, gdf.nk_fragment_fid))
    assert gdf.nk_fragment_fid.is_unique
    assert (gdf.usikkerhet == 10).all()
    assert np.allclose(gdf.area_m2, gdf.area)
