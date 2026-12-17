"""Fast CPU tests of the inference code: preprocessing, window grid, reads, blending, ensemble maths, and a tiny
end-to-end prediction with random heads (no DINOv3 download)."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
import yaml
from affine import Affine
from rasterio.transform import from_origin
from safetensors.torch import save_file
from shapely.geometry import box

from naturkart.inference.ensemble import Ensemble, entropy
from naturkart.inference.model import Branch, DecoderHead, Model, fuse, load_model, sha256
from naturkart.inference.preprocess import VATBlend, _gradient, log1p_normalize, make_steps, normalize
from naturkart.inference.rasters import RasterInput, _snap, make_windows, output_grid
from naturkart.inference.writer import BlendWriter, blend_weights

CRS = "EPSG:25833"


def test_gradient_equals_torch_gradient():
    f = torch.randn(2, 1, 9, 7)
    assert all(torch.equal(a, b) for a, b in zip(_gradient(f, 1.0), torch.gradient(f, spacing=1.0, dim=(-2, -1))))


def test_vat_flat_and_lit_slopes():
    vat = VATBlend()
    flat = vat(torch.zeros(1, 1, 32, 32))
    # flat ground: hillshade sin(45 deg), sky-view 1, openness 90 deg, slope 0 (worked out by hand)
    hs = math.sin(math.radians(45))
    base = 0.5 + 0.5 * (0.7 * hs + 0.3)
    stretch = (90 - 68) / 25
    expected = 0.5 * (1 - (1 - 2 * (base - 0.5)) * (1 - stretch)) + 0.5 * base
    assert torch.allclose(flat, torch.full_like(flat, expected), atol=1e-6)
    ramp = torch.arange(32.0).repeat(32, 1)[None, None]  # rises to the east: faces west
    assert vat(ramp).mean() > vat(ramp.flip(-1)).mean()  # light from the south-west (azimuth 225)


def test_normalize_log1p_and_steps():
    x = torch.rand(2, 3, 4, 4) * 255
    mean, std = [100.0, 90.0, 80.0], [50.0, 40.0, 30.0]
    assert torch.allclose(
        normalize(x, mean, std), (x - torch.tensor(mean).view(-1, 1, 1)) / torch.tensor(std).view(-1, 1, 1)
    )
    chm = torch.tensor([-5.0, 0.0, 40.0, 100.0])
    assert torch.allclose(log1p_normalize(chm, 40), torch.tensor([0.0, 0.0, 1.0, 1.0]))
    steps = make_steps([{"op": "repeat", "times": 3}, {"op": "normalize", "mean": [0.0] * 3, "std": [2.0] * 3}])
    assert steps(torch.ones(1, 1, 2, 2)).shape == (1, 3, 2, 2)


def test_windows_start_at_west_edge_one_pixel_above_north_edge():
    ref = Affine(1, 0, 1000, 0, -1, 9000)
    area = box(1100, 8000, 1500, 8800)  # 400 x 800 m
    windows = make_windows(area, ref, size=256, stride=192)
    assert windows[0] == (1100, 8801 - 256, 1356, 8801)
    lefts, tops = sorted({w[0] for w in windows}), sorted({w[3] for w in windows}, reverse=True)
    assert lefts == [1100, 1292, 1484] and tops == [8801 - 192 * i for i in range(5)]
    transform, width, height = output_grid(windows, area.bounds, 1.0)
    # the extent snaps outwards with a 1e-6 px tolerance: an exact north edge stays (with the float noise of
    # real rasters it moves up to the window top)
    assert (transform.c, transform.f, width, height) == (1100, 8800, 400, 800)


def test_windows_move_west_and_north_onto_the_embedding_grid():
    ref = Affine(1, 0, 1000, 0, -1, 9000)
    area = box(1105, 8000, 1500, 8790)  # without the grid the first window would start at (1105, 8791)
    windows = make_windows(area, ref, size=256, stride=192, grid=Affine(16, 0, 1004, 0, -16, 9001))
    assert windows[0] == (1100, 8793 - 256, 1356, 8793)  # 1100 = 1004 + 6 x 16, 8793 = 9001 - 13 x 16
    transform, width, height = output_grid(windows, area.bounds, 1.0)
    assert (transform.c, transform.f, width, height) == (1105, 8790, 395, 790)  # the output keeps the area


def test_half_pixel_ties_snap_east_and_north_as_delivered():
    # float noise on either side of an exact half pixel must not change the read: east for columns, north for rows
    assert [_snap(v, up=True) for v in (10.5 - 1e-7, 10.5, 10.5 + 1e-6)] == [11, 11, 11]
    assert [_snap(v, up=False) for v in (10.5 - 1e-7, 10.5, 10.5 + 1e-6)] == [10, 10, 10]
    assert _snap(10.2, up=True) == 10 and _snap(10.7, up=False) == 11 and _snap(9.9999999, up=True) == 10


def test_blend_weights_ramp_and_flat_sides():
    w = blend_weights(8, 8, 2, (False, False, False, False))
    assert w[0, 0] == 0 and w[4, 4] == 1 and np.allclose(w, w.T)
    w = blend_weights(8, 8, 2, (True, False, True, False))
    assert w[0, 0] == 1 and w[-1, -1] == 0


def test_writer_blends_a_constant_back_to_itself(tmp_path):
    # to within one percent point: every window is added as whole hundredths
    transform = from_origin(0, 100, 1, 1)
    groups = [
        {
            "name": "nin_pred",
            "levels": [{"index": i, "code": f"C{i}", "label": "", "color": [i, i, i]} for i in range(3)],
        }
    ]
    writer = BlendWriter(tmp_path, "t", transform, 100, 100, rasterio.crs.CRS.from_user_input(CRS), groups, overlap=8)
    probs = np.array([0.2, 0.3, 0.5], dtype=np.float32)[:, None, None] * np.ones((3, 64, 64), np.float32)
    for x in range(0, 100, 48):
        for y in range(100, 0, -48):
            writer.add(
                (x, y - 64, x + 64, y),
                {"nin_pred": probs, "nin_pred_normalized_entropy": probs[:1], "nin_pred_normalized_mi": probs[:1] * 0},
            )
    paths = {p.name: p for p in writer.finalize()}
    with rasterio.open(paths["t_nin_pred_raw.tif"]) as src:
        diff = src.read().astype(int) - np.array([20, 30, 50])[:, None, None]
        assert np.abs(diff).max() <= 1 and (diff == 0).mean() > 0.95 and src.nodata == 255
    with rasterio.open(paths["t_nin_pred_class.tif"]) as src:
        assert (src.read(1) == 2).all() and src.colormap(1)[1][:3] == (1, 1, 1)
    with rasterio.open(paths["t_nin_pred_scaled_mi.vrt"]) as src:
        assert (src.read(1) == 0).all()


def test_raster_read_nodata_outside_and_upsample(tmp_path):
    path = tmp_path / "ae.tif"
    data = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
    data[:, 0, 0] = -10
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=4,
        height=4,
        count=2,
        dtype="float32",
        crs=CRS,
        transform=from_origin(0, 40, 10, 10),
        nodata=-10,
    ) as dst:
        dst.write(data)
    r = RasterInput(str(path), rasterio.crs.CRS.from_user_input(CRS))
    x, mask = r.read((-10, 20, 10, 40), 2)  # half outside: the left column is nodata
    assert x.shape == (2, 2, 2) and mask[0, :, 0].tolist() == [False, False] and x[:, :, 0].abs().sum() == 0
    assert mask[0, 1, 1] and x[0, 1, 1] == data[0, 1, 0]
    up = RasterInput(str(path), rasterio.crs.CRS.from_user_input(CRS), read_scale=2, upsample=True)
    x, mask = up.read((0, 0, 40, 40), 8)  # nodata is masked after the bilinear upsampling
    assert x.shape == (2, 8, 8) and not mask[0, 0, 0] and mask.sum() == 63


def _tiny_model(n_classes=3, n_heads=2):
    torch.manual_seed(0)
    branches = [Branch("rgb_dino", 16, 8), Branch("ae", 8, 4, pool=8), Branch("rgb", 1, 3)]
    heads = [DecoderHead({16: 8, 8: 4, 1: 3}, [4, 4, 4, 4], n_classes).eval() for _ in range(n_heads)]
    for h in heads:  # non-trivial BatchNorm statistics
        for m in h.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.1, 0.1)
                m.running_var.uniform_(0.5, 1.5)
    spec = {
        "inputs": {
            "rgb": {"bands": 3},
            "rgb_dino": {"bands": 8, "read_scale": 16, "variant_of": "rgb"},
            "ae": {"bands": 4, "read_scale": 8, "upsample": True},
        },
        "preprocessing": {"rgb": [{"op": "normalize", "mean": [100.0] * 3, "std": [50.0] * 3}]},
    }
    return Model(spec, branches, heads, [("nin_pred", n_classes)])


def test_ensemble_mean_entropy_and_mi():
    model = _tiny_model()
    ens = Ensemble(model, {"rgb": 2, "rgb_dino": 2, "ae": 3})
    assert len(ens) == 2 * 2 * 3 and ens.axes == ["rgb", "ae"]
    ones = torch.ones(1, 1, 64, 64, dtype=torch.bool)
    rgb = [torch.rand(1, 3, 64, 64) * 255 for _ in range(2)]
    dino = [torch.randn(1, 8, 4, 4) for _ in range(2)]
    ae = [torch.randn(1, 4, 64, 64) for _ in range(3)]
    gap = ones.clone()
    gap[..., :10] = False  # nodata in the second ortho: filled from the first
    batch = {
        "rgb": [(rgb[0], ones), (rgb[1], gap)],
        "rgb_dino": [(d, ones[..., :4, :4]) for d in dino],
        "ae": [(a, ones) for a in ae],
    }
    out = ens(batch)
    members = []
    for v in range(2):
        x = torch.where(gap, rgb[1], rgb[0]) if v else rgb[0]
        for a in ae:
            feats = fuse(model.branches, [dino[v], torch.nn.functional.avg_pool2d(a, 8), (x - 100) / 50])
            members += [torch.softmax(h(feats), dim=1) for h in model.heads]
    probs = torch.stack(members)
    mean = probs.mean(0)
    assert torch.allclose(out["nin_pred"], mean, atol=1e-6)
    total = entropy(mean)
    assert torch.allclose(out["nin_pred_normalized_entropy"], total / math.log2(3), atol=1e-5)
    mi = total - torch.stack([entropy(p) for p in probs]).mean(0)
    assert torch.allclose(out["nin_pred_normalized_mi"], mi / (total + 1e-8), atol=1e-4)
    assert (out["nin_pred_normalized_mi"] > -1e-5).all()


def test_identical_members_have_no_mutual_information():
    model = _tiny_model(n_heads=1)
    ens = Ensemble(model, {"rgb": 1, "rgb_dino": 1, "ae": 2})
    ones = torch.ones(1, 1, 64, 64, dtype=torch.bool)
    ae = torch.randn(1, 4, 64, 64)
    out = ens(
        {
            "rgb": [(torch.rand(1, 3, 64, 64), ones)],
            "rgb_dino": [(torch.randn(1, 8, 4, 4), ones)],
            "ae": [(ae, ones), (ae.clone(), ones)],
        }
    )
    assert out["nin_pred_normalized_mi"].abs().max() < 1e-5


def _write(path, data, transform, nodata):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[2],
        height=data.shape[1],
        count=data.shape[0],
        dtype=data.dtype,
        crs=CRS,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(data)


def test_end_to_end_tiny_model(tmp_path):
    model = _tiny_model()
    folder = tmp_path / "model"
    folder.mkdir()
    members = []
    for i, head in enumerate(model.heads):
        save_file(head.state_dict(), str(folder / f"h{i}.safetensors"))
        members.append(
            {"name": f"h{i}", "weights": f"h{i}.safetensors", "sha256": sha256(folder / f"h{i}.safetensors")}
        )
    spec = {
        **model.spec,
        "window": {"size": 64, "stride": 48, "resolution": 1.0},
        "branches": [vars(b) for b in model.branches],
        "head": {"decoder_channels": [4, 4, 4, 4]},
        "outputs": [
            {
                "name": "nin_pred",
                "levels": [{"index": i, "code": f"C{i}", "label": "x", "color": [9, 9, 9]} for i in range(3)],
            }
        ],
        "members": members,
    }
    (folder / "model.json").write_text(json.dumps(spec))
    rng = np.random.default_rng(0)
    _write(tmp_path / "rgb.tif", rng.integers(1, 255, (3, 200, 200), dtype=np.uint8), from_origin(0, 200, 1, 1), 0)
    _write(tmp_path / "dino.tif", rng.normal(size=(8, 13, 13)).astype(np.float16), from_origin(0, 200, 16, 16), np.nan)
    _write(tmp_path / "ae.tif", rng.normal(size=(4, 20, 20)).astype(np.float32), from_origin(0, 200, 10, 10), -10)
    (tmp_path / "inputs.yaml").write_text(
        yaml.safe_dump({"rgb": "rgb.tif", "rgb_dino": "dino.tif", "ae": ["ae.tif", "ae.tif"]})
    )
    import geopandas as gpd

    gpd.GeoDataFrame(geometry=[box(0, 50, 120, 199)], crs=CRS).to_file(tmp_path / "aoi.gpkg")
    from naturkart.inference import run_predict

    paths = {p.name: p for p in run_predict(folder, tmp_path / "inputs.yaml", tmp_path / "aoi.gpkg", tmp_path / "out")}
    assert "rgb-ae-ae_alt1_nin_pred_scaled_mi.vrt" in paths
    with rasterio.open(paths["rgb-ae-ae_alt1_nin_pred_raw.tif"]) as src:
        raw = src.read()
        assert src.transform.c == 0 and src.transform.f == 199 and src.shape == (149, 120)
    assert raw.shape[0] == 3 and (np.abs(raw.astype(int).sum(0) - 100) <= 5).all()  # rounding per class and window
    (folder / "h0.safetensors").write_bytes(b"x" + (folder / "h0.safetensors").read_bytes()[1:])
    with pytest.raises(ValueError, match="sha256"):
        load_model(folder)


def _embeddings_script():
    path = Path(__file__).parents[1] / "scripts" / "embeddings" / "make_dino_embeddings.py"
    module_spec = importlib.util.spec_from_file_location("make_dino_embeddings", path)
    mod = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(mod)
    return mod


def test_embedding_mosaic_blends_overlapping_windows():
    mod = _embeddings_script()
    windows = [(x, 1000 - 64 - y, x + 64, 1000 - y) for y in (0, 48) for x in (0, 48)]  # 2 x 2, stride 48
    mosaic = mod.Mosaic(windows, channels=1, scale=1.0, size_px=64, ramp_px=8)
    for i, w in enumerate(windows):
        mosaic.add(w, np.full((1, 64, 64), i, dtype=np.float32))
    m = mosaic.data[0] / mosaic.weight
    assert m.shape == (112, 112) and (mosaic.weight > 0).all()
    assert m[0, 0] == 0 and m[0, 111] == 1 and m[111, 0] == 2 and m[111, 111] == 3  # corners: one window each
    # overlap of the two top windows (columns 48-63): the right one ramps up from 0, the left one down to 0
    assert m[20, 47] == 0 and m[20, 48] == 0 and m[20, 63] == 1 and 0 < m[20, 52] < m[20, 56] < m[20, 60] < 1


def test_embedding_raster_round_trip_through_uint8(tmp_path):
    mod = _embeddings_script()
    rng = np.random.default_rng(0)
    data = rng.normal(size=(3, 8, 8)).astype(np.float32) * [[[1]], [[5]], [[0]]]  # band 3 constant
    mod.write_embedding(tmp_path / "e.tif", data, from_origin(0, 128, 16, 16), CRS, {})
    r = RasterInput(str(tmp_path / "e.tif"), rasterio.crs.CRS.from_user_input(CRS), read_scale=16)
    x, mask = r.read((0, 0, 128, 128), 128)
    step = (data.max(axis=(1, 2)) - data.min(axis=(1, 2))) / 254
    assert mask.all() and (np.abs(x.numpy() - data) <= step[:, None, None] / 2 + 1e-5).all()


def test_writer_stacks_groups_with_band_names_and_vrts(tmp_path):
    groups = [
        {"name": "lm_vm_pred", "levels": [{"index": i, "code": c, "band": f"LM-VM_{c}"} for i, c in enumerate("ab")]},
        {"name": "lm_ki_pred", "levels": [{"index": i, "code": c, "band": f"LM-KI_{c}"} for i, c in enumerate("xyz")]},
    ]
    crs = rasterio.crs.CRS.from_user_input(CRS)
    writer = BlendWriter(tmp_path, "p", from_origin(0, 64, 1, 1), 64, 64, crs, groups, 8, False, "sannsynlighet")
    ones = np.ones((1, 64, 64), np.float32)
    writer.add(
        (0, 0, 64, 64), {"lm_vm_pred": np.concatenate([ones * 0.25, ones * 0.75]), "lm_ki_pred": ones.repeat(3, 0) / 3}
    )
    names = sorted(p.name for p in writer.finalize())
    assert names == ["p_sannsynlighet.tif", "p_sannsynlighet_lm_ki_pred_raw.vrt", "p_sannsynlighet_lm_vm_pred_raw.vrt"]
    with rasterio.open(tmp_path / "p_sannsynlighet.tif") as src:
        assert src.descriptions == ("LM-VM_a", "LM-VM_b", "LM-KI_x", "LM-KI_y", "LM-KI_z")
        assert src.read()[:, 0, 0].tolist() == [25, 75, 33, 33, 33]
    with rasterio.open(tmp_path / "p_sannsynlighet_lm_ki_pred_raw.vrt") as src:
        assert src.count == 3 and (src.read() == 33).all() and src.nodata == 255
