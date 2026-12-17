"""Contract tests for the LM post-processing (``naturkart postprocess-lm``).

Rules and choices (``naturkart.postprocess.lm``): the allowed levels from
hovedtype, zone and LM-combination rules, the ``_metode`` columns, the combined
probability, the LM raster forms and the majority zone.

Sub-polygons (``naturkart.postprocess.lm_subpolygons``): sieve and smoothing
within polygons, the pieces per variable, the merged version, the QGIS styles
and the CLI (--config, resume, parts on a tile edge).
"""

from __future__ import annotations

import json
import sqlite3
import xml.etree.ElementTree as ET

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import pytest
import rasterio
import shapely
import yaml
from click.testing import CliRunner
from rasterio.transform import from_origin

from naturkart.postprocess.cli import main
from naturkart.postprocess.io import write_gpkg_layers
from naturkart.postprocess.lm import (
    METHOD_BIOKLIM,
    METHOD_DROPPED_SV,
    METHOD_HOVEDTYPE,
    METHOD_MODEL,
    METHOD_NO_DATA,
    VARIABLES,
    CombinedProb,
    LMRules,
    MergedLMRules,
    band_names,
    decide,
    lm_level_probs,
    lm_rasters,
    majority_zone,
    read_lm,
    zone_histograms,
)
from naturkart.postprocess.lm_subpolygons import (
    LAYERS,
    PARENT_FID,
    SubpolygonConfig,
    _absorb_slivers,
    layer_styles,
    polygon_table,
    run_lm_subpolygon_tile,
    run_zone_tile,
    sieve,
    smooth_within,
)

RECIPE = {
    "target": {
        "variables": {
            "LM-VM": {
                "levels": [["0", "a"], ["b", "c"], ["z"]],
                "implied_by_hovedtype": {"z": ["NA-V*"]},
                "not_applicable_to": ["NA-TA01"],
            },
            "LM-KI": {
                "levels": [["0", "a", "b", "c"], ["d", "e", "y"]],
                "implied_by_hovedtype": {"0|a|b|c": ["NA-T*"]},
            },
            "LM-UF": {
                "levels": [["b", "c"], ["d", "e"], ["f", "g"], ["h"]],
                "implied_by_hovedtype": {"h": ["NA-TD06"]},
                "not_applicable_to": ["NA-TA01", "NA-V*"],
            },
            "LM-SV": {
                "levels": [["0"], ["a", "b"], ["c", "d"], ["e", "f", "g"], ["y"]],
                "implied_by_hovedtype": {"0": ["NA-TA03", "NA-TD06"]},
            },
        }
    }
}

CSV = """matrix,hovedtype,zone,variabel,level,allowed,basis,n_labels
hovedtype_zone,NA-TA01,LA,,,1,x,0
hovedtype_zone,NA-TA03,LA,,,1,x,0
hovedtype_zone,NA-TA03,HA,,,0,x,0
hovedtype_zone,NA-TC08,LA,,,1,x,0
hovedtype_zone,NA-TC08,HA,,,1,x,0
hovedtype_zone,NA-TD06,LA,,,1,x,0
hovedtype_zone,NA-VA01,LA,,,,x,0
hovedtype_zone,NA-VC04,LA,,,1,x,0
hovedtype_zone,NA-IA01,LA,,,1,x,0
hovedtype_zone,NA-TC08+NA-VA01,LA,,,1,x,0
lm_given_hovedtype_zone,NA-TA03,LA,LM-UF,h,0,x,0
lm_given_hovedtype_zone,NA-TA03,MA,LM-UF,fg,0,x,0
lm_given_hovedtype_zone,NA-TC08,MA,LM-SV,0,0,x,0
lm_given_hovedtype_zone,NA-TC08,HA,LM-SV,0,0,x,0
lm_given_hovedtype_zone,NA-TC08,HA,LM-SV,ab,0,x,0
lm_given_hovedtype_zone,NA-TC08,HA,LM-SV,cd,0,x,0
lm_given_hovedtype_zone,NA-TC08,HA,LM-SV,y,0,x,0
lm_given_hovedtype_zone,NA-TA01,*,LM-SV,y,0,x,0
lm_given_hovedtype_zone,NA-TA03,*,LM-SV,y,0,x,0
lm_given_hovedtype_zone,NA-TC08,*,LM-SV,y,0,x,0
lm_given_hovedtype_zone,NA-TD06,*,LM-SV,y,0,x,0
lm_given_hovedtype_zone,NA-VA01,*,LM-SV,y,0,x,0
lm_given_hovedtype_zone,NA-VC04,*,LM-SV,y,0,x,0
lm_given_hovedtype_zone,NA-TA01,*,LM-VM,z,0,x,0
lm_given_hovedtype_zone,NA-TA03,*,LM-VM,z,0,x,0
lm_given_hovedtype_zone,NA-TC08,*,LM-VM,z,0,x,0
lm_given_hovedtype_zone,NA-TD06,*,LM-VM,z,0,x,0
lm_given_hovedtype_zone,NA-IA01,*,LM-VM,z,0,x,0
lm_given_hovedtype_zone,NA-TC08+NA-VA01,*,LM-VM,z,0,x,0
lm_pair,*,*,LM-VM|LM-UF,bc|fg,0,x,0
lm_pair,*,*,LM-VM|LM-KI,bc|dey,0,x,0
"""


@pytest.fixture
def rules(tmp_path):
    (tmp_path / "rules.csv").write_text(CSV)
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(RECIPE))
    return LMRules.load(tmp_path / "rules.csv", tmp_path / "recipe.yaml")


# ------------------------------------------------------------ rules, choices
def test_allowed_levels(rules):
    ta03 = rules.allowed("NA-TA03", "e")  # e = LA
    assert ta03["LM-SV"].tolist() == [True, False, False, False, False]  # implied 0
    assert ta03["LM-UF"].tolist() == [True, True, True, False]  # h forbidden in LA
    assert rules.allowed("NA-TA03", None)["LM-UF"].all()  # no zone: zone rules off
    assert rules.allowed("NA-TC08", "g")["LM-SV"].tolist() == [
        False,
        False,
        False,
        True,
        False,
    ]
    assert rules.allowed("NA-TA01", "e")["LM-VM"] is None
    assert not rules.allowed("NA-TC08", "e")["LM-SV"][4]  # SV y only on IA01
    assert rules.allowed("NA-IA01", "e")["LM-SV"][4]
    assert not rules.allowed("NA-TC08", "e")["LM-VM"][2]  # VM z only on NA-V*
    assert rules.allowed("NA-VA01", "e")["LM-VM"].tolist() == [False, False, True]


def test_merged_code_is_union_and_unknown_types_get_nothing(rules):
    merged = rules.allowed("NA-TD06+NA-TC08", "e")
    assert merged["LM-UF"].tolist() == [True, True, True, True]  # TD06 h | TC08 all
    assert rules.allowed("NA-F", "e") is None
    assert rules.allowed("NA-TM01 + NA-TM03", "e") is None
    assert rules.allowed(None, "e") is None
    # a merged code with its own CSV rows is not split: no VM z from VA01
    for kode in ("NA-TC08+NA-VA01", "NA-TC08 + NA-VA01"):
        assert rules.allowed(kode, "e")["LM-VM"].tolist() == [True, True, False]
    assert rules.allowed("NA-VA01+NA-TC08", "e")["LM-VM"].all()  # no rows: union


def test_zone_conflict(rules):
    assert rules.zone_conflict("NA-TA03", "g") is True
    assert rules.zone_conflict("NA-TA03", "e") is False
    assert rules.zone_conflict("NA-VA01", "e") is False  # open cell = allowed
    assert rules.zone_conflict("NA-TA03", None) is None


def _inputs(rules, kodes, zones, probs):
    n = len(kodes)
    allowed = {v: np.zeros((n, len(rules.levels[v])), bool) for v in VARIABLES}
    allowed_ht = {v: np.zeros_like(allowed[v]) for v in VARIABLES}
    applicable = {v: np.zeros(n, bool) for v in VARIABLES}
    for i, (k, z) in enumerate(zip(kodes, zones, strict=True)):
        a, a_ht = rules.allowed(k, z), rules.allowed(k, None)
        for v in VARIABLES:
            if a is not None and a[v] is not None:
                allowed[v][i], allowed_ht[v][i], applicable[v][i] = a[v], a_ht[v], True
    return probs, allowed, applicable, allowed_ht, rules


def _probs(n, **fixed):
    p = {
        "LM-VM": np.tile([0.2, 0.5, 0.3], (n, 1)),
        "LM-KI": np.tile([0.4, 0.6], (n, 1)),
        "LM-UF": np.tile([0.1, 0.2, 0.6, 0.1], (n, 1)),
        "LM-SV": np.tile([0.7, 0.1, 0.1, 0.05, 0.05], (n, 1)),
    }
    p.update({k: np.tile(v, (n, 1)) for k, v in fixed.items()})
    return p


def test_pair_rules_choose_best_allowed_combination(rules):
    # TC08 in LA: model prefers VM bc, KI dey, UF fg, all individually allowed,
    # but bc|fg and bc|dey are forbidden; best allowed combination wins
    out = decide(*_inputs(rules, ["NA-TC08"], ["e"], _probs(1)))
    vm, ki, uf = (out[f"nkf_lm-{v}"].iloc[0] for v in ("vm", "ki", "uf"))
    assert not (vm == 1 and uf == 2) and not (vm == 1 and ki == 1)
    assert out["nkf_lm-vm_modell"].iloc[0] == 1  # unconstrained choice kept
    # VM 0a (.2) with UF fg (.6) beats VM bc (.5) with UF de (.2)
    assert (vm, uf) == (0, 2)
    assert out["nkf_lm-vm_metode"].iloc[0] == "NKF_LM_modell_endret_av_ugyldig_LM-kombinasjon"
    assert out["nkf_lm-uf_metode"].iloc[0] == METHOD_MODEL


def test_uf_dropped_where_sv_not_zero(rules):
    p = _probs(1, **{"LM-SV": [0.1, 0.7, 0.1, 0.05, 0.05]})
    out = decide(*_inputs(rules, ["NA-TC08"], ["e"], p))
    assert out["nkf_lm-sv"].iloc[0] == 1
    assert out["nkf_lm-uf"].isna().iloc[0]


def test_methods_and_no_pixels(rules):
    nan = _probs(3)
    for v in VARIABLES:
        nan[v][1:] = np.nan  # polygons 1 and 2 have no model pixels
    out = decide(*_inputs(rules, ["NA-TA03", "NA-TD06", "NA-TA03"], ["e", "e", "e"], nan))
    # TA03: SV fixed by the hovedtype, UF an open model choice
    assert out["nkf_lm-sv_metode"].iloc[0] == METHOD_HOVEDTYPE
    assert out["nkf_lm-uf_metode"].iloc[0] == METHOD_MODEL
    # without pixels: rule-fixed TD06 UF h is delivered, TA03's open UF is not
    assert out["nkf_lm-uf"].iloc[1] == 3 and np.isnan(out["nkf_lm-uf_sannsynlighet"].iloc[1])
    assert out["nkf_lm-uf"].isna().iloc[2] and out["nkf_lm-sv"].iloc[2] == 0
    # a zone rule leaving one level is labelled as such
    tc08_ha = decide(*_inputs(rules, ["NA-TC08"], ["g"], _probs(1)))
    assert tc08_ha["nkf_lm-sv"].iloc[0] == 3
    assert tc08_ha["nkf_lm-sv_metode"].iloc[0] == METHOD_BIOKLIM


def test_merged_levels(rules):
    merged = MergedLMRules(
        rules,
        {"LM-VM": [["0a", "bc"]], "LM-UF": [["de", "fg"]], "LM-SV": [["ab", "cd"]]},
    )
    assert merged.levels["LM-VM"] == ["0abc", "z"]
    assert merged.levels["LM-UF"] == ["bc", "defg", "h"]
    assert merged.levels["LM-SV"] == ["0", "abcd", "efg", "y"]
    # bc|fg is forbidden but 0a|de is not, so 0abc|defg stays allowed
    assert ("LM-VM", "0abc", "LM-UF", "defg") not in merged.pairs
    assert merged.allowed("NA-TA03", "e")["LM-UF"].tolist() == [True, True, False]
    p = merged.merge_probs({"LM-SV": np.array([[0.4, 0.3, 0.3, 0, 0]])})
    np.testing.assert_allclose(p["LM-SV"], [[0.4, 0.6, 0, 0]])
    with pytest.raises(ValueError, match="adjacent"):
        MergedLMRules(rules, {"LM-SV": [["0", "cd"]]})


def test_method_codes(rules):
    vm = [0.8, 0.15, 0.05]
    p = _probs(6, **{"LM-VM": vm, "LM-UF": [0.1, 0.2, 0.3, 0.4]})
    p["LM-SV"][1] = [0.1, 0.6, 0.1, 0.1, 0.1]
    p["LM-SV"][2] = [0.1, 0.1, 0.1, 0.1, 0.6]
    p["LM-UF"][4] = [0.1, 0.3, 0.6, 0.0]
    p["LM-VM"][5] = [0.1, 0.6, 0.3]
    p["LM-UF"][5] = [0.1, 0.2, 0.6, 0.1]
    for v in VARIABLES:
        p[v][3] = np.nan  # no model pixels
    kodes = ["NA-TA03", "NA-TC08", "NA-TC08", "NA-TA03", "NA-TA03", "NA-TC08"]
    zones = ["e", "g", "e", "e", "f", "e"]  # e LA, g HA, f MA
    out = decide(*_inputs(rules, kodes, zones, p))
    m = {v: out[f"nkf_lm-{v}_metode"].tolist() for v in ("vm", "ki", "uf", "sv")}
    ch = "NKF_LM_modell_endret_av_"
    # 0 TA03 LA: UF model h, forbidden in LA -> zone; SV fixed 0; VM 0a kept
    assert m["uf"][0] == ch + "bioklimsone"
    assert m["sv"][0] == METHOD_HOVEDTYPE and m["vm"][0] == METHOD_MODEL
    assert m["ki"][0] == METHOD_HOVEDTYPE  # NA-T* -> KI 0abc
    # 1 TC08 HA: zone leaves SV efg only; UF left out (SV not 0)
    assert m["sv"][1] == METHOD_BIOKLIM and m["uf"][1] == METHOD_DROPPED_SV
    assert out["nkf_lm-uf_modell"].iloc[1] == 3  # model's UF choice still shown
    # 2 TC08 LA: SV model y, forbidden for TC08 -> hovedtype
    assert m["sv"][2] == ch + "hovedtype"
    # 3 no pixels: open choices left out, rule-fixed values delivered
    assert m["uf"][3] == METHOD_NO_DATA and m["sv"][3] == METHOD_HOVEDTYPE
    # 4 TA03 MA: UF model fg, forbidden in MA (test rules) -> de
    assert m["uf"][4] == ch + "bioklimsone"
    # 5 TC08 LA: VM bc (.6) + UF fg is invalid; bc+de (.12) beats 0a+fg (.06)
    assert out["nkf_lm-vm"].iloc[5] == 1 and out["nkf_lm-uf"].iloc[5] != 2
    assert m["uf"][5] == ch + "ugyldig_LM-kombinasjon"


def test_both_hovedtype_and_zone(rules):
    # TC08 MA: model SV y (forbidden for TC08); the best level under the
    # hovedtype rules, 0, is forbidden in MA (test rules) -> ab
    p = _probs(1, **{"LM-SV": [0.3, 0.1, 0.05, 0.05, 0.5]})
    out = decide(*_inputs(rules, ["NA-TC08"], ["f"], p))
    assert out["nkf_lm-sv"].iloc[0] == 1
    assert out["nkf_lm-sv_metode"].iloc[0] == "NKF_LM_modell_endret_av_hovedtype_og_bioklimsone"


def test_combined_probability(rules):
    classes = ["NA-TA03", "NA-TC08"]
    ones = {"hovedtype": 1.0, **dict.fromkeys(VARIABLES, 1.0)}
    p = _probs(3, **{"LM-SV": [0.4, 0.3, 0.2, 0.05, 0.05]})
    kodes = ["NA-TC08"] * 3
    zones = ["e"] * 3
    gdf = pd.DataFrame(
        {
            "p_NA-TA03": [50, 50, 0],
            "p_NA-TC08": [50, 50, 0],
            "metode_klassifisering": ["predikert", "brent", "predikert"],
        }
    )
    comb = CombinedProb(classes, ones)
    p_ht = comb.hovedtype_probs(gdf)
    # burned in / no hovedtype probabilities: the delivered hovedtype is given
    assert np.isnan(p_ht[1:]).all() and p_ht[0].tolist() == [0.5, 0.5]
    out = comb.level_probs(rules, p_ht, kodes, zones, p)
    pi = {v: p[v][0] for v in VARIABLES}
    given = lm_level_probs(rules, "NA-TC08", "e", pi)
    for v in VARIABLES:
        np.testing.assert_allclose(out[v].sum(axis=1), 1.0)
        np.testing.assert_allclose(out[v][1], given[v], atol=1e-6)
        # mixture over the hovedtypes, with each one's rules
        want = np.mean([lm_level_probs(rules, h, "e", pi)[v] for h in classes], axis=0)
        np.testing.assert_allclose(out[v][0], want, atol=1e-6)
    # UF only where SV is 0: its "no value" share is P(SV not 0)
    q = (p["LM-SV"][1] + 1e-6) * rules.allowed("NA-TC08", "e")["LM-SV"]
    np.testing.assert_allclose(out["LM-UF"][1][-1], 1 - q[0] / q.sum(), atol=1e-6)
    # temperature: p^(1/T) renormalised before the rules
    t2 = CombinedProb(classes, {**ones, "LM-SV": 2.0})
    out2 = t2.level_probs(rules, p_ht, kodes, zones, p)
    x = np.sqrt(p["LM-SV"][1]) * rules.allowed("NA-TC08", "e")["LM-SV"]
    np.testing.assert_allclose(out2["LM-SV"][1][:-1], x / x.sum(), atol=1e-3)


# ----------------------------------------------------------- rasters, zones
def _write(path, bands, nodata=255, transform=None, descriptions=None):
    data = np.stack(bands).astype(np.uint8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[2],
        height=data.shape[1],
        count=len(data),
        dtype="uint8",
        nodata=nodata,
        crs="EPSG:25833",
        transform=transform or from_origin(0, 41, 1, 1),
    ) as dst:
        dst.write(data)
        for i, d in enumerate(descriptions or []):
            dst.set_band_description(i + 1, d)
    return str(path)


def test_lm_raster_bands_and_zone_histograms(tmp_path, rules):
    # 14 bands, band b = 10 * b; one nodata pixel
    bands = [np.full((10, 10), 10 * b) for b in range(1, 15)]
    bands[0][0, 0] = 255
    t = from_origin(0, 10, 1, 1)
    stack = _write(tmp_path / "lm.tif", bands, transform=t)
    rasters = lm_rasters(tmp_path / "lm.tif", rules.levels)
    assert [b for v in VARIABLES for b in rasters[v][1]] == list(range(1, 15))
    p = read_lm(rasters, rasterio.windows.Window(-2, 0, 12, 10))  # past the edge
    assert p["LM-VM"].shape == (3, 10, 12) and p["LM-SV"].shape == (5, 10, 12)
    np.testing.assert_allclose(p["LM-KI"][:, 5, 5], [0.4, 0.5], atol=1e-6)
    assert np.isnan(p["LM-VM"][:, 0, 2]).all() and np.isnan(p["LM-SV"][:, :, 0]).all()
    # band names, where set, must be the expected ones
    named = _write(tmp_path / "named.tif", bands, transform=t, descriptions=band_names(rules.levels))
    assert lm_rasters(named, rules.levels) == {
        v: (str((tmp_path / "named.tif").resolve()), b) for v, (_, b) in rasters.items()
    }
    _write(tmp_path / "bad.tif", bands, transform=t, descriptions=["x"] * 14)
    with pytest.raises(ValueError, match="expected"):
        lm_rasters(tmp_path / "bad.tif", rules.levels)
    with pytest.raises(ValueError, match="bands"):
        lm_rasters(_write(tmp_path / "few.tif", bands[:3], transform=t), rules.levels)

    # majority zone of each polygon's own pixels (left: 15 px MA, 35 px LA)
    zones = np.full((10, 10), 5)
    zones[:3, :5] = 6
    zones[:, 5:] = 7
    zone_path = _write(tmp_path / "zones.tif", [zones], nodata=0, transform=t)
    geoms = np.array([shapely.box(0, 0, 5, 10), shapely.box(5, 0, 10, 10)])
    hist = zone_histograms(geoms, stack, zone_path, (0, 0, 10, 10))
    assert hist[0, 4] == 35 and hist[0, 5] == 15 and hist[1, 6] == 50
    assert majority_zone(hist).tolist() == [5, 7]


# --------------------------------------------------------------- raster ops
def test_sieve_stays_within_regions():
    region = np.ones((20, 20), np.int64)
    region[:, 10:] = 2
    cls = np.zeros((20, 20), np.int16)
    cls[:, 10:] = 1
    cls[5:8, 10:13] = 0  # speck in region 2 bordering region 1's class 0
    cls[12:15, 3:6] = 1  # speck inside region 1
    cls[0, 0] = -1  # no data
    out = sieve(cls, region, 20, 3)
    assert (out[:, :10] == 0).all() and (out[:, 10:] == 1).all()
    # above the minimum area nothing changes
    np.testing.assert_array_equal(sieve(cls, region, 5, 3)[5:8, 10:13], 0)


def test_separate_small_blob_takes_main_level():
    region = np.zeros((10, 10), np.int64)
    region[:, :6] = 1
    region[0:2, 8:10] = 1  # same region, not connected
    cls = np.where(region > 0, 0, -1).astype(np.int16)
    cls[0:2, 8:10] = 1
    out = sieve(cls, region, 10, 3)
    assert (out[0:2, 8:10] == 0).all()


def test_slivers_join_their_longest_border_neighbour():
    # part 0: two 5 x 10 halves and a flat triangle on the left half's top
    # edge (no vertices of the left half at its base corners); a near-zero
    # spike touching the right half at a point only (cannot be joined);
    # part 1: a tiny part with one piece
    left, right = shapely.box(0, 0, 5, 10), shapely.box(5, 0, 10, 10)
    sliver = shapely.Polygon([(1, 10), (4.9, 10), (3, 10.002)])
    spike = shapely.Polygon([(10, 2), (10.001, 2.5), (10.001, 2.501)])
    tiny = shapely.box(20, 0, 20.01, 0.01)
    d = pd.DataFrame(
        {
            "part": [0, 0, 0, 0, 1],
            "level": [0, 1, 2, 2, 0],
            "geometry": [left, right, sliver, spike, tiny],
        }
    )
    out = _absorb_slivers(d)
    assert out.level.tolist() == [0, 1, 0]
    assert shapely.get_type_id(out.geometry.values).tolist() == [3, 3, 3]
    assert shapely.area(out.geometry.iat[0]) == pytest.approx(50 + sliver.area)
    assert out.geometry.iat[1].equals(right)
    assert out.geometry.iat[2].equals(tiny)


def test_smoothing_does_not_cross_hovedtypes():
    kode = np.ones((30, 30), np.int64)
    kode[:, 15:] = 2
    p = np.zeros((1, 30, 30), np.float32)
    p[0, :, 15:] = 1.0
    p[0, 3, 3] = np.nan  # gap: filled from its own hovedtype
    out = smooth_within(p, kode, 3.0)
    np.testing.assert_allclose(out[0, :, :15], 0.0, atol=1e-6)
    np.testing.assert_allclose(out[0, :, 15:], 1.0, atol=1e-6)


# ---------------------------------------------------------------------- tile
@pytest.fixture
def tile(tmp_path):
    """60 x 41 m at 1 m. A: TC08 (0-40), SV 0 left / ab right with a cd speck
    and a 12 x 12 m cd patch (a hole in the SV 0 piece), UF de; B: TA03
    (40-60), SV fixed 0, UF fg; C: TC08 sliver too thin for a pixel centre.
    One raster per variable in tmp_path/pred."""
    h, w = 41, 60

    def const(*vals):
        return [np.full((h, w), v) for v in vals]

    sv = const(0, 0, 0, 0, 0)
    sv[0][:, :20], sv[1][:, :20] = 80, 10  # SV 0
    sv[0][:, 20:], sv[1][:, 20:] = 10, 80  # SV ab
    sv[2][:, 20:] = 10
    sv[2][10:13, 5:8], sv[0][10:13, 5:8] = 90, 5  # 9 px speck of SV cd
    sv[2][22:34, 4:16], sv[0][22:34, 4:16] = 90, 5  # 144 px patch of SV cd
    sv[3][:], sv[4][:] = 5, 5
    uf = const(10, 60, 20, 10)
    uf[1][:, 40:], uf[2][:, 40:] = 10, 70  # UF fg in B
    pred = tmp_path / "pred"
    pred.mkdir()
    bands = {"LM-VM": const(70, 20, 10), "LM-KI": const(90, 10), "LM-UF": uf, "LM-SV": sv}
    for v, b in bands.items():
        _write(pred / f"x_lm_{v[3:].lower()}_pred_raw.tif", b)
    parts = gpd.GeoDataFrame(
        {
            "nin_kode": ["NA-TC08", "NA-TA03", "NA-TC08"],
            "kilde": ["prediction"] * 3,
            "rute_fkid": ["x"] * 3,
        },
        geometry=[
            shapely.box(0, 0, 40, 40),
            shapely.box(40, 0, 60, 40),
            shapely.box(0, 40, 60, 40.3),
        ],
        crs="EPSG:25833",
    )
    path = tmp_path / "parents.gpkg"
    pyogrio.write_dataframe(parts, path, layer="polygons")
    zones = _write(tmp_path / "zones.tif", [np.full((h, w), 5)], nodata=0)  # LA = e
    return str(path), pred, parts, zones, bands


def _with_polygon_table(cfg, rules, core, tmp_path):
    """Pass 0 (zone tile + polygon table), as the CLI runs it."""
    run_zone_tile("t", core, cfg, rules, tmp_path / "zones")
    parts = gpd.read_parquet(tmp_path / "zones" / "tile_t.parquet").set_index("fid")
    table = polygon_table(parts, cfg, rules)
    cfg.polygon_table = str(tmp_path / "table.parquet")
    table.reset_index().to_parquet(cfg.polygon_table, index=False)
    return table


def test_polygon_table_groups_by_polygon_id(tmp_path, rules):
    # A: two parts apart from each other (30 px zone e, 20 px zone f) -> one
    # polygon, zone e; B touches A but has its own id; a part without an id
    # is its own polygon
    parts = gpd.GeoDataFrame(
        {
            "nin_kode": ["NA-TC08"] * 4,
            "nk_fid": ["A", "A", "B", None],
            "zone_px_5": [30, 0, 0, 0],
            "zone_px_6": [0, 20, 9, 9],
            **{f"zone_px_{z}": [0] * 4 for z in (1, 2, 3, 4, 7)},
        },
        geometry=[
            shapely.box(994, 0, 1000, 5),
            shapely.box(2000, 0, 2004, 5),
            shapely.box(1000, 0, 1004, 5),
            shapely.box(3000, 0, 3004, 5),
        ],
        index=pd.Index([7, 8, 9, 10], name="fid"),
    )
    cfg = SubpolygonConfig("x", "polygons", "nin_kode", {}, "x", group_column="nk_fid")
    t = polygon_table(parts, cfg, rules)
    g = t["rejoined_polygon"]
    assert g[7] == g[8] and len({g[7], g[9], g[10]}) == 3
    assert t["nkf_rm-so"].tolist() == ["e", "e", "f", "f"]
    # without a group column every part is its own polygon
    t = polygon_table(parts, SubpolygonConfig("x", "polygons", "nin_kode", {}, "x"), rules)
    assert t["rejoined_polygon"].is_unique
    assert t["nkf_rm-so"].tolist() == ["e", "f", "f", "f"]


def test_tile_pieces(tmp_path, rules, tile):
    path, pred, parts, zones, _ = tile
    merged = MergedLMRules(rules, {"LM-SV": [["ab", "cd"]]})
    cfg = SubpolygonConfig(
        polygons=path,
        layer="polygons",
        hovedtype_column="nin_kode",
        rasters=lm_rasters(pred, rules.levels),
        bioklim=zones,
        sigma_m=2.0,
        mmu_m2=100.0,
        margin_m=0.0,
        merged=merged,
    )
    core = shapely.box(0, 0, 60, 41)
    table = _with_polygon_table(cfg, rules, core, tmp_path)
    assert (table["nkf_rm-so"] == "e").all()
    out = tmp_path / "out"
    stats = run_lm_subpolygon_tile("t", core, cfg, rules, out)
    assert stats["parts"] == 3 and stats["pair_conflict_px"] == 0
    lay = {
        (ver, v): gpd.read_parquet(out / ver / name / "tile_t.parquet")
        for ver in ("detailed", "merged")
        for v, name in LAYERS.items()
    }
    fids = parts.index.to_numpy() + 1  # GPKG fids
    for g in lay.values():
        for fid, geom in zip(fids, parts.geometry.values, strict=True):
            mine = g[g[PARENT_FID] == fid].geometry.values
            assert np.isclose(shapely.area(mine).sum(), geom.area)
            assert shapely.equals(shapely.union_all(mine).normalize(), geom.normalize())
        p = g.filter(like="_sannsynlighet").to_numpy(float)
        assert np.nanmin(p) >= 0 and np.nanmax(p) <= 1

    sv = lay["detailed", "LM-SV"]
    a = sv[sv[PARENT_FID] == fids[0]].sort_values("nkf_lm-sv")
    assert a["nkf_lm-sv"].tolist() == [0, 1, 2]  # cd speck gone, patch kept
    assert np.isclose(a.area_m2.sum(), 1600) and np.isclose(a.area_m2.iat[1], 800)
    assert 100 < a.area_m2.iat[2] < 144  # Taubin rounds the square's corners
    hole = a.geometry.iat[0]
    assert shapely.get_num_interior_rings(hole) == 1
    b = sv[sv[PARENT_FID] == fids[1]]
    assert b["nkf_lm-sv"].tolist() == [0]
    assert b["nkf_lm-sv_metode"].tolist() == [METHOD_HOVEDTYPE]

    uf = lay["detailed", "LM-UF"]
    a = uf[uf[PARENT_FID] == fids[0]]
    assert len(a) == 3  # de; no value over SV ab and over the cd patch
    gone = a["nkf_lm-uf"].isna()
    assert a.loc[gone, "nkf_lm-uf_metode"].tolist() == [METHOD_DROPPED_SV] * 2
    assert a.loc[~gone, "nkf_lm-uf"].tolist() == [1]  # de where SV is 0
    np.testing.assert_allclose(a.loc[~gone].geometry.bounds.maxx, 20)
    assert uf[uf[PARENT_FID] == fids[1]]["nkf_lm-uf"].tolist() == [2]  # fg

    # the sliver without pixel centres: one piece, the per-polygon choice
    for g in (sv, uf):
        assert (g[PARENT_FID] == fids[2]).sum() == 1
    assert sv.loc[sv[PARENT_FID] == fids[2], "nkf_lm-sv"].notna().all()

    # merged: SV ab, cd -> abcd; borders are those of the detailed pieces
    msv = lay["merged", "LM-SV"]
    a = msv[msv[PARENT_FID] == fids[0]].sort_values("nkf_lm-sv")
    assert a["nkf_lm-sv"].tolist() == [0, 1, 1] and "p_lm-sv_abcd" in msv
    assert (a["nkf_lm-sv_sannsynlighet"].to_numpy() >= 0).all()
    dsv = sv[sv[PARENT_FID] == fids[0]].sort_values("nkf_lm-sv")
    assert shapely.equals(a.geometry.iat[0], dsv.geometry.iat[0])
    # outlines carry no vertices beyond the part's own and the junctions
    for g in (sv, msv):
        mine = g[g[PARENT_FID] == fids[0]].geometry.values
        on = shapely.dwithin(
            shapely.boundary(parts.geometry.values[0]),
            shapely.points(shapely.get_coordinates(mine)),
            1e-6,
        )
        assert on.sum() <= 4 + 4 * len(mine)


def test_layer_styles_stored_as_qgis_defaults(tmp_path, rules):
    merged = MergedLMRules(rules, {"LM-SV": [["ab", "cd"]]})
    styles = layer_styles(merged)
    sv = ET.fromstring(styles["lm_sv"].split("\n", 1)[1])
    cats = sv.findall(".//category")
    assert sv.find("renderer-v2").get("attr") == "nkf_lm-sv"
    assert [c.get("label") for c in cats] == [
        "0: 0",
        "1: abcd",
        "2: efg",
        "3: y",
        "ingen verdi",
    ]
    assert cats[-1].get("value") == ""  # catch-all: no value
    fills = [sv.find(f".//symbols/symbol[@name='{c.get('symbol')}']/layer/Option") for c in cats[:-1]]
    colors = [sum(map(int, f.find("Option[@name='color']").get("value").split(",")[:3])) for f in fills]
    assert colors == sorted(colors, reverse=True)  # light -> dark in level order
    assert sv.find(".//layer[@class='LinePatternFill']") is not None

    gdf = gpd.GeoDataFrame({"nkf_lm-sv": [0]}, geometry=[shapely.box(0, 0, 1, 1)])
    path = tmp_path / "x.gpkg"
    write_gpkg_layers(dict.fromkeys(LAYERS.values(), gdf), path, styles)
    with sqlite3.connect(path) as con:
        rows = con.execute("SELECT f_table_name, f_geometry_column, useAsDefault FROM layer_styles").fetchall()
    assert sorted(rows) == sorted((n, "geom", 1) for n in LAYERS.values())


# ----------------------------------------------------------------------- CLI
def _cli_inputs(tmp_path, tile):
    _, pred, parts, zones, _ = tile
    parts = parts.assign(
        nin_kode_fkid=parts.nin_kode,
        nk_fid=["NKF-1", "NKF-2", "NKF-3"],
        metode_klassifisering="predikert",
    ).drop(columns=["nin_kode", "kilde"])
    src = tmp_path / "delivery.gpkg"
    pyogrio.write_dataframe(parts, src, layer="polygons")
    tiles = tmp_path / "tiles.gpkg"
    gpd.GeoDataFrame({"tid": ["t"]}, geometry=[shapely.box(0, 0, 60, 41)], crs="EPSG:25833").to_file(tiles)
    return [
        "lm",
        "--hovedtype", str(src),
        "--hovedtype-column", "nin_kode_fkid",
        "--lm-raster", str(pred),
        "--rules", str(tmp_path / "rules.csv"),
        "--recipe", str(tmp_path / "recipe.yaml"),
        "--bioklim", zones,
        "--tiles", str(tiles), "--tile-id-column", "tid",
        "--sigma", "2", "--mmu", "100", "--margin", "0",
        "--group-column", "nk_fid",
        "--keep-column", "nk_fid", "--keep-column", "metode_klassifisering",
        "--merge", "LM-SV=ab+cd",
        "--output-dir", str(tmp_path / "out"),
        "--workers", "1",
    ]  # fmt: skip


def test_cli_config_and_one_lm_raster(tmp_path, rules, tile):
    """The command through --config with the one-raster LM input and the
    combined probability: the same pieces as with one raster per variable,
    one GeoPackage per version with every layer styled."""
    zones, bands = tile[3], tile[4]
    args = _cli_inputs(tmp_path, tile)
    out = tmp_path / "out"
    res = CliRunner().invoke(
        main,
        [*args, "--output", str(out / "lm.gpkg"),
         "--merged-output", str(out / "lm_konservativ.gpkg")],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    for f in ("lm.gpkg", "lm_konservativ.gpkg"):
        layers = sorted(pyogrio.list_layers(out / f)[:, 0])
        assert layers == sorted([*LAYERS.values(), "layer_styles"])
        sv = gpd.read_file(out / f, layer="lm_sv")
        assert {"nk_fid", "metode_klassifisering", "nin_kode_fkid"} <= set(sv)
        assert "kilde" not in sv and "rute_fkid" not in sv
        assert sorted(sv.nk_fid.unique()) == ["NKF-1", "NKF-2", "NKF-3"]
    assert (out / "options.yaml").exists() and (out / "nkf_lm_regler.csv").exists()

    # one 14-band raster, all options from a YAML file, with the combined
    # probability over the hovedtype probabilities
    stack = _write(
        tmp_path / "lm_raw.tif",
        [b for v in VARIABLES for b in bands[v]],
        descriptions=band_names(rules.levels),
    )
    hov = gpd.read_file(tmp_path / "delivery.gpkg", layer="polygons")
    hov["p_NA-TC08"], hov["p_NA-TA03"] = [100, 0, 100], [0, 100, 0]
    pyogrio.write_dataframe(hov, tmp_path / "hovedtype.gpkg", layer="polygons")
    (tmp_path / "t.json").write_text(json.dumps({"hovedtype": 1.0, **dict.fromkeys(VARIABLES, 1.0)}))
    opts = {
        "hovedtype-column": "nin_kode_fkid",
        "rules": str(tmp_path / "rules.csv"),
        "recipe": str(tmp_path / "recipe.yaml"),
        "bioklim": zones,
        "tiles": str(tmp_path / "tiles.gpkg"),
        "tile-id-column": "tid",
        "sigma": 2,
        "mmu": 100,
        "margin": 0,
        "group-column": "nk_fid",
        "keep-column": ["nk_fid", "metode_klassifisering"],
        "merge": ["LM-SV=ab+cd"],
        "temperatures": str(tmp_path / "t.json"),
        "model-source": "metode_klassifisering=predikert",
        "workers": 1,
    }
    (tmp_path / "lm.yaml").write_text(yaml.safe_dump(opts))
    out2 = tmp_path / "out2"
    res = CliRunner().invoke(
        main,
        ["lm", "--config", str(tmp_path / "lm.yaml"), "--lm-raster", stack,
         "--hovedtype", str(tmp_path / "hovedtype.gpkg"),
         "--output-dir", str(out2), "--output", str(out2 / "lm.gpkg"),
         "--merged-output", str(out2 / "lm_konservativ.gpkg")],
    )  # fmt: skip
    assert res.exit_code == 0, res.output
    used = yaml.safe_load((out2 / "options.yaml").read_text())
    assert used["sigma"] == 2 and used["merges"] == ["LM-SV=ab+cd"]
    for f in ("lm.gpkg", "lm_konservativ.gpkg"):
        for layer in LAYERS.values():
            a = gpd.read_file(out / f, layer=layer)
            b = gpd.read_file(out2 / f, layer=layer)
            assert len(a) == len(b)
            assert a.geometry.geom_equals_exact(b.geometry, 1e-9).all()
            v = "nkf_" + layer.replace("_", "-")
            assert a[v].equals(b[v])
            assert b["nkf_lm_sannsynlighet_metode"].dropna().size > 0
    # hovedtype probabilities of 100 % for the delivered type: the same
    # probability as without them
    sv1 = gpd.read_file(out / "lm.gpkg", layer="lm_sv")
    sv2 = gpd.read_file(out2 / "lm.gpkg", layer="lm_sv")
    np.testing.assert_allclose(sv1["nkf_lm-sv_sannsynlighet"], sv2["nkf_lm-sv_sannsynlighet"], atol=2e-3)


def test_cli_missing_column_fails_before_any_tile(tmp_path, rules, tile):
    args = _cli_inputs(tmp_path, tile)
    out = tmp_path / "out"
    res = CliRunner().invoke(
        main,
        [*args, "--keep-column", "kilde", "--output", str(out / "lm.gpkg"),
         "--merged-output", str(out / "lm_konservativ.gpkg")],
    )  # fmt: skip
    assert res.exit_code != 0 and "kilde" in res.output
    assert not (out / "zone_tiles").exists()


def _ok_tile(tile_id, core, cfg, rules, out_dir):
    return {"tile_id": tile_id, "parts": 1}


def _never_tile(tile_id, core, cfg, rules, out_dir):
    raise AssertionError(f"tile {tile_id} run again")


def test_run_lm_tiles_resume_runs_only_missing_tiles(tmp_path):
    from naturkart.postprocess.lm_cli import _run_lm_tiles

    wkb = shapely.box(0, 0, 1, 1).wkb
    jobs = [(_ok_tile, t, wkb, None, None, "") for t in ("a", "b", "c")]
    _run_lm_tiles(jobs[:2], 1, tmp_path)
    done = tmp_path / "tile_stats.done.jsonl"
    assert len(done.read_text().splitlines()) == 2
    # a killed run can leave a torn last line: that tile is run again
    done.write_text(done.read_text() + '{"tile_id": "c", "par')
    mixed = [
        (_never_tile, "a", wkb, None, None, ""),
        (_never_tile, "b", wkb, None, None, ""),
        (_ok_tile, "c", wkb, None, None, ""),
    ]
    res = _run_lm_tiles(mixed, 1, tmp_path, resume=True)
    assert sorted(r["tile_id"] for r in res) == ["a", "b", "c"]
    assert len(done.read_text().splitlines()) == 3
    assert sorted(pd.read_csv(tmp_path / "tile_stats.csv").tile_id) == ["a", "b", "c"]
    # without resume everything runs again
    res = _run_lm_tiles(jobs[:1], 1, tmp_path)
    assert [r["tile_id"] for r in res] == ["a"]
    assert len(done.read_text().splitlines()) == 1


def test_cli_resume(tmp_path, rules, tile, monkeypatch):
    from naturkart.postprocess import lm_cli

    out = tmp_path / "out"
    args = [*_cli_inputs(tmp_path, tile), "--output", str(out / "lm.gpkg"),
            "--merged-output", str(out / "lm_konservativ.gpkg")]  # fmt: skip
    res = CliRunner().invoke(main, args)
    assert res.exit_code == 0, res.output
    first = gpd.read_file(out / "lm.gpkg", layer="lm_sv")

    # other parameters than the run that is continued: refused
    res = CliRunner().invoke(main, [*args, "--mmu", "200", "--resume"])
    assert res.exit_code != 0 and "mmu" in res.output

    # same run: no tile is computed again, the outputs are rebuilt from the tiles
    def boom(*a, **k):
        raise AssertionError("tile run again")

    monkeypatch.setattr(lm_cli, "run_zone_tile", boom)
    monkeypatch.setattr(lm_cli, "run_lm_subpolygon_tile", boom)
    (out / "lm.gpkg").unlink()
    res = CliRunner().invoke(main, [*args, "--resume"])
    assert res.exit_code == 0, res.output
    again = gpd.read_file(out / "lm.gpkg", layer="lm_sv")
    assert len(again) == len(first)


def test_cli_part_on_a_tile_edge_is_made_once(tmp_path, rules, tile):
    """The interior point of part A, (20, 20), lies on the edge between the two
    tiles: both select it in pass 0, one of them owns it. Two workers: the
    tile workers are started clean (spawn)."""
    out = tmp_path / "out"
    args = [*_cli_inputs(tmp_path, tile), "--output", str(out / "lm.gpkg"),
            "--merged-output", str(out / "lm_konservativ.gpkg")]  # fmt: skip
    res = CliRunner().invoke(main, args)
    assert res.exit_code == 0, res.output
    one = gpd.read_file(out / "lm.gpkg", layer="lm_sv")

    gpd.GeoDataFrame(
        {"tid": ["t1", "t2"]},
        geometry=[shapely.box(0, 0, 20, 41), shapely.box(20, 0, 60, 41)],
        crs="EPSG:25833",
    ).to_file(tmp_path / "tiles.gpkg")
    args[args.index("--workers") + 1] = "2"
    out = tmp_path / "out2"
    args[args.index("--output-dir") + 1] = str(out)
    args[args.index("--output") + 1] = str(out / "lm.gpkg")
    args[args.index("--merged-output") + 1] = str(out / "lm_konservativ.gpkg")
    res = CliRunner().invoke(main, args)
    assert res.exit_code == 0, res.output
    zone = pd.concat(gpd.read_parquet(f) for f in (out / "zone_tiles").glob("*.parquet"))
    assert zone.fid.duplicated().sum() == 1  # the case is there
    table = pd.read_parquet(out / "hovedtype_polygons.parquet")
    assert table.fid.is_unique and set(table.owner_tile) == {"t1", "t2"}
    two = gpd.read_file(out / "lm.gpkg", layer="lm_sv")
    assert len(two) == len(one)
    assert two.area.sum() == pytest.approx(one.area.sum())


def test_read_tile_layer_equals_read_parquet_per_file(tmp_path):
    """The tile files of a layer read as Arrow tables give the frame that
    gpd.read_parquet per file and pd.concat give: nullable integers stay, and a
    column that is all empty in one tile (Arrow type 'null' there) is filled."""
    from naturkart.postprocess.lm_cli import _read_tile_layer

    def frame(i, method, conflict):
        n = len(method)
        return gpd.GeoDataFrame(
            {
                "fid": np.arange(n) + 10 * i,
                "nkf_lm-sv": pd.array([i, None, 2][:n], dtype="Int16"),
                "nkf_lm-sv_metode": method,
                "konflikt": conflict,
                "area_m2": np.linspace(1.5, 2.5, n),
            },
            geometry=[shapely.box(i, k, i + 1, k + 1) for k in range(n)],
            crs=25833,
        )

    frames = [
        frame(0, [None, None], [None, None]),
        frame(1, ["modell", None, "regel"], [True, False, None]),
        frame(2, ["regel"], [None]),
    ]
    files = []
    for i, f in enumerate(frames):
        files.append(tmp_path / f"tile_{i}.parquet")
        f.to_parquet(files[-1])
    for order in (files, files[1:] + files[:1], files[:1]):
        old = [gpd.read_parquet(f) for f in order]
        old = gpd.GeoDataFrame(pd.concat(old, ignore_index=True), crs=old[0].crs)
        new = _read_tile_layer(order, threads=2)
        assert new.crs == old.crs and list(new.columns) == list(old.columns)
        assert (new.geometry.to_wkb() == old.geometry.to_wkb()).all()
        pd.testing.assert_frame_equal(
            pd.DataFrame(new.drop(columns="geometry")),
            pd.DataFrame(old.drop(columns="geometry")),
        )
