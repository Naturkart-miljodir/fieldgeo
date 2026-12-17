"""Contract tests for the tile-parallel post-processing chain.

Covered: nodata through the raster stages, the burn seam and the MMU (area is
conserved), class exclusion in burn holes, tiled runs against the AOI area,
resolve_overlaps, the lineage columns, polygon statistics, class rules (raster
thresholds, slope, prob: and near: rules), calibration weights, --config, burn-only
and no-touch classes.
"""

from __future__ import annotations

from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
import rasterio.features
import shapely
import shapely.affinity
import yaml
from affine import Affine

from naturkart.postprocess.burn import (
    burn,
    footprint_from_mask,
    hole_masks,
    settle_breakers,
)
from naturkart.postprocess.cli import _merge_tiles
from naturkart.postprocess.coverage import (
    coverage_vw,
    densify,
    rebuild,
    resolve_overlaps,
    smooth_coverage,
    taubin_coords,
)
from naturkart.postprocess.io import write_parquet
from naturkart.postprocess.mmu import UNRESOLVED_COL, apply_mmu
from naturkart.postprocess.pipeline import TileConfig, run_tile
from naturkart.postprocess.raster import (
    NODATA,
    argmax,
    ban,
    banned_classes,
    calibrate_probabilities,
    despeckle,
    exclude_classes,
    fill_excluded,
    regions_meeting,
    smooth_probabilities,
    valid_mask,
)
from naturkart.postprocess.vectorize import CLASS_COL, vectorize

CRS = "EPSG:25833"
N_CLASSES = 6


def _probs(h: int = 200, w: int = 200) -> np.ndarray:
    """Probability stack with three blobs and a nodata border."""
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[0] = 60
    data[1, 20:90, 20:90] = 95
    data[2, 120:180, 120:190] = 85
    data[5, 20:70, 120:180] = 100
    data[:, :10, :] = NODATA
    data[:, :, :10] = NODATA
    return data


def _transform(h: int = 200) -> Affine:
    return Affine(1.0, 0.0, 600000.0, 0.0, -1.0, 6600000.0 + h)


@pytest.mark.parametrize("sigma", [0.0, 3.0])
def test_nodata_survives_smoothing(sigma: float) -> None:
    """Smoothed output keeps the sentinel, so valid_mask() still works downstream."""
    data = _probs()
    smoothed = smooth_probabilities(data, sigma)
    assert valid_mask(smoothed).sum() == valid_mask(data).sum()
    cls = argmax(smoothed)
    assert (cls == NODATA).sum() == (~valid_mask(data)).sum()


def test_despeckle_only_uses_existing_neighbours() -> None:
    """Sieving cannot invent a class that is not already adjacent."""
    data = _probs()
    cls = argmax(smooth_probabilities(data, 2.0))
    before = set(np.unique(cls).tolist())
    out, n_changed = despeckle(cls, 25)
    assert set(np.unique(out).tolist()) <= before
    assert n_changed >= 0


def test_burn_seam_has_no_gap_or_overlap() -> None:
    """prediction + burn area must equal the footprint area exactly."""
    data = _probs()
    tr = _transform()
    cls = argmax(smooth_probabilities(data, 2.0))
    cls, _ = despeckle(cls, 10)
    pred = vectorize(cls, tr, CRS)
    pred, _ = smooth_coverage(pred, 1.0, 1.0, 2)
    footprint = footprint_from_mask(cls != NODATA, tr)

    # a burn layer overlapping the middle of the tile (raster spans
    # x 600000..600200, y 6600000..6600200 for the 200 px test transform)
    box = shapely.box(600050, 6600050, 600150, 6600150)
    layer = gpd.GeoDataFrame({CLASS_COL: [99]}, geometry=[box], crs=CRS)
    out, stats = burn(pred, layer, footprint)

    assert abs(stats["gap_or_overlap_m2"]) < 1.0
    assert set(out["source"]) == {"prediction", "burn"}
    assert 99 in set(out[CLASS_COL])


def test_polygon_attributes_survive_coverage_smoothing() -> None:
    """Smoothing re-polygonizes from arcs; per-polygon columns must ride along.

    The faces it produces are new geometries, so anything computed upstream is
    lost unless each face inherits it from the template polygon it came from.
    """
    data = _probs()
    tr = _transform()
    smoothed = smooth_probabilities(data, 2.0)
    cls = argmax(smoothed)
    gdf = vectorize(cls, tr, CRS)
    gdf["tag"] = [f"t{c}" for c in gdf[CLASS_COL]]

    out, _ = smooth_coverage(gdf, 1.0, 1.0, 2)
    assert (out.tag == "t" + out[CLASS_COL].astype(str)).all()
    assert out.geometry.area.sum() == pytest.approx(gdf.geometry.area.sum(), rel=1e-6)


def test_taubin_keeps_straight_lines_and_pins_arc_ends() -> None:
    """Straight runs stay put, junction ends never move, the vertex count never grows."""
    line = np.column_stack([np.arange(10.0), np.zeros(10)])
    assert np.allclose(taubin_coords(line, closed=False, iterations=8), line)

    zigzag = np.column_stack([np.arange(10.0), np.tile([0.0, 1.0], 5)])
    out = taubin_coords(zigzag, closed=False, iterations=8)
    assert out.shape == zigzag.shape
    assert np.allclose(out[[0, -1]], zigzag[[0, -1]])
    assert np.ptp(out[1:-1, 1]) < np.ptp(zigzag[1:-1, 1])  # the zigzag is damped


def test_rebuild_does_not_take_the_class_of_a_moved_neighbour() -> None:
    """A face whose point lands in a neighbour's pre-smoothing strip keeps its class.

    GEOS puts the point on a scan line midway between the vertex heights around the
    envelope centre: here the window edge at y = 300 and the patch's smoothed bottom
    at y = 300.3, so the point is inside the patch as it was before the smoothing.
    """
    win = shapely.box(0, 0, 1000, 600)
    patch = shapely.Polygon([(470, 300), (530, 300), (560, 340), (440, 340)])
    smoothed = shapely.Polygon([(470, 300.3), (530, 300.3), (560, 340), (440, 340)])
    template = densify(
        gpd.GeoDataFrame({CLASS_COL: [4, 10]}, geometry=[win.difference(patch), patch], crs=CRS),
        1.0,
    )
    arcs = [shapely.segmentize(win.boundary, 1.0), smoothed.boundary]
    out, stats = rebuild(arcs, template)
    big = out.iloc[int(out.geometry.area.argmax())]
    assert shapely.point_on_surface(big.geometry).within(patch)  # the trap is set
    assert big[CLASS_COL] == 4
    assert sorted(out[CLASS_COL]) == [4, 10]
    assert stats["point_overruled"] == 1


def test_smoothing_chain_keeps_a_gapless_coverage() -> None:
    """VW -> Taubin -> final VW on a pixel staircase: no gaps, no overlaps, valid."""
    data = _probs()
    cls = argmax(smooth_probabilities(data, 2.0))
    gdf = vectorize(cls, _transform(), CRS)
    out, stats = smooth_coverage(gdf, 1.0, 1.0, 8)
    out = coverage_vw(out, 0.5)
    assert stats["method"] == "coverage_vw+taubin8"
    area = out.geometry.area.sum()
    assert area == pytest.approx(gdf.geometry.area.sum(), rel=1e-6)  # no gaps
    union = shapely.union_all(out.geometry.values).area
    assert area == pytest.approx(union, rel=1e-6)  # no overlaps
    assert out.geometry.is_valid.all()


def test_mmu_conserves_area() -> None:
    """Merging small polygons moves area between them but never creates or loses it."""
    data = _probs()
    tr = _transform()
    cls = argmax(smooth_probabilities(data, 1.0))
    gdf = vectorize(cls, tr, CRS)
    gdf["source"] = "prediction"
    before = gdf.geometry.area.sum()
    out, _ = apply_mmu(gdf, min_area=500.0)
    assert out.geometry.area.sum() == pytest.approx(before, rel=1e-9)
    assert len(out) <= len(gdf)


def test_tiled_run_reproduces_aoi_area(tmp_path: Path) -> None:
    """Two buffered tiles, clipped to an AOI, sum to the AOI's own area."""
    h = w = 400
    data = _probs(h, w)
    data[:, :, :] = np.where(data == NODATA, 0, data)  # fully valid raster
    data[0] = 60
    tr = _transform(h)
    raster = tmp_path / "probs.tif"
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=N_CLASSES,
        dtype="uint8",
        crs=CRS,
        transform=tr,
        nodata=NODATA,
    ) as dst:
        dst.write(data)

    # two adjacent cores covering part of the raster, and an AOI inside them
    left = shapely.box(600050, 6600100, 600200, 6600300)
    right = shapely.box(600200, 6600100, 600350, 6600300)
    aoi = shapely.box(600080, 6600120, 600320, 6600280)

    cfg = TileConfig(raster=str(raster), buffer_m=40.0, sigma=2.0, despeckle_pixels=4, min_area=200.0)
    total = 0.0
    for tid, core in (("L", left), ("R", right)):
        gdf, _ = run_tile(tid, core, cfg, shapely.intersection(core, aoi))
        total += float(gdf.geometry.area.sum())

    assert total == pytest.approx(shapely.area(aoi), rel=1e-6)


def _frame(geoms: list, sources: list[str]) -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame({CLASS_COL: range(len(geoms)), "source": sources}, geometry=geoms, crs=CRS)


def test_resolve_overlaps_gives_an_overlap_to_burn() -> None:
    """A prediction overlapping a burn polygon loses the overlap; the burn keeps its shape."""
    gdf = _frame(
        [shapely.box(0, 0, 10.3, 10), shapely.box(10, 0, 20, 10)],
        ["prediction", "burn"],
    )
    out, stats = resolve_overlaps(gdf, np.array([0, 1]), 0.01)
    assert stats["overlap_faces"] == 1
    assert shapely.coverage_is_valid(out.geometry.values)
    burned = out[out.source == "burn"].geometry.values[0]
    assert shapely.equals(burned, shapely.box(10, 0, 20, 10))
    assert out.geometry.area.sum() == pytest.approx(200.0)


def test_resolve_overlaps_fills_a_sliver_from_an_edge_neighbour() -> None:
    """A sliver gap goes to a polygon sharing an edge with it, not to one touching its tip."""
    tip = shapely.box(0, 10, 20, 12)  # row 0, meets the sliver only at (10.01, 10)
    below = shapely.box(0, -2, 20, 0)
    left = shapely.Polygon([(0, 0), (10, 0), (10.01, 10), (0, 10)])
    right = shapely.box(10.01, 0, 20, 10)
    gdf = _frame([tip, below, left, right], ["prediction"] * 4)
    out, stats = resolve_overlaps(gdf, np.zeros(4), 0.01)
    assert stats["slivers_filled"] == 1
    assert len(out) == 4  # no detached piece
    assert shapely.coverage_is_valid(out.geometry.values)
    assert out.geometry.area.sum() == pytest.approx(20 * 14)
    assert out.loc[out[CLASS_COL] == 2].geometry.area.iat[0] > left.area


def test_resolve_overlaps_keeps_real_holes() -> None:
    """A gap wider than a grid cell or two is a hole in the data and stays one."""
    ring = shapely.box(0, 0, 10, 10).difference(shapely.box(4, 4, 5, 5))
    gdf = _frame([ring, shapely.box(10, 0, 20, 10)], ["prediction"] * 2)
    out, stats = resolve_overlaps(gdf, np.zeros(2), 0.01)
    assert stats["holes_kept"] == 1
    assert out.geometry.area.sum() == pytest.approx(199.0)


def test_resolve_overlaps_closes_edge_gaps_without_crossing_cut_lines() -> None:
    """A gap open to the outer edge closes against ``extent``, cell by cell."""
    gdf = _frame(
        [
            shapely.box(0, 0, 10, 5),
            shapely.box(10, 0, 20, 5),
            shapely.box(0, 5.01, 10, 10),
            shapely.box(10, 5.01, 20, 10),
        ],
        ["prediction"] * 4,
    )
    extent = shapely.box(0, 0, 20, 10)
    cut = np.asarray([shapely.LineString([(10, 0), (10, 10)])], dtype=object)
    out, stats = resolve_overlaps(gdf, np.zeros(4), 0.01, extent=extent, cut_lines=cut)
    assert stats["slivers_filled"] == 2  # the strip, split at x = 10
    assert out.geometry.area.sum() == pytest.approx(200.0)
    bounds = shapely.bounds(out.geometry.values)
    assert ((bounds[:, 2] <= 10) | (bounds[:, 0] >= 10)).all()


def test_excluded_class_goes_to_the_others() -> None:
    """Inside the mask the class is 0 and the rest is scaled up to the old total."""
    data = np.zeros((3, 4, 4), np.uint8)
    data[0], data[1], data[2] = 60, 30, 10
    data[:, 3, 3] = (100, 0, 0)  # nothing else to give the class to
    data[:, 0, 0] = NODATA
    mask = np.ones((4, 4), bool)
    stuck = exclude_classes(data, [(0, mask)])

    assert tuple(data[:, 1, 1]) == (0, 75, 25)
    assert tuple(data[:, 0, 0]) == (NODATA,) * 3
    assert tuple(data[:, 3, 3]) == (0, 0, 0)
    assert len(stuck) == 1 and stuck[0][0] == 0
    assert np.flatnonzero(stuck[0][1]).tolist() == [15]

    cls = data.argmax(axis=0).astype(np.uint8)
    cls[0, 0] = NODATA
    banned = np.zeros(cls.shape, np.uint64)
    ban(banned, [(0, mask)])
    filled, kept = fill_excluded(cls, stuck, valid_mask(data), (), 5.0, banned)
    assert (filled, kept) == (1, 0)
    assert cls[3, 3] == 1  # the nearest pixel that may hold there


def test_hole_masks_keep_class_and_size_limit() -> None:
    """Only holes of the listed class, and only up to the area limit."""
    tr = _transform(100)
    x0, y0 = 600000, 6600000
    small = shapely.box(x0 + 10, y0 + 10, x0 + 20, y0 + 20)  # 100 m2
    big = shapely.box(x0 + 40, y0 + 40, x0 + 80, y0 + 80)  # 1600 m2
    lake = shapely.Polygon(
        shapely.box(x0, y0, x0 + 100, y0 + 100).exterior,
        [small.exterior, big.exterior],
    )
    layer = gpd.GeoDataFrame(
        {CLASS_COL: pd.array([3, 4], dtype="Int64")},
        geometry=[lake, shapely.box(x0, y0, x0 + 5, y0 + 5)],
        crs=CRS,
    )
    masks = hole_masks(layer, CLASS_COL, (3,), 500.0, (100, 100), tr)
    assert [c for c, _ in masks] == [3]
    assert masks[0][1].sum() == 100
    masks = hole_masks(layer, CLASS_COL, (3, 4), 0.0, (100, 100), tr)
    assert [c for c, _ in masks] == [3]
    assert masks[0][1].sum() == 1700


def test_island_in_burned_lake_is_not_water(tmp_path: Path) -> None:
    """The model calls an island water; the burned lake's hole refuses water there.

    Class 3 is water at 90 over the whole tile except a weak land signal (class 1
    at 40) on the island. Without the exclusion the island is water; with it, it
    is land, and its polygon's mean probability of class 1 is over 50 after
    redistribution.
    """
    h = w = 120
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[3] = 90
    data[0] = 10
    data[1, 50:70, 50:70] = 40
    data[3, 50:70, 50:70] = 50
    data[0, 50:70, 50:70] = 10
    tr = _transform(h)
    raster = tmp_path / "probs.tif"
    with rasterio.open(
        raster,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=N_CLASSES,
        dtype="uint8",
        crs=CRS,
        transform=tr,
        nodata=NODATA,
    ) as dst:
        dst.write(data)
    x0, y0 = 600000, 6600000
    island = shapely.box(x0 + 45, y0 + 45, x0 + 75, y0 + 75)  # 900 m2
    lake = shapely.Polygon(shapely.box(x0 + 5, y0 + 5, x0 + 115, y0 + 115).exterior, [island.exterior])
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame({CLASS_COL: [3]}, geometry=[lake], crs=CRS).to_file(burn_path)
    core = shapely.box(x0, y0, x0 + w, y0 + h)

    def island_classes(exclude):
        cfg = TileConfig(
            raster=str(raster),
            buffer_m=0.0,
            sigma=3.0,
            despeckle_pixels=4,
            burn_layer=str(burn_path),
            burn_hole_exclude=exclude,
            min_area=2000.0,
            polygon_stats=True,
        )
        gdf, stats = run_tile("T", core, cfg)
        pred = gdf[(gdf.source == "prediction") & gdf.intersects(island.buffer(-1))]
        return pred, stats

    pred, _ = island_classes(())
    assert set(pred[CLASS_COL]) == {3}
    pred, stats = island_classes((3,))
    assert 3 not in set(pred[CLASS_COL])
    assert stats["burn_hole_px"] == 900
    on_island = pred[pred.intersects(island.buffer(-5))]
    assert set(on_island[CLASS_COL]) == {1}
    assert on_island["p_1"].iloc[0] > 50


def _two_class_raster(h: int = 200, w: int = 200) -> np.ndarray:
    """Class 1 on the left half, class 3 on the right; returns the stack."""
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[1, :, : w // 2] = 90
    data[3, :, w // 2 :] = 90
    return data


def _write(path: Path, data: np.ndarray) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[1],
        width=data.shape[2],
        count=data.shape[0],
        dtype="uint8",
        crs=CRS,
        transform=_transform(data.shape[1]),
        nodata=NODATA,
    ) as dst:
        dst.write(data)


def test_lineage_reports_what_the_mmu_merged(tmp_path: Path) -> None:
    """A 225 m2 class-2 blob merges into class 1; nothing else reports a merge.

    Taubin smoothing is off: it shrinks an enclosed four-corner ring to a
    fraction of its size before the MMU, which is the smoothing stage's doing.
    """
    data = _two_class_raster()
    data[2, 50:65, 30:45] = 95
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=0.0,
        sigma=0.0,
        despeckle_pixels=4,
        smooth_iterations=0,
        min_area=1000.0,
        lineage=True,
        class_names=["a", "b", "c", "d", "e", "f"],
    )
    gdf, _ = run_tile("T", shapely.box(600000, 6600000, 600200, 6600200), cfg)

    assert set(gdf[CLASS_COL]) == {1, 3}
    assert "burn_codes" not in gdf.columns
    one = gdf[gdf[CLASS_COL] == 1].iloc[0]
    three = gdf[gdf[CLASS_COL] == 3].iloc[0]
    assert one.mmu_m2 == pytest.approx(225, abs=5)
    assert one.mmu_share == 1  # 225 of 20,000 m2
    assert one.mmu_classes == "c"
    assert one.mmu_merged and one.mmu_count == 1
    assert three.mmu_m2 == 0 and three.mmu_share == 0
    assert three.mmu_classes is None
    assert not three.mmu_merged and three.mmu_count == 0


def test_lineage_reports_what_the_burn_replaced(tmp_path: Path) -> None:
    """Three burn polygons in the southern delivery cell, read back from the gpkg.

    The lake (0910) covers 1200 m2 of class 1 and 800 m2 of class 3; the road
    (0121) covers a class-2 blob entirely, which leaves no prediction row of
    class 2, plus some class 1 around it. A track (0131) splits class 1 in the
    southern cell into two pieces, and each piece lists only the burn polygons on
    its own border. The northern pieces were not reduced.
    """
    x0, y0 = 600000, 6600000
    data = _two_class_raster()
    data[2, 140:160, 30:50] = 95  # x 30..50, y 40..60
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    lake = shapely.box(x0 + 70, y0 + 20, x0 + 120, y0 + 60)
    road = shapely.box(x0 + 25, y0 + 35, x0 + 55, y0 + 65)
    track = shapely.box(x0, y0 + 70, x0 + 100, y0 + 74)
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame(
        {CLASS_COL: [4, 5, 5], "kode": ["0910", "0121", "0131"]},
        geometry=[lake, road, track],
        crs=CRS,
    ).to_file(burn_path)
    cells = tmp_path / "cells.gpkg"
    gpd.GeoDataFrame(
        {"objid": ["S", "N"]},
        geometry=[
            shapely.box(x0, y0, x0 + 200, y0 + 100),
            shapely.box(x0, y0 + 100, x0 + 200, y0 + 200),
        ],
        crs=CRS,
    ).to_file(cells)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=0.0,
        sigma=0.0,
        despeckle_pixels=4,
        burn_layer=str(burn_path),
        burn_code_column="kode",
        min_area=1000.0,
        lineage=True,
        delivery_tiles=str(cells),
        delivery_id_column="objid",
    )
    gdf, _ = run_tile("T", shapely.box(x0, y0, x0 + 200, y0 + 200), cfg)
    write_parquet(gdf, tmp_path / "tiles" / "tile_T.parquet")
    _merge_tiles(tmp_path / "tiles", tmp_path / "out.gpkg", {}, {}, "polygons")
    out = gpd.read_file(tmp_path / "out.gpkg")

    burned = out[out.source == "burn"].set_index("burn_code")
    assert set(burned.index) == {"0910", "0121", "0131"}
    assert burned.loc["0910", "burn_replaced_classes"] == "1|3"
    assert burned.loc["0910", "burn_replaced_m2"] == pytest.approx(2000, abs=20)
    assert burned.loc["0121", "burn_replaced_classes"] == "1|2"
    assert burned.loc["0131", "burn_replaced_m2"] == pytest.approx(400, abs=10)
    assert burned["mmu_m2"].isna().all()
    assert burned["burn_codes"].isna().all()

    pred = out[out.source == "prediction"]
    assert 2 not in set(pred[CLASS_COL])

    def codes(cls: int, cell: str) -> list:
        rows = pred[(pred[CLASS_COL] == cls) & (pred.rute_fkid == cell)]
        return rows.sort_values("area_m2").burn_codes.tolist()

    # the piece above the track is the smaller one
    assert codes(1, "S") == ["0131", "0910|0121|0131"]
    assert codes(3, "S") == ["0910"]
    assert codes(1, "N") == [None] and codes(3, "N") == [None]

    # class 1 lost 1200 + ~890 + 400 of its 10,000 m2 in the southern cell, on
    # both of its pieces there; class 3 lost 800
    share = pred.groupby([CLASS_COL, "rute_fkid"]).burn_kept_share.agg(["min", "max"])
    assert share.loc[(1, "S")].tolist() == pytest.approx([0.75, 0.75], abs=0.003)
    assert share.loc[(3, "S")].tolist() == pytest.approx([0.92, 0.92], abs=0.001)
    assert share.loc[[(1, "N"), (3, "N")]].to_numpy().tolist() == [[1, 1], [1, 1]]
    assert burned["burn_kept_share"].isna().all()
    assert (pred.burn_reduced == (pred.rute_fkid == "S")).all()
    assert burned["burn_reduced"].isna().all()
    assert (pred["mmu_m2"] == 0).all()
    assert pred["burn_replaced_m2"].isna().all()
    assert pred["burn_code"].isna().all()


def test_extra_attr_may_not_overwrite_a_column(tmp_path: Path) -> None:
    """-a source=... is refused: it would overwrite the prediction/burn marker column."""
    gdf = _frame([shapely.box(0, 0, 1, 1)], ["burn"])
    write_parquet(gdf, tmp_path / "tiles" / "tile_T.parquet")
    with pytest.raises(click.UsageError, match="source"):
        _merge_tiles(
            tmp_path / "tiles",
            tmp_path / "out.gpkg",
            {"source": "lavland"},
            {},
            "polygons",
        )


def test_parent_ids_join_across_a_seam_but_keep_same_key_neighbours_apart() -> None:
    """Seam stretches join parents of equal key; short overlaps and corners do not.

    Left tile: A and B are class 1 neighbours (as the MMU can leave them), E class
    4, G class 5, L class 6. Right tile: C, one class 1 polygon along both A and B,
    F class 4, H class 5, which meets G only at a corner, and R class 6, which
    overlaps L by 5 m of its 15 m. C joins B (the longer link, 60 m); the link to A
    would make A and B one polygon and is refused. A null key (burn_id) is None in
    one tile and NaN in the other and still matches.
    """
    from naturkart.postprocess.parents import parent_ids, seam_records

    left, right = shapely.box(0, 0, 100, 200), shapely.box(100, 0, 200, 200)
    gl = gpd.GeoDataFrame(
        {CLASS_COL: [1, 1, 4, 5, 6], "source": "prediction", "parent": range(5)},
        geometry=[
            shapely.box(0, 0, 100, 40),
            shapely.box(0, 40, 100, 100),
            shapely.box(0, 100, 100, 110),
            shapely.box(0, 110, 100, 120),
            shapely.box(0, 140, 100, 190),
        ],
        crs=CRS,
    )
    gl["burn_id"] = None
    gr = gpd.GeoDataFrame(
        {CLASS_COL: [1, 4, 5, 6], "source": "prediction", "parent": range(4)},
        geometry=[
            shapely.box(100, 0, 200, 100),
            shapely.box(100, 100, 200, 110),
            shapely.box(100, 120, 200, 130),
            shapely.box(100, 185, 200, 200),
        ],
        crs=CRS,
    )
    gr["burn_id"] = np.nan
    keys = [CLASS_COL, "source", "burn_id"]
    sl, sr = seam_records(gl, left, keys, 0.01), seam_records(gr, right, keys, 0.01)
    assert sorted(map(tuple, sl[sl.other >= 0][["parent", "other"]].values)) == [(0, 1)]
    gdf = pd.concat([gl, gr], ignore_index=True)
    tiles = np.array([0] * 5 + [1] * 4)
    pid, part, stats = parent_ids(gdf, tiles, [sl, sr], keys)
    a, b, e, g, lft, c, f, h, rgt = pid
    assert c == b and a != b  # the longer link wins, the one to A is refused
    assert f == e
    assert h != g  # corner only
    assert lft != rgt  # 5 m of overlap, under half the shorter 15 m
    assert stats["links_skipped"] == 1
    assert part.tolist() == [1, 1, 1, 1, 1, 2, 2, 1, 1]


def test_pid_and_part_number_pieces_across_tiles_and_cells(tmp_path: Path) -> None:
    """Every piece of a polygon cut by a tile seam and the delivery grid shares
    its '{pid}', the pieces are numbered, and a parent's pieces form one polygon.
    """
    from naturkart.postprocess.cli import _tile_job

    h = w = 400
    data = _probs(h, w)
    data[:, :, :] = np.where(data == NODATA, 0, data)
    data[0] = 60
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    x0, y0 = 600000, 6600000
    cells = tmp_path / "cells.gpkg"
    boxes = [shapely.box(x, y, x + 70, y + 70) for x in range(x0, x0 + 400, 70) for y in range(y0, y0 + 400, 70)]
    gpd.GeoDataFrame({"objid": [f"c{i}" for i in range(len(boxes))]}, geometry=boxes, crs=CRS).to_file(cells)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=40.0,
        sigma=2.0,
        despeckle_pixels=4,
        min_area=200.0,
        delivery_tiles=str(cells),
        delivery_id_column="objid",
    )
    out = tmp_path / "tiles"
    out.mkdir()
    for tid, core in (
        # multipolygons, as tile layers come
        (
            "L",
            shapely.multipolygons([shapely.box(x0 + 50, y0 + 100, x0 + 200, y0 + 300)]),
        ),
        (
            "R",
            shapely.multipolygons([shapely.box(x0 + 200, y0 + 100, x0 + 350, y0 + 300)]),
        ),
    ):
        _tile_job((tid, core.wkb, None, cfg, str(out)))
    _merge_tiles(
        out,
        tmp_path / "out.gpkg",
        {"nk_fid": "P-{pid:04d}", "nk_fragment_fid": "P-{pid:04d}-{part:03d}"},
        {},
        "polygons",
    )
    gdf = gpd.read_file(tmp_path / "out.gpkg")
    assert "parent" not in gdf.columns
    assert gdf.nk_fragment_fid.is_unique
    assert (gdf.nk_fragment_fid.str[:6] == gdf.nk_fid).all()
    one = gdf.groupby("nk_fid").agg(
        n=("geometry", "size"),
        parts=("geometry", lambda g: len(shapely.get_parts(shapely.union_all(g)))),
        classes=(CLASS_COL, "nunique"),
    )
    assert (one.parts == 1).all() and (one.classes == 1).all()
    # the class-0 background crosses the seam and several cells as one polygon
    assert one.n.max() > 4
    assert gdf.tile_id[gdf.nk_fid == one.n.idxmax()].nunique() == 2

    with pytest.raises(click.UsageError, match="part up to .* does not fit 1 digits"):
        _merge_tiles(out, tmp_path / "x.gpkg", {"p": "{pid}-{part:01d}"}, {}, "polygons")


def test_whole_polygon_stats_weigh_the_pieces_and_put_the_own_class_first() -> None:
    """Area-weighted means per parent, rounded once; the own class first even when
    it is not the largest; a burned class without a p_ column has 50; a split class
    takes the side with most of the polygon's probability; a polygon without pixels
    stays empty."""
    from naturkart.postprocess.zonal import whole_polygon_stats

    na = np.nan
    df = pd.DataFrame(
        {
            # parent 1: pieces of 3 and 2 m2; parent 2: burned z; parent 3: on
            # both sides of the split h|k; parent 4: no pixels; parent 5: one piece
            "p_a": [60.2, 10.0, 25.0, 0, 0, na, 26.5],
            "p_b": [39.8, 80.0, 25.0, 70, 70, na, 73.5],
            "p_c": [0, 10.0, 0, 0, 0, na, 0],
            "p_h": [0, 0, 0, 30, 0, na, 0],
            "p_k": [0, 0, 0, 0, 30, na, 0],
            "u": [10.0, na, 4.0, 1.0, 2.0, na, 1.625],
        }
    )
    out = whole_polygon_stats(
        df,
        np.array([1, 1, 2, 3, 3, 4, 5]),
        np.array([3.0, 2.0, 1.0, 2.0, 3.0, 1.0, 0.1]),
        np.array(["a", "a", "z", "b", "b", "a", "a"], dtype=object),
        np.array([False, False, True, False, False, False, False]),
        top=3,
        means=("u",),
        pairs=(("h", "k"),),
    )
    # parent 1: a = (180.6 + 20) / 5 = 40.1, b = (119.4 + 160) / 5 = 55.9, c = 4
    assert out["p_a"][:2].tolist() == [40, 40] and out["p_b"][:2].tolist() == [56, 56]
    assert out["confidence_1"][:2].tolist() == [40, 40]
    assert out["class_2"][:2].tolist() == ["b", "b"]
    assert out["confidence_2"][:2].tolist() == [56, 56]
    assert out["class_3"][:2].tolist() == ["c", "c"]
    assert out["u"][:2].tolist() == [10.0, 10.0]  # the NaN piece has no weight
    # parent 2: the burned class z has no p_ column
    assert out["confidence_1"][2] == 50
    assert out["class_2"][2] == "a" and out["class_3"][2] == "b"
    # parent 3: h holds 60, k 90 of the split class's mass, so k takes all 30
    assert out["p_h"][3:5].tolist() == [0, 0] and out["p_k"][3:5].tolist() == [30, 30]
    assert out["confidence_1"][3:5].tolist() == [70, 70]
    assert out["class_2"][3:5].tolist() == ["k", "k"]
    assert out["u"][3:5].tolist() == [1.6, 1.6]
    # parent 4: no pixels
    assert pd.isna(out["confidence_1"][5]) and out["class_2"][5] is None
    assert pd.isna(out["p_a"][5]) and pd.isna(out["u"][5])
    # parent 5: one piece keeps its values exactly, so 26.5 rounds as it does alone
    # ((0.1 x 26.5) / 0.1 is 26.500000000000004)
    assert (out["p_a"][6], out["p_b"][6], out["u"][6]) == (26, 74, 1.62)
    assert "class_1" not in out


def test_polygon_stats_are_one_set_per_polygon_across_tiles_and_cells(
    tmp_path: Path,
) -> None:
    """Every piece of a polygon that a tile seam and the delivery grid cut carries
    the same probabilities, top classes and --polygon-mean values: the
    area-weighted means of its pieces, which per piece follow a gradient."""
    from naturkart.postprocess.cli import _tile_job

    h = w = 400
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[0] = 60
    data[1] = (np.arange(w) * 39 // w)[None, :]  # 0-38 from west to east
    data[2] = 39 - data[1]
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    extra = tmp_path / "u.tif"
    _write(extra, data[1:2])
    x0, y0 = 600000, 6600000
    cells = tmp_path / "cells.gpkg"
    boxes = [shapely.box(x, y, x + 70, y + 70) for x in range(x0, x0 + 400, 70) for y in range(y0, y0 + 400, 70)]
    gpd.GeoDataFrame({"objid": [f"c{i}" for i in range(len(boxes))]}, geometry=boxes, crs=CRS).to_file(cells)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=40.0,
        sigma=2.0,
        min_area=200.0,
        polygon_stats=True,
        top_classes=3,
        polygon_means={"u": str(extra)},
        class_names=[f"k{i}" for i in range(N_CLASSES)],
        delivery_tiles=str(cells),
        delivery_id_column="objid",
    )
    out = tmp_path / "tiles"
    out.mkdir()
    for tid, x in (("L", x0 + 50), ("R", x0 + 200)):
        core = shapely.multipolygons([shapely.box(x, y0 + 100, x + 150, y0 + 300)])
        _tile_job((tid, core.wkb, None, cfg, str(out)))
    _merge_tiles(
        out,
        tmp_path / "out.gpkg",
        {"nk_fid": "P-{pid:04d}"},
        {},
        "polygons",
        polygon_stats=True,
        top_classes=3,
        polygon_means=("u",),
    )
    gdf = gpd.read_file(tmp_path / "out.gpkg")
    piece = pd.concat(
        [gpd.read_parquet(p) for p in sorted(out.glob("tile_*.parquet"))],
        ignore_index=True,
    )
    assert len(piece) == len(gdf)
    piece["nk_fid"] = gdf.nk_fid
    big = gdf.nk_fid.value_counts().idxmax()
    one = piece[piece.nk_fid == big]
    assert len(one) > 4 and one.tile_id.nunique() == 2
    assert one[["p_k1", "u"]].round(2).nunique().min() > 1
    cols = ["p_k0", "p_k1", "p_k2", "confidence_1", "class_2", "confidence_2"]
    cols += ["class_3", "confidence_3", "u"]
    assert (gdf.groupby("nk_fid")[cols].nunique(dropna=False) == 1).all().all()
    whole = gdf[gdf.nk_fid == big].iloc[0]
    area = one.geometry.area
    assert whole.p_k1 == np.rint((one.p_k1 * area).sum() / area.sum())
    assert whole.u == pytest.approx((one.u * area).sum() / area.sum(), abs=0.005)
    assert whole.confidence_1 == whole.p_k0 == 60
    assert "class_1" not in gdf.columns and "p50" not in gdf.columns
    # the top classes follow the class, before the p_ columns
    order = list(gdf.columns)
    assert order[order.index(CLASS_COL) + 1 : order.index("p_k0")] == [
        "confidence_1",
        "class_2",
        "confidence_2",
        "class_3",
        "confidence_3",
    ]


def test_merge_recodes_values_and_joins_merged_class_codes(tmp_path: Path) -> None:
    """--recode and --class-code-sep change delivered values before --rename."""
    gdf = _frame([shapely.box(0, 0, 1, 1), shapely.box(1, 0, 2, 1)], ["prediction", "burn"])
    gdf["class_name"] = ["NA-TB01 + NA-TF01", "NA-F"]
    gdf["class_2"] = ["NA-TE03+NA-TE08", None]
    gdf["mmu_classes"] = ["NA-TC01|NA-TB01 + NA-TF01", None]
    gdf["class_description"] = ["a + b", "vann"]
    write_parquet(gdf, tmp_path / "tiles" / "tile_T.parquet")
    _merge_tiles(
        tmp_path / "tiles",
        tmp_path / "out.gpkg",
        {},
        {"source": "metode_klassifisering", "class_name": "nin_kode_fkid"},
        "polygons",
        recode={"source": {"prediction": "predikert", "burn": "brent"}},
        class_code_sep="|",
    )
    out = gpd.read_file(tmp_path / "out.gpkg")
    assert out.metode_klassifisering.tolist() == ["predikert", "brent"]
    assert out.nin_kode_fkid.tolist() == ["NA-TB01|NA-TF01", "NA-F"]
    assert out.class_2[0] == "NA-TE03|NA-TE08" and pd.isna(out.class_2[1])
    assert out.mmu_classes[0] == "NA-TC01|NA-TB01|NA-TF01"
    assert out.class_description.tolist() == ["a + b", "vann"]

    with pytest.raises(click.UsageError, match="absent column: kilde"):
        _merge_tiles(
            tmp_path / "tiles",
            tmp_path / "out2.gpkg",
            {},
            {},
            "polygons",
            recode={"kilde": {"burn": "brent"}},
        )


def test_burned_class_gets_100_and_ranks_first_after_renormalising() -> None:
    """A burn row's class ranks first even where the model gives another class 100.

    The burn gives its class 100 at every pixel and each pixel is renormalised, so
    that case is a 50/50 tie, and the own class comes first; prediction rows are
    left as they are.
    """
    from naturkart.postprocess.zonal import class_stats, whole_polygon_stats

    probs = np.zeros((3, 1, 4), np.uint8)
    probs[1, 0, :2] = 100  # row 0, burned as class 2: the model says class 1
    probs[0, 0, 2:] = 60  # row 1, predicted as class 2
    probs[2, 0, 2:] = 40
    out = class_stats(
        np.array([0, 0, 1, 1]),
        np.arange(4),
        probs,
        np.array([2, 2]),
        2,
        ["a", "b", "c"],
        burned=np.array([True, False]),
    )
    assert [out[c][0] for c in ("p_a", "p_b", "p_c")] == [0, 50, 50]
    assert [out[c][1] for c in ("p_a", "p_b", "p_c")] == [60, 0, 40]
    top = whole_polygon_stats(
        pd.DataFrame(out),
        np.array([0, 1]),
        np.ones(2),
        np.array(["c", "c"], dtype=object),
        np.array([True, False]),
        top=2,
    )
    assert (top["confidence_1"][0], top["class_2"][0], top["confidence_2"][0]) == (
        50,
        "b",
        50,
    )
    # predicted as c at 40: the own class first, a (60) second
    assert (top["confidence_1"][1], top["class_2"][1], top["confidence_2"][1]) == (
        40,
        "a",
        60,
    )


def _merged(tmp_path: Path, cfg: TileConfig, core) -> gpd.GeoDataFrame:
    """One tile through the tile pass and the merge, as naturkart postprocess."""
    from naturkart.postprocess.cli import _tile_job

    out = tmp_path / "tiles"
    out.mkdir()
    _tile_job(("T", core.wkb, None, cfg, str(out)))
    _merge_tiles(
        out,
        tmp_path / "out.gpkg",
        {},
        {},
        "polygons",
        polygon_stats=cfg.polygon_stats,
        top_classes=cfg.top_classes,
        polygon_means=tuple(cfg.polygon_means),
    )
    return gpd.read_file(tmp_path / "out.gpkg")


def test_polygon_stats_describe_the_final_polygon(tmp_path: Path) -> None:
    """Statistics come from the final polygons, not the ones first vectorised.

    The class-2 blob merged into class 1 shows up in class 1's distribution, the
    burn polygon over class 3 gets its own class first and the model's view under
    it halved, and a mean raster (20 on the left, 60 on the right, a nodata patch
    ignored) is averaged per polygon.
    """
    x0, y0 = 600000, 6600000
    data = _two_class_raster()
    data[2, 50:65, 30:45] = 95
    data[1, 50:65, 30:45] = 0
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    mi = np.full((1, 200, 200), 20, np.uint8)
    mi[0, :, 100:] = 60
    mi[0, 0:10, 0:10] = NODATA
    _write(tmp_path / "mi.tif", mi)
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame(
        {CLASS_COL: [4]},
        geometry=[shapely.box(x0 + 150, y0, x0 + 200, y0 + 50)],
        crs=CRS,
    ).to_file(burn_path)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=0.0,
        sigma=0.0,
        despeckle_pixels=4,
        smooth_iterations=0,
        burn_layer=str(burn_path),
        min_area=1000.0,
        polygon_stats=True,
        top_classes=3,
        polygon_means={"agreement": str(tmp_path / "mi.tif")},
    )
    gdf = _merged(tmp_path, cfg, shapely.box(x0, y0, x0 + 200, y0 + 200))

    one = gdf[gdf[CLASS_COL] == 1].iloc[0]
    assert one.p_2 == 1 and one.p_1 == 89  # 225 of 20,000 px are the blob
    assert (one.class_2, one.class_3) == ("2", None)
    assert (one.confidence_1, one.confidence_2, one.confidence_3) == (89, 1, 0)
    assert one.agreement == pytest.approx(20)
    lake = gdf[gdf.source == "burn"].iloc[0]
    assert lake.confidence_1 == 50
    assert (lake.class_2, lake.confidence_2) == ("3", 45)
    assert (lake.p_4, lake.p_3) == (50, 45)
    assert lake.agreement == pytest.approx(60)


def test_burn_only_class_is_mapped_named_and_ranks_first(
    tmp_path: Path,
) -> None:
    """A burn class the model does not have (as farmland in fjell) still burns.

    --burn-class-map moves the layer's class 23 to the burn-only class 6 of a
    six-band model; the burn row gets that class's name, ranks it first at 50 (the
    model gives it 0, the burn 100), and keeps the model's classes under it,
    halved, behind it.
    """
    from naturkart.class_systems import load_class_system

    assert len(load_class_system("fjell")) == 15
    assert [e.code for e in load_class_system("fjell", burn_only=True)][15:] == [
        "NA-TO01 + NA-TO02 + NA-TO03 + NA-TO04",
        "NA-TM01 + NA-TM03",
        "NA-TN01 + NA-TN02 + NA-TN03",
    ]

    x0, y0 = 600000, 6600000
    raster = tmp_path / "probs.tif"
    _write(raster, _two_class_raster())
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame(
        {CLASS_COL: [23]},
        geometry=[shapely.box(x0 + 70, y0, x0 + 120, y0 + 40)],
        crs=CRS,
    ).to_file(burn_path)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=0.0,
        sigma=0.0,
        despeckle_pixels=4,
        burn_layer=str(burn_path),
        burn_class_map={23: 6},
        min_area=1000.0,
        polygon_stats=True,
        top_classes=2,
        lineage=True,
        class_names=["a", "b", "c", "d", "e", "f", "farm"],
    )
    gdf = _merged(tmp_path, cfg, shapely.box(x0, y0, x0 + 200, y0 + 200))
    farm = gdf[gdf.source == "burn"].iloc[0]
    assert (farm[CLASS_COL], farm.class_name) == (6, "farm")
    assert farm.confidence_1 == 50
    # 30 of the 50 columns are class b at 90, 20 are class d at 90
    assert (farm.class_2, farm.confidence_2) == ("b", 27)
    assert "p_farm" not in gdf.columns
    assert farm.burn_replaced_classes == "b|d"
    assert farm.burn_replaced_m2 == pytest.approx(2000, abs=5)


def test_polygon_mean_may_not_name_a_generated_column(tmp_path: Path) -> None:
    """--polygon-mean confidence_1=... would silently replace the own class's
    probability."""
    from click.testing import CliRunner

    from naturkart.postprocess.cli import main

    _write(tmp_path / "probs.tif", _two_class_raster())
    _write(tmp_path / "mi.tif", np.zeros((1, 200, 200), np.uint8))
    gpd.GeoDataFrame({"id": ["T"]}, geometry=[shapely.box(600000, 6600000, 600200, 6600200)], crs=CRS).to_file(
        tmp_path / "tiles.gpkg"
    )
    args = ["run", "--raster", str(tmp_path / "probs.tif"), "--tiles"]
    args += [str(tmp_path / "tiles.gpkg"), "--output-dir", str(tmp_path / "out")]
    args += ["--output", str(tmp_path / "out.gpkg"), "--top-classes", "1"]
    result = CliRunner().invoke(main, [*args, "--polygon-mean", f"confidence_1={tmp_path}/mi.tif"])
    assert result.exit_code == 2 and "confidence_1" in result.output


def test_rule_moves_a_forbidden_class_to_the_others() -> None:
    """Water (class 0) is impossible where the depth is >= 40.

    Land is 70/30 of classes 1/2. Left of column 20 the depth is 10, so nothing
    changes; a nodata depth never triggers the rule. On the right a pixel with some
    land keeps that land, renormalised, and a pixel with nothing left takes the
    classes of the nearest pixel within the donor radius (3 px) whose top class is
    allowed: a lone water pixel its land neighbour's, the edge of a wide water block
    the land beside it, the pixels around (10, 36) (90 % water, 10 % class 2) its
    class 2; deeper in the block pure water with nothing in reach stays water.
    """
    from naturkart.postprocess.rules import Rule, apply_rules

    raw = np.zeros((3, 20, 40), np.uint8)
    raw[1], raw[2] = 70, 30
    raw[:, 5, 5] = (100, 0, 0)  # shallow: kept
    raw[:, 5, 25] = (20, 60, 20)
    raw[:, 18, 25] = (100, 0, 0)
    raw[:, 5:16, 29:] = np.array([100, 0, 0], np.uint8)[:, None, None]
    raw[:, 10, 36] = (90, 0, 10)
    raw[:, 1, 37] = (100, 0, 0)  # depth unknown: kept
    raw[:, 19, 0] = NODATA
    depth = np.full((20, 40), 10, np.float32)
    depth[:, 20:] = 50
    depth[0:3, 35:] = np.nan
    before = raw.copy()
    stats = apply_rules(
        raw,
        raw[0] != NODATA,
        (Rule((0,), "depth.tif", ">=", 40),),
        [depth],
        pixel_m=1.0,
        donor_radius_m=3.0,
    )

    assert tuple(raw[:, 5, 5]) == (100, 0, 0) and tuple(raw[:, 1, 37]) == (100, 0, 0)
    assert tuple(raw[:, 5, 25]) == (0, 75, 25)
    assert tuple(raw[:, 18, 25]) == (0, 70, 30)
    assert tuple(raw[:, 10, 29]) == (0, 70, 30)  # block edge: land next door
    assert tuple(raw[:, 10, 36]) == (0, 0, 100)
    assert tuple(raw[:, 10, 33]) == (0, 0, 100)  # 3 px from (10, 36), 5 from land
    assert tuple(raw[:, 10, 32]) == (100, 0, 0)  # 4 px from both
    assert (raw[:, 19, 0] == NODATA).all()
    changed = (raw != before).any(axis=0)
    assert (raw[:, changed].astype(int).sum(axis=0) == 100).all()
    assert not changed[:, :20].any()
    # 1 + 1 + 121 block pixels; nothing is left in (18, 25) and 120 block pixels: 81
    # of those lie within 3 px of land, 26 within 3 px of (10, 36), 13 neither
    assert stats == {
        "rule0_px": 123,
        "rule0_dominant_px": 122,
        "rules_empty_px": 121,
        "rules_donor_px": 108,
        "rules_kept_px": 13,
    }


def test_rules_rule_classes_out_together_whatever_their_order() -> None:
    """Rule 0 rules water (class 0) out from column 10 on (depth 50), rule 1 ice
    (class 1) in columns 10-11. Columns 0-9 are 60 % water and 40 % rock (class 2),
    columns 10-11 pure ice except (4, 10) with 10 % rock, columns 12-19 pure ice.
    Water does not come back where rule 0 holds: (4, 10) keeps only its rock, and
    the pure ice of columns 10-11, with nothing left, takes the rock of (4, 10), the
    nearest pixel whose top class it allows (column 9's top class is water). Column
    12 on keeps its ice, and the order of the rules changes nothing.
    """
    from naturkart.postprocess.rules import Rule, apply_rules

    raw = np.zeros((3, 5, 20), np.uint8)
    raw[0, :, :10], raw[2, :, :10] = 60, 40
    raw[1, :, 10:] = 100
    raw[:, 4, 10] = (0, 90, 10)
    depth = np.full((5, 20), 10, np.float32)
    depth[:, 10:] = 50
    zone = np.zeros((5, 20), np.float32)
    zone[:, 10:12] = 1
    rules = (Rule((0,), "depth.tif", ">=", 40), Rule((1,), "zone.tif", ">=", 1))
    a, b = raw.copy(), raw.copy()
    stats = apply_rules(a, a[0] != NODATA, rules, [depth, zone], 1.0, 5.0)
    apply_rules(b, b[0] != NODATA, rules[::-1], [zone, depth], 1.0, 5.0)

    assert np.array_equal(a, b)
    assert (a[:, :, :10] == raw[:, :, :10]).all()
    assert (a[:, :, 10:12] == np.array([0, 0, 100])[:, None, None]).all()
    assert (a[:, :, 12:] == np.array([0, 100, 0])[:, None, None]).all()
    assert stats == {
        "rule0_px": 0,
        "rule0_dominant_px": 0,
        "rule1_px": 10,
        "rule1_dominant_px": 10,
        "rules_empty_px": 9,
        "rules_donor_px": 9,
        "rules_kept_px": 0,
    }


def test_a_pixel_with_nothing_left_takes_its_donors_allowed_classes() -> None:
    """Water and ice (classes 0, 1) are ruled out from column 4 on, where there is
    only ice. Columns 0-3 (no rule) are 30 % water and 70 % rock (class 2). Within
    the donor radius (5 px) the ice takes column 3's classes without the water, so
    all rock; columns 9-11 have no donor in reach and keep their ice.
    """
    from naturkart.postprocess.rules import Rule, apply_rules

    raw = np.zeros((3, 3, 12), np.uint8)
    raw[0, :, :4], raw[2, :, :4] = 30, 70
    raw[1, :, 4:] = 100
    zone = np.zeros((3, 12), np.float32)
    zone[:, 4:] = 1
    stats = apply_rules(raw, raw[0] != NODATA, (Rule((0, 1), "zone.tif", ">=", 1),), [zone], 1.0, 5.0)

    assert (raw[:, :, 4:9] == np.array([0, 0, 100])[:, None, None]).all()
    assert (raw[:, :, 9:] == np.array([0, 100, 0])[:, None, None]).all()
    assert stats["rules_empty_px"] == 24
    assert stats["rules_donor_px"] == 15 and stats["rules_kept_px"] == 9


def test_slope_rule_compares_the_smoothed_slope_of_a_dem(tmp_path: Path) -> None:
    """slope:SIGMA:DEM is the DEM's slope in degrees, Gaussian-smoothed: 45 on a 1:1
    ramp, 0 on the flat, NaN at nodata. A 3 m step is 56 degrees steep on its own
    but stays below 30 once smoothed with sigma 2 px.
    """
    from naturkart.postprocess.cli import _rule_raster
    from naturkart.postprocess.rules import slope_degrees

    dem = np.full((60, 80), 30.0, np.float32)
    dem[:, :30] = np.arange(30, dtype=np.float32)  # 1:1 ramp up to the flat
    dem[:, 65:] = 33.0  # 3 m step
    dem[5, 47] = np.nan
    slope = slope_degrees(dem, 1.0, 2.0)
    assert slope[30, 12] == pytest.approx(45.0, abs=1e-3)
    assert slope[30, 47] == pytest.approx(0.0, abs=1e-3)
    assert np.isnan(slope[5, 47]) and np.isnan(slope).sum() == 1
    assert slope_degrees(dem, 1.0, 0.0)[30, 60:70].max() > 50
    assert slope[30, 60:70].max() < 30

    path = tmp_path / "dem.tif"
    path.touch()
    assert _rule_raster(f"slope:2:{path}") == (str(path.resolve()), 2.0)
    assert _rule_raster(str(path)) == (str(path.resolve()), None)
    for bad in (f"slope:x:{path}", "slope:2", f"slope:2:{tmp_path / 'missing.tif'}"):
        with pytest.raises(click.BadParameter):
            _rule_raster(bad)


def test_config_file_sets_options_and_the_command_line_wins(tmp_path: Path) -> None:
    """Options come from --config, a command-line option overrides its entry, the
    rule from the file removes class 3 where the depth raster says so, and the
    options the run used are written next to the tiles.
    """
    from click.testing import CliRunner

    from naturkart.postprocess.cli import main

    data = _two_class_raster()
    data[3, :100, 150:] = 0  # class 3 only below row 100 on the far right ...
    data[1, :100, 150:] = 90  # ... class 1 above it
    _write(tmp_path / "probs.tif", data)
    depth = np.full((1, 200, 200), 10, np.uint8)
    depth[0, :, 100:150] = 50  # class 3 is impossible in columns 100-149
    _write(tmp_path / "depth.tif", depth)
    gpd.GeoDataFrame({"id": ["T"]}, geometry=[shapely.box(600000, 6600000, 600200, 6600200)], crs=CRS).to_file(
        tmp_path / "tiles.gpkg"
    )
    cfg = {
        "tiles": str(tmp_path / "tiles.gpkg"),
        "tile-id-column": "id",
        "sigma": 0,
        "despeckle": 4,
        "smooth-iterations": 0,
        "min-area": 500,
        "rule": [[3, str(tmp_path / "depth.tif"), ">=", 40]],
        "extra-attr": {"opphav": "test"},
        "workers": 1,
    }
    (tmp_path / "pp.yaml").write_text(yaml.safe_dump(cfg))
    args = ["run", "--config", str(tmp_path / "pp.yaml"), "--raster"]
    args += [str(tmp_path / "probs.tif"), "--output-dir", str(tmp_path / "out")]
    args += ["--output", str(tmp_path / "out.gpkg"), "--min-area", "0"]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output

    used = yaml.safe_load((tmp_path / "out" / "options.yaml").read_text())
    assert used["min_area"] == 0 and used["despeckle_px"] == 4
    assert used["rules"] == [["3", str(tmp_path / "depth.tif"), ">=", 40.0]]
    gdf = gpd.read_file(tmp_path / "out.gpkg")
    assert set(gdf.opphav) == {"test"}
    x = gdf.geometry.centroid.x - 600000
    three = gdf[gdf[CLASS_COL] == 3]
    assert len(three) == 1 and x[three.index].iloc[0] > 150  # only the far right strip
    assert three.area.sum() == pytest.approx(50 * 100, abs=1)

    (tmp_path / "bad.yaml").write_text("min_aera: 1000\n")
    result = CliRunner().invoke(main, [*args[:2], str(tmp_path / "bad.yaml"), *args[3:]])
    assert result.exit_code == 2 and "min_aera" in result.output


def test_smoothing_does_not_carry_a_ruled_out_class_over_the_rule_edge(
    tmp_path: Path,
) -> None:
    """Rules act on the smoothed stack, so class 3 ends exactly where the depth
    raster rules it out. Smoothed after the rule, it would reach 3 px past that
    edge, where it still beats each of the three classes that share its place.
    """
    from click.testing import CliRunner

    from naturkart.postprocess.cli import main

    data = np.zeros((N_CLASSES, 200, 200), np.uint8)
    data[3, :, :100] = 100
    data[3, :, 100:] = 40  # the model says 3 on the right too, where it is ruled out
    data[[1, 2, 4], :, 100:] = 20
    _write(tmp_path / "probs.tif", data)
    depth = np.full((1, 200, 200), 10, np.uint8)
    depth[0, :, 100:] = 50
    _write(tmp_path / "depth.tif", depth)
    gpd.GeoDataFrame({"id": ["T"]}, geometry=[shapely.box(600000, 6600000, 600200, 6600200)], crs=CRS).to_file(
        tmp_path / "tiles.gpkg"
    )
    args = ["run", "--raster", str(tmp_path / "probs.tif"), "--tiles"]
    args += [str(tmp_path / "tiles.gpkg"), "--tile-id-column", "id", "--sigma", "5"]
    args += ["--rule", "3", str(tmp_path / "depth.tif"), ">=", "40"]
    args += ["--despeckle", "4", "--smooth-iterations", "0", "--min-area", "0"]
    args += ["--output-dir", str(tmp_path / "out"), "--workers", "1"]
    args += ["--output", str(tmp_path / "out.gpkg")]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output

    gdf = gpd.read_file(tmp_path / "out.gpkg")
    three = gdf[gdf[CLASS_COL] == 3]
    assert three.total_bounds[2] == pytest.approx(600100)
    assert three.area.sum() == pytest.approx(100 * 200, abs=1)


def test_rule_sources_parse(tmp_path: Path) -> None:
    """prob: and near: items parse, near: around any raster item; bad ones fail."""
    from naturkart.postprocess.cli import _rule_source

    path = tmp_path / "dtw.tif"
    _write(path, np.zeros((1, 10, 10), np.uint8))
    assert _rule_source("prob:2:NA-F") == {
        "path": "",
        "slope": None,
        "prob": ("NA-F", 2.0),
        "near": None,
        "cover": None,
        "slopestd": None,
    }
    s = _rule_source(f"near:NA-F:10:50:10:{path}")
    assert s["near"] == ("NA-F", 10.0, 50.0, 10.0) and s["path"] == str(path.resolve())
    s = _rule_source(f"near:0:5:20:1:slope:2:{path}")
    assert s["slope"] == 2.0 and s["near"] == ("0", 5.0, 20.0, 1.0)
    s = _rule_source(f"cover:10:2:{path}")
    assert s["cover"] == (10.0, 2.0) and s["path"] == str(path.resolve())
    s = _rule_source(f"slopestd:2:6:{path}")
    assert s["slope"] == 2.0 and s["slopestd"] == 6.0 and s["path"] == str(path.resolve())
    for bad in (
        "prob:x:NA-F",
        "near:NA-F:10:5:10:x.tif",
        "near:NA-F:10",
        "cover:0:2:x.tif",
        f"slopestd:2:0:{path}",
    ):
        with pytest.raises(click.BadParameter):
            _rule_source(bad)


def test_cover_percent_and_a_cover_rule() -> None:
    """Cover is the Gaussian-weighted share of the valid pixels at or above the
    height (nodata carries no weight); a cover rule refuses its class where the
    canopy is dense and keeps it on open ground."""
    from naturkart.postprocess.rules import Rule, apply_rules, cover_percent

    chm = np.zeros((60, 60), np.float32)
    chm[:, 30:] = 5.0  # trees on the right half
    chm[:5, :5] = np.nan
    cov = cover_percent(chm, 2.0, 3.0)
    assert cov[30, 5] == pytest.approx(0, abs=1e-3)
    assert cov[30, 55] == pytest.approx(100, abs=1e-3)
    assert cov[30, 29] < 50 < cov[30, 30]
    assert np.isfinite(cov[2, 2])  # nodata pixels near valid ones still get a value
    assert np.isnan(cover_percent(np.full((5, 5), np.nan, np.float32), 2.0, 1.0)).all()

    data = np.zeros((N_CLASSES, 60, 60), np.uint8)
    data[1], data[2] = 60, 40
    valid = np.ones((60, 60), bool)
    rule = Rule((1,), "", ">=", 30.0, cover_sigma=3.0, cover_height=2.0)
    apply_rules(data, valid, (rule,), [cov], 1.0, 50.0)
    top = data.argmax(axis=0)
    assert (top[:, :25] == 1).all() and (top[:, 35:] == 2).all()


def test_local_std_of_the_slope_separates_an_even_slope_from_steps() -> None:
    """An even 35 degree slope has almost no slope variation; a slope of steps (flat
    ledges and steep risers) with the same mean has a lot; nodata stays NaN."""
    from naturkart.postprocess.rules import local_std, slope_degrees

    x = np.arange(80, dtype=np.float32)
    even = np.tile(x * np.tan(np.radians(35)), (80, 1))
    steps = np.tile(np.floor(x / 8) * 8 * np.tan(np.radians(35)), (80, 1))
    s_even = local_std(slope_degrees(even, 1.0, 1.0), 4.0)
    s_steps = local_std(slope_degrees(steps, 1.0, 1.0), 4.0)
    assert s_even[40, 20:60].max() < 0.5
    assert s_steps[40, 20:60].mean() > 10
    v = np.ones((10, 10), np.float32)
    v[0, 0] = np.nan
    out = local_std(v, 2.0)
    assert np.isnan(out[0, 0]) and np.allclose(out[5, 5], 0, atol=1e-4)


def test_ramp_lowers_a_class_between_low_and_high() -> None:
    """Weight 1 up to LOW, 0.5 halfway, 0 from HIGH; each touched pixel keeps its
    total, and a pixel whose ramped class held everything keeps its values."""
    from naturkart.postprocess.rules import Rule, apply_ramps, ramp_weight

    band = np.array([[0, 2, 3, 4, 6, np.nan]], np.float32)
    assert ramp_weight(band, 2, 4).tolist() == [[1, 1, 0.5, 0, 0, 1]]
    assert ramp_weight(band, 2, 4, 0.5).tolist() == [[1, 1, 0.75, 0.5, 0.5, 1]]
    # LOW above HIGH: the weight falls as the raster falls
    assert ramp_weight(band, 4, 2).tolist() == [[0, 0, 0.5, 1, 1, 1]]

    data = np.zeros((N_CLASSES, 1, 6), np.uint8)
    data[1], data[2] = 60, 40
    data[:, 0, 5] = 0
    data[1, 0, 5] = 100  # only the ramped class: kept
    rule = Rule((1,), "", ">=", 4.0)
    stats = apply_ramps(data, np.ones((1, 6), bool), ((rule, 2.0, 0.0),), [band])
    assert data[1, 0].tolist() == [60, 60, 43, 0, 0, 100]
    assert data[2, 0].tolist() == [40, 40, 57, 100, 100, 0]
    assert (data.sum(axis=0) == 100).all()
    assert stats["ramp0_px"] == 3


def test_ramp_with_weight_above_one_raises_a_class() -> None:
    """End weight 3 from HIGH: class 1 at 20 % becomes 3 x 20 / (60 + 80) = 43 %,
    the pixel keeps its total; NaN (nodata) and LOW leave the pixel as it was."""
    from naturkart.postprocess.rules import Rule, apply_ramps

    band = np.array([[np.nan, 0, 1]], np.float32)
    data = np.zeros((N_CLASSES, 1, 3), np.uint8)
    data[1], data[2] = 20, 80
    rule = Rule((1,), "", ">=", 1.0)
    stats = apply_ramps(data, np.ones((1, 3), bool), ((rule, 0.0, 3.0),), [band])
    assert data[1, 0].tolist() == [20, 20, 43]
    assert data[2, 0].tolist() == [80, 80, 57]
    assert stats["ramp0_px"] == 1


def test_probability_rule_decides_a_class_against_all_others(tmp_path: Path) -> None:
    """Class 3 at 40 % wins the argmax on the left, where three classes share the
    rest; a prob: rule at 50 % refuses it there and keeps it on the right (60 %).
    """
    from naturkart.postprocess.rules import Rule

    data = np.zeros((N_CLASSES, 200, 200), np.uint8)
    data[3, :, :100], data[[1, 2, 4], :, :100] = 40, 20
    data[3, :, 100:], data[1, :, 100:] = 60, 40
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    rule = Rule((3,), "", "<", 50, prob_class=3, prob_sigma=0)
    x0, y0 = 600000, 6600000
    for rules, x_min in (((), 600000), ((rule,), 600100)):
        cfg = TileConfig(
            raster=str(raster),
            buffer_m=0.0,
            sigma=0.0,
            smooth_iterations=0,
            rules=rules,
        )
        gdf, _ = run_tile("T", shapely.box(x0, y0, x0 + 200, y0 + 200), cfg)
        three = gdf[gdf[CLASS_COL] == 3]
        assert three.total_bounds[0] == pytest.approx(x_min)
        assert three.area.sum() == pytest.approx(200 * (600200 - x_min), abs=1)


def test_near_rule_lowers_the_threshold_next_to_burn_polygons(tmp_path: Path) -> None:
    """Depth 30 everywhere; class 3 is impossible from 10 up to 10 m from its burn
    polygon (edge at x = 40.5, so it touches columns 0-40), from 40 at 50 m and
    beyond and on the polygon, linearly in between: refused in columns 41-76
    (distance 1-36 m, threshold up to 29.5), kept from column 77 (30.25).
    """
    from naturkart.postprocess.pipeline import _rule_bands
    from naturkart.postprocess.rules import Rule, apply_rules

    _write(tmp_path / "depth.tif", np.full((1, 20, 200), 30, np.uint8))
    data = np.zeros((N_CLASSES, 20, 200), np.uint8)
    data[3], data[1] = 90, 10
    x0, y0 = 600000, 6600000
    layer = gpd.GeoDataFrame({CLASS_COL: [3]}, geometry=[shapely.box(x0, y0, x0 + 40.5, y0 + 20)], crs=CRS)
    rule = Rule(
        (3,), str(tmp_path / "depth.tif"), ">=", 40,
        near_class=3, near_d0=10, near_d1=50, near_value=10,
    )  # fmt: skip
    bands = _rule_bands((rule,), data, layer, _transform(20), CRS, 1.0, NODATA, {})
    apply_rules(data, valid_mask(data), (rule,), bands, 1.0, 200.0)
    refused = np.flatnonzero(data[3, 10] == 0)
    assert refused.tolist() == list(range(41, 77))


def test_no_touch_keeps_a_region_far_from_its_burn_on_average(tmp_path: Path) -> None:
    """A burned lake (class 3) with a 3 m water rim along its east side and a 5 m
    wide stream flowing 115 m north from it. No-touch refuses both; with a 50 m
    mean-distance exception the stream (mean ~58 m) stays, touching the lake,
    through the MMU and the settling, while the rim (mean ~2 m) still goes.
    """
    h = w = 200
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[1], data[2] = 60, 30
    water = np.array([0, 10, 0, 90, 0, 0], np.uint8)[:, None, None]
    for ys, xs in (((20, 80), (20, 80)), ((20, 80), (80, 83)), ((80, 195), (45, 50))):
        data[:, _rows(h, *ys), slice(*xs)] = water  # lake, rim, stream
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    x0, y0 = 600000, 6600000
    lake = shapely.box(x0 + 20, y0 + 20, x0 + 80, y0 + 80)
    burn_path = raster.with_name("burn.gpkg")
    gpd.GeoDataFrame({CLASS_COL: [3]}, geometry=[lake], crs=CRS).to_file(burn_path)

    def water_rows(far):
        cfg = TileConfig(
            raster=str(raster),
            buffer_m=0.0,
            sigma=0.0,
            despeckle_pixels=4,
            smooth_iterations=0,
            burn_layer=str(burn_path),
            burn_no_touch=(3,),
            burn_no_touch_far=far,
            min_area=500.0,
        )
        gdf, stats = run_tile("T", shapely.box(x0, y0, x0 + w, y0 + h), cfg)
        assert "burn_touch_exempt" not in gdf.columns
        return gdf[(gdf.source == "prediction") & (gdf[CLASS_COL] == 3)], stats

    pred, stats = water_rows({})
    assert pred.empty and stats["burn_touch_regions"] == 2

    pred, stats = water_rows({3: 50.0})
    assert len(pred) == 1 and pred.distance(lake).iloc[0] < 0.01
    assert pred.total_bounds[1] - y0 == pytest.approx(80, abs=1.5)  # from the lake
    assert pred.area.sum() == pytest.approx(5 * 115, rel=0.05)
    assert stats["burn_touch_regions"] == 1 and stats["burn_touch_far_regions"] == 1
    assert stats["burn_touch_exempt"] == 1 and stats["burn_touch_left"] == 0


def _rows(h: int, y0: int, y1: int) -> slice:
    """Array rows of map y from y0 to y1 (metres above the bottom edge)."""
    return slice(h - y1, h - y0)


def test_burn_only_class_comes_from_the_burn_alone(tmp_path: Path) -> None:
    """Class 4 (urban, say) is burned at A and predicted at A and at B.

    With burn_only the model may not give class 4 outside the burn: B takes the
    pixel's other class, 2. Under the burn polygon at A the model's own class 4
    stays, so the lineage records no disagreement there.
    """
    h = w = 200
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[1], data[2] = 60, 30
    a = (_rows(h, 120, 160), slice(20, 60))
    b = (_rows(h, 20, 60), slice(120, 160))
    data[(slice(None), *a)] = np.array([0, 5, 0, 0, 95, 0], np.uint8)[:, None, None]
    data[(slice(None), *b)] = np.array([0, 0, 5, 0, 95, 0], np.uint8)[:, None, None]
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    x0, y0 = 600000, 6600000
    burned = shapely.box(x0 + 20, y0 + 120, x0 + 60, y0 + 160)
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame({CLASS_COL: [4]}, geometry=[burned], crs=CRS).to_file(burn_path)

    def run(**kw):
        cfg = TileConfig(
            raster=str(raster),
            buffer_m=0.0,
            sigma=0.0,
            despeckle_pixels=4,
            smooth_iterations=0,  # Taubin shrinks an enclosed square below the MMU
            burn_layer=str(burn_path),
            min_area=1000.0,
            lineage=True,
            class_names=["a", "b", "c", "d", "e", "f"],
            **kw,
        )
        return run_tile("T", shapely.box(x0, y0, x0 + w, y0 + h), cfg)

    gdf, stats = run(burn_only=(4,))
    pred = gdf[gdf.source == "prediction"]
    assert 4 not in set(pred[CLASS_COL])
    at_b = pred[pred.intersects(shapely.box(x0 + 130, y0 + 30, x0 + 150, y0 + 50))]
    assert set(at_b[CLASS_COL]) == {2}
    assert at_b.area.sum() == pytest.approx(1600, abs=30)
    assert stats["burn_only_px"] == 1600
    assert (stats["burn_only_left"], stats["burn_touch_left"]) == (0, 0)
    lake = gdf[gdf.source == "burn"].iloc[0]
    assert lake[CLASS_COL] == 4 and lake.burn_replaced_m2 == 0


def test_no_touch_region_touching_its_burn_is_refused(tmp_path: Path) -> None:
    """Water (class 3) next to a burned lake (x 60-120, y 60-120) on class-1 land.

    The model's water spills 20 m east of the lake: a 1200 m2 strip, above the
    MMU, that touches the lake. Pond A is far away; pond B lies 3 m north of the
    lake, across a 3 m class-2 sliver that is under the MMU and shares its longest
    border with pond B. Without the rule the strip stays water on the lake's
    outline and the MMU merges the sliver into pond B, which then touches the
    lake. With it the strip is refused and becomes land, both ponds stay, and the
    sliver merges into the land instead.
    """
    h = w = 200
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[1], data[2] = 60, 30
    water = np.array([0, 10, 0, 90, 0, 0], np.uint8)[:, None, None]
    for ys, xs in (
        ((60, 120), (60, 140)),  # under the lake, and the strip east of it
        ((20, 60), (150, 190)),  # pond A
        ((123, 150), (60, 120)),  # pond B
    ):
        data[:, _rows(h, *ys), slice(*xs)] = water
    data[:, _rows(h, 120, 123), 60:120] = np.array([0, 10, 90, 0, 0, 0])[:, None, None]
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    x0, y0 = 600000, 6600000
    lake = shapely.box(x0 + 60, y0 + 60, x0 + 120, y0 + 120)
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame({CLASS_COL: [3]}, geometry=[lake], crs=CRS).to_file(burn_path)

    def water_rows(no_touch):
        cfg = TileConfig(
            raster=str(raster),
            buffer_m=0.0,
            sigma=0.0,
            despeckle_pixels=4,
            smooth_iterations=0,
            burn_layer=str(burn_path),
            burn_no_touch=no_touch,
            min_area=1000.0,
        )
        gdf, stats = run_tile("T", shapely.box(x0, y0, x0 + w, y0 + h), cfg)
        pred = gdf[(gdf.source == "prediction") & (gdf[CLASS_COL] == 3)]
        return pred, pred.distance(lake) < 0.01, stats

    pred, touching, _ = water_rows(())
    assert touching.any()
    pond_b = pred[pred.centroid.y > y0 + 120]
    assert pond_b.area.sum() == pytest.approx(1800, abs=30)  # with the sliver

    pred, touching, stats = water_rows((3,))
    assert not touching.any()
    assert sorted(pred.area.round(-1)) == pytest.approx([1600, 1620], abs=30)
    assert stats["burn_touch_px"] == 1200 and stats["burn_touch_regions"] == 1
    assert stats["burn_touch_left"] == 0 and stats["burn_touch_open_px"] == 0


def test_mmu_keeps_the_burn_rules() -> None:
    """MMU 100 m2 next to a burned lake (class 3), with no_touch=(3,), burn_only=(4,).

    p1 (class 2) touches the lake; its best neighbour is p2 (class 5), whose best
    is the pond (class 3). The chain would bring p1 into the pond, which would then
    touch the lake, so p1 stays out and later merges into the land. The 150 m2
    class-4 block is above the MMU but burn-only, so it merges anyway.
    """
    lake = shapely.box(0, 0, 10, 10)
    p1 = shapely.box(10, 0, 11, 10)
    p2 = shapely.box(11, 0, 12, 9)
    pond = shapely.union(shapely.box(12, 0, 60, 10), shapely.box(11, 9, 12, 10))
    land = shapely.box(10, 10, 60, 20)
    block = shapely.box(60, 5, 70, 20)
    gdf = gpd.GeoDataFrame(
        {
            CLASS_COL: [3, 2, 5, 3, 1, 4],
            "source": ["burn"] + ["prediction"] * 5,
        },
        geometry=[lake, p1, p2, pond, land, block],
        crs=CRS,
    )
    out, log = apply_mmu(gdf, 100.0, burn_only=(4,), no_touch=(3,))

    area = out.set_index(CLASS_COL).geometry.area
    assert set(out[CLASS_COL]) == {1, 3}
    assert area[3].tolist() == pytest.approx([100, 490])  # the lake, the pond + p2
    assert area[1] == pytest.approx(500 + 10 + 150)  # the land + p1 + the block
    assert log[0]["detached"] == 1 and log[0]["rule_breakers"] == 1
    assert not out[UNRESOLVED_COL].any()


def test_regions_meeting_tells_edge_regions_apart() -> None:
    """Two regions meet the mask; one of the others reaches the array edge."""
    mask = np.zeros((10, 10), bool)
    mask[1:3, 1:3] = True  # meets ``near``
    mask[5:7, 5:7] = True  # apart, inside
    mask[8:, 0:2] = True  # apart, at the edge
    mask[0, 8:] = True  # meets ``near`` and the edge
    near = np.zeros((10, 10), bool)
    near[2, 2] = near[0, 9] = True
    hit, n, edge = regions_meeting(mask, near)
    assert n == 2
    assert hit.sum() == 4 + 2
    assert np.flatnonzero(edge).tolist() == [80, 81, 90, 91]


def test_burn_rules_need_a_burn_layer_and_distinct_classes(tmp_path: Path) -> None:
    from click.testing import CliRunner

    from naturkart.postprocess.cli import main

    _write(tmp_path / "probs.tif", _two_class_raster())
    gpd.GeoDataFrame({"id": ["T"]}, geometry=[shapely.box(600000, 6600000, 600200, 6600200)], crs=CRS).to_file(
        tmp_path / "tiles.gpkg"
    )
    gpd.GeoDataFrame(
        {CLASS_COL: [3]},
        geometry=[shapely.box(600000, 6600000, 600050, 6600050)],
        crs=CRS,
    ).to_file(tmp_path / "burn.gpkg")
    args = ["run", "--raster", str(tmp_path / "probs.tif"), "--tiles"]
    args += [str(tmp_path / "tiles.gpkg"), "--output-dir", str(tmp_path / "out")]
    args += ["--output", str(tmp_path / "out.gpkg")]
    burn = ["--burn-layer", str(tmp_path / "burn.gpkg")]
    for extra, message in (
        (["--burn-only", "3"], "need --burn-layer"),
        ([*burn, "--burn-only", "3", "--burn-no-touch", "1,3"], "in both"),
        ([*burn, "--burn-no-touch", "6"], "no band"),
    ):
        result = CliRunner().invoke(main, [*args, *extra])
        assert result.exit_code == 2 and message in result.output, result.output


@pytest.mark.parametrize("strip", [(0, 5, 0, 60, 35, 0), (0, 0, 0, 100, 0, 0)])
def test_no_touch_refusal_does_not_cascade(tmp_path: Path, strip: tuple) -> None:
    """Between a burned lake (class 3) and a burned field (class 4) the model puts a
    water strip whose second choice is class 4; field F (class 4) joins the strip's
    north end but lies 6 m from both burn polygons.

    The strip touches the lake, so its water is refused. Next to the burned field it
    may not take class 4 either: that would join F to the field's border and refuse
    F as well, a cascade. F stays, and neither class touches its own burn. A
    strip of pure water is left with no probability at all: the fill must not hand
    it class 4 next to the field either.
    """
    h = w = 200
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[1], data[2] = 60, 30
    for ys, xs, probs in (
        ((60, 120), (60, 120), (0, 10, 0, 90, 0, 0)),  # under the lake
        ((60, 120), (124, 140), (0, 10, 0, 0, 90, 0)),  # under the field
        ((60, 126), (120, 124), strip),
        ((126, 170), (105, 140), (0, 10, 0, 0, 90, 0)),  # field F
    ):
        data[:, _rows(h, *ys), slice(*xs)] = np.array(probs, np.uint8)[:, None, None]
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    x0, y0 = 600000, 6600000
    lake = shapely.box(x0 + 60, y0 + 60, x0 + 120, y0 + 120)
    field = shapely.box(x0 + 124, y0 + 60, x0 + 140, y0 + 120)
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame({CLASS_COL: [3, 4]}, geometry=[lake, field], crs=CRS).to_file(burn_path)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=0.0,
        sigma=0.0,
        despeckle_pixels=4,
        smooth_iterations=0,
        burn_layer=str(burn_path),
        burn_no_touch=(3, 4),
        min_area=1000.0,
    )
    gdf, stats = run_tile("T", shapely.box(x0, y0, x0 + w, y0 + h), cfg)
    pred = gdf[gdf.source == "prediction"]
    f = pred[pred.intersects(shapely.box(x0 + 110, y0 + 140, x0 + 135, y0 + 160))]
    assert set(f[CLASS_COL]) == {4}
    assert f.area.sum() >= 35 * 44 - 30
    for c, burned in ((3, lake), (4, field)):
        assert not (pred[pred[CLASS_COL] == c].distance(burned) < 0.01).any()
    assert stats["burn_touch_rounds"] <= 2 and stats["burn_touch_left"] == 0


def test_burn_only_leaves_the_lineage_under_the_burn_alone(tmp_path: Path) -> None:
    """The model gives class 4 over a burned class-4 polygon (rotated, so its outline
    cuts pixels anywhere) and 3 m around it.

    The refusal outside the burn moves the class border to the outline. Were pixels
    whose centre lies outside refused, the border would run through the outline's
    pixels and the polygon smoothing would shift it under the burn, where the lineage
    would report a band of other classes along the whole outline. Pixels the polygon
    touches keep the model's class, so the lineage reports nothing.
    """
    h = w = 200
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[1], data[2] = 60, 30
    x0, y0 = 600000, 6600000
    burned = shapely.affinity.rotate(shapely.box(x0 + 60, y0 + 60, x0 + 140, y0 + 140), 17, origin="centroid")
    tr = _transform(h)
    around = rasterio.features.rasterize(
        [(burned.buffer(3, join_style="mitre"), 1)], out_shape=(h, w), transform=tr
    ).astype(bool)
    data[:, around] = np.array([0, 5, 0, 0, 95, 0], np.uint8)[:, None]
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame({CLASS_COL: [4]}, geometry=[burned], crs=CRS).to_file(burn_path)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=0.0,
        sigma=0.0,
        despeckle_pixels=4,
        burn_layer=str(burn_path),
        burn_only=(4,),
        min_area=1000.0,
        lineage=True,
    )
    gdf, stats = run_tile("T", shapely.box(x0, y0, x0 + w, y0 + h), cfg)
    lake = gdf[gdf.source == "burn"].iloc[0]
    assert lake.burn_replaced_m2 == 0
    assert 4 not in set(gdf[gdf.source == "prediction"][CLASS_COL])
    assert stats["burn_only_left"] == 0


def test_fill_skips_every_class_refused_at_the_pixel() -> None:
    """A pixel left with no probability takes its nearest neighbour's class, unless
    that class is refused at the pixel too: here class 3, one pixel away."""
    cls = np.array([[1, 2, 3, 0]], np.uint8)
    valid = np.ones(cls.shape, bool)
    stuck = np.zeros(cls.shape, bool)
    stuck[0, 3] = True
    banned = np.zeros(cls.shape, np.uint64)
    ban(banned, [(0, stuck), (3, stuck)])
    assert banned_classes(banned[0, 3]) == (0, 3)
    assert fill_excluded(cls, [(0, stuck)], valid, (), 5.0, banned) == (1, 0)
    assert cls[0, 3] == 2


def test_settle_gives_stuck_rule_breakers_an_allowed_class() -> None:
    """Two class-4 prediction slivers that the MMU had nowhere to put: S between two
    burn polygons, S2 between a burn polygon and a class-1 polygon P (class 4 is
    burn-only). The pixels say 4, then 1, then 2: both take class 1, and S2 joins P.
    """
    x0, y0 = 600000, 6600000

    def box(a, b, c, d):
        return shapely.box(x0 + a, y0 + b, x0 + c, y0 + d)

    gdf = gpd.GeoDataFrame(
        {
            CLASS_COL: [4, 3, 4, 1, 4, 3],
            "source": [
                "burn",
                "burn",
                "prediction",
                "prediction",
                "prediction",
                "burn",
            ],
        },
        geometry=[
            box(10, 10, 20, 40),  # A
            box(20.6, 10, 30, 40),  # B
            box(20, 10, 20.6, 40),  # S
            box(30, 10, 45, 40),  # P
            box(45, 10, 45.5, 40),  # S2
            box(45.5, 10, 48, 40),
        ],
        crs=CRS,
    )
    layer = gdf[gdf.source == "burn"][[CLASS_COL, "geometry"]].reset_index(drop=True)
    probs = np.zeros((N_CLASSES, 50, 50), np.uint8)
    probs[4], probs[1], probs[2] = 80, 15, 5
    out, stats = settle_breakers(gdf, layer, CLASS_COL, (4,), (3,), 0.5, probs, _transform(50), NODATA)
    assert stats == {"settled": 2, "settled_joined": 1}
    pred = out[out.source == "prediction"]
    assert 4 not in set(pred[CLASS_COL])
    assert sorted(pred.area.round(1)) == [18.0, 465.0]  # S, and P + S2


def test_settle_widens_the_search_where_the_model_gives_only_burn_only() -> None:
    """A class-4 polygon between two burn polygons where the model gives class 4
    alone; 30 m away it gives class 2. Class 4 is burn-only, so it takes class 2."""
    x0, y0 = 600000, 6600000

    def box(a, b, c, d):
        return shapely.box(x0 + a, y0 + b, x0 + c, y0 + d)

    gdf = gpd.GeoDataFrame(
        {CLASS_COL: [4, 4, 4], "source": ["burn", "prediction", "burn"]},
        geometry=[box(10, 10, 20, 40), box(20, 10, 23, 40), box(23, 10, 33, 40)],
        crs=CRS,
    )
    layer = gdf[gdf.source == "burn"][[CLASS_COL, "geometry"]].reset_index(drop=True)
    probs = np.zeros((N_CLASSES, 100, 100), np.uint8)
    probs[4] = 100
    probs[:, :, 60:] = np.array([0, 0, 100, 0, 0, 0], np.uint8)[:, None, None]
    out, stats = settle_breakers(gdf, layer, CLASS_COL, (4,), (), 0.5, probs, _transform(100), NODATA)
    assert stats["settled"] == 1
    assert out[out.source == "prediction"][CLASS_COL].tolist() == [2]


def test_mmu_retries_a_piece_whose_neighbours_were_rule_breakers() -> None:
    """P (class 2, 2 m2) borders only B, a class-3 prediction touching a burned lake
    of class 3 (no_touch=(3,)), and reaches the lake's corner. In the first pass B
    must merge (into the land) and is no target, so P has nowhere to go; once B is
    land, P merges there too instead of staying a sub-MMU piece."""
    gdf = gpd.GeoDataFrame(
        {
            CLASS_COL: [3, 3, 1, 2],
            "source": ["burn", "prediction", "prediction", "prediction"],
        },
        geometry=[
            shapely.box(0, 0, 10, 10),  # lake
            shapely.box(10, 0, 12, 10),  # B
            shapely.box(12, 0, 40, 10),  # land
            shapely.box(10, 10, 12, 11),  # P
        ],
        crs=CRS,
    )
    out, log = apply_mmu(gdf, 100.0, no_touch=(3,), touch_distance=0.5)
    assert out[CLASS_COL].tolist() == [3, 1]
    assert out.geometry.area.tolist() == pytest.approx([100, 280 + 20 + 2])
    assert len(log) == 2


def test_exclude_classes_in_row_blocks_matches_one_block(monkeypatch) -> None:
    """The row blocks are an implementation detail: tiny blocks give the result of one."""
    from naturkart.postprocess import raster

    rng = np.random.default_rng(0)
    data = rng.integers(0, 60, (5, 37, 23)).astype(np.uint8)
    data[:, 3:5, 7:9] = NODATA
    mask = rng.random((37, 23)) > 0.3
    one = data.copy()
    stuck_one = exclude_classes(one, [(2, mask), (4, mask)])
    monkeypatch.setattr(raster, "CHUNK_PX", 23 * 3)
    blocks = data.copy()
    stuck_blocks = exclude_classes(blocks, [(2, mask), (4, mask)])
    assert np.array_equal(one, blocks)
    assert [c for c, _ in stuck_one] == [c for c, _ in stuck_blocks]
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(stuck_one, stuck_blocks, strict=True))


def test_calibration_scales_each_class_and_keeps_the_total(monkeypatch) -> None:
    """Each band times its weight, scaled back to the pixel's total; weights of 1
    change nothing, nodata and empty pixels stay, and the row blocks do not matter.
    """
    from naturkart.postprocess import raster

    data = np.zeros((3, 4, 4), np.uint8)
    data[0], data[1], data[2] = 50, 40, 10
    data[:, 0, 0] = NODATA
    data[:, 3, 3] = 0
    same = data.copy()
    calibrate_probabilities(same, (1.0, 1.0, 1.0))
    assert np.array_equal(same, data)
    calibrate_probabilities(data, (0.5, 1.0, 2.0))
    assert tuple(data[:, 1, 1]) == (29, 47, 24)  # 25, 40, 20 scaled back to 100
    assert data.argmax(axis=0)[1, 1] == 1
    assert tuple(data[:, 0, 0]) == (NODATA,) * 3
    assert tuple(data[:, 3, 3]) == (0, 0, 0)
    with pytest.raises(ValueError, match="2 weights for 3 bands"):
        calibrate_probabilities(data, (1.0, 2.0))

    rng = np.random.default_rng(0)
    data = rng.integers(0, 60, (4, 37, 23)).astype(np.uint8)
    data[:, 3:5, 7:9] = NODATA
    weights = (0.5, 1.3, 2.0, 0.7)
    one = data.copy()
    calibrate_probabilities(one, weights)
    monkeypatch.setattr(raster, "CHUNK_PX", 23 * 3)
    calibrate_probabilities(data, weights)
    assert np.array_equal(one, data)


def test_calibration_weights_move_the_argmax(tmp_path: Path) -> None:
    """Class 1 leads class 3 by 55 to 45 everywhere; a weight of 1.5 on class 3,
    from a --config list, gives the whole tile to class 3. A vector that does not
    fit the bands, or a weight that is not positive, is refused.
    """
    from click.testing import CliRunner

    from naturkart.postprocess.cli import main

    data = np.zeros((N_CLASSES, 200, 200), np.uint8)
    data[1], data[3] = 55, 45
    _write(tmp_path / "probs.tif", data)
    gpd.GeoDataFrame({"id": ["T"]}, geometry=[shapely.box(600000, 6600000, 600200, 6600200)], crs=CRS).to_file(
        tmp_path / "tiles.gpkg"
    )
    cfg = {"calibration-weights": [1, 1, 1, 1.5, 1, 1]}
    (tmp_path / "pp.yaml").write_text(yaml.safe_dump(cfg))
    args = ["run", "--raster", str(tmp_path / "probs.tif"), "--tiles"]
    args += [str(tmp_path / "tiles.gpkg"), "--tile-id-column", "id", "--output-dir"]
    args += [str(tmp_path / "out"), "--output", str(tmp_path / "out.gpkg")]
    args += ["--sigma", "0", "--smooth-iterations", "0", "--workers", "1"]
    result = CliRunner().invoke(main, [*args, "--config", str(tmp_path / "pp.yaml")])
    assert result.exit_code == 0, result.output
    gdf = gpd.read_file(tmp_path / "out.gpkg")
    assert set(gdf[CLASS_COL]) == {3}
    assert gdf.area.sum() == pytest.approx(200 * 200, abs=1)

    for bad, message in (
        ("1,1,1.5", "3 weights for the 6 bands"),
        ("1,1,1,0,1,1", "must be positive"),
        ("1,1,x,1,1,1", "expected numbers"),
    ):
        result = CliRunner().invoke(main, [*args, "--calibration-weights", bad])
        assert result.exit_code == 2 and message in result.output, result.output

    # a key without a value in --config means no calibration
    (tmp_path / "null.yaml").write_text("calibration-weights:\n")
    result = CliRunner().invoke(
        main,
        [*args, "--config", str(tmp_path / "null.yaml"), "--output-dir"]
        + [str(tmp_path / "out_null"), "--output", str(tmp_path / "out_null.gpkg")],
    )
    assert result.exit_code == 0, result.output
    assert set(gpd.read_file(tmp_path / "out_null.gpkg")[CLASS_COL]) == {1}


def test_burn_yield_keeps_the_model_class_inside_the_burn_code(tmp_path: Path) -> None:
    """Class 2 covers the western half, class 3 the eastern half; a burn polygon of
    code 1200 (class 4) covers the middle strip x 60-140. Without a yield the burn
    takes the whole strip; with 2:1200 the model's class 2 keeps x 60-100 and the
    burn keeps only x 100-140 (class 3 does not yield)."""
    x0, y0 = 600000, 6600000
    data = np.zeros((N_CLASSES, 200, 200), np.uint8)
    data[2, :, :100], data[3, :, 100:] = 100, 100
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame(
        {CLASS_COL: [4], "kode": ["1200"]},
        geometry=[shapely.box(x0 + 60, y0, x0 + 140, y0 + 200)],
        crs=CRS,
    ).to_file(burn_path)
    area = {}
    for yields in ((), ((2, "1200"),)):
        cfg = TileConfig(
            raster=str(raster),
            buffer_m=0.0,
            sigma=0.0,
            despeckle_pixels=0,
            burn_layer=str(burn_path),
            burn_code_column="kode",
            burn_yield=yields,
        )
        gdf, stats = run_tile("T", shapely.box(x0, y0, x0 + 200, y0 + 200), cfg)
        area[yields] = gdf.groupby(CLASS_COL).geometry.apply(lambda g: g.area.sum())
        assert gdf.geometry.area.sum() == pytest.approx(200 * 200, abs=1)
    assert area[()].to_dict() == pytest.approx({2: 60 * 200, 3: 60 * 200, 4: 80 * 200}, abs=2)
    assert area[((2, "1200"),)].to_dict() == pytest.approx({2: 100 * 200, 3: 60 * 200, 4: 40 * 200}, abs=2)
    assert stats["burn_yield_m2"] == pytest.approx(40 * 200, abs=2)


def test_split_class_and_a_delivery_grid_in_another_crs(tmp_path: Path) -> None:
    """Class 1 everywhere; the split layer covers the western half and the delivery
    grid has a southern and a northern cell, both stored in EPSG:3035 while the run
    is in EPSG:25833. The western half becomes the inside class (the next id, 6),
    the eastern half stays class 1; each delivery cell holds half the area; the
    polygon statistics describe the model's class 1 under the code of each side.
    """
    from click.testing import CliRunner

    from naturkart.postprocess.cli import main

    data = np.zeros((N_CLASSES, 200, 200), np.uint8)
    data[1] = 100
    _write(tmp_path / "probs.tif", data)
    gpd.GeoDataFrame({"id": ["T"]}, geometry=[shapely.box(600000, 6600000, 600200, 6600200)], crs=CRS).to_file(
        tmp_path / "tiles.gpkg"
    )
    gpd.GeoDataFrame(
        {"name": ["west"]},
        geometry=[shapely.box(599000, 6599000, 600100, 6601000)],
        crs=CRS,
    ).to_crs("EPSG:3035").to_file(tmp_path / "split.gpkg")
    gpd.GeoDataFrame(
        {"cell": ["S", "N"]},
        geometry=[
            shapely.box(599000, 6599000, 601000, 6600100),
            shapely.box(599000, 6600100, 601000, 6601000),
        ],
        crs=CRS,
    ).to_crs("EPSG:3035").to_file(tmp_path / "grid.gpkg")
    cfg = {"split-class": [["1", str(tmp_path / "split.gpkg"), "X1|inside", "Y1|outside"]]}
    (tmp_path / "pp.yaml").write_text(yaml.safe_dump(cfg))
    args = ["run", "--raster", str(tmp_path / "probs.tif"), "--tiles"]
    args += [str(tmp_path / "tiles.gpkg"), "--tile-id-column", "id", "--output-dir"]
    args += [str(tmp_path / "out"), "--output", str(tmp_path / "out.gpkg")]
    args += ["--sigma", "0", "--smooth-iterations", "0", "--workers", "1"]
    args += ["--polygon-stats", "--config", str(tmp_path / "pp.yaml")]
    args += ["--delivery-tiles", str(tmp_path / "grid.gpkg"), "--delivery-id-column"]
    result = CliRunner().invoke(main, [*args, "cell"])
    assert result.exit_code == 0, result.output
    gdf = gpd.read_file(tmp_path / "out.gpkg")
    area = gdf.groupby(CLASS_COL).geometry.apply(lambda g: g.area.sum())
    assert set(area.index) == {1, 6}
    assert area[6] == pytest.approx(100 * 200, abs=2)
    assert area[1] == pytest.approx(100 * 200, abs=2)
    assert west_of(gdf[gdf[CLASS_COL] == 6], 600100) and not west_of(gdf[gdf[CLASS_COL] == 1], 600099)
    cells = gdf.groupby("rute_fkid").geometry.apply(lambda g: g.area.sum())
    assert cells.to_dict() == pytest.approx({"S": 200 * 100, "N": 200 * 100}, abs=2)
    inside = gdf[CLASS_COL] == 6
    assert set(gdf.loc[inside, "p_X1"]) == {100}
    assert set(gdf.loc[inside, "p_Y1"]) == {0}
    assert set(gdf.loc[~inside, "p_Y1"]) == {100}
    assert set(gdf.loc[~inside, "p_X1"]) == {0}
    assert "p_1" not in gdf.columns
    assert shapely.coverage_is_valid(gdf.geometry.values)


def test_split_class_codes_on_other_rows_follow_most_of_their_area(
    tmp_path: Path,
) -> None:
    """Class 2 everywhere (60) with class 1 as the runner-up (40); class 1 is split
    by a layer over the western 70 %. The one class 2 polygon is not cut; its
    runner-up and the p_ columns name the inside code, where most of it lies.
    """
    from click.testing import CliRunner

    from naturkart.postprocess.cli import main

    data = np.zeros((N_CLASSES, 200, 200), np.uint8)
    data[2], data[1] = 60, 40
    _write(tmp_path / "probs.tif", data)
    gpd.GeoDataFrame({"id": ["T"]}, geometry=[shapely.box(600000, 6600000, 600200, 6600200)], crs=CRS).to_file(
        tmp_path / "tiles.gpkg"
    )
    gpd.GeoDataFrame(
        {"name": ["west"]},
        geometry=[shapely.box(599000, 6599000, 600140, 6601000)],
        crs=CRS,
    ).to_file(tmp_path / "split.gpkg")
    cfg = {"split-class": [["1", str(tmp_path / "split.gpkg"), "X1|inside", "Y1|outside"]]}
    (tmp_path / "pp.yaml").write_text(yaml.safe_dump(cfg))
    args = ["run", "--raster", str(tmp_path / "probs.tif"), "--tiles"]
    args += [str(tmp_path / "tiles.gpkg"), "--tile-id-column", "id", "--output-dir"]
    args += [str(tmp_path / "out"), "--output", str(tmp_path / "out.gpkg")]
    args += ["--sigma", "0", "--smooth-iterations", "0", "--workers", "1"]
    args += ["--polygon-stats", "--top-classes", "2"]
    args += ["--config", str(tmp_path / "pp.yaml")]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    gdf = gpd.read_file(tmp_path / "out.gpkg")
    assert len(gdf) == 1 and gdf[CLASS_COL].iloc[0] == 2
    row = gdf.iloc[0]
    assert (row["confidence_1"], row["class_2"], row["confidence_2"]) == (60, "X1", 40)
    assert (row["p_X1"], row["p_Y1"]) == (40, 0)


def west_of(gdf: gpd.GeoDataFrame, x: float) -> bool:
    return bool((gdf.geometry.bounds.maxx <= x + 0.01).all())


def test_qml_takes_the_split_classes_from_the_config(tmp_path: Path) -> None:
    """The lavland style gets the inside class after the class system's and the
    split class under its outside code and label, keyed on class_id as renamed."""
    from click.testing import CliRunner

    from naturkart.postprocess.cli import main

    layer = tmp_path / "kyst.gpkg"
    gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 1, 1)], crs=CRS).to_file(layer)
    vector = tmp_path / "map.gpkg"
    gpd.GeoDataFrame({CLASS_COL: [17]}, geometry=[shapely.box(0, 0, 1, 1)], crs=CRS).to_file(vector)
    spec = [
        "NA-TH01 + NA-TK03",
        str(layer),
        "NA-TK03|kystlynghei",
        "NA-TH01|avskoget hei og eng",
    ]
    cfg = {"split-class": [spec], "rename": {CLASS_COL: "band_id"}}
    (tmp_path / "pp.yaml").write_text(yaml.safe_dump(cfg))
    args = ["qml", "--class-system", "lavland", "--vector", str(vector)]
    result = CliRunner().invoke(main, [*args, "--config", str(tmp_path / "pp.yaml")])
    assert result.exit_code == 0, result.output
    text = vector.with_suffix(".qml").read_text()
    assert 'value="27"' in text and "NA-TK03 (kystlynghei)" in text
    assert "17 NA-TH01 (avskoget hei og eng)" in text
    assert "NA-TH01 + NA-TK03" not in text
    assert 'attr="band_id"' in text


def test_rules_see_the_uncalibrated_and_the_rest_the_calibrated_stack(
    tmp_path: Path,
) -> None:
    """Class 1 has 45 %, class 3 40 %, class 2 15 % everywhere, and class 1 is
    impossible where its own probability is below 50 %. A weight of 2 on class 1
    would lift it to 62 %, so a rule that saw the calibrated stack would keep it:
    it must still go. A weight of 3 on class 2 then decides between 3 and 2 in the
    argmax and the polygon statistics, which see the calibrated stack.
    """
    from click.testing import CliRunner

    from naturkart.postprocess.cli import main

    data = np.zeros((N_CLASSES, 200, 200), np.uint8)
    data[1], data[3], data[2] = 45, 40, 15
    _write(tmp_path / "probs.tif", data)
    gpd.GeoDataFrame({"id": ["T"]}, geometry=[shapely.box(600000, 6600000, 600200, 6600200)], crs=CRS).to_file(
        tmp_path / "tiles.gpkg"
    )
    args = ["run", "--raster", str(tmp_path / "probs.tif"), "--tiles"]
    args += [str(tmp_path / "tiles.gpkg"), "--tile-id-column", "id", "--output-dir"]
    args += [str(tmp_path / "out"), "--output", str(tmp_path / "out.gpkg")]
    args += ["--sigma", "0", "--smooth-iterations", "0", "--workers", "1"]
    args += ["--polygon-stats", "--rule", "1", "prob:0:1", "<", "50"]
    result = CliRunner().invoke(main, [*args, "--calibration-weights", "1,2,3,1,1,1"])
    assert result.exit_code == 0, result.output
    gdf = gpd.read_file(tmp_path / "out.gpkg")
    assert set(gdf[CLASS_COL]) == {2}
    # 0, 15 x 3, 40 scaled back to 100: class 2 53 %, class 3 47 %
    assert set(gdf["p_2"]) == {53} and set(gdf["p_3"]) == {47} and set(gdf["p_1"]) == {0}


def test_refused_fill_under_burn_rules_invents_no_class(tmp_path: Path) -> None:
    """A block the model calls class 4 alone, outside the burn (class 4 is
    burn-only); class 1 elsewhere, class 0 nowhere. The refused pixels have no
    other class, so they are filled: from class 1, never from the placeholder
    class 0 of a pixel still waiting for a fill.
    """
    h = w = 120
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[1] = 100
    data[:, 20:80, 20:80] = np.array([0, 0, 0, 0, 100, 0], np.uint8)[:, None, None]
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    x0, y0 = 600000, 6600000
    burn_path = tmp_path / "burn.gpkg"
    gpd.GeoDataFrame(
        {CLASS_COL: [4]},
        geometry=[shapely.box(x0 + 100, y0 + 10, x0 + 110, y0 + 20)],
        crs=CRS,
    ).to_file(burn_path)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=0.0,
        sigma=0.0,
        despeckle_pixels=4,
        smooth_iterations=0,
        burn_layer=str(burn_path),
        burn_only=(4,),
        min_area=500.0,
    )
    gdf, _ = run_tile("T", shapely.box(x0, y0, x0 + w, y0 + h), cfg)
    pred = gdf[gdf.source == "prediction"]
    assert set(pred[CLASS_COL]) == {1}


def test_mmu_judges_contact_against_the_whole_burn_layer() -> None:
    """A burned lake of class 3 lies just outside the coverage, so it has no row.
    P (class 1, small) lies between it and R (class 3): P may not join R, because R
    would then touch the lake. With the layer given, the MMU sees that."""
    r = shapely.box(0, 0, 49, 100)
    p = shapely.box(49, 0, 50, 100)
    land = shapely.box(0, 100, 50, 140)
    lake = shapely.box(50.2, 0, 80, 100)
    gdf = gpd.GeoDataFrame(
        {CLASS_COL: [3, 1, 1], "source": ["prediction"] * 3},
        geometry=[r, p, land],
        crs=CRS,
    )
    layer = gpd.GeoDataFrame({CLASS_COL: [3]}, geometry=[lake], crs=CRS)
    out, _ = apply_mmu(gdf, 1000.0, no_touch=(3,), touch_distance=0.5, touch_layer=layer)
    three = out[out[CLASS_COL] == 3]
    assert three.geometry.area.sum() == pytest.approx(r.area)
    out, _ = apply_mmu(gdf, 1000.0, no_touch=(3,), touch_distance=0.5)
    assert out[out[CLASS_COL] == 3].geometry.area.sum() == pytest.approx(r.area + p.area)


def test_settle_joins_only_what_it_reclassed() -> None:
    """S (class 3) touches a burned lake of class 3 and the model gives nothing but
    class 3 around it: S keeps its class, and it must not join R (class 3, apart from
    the lake), which would then touch the lake too."""
    x0, y0 = 600000, 6600000

    def box(a, b, c, d):
        return shapely.box(x0 + a, y0 + b, x0 + c, y0 + d)

    gdf = gpd.GeoDataFrame(
        {CLASS_COL: [3, 3, 3], "source": ["burn", "prediction", "prediction"]},
        geometry=[box(0, 0, 10, 40), box(10, 0, 12, 40), box(12, 0, 40, 40)],
        crs=CRS,
    )
    layer = gdf[gdf.source == "burn"][[CLASS_COL, "geometry"]].reset_index(drop=True)
    probs = np.zeros((N_CLASSES, 50, 50), np.uint8)
    probs[3] = 100
    out, stats = settle_breakers(
        gdf,
        layer,
        CLASS_COL,
        (),
        (3,),
        0.5,
        probs,
        _transform(50),
        NODATA,
        reach=(),
    )
    assert stats == {"settled": 0, "settled_joined": 0}
    assert sorted(out[out.source == "prediction"].area.round(1)) == [80.0, 1120.0]


def test_regions_cut_each_polygon_and_the_rest_joins_the_nearest(
    tmp_path: Path,
) -> None:
    """One class over 60 x 60 m; region A (x < 30, stored as two pieces) and B
    (30 <= x < 50). The polygon is cut once, on the A/B border; the strip x >= 50
    in no region joins B's piece, its nearest region; both pieces keep one parent.
    """
    h = w = 60
    data = np.zeros((N_CLASSES, h, w), np.uint8)
    data[1] = 100
    raster = tmp_path / "probs.tif"
    _write(raster, data)
    x0, y0 = 600000, 6600000
    regions = tmp_path / "regions.gpkg"
    gpd.GeoDataFrame(
        {"nr": ["A", "A", "B"]},
        geometry=[
            shapely.box(x0, y0, x0 + 30, y0 + 30),
            shapely.box(x0, y0 + 30, x0 + 30, y0 + 60),
            shapely.box(x0 + 30, y0, x0 + 50, y0 + 60),
        ],
        crs=CRS,
    ).to_file(regions)
    cfg = TileConfig(
        raster=str(raster),
        buffer_m=0.0,
        sigma=0.0,
        despeckle_pixels=0,
        smooth_iterations=0,
        region_layer=str(regions),
        region_id_column="nr",
    )
    gdf, _ = run_tile("T", shapely.box(x0, y0, x0 + w, y0 + h), cfg)
    assert sorted(gdf.nr) == ["A", "B"]
    assert gdf.set_index("nr").area_m2.to_dict() == pytest.approx({"A": 1800, "B": 1800})
    assert gdf["parent"].nunique() == 1
