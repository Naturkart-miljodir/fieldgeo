"""Detection polygons and their attributes (helofytt, littoralbasseng) on hand-made rasters and layers."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin

from marinkart.detections import overlaps, read_polygons, shoreline_distance, split_layer, vectorize

CRS = "EPSG:25833"
X0, Y0, PIXEL = 1000.0, 7000.0, 0.5


def prediction(path, blocks):
    """A 2-band probability raster (background, class) in percent, the class 100 inside each (row, col, size)."""
    a = np.zeros((2, 400, 400), np.uint8)
    for r, c, n in blocks:
        a[1, r:r + n, c:c + n] = 100
    a[0] = 100 - a[1]
    with rasterio.open(path, "w", driver="GTiff", dtype="uint8", count=2, height=400, width=400, crs=CRS,
                       transform=from_origin(X0, Y0, PIXEL, PIXEL), nodata=255) as ds:
        ds.write(a)
    return path


def layer(path, geoms):
    gpd.GeoDataFrame(geometry=list(geoms), crs=CRS).to_file(path, layer=path.stem)
    return path


@pytest.fixture
def area(tmp_path):
    return layer(tmp_path / "aoi.gpkg", [shapely.box(X0, Y0 - 200, X0 + 200, Y0)])


def test_threshold_sieve_and_window_seams(tmp_path, area):
    # a 60 px block across the seam of 128 px windows and a 3 px block under min_pixels
    pred = prediction(tmp_path / "pred.tif", [(100, 100, 60), (300, 300, 3)])
    gdf = vectorize(pred, area, threshold=95, sigma=0, min_pixels=16, window=128)
    assert len(gdf) == 1
    assert gdf.area_m2.iloc[0] == pytest.approx(60 * 60 * PIXEL**2, rel=0.03)
    assert gdf.p50.iloc[0] == 100 and bool(gdf.in_aoi.iloc[0])


def test_nothing_above_threshold(tmp_path, area):
    pred = prediction(tmp_path / "pred.tif", [])
    assert vectorize(pred, area, sigma=0).empty


def test_exclude_removes_pixels(tmp_path, area):
    pred = prediction(tmp_path / "pred.tif", [(100, 100, 60)])
    sea = layer(tmp_path / "sea.gpkg", [shapely.box(X0, Y0 - 200, X0 + 200, Y0)])
    assert vectorize(pred, area, sigma=0, exclude=sea).empty


def test_shoreline_distance_is_signed(tmp_path):
    sea = layer(tmp_path / "sea.gpkg", [shapely.box(10_000, -20_000, 40_000, 20_000)])  # the shoreline is x = 10,000
    polys = gpd.GeoDataFrame(geometry=[
        shapely.box(9_900, 0, 9_950, 10),     # on land, 50 m from the shore
        shapely.box(10_100, 0, 10_150, 10),   # at sea, 100 m out
        shapely.box(9_990, 0, 10_010, 10),    # across the shoreline
    ], crs=CRS)
    d = shoreline_distance(polys, sea)
    assert d.tolist() == pytest.approx([-50, 100, 0])


def test_overlaps_names_every_layer_touched(tmp_path):
    polys = gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 10, 10), shapely.box(100, 0, 110, 10),
                                       shapely.box(200, 0, 210, 10)], crs=CRS)
    buildings = layer(tmp_path / "buildings.gpkg", [shapely.box(5, 5, 6, 6), shapely.box(105, 5, 106, 6)])
    roads = layer(tmp_path / "roads.gpkg", [shapely.box(0, 9, 300, 11).difference(shapely.box(190, 0, 220, 20))])
    names = overlaps(polys, {"bygning": buildings, "veg": roads})
    assert names.fillna("").tolist() == ["bygning,veg", "bygning,veg", ""]


def test_split_layer_and_several_layers(tmp_path):
    path = tmp_path / "two.gpkg"
    gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 1, 1)], crs=CRS).to_file(path, layer="a")
    gpd.GeoDataFrame(geometry=[shapely.box(0, 0, 1, 1), shapely.box(2, 2, 3, 3)], crs=CRS).to_file(path, layer="b")
    assert split_layer(f"{path}:b") == (path, "b")
    assert split_layer(path) == (path, None)
    assert len(read_polygons(f"{path}:b", CRS)) == 2
    with pytest.raises(ValueError):
        read_polygons(path, CRS)
