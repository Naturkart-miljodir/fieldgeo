"""Detection polygons of the binary models (helofytt, littoralbasseng) and the attributes their filters use.

Ported from the scripts the deliveries ran (marint_geoml tags 20261204_delivery_helofytter and
20261204_delivery_littoral: vectorize_predictions.py, postprocess_helofytt.py, postprocess_littoralbasseng.py) with
the same computations; only the inputs changed: the FKB building and road surfaces of a kommune are now any vector
layers (``overlaps``), and the shoreline is the boundary of one sea mask.

**Polygons** (``vectorize``). The class probability band is read in windows that touch the AOI, each with a halo so
the smoothing sees real context, Gaussian-smoothed (nodata at weight zero), kept at or above the threshold, sieved
below ``min_pixels`` (4-connected), polygonized window by window and merged across window seams. Pixels under the
``exclude`` polygons (the sea, for the littoral basins) are treated as nodata before the smoothing; with ``clip`` so
are the pixels outside the AOI. The pixel staircase is taken out of each outline: densify to the pixel size,
Visvalingam-Whyatt simplify, densify again, Taubin smoothing (rounds corners without shrinking), simplify. Each
polygon gets the 25th/50th/75th percentile of the probability inside it, ``in_aoi`` (it touches the AOI), and with a
DTM ``dtm_median``; polygons whose median DTM is above ``max_elevation`` are dropped.

**Attributes**: ``shoreline_distance`` (signed metres to the sea mask's boundary), ``overlaps`` (which layers a
polygon touches), ``touches`` and ``raster_percentile`` (a percentile of a raster inside each polygon).
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import rasterio.features
import shapely
from loguru import logger
from rasterio.windows import Window, from_bounds
from scipy.ndimage import gaussian_filter
from shapely.geometry import box, shape

TAUBIN_LAMBDA = 0.5
TAUBIN_MU = -0.53
SHORE_MARGIN = 5000  # m of sea mask read around the polygons


def smooth_probabilities(a: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing by normalized convolution; invalid pixels weigh zero."""
    weight = gaussian_filter(valid.astype("float32"), sigma, mode="constant")
    band = gaussian_filter(np.where(valid, a, 0).astype("float32"), sigma, mode="constant")
    return band / np.maximum(weight, 1e-6)


def taubin(poly: shapely.Polygon, iterations: int) -> shapely.Polygon:
    """Taubin lambda/mu smoothing of every ring: a shrinking step, then an inflating one, per iteration."""
    rings = []
    for ring in (poly.exterior, *poly.interiors):
        pts = shapely.get_coordinates(ring)[:-1]
        for _ in range(iterations):
            for factor in (TAUBIN_LAMBDA, TAUBIN_MU):
                mid = (np.roll(pts, 1, axis=0) + np.roll(pts, -1, axis=0)) / 2
                pts = pts + factor * (mid - pts)
        rings.append(np.vstack([pts, pts[:1]]))
    return shapely.Polygon(rings[0], rings[1:])


def smooth_outlines(geoms: np.ndarray, pixel: float, tolerance: float, iterations: int) -> np.ndarray:
    """densify -> Visvalingam-Whyatt -> densify -> Taubin -> Visvalingam-Whyatt (a ring left with few vertices
    would collapse under Taubin rather than round, hence the second densify)."""
    g = shapely.segmentize(geoms, pixel)
    g = shapely.coverage_simplify(g, tolerance, simplify_boundary=True)
    if iterations > 0:
        g = shapely.segmentize(g, pixel)
        g = np.array([taubin(p, iterations) for p in g])
    g = shapely.coverage_simplify(g, tolerance, simplify_boundary=True)
    return shapely.make_valid(g)


def zonal_percentiles(geoms: np.ndarray, path: str | Path, band: int, q: list[float]) -> np.ndarray:
    """Percentiles of a band over the pixels each polygon touches (all_touched); NaN where it has no data."""
    out = np.full((len(geoms), len(q)), np.nan)
    with rasterio.open(path) as src:
        for i, g in enumerate(geoms):
            win = from_bounds(*g.bounds, transform=src.transform).round_offsets().round_lengths()
            win = Window(win.col_off, win.row_off, max(win.width, 1), max(win.height, 1))
            inside = rasterio.features.rasterize([(g, 1)], out_shape=(win.height, win.width),
                                                 transform=src.window_transform(win), fill=0, dtype="uint8",
                                                 all_touched=True).astype(bool)
            z = src.read(band, window=win, boundless=True, fill_value=src.nodata)[inside]
            z = z[z != src.nodata]
            if z.size:
                out[i] = np.percentile(z, q)
    return out


def split_layer(spec: str | Path) -> tuple[Path, str | None]:
    """'file' or 'file:layer' (a layer of a multi-layer file) -> (file, layer)."""
    s = str(spec)
    if Path(s).exists():
        return Path(s), None
    path, sep, layer = s.rpartition(":")
    if sep and Path(path).exists():
        return Path(path), layer
    raise FileNotFoundError(s)


def read_polygons(spec: str | Path, crs, bbox: tuple | None = None) -> gpd.GeoSeries:
    """The features of a vector file ('file' or 'file:layer') meeting ``bbox`` (in ``crs``), in ``crs``. A file with
    several layers needs the layer named."""
    path, layer = split_layer(spec)
    if layer is None:
        layers = [name for name, _ in pyogrio.list_layers(path)]
        if len(layers) > 1:
            raise ValueError(f"{path} has the layers {layers}: name one as {path}:<layer>")
    layer_crs = gpd.read_file(path, layer=layer, rows=0).crs
    query = None
    if bbox is not None:
        query = tuple(gpd.GeoSeries([box(*bbox)], crs=crs).to_crs(layer_crs).total_bounds)
    gdf = gpd.read_file(path, layer=layer, bbox=query)
    return gdf.geometry.to_crs(crs) if gdf.crs != crs else gdf.geometry


def vectorize(pred: str | Path, aoi: str | Path, band: int = 2, threshold: int = 95, sigma: float = 4.0,
              min_pixels: int = 16, tolerance: float = 1.0, smooth_iterations: int = 8, dtm: str | Path | None = None,
              max_elevation: float = 3.0, exclude: str | Path | None = None, window: int = 8192,
              clip: bool = False) -> gpd.GeoDataFrame:
    """The polygons of ``pred`` at ``threshold`` (module docstring), largest first; empty when nothing reaches it."""
    halo = int(np.ceil(4 * sigma))
    with rasterio.open(pred) as src:
        pixel = abs(src.transform.a)
        extent = box(*src.bounds)
        aoi_geoms = read_polygons(aoi, src.crs, tuple(src.bounds)).values
        logger.info(f"{len(aoi_geoms)} AOI features in the raster extent")
        tree = shapely.STRtree(aoi_geoms)
        nodata = src.nodata
        excluded = np.array([])
        if exclude:
            excluded = shapely.intersection(read_polygons(exclude, src.crs, tuple(src.bounds)).values, extent)
            excluded = excluded[~shapely.is_empty(excluded)]
            logger.info(f"{len(excluded)} exclude polygons cover {shapely.area(excluded).sum() / 1e6:.1f} km2")
        inner, edge = [], []  # complete polygons / pieces cut by a window edge
        for row in range(0, src.height, window):
            for col in range(0, src.width, window):
                win = Window(col, row, min(window, src.width - col), min(window, src.height - row))
                wb = rasterio.windows.bounds(win, src.transform)
                if len(tree.query(box(*wb), predicate="intersects")) == 0:
                    continue
                # read with a halo so the smoothing and the sieve see across the window edge, then crop back
                r0, c0 = max(0, row - halo), max(0, col - halo)
                r1, c1 = min(src.height, row + win.height + halo), min(src.width, col + win.width + halo)
                hwin = Window(c0, r0, c1 - c0, r1 - r0)
                a = src.read(band, window=hwin)
                valid = a != nodata
                hb = rasterio.windows.bounds(hwin, src.transform)
                if clip:
                    valid &= rasterio.features.rasterize(
                        aoi_geoms[tree.query(box(*hb), predicate="intersects")], out_shape=a.shape,
                        transform=src.window_transform(hwin), fill=0, default_value=1, dtype="uint8").astype(bool)
                cut = [g for g in (shapely.clip_by_rect(excluded, *hb) if len(excluded) else []) if not g.is_empty]
                if cut:
                    valid &= ~rasterio.features.rasterize(cut, out_shape=a.shape, transform=src.window_transform(hwin),
                                                          fill=0, default_value=1, dtype="uint8").astype(bool)
                if sigma > 0:
                    a = smooth_probabilities(a, valid, sigma)
                m = (a >= threshold) & valid
                if min_pixels > 1:
                    m = rasterio.features.sieve(m.astype("uint8"), min_pixels, connectivity=4).astype(bool)
                m = m[row - r0: row - r0 + win.height, col - c0: col - c0 + win.width]
                if not m.any():
                    continue
                raw = np.array([shape(g) for g, _ in rasterio.features.shapes(
                    m.astype("uint8"), mask=m, connectivity=4, transform=src.window_transform(win))])
                b = shapely.bounds(raw)
                on_edge = (b[:, 0] <= wb[0]) | (b[:, 1] <= wb[1]) | (b[:, 2] >= wb[2]) | (b[:, 3] >= wb[3])
                inner.extend(raw[~on_edge])
                edge.extend(raw[on_edge])
        crs = src.crs
    if not inner and not edge:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    orig = np.array(inner + list(shapely.get_parts(shapely.union_all(edge))))
    in_aoi = np.zeros(len(orig), dtype=bool)
    in_aoi[np.unique(tree.query(orig, predicate="intersects")[0])] = True
    geom = smooth_outlines(orig, pixel, tolerance * pixel, smooth_iterations)
    gdf = gpd.GeoDataFrame({"in_aoi": in_aoi}, geometry=geom, crs=crs).explode(ignore_index=True)
    # make_valid can leave lines and sub-pixel parts where a smoothed outline crossed itself
    gdf = gdf[(gdf.geom_type == "Polygon") & (gdf.area >= pixel**2)]
    p = zonal_percentiles(gdf.geometry.values, pred, band, [25, 50, 75])
    gdf["p25"], gdf["p50"], gdf["p75"] = p.T.round()
    if dtm:
        gdf["dtm_median"] = zonal_percentiles(gdf.geometry.values, dtm, 1, [50])[:, 0]
        high = gdf.dtm_median > max_elevation
        logger.info(f"{int(high.sum())} polygons ({gdf.area[high].sum() / 1e4:.1f} ha) above {max_elevation} m "
                    f"dropped, {int(gdf.dtm_median.isna().sum())} without DTM")
        gdf = gdf[~high]
    gdf["area_m2"] = gdf.area.round(1)
    gdf["threshold"] = threshold
    logger.info(f"{len(gdf)} polygons at >= {threshold}, {gdf.area.sum() / 1e4:.2f} ha")
    return gdf.sort_values("area_m2", ascending=False).reset_index(drop=True)


def shoreline_distance(gdf: gpd.GeoDataFrame, sea_mask: str | Path) -> pd.Series:
    """Signed metres from each polygon to the shoreline, the boundary of the (dissolved) sea polygons within
    SHORE_MARGIN of the polygons: positive at sea, negative on land, 0 on the shoreline. The sea is cut to that box
    and the cut edges are not shoreline; a water mask cut to a smaller extent must reach well beyond the polygons."""
    minx, miny, maxx, maxy = gdf.total_bounds
    bbox = (minx - SHORE_MARGIN, miny - SHORE_MARGIN, maxx + SHORE_MARGIN, maxy + SHORE_MARGIN)
    sea = read_polygons(sea_mask, gdf.crs, bbox).clip_by_rect(*bbox).make_valid().explode(index_parts=False)
    sea = sea[sea.geom_type == "Polygon"]
    lines = sea.boundary.explode(index_parts=False)
    coords, idx = shapely.get_coordinates(lines.values, return_index=True)
    same = idx[1:] == idx[:-1]
    seg = np.stack([coords[:-1][same], coords[1:][same]], axis=1)
    on_edge = np.zeros(len(seg), dtype=bool)
    for axis, value in ((0, bbox[0]), (0, bbox[2]), (1, bbox[1]), (1, bbox[3])):
        on_edge |= (seg[:, 0, axis] == value) & (seg[:, 1, axis] == value)
    shore = gpd.GeoDataFrame(geometry=shapely.linestrings(seg[~on_edge]), crs=gdf.crs)
    logger.info(f"{len(sea)} sea polygons, {len(shore)} shoreline segments")
    joined = gpd.sjoin_nearest(gdf[["geometry"]], shore, how="left", distance_col="d")
    d = joined[~joined.index.duplicated()]["d"]
    # a polygon off the shoreline lies wholly at sea or wholly on land, so one point of it tells which
    at_sea = intersects_any(gpd.GeoDataFrame(geometry=gdf.representative_point()), sea)
    return d.where(d == 0, d * np.where(at_sea, 1.0, -1.0))


def intersects_any(gdf: gpd.GeoDataFrame, geoms: gpd.GeoSeries) -> np.ndarray:
    """Whether each feature of ``gdf`` intersects one of ``geoms``."""
    hit = np.zeros(len(gdf), dtype=bool)
    if len(geoms):
        hit[np.unique(gdf.sindex.query(geoms, predicate="intersects")[1])] = True
    return hit


def touches(gdf: gpd.GeoDataFrame, path: str | Path) -> np.ndarray:
    """Whether each polygon touches a feature of the vector file ``path``."""
    return intersects_any(gdf, read_polygons(path, gdf.crs, tuple(gdf.total_bounds)))


def overlaps(gdf: gpd.GeoDataFrame, layers: dict[str, str | Path]) -> pd.arrays.StringArray:
    """Which of the named layers each polygon touches, as 'name1,name2', or null (the delivered ``fkb_overlap``:
    bygning = FKB-Bygning, veg = FKB-Veg surfaces)."""
    hits = {}
    for name, path in layers.items():
        hits[name] = touches(gdf, path)
        logger.info(f"{name}: {int(hits[name].sum())} polygons touch {Path(str(path)).name}")
    names = [",".join(k for k in layers if hits[k][i]) or None for i in range(len(gdf))]
    return pd.array(names, dtype="string")


def raster_percentile(path: str | Path, geoms: np.ndarray, q: float, crs, threads: int = 8) -> np.ndarray:
    """``q``-th percentile of the raster over the pixels whose centre lies in each polygon; NaN without data."""

    def chunk(part: np.ndarray) -> np.ndarray:
        out = np.full(len(part), np.nan)
        with rasterio.open(path) as src:
            if src.crs != crs:
                raise ValueError(f"{path} is not in {crs}")
            for i, g in enumerate(part):
                win = from_bounds(*g.bounds, transform=src.transform).round_offsets().round_lengths()
                win = Window(win.col_off, win.row_off, max(win.width, 1), max(win.height, 1))
                a = src.read(1, window=win, boundless=True, masked=True)
                inside = rasterio.features.rasterize([(g, 1)], out_shape=a.shape,
                                                     transform=src.window_transform(win), fill=0,
                                                     dtype="uint8").astype(bool)
                z = a[inside].compressed()
                if z.size:
                    out[i] = np.percentile(z, q)
        return out

    with ThreadPoolExecutor(threads) as pool:
        parts = list(pool.map(chunk, np.array_split(geoms, threads)))
    return np.concatenate(parts)


def write_layer(gdf: gpd.GeoDataFrame, path: Path) -> None:
    """GeoPackage with the layer named after the file (QGIS shows the product name)."""
    from marinkart.postprocess.io import write_vector

    write_vector(gdf, path, layer=path.stem)
