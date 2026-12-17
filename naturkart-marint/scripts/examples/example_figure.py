"""The README figure ``docs/example_areas.webp``: each example area's inputs (``data/``) and what ``pipeline.sh`` makes
of them, one row per area.

Example:
    ./pipeline.sh outputs
    uv run --group figures python scripts/examples/example_figure.py --outputs outputs --out docs/example_areas.webp
"""

import io
from pathlib import Path

import click
import geopandas as gpd
import laspy
import matplotlib
import numpy as np
import rasterio
import yaml
from loguru import logger
from matplotlib import pyplot as plt
from PIL import Image
from pyproj import Transformer
from rasterio.windows import from_bounds

from marinkart.greenlidar.habitat import LEVELS as LIDAR_HABITAT

matplotlib.use("Agg")
ROOT = Path(__file__).parents[2]
CLASSES = yaml.safe_load((ROOT / "src/marinkart/class_systems.yaml").read_text())
FONT = "Lato"
INK, MUTED, RULE = "#1f1f1f", "#6b6b6b", "#d9d9d6"
WIDTH_PX, DPI = 2050, 100
TILE, GAP, MARGIN, GROUP_GAP = 232, 18, 28, 30
TITLE_H, LABEL_H, CAPTION_H, ROW_GAP = 44, 26, 46, 14
READ_PX = 480  # pixels read per tile side


def colours(system: str) -> dict[int, tuple]:
    return {k: tuple(c / 255 for c in v["color"]) for k, v in CLASSES[system].items()}


def view(bounds) -> tuple[float, float, float, float]:
    """The square (x0, y0, x1, y1) centred on ``bounds``."""
    x0, y0, x1, y1 = bounds
    half = max(x1 - x0, y1 - y0) / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - half, cy - half, cx + half, cy + half


def read(path: Path, square, bands=1, px=READ_PX, resampling=rasterio.enums.Resampling.average) -> np.ma.MaskedArray:
    """Bands of ``path`` over ``square`` at ``px`` x ``px``, masked outside the data and on nodata."""
    with rasterio.open(path) as ds:
        a = ds.read(bands, window=from_bounds(*square, transform=ds.transform), boundless=True, masked=True,
                    out_shape=(px, px) if isinstance(bands, int) else (len(bands), px, px), resampling=resampling)
    return a


def stretch(a: np.ma.MaskedArray, lo=2, hi=98) -> np.ndarray:
    """Per-band percentile stretch to 0-1 (bands first), white where masked."""
    out = np.ones((*a.shape[1:], 3))
    valid = ~np.ma.getmaskarray(a).any(axis=0)
    for i in range(3):
        b = a[i].filled(0).astype(float)
        p0, p1 = np.percentile(b[valid], [lo, hi]) if valid.any() else (0, 1)
        out[..., i] = np.where(valid, np.clip((b - p0) / max(p1 - p0, 1e-9), 0, 1), 1)
    return out


def class_image(a: np.ma.MaskedArray, palette: dict[int, tuple], offset=0) -> np.ndarray:
    out = np.ones((*a.shape, 3))
    data = a.astype(np.int32).filled(-1)
    for k, c in palette.items():
        out[data == k + offset] = c[:3]
    return out


def hillshade(dtm: np.ma.MaskedArray, cell: float) -> np.ndarray:
    z = dtm.filled(np.nan).astype(float)
    dy, dx = np.gradient(z, cell)
    slope, aspect = np.arctan(np.hypot(dx, dy)), np.arctan2(-dx, dy)
    az, alt = np.radians(315), np.radians(45)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.ma.masked_invalid(np.clip(hs, 0, 1))


def cloud_views(path: Path, epsg: int, square, bottom: tuple[int, int], cell=0.5) -> tuple[np.ndarray, np.ndarray]:
    """Top views of a point cloud on ``square`` (EPSG:25833): RGB of the highest point per cell, and the bottom
    classes (vegetation where a cell has a vegetation point, else seabed; other points light grey)."""
    las = laspy.read(path)
    x, y = Transformer.from_crs(epsg, 25833, always_xy=True).transform(np.asarray(las.x), np.asarray(las.y))
    n = round((square[2] - square[0]) / cell)
    col = ((x - square[0]) / cell).astype(int)
    row = ((square[3] - y) / cell).astype(int)
    inside = (col >= 0) & (col < n) & (row >= 0) & (row < n)
    col, row, z = col[inside], row[inside], np.asarray(las.z)[inside]
    cls = np.asarray(las.classification)[inside]
    rgb = np.stack([np.asarray(las.red), np.asarray(las.green), np.asarray(las.blue)], axis=1)[inside].astype(float)
    rgb /= 65535 if rgb.max() > 255 else 255
    flat = row * n + col
    top = np.ones((n * n, 3))
    order = np.lexsort((z, flat))  # last per cell = highest
    last = np.r_[flat[order][1:] != flat[order][:-1], True]
    top[flat[order][last]] = rgb[order][last]
    seabed, vegetation = bottom
    classes = np.ones((n * n, 3))
    classes[flat] = (0.87, 0.87, 0.85)
    classes[flat[cls == seabed]] = colours("lidar_substrate")[0][:3]
    classes[flat[cls == vegetation]] = colours("lidar_vegetation")[2][:3]
    return top.reshape(n, n, 3), classes.reshape(n, n, 3)


def plot_polygons(ax, gdf: gpd.GeoDataFrame, colour_of, edge=None, lw=0.3, **kw):
    if len(gdf):
        gdf.plot(ax=ax, color=[colour_of(r) for r in gdf.itertuples()], edgecolor=edge or "none", linewidth=lw, **kw)


def new_row(fig, top: float, height: float) -> dict:
    """Layout state of one figure row: tiles are placed left to right, in pixels from the bottom left."""
    return {"fig": fig, "top": top, "height": height, "x": MARGIN}


def text(row: dict, x: float, y: float, s: str, **kw):
    row["fig"].text(x / WIDTH_PX, y / row["height"], s, **kw)


def heading(row: dict, name: str, note: str):
    y = row["top"] - 30
    t = row["fig"].text(MARGIN / WIDTH_PX, y / row["height"], name, fontsize=19, fontweight="bold", color=INK,
                        family=FONT)
    width = t.get_window_extent(renderer=row["fig"].canvas.get_renderer()).width
    text(row, MARGIN + width + 16, y, note, fontsize=12, color=MUTED, family=FONT)


def fit(name: str, n: int = 28) -> str:
    """``name`` shortened in the middle to ``n`` characters, so a caption stays under its tile."""
    return name if len(name) <= n else name[: n // 2 - 1] + "…" + name[-(n - n // 2):]


def group(row: dict, label: str):
    if row["x"] > MARGIN:
        row["x"] += GROUP_GAP - GAP
    text(row, row["x"], row["top"] - TITLE_H - 18, label, fontsize=11.5, fontweight="bold", color=MUTED, family=FONT)


def tile(row: dict, caption: str, filename: str, square, draw):
    y0 = row["top"] - TITLE_H - LABEL_H - TILE
    ax = row["fig"].add_axes([row["x"] / WIDTH_PX, y0 / row["height"], TILE / WIDTH_PX, TILE / row["height"]])
    ax.set_xlim(square[0], square[2])
    ax.set_ylim(square[1], square[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(RULE)
        spine.set_linewidth(0.8)
    draw(ax)
    text(row, row["x"], y0 - 20, caption, fontsize=12, fontweight="bold", color=INK, family=FONT)
    text(row, row["x"], y0 - 37, fit(filename), fontsize=9, color=MUTED, family="monospace")
    row["x"] += TILE + GAP


def raster(img, square):
    return lambda ax: ax.imshow(img, extent=(square[0], square[2], square[1], square[3]), interpolation="nearest")


def greenlidar(row: dict, area: str, title: str, out: Path):
    d = ROOT / "data/greenlidar" / area
    box = gpd.read_file(d / "aoi_predict.gpkg").total_bounds
    sq = view(box)
    spec = yaml.safe_load((d / "inputs/inputs.yaml").read_text())
    heading(row, title, f"{box[2] - box[0]:.0f} x {box[3] - box[1]:.0f} m, box {box[0]:.0f}, {box[1]:.0f} - "
                     f"{box[2]:.0f}, {box[3]:.0f} (EPSG:25833)")
    top, classes = cloud_views(d / "inputs/cloud.laz", spec["epsg"], sq, tuple(spec["bottom_classes"]))
    depth = read(d / "inputs/depth.tif", sq)
    group(row, f"In the repository: data/greenlidar/{area}/inputs/")
    tile(row, "Point cloud, top view", "cloud.laz (RGB)", sq, raster(top, sq))
    tile(row, "Seabed and vegetation", "cloud.laz (classes)", sq, raster(classes, sq))
    deepest = int(np.ceil(np.percentile(depth.compressed(), 99) / 5) * 5)
    tile(row, f"Water depth, 0-{deepest} m", "depth.tif", sq, lambda ax: ax.imshow(
        depth, extent=(sq[0], sq[2], sq[1], sq[3]), cmap="Blues", vmin=0, vmax=deepest, interpolation="nearest"))
    o = out / "greenlidar" / area
    cls = read(o / "maps/class.tif", sq, bands=[1, 2], resampling=rasterio.enums.Resampling.nearest)
    cls = np.ma.masked_equal(cls, 0)
    habitat = gpd.read_file(o / "habitat/habitat_polygons.gpkg")
    joint = gpd.read_file(o / "habitat/substrate_vegetation_polygons.gpkg")
    hab_colour = {lv["index"]: tuple(c / 255 for c in lv["color"]) for lv in LIDAR_HABITAT}
    sub_colour = {v["code"]: c for (k, v), c in zip(CLASSES["lidar_substrate"].items(), colours("lidar_substrate").values())}
    group(row, "Made by pipeline.sh: greenlidar prepare, predict, postprocess")
    tile(row, "Substrate (predict)", "maps/class.tif, band 1", sq, raster(class_image(cls[0], colours("lidar_substrate"), 1), sq))
    tile(row, "Vegetation (predict)", "maps/class.tif, band 2", sq, raster(class_image(cls[1], colours("lidar_vegetation"), 1), sq))
    tile(row, "Habitat map, final", "habitat_polygons.gpkg", sq,
             lambda ax: plot_polygons(ax, habitat, lambda r: hab_colour[r.class_id]))
    tile(row, "Habitat split by substrate", "substrate_vegetation_*.gpkg", sq, lambda ax: plot_polygons(
        ax, joint, lambda r: sub_colour.get(r.substrate, hab_colour[4]), edge="white", lw=0.4))


def sat(row: dict, area: str, title: str, out: Path):
    d = ROOT / "data/sat" / area
    box = gpd.read_file(d / "aoi_predict.gpkg").total_bounds
    sq = view(box)
    heading(row, title, f"{(box[2] - box[0]) / 1000:.1f} x {(box[3] - box[1]) / 1000:.1f} km, box {box[0]:.0f}, "
                     f"{box[1]:.0f} - {box[2]:.0f}, {box[3]:.0f} (EPSG:32633)")
    s2 = read(d / "inputs/s2.tif", sq, bands=[4, 3, 2], px=400)
    ae = read(d / "inputs/ae.tif", sq, bands=list(range(1, 65)), px=200)
    flat = ae.reshape(64, -1).T.filled(np.nan)
    valid = np.isfinite(flat).all(axis=1)
    centred = flat[valid] - flat[valid].mean(axis=0)
    pcs = np.full((flat.shape[0], 3), np.nan)
    pcs[valid] = centred @ np.linalg.svd(centred, full_matrices=False)[2][:3].T
    pcs = np.ma.masked_invalid(pcs.T.reshape(3, 200, 200))
    with rasterio.open(d / "inputs/bathy.tif") as ds:
        scale, offset = ds.scales[0], ds.offsets[0]
    bathy = read(d / "inputs/bathy.tif", sq, px=200, resampling=rasterio.enums.Resampling.nearest)
    depth = -(bathy.astype(float) * scale + offset)
    group(row, f"In the repository: data/sat/{area}/inputs/")
    tile(row, "Sentinel-2, true colour", "s2.tif (12 bands)", sq, raster(stretch(s2), sq))
    tile(row, "AlphaEarth 2025", "ae.tif (64 bands)", sq, raster(stretch(pcs), sq))
    tile(row, "Depth, clamped at 30 m", "bathy.tif", sq, lambda ax: ax.imshow(
        np.ma.masked_less(depth, 0), extent=(sq[0], sq[2], sq[1], sq[3]), cmap="Blues", vmin=0, vmax=30,
        interpolation="nearest"))
    p = out / "sat" / area
    nearest = rasterio.enums.Resampling.nearest
    sub = read(p / "predict/sat_subveg_substrate_class.tif", sq, px=400, resampling=nearest)
    veg = read(p / "predict/sat_subveg_vegetation_class.tif", sq, px=400, resampling=nearest)
    mi = read(p / "predict/sat_subveg_substrate_scaled_mi.vrt", sq, px=400)
    habitat = gpd.read_file(p / "postprocess/habitat_polygons.gpkg")
    group(row, "Made by pipeline.sh: sat predict, postprocess")
    tile(row, "Substrate (predict)", "…_substrate_class.tif", sq, raster(class_image(sub, colours("sat_substrate")), sq))
    tile(row, "Vegetation (predict)", "…_vegetation_class.tif", sq, raster(class_image(veg, colours("sat_vegetation")), sq))
    tile(row, "Uncertainty (substrate)", "…_substrate_scaled_mi.vrt", sq, lambda ax: ax.imshow(
        mi, extent=(sq[0], sq[2], sq[1], sq[3]), cmap="Reds", vmin=0, vmax=40, interpolation="nearest"))
    tile(row, "Habitat map, final (T19)", "habitat_polygons.gpkg", sq,
             lambda ax: plot_polygons(ax, habitat, lambda r: colours("marint")[r.class_id]))


def detections(row: dict, product: str, area: str, title: str, out: Path, threshold: int, zoom_m: float):
    d = ROOT / "data" / product / area
    box = gpd.read_file(d / "aoi_predict.gpkg").total_bounds
    sq = view(box)
    heading(row, title, f"{(box[2] - box[0]) / 1000:.1f} x {(box[3] - box[1]) / 1000:.1f} km, box {box[0]:.1f}, "
                     f"{box[1]:.1f} - {box[2]:.1f}, {box[3]:.1f} (EPSG:25833)")
    inp = d / "inputs"
    rgb = read(inp / "rgb.tif", sq, bands=[1, 2, 3])
    dtm = read(inp / "dtm.tif", sq)
    chm = read(inp / "chm.tif", sq)
    layers = {name: gpd.read_file(inp / f"{name}.gpkg").clip(sq) for name in
              ("water_mask", "coast_band_50m", "buildings", "roads", "strandberg") if (inp / f"{name}.gpkg").exists()}

    def postprocess_layers(ax):
        layers["water_mask"].plot(ax=ax, color="#c9e3f5", edgecolor="none")
        layers["coast_band_50m"].plot(ax=ax, color="#f3d9a6", edgecolor="none", alpha=0.8)
        if "strandberg" in layers:
            layers["strandberg"].plot(ax=ax, color="#b9a3d6", edgecolor="none")
        layers["roads"].plot(ax=ax, color="#5a5a5a", edgecolor="none")
        layers["buildings"].plot(ax=ax, color="#c0392b", edgecolor="none")

    group(row, f"In the repository: data/{product}/{area}/inputs/")
    tile(row, "Orthophoto, 0.5 m", "rgb.tif", sq, raster(stretch(rgb, 0.5, 99.5), sq))
    shade = hillshade(dtm, (sq[2] - sq[0]) / READ_PX)
    tile(row, "Terrain model, 1 m", "dtm.tif (hillshade)", sq, lambda ax: ax.imshow(
        shade, extent=(sq[0], sq[2], sq[1], sq[3]), cmap="gray", vmin=0, vmax=1, interpolation="nearest"))
    tile(row, "Canopy height, 1 m", "chm.tif", sq, lambda ax: ax.imshow(
        np.ma.masked_less_equal(chm, 0.2), extent=(sq[0], sq[2], sq[1], sq[3]), cmap="Greens", vmin=0, vmax=10,
        interpolation="nearest"))
    tile(row, "Postprocess layers", f"{len(layers)} .gpkg layers", sq, postprocess_layers)
    o = out / product / area
    prob = read(o / f"predict/{product}_{product}_raw.tif", sq, bands=2, resampling=rasterio.enums.Resampling.max)
    every = gpd.read_file(o / f"postprocess/{product}_ge{threshold}.gpkg")
    kept = gpd.read_file(o / f"postprocess/{product}_ge{threshold}_filtered.gpkg")
    dropped = every[~every.geometry.representative_point().within(kept.union_all())] if len(kept) else every
    spec = yaml.safe_load(next((ROOT / "models" / product).glob("*/model.json")).read_text())
    colour = tuple(c / 255 for c in spec["outputs"][0]["levels"][1]["color"])
    grey = np.dot(stretch(rgb, 0.5, 99.5), [0.3, 0.59, 0.11])
    background = np.repeat(0.55 + 0.45 * grey[..., None], 3, axis=2)

    def detections_on_photo(ax, gdf):
        ax.imshow(background, extent=(sq[0], sq[2], sq[1], sq[3]))
        if len(gdf):
            gdf.buffer(4).plot(ax=ax, color=colour, edgecolor="#1f1f1f", linewidth=0.3)

    # the zoom centres on the largest polygon the filter removed (else the largest kept one)
    pool = (dropped if len(dropped) else every).geometry
    if len(pool):
        cx, cy = pool.loc[pool.area.idxmax()].centroid.coords[0]
    else:
        cx, cy = (sq[0] + sq[2]) / 2, (sq[1] + sq[3]) / 2
    zq = (cx - zoom_m / 2, cy - zoom_m / 2, cx + zoom_m / 2, cy + zoom_m / 2)
    zoom_rgb = stretch(read(inp / "rgb.tif", zq, bands=[1, 2, 3]), 0.5, 99.5)

    def zoom(ax):
        ax.imshow(zoom_rgb, extent=(zq[0], zq[2], zq[1], zq[3]))
        dropped.boundary.plot(ax=ax, color="#ffd23f", linewidth=1.2, linestyle=(0, (3, 2)))
        if len(kept):
            kept.boundary.plot(ax=ax, color="#ffd23f", linewidth=1.6)

    group(row, "Made by pipeline.sh: predict, postprocess")
    tile(row, "Probability (predict)", f"{product}_*_raw.tif", sq, lambda ax: ax.imshow(
        np.ma.masked_less(prob, 5), extent=(sq[0], sq[2], sq[1], sq[3]), cmap="YlGnBu", vmin=0, vmax=100,
        interpolation="nearest"))
    tile(row, f"All polygons (>= {threshold} %)", f"{product}_ge{threshold}.gpkg", sq,
             lambda ax: detections_on_photo(ax, every))
    tile(row, "Filtered polygons", f"…_ge{threshold}_filtered.gpkg", sq,
             lambda ax: detections_on_photo(ax, kept))
    tile(row, f"Zoom, {zoom_m:.0f} m", "dashed: filtered out", zq, zoom)


ROWS = [
    ("greenlidar", "runde", "Greenlidar: Runde, Møre og Romsdal"),
    ("greenlidar", "fjoloy", "Greenlidar: Fjøløy, Rogaland"),
    ("sat", "hamaroy", "Satellite: Hamarøy, Nordland"),
    ("sat", "langesund", "Satellite: Langesund, Telemark"),
    ("helofytt", "lindesnes", "Helofytt: Lindesnes, Agder"),
    ("littoralbasseng", "fjoloy", "Littoralbasseng: Fjøløy, Rogaland"),
]


@click.command()
@click.option("--outputs", type=click.Path(exists=True, file_okay=False, path_type=Path), default=Path("outputs"),
              show_default=True, help="Output folder of pipeline.sh.")
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path), default=Path("docs/example_areas.webp"),
              show_default=True, help="The figure (WebP).")
def main(outputs: Path, out: Path):
    """Draw the example areas figure of the README."""
    row_h = TITLE_H + LABEL_H + TILE + CAPTION_H + ROW_GAP
    height = 2 * MARGIN + row_h * len(ROWS) - ROW_GAP
    fig = plt.figure(figsize=(WIDTH_PX / DPI, height / DPI), dpi=DPI, facecolor="white")
    top = height - MARGIN
    for i, (product, area, title) in enumerate(ROWS):
        logger.info(f"{product} {area}")
        row = new_row(fig, top, height)
        if product == "greenlidar":
            greenlidar(row, area, title, outputs)
        elif product == "sat":
            sat(row, area, title, outputs)
        elif product == "helofytt":
            detections(row, product, area, title, outputs, 95, 300)
        else:
            detections(row, product, area, title, outputs, 80, 120)
        top -= row_h
        if i < len(ROWS) - 1:
            fig.add_artist(plt.Line2D([MARGIN / WIDTH_PX, 1 - MARGIN / WIDTH_PX], [(top + ROW_GAP / 2) / height] * 2,
                                      color=RULE, linewidth=1))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, facecolor="white")
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.open(buf).convert("RGB").save(out, "WEBP", quality=82, method=6)
    logger.info(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
