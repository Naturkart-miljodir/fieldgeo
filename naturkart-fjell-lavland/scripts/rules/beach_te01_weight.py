"""Beach weight (percent) for the NA-TE01 sanddynemark rules: 100 near sandy beaches, 0 along other shores.

On a 2 m grid a shoreline cell is sand-shaped when the beach face within 20 m is wide, gentle and smooth and starts
near the high-tide level, in runs of 80 m or more on open water. The weight follows the sand share of the shoreline
around a cell (shoreline at distance d counts exp(-d / 150 m)): 0 up to 20 %, 100 from 40 %. The rule fades out, and
the weight rises to 100, within 250 m of wind deposits (type 60) in NGU's superficial deposits map ("Løsmasser") and
from 1 to 1.5 km from salt water.
Inputs: a 1 m DTM with the sea at 0 m, the highest astronomical tide (m), the distance to salt water (m) and the NGU
polygons; optionally a 50 cm DTM for beach faces that the 1 m DTM hides under its sea. The rasters are read up to
1.8 km beyond --bounds: shoreline outside them is not counted.
Output: uint8 percent on a 10 m grid, 255 = the rule does not apply.

    uv run python scripts/rules/beach_te01_weight.py --dtm data/lavland/inputs/dtm.tif \
        --hat data/lavland/postprocess/hat.vrt --dist-salt data/lavland/postprocess/dist_sea.vrt \
        --ngu data/lavland/postprocess/ngu_losmasser.gpkg --bounds 249744 6594744 252756 6597756 \
        --output beach_weight.tif
"""

import sys
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import rasterio
from loguru import logger
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from scipy import ndimage
from scipy.signal import fftconvolve

CRS = "EPSG:25833"
RES, CELL, NODATA = 2.0, 10, 255  # shoreline grid (m), output grid (m)
RADIUS, CONTEXT, DECAY = 1500, 300, 150.0  # shoreline counted around a cell, margin of the shoreline classes (m)
DISC = 20.0  # radius of the beach face measures (m)
MAX_SLOPE, MAX_ROUGH, MIN_WIDTH, MAX_EDGE, MIN_RUN = 7.5, 0.08, 6.0, 0.8, 80.0  # degrees, m, m, m above HAT, m
SHARE_ZERO, SHARE_FULL = 20.0, 40.0  # sand share (%) with weight 0 and 100
WIND_FULL, SALT_FULL, SALT_OFF = 250.0, 1000.0, 1500.0  # m from wind deposits and from salt water

Bounds = tuple[float, float, float, float]


def read(path: Path, bounds: Bounds, cell: float, resampling: Resampling) -> np.ndarray:
    """Window of a raster on a grid of ``cell`` m as float32; nodata and cells outside the raster are NaN."""
    west, south, east, north = bounds
    shape = (round((north - south) / cell), round((east - west) / cell))
    with rasterio.open(path) as src:
        window = from_bounds(*bounds, src.transform)
        data = src.read(1, window=window, boundless=True, masked=True, out_shape=shape, resampling=resampling)
    return data.astype("float32").filled(np.nan)


def thinned_dtm(path: Path, bounds: Bounds) -> np.ndarray:
    """The 1 m DTM at every second cell: per 2 m cell the cell north-west of its upper left corner."""
    west, south, east, north = bounds
    return read(path, (west - 1, south + 1, east - 1, north + 1), 1, Resampling.nearest)[::2, ::2]


def restore_beach_faces(z: np.ndarray, hat: np.ndarray, salt: np.ndarray, dtm_50cm: Path, bounds: Bounds) -> np.ndarray:
    """Fill ``z`` where the 50 cm DTM shows a sloping surface above the water inside the 1 m DTM's sea."""
    restored = np.zeros(z.shape, bool)
    flat = (z <= 0.01) & (salt <= 60)
    sea = flat & (salt <= 20)
    # only where the land edge of the sea is a step of 0.5 m or more above HAT
    step = ~sea & np.isfinite(z) & (ndimage.distance_transform_edt(~sea) <= 2) & (z - hat >= 0.5)
    if not step.any():
        return restored
    flat &= ndimage.distance_transform_edt(~step) * RES <= 60
    n = round(1024 / RES)
    for row in range(0, z.shape[0], n):
        for col in range(0, z.shape[1], n):
            block = np.s_[row : row + n, col : col + n]
            part = flat[block]
            if not part.any():
                continue
            h, w = part.shape
            box = (
                bounds[0] + col * RES,
                bounds[3] - (row + h) * RES,
                bounds[0] + (col + w) * RES,
                bounds[3] - row * RES,
            )
            z50 = read(dtm_50cm, box, RES, Resampling.average)
            # water level on the survey day: the lower quartile of the 50 cm DTM on salt water
            water = part & (salt[block] == 0) & np.isfinite(z50)
            if water.sum() >= 50:
                level = np.percentile(z50[water], 25)
            elif np.isfinite(z50[part]).any():
                level = np.nanmin(z50[part])
            else:
                continue
            smooth = ndimage.gaussian_filter(np.where(np.isfinite(z50), z50, level).astype("float32"), 1)
            gy, gx = np.gradient(smooth, RES)
            slope = np.degrees(np.arctan(np.hypot(gx, gy)))
            face = part & np.isfinite(z50) & (z50 > level + 0.6) & (z50 - hat[block] >= -0.5) & (slope >= 0.8)
            z[block][face] = z50[face]
            restored[block] = face
    return restored


def sand_shoreline(z: np.ndarray, hat: np.ndarray, salt: np.ndarray, restored: np.ndarray) -> tuple[np.ndarray, ...]:
    """Shoreline cells on open water and the sand-shaped ones among them."""
    sea = (z <= 0.01) & (salt <= 20) & ~restored
    if not sea.any():
        return sea, sea
    land = ~sea & np.isfinite(z)
    dist, nearest = ndimage.distance_transform_edt(~sea, return_indices=True)
    dist *= RES
    above_hat = z - hat
    ground = np.where(land, z, 0).astype("float32")
    gy, gx = np.gradient(ndimage.gaussian_filter(ground, 1), RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    rough = np.abs(ground - ndimage.gaussian_filter(ground, 1.5 / RES))

    # beach face: land within 60 m of the sea and up to 1 m above HAT, joined to the sea, without the first 3 m
    band = land & (dist <= 60) & (above_hat <= 1.0)
    parts, _ = ndimage.label(band | sea)
    band &= np.isin(parts, np.unique(parts[sea]))
    face = band & (dist >= 3)
    unrestored = face & ~ndimage.binary_dilation(restored, iterations=2)
    shore = land & (dist <= 1.5 * RES)

    r = round(DISC / RES)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disc = (xx * xx + yy * yy <= r * r).astype("float32")

    def in_disc(a: np.ndarray) -> np.ndarray:
        return fftconvolve(a.astype("float32"), disc, mode="same")

    n_face, n_unrestored = in_disc(face), in_disc(unrestored)
    with np.errstate(invalid="ignore", divide="ignore"):
        face_slope = in_disc(np.where(face, slope, 0)) / n_face
        face_rough = np.where(n_unrestored > 0.5, in_disc(np.where(unrestored, rough, 0)) / n_unrestored, 0.0)
    face_width = in_disc(band) * RES * RES / (2 * DISC)
    # lowest shoreline cell in the disc, m above HAT
    edge = np.where(shore & np.isfinite(above_hat), above_hat, 99).astype("float32")
    edge = ndimage.grey_erosion(edge, footprint=disc.astype(bool))
    sand = shore & (n_face != 0) & (edge < MAX_EDGE)
    sand &= (face_slope <= MAX_SLOPE) & (face_rough <= MAX_ROUGH) & (face_width >= MIN_WIDTH)
    runs, _ = ndimage.label(sand, structure=np.ones((3, 3)))
    sand &= (np.bincount(runs.ravel()) * RES >= MIN_RUN)[runs]

    # open water: wider than about 60 m and a sea body of 1 ha or more
    width = ndimage.maximum_filter(ndimage.distance_transform_edt(sea) * RES, size=int(80 / RES) + 1)
    bodies, _ = ndimage.label(sea)
    big = np.bincount(bodies.ravel()) * RES * RES >= 10000
    open_water = (width >= 30) & big[bodies[tuple(nearest)]]
    return shore & open_water, sand & open_water


def wind_deposit_distance(ngu_path: Path, bounds: Bounds) -> np.ndarray:
    """Distance (m, 10 m grid) to the wind deposits of NGU "Løsmasser", 255 = that far or farther."""
    west, south, east, north = bounds
    k = int(WIND_FULL) // CELL + 1
    shape = (round((north - south) / CELL) + 2 * k, round((east - west) / CELL) + 2 * k)
    padded = (west - k * CELL, south - k * CELL, east + k * CELL, north + k * CELL)
    wind = gpd.read_file(ngu_path, layer="LosmasseFlate", bbox=padded, where="losmassetype = 60")
    if wind.crs != CRS:
        raise click.ClickException(f"{ngu_path} is in {wind.crs}, expected {CRS}")
    if wind.empty:
        return np.full((shape[0] - 2 * k, shape[1] - 2 * k), 255.0)
    mask = rasterize(wind.geometry, out_shape=shape, transform=from_origin(padded[0], padded[3], CELL, CELL))
    return np.minimum(np.round(ndimage.distance_transform_edt(mask == 0) * CELL), 255)[k:-k, k:-k]


def ramp(v: np.ndarray, one: float, zero: float) -> np.ndarray:
    """1 at ``one``, 0 at ``zero``, linear in between."""
    return np.clip((v.astype("float64") - zero) / (one - zero), 0, 1)


def beach_term(shore: np.ndarray, sand: np.ndarray) -> np.ndarray:
    """0 to 1 on the 10 m grid inside the RADIUS margin: the ramp over the sand share of the shoreline around a cell."""
    f, r = round(CELL / RES), RADIUS // CELL
    rows, cols = shore.shape[0] // f, shore.shape[1] // f
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    kernel = np.exp(-np.hypot(xx, yy) * CELL / DECAY)

    def weighted(a: np.ndarray) -> np.ndarray:
        return fftconvolve(a.reshape(rows, f, cols, f).sum(axis=(1, 3)).astype("float64"), kernel, mode="same")

    part, total = weighted(sand), weighted(shore)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(total > 1e-9, np.clip(part / total, 0, 1), 0.0)
    share = np.round(100 * share[r:-r, r:-r])
    # a sandy shore close by counts as a share of its own
    dist = ndimage.distance_transform_edt(~sand) * RES if sand.any() else np.full(sand.shape, float(RADIUS))
    m = round(RADIUS / RES)
    dist = dist[m:-m, m:-m].reshape(rows - 2 * r, f, cols - 2 * r, f).min(axis=(1, 3))
    dist = np.minimum(np.round(dist), RADIUS)
    return ramp(np.maximum(share, 100 * np.exp(-dist / DECAY)), SHARE_FULL, SHARE_ZERO)


@click.command()
@click.option("--dtm", "dtm_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--hat", "hat_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--dist-salt", "salt_path", type=click.Path(exists=True, dir_okay=False, path_type=Path), required=True)
@click.option("--ngu", "ngu_path", type=click.Path(exists=True, path_type=Path), required=True, help="NGU Løsmasser.")
@click.option("--dtm-50cm", "dtm_50cm", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--bounds", type=float, nargs=4, required=True, help="West south east north, widened to whole 10 m.")
@click.option("--output", type=click.Path(dir_okay=False, path_type=Path), required=True)
def main(
    dtm_path: Path, hat_path: Path, salt_path: Path, ngu_path: Path, dtm_50cm: Path | None, bounds: Bounds, output: Path
) -> None:
    logger.remove()
    logger.add(sys.stderr, format="{time:HH:mm:ss} {level} {message}")

    west, south = (float(np.floor(v / CELL) * CELL) for v in bounds[:2])
    east, north = (float(np.ceil(v / CELL) * CELL) for v in bounds[2:])
    bounds = (west, south, east, north)
    margin = RADIUS + CONTEXT
    outer = (west - margin, south - margin, east + margin, north + margin)
    z = thinned_dtm(dtm_path, outer)
    hat = read(hat_path, outer, RES, Resampling.bilinear)
    salt = read(salt_path, outer, RES, Resampling.nearest)
    # no shoreline where the tide level or the distance to salt water is missing
    z[np.isnan(hat) | np.isnan(salt)] = np.nan
    restored = np.zeros(z.shape, bool)
    if dtm_50cm:
        restored = restore_beach_faces(z, hat, salt, dtm_50cm, outer)
        logger.info(f"{restored.sum() * RES * RES / 1e4:.1f} ha of beach face from the 50 cm DTM")
    shore, sand = sand_shoreline(z, hat, salt, restored)
    k = round(CONTEXT / RES)
    shore, sand = shore[k:-k, k:-k], sand[k:-k, k:-k]
    logger.info(f"{shore.sum()} shoreline cells on open water, {sand.sum()} sand-shaped")

    beach = beach_term(shore, sand)
    salt = np.nan_to_num(read(salt_path, bounds, CELL, Resampling.nearest), nan=SALT_OFF)
    applies = ramp(wind_deposit_distance(ngu_path, bounds), WIND_FULL, 0) * ramp(salt, SALT_FULL, SALT_OFF)
    weight = np.round(100 * (1 - applies * (1 - beach))).astype("uint8")
    weight[applies <= 0] = NODATA
    logger.info(
        f"{(weight != NODATA).mean():.1%} valid, {(weight == 0).mean():.1%} at 0, {(weight == 100).mean():.1%} at 100"
    )

    with rasterio.open(
        output,
        "w",
        driver="GTiff",
        dtype="uint8",
        nodata=NODATA,
        count=1,
        height=weight.shape[0],
        width=weight.shape[1],
        crs=CRS,
        transform=from_origin(west, north, CELL, CELL),
        tiled=True,
        blockxsize=512,
        blockysize=512,
        compress="zstd",
        zstd_level=1,
        predictor=2,
    ) as dst:
        dst.write(weight, 1)
    logger.info(f"wrote {output}")


if __name__ == "__main__":
    main()
