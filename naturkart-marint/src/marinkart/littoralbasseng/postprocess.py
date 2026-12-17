"""Vector products of a littoralbasseng prediction: every detection, and the review product of the likely basins.

One pair of GeoPackages per threshold, ``<name>_ge<T>.gpkg`` and ``<name>_ge<T>_filtered.gpkg``, and for every
threshold below ``core`` the pair ``<name>_ge<T>core<core>``: the ``ge<T>`` polygons that overlap a ``ge<core>`` one,
the strong detections with the looser outline (``n_core<core>`` counts the overlaps).

Each threshold is vectorized by ``marinkart.detections.vectorize`` with the water mask excluded, so the sea is never
detected, and with ``clip_aoi`` inside the AOI only (the delivery's AOI was the 50 m coastline band on land: nothing
is detected beyond it and a polygon ends at its edge), then attributed:

    dist_shore     metres to the shoreline, the boundary of the water mask (unsigned)
    fkb_overlap    the names of the ``overlaps`` layers the polygon touches or null (a DTM artefact); the delivery used
                   the kommune's FKB-Bygning and FKB-Veg surfaces
    chm_p90        90th percentile of the canopy height model inside the polygon (m); null without CHM
    dtm_median     median of the DTM inside the polygon, metres above sea level (an attribute, not a filter)
    in_strandberg  the polygon touches a ``strandberg`` polygon (the lavland map's strandberg, NA-TC01)
    false_positive empty, for a reviewer to fill in

The filtered product keeps the polygons touching no ``overlaps`` layer, with ``dist_shore`` between ``shore_min`` and
``shore_max`` and ``chm_p90`` at most ``chm_max`` (or unknown), and with ``filter_strandberg`` only those with
``in_strandberg``.
"""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger

from marinkart.detections import overlaps, raster_percentile, shoreline_distance, touches, vectorize, write_layer

DELIVERED = {  # the options of the delivered run (20261118_delivery_littoral_v1)
    "thresholds": (80,),
    "core": 95,
    "sigma": 2.0,
    "min_pixels": 64,
    "clip_aoi": True,
    "shore_min": 1.0,
    "shore_max": 50.0,
    "chm_max": 1.0,
    "filter_strandberg": True,
}


def attributes(gdf: gpd.GeoDataFrame, water_mask: Path, overlap_layers: dict[str, str | Path], chm: Path,
               dtm: Path | None, strandberg: Path | None) -> gpd.GeoDataFrame:
    """The attributes of the module docstring."""
    gdf["dist_shore"] = shoreline_distance(gdf, water_mask).abs().round(1)
    gdf["fkb_overlap"] = overlaps(gdf, overlap_layers)
    gdf["chm_p90"] = raster_percentile(chm, gdf.geometry.values, 90, gdf.crs).round(2)
    if dtm:
        gdf["dtm_median"] = raster_percentile(dtm, gdf.geometry.values, 50, gdf.crs).round(2)
    if strandberg:
        gdf["in_strandberg"] = touches(gdf, strandberg)
        logger.info(f"{int(gdf.in_strandberg.sum())} polygons touch the strandberg layer")
    gdf["false_positive"] = pd.array([None] * len(gdf), dtype="string")
    return gdf


def postprocess(prediction: Path, aoi: Path, output_dir: Path, water_mask: Path, overlap_layers: dict[str, str | Path],
                chm: Path, dtm: Path | None = None, strandberg: Path | None = None, name: str = "littoralbasseng",
                band: int = 2, **options) -> dict[int, gpd.GeoDataFrame]:
    """Write the products of the module docstring to ``output_dir``; returns every threshold's polygons.
    ``options`` override DELIVERED."""
    unknown = set(options) - set(DELIVERED)
    if unknown:
        raise ValueError(f"unknown options {sorted(unknown)}")
    o = DELIVERED | options
    if o["filter_strandberg"] and not strandberg:
        raise ValueError("filter_strandberg needs a strandberg layer (or turn the filter off)")
    output_dir = Path(output_dir)
    core = o["core"]
    products = {}
    for t in o["thresholds"]:
        logger.info(f"== threshold {t}")
        gdf = vectorize(prediction, aoi, band=band, threshold=t, sigma=o["sigma"], min_pixels=o["min_pixels"],
                        exclude=water_mask, clip=o["clip_aoi"])
        if gdf.empty:
            logger.warning(f"nothing at or above {t}: the ge{t} products are empty")
            write_layer(gdf, output_dir / f"{name}_ge{t}.gpkg")
            write_layer(gdf, output_dir / f"{name}_ge{t}_filtered.gpkg")
            continue
        products[t] = attributes(gdf, water_mask, overlap_layers, chm, dtm, strandberg)

    if core in products:
        tree = shapely.STRtree(products[core].geometry.values)
        for t, gdf in products.items():
            if t < core:
                hits = tree.query(gdf.geometry.values, predicate="intersects")[0]
                gdf[f"n_core{core}"] = np.bincount(hits, minlength=len(gdf))
    elif any(t < core for t in products):
        logger.info(f"no ge{core} polygons: no core products")

    for t, gdf in products.items():
        keep = (
            gdf.fkb_overlap.isna()
            & gdf.dist_shore.between(o["shore_min"], o["shore_max"])
            & ~(gdf.chm_p90 > o["chm_max"])
        )
        if o["filter_strandberg"]:
            keep &= gdf.in_strandberg
        write_layer(gdf, output_dir / f"{name}_ge{t}.gpkg")
        write_layer(gdf[keep], output_dir / f"{name}_ge{t}_filtered.gpkg")
        if f"n_core{core}" in gdf:
            is_core = gdf[f"n_core{core}"] > 0
            write_layer(gdf[is_core], output_dir / f"{name}_ge{t}core{core}.gpkg")
            write_layer(gdf[is_core & keep], output_dir / f"{name}_ge{t}core{core}_filtered.gpkg")
    return products
