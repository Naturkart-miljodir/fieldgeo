"""Vector products of a helofytt prediction: every detection, and the likely reed beds among them.

The polygons are those of ``marinkart.detections.vectorize`` (smoothed probability at ``threshold``, sieve, smoothed
outlines, ``in_aoi``, ``p25``/``p50``/``p75``, ``dtm_median`` and the ``max_elevation`` drop), with three attributes
more:

    dist_shore   metres from the polygon to the shoreline, the boundary of the water mask, signed: positive at sea,
                 negative on land; 0 when the polygon touches or crosses the shoreline
    fkb_overlap  the names of the ``overlaps`` layers the polygon touches ('bygning', 'veg', 'bygning,veg') or null;
                 the delivery used the kommune's FKB-Bygning and FKB-Veg surfaces
    chm_p50      median of the canopy height model inside the polygon (m); null without CHM. Tens of metres over open
                 water is a DSM artefact (power lines, bridges), not reeds

The filtered product keeps the polygons within ``shore_max`` of the shoreline on either side, smaller than
``area_max``, touching no ``overlaps`` layer and with ``chm_p50`` at most ``chm_max`` (or unknown).
"""

from pathlib import Path

import geopandas as gpd
from loguru import logger

from marinkart.detections import overlaps, raster_percentile, shoreline_distance, vectorize, write_layer

DELIVERED = {  # the options of the delivered run (20261124_coast_helofytt_v2)
    "threshold": 95,
    "sigma": 4.0,
    "min_pixels": 16,
    "max_elevation": 3.0,
    "shore_max": 30.0,
    "area_max": 100000.0,
    "chm_max": 5.0,
}


def postprocess(prediction: Path, aoi: Path, output_dir: Path, water_mask: Path, overlap_layers: dict[str, str | Path],
                chm: Path, dtm: Path | None = None, name: str = "helofytt", band: int = 2,
                **options) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Write ``<name>_ge<T>.gpkg`` (every polygon) and ``<name>_ge<T>_filtered.gpkg`` to ``output_dir``; both empty
    when nothing reaches the threshold. ``options`` override DELIVERED."""
    unknown = set(options) - set(DELIVERED)
    if unknown:
        raise ValueError(f"unknown options {sorted(unknown)}")
    o = DELIVERED | options
    gdf = vectorize(prediction, aoi, band=band, threshold=o["threshold"], sigma=o["sigma"],
                    min_pixels=o["min_pixels"], dtm=dtm, max_elevation=o["max_elevation"])
    out = Path(output_dir) / f"{name}_ge{o['threshold']}.gpkg"
    out_filtered = out.with_name(f"{out.stem}_filtered.gpkg")
    if gdf.empty:
        logger.warning(f"nothing at or above {o['threshold']}: the products are empty")
        write_layer(gdf, out)
        write_layer(gdf, out_filtered)
        return gdf, gdf
    gdf["dist_shore"] = shoreline_distance(gdf, water_mask).round(1)
    gdf["fkb_overlap"] = overlaps(gdf, overlap_layers)
    gdf["chm_p50"] = raster_percentile(chm, gdf.geometry.values, 50, gdf.crs).round(2)
    logger.info(
        f"{len(gdf)} polygons: {(gdf.dist_shore > 0).sum()} at sea, {(gdf.dist_shore == 0).sum()} on the shoreline, "
        f"{(gdf.dist_shore < 0).sum()} on land, {gdf.fkb_overlap.notna().sum()} touch an overlap layer, "
        f"{(gdf.chm_p50 > o['chm_max']).sum()} with chm_p50 above {o['chm_max']} m"
    )
    keep = (
        (gdf.dist_shore.abs() < o["shore_max"])
        & (gdf.area_m2 < o["area_max"])
        & gdf.fkb_overlap.isna()
        & ~(gdf.chm_p50 > o["chm_max"])
    )
    write_layer(gdf, out)
    write_layer(gdf[keep], out_filtered)
    return gdf, gdf[keep]
