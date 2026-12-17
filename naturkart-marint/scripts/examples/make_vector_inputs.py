"""Open vector inputs of the examples' postprocess, in place of the FKB layers of the Marint Naturkart delivery.

The delivered runs read FKB (Kartverket's detailed base map), which is licensed to Norge digitalt parties and cannot
be published in an open repository. The examples use open data in its place: the sea of N50 Kartdata (Kartverket,
CC BY 4.0) and the buildings and roads of OpenStreetMap (ODbL). ``detections`` writes the helofytt and
littoralbasseng layers:

    water_mask.gpkg      the sea: N50 Arealdekke, objtype Havflate, dissolved, cut to the bounds + 2 km so the cut
                         edges lie far from the shore (the delivery: the FKB sea mask out to the grunnlinje + 1 nm)
    coast_band_50m.gpkg  the AOI of the postprocess: within 50 m of the N50 shoreline, on both sides (helofytt) or on
                         land only (littoralbasseng), cut to the bounds
    buildings.gpkg       OpenStreetMap buildings (the delivery: FKB-Bygning surfaces)
    roads.gpkg           OpenStreetMap roads, lines buffered by 2 m (the delivery: FKB-Veg road surfaces)
    strandberg.gpkg      with --strandberg: the strandberg (NA-TC01) polygons of the lavland map (NKL), FieldGeo's
                         final delivery to Miljødirektoratet of 1 December 2026

``sat`` writes the satellite map's:

    sea.gpkg             the AOI: the N50 sea cut to the box (the delivery: the FKB sea mask, molos and quays cut out)
    tile.gpkg            the processing tiles: the box cut at the 50 km cell lines of the delivered national run, one
                         tile per cell

The delivered satellite run also burned the FKB floating docks in as ANTHRO; the examples have no burn layer.

Example:
    uv run python scripts/examples/make_vector_inputs.py detections data/littoralbasseng/fjoloy/inputs \\
        --bounds=-39968.5,6587739.5,-37936.5,6590267.5 --product littoralbasseng \\
        --osm /mnt/g/.../vestlandet-260914-free.gpkg/vestlandet.gpkg \\
        --strandberg /mnt/g/.../nkl-nin-hovedtyper-class_norge_2026_25833.gpkg
    uv run python scripts/examples/make_vector_inputs.py sat data/sat/hamaroy/postprocess \\
        --bounds=516670,7541630,521790,7545135
"""

import math
from pathlib import Path

import click
import geopandas as gpd
import pandas as pd
import pyogrio
import shapely
from crop_example import record_source
from loguru import logger

from marinkart.postprocess.io import write_vector

CRS = "EPSG:25833"
N50 = "/mnt/g/08_RSA_Proc/External_data/geonorge/basisdata/N50/Basisdata_0000_Norge_25833_N50Kartdata_FGDB.gdb"
N50_LAYER = "N50_Arealdekke_omrade"
SEA = "objtype = 'Havflate'"
N50_SRC = "N50 Kartdata (Kartverket, CC BY 4.0), layer N50_Arealdekke_omrade, objtype Havflate"
OSM_SRC = "OpenStreetMap contributors, ODbL 1.0 (Geofabrik free extract of 14 September 2026, {})"
NKL_SRC = ("Lavland naturkart (NKL), final delivery of 1 December 2026 (FieldGeo for Miljødirektoratet), "
           "nkl-nin-hovedtyper-class_norge_2026_25833.gpkg")
CELL = 50_000
BAND_M = 50.0
ROAD_BUFFER = 2.0
WATER_MARGIN = 2000
MARGIN = 200


def read(path: str, layer: str | None, bounds: tuple, where: str | None = None) -> gpd.GeoDataFrame:
    """Features meeting ``bounds`` (EPSG:25833) of a layer in any CRS, in EPSG:25833."""
    crs = pyogrio.read_info(path, layer=layer)["crs"]
    bbox = tuple(gpd.GeoSeries([shapely.box(*bounds)], crs=CRS).to_crs(crs).total_bounds)
    gdf = pyogrio.read_dataframe(path, layer=layer, bbox=bbox, where=where).to_crs(CRS)
    return gdf[gdf.intersects(shapely.box(*bounds))].reset_index(drop=True)


def grow(bounds: tuple, m: float) -> tuple:
    return (bounds[0] - m, bounds[1] - m, bounds[2] + m, bounds[3] + m)


def write(gdf: gpd.GeoDataFrame, out: Path, source: str, how: str) -> None:
    write_vector(gdf, out, layer=out.stem)
    record_source(out, {"file": out.name, "source": source, "how": how})


def polygons(geom: shapely.Geometry) -> gpd.GeoDataFrame:
    """The polygon parts of ``geom``, one row each."""
    parts = [p for p in shapely.get_parts(geom) if p.geom_type == "Polygon" and p.area > 0]
    return gpd.GeoDataFrame(geometry=parts, crs=CRS)


def sea_in(bounds: tuple) -> shapely.Geometry:
    """The N50 sea cut to ``bounds``, dissolved (N50 stores it in pieces whose shared edges are not shoreline)."""
    sea = read(N50, N50_LAYER, bounds, where=SEA)
    return shapely.union_all(shapely.intersection(sea.geometry.values, shapely.box(*bounds)))


@click.group()
def main() -> None:
    """Open vector inputs (N50 sea, OpenStreetMap buildings and roads) of the examples' postprocess."""


@main.command()
@click.argument("out_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--bounds", required=True, help="xmin,ymin,xmax,ymax of the example inputs (EPSG:25833).")
@click.option("--product", type=click.Choice(["helofytt", "littoralbasseng"]), required=True,
              help="Coast band on both sides of the shoreline (helofytt) or on land only (littoralbasseng).")
@click.option("--osm", required=True, type=click.Path(exists=True, dir_okay=False),
              help="Geofabrik free GeoPackage extract of the region (buildings and roads).")
@click.option("--strandberg", type=click.Path(exists=True, dir_okay=False), default=None,
              help="The NKL polygon delivery: writes strandberg.gpkg.")
def detections(out_dir: Path, bounds: str, product: str, osm: str, strandberg: str | None) -> None:
    """helofytt / littoralbasseng: water mask, coast band, buildings, roads (+ strandberg)."""
    b = tuple(float(v) for v in bounds.split(","))

    wb = grow(b, WATER_MARGIN)
    sea = sea_in(wb)
    water = polygons(sea)
    write(water, out_dir / "water_mask.gpkg", N50_SRC,
          f"dissolved and cut to the bounds + {WATER_MARGIN} m {tuple(round(v, 1) for v in wb)}; {len(water)} polygons")

    inner = shapely.box(*grow(wb, -1))  # the cut edges are not shoreline
    zone = shapely.buffer(shapely.intersection(shapely.boundary(sea), inner), BAND_M)
    if product == "littoralbasseng":
        zone = shapely.difference(zone, sea)
    band = polygons(shapely.intersection(zone, shapely.box(*b)))
    write(band, out_dir / "coast_band_50m.gpkg", N50_SRC,
          f"within {BAND_M:.0f} m of the shoreline (the boundary of the dissolved sea), "
          f"{'on both sides' if product == 'helofytt' else 'on land only'}, cut to the bounds {b}; {len(band)} "
          f"polygons, {band.area.sum() / 1e4:.1f} ha")

    ob = grow(b, MARGIN)
    osm_src = OSM_SRC.format(Path(osm).name)
    bld = read(osm, "gis_osm_buildings_a_free", ob)[["osm_id", "type", "geometry"]]
    write(bld, out_dir / "buildings.gpkg", osm_src,
          f"layer gis_osm_buildings_a_free meeting the bounds + {MARGIN} m; {len(bld)} buildings")
    roads = read(osm, "gis_osm_roads_free", ob)[["osm_id", "fclass", "geometry"]]
    roads["geometry"] = roads.buffer(ROAD_BUFFER)
    write(roads, out_dir / "roads.gpkg", osm_src,
          f"layer gis_osm_roads_free (every fclass) meeting the bounds + {MARGIN} m, buffered by {ROAD_BUFFER:.0f} m "
          f"as road surfaces; {len(roads)} roads")

    if strandberg:
        s = read(strandberg, pyogrio.list_layers(strandberg)[0][0], ob, where="nin_type = 'strandberg'")
        s = s[["nin_kode_fkid", "nin_type", "geometry"]]
        write(s, out_dir / "strandberg.gpkg", NKL_SRC,
              f"the polygons with nin_type = 'strandberg' (NA-TC01) meeting the bounds + {MARGIN} m; {len(s)} polygons")
    logger.info(f"wrote the vector inputs of {out_dir}")


def cells(bounds: tuple) -> list[tuple[str, tuple]]:
    """The 50 km cells of the delivered national run that ``bounds`` meets: (name, the part of bounds in it)."""
    out = []
    for i in range(math.floor(bounds[0] / CELL), math.ceil(bounds[2] / CELL)):
        for j in range(math.floor(bounds[1] / CELL), math.ceil(bounds[3] / CELL)):
            part = (max(bounds[0], i * CELL), max(bounds[1], j * CELL),
                    min(bounds[2], (i + 1) * CELL), min(bounds[3], (j + 1) * CELL))
            out.append((f"E{i * 50}_N{j * 50}", part))
    return out


@main.command()
@click.argument("out_dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--bounds", required=True,
              help="xmin,ymin,xmax,ymax of the predicted box (EPSG:32633, taken as EPSG:25833: the identity).")
def sat(out_dir: Path, bounds: str) -> None:
    """sat: the sea in the box, and the box cut into the delivered processing tiles."""
    b = tuple(float(v) for v in bounds.split(","))
    sea = polygons(sea_in(b))
    write(sea, out_dir / "sea.gpkg", N50_SRC,
          f"dissolved and cut to the predicted box {b}; {len(sea)} polygons, {sea.area.sum() / 1e6:.2f} km2")
    tiles = [{"tile_id": name, "geometry": shapely.box(*part)} for name, part in cells(b)]
    tile = gpd.GeoDataFrame(tiles, crs=CRS)
    write(tile, out_dir / "tile.gpkg", "the predicted box (aoi_predict.gpkg)",
          "cut at the 50 km cell lines of the delivered run, one processing tile per cell (tile_id = the cell)")


if __name__ == "__main__":
    pd.options.mode.copy_on_write = True
    main()
