import click
import geopandas as gpd
import numpy as np
import pandas as pd
from loguru import logger
from pathlib import Path

@click.command()
@click.argument("input_folder", type=click.Path(exists=True))
@click.argument("output_file", type=click.Path())
@click.option(
    "--epsg-id",
    type=int,
    required=True,
    help="EPSG code for the coordinate reference system",
)
@click.option(
    "--kartlegger",
    type=str,
    required=False,
    default="Kine Hals Bødker",
    help="Name of the kartlegger (default: Kine Hals Bødker)",
)
def line2polygon(input_folder, output_file, epsg_id, kartlegger="Kine Hals Bødker"):
    """Convert line shapefiles to polygons and merge them."""
    input_folder = Path(input_folder)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Converting and merging data for {output_file.stem}")

    shapefiles = list(input_folder.rglob("*.shp"))
    gdfs = []
    for shapefile in shapefiles:
        gdf = gpd.read_file(shapefile)
        gdf = gdf.rename(columns={'RecNum': 'id'})
        gdf["geometry"] = gdf.polygonize()
        gdf["H_type"] = shapefile.stem
        gdf["H_type"] = "NA-" + gdf["H_type"].str.split("_", expand=False).str[0]
        gdf = gdf.assign(KE_type=None, UF=None, KI=None, SV=None, Kommentar=None, Usikkerhet=None, Kartlegger=kartlegger,Dato=shapefile.parts[-2])
        # Move the 'geometry' column to the last position
        gdf = gdf[[col for col in gdf.columns if col != "geometry"] + ["geometry"]]
        gdfs.append(gdf)
    
    gdf = gpd.GeoDataFrame(pd.concat(gdfs))
    gdf = gdf.set_crs(crs=epsg_id, allow_override=True)
    
    logger.info(f"Removed {gdf[~gdf.is_valid].shape[0]} invalid geometries")
    gdf = gdf[gdf.is_valid]
    
    logger.info(f"Dropped {gdf.shape[0] - gdf.drop_duplicates().shape[0]} duplicate geometries")
    gdf = gdf.drop_duplicates()
    gdf["id"] = np.arange(gdf.shape[0])
    gdf.index = np.arange(gdf.shape[0])
    gdf.to_file(output_file)
    logger.info(f"File saved at {output_file}")

if __name__ == "__main__":
    line2polygon()