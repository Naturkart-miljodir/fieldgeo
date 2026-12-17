import glob

import geopandas as gpd
import pandas as pd
import rasterio
from shapely.geometry import box

pattern = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/copernicus/VPP-2022-S2-SPROD/*.tif"  # noqa: E501

windows = []
for file in glob.glob(pattern):
    with rasterio.open(file) as src:
        window = gpd.GeoDataFrame(geometry=[box(*src.bounds)], crs=src.crs)
        window["filename"] = file  # Add the filename to a new column
        windows.append(window.to_crs(epsg=32633))

gdf = gpd.GeoDataFrame(pd.concat(windows))
gdf.reset_index(drop=True, inplace=True)
gdf.to_file("windows.gpkg", driver="GPKG")
