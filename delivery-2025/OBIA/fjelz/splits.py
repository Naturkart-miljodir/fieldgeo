import geopandas as gpd
import numpy as np
from shapely.geometry import box


def load_norway_aoi(crs=None):
    """
    Load a simple AOI for Norway using Natural Earth data.

    Parameters
    ----------
    crs : str or int, optional
        Target CRS to reproject to (e.g., 'EPSG:25833' or 25833)

    Returns
    -------
    geopandas.GeoDataFrame
        GeoDataFrame containing Norway's geometry
    """
    url = (
        "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip"
    )
    world = gpd.read_file(url)
    norway = world[world.NAME == "Norway"]

    if crs is not None:
        norway = norway.to_crs(crs)

    return norway


def make_splits(aoi, grid_size=10000, n_splits=10, random_state=43):
    """
    Create spatial tiles and assign them to splits for cross-validation.

    Parameters
    ----------
    aoi : geopandas.GeoDataFrame
        Area of interest geodataframe defining the region to tile
    grid_size : float
        Size of grid tiles in meters (assumes CRS units are in meters)
    n_splits : int
        Number of splits to create
    random_state : int
        Random state for reproducible split assignment

    Returns
    -------
    geopandas.GeoDataFrame
        GeoDataFrame containing tile geometries with tile_id and split_id columns
    """
    # Get bounds of the AOI
    minx, miny, maxx, maxy = aoi.total_bounds

    # Create grid tiles
    tiles = []
    tile_id = 0

    x = minx
    while x < maxx:
        y = miny
        while y < maxy:
            # Create tile geometry
            tile_geom = box(x, y, x + grid_size, y + grid_size)
            tiles.append({"tile_id": tile_id, "geometry": tile_geom})
            tile_id += 1
            y += grid_size
        x += grid_size

    # Create geodataframe from tiles
    tiles_gdf = gpd.GeoDataFrame(tiles, crs=aoi.crs)

    # Assign tiles to splits equally
    rng = np.random.default_rng(random_state)
    tile_ids = np.arange(len(tiles))
    rng.shuffle(tile_ids)
    tile_to_split = {tile: i % n_splits for i, tile in enumerate(tile_ids)}

    # Add split_id column to tiles_gdf
    tiles_gdf["split_id"] = tiles_gdf["tile_id"].map(tile_to_split)

    return tiles_gdf


def split_data(gdf, tiles_gdf):
    """
    Split data into splits based on tile assignments, handling duplicates.

    Parameters
    ----------
    gdf : geopandas.GeoDataFrame
        Input geodataframe containing the geometries to split
    tiles_gdf : geopandas.GeoDataFrame
        GeoDataFrame containing tile geometries with tile_id and split_id columns

    Returns
    -------
    geopandas.GeoDataFrame
        Original geodataframe with 'tile_id' and 'split_id' columns added
    """
    # Spatial join tiles with input geodataframe
    gdf_with_tiles = gpd.sjoin(gdf, tiles_gdf, how="left", predicate="intersects")

    # Remove duplicate entries - keep first tile_id for each polygon
    gdf_with_tiles = gdf_with_tiles.drop_duplicates(
        subset=gdf_with_tiles.columns.difference(
            ["tile_id", "split_id", "index_right"]
        ).tolist(),
        keep="first",
    )

    # Drop the index_right column from sjoin
    if "index_right" in gdf_with_tiles.columns:
        gdf_with_tiles = gdf_with_tiles.drop(columns=["index_right"])

    return gdf_with_tiles
