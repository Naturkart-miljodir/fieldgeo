"""
Script to merge old fjell data with water and ice polygons from new dataset.

This script:
1. Reads old data from nin3_labels_20241124.gpkg (with NA-F and NA-I columns)
2. Reads new data and filters to water_polygons and ice_polygons only
3. Reprojects old data to match new data's CRS
4. Appends water/ice polygons to old data (mapping NA-IA01 → NA-I)
5. Renames NA-I → NA-IA01 in the final dataset
6. Saves the result to a new geopackage
"""

import geopandas as gpd
import pandas as pd
from pathlib import Path

from nin_tools.file_utils import save_geodataframe_robust

# Define file paths
OLD_DATA_PATH = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Refereransedata/merged/nin3_labels_20241124.gpkg"
NEW_DATA_PATH = "/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/internal_projects/19097_Fjellkartlegging_NiN/fjell_project_20250928.gpkg"
OUTPUT_PATH = "/mnt/s/Projects/19097_Fjellkartlegging_NiN/Refereransedata/merged/nin3_labels_with_water_ice_epsg25833_20241124.gpkg"


def main():
    print("=" * 70)
    print("STEP 1: Reading old data...")
    print("=" * 70)
    old_data = gpd.read_file(OLD_DATA_PATH)
    print(f"Old data shape: {old_data.shape}")
    print(f"Old data CRS: {old_data.crs}")
    print(f"Old data columns: {list(old_data.columns)}")

    print("\n" + "=" * 70)
    print("STEP 2: Reading new data and filtering to water/ice polygons...")
    print("=" * 70)
    new_data = gpd.read_file(NEW_DATA_PATH)
    print(f"New data shape: {new_data.shape}")
    print(f"New data CRS: {new_data.crs}")

    # Filter to only water and ice polygons
    water_ice = new_data[new_data['source_dataset'].isin(['water_polygons', 'ice_polygons'])].copy()
    print(f"Water polygons: {len(new_data[new_data['source_dataset'] == 'water_polygons'])}")
    print(f"Ice polygons: {len(new_data[new_data['source_dataset'] == 'ice_polygons'])}")
    print(f"Total water + ice: {len(water_ice)}")

    print("\n" + "=" * 70)
    print("STEP 3: Reprojecting old data to match new data CRS...")
    print("=" * 70)
    print(f"Reprojecting old data from {old_data.crs} to {new_data.crs}")
    old_data = old_data.to_crs(new_data.crs)

    print("\n" + "=" * 70)
    print("STEP 4: Preparing water/ice data to match old data structure...")
    print("=" * 70)

    # Create a new dataframe for water/ice with matching structure
    water_ice_prepared = gpd.GeoDataFrame(geometry=water_ice.geometry, crs=new_data.crs)

    # Map nin_name to class and source_dataset to source
    water_ice_prepared['class'] = water_ice['nin_name']
    water_ice_prepared['source'] = water_ice['source_dataset']

    # Add all the NA-* columns from old data
    # Get all columns except class, source, and geometry
    old_columns = [col for col in old_data.columns if col not in ['class', 'source', 'geometry']]

    for col in old_columns:
        if col == 'NA-F':
            # Use NA-F from water/ice data
            water_ice_prepared['NA-F'] = water_ice['NA-F'].values
        elif col == 'NA-I':
            # Map NA-IA01 from water/ice to NA-I (to match old data structure)
            water_ice_prepared['NA-I'] = water_ice['NA-IA01'].values
        else:
            # Set other NA-* columns to 0 for water/ice polygons
            water_ice_prepared[col] = 0

    print(f"Water/ice prepared shape: {water_ice_prepared.shape}")
    print(f"Water/ice prepared columns: {list(water_ice_prepared.columns)}")

    print("\n" + "=" * 70)
    print("STEP 5: Combining datasets...")
    print("=" * 70)

    # Ensure column order matches
    final_columns = list(old_data.columns)
    water_ice_prepared = water_ice_prepared[final_columns]

    # Combine the datasets
    combined = pd.concat([old_data, water_ice_prepared], ignore_index=True)

    print(f"Combined data shape: {combined.shape}")

    print("\n" + "=" * 70)
    print("STEP 6: Renaming NA-I → NA-IA01...")
    print("=" * 70)

    # Rename NA-I to NA-IA01
    combined = combined.rename(columns={'NA-I': 'NA-IA01'})

    print(f"Final CRS: {combined.crs}")
    print(f"Final columns: {list(combined.columns)}")

    # Show summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"Total rows: {len(combined)}")
    print(f"  - Original old data: {len(old_data)}")
    print(f"  - Water/ice polygons: {len(water_ice_prepared)}")

    print("\nSource distribution:")
    print(combined['source'].value_counts())

    print("\nNA-F distribution:")
    print(combined['NA-F'].value_counts())

    print("\nNA-IA01 distribution:")
    print(combined['NA-IA01'].value_counts())

    print("\n" + "=" * 70)
    print("STEP 7: Saving to output file...")
    print("=" * 70)

    # Save the result using robust save function for network filesystems
    print(f"Saving to: {OUTPUT_PATH}")
    save_geodataframe_robust(combined, OUTPUT_PATH, driver="GPKG")

    print("\n" + "=" * 70)
    print("✓ DONE!")
    print("=" * 70)
    print(f"Output file: {OUTPUT_PATH}")
    print(f"Total rows: {len(combined)}")
    print(f"Total columns: {len(combined.columns)}")
    print(f"Final CRS: {combined.crs}")


if __name__ == "__main__":
    main()
