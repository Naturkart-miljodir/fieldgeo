#!/bin/bash

# Dataset paths - modify these as needed
DATASET_PATHS=(
    "/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/sallir/fjell/sallir_fjell_field_20250928.gpkg"
    "/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/sallir/fjell/sallir_fjell_digital_20250928.gpkg"
    "/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/sallir/fjell/falk_filtered_20250928.gpkg"
    "/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/internal_projects/19097_Fjellkartlegging_NiN/natur_i_vern_filtered_fjell_20250928.gpkg"
    "/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/internal_projects/19097_Fjellkartlegging_NiN/md_naturtyper_filtered_fjell_20250928.gpkg"
    "/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/sallir/fjell/ice_polygons_20250928.gpkg"
    "/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/sallir/fjell/water_polygons_20250928.gpkg"
)

# Dataset names (optional - will use filenames if not provided)
DATASET_NAMES=(
    "sallir_fjell_field"
    "sallir_fjell_digital"
    "falk"
    "natur_i_vern"
    "md_naturtyper"
    "ice_polygons"
    "water_polygons"
)

# Output paths
FILE_STEM="fjell_project_and_external_20250928"
FJELL_ROOT="/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/internal_projects/19097_Fjellkartlegging_NiN"

OUTPUT_PATH="$FJELL_ROOT/${FILE_STEM}.gpkg"
SUMMARY_PATH="$FJELL_ROOT/${FILE_STEM}_ht_summary.csv"

# Options
ENCODING="one_hot"  # or "none"
NO_GEOMETRY=""   # set to "--no-geometry" to exclude geometry
RESOLVE_OVERLAPS="--resolve-overlaps"
RES_STRATEGY="--overlap-strategy dataset_priority"

echo "Merging NiN datasets..."
echo "Datasets: ${DATASET_PATHS[*]}"
echo "Output: $OUTPUT_PATH"
echo "Summary: $SUMMARY_PATH"

# Build the command
CMD="uv run nin-tools create-ml-dataset"

# Add dataset paths
for path in "${DATASET_PATHS[@]}"; do
    CMD="$CMD \"$path\""
done

# Add dataset names if provided
if [ ${#DATASET_NAMES[@]} -gt 0 ]; then
    for name in "${DATASET_NAMES[@]}"; do
        CMD="$CMD -n \"$name\""
    done
fi

# Add other options
CMD="$CMD -o \"$OUTPUT_PATH\""
CMD="$CMD -s \"$SUMMARY_PATH\""
CMD="$CMD -e $ENCODING"
CMD="$CMD $NO_GEOMETRY"
CMD="$CMD $RESOLVE_OVERLAPS"
CMD="$CMD $RES_STRATEGY"

echo "Running: $CMD"
eval $CMD

echo "DONE!"
echo "Validating dataset..."

uv run nin-tools validate-dataset \
    $OUTPUT_PATH -v
