#!/bin/bash

# Dataset paths - modify these as needed
DATASET_PATHS=(
    "/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/internal_projects/19097_Fjellkartlegging_NiN/ano_filtered_250m2_buffered_fjell_20250928.gpkg"
)

# Dataset names (optional - will use filenames if not provided)
DATASET_NAMES=(
    "ano"
)

# Output paths
FJELL_ROOT="/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/internal_projects/19097_Fjellkartlegging_NiN"
OUTPUT_PATH="$FJELL_ROOT/fjell_ano_test_set_onehot_20250928.gpkg"
SUMMARY_PATH="$FJELL_ROOT/fjell_ano_test_set_onehot_20250928_ht_summary.csv"

# Options
ENCODING="one_hot"  # or "none"
NO_GEOMETRY=""   # set to "--no-geometry" to exclude geometry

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
CMD="$CMD --verbose"

echo "Running: $CMD"
eval $CMD