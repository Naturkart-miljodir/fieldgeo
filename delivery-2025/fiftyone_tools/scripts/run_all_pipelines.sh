#!/bin/bash
# Script to run the complete pipeline for all random_tiles config files
# This runs prepare-predictions-raster → extract → prepare-polygon for each config
# Generated: 2026-02-01

set -e  # Exit on any error

# Configuration
CONFIG_DIR="./configs"
LOG_DIR="./logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Create log directory if it doesn't exist
mkdir -p "$LOG_DIR"

# List of all config files to process
# Each config processes a different Norwegian habitat type with 3000 samples
CONFIGS=(
    "random_tiles_vann_detections_segmentations.yaml"
    "random_tiles_is_og_snosystemer_detections_segmentations.yaml"
    "random_tiles_nakent_berg_detections_segmentations.yaml"
    "random_tiles_arktisk_alpin_hei_leside_detections_segmentations.yaml"
    "random_tiles_arktisk_alpin_grasmark_detections_segmentations.yaml"
    "random_tiles_snoleie_detections_segmentations.yaml"
    "random_tiles_rasmark_detections_segmentations.yaml"
    "random_tiles_rabbe_detections_segmentations.yaml"
    "random_tiles_aktiv_skredmark_detections_segmentations.yaml"
    "random_tiles_oppfrysningsmark_detections_segmentations.yaml"
    "random_tiles_nakne_losmasser_detections_segmentations.yaml"
    "random_tiles_apen_jordvannsmyr_detections_segmentations.yaml"
    "random_tiles_grunnkilde_detections_segmentations.yaml"
    "random_tiles_vat_kildesnoleie_detections_segmentations.yaml"
)

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Print header
echo "=========================================="
echo "FiftyOne Pipeline Batch Processor"
echo "Processing ${#CONFIGS[@]} config files"
echo "Start time: $(date)"
echo "Log directory: $LOG_DIR"
echo "=========================================="
echo ""

# Track overall progress
TOTAL=${#CONFIGS[@]}
CURRENT=0
FAILED=()

# Process each config file
for config in "${CONFIGS[@]}"; do
    CURRENT=$((CURRENT + 1))

    echo -e "${YELLOW}[$CURRENT/$TOTAL] Processing: $config${NC}"
    echo "----------------------------------------"
    echo "Start time: $(date +%H:%M:%S)"

    # Extract the class name from config filename for cleaner logging
    CLASS_NAME=$(echo "$config" | sed 's/random_tiles_//; s/_detections_segmentations.yaml//')
    LOG_FILE="$LOG_DIR/${CLASS_NAME}_${TIMESTAMP}.log"

    # Run the pipeline command
    # The pipeline command automatically runs:
    # 1. prepare-predictions-raster (extract predictions from raster)
    # 2. extract (enrich with metadata)
    # 3. prepare-polygon (create tiles with embeddings)

    if uv run fiftyone-tools pipeline --config "$CONFIG_DIR/$config" 2>&1 | tee "$LOG_FILE"; then
        echo -e "${GREEN}✓ Successfully completed: $CLASS_NAME${NC}"
    else
        echo -e "${RED}✗ Failed: $CLASS_NAME${NC}"
        FAILED+=("$config")
        # Continue with next config even if this one fails
        # Remove 'set -e' effect for this iteration
    fi

    echo "End time: $(date +%H:%M:%S)"
    echo ""
done

# Print summary
echo "=========================================="
echo "Pipeline Batch Processing Complete"
echo "End time: $(date)"
echo "=========================================="
echo ""
echo "Summary:"
echo "  Total configs: $TOTAL"
echo "  Successful: $((TOTAL - ${#FAILED[@]}))"
echo "  Failed: ${#FAILED[@]}"

if [ ${#FAILED[@]} -gt 0 ]; then
    echo ""
    echo -e "${RED}Failed configs:${NC}"
    for failed in "${FAILED[@]}"; do
        echo "  - $failed"
    done
    exit 1
else
    echo ""
    echo -e "${GREEN}All pipelines completed successfully!${NC}"
fi

echo ""
echo "Next steps:"
echo "1. Check the logs in $LOG_DIR for detailed output"
echo "2. Verify outputs in ./experiments/random_tiles_*/ directories"
echo "3. Run visualize command to load datasets into FiftyOne:"
echo "   uv run fiftyone-tools visualize --config configs/<config_file>"

# Optional: Run all visualizations (uncomment if desired)
# echo ""
# echo "Running visualizations..."
# for config in "${CONFIGS[@]}"; do
#     echo "Visualizing: $config"
#     uv run fiftyone-tools visualize --config "$CONFIG_DIR/$config"
# done