#!/bin/bash
# Script to run individual pipeline steps with more control
# Useful for debugging, resuming from failures, or running specific steps only
# Generated: 2026-02-01

set -e  # Exit on any error

# Configuration
CONFIG_DIR="./configs"
LOG_DIR="./logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Parse command line arguments
SKIP_PREDICTIONS=false
SKIP_EXTRACT=false
SKIP_POLYGON=false
CONFIG_PATTERN="random_tiles_*_detections_segmentations.yaml"

# Help function
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Run individual pipeline steps for all or specific configs"
    echo ""
    echo "Options:"
    echo "  -h, --help                Show this help message"
    echo "  --skip-predictions        Skip prepare-predictions-raster step"
    echo "  --skip-extract           Skip extract step"
    echo "  --skip-polygon           Skip prepare-polygon step"
    echo "  --config <name>          Process only configs matching this pattern"
    echo "  --single <config>        Process only this specific config file"
    echo ""
    echo "Examples:"
    echo "  # Run all steps for all configs"
    echo "  $0"
    echo ""
    echo "  # Skip predictions step (if you already have the gpkg files)"
    echo "  $0 --skip-predictions"
    echo ""
    echo "  # Run only for rasmark configs"
    echo "  $0 --config '*rasmark*'"
    echo ""
    echo "  # Run only extract and polygon steps for a specific config"
    echo "  $0 --skip-predictions --single random_tiles_vann_detections_segmentations.yaml"
    exit 0
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -h|--help)
            show_help
            ;;
        --skip-predictions)
            SKIP_PREDICTIONS=true
            shift
            ;;
        --skip-extract)
            SKIP_EXTRACT=true
            shift
            ;;
        --skip-polygon)
            SKIP_POLYGON=true
            shift
            ;;
        --config)
            CONFIG_PATTERN="*$2*"
            shift 2
            ;;
        --single)
            CONFIG_PATTERN="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            show_help
            ;;
    esac
done

# Create log directory if it doesn't exist
mkdir -p "$LOG_DIR"

# Find matching config files
CONFIGS=()
for config in $CONFIG_DIR/$CONFIG_PATTERN; do
    if [ -f "$config" ]; then
        CONFIGS+=("$(basename "$config")")
    fi
done

if [ ${#CONFIGS[@]} -eq 0 ]; then
    echo "No config files found matching pattern: $CONFIG_PATTERN"
    exit 1
fi

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Print header
echo "=========================================="
echo "FiftyOne Pipeline - Individual Steps"
echo "Processing ${#CONFIGS[@]} config file(s)"
echo "Steps to run:"
[[ "$SKIP_PREDICTIONS" == false ]] && echo "  ✓ prepare-predictions-raster" || echo "  ✗ prepare-predictions-raster (skipped)"
[[ "$SKIP_EXTRACT" == false ]] && echo "  ✓ extract" || echo "  ✗ extract (skipped)"
[[ "$SKIP_POLYGON" == false ]] && echo "  ✓ prepare-polygon" || echo "  ✗ prepare-polygon (skipped)"
echo "Start time: $(date)"
echo "=========================================="
echo ""

# Track overall progress
TOTAL=${#CONFIGS[@]}
CURRENT=0
FAILED_CONFIGS=()

# Function to run a command with logging
run_step() {
    local step_name=$1
    local command=$2
    local log_file=$3

    echo -e "${BLUE}  → Running: $step_name${NC}"
    echo "    Command: $command"
    echo "    Log: $log_file"

    if eval "$command" 2>&1 | tee -a "$log_file"; then
        echo -e "${GREEN}    ✓ $step_name completed${NC}"
        return 0
    else
        echo -e "${RED}    ✗ $step_name failed${NC}"
        return 1
    fi
}

# Process each config file
for config in "${CONFIGS[@]}"; do
    CURRENT=$((CURRENT + 1))

    echo -e "${YELLOW}[$CURRENT/$TOTAL] Processing: $config${NC}"
    echo "----------------------------------------"
    echo "Start time: $(date +%H:%M:%S)"

    # Extract the class name from config filename for cleaner logging
    CLASS_NAME=$(echo "$config" | sed 's/random_tiles_//; s/_detections_segmentations.yaml//')
    LOG_FILE="$LOG_DIR/${CLASS_NAME}_individual_${TIMESTAMP}.log"

    # Track if any step fails for this config
    CONFIG_FAILED=false

    # Clear/create log file
    echo "Pipeline run for $config - $(date)" > "$LOG_FILE"
    echo "==========================================" >> "$LOG_FILE"

    # Step 1: prepare-predictions-raster
    if [[ "$SKIP_PREDICTIONS" == false ]]; then
        if ! run_step "prepare-predictions-raster" \
                     "uv run fiftyone-tools prepare-predictions-raster --config \"$CONFIG_DIR/$config\"" \
                     "$LOG_FILE"; then
            CONFIG_FAILED=true
            FAILED_CONFIGS+=("$config: prepare-predictions-raster")
        fi
    else
        echo -e "${YELLOW}  → Skipping: prepare-predictions-raster${NC}"
    fi

    # Step 2: extract (only if previous step succeeded or was skipped)
    if [[ "$CONFIG_FAILED" == false && "$SKIP_EXTRACT" == false ]]; then
        if ! run_step "extract" \
                     "uv run fiftyone-tools extract --config \"$CONFIG_DIR/$config\"" \
                     "$LOG_FILE"; then
            CONFIG_FAILED=true
            FAILED_CONFIGS+=("$config: extract")
        fi
    elif [[ "$SKIP_EXTRACT" == true ]]; then
        echo -e "${YELLOW}  → Skipping: extract${NC}"
    fi

    # Step 3: prepare-polygon (only if previous steps succeeded or were skipped)
    if [[ "$CONFIG_FAILED" == false && "$SKIP_POLYGON" == false ]]; then
        if ! run_step "prepare-polygon" \
                     "uv run fiftyone-tools prepare-polygon --config \"$CONFIG_DIR/$config\"" \
                     "$LOG_FILE"; then
            CONFIG_FAILED=true
            FAILED_CONFIGS+=("$config: prepare-polygon")
        fi
    elif [[ "$SKIP_POLYGON" == true ]]; then
        echo -e "${YELLOW}  → Skipping: prepare-polygon${NC}"
    fi

    if [[ "$CONFIG_FAILED" == false ]]; then
        echo -e "${GREEN}✓ Successfully completed: $CLASS_NAME${NC}"
    else
        echo -e "${RED}✗ Failed: $CLASS_NAME (see log for details)${NC}"
    fi

    echo "End time: $(date +%H:%M:%S)"
    echo ""
done

# Print summary
echo "=========================================="
echo "Individual Steps Processing Complete"
echo "End time: $(date)"
echo "=========================================="
echo ""
echo "Summary:"
echo "  Total configs: $TOTAL"
echo "  Successful: $((TOTAL - ${#FAILED_CONFIGS[@]}))"
echo "  Failed: ${#FAILED_CONFIGS[@]}"

if [ ${#FAILED_CONFIGS[@]} -gt 0 ]; then
    echo ""
    echo -e "${RED}Failed steps:${NC}"
    for failed in "${FAILED_CONFIGS[@]}"; do
        echo "  - $failed"
    done
    exit 1
else
    echo ""
    echo -e "${GREEN}All steps completed successfully!${NC}"
fi

echo ""
echo "Next steps:"
echo "1. Check the logs in $LOG_DIR for detailed output"
echo "2. Verify outputs in ./experiments/random_tiles_*/ directories"
echo "3. Run visualize command to load datasets into FiftyOne:"
echo "   uv run fiftyone-tools visualize --config configs/<config_file>"