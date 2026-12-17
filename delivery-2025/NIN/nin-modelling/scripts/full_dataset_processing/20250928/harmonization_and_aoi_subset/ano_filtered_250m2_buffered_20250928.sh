#!/bin/bash
set -e

echo "NiN Dataset Processing Pipeline"
echo "=================================="

# Configuration
CONFIG_PATH="/mnt/work/users/lassetk/git_repos/nin-modelling/configs/datasets/ano/ano_filtered_250m2_buffered_20250928.yaml"

# Save paths for project-specific fjell/lavland spatial filtering output
FJELL_ROOT="/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/internal_projects/19097_Fjellkartlegging_NiN"
LAV_ROOT="/mnt/s/Project_data/20045_Lavland_Naturkart/nin_data/processed/internal_projects/20045_Lavland_Naturkart"

WITHIN_AOI_PATH="$FJELL_ROOT/ano_filtered_250m2_buffered_fjell_20250928.gpkg"
OUTSIDE_AOI_PATH="$LAV_ROOT/ano_filtered_250m2_buffered_lavland_20250928.gpkg"

echo "Dataset: $CONFIG_PATH"
echo ""

# Step 1: Process dataset with configuration
echo "📋 Step 1: Processing dataset with configuration..."
uv run nin-tools preprocess-raw-dataset \
    "$CONFIG_PATH" \
    --verbose

echo "✓ Processed dataset finished!"
echo ""

# Step 2: Filter by AOI - create fjell and lavland subsets
echo "📍 Step 2: Filtering by AOI (fjell/lavland split)..."
uv run nin-tools filter-by-aoi "$CONFIG_PATH" \
    fjell-project-AOI 20250928-lavland \
    --within-aoi-path "$WITHIN_AOI_PATH" \
    --outside-aoi-path "$OUTSIDE_AOI_PATH" \
    --verbose

echo "✓ AOI filtering complete"
echo "  - Fjell data: $WITHIN_AOI_PATH"
echo "  - Lavland data: $OUTSIDE_AOI_PATH"
echo ""

# Step 3: Generate dataset statistics for all 3 datasets
echo "📊 Step 3: Generating dataset statistics..."

# 3a: Full processed dataset statistics
echo "  Analyzing full processed dataset..."
uv run nin-tools analyze-dataset \
    "$CONFIG_PATH" \
    --verbose

# 3b: Fjell subset statistics
echo "  Analyzing fjell subset..."
uv run nin-tools analyze-dataset \
    "$WITHIN_AOI_PATH" \
    --verbose

# 3c: Lavland subset statistics  
echo "  Analyzing lavland subset..."
uv run nin-tools analyze-dataset \
    "$OUTSIDE_AOI_PATH" \
    --verbose

echo ""
echo "🎉 Pipeline Complete!"
echo "=================="
