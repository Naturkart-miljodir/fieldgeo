#!/bin/bash
set -e

echo "NiN Dataset Processing Pipeline"
echo "=================================="

# Configuration
CONFIG_PATH="/mnt/work/users/lassetk/git_repos/nin-modelling/configs/datasets/sallir/fjell/sallir_fjell_digital_20250928.yaml"

# NO FJELL/LAVLAND SUBSETTING NEEDED

echo "Dataset: $CONFIG_PATH"
echo ""

# Step 1: Process dataset with configuration
echo "📋 Step 1: Processing dataset with configuration..."
uv run nin-tools preprocess-raw-dataset \
    "$CONFIG_PATH" \
    --verbose

echo "✓ Processed dataset finished!"
echo ""

# Step 3: Generate dataset statistics for all 3 datasets
echo "📊 Step 3: Generating dataset statistics..."

# 3a: Full processed dataset statistics
echo "  Analyzing full processed dataset..."
uv run nin-tools analyze-dataset \
    "$CONFIG_PATH" \
    --verbose

echo ""
echo "🎉 Pipeline Complete!"
echo "=================="
