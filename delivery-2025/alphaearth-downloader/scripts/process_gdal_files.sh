#!/usr/bin/env bash
#
# GDAL File Conversion Script
# Processes GDAL files with different handling based on data type
# Usage: ./process_gdal_files.sh <input_dir> <output_dir>
#

set -uo pipefail

# Display help message
show_help() {
    cat << EOF
Usage: $(basename "$0") <input_dir> <output_dir>

Description:
  Converts GDAL TIF files with CRS fixing and optimized compression settings.

  For float32/float64 files:
    - Converts to float32
    - Uses PREDICTOR=3 (floating point predictor)

  For other data types:
    - Preserves original data type
    - Uses PREDICTOR=2 (horizontal predictor)

Arguments:
  input_dir   Directory containing input .tif files
  output_dir  Directory to write processed files

Examples:
  $(basename "$0") ./input ./output
  $(basename "$0") /path/to/tifs /path/to/processed

Exit Codes:
  0  Success
  1  Invalid arguments or file exists error
  2  Processing error
EOF
}

# Check arguments
if [[ $# -ne 2 ]]; then
    echo "Error: Exactly 2 arguments required" >&2
    echo "" >&2
    show_help
    exit 1
fi

INPUT_DIR="$1"
OUTPUT_DIR="$2"

# Validate input directory
if [[ ! -d "$INPUT_DIR" ]]; then
    echo "Error: Input directory '$INPUT_DIR' does not exist" >&2
    exit 1
fi

# Handle GDAL_NUM_THREADS environment variable
if [[ -n "${GDAL_NUM_THREADS:-}" ]]; then
    if [[ "$GDAL_NUM_THREADS" == "1" ]]; then
        echo "Warning: GDAL_NUM_THREADS is set to 1, which may significantly slow down processing." >&2
        echo "Consider setting GDAL_NUM_THREADS=ALL_CPUS for better performance." >&2
    fi
else
    echo "Setting GDAL_NUM_THREADS=ALL_CPUS for optimal performance"
    export GDAL_NUM_THREADS=ALL_CPUS
fi

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

# Get absolute paths
INPUT_DIR_ABS="$(realpath "$INPUT_DIR")"
OUTPUT_DIR_ABS="$(realpath "$OUTPUT_DIR")"

echo "Processing files from: $INPUT_DIR_ABS"
echo "Output directory: $OUTPUT_DIR_ABS"

# Function to detect data type from GDAL info
get_data_type() {
    local file="$1"
    gdalinfo "$file" | grep -E "^\s*Band [0-9]+.*Type=" | head -1 | sed -n 's/.*Type=\([^,]*\).*/\1/p'
}

# Function to check if data type is floating point
is_float_type() {
    local dtype="$1"
    [[ "$dtype" == "Float32" || "$dtype" == "Float64" ]]
}

# Function to get CRS EPSG code from GDAL file (gets the main projection EPSG, not base geographic)
get_crs_epsg() {
    local file="$1"
    # Get the last EPSG code which should be the main projection CRS
    gdalinfo "$file" | grep -E 'ID\["EPSG",[0-9]+\]' | tail -1 | sed -n 's/.*ID\["EPSG",\([0-9][0-9]*\)\].*/EPSG:\1/p'
}

# Function to get CRS description from GDAL file
get_crs_desc() {
    local file="$1"
    gdalinfo "$file" | grep -E "^PROJCRS\[|^GEOGCRS\[|^PROJCS\[|^GEOGCS\[" | head -1 | cut -c1-80
}

# Function to cleanup temporary files
cleanup_temp_files() {
    local vrt_file="$1"
    if [[ -n "$vrt_file" && -f "$vrt_file" ]]; then
        rm -f "$vrt_file"
    fi
}

# Function to display progress bar
show_progress() {
    local current="$1"
    local total="$2"
    local percent=$((current * 100 / total))
    local filled=$((percent / 2))
    local empty=$((50 - filled))

    printf "\rProgress: ["
    printf "%${filled}s" | tr ' ' '='
    printf "%${empty}s" | tr ' ' '-'
    printf "] %d%% (%d/%d)" "$percent" "$current" "$total"
}

# Count total files first
echo "Counting files..."
shopt -s nullglob nocaseglob
total_files=0
for f in "$INPUT_DIR_ABS"/*.tif; do
    if [[ -f "$f" ]]; then
        ((total_files++))
    fi
done

if [[ $total_files -eq 0 ]]; then
    echo "No .tif files found in $INPUT_DIR_ABS"
    exit 0
fi

echo "Found $total_files .tif files to process"
echo ""

# Process each TIF file
processed_count=0
failed_count=0
failed_files=()

for input_file in "$INPUT_DIR_ABS"/*.tif; do
    if [[ ! -f "$input_file" ]]; then
        continue
    fi

    # Get relative filename
    filename="$(basename "$input_file")"
    output_file="$OUTPUT_DIR_ABS/$filename"
    vrt_file="${input_file%.tif}.vrt"

    # Show progress
    show_progress $((processed_count + failed_count + 1)) "$total_files"

    # Check if output file already exists
    if [[ -f "$output_file" ]]; then
        echo ""
        echo "Warning: Target file already exists, skipping: $output_file"
        ((failed_count++))
        failed_files+=("$filename (already exists)")
        continue
    fi

    echo ""
    echo "Processing: $filename"

    # Process with error handling
    if ! data_type=$(get_data_type "$input_file" 2>/dev/null); then
        echo "  ❌ Failed to detect data type"
        ((failed_count++))
        failed_files+=("$filename (data type detection failed)")
        continue
    fi

    echo "  Detected data type: $data_type"

    # Get CRS information from input file
    input_crs_epsg=$(get_crs_epsg "$input_file" 2>/dev/null)
    input_crs_desc=$(get_crs_desc "$input_file" 2>/dev/null)

    if [[ -n "$input_crs_desc" ]]; then
        echo "  Detected CRS: $input_crs_desc..."
        if [[ -n "$input_crs_epsg" ]]; then
            echo "  EPSG Code: $input_crs_epsg"
        fi
    else
        echo "  No CRS detected"
    fi

    # Create VRT with preserved CRS (using EPSG code if available, otherwise preserve as-is)
    if [[ -n "$input_crs_epsg" ]]; then
        echo "  Creating VRT with preserved CRS ($input_crs_epsg)"
        if ! gdalwarp -t_srs "$input_crs_epsg" "$input_file" "$vrt_file" 2>/dev/null; then
            echo "  ❌ Failed to create VRT file with CRS preservation"
            cleanup_temp_files "$vrt_file"
            ((failed_count++))
            failed_files+=("$filename (VRT creation failed)")
            continue
        fi
    else
        # Fallback: create VRT without explicit CRS transformation (preserves original)
        echo "  Creating VRT (preserving original CRS)"
        if ! gdalwarp "$input_file" "$vrt_file" 2>/dev/null; then
            echo "  ❌ Failed to create VRT file"
            cleanup_temp_files "$vrt_file"
            ((failed_count++))
            failed_files+=("$filename (VRT creation failed)")
            continue
        fi
    fi

    # Process based on data type
    translate_success=false
    if is_float_type "$data_type"; then
        # Float data: convert to float32, use PREDICTOR=3
        echo "  Converting to float32 with floating point predictor"
        if gdal_translate "$vrt_file" "$output_file" \
            -of gtiff \
            -ot float32 \
            -co NBITS=16 \
            -co COMPRESS=LZW \
            -co PREDICTOR=3 \
            -co TILED=YES \
            -co BLOCKXSIZE=512 \
            -co BLOCKYSIZE=512 \
            -co BIGTIFF=YES 2>/dev/null; then
            translate_success=true
        fi
    else
        # Non-float data: preserve type, use PREDICTOR=2
        echo "  Preserving data type with horizontal predictor"
        if gdal_translate "$vrt_file" "$output_file" \
            -of gtiff \
            -co COMPRESS=LZW \
            -co PREDICTOR=2 \
            -co TILED=YES \
            -co BLOCKXSIZE=512 \
            -co BLOCKYSIZE=512 \
            -co BIGTIFF=YES 2>/dev/null; then
            translate_success=true
        fi
    fi

    if ! $translate_success; then
        echo "  ❌ Failed to translate file"
        cleanup_temp_files "$vrt_file"
        rm -f "$output_file"  # Remove partial output file
        ((failed_count++))
        failed_files+=("$filename (translation failed)")
        continue
    fi

    # Build overviews
    echo "  Building overviews"
    if ! gdaladdo -r nearest "$output_file" 2>/dev/null; then
        echo "  ❌ Failed to build overviews"
        cleanup_temp_files "$vrt_file"
        rm -f "$output_file"  # Remove partial output file
        ((failed_count++))
        failed_files+=("$filename (overview building failed)")
        continue
    fi

    # Clean up VRT file
    cleanup_temp_files "$vrt_file"

    ((processed_count++))
    echo "  ✓ Complete"
done

# Final progress bar
show_progress "$total_files" "$total_files"
echo ""
echo ""

# Summary
echo "==================== SUMMARY ===================="
echo "Total files found: $total_files"
echo "Successfully processed: $processed_count"
echo "Failed: $failed_count"

if [[ $failed_count -gt 0 ]]; then
    echo ""
    echo "Failed files:"
    for failed_file in "${failed_files[@]}"; do
        echo "  - $failed_file"
    done
    echo ""
    echo "⚠️  Some files failed to process. Check the output above for details."
    exit 2
else
    echo ""
    echo "🎉 All files processed successfully!"
    exit 0
fi
