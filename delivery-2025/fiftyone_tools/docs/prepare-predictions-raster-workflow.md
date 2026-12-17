# Prepare Predictions Raster Workflow

## Overview

The `prepare-predictions-raster` command is a high-performance raster-based vectorization tool designed to extract predictions from large national-scale prediction rasters (10-100x faster than GeoPackage-based approaches).

**Key Innovation**: Uses 10km x 10km grid cells to drive window generation, ensuring spatially-organized processing with configurable overlap for edge handling.

---

## Step-by-Step Workflow

### 1. Load Class Mappings

**Purpose**: Map class IDs (1-14) to NiN codes (NA-F, NA-IA01, etc.) and Norwegian names (hovedtyper).

**Input**:
- CSV file with columns: `class_id`, `nin_kode`, `nin_hovedtyper`

**Output**:
- `class_mapping`: Dict[int, str] - Maps class_id → nin_kode
- `code_to_name`: Dict[str, str] - Maps nin_kode → nin_hovedtyper

**Example**:
```csv
class_id,nin_kode,nin_hovedtyper
6,NA-TC08,Snøleie
7,NA-TD01,Arktisk-alpin hei og leside
```

---

### 2. Determine Target Classes

**Modes**:

- **single_class**: Extract one target class
  ```yaml
  selection_mode: single_class
  target_class: "Snøleie"
  ```

- **multi_class**: Extract multiple target classes
  ```yaml
  selection_mode: multi_class
  target_classes:
    - "Snøleie"
    - "Arktisk-alpin hei og leside"
    - "Våt- og kildesnøleie"
  ```

**Output**: List of target_class_ids (e.g., [6] or [6, 7, 12])

---

### 3. Open Raster and Grid

**Raster Structure** (16 bands):
- **Band 1**: Argmax class (1-14, nodata=255)
- **Band 2**: Max probability (0-100)
- **Bands 3-16**: Class probabilities for classes 1-14 (0-100 integers)

**Grid**: 10km x 10km GeoPackage with polygons defining processing areas

**Metadata Extracted**:
- Raster size (width x height in pixels)
- CRS (typically EPSG:25833 for Norway)
- Affine transform (pixel → geographic coordinates)
- Number of bands

---

### 4. Generate Windows from Grid Cells

**Process**:
1. Load grid GeoPackage (e.g., Norway 10km x 10km grid)
2. For each grid cell:
   - Get cell bounds in geographic coordinates
   - Convert bounds to pixel coordinates using raster transform
   - Generate overlapping 1024x1024 pixel windows covering the cell
   - Windows overlap by 512 pixels (50%) to handle edges

**Parameters**:
- `window_size`: Default 1024 pixels
- `overlap`: Default 512 pixels (50% overlap)
- `n_windows`: Optional limit to process only first N grid cells (for testing)

**Output**: List of `Window` objects (col, row, width, height)

**Example**:
- 100 grid cells × ~140 windows per cell = ~14,000 windows total
- Each window: 1024×1024 pixels = ~1 million pixels

---

### 5. Parallel Window Processing

**Workers**: Multiprocessing pool (default: 8 workers)

**Per-Window Processing**:

#### A. Read Raster Data
- Read argmax band (Band 1) for window
- Read all 14 class probability bands (Bands 3-16)
- Get window-specific affine transform

#### B. Vectorize Target Classes

**Algorithm**: `rasterio.features.shapes()`
- Groups connected pixels with same class_id into polygons
- Only vectorizes pixels where class_id in target_class_ids
- Uses 8-connectivity (diagonal neighbors count)

#### C. Extract Probabilities

**Three Methods** (configurable via `prob_aggregation`):

1. **centroid** (fast, less accurate):
   - Sample single pixel at polygon centroid
   - Fastest method (~3-4x faster than median)

2. **mean** (moderate speed, good accuracy):
   - Rasterize polygon to create pixel mask
   - Calculate mean probability across all pixels in polygon
   - Balances speed and accuracy

3. **median** (slow, most robust):
   - Rasterize polygon to create pixel mask
   - Calculate median probability across all pixels in polygon
   - Most robust to outliers
   - **DEFAULT** method

**Probability Extraction Process** (mean/median):
```python
1. Get polygon bounds in pixel coordinates
2. Rasterize polygon to create boolean mask
3. For each of 14 classes:
   - Extract probability values for pixels within mask
   - Aggregate (mean or median)
4. Result: 14 probability values (one per class)
```

**Note on Segment-Based Predictions**: The original predictions were made per SLIC segment, so all pixels in a segment should have identical probabilities. However, the raster lacks segment_id information, so vectorization creates polygons from connected pixels of the same class_id. This may merge multiple segments. The aggregation methods approximate segment-based probabilities.

#### D. Build Feature Dictionary

For each polygon:
```python
{
  'geometry': Polygon,
  'class_id': int (1-14),
  'class_name': str (nin_kode, e.g., 'NA-TC08'),
  'NA-F': float,      # Class 1 probability
  'NA-IA01': float,   # Class 2 probability
  ...
  'NA-VC04': float    # Class 14 probability
}
```

#### E. Filter by Area

- `min_area`: Filter out noise (e.g., 20 m²)
- `max_area`: Filter out huge patches (e.g., 50,000 m²)

#### F. Calculate Uncertainty Metrics

**Metrics Calculated**:
- `confidence_max`: Highest class probability (0-100)
- `confidence_top2_sum`: Sum of top 2 probabilities
- `confidence_top3_sum`: Sum of top 3 probabilities
- `confidence_margin`: Difference between top1 and top2
- `confidence_margin_2_3`: Difference between top2 and top3
- `uncertainty_entropy`: Shannon entropy (normalized 0-100)
- `top1_class`, `top2_class`, `top3_class`: Class names with highest probabilities
- `uncertainty_score`: Weighted combination:
  ```python
  uncertainty_score = (100 - confidence_max) * 0.3 +
                     (100 - confidence_margin) * 0.4 +
                     uncertainty_entropy * 0.3
  ```
- `uncertainty_category`: "confident" | "moderate" | "uncertain"

---

### 6. Combine Window Results

**Process**:
- Collect GeoDataFrames from all processed windows
- Concatenate into single GeoDataFrame
- Remove duplicates from overlapping windows (keep highest confidence)

**Duplicate Handling**:
- Polygons in overlap zones may appear in multiple windows
- Deduplication based on geometry and class_id
- Keeps prediction with highest confidence_max

---

### 7. Dissolve Touching Polygons (Optional)

**When**: If `dissolve: true` in config

**Process**:
1. Group polygons by class_id
2. Use `unary_union` to merge touching polygons of same class
3. Aggregate probabilities using **area-weighted mean**:
   ```python
   for each dissolved polygon:
       contributing_polygons = original polygons that intersect
       areas = [p.geometry.area for p in contributing_polygons]
       total_area = sum(areas)

       for each probability column:
           aggregated_prob = sum(prob * area) / total_area
   ```

**Note**: Dissolve was temporarily removed due to complexity with probability aggregation. May be re-enabled in future.

---

### 8. Spatial Join to Grid

**Purpose**: Associate each prediction with its grid cell

**Process**:
```python
gdf_with_grid = gpd.sjoin(
    predictions_gdf,
    grid_gdf[[grid_id_col, 'geometry']],
    how='left',
    predicate='intersects'
)
```

**Output**: Each prediction gets a `grid_id` column (e.g., grid cell number 1-1000)

---

### 9. Select Predictions Per Grid

**Strategies**:

- **all**: Select ALL predictions (no limit)
  ```yaml
  selection_strategy: all
  ```

- **top**: Select N predictions with highest confidence per grid
  ```yaml
  selection_strategy: top
  n_per_grid: 50
  ```

- **bottom**: Select N predictions with lowest confidence per grid (for uncertainty sampling)
  ```yaml
  selection_strategy: bottom
  n_per_grid: 50
  ```

- **random**: Randomly sample N predictions per grid
  ```yaml
  selection_strategy: random
  n_per_grid: 50
  seed: 42
  ```

**Output**: Filtered GeoDataFrame with selected predictions

---

### 10. Add Prediction IDs

**Process**:
```python
selected_gdf['pred_id'] = np.arange(len(selected_gdf))
```

**Purpose**: Unique identifier for each prediction (0, 1, 2, ...)

---

### 11. Save to GeoPackage

**Format**: GeoPackage (.gpkg) with all attributes

**Columns Saved**:
- `geometry`: Polygon
- `pred_id`: Unique ID
- `class_id`: Integer class ID (1-14)
- `class_name`: NiN code (NA-TC08, etc.)
- `grid_id`: Grid cell ID
- `area_m2`: Polygon area in square meters
- `NA-F`, `NA-IA01`, ..., `NA-VC04`: 14 class probabilities
- `confidence_max`, `confidence_margin`, etc.: Uncertainty metrics
- `top1_class`, `top2_class`, `top3_class`: Top predicted classes

---

## Performance Characteristics

### Speed Comparison

| Method | Speed | Use Case |
|--------|-------|----------|
| **GeoPackage-based** | 60+ minutes | Slow, not recommended |
| **Raster-based (centroid)** | ~5-7 minutes | Fast, less accurate probabilities |
| **Raster-based (mean)** | ~10-15 minutes | Balanced speed/accuracy |
| **Raster-based (median)** | ~15-20 minutes | Most robust, slower |

### Probability Aggregation Trade-offs

| Method | Speed | Accuracy | Robustness | Notes |
|--------|-------|----------|------------|-------|
| **centroid** | Fastest (1x) | Low | Low | Single pixel sample at centroid |
| **mean** | Medium (2-3x slower) | High | Medium | Average across all pixels |
| **median** | Slowest (3-4x slower) | High | **Highest** | Robust to outliers, **DEFAULT** |

### Memory Usage

- **Raster**: 1189410 × 1463359 pixels × 16 bands = ~27.8 GB uncompressed
- **Window Processing**: 1024 × 1024 × 16 bands = ~16 MB per window
- **Parallel Workers**: 8 workers × 16 MB = ~128 MB peak memory

---

## Configuration Example

```yaml
prepare_predictions_raster:
  # Input files
  predictions_raster: /path/to/predictions.tif
  grid: /path/to/10km_grid.gpkg
  output: ./output/predictions.gpkg
  csv_mapping: /path/to/class_mapping.csv

  # Target selection
  selection_mode: single_class
  target_class: "Snøleie"
  selection_strategy: all  # Select ALL Snøleie predictions

  # Area filtering
  min_area: 20.0    # Filter out noise < 20m²
  max_area: 50000.0 # Filter out huge patches > 5 hectares

  # Raster processing
  window_size: 1024  # 1024×1024 pixel windows
  overlap: 512       # 50% overlap for edge handling

  # Grid configuration
  grid_id_col: folds  # Column name for grid ID

  # Testing mode
  n_windows: 100  # Process first 100 grid cells for testing

  # Geometry processing
  #dissolve: true  # Dissolve touching polygons (currently disabled)

  # Probability aggregation
  prob_aggregation: median  # centroid | mean | median

  # Performance
  n_workers: 4  # Parallel workers

  # Reproducibility
  seed: 42
```

---

## Command-Line Usage

```bash
# Using config file (recommended)
uv run fiftyone-tools prepare-predictions-raster --config config.yaml

# CLI options (override config)
uv run fiftyone-tools prepare-predictions-raster \
  --config config.yaml \
  --n-windows 50 \
  --prob-aggregation centroid \
  --n-workers 8
```

---

## Output Summary

**Console Output**:
```
============================================================
RASTER-BASED PREDICTION PROCESSING
============================================================

Loading class mappings from ...
  Loaded 17 classes

Target class: Snøleie (class_id=6)

Loading grid from ...
  Found 1000 grid cells

Opening raster: ...
  Size: 1189410 x 1463359 pixels
  CRS: EPSG:25833
  Bands: 16

Generating windows (1024x1024 with 512px overlap)...
  Generated 14,124 windows from 100 grid cells

Processing 14,124 windows with 4 workers...
Vectorizing windows: 100%|████████| 14124/14124 [10:24<00:00]

  Windows processed: 14,124
  Windows with data: 8,432
  Total predictions extracted: 45,678
  Selected predictions: 45,678

Performing spatial join (predictions → grid)...
  ✓ Spatial join complete

Selecting ALL predictions (no limit per grid)...

============================================================
PROCESSING SUMMARY
============================================================
Windows processed: 14,124
Windows with data: 8,432
Total predictions extracted: 45,678
Predictions selected: 45,678

Output saved to: ./output/predictions.gpkg
============================================================
```

---

## Workflow Diagram

```
┌─────────────────────────────────────────┐
│ 1. Load Class Mappings (CSV)           │
│    class_id → nin_kode → hovedtyper    │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 2. Determine Target Classes            │
│    single_class or multi_class          │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 3. Open Raster + Grid                  │
│    16 bands + 10km grid                 │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 4. Generate Windows from Grid Cells    │
│    1024×1024 with 512px overlap         │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 5. Parallel Window Processing          │
│    ┌────────────────────────────┐      │
│    │ A. Read Raster Data        │      │
│    │ B. Vectorize Polygons      │      │
│    │ C. Extract Probabilities   │      │
│    │    (centroid/mean/median)  │      │
│    │ D. Build Feature Dict      │      │
│    │ E. Filter by Area          │      │
│    │ F. Calculate Uncertainty   │      │
│    └────────────────────────────┘      │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 6. Combine Window Results              │
│    Remove duplicates from overlaps      │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 7. Dissolve Touching Polygons (opt)    │
│    Area-weighted probability agg        │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 8. Spatial Join to Grid                │
│    Associate predictions with grid_id   │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 9. Select Predictions Per Grid         │
│    all | top | bottom | random          │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 10. Add Prediction IDs                 │
│     Unique integer IDs (0, 1, 2, ...)   │
└──────────────┬──────────────────────────┘
               │
┌──────────────▼──────────────────────────┐
│ 11. Save to GeoPackage                 │
│     Full attributes + uncertainty       │
└─────────────────────────────────────────┘
```

---

## Key Design Decisions

1. **Grid-Driven Window Generation**: Uses 10km x 10km grid cells instead of processing entire raster sequentially. Ensures spatial organization and allows selective processing.

2. **50% Window Overlap**: 512-pixel overlap (50% of 1024) ensures edge polygons are captured completely and reduces edge artifacts.

3. **Probability Aggregation**: Three methods (centroid/mean/median) trade speed for accuracy. Median is default for robustness.

4. **Early Stopping**: `n_windows` parameter allows quick testing by processing subset of grid cells.

5. **Full Probability Distribution**: Keeps all 14 class probabilities (not just argmax) for uncertainty analysis and active learning.

6. **Uncertainty Metrics**: Comprehensive metrics (entropy, margin, confidence) enable intelligent sample selection for labeling.

---

## Future Improvements

1. **Segment-ID Band**: Add segment_id as Band 17 in prediction raster to preserve original SLIC segments during vectorization.

2. **Smart Deduplication**: Instead of simple overlap removal, use IoU (Intersection over Union) to merge partial duplicates intelligently.

3. **Adaptive Window Size**: Vary window size based on prediction density (smaller windows for dense areas).

4. **GPU Acceleration**: Use GPU-accelerated rasterization for faster polygon mask creation.

5. **Streaming Output**: Write predictions incrementally instead of loading all in memory.

---

## Troubleshooting

### Issue: Empty Output (No Predictions Found)

**Cause**: First N windows cover ocean/nodata areas

**Solution**:
- Increase `n_windows` to process more grid cells
- Use `selection_strategy: all` to get all predictions (not just top N)
- Check that target_class name matches CSV exactly

### Issue: Missing Large Patches

**Cause**: `max_area` filter too restrictive

**Solution**:
- Increase or comment out `max_area` parameter
- Large snowbed patches can be >5 hectares (50,000 m²)

### Issue: Slow Processing

**Cause**: Using `median` aggregation with many workers

**Solution**:
- Switch to `prob_aggregation: centroid` for 3-4x speedup
- Reduce `n_workers` if hitting I/O bottleneck
- Reduce `overlap` to 256 (25%) if edge quality not critical

### Issue: High Memory Usage

**Cause**: Too many parallel workers

**Solution**:
- Reduce `n_workers` (each worker holds ~16 MB window in memory)
- Process fewer windows with `n_windows` parameter

---

## See Also

- [Active Learning Strategy](active-learning-strategy.md) - Which predictions to label
- [Geographic Sampling Examples](../examples/geographic_sampling.py) - Sampling methods for spatial diversity
- [README](../README.md) - Full project documentation
