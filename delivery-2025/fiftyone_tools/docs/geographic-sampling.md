# Geographic Sampling for Prepare-Predictions-Raster

## Overview

Geographic sampling enables **fast, spatially-distributed sampling** of predictions across large regions (e.g., nationwide Norway) without processing the entire raster. Instead of processing all ~10,000 grid cells and filtering afterward, you can collect exactly N predictions with good geographic spread in a fraction of the time.

**Performance**: ~5-10 minutes to collect 2,000 predictions (vs 60+ minutes to process all tiles)

---

## Problem Statement

**Old Approach**:
1. Process ALL 10,000 grid cells across Norway
2. Extract ~500,000 Snøleie predictions
3. Filter to 2,000 top predictions afterward
4. **Time**: 60+ minutes

**New Approach** (Geographic Sampling):
1. Shuffle grid cells randomly
2. Process cells in random order
3. Stop when 2,000 predictions collected
4. **Time**: 5-10 minutes ✨

---

## Random Tiles Sampling

**Best for**: Quick testing, exploration, unbiased sampling

**How it works**:
1. Randomly shuffle all grid cells using seed
2. Process cells in shuffled order
3. From each window: select up to `max_per_window` predictions (using `selection_strategy`)
4. Stop when `target_n_polygons` collected

**Example config**:
```yaml
geographic_sampling:
  enabled: true
  target_n_polygons: 1000  # Stop after 1000 predictions
  seed: 42
```

**Use cases**:
- Quick exploratory analysis
- Unbiased random sample across geography
- Testing/prototyping workflows

---

## Configuration Parameters

### Top-Level Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `selection_strategy` | str | `top` | How to select within windows: `top` \| `bottom` \| `random` \| `all` |
| `max_per_window` | int | 50 | Maximum predictions per window |
| `seed` | int | 42 | Global random seed (used if `geographic_sampling.seed` not set) |

### Geographic Sampling Section

```yaml
geographic_sampling:
  enabled: bool  # Enable geographic sampling (default: false)
  target_n_polygons: int  # Stop when this many collected
  seed: int  # Random seed (optional, uses global seed if not set)
```

---

## Complete Example Configs

### Example 1: Random Geographic Sampling

```yaml
prepare_predictions_raster:
  predictions_raster: /path/to/predictions.tif
  grid: /path/to/10km_grid.gpkg
  output: ./output/snoleie_2000_random.gpkg
  csv_mapping: /path/to/mapping.csv

  # Target class
  selection_mode: single_class
  target_class: "Snøleie"

  # Selection within windows
  selection_strategy: top  # Most confident within each window
  max_per_window: 50  # Max 50 per window

  # Geographic sampling
  geographic_sampling:
    enabled: true
    target_n_polygons: 2000
    seed: 42

  # Area filtering
  min_area: 20.0

  # Raster processing
  window_size: 1024
  overlap: 512
  prob_aggregation: median

  # Performance
  n_workers: 8
  seed: 42
```

### Example 2: Fast Testing

```yaml
prepare_predictions_raster:
  predictions_raster: /path/to/predictions.tif
  grid: /path/to/10km_grid.gpkg
  output: ./output/snoleie_500_random.gpkg
  csv_mapping: /path/to/mapping.csv

  # Target class
  selection_mode: single_class
  target_class: "Snøleie"

  # Selection within windows
  selection_strategy: random  # Random sample from each window
  max_per_window: 20

  # Geographic sampling
  geographic_sampling:
    enabled: true
    target_n_polygons: 500  # Quick 500-sample test
    seed: 42

  # Minimal config for speed
  window_size: 1024
  overlap: 512
  prob_aggregation: median
  n_workers: 8
```

### Example 3: Disabled (Standard Processing)

```yaml
prepare_predictions_raster:
  # ... standard config ...

  # Geographic sampling disabled (process all tiles)
  geographic_sampling: null  # Or omit entirely

  # Standard: process N grid cells
  n_windows: 100  # Process first 100 grid cells
  selection_strategy: all  # Take all predictions
```

---

## How Selection Works

### Window-Level Selection (`selection_strategy`)

Controls which predictions are kept **within each window**:

| Strategy | Behavior | Use Case |
|----------|----------|----------|
| `top` | Keep top N most confident | Active learning (high confidence) |
| `bottom` | Keep bottom N least confident | Uncertainty sampling |
| `random` | Random sample N predictions | Unbiased sampling |
| `all` | Keep all predictions | No filtering |

**Note**: `max_per_window` is ignored when `selection_strategy: all`

### Early Stopping

- **With geographic_sampling**: Stop when `target_n_polygons` collected
- **Without geographic_sampling**: Stop after processing `n_windows` grid cells

---

## Stratification Layers

You can stratify by any vector layer. Common choices:

| Layer | Column | Use Case |
|-------|--------|----------|
| **Bioklimatiske seksjoner** | `name` | Biogeographic diversity |
| **Bioklimatiske soner** | `name` | Climate zone representation |
| **Fylker** | `navn` | Administrative regions |
| **Kommuner** | `navn` | Municipality-level balance |
| **Custom grid** | `region` | Your own regions |

**Path examples**:
```yaml
# Bioklimatiske seksjoner
layer: /mnt/s/Projects/.../Artsdatabanken/Bioklimatiske_Seksjoner.shp

# Fylker
layer: /mnt/s/External_data/norway_vector/norway_fylker2020.gpkg

# Kommuner
layer: /mnt/s/External_data/norway_vector/norway_kommuner.gpkg
```

---

## Workflow Comparison

### Standard Workflow (No Geographic Sampling)

```
┌─────────────────────────────────────┐
│ 1. Load all 10,000 grid cells      │
│ 2. Process in sequential order     │
│ 3. Generate ~2.1M windows           │
│ 4. Extract ~500K predictions        │
│ 5. Filter to top 2,000             │
│ Time: 60+ minutes                   │
└─────────────────────────────────────┘
```

### Geographic Sampling Workflow

```
┌─────────────────────────────────────┐
│ 1. Load 10,000 grid cells          │
│ 2. Stratify by region (optional)   │
│ 3. Shuffle within strata           │
│ 4. Process ~50-100 cells           │
│ 5. Stop at 2,000 predictions       │
│ Time: 5-10 minutes ✨               │
└─────────────────────────────────────┘
```

---

## Usage Examples

### CLI Usage

```bash
# Using config file (recommended)
uv run fiftyone-tools prepare-predictions-raster \
  --config configs/test_geographic_sampling.yaml

# Override target from CLI
uv run fiftyone-tools prepare-predictions-raster \
  --config configs/test_geographic_sampling.yaml \
  --max-per-window 100
```

### Output

```
============================================================
RASTER-BASED PREDICTION PROCESSING
============================================================

Loading class mappings from ...
  Loaded 17 classes

Target class: Snøleie (class_id=6)

Loading grid from ...
  Found 9,847 grid cells

============================================================
GEOGRAPHIC SAMPLING: stratified
============================================================
Target polygons: 2000
Max per window: 50
Seed: 42

Loading stratification layer: Bioklimatiske_Seksjoner.shp
  Performing spatial join (grid cells → strata)...
  Grid cells per stratum:
    Mellomalpin sone (MA): 2,341 cells
    Lavalpin sone (LA): 3,156 cells
    Nordboreal sone (NB): 1,892 cells
    Melloboreal sone (MB): 2,458 cells
  Shuffling grid cells within each stratum...

Generating windows from grid cells (1024x1024 with 512px overlap)...
  Generated 14,127 windows from 101 grid cells

Processing 14,127 windows with 8 workers...
  Will stop after collecting 2000 polygons

Vectorizing windows: 15%|███▋     | 2134/14127 [02:47<15:21, 13.01it/s]
  Stopping: collected 2004 polygons (target: 2000)

Processed 87 windows with data
Total predictions before overlap removal: 2,004
Predictions after clipping: 2,001

Performing spatial join (predictions → grid)...
  Selected 2,000 predictions (geographic sampling)

Saving 2,000 predictions to output/snoleie_2000_stratified.gpkg...

============================================================
PROCESSING SUMMARY
============================================================
Windows processed: 2,134
Windows with data: 87
Total predictions extracted: 2,001
Predictions selected: 2,000

Output saved to: output/snoleie_2000_stratified.gpkg
============================================================
```

---

## Performance Characteristics

| Metric | Standard | Random Tiles | Stratified |
|--------|----------|--------------|------------|
| **Speed** | Slowest | Fastest | Fast |
| **Windows processed** | All (~200K) | ~2-5% | ~5-10% |
| **Time for 2000 samples** | 60+ min | 5 min | 7 min |
| **Geographic spread** | Good | Good | Excellent |
| **Regional balance** | No | No | **Yes** |
| **Reproducible** | Yes | Yes (seed) | Yes (seed) |

---

## Best Practices

### 1. Choose Appropriate `max_per_window`

- **Too low** (e.g., 5): May need to process many windows to reach target
- **Too high** (e.g., 500): May oversample from a few regions
- **Recommended**: 20-50 for balanced sampling

### 2. Set Realistic `target_n_polygons`

```yaml
# For active learning (labeling)
target_n_polygons: 500-2000  # Manageable for manual review

# For model evaluation
target_n_polygons: 5000-10000  # Larger validation set

# For exploration
target_n_polygons: 100-500  # Quick look
```

### 3. Use Stratification for Important Tasks

Use `stratified` mode when:
- Training data needs regional diversity
- Rare biogeographic zones must be represented
- Final dataset will be used for production

Use `random_tiles` when:
- Quick testing/exploration
- Time is critical
- Simple random sample is sufficient

### 4. Seed Control

```yaml
# Global seed
seed: 42

# Override for geographic sampling
geographic_sampling:
  seed: 123  # Use different seed for different experiments
```

**Benefits**:
- Reproducible results
- Compare different sampling strategies
- Re-run exact same sample

---

## Limitations

1. **No segment awareness**: Still samples connected pixels (not original SLIC segments)
   - **Future**: Add segment_id as Band 17 in prediction raster

2. **No post-stratification balancing**: Collects until target reached, may have imbalanced strata
   - **Workaround**: Set higher `min_per_stratum` or post-filter results

3. **Window overlap duplicates**: Geographic sampling happens before duplicate removal
   - **Impact**: Minimal (overlap is small, trimmed to exact target)

---

## See Also

- [Prepare Predictions Raster Workflow](prepare-predictions-raster-workflow.md) - Full raster processing documentation
- [Active Learning Strategy](active-learning-strategy.md) - Which predictions to label
- [Geographic Sampling Examples](../examples/geographic_sampling.py) - Python code examples
- [README](../README.md) - Full project documentation
