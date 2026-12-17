# FiftyOne Test Project Documentation

## Project Overview
This project implements a geospatial dataset visualization and analysis pipeline using FiftyOne for Norwegian habitat types (NIN naturtyper). It processes polygon-based segmentation data with AlphaEarth embeddings and various environmental attributes.

## Latest Updates (February 1, 2026)

### Configuration and Documentation Cleanup
Major reorganization of configuration files and documentation:

1. **Config Files Renamed for Clarity**:
   - `test_rasmark_segmentations_only.yaml` → `random_tiles_rasmark_segmentations.yaml`
   - `test_random_tiles_sampling_rasmark_v2.yaml` → `random_tiles_rasmark_detections_segmentations.yaml`
   - `test_image_classification_rasmark.yaml` → `example_image_classification_512px.yaml`
   - `referansdata-test-predictions-20251021.yaml` → `referansdata_20251021.yaml`
   - `nin-naturtyper-auto-colors.yaml` → `nin-naturtyper-MD.yaml`

2. **Comprehensive Example Config**:
   - Created `example_full_descriptions.yaml` with ALL commands and parameters documented
   - **IMPORTANT**: This file must be kept updated whenever new features are added to the codebase
   - Contains detailed descriptions for every parameter and usage examples

3. **Repository Cleanup**:
   - Deleted 19 obsolete config files
   - Removed 68 obsolete test/utility scripts
   - Renamed documentation files to lowercase-with-hyphens format
   - Removed setup/, scripts/, and examples/ folders

4. **Experiment Folder Management**:
   - When updating configs with new data_dir paths, copy existing experiment data to new folders
   - Remove old experiment folders to avoid confusion
   - Use consistent naming: experiments/{descriptive-name}/ (no "/dataset" subfolder)

## Latest Updates (January 31, 2026)

### Terrain Visualization Tile Extraction
Successfully added multi-directional hillshade and slope tile extraction to the prepare-image-classification command:

1. **Hillshade Calculation**:
   - Added `calculate_hillshade()` and `calculate_multidirectional_hillshade()` functions to extraction.py
   - Uses 6 azimuths at 60-degree intervals (0°, 60°, 120°, 180°, 240°, 300°) - ArcGIS standard
   - Combines hillshades using mean for enhanced terrain visualization
   - Output as 8-bit grayscale PNG tiles

2. **Slope Calculation**:
   - Uses existing `calculate_slope_horn()` function with Horn's method
   - Normalized to 0-255 range (clipped at 45 degrees for better visualization)
   - Output as 8-bit grayscale PNG tiles

3. **Directory Structure**:
   - RGB tiles: `experiments/{name}/data/`
   - Hillshade tiles: `experiments/{name}/hillshade/`
   - Slope tiles: `experiments/{name}/slope/`
   - All tiles are 512x512 pixels matching the RGB tiles

4. **Implementation Details**:
   - Added `extract_hillshade_tile()` and `extract_slope_tile()` functions in preprocessing_image_classification.py
   - Modified `process_tile_task()` worker to extract terrain tiles when DTM is available
   - Terrain extraction happens in parallel with RGB and AlphaEarth processing

5. **Testing**:
   - Successfully tested with 100 tiles from Møre og Romsdal region
   - Verified both hillshade and slope tiles are generated correctly
   - All tiles are proper 512x512 8-bit grayscale PNG images

## Latest Updates (January 30, 2026)

### Loading Datasets from Config Files in Python/Jupyter

**New Helper Functions for Config-Based Dataset Loading**:

Added new utility functions to properly load FiftyOne datasets from configuration files with full parameter support:

**Usage in Python/Jupyter**:
```python
from fiftyone_tools.visualize_config import load_dataset_from_config
import fiftyone as fo

# Method 1: Load with all configuration parameters (RECOMMENDED)
dataset = load_dataset_from_config("configs/test_image_classification_rasmark.yaml")

# Method 2: Override specific parameters
dataset = load_dataset_from_config(
    "configs/test_image_classification_rasmark.yaml",
    max_samples=100,
    compute_viz=False
)

# Launch the app
session = fo.launch_app(dataset, auto=False)
```

**Alternative Manual Approach**:
```python
from fiftyone_tools.config import load_config
from fiftyone_tools.loader import visualize

config = load_config("configs/test_image_classification_rasmark.yaml")
viz = config.visualize
fields = config.fields

dataset = visualize(
    data_dir=viz.data_dir,
    dataset_name=viz.dataset_name,
    dataset_type=viz.get('dataset_type', 'COCODetectionDataset'),
    label_types=viz.get('label_types'),
    label_field=viz.get('label_field', 'categories'),
    compute_viz=viz.get('compute_viz', True),
    overwrite=viz.get('overwrite', False),
    persistent=viz.get('persistent', True),
    max_samples=viz.get('max_samples'),
    opacity=viz.get('opacity', 0.5),
    sample_fields=fields.sample_fields if fields else None,
    annotation_fields=fields.annotation_fields if fields else None,
    promote_annotations_to_sample_fields=fields.promote_annotations_to_sample_fields if fields else None,
    randomize=viz.get('randomize', False)
)
```

**Key Points**:
- The `load_dataset_from_config` function properly extracts ALL configuration parameters
- Parameters include field filtering, promotion, dataset type, and visualization settings
- The function matches the behavior of the CLI `visualize` command
- See `nb/load_dataset_from_config_example.py` for complete examples

## Latest Updates (January 29, 2026)

### Enhanced Export-View Command for Image Classification Datasets

**Major Improvements to `export-view` command**:

The `export-view` command now fully supports both image classification and COCO detection datasets with improved functionality:

**Key Changes**:
1. **Automatic Dataset Type Detection**: Automatically detects whether working with image classification or COCO detection datasets
2. **Sample-Level geom_id Support**: Properly handles `geom_id` at sample level for image classification datasets
3. **New Default Tag Column Name**: Changed from `fiftyone_tags` to `sample_tags` for clarity
4. **Python API Support**: Function can now be imported and used directly in Python scripts
5. **Return Statistics**: Function now returns useful statistics about the export

**Python Usage**:
```python
from fiftyone_tools.export import export_view_to_geopackage

# Export tagged samples
result = export_view_to_geopackage(
    dataset_name="image_classification_tiles_rasmark",
    labels_path="./experiments/tiles_index.gpkg",
    output_path="./experiments/tagged_tiles.gpkg",
    tags=["mountain", "coastline", "forest"]
)

print(f"Exported {result['num_exported']} geometries")
print(f"Tags found: {result['tags_found']}")
```

**CLI Usage**:
```bash
# Export samples with specific tags
uv run fiftyone-tools export-view \
    --dataset-name image_classification_tiles_rasmark \
    --labels ./experiments/tiles_index.gpkg \
    --output ./tagged_tiles.gpkg \
    --tags mountain --tags coastline --tags forest
```

**Return Value Structure**:
```python
{
    "num_exported": 174,          # Number of geometries exported
    "num_source": 1000,           # Total geometries in source
    "tags_found": {"mountain", "coastline", "forest"},  # Unique tags
    "dataset_type": "image_classification",  # Detected type
    "output_path": "./tagged_tiles.gpkg"     # Output file path
}
```

**Features**:
- Exports geometries matching FiftyOne sample tags to GeoPackage
- Adds `sample_tags` column with tag names (configurable via `--tag-column`)
- Uses `geom_id` for matching between FiftyOne and GeoPackage
- Handles both tagged and untagged samples
- Works seamlessly with QGIS for further analysis

### Sort By Dropdown Enhancement in FiftyOne UI

**Important UI Behavior**: The Sort by dropdown in FiftyOne requires an initial interaction to populate all available fields.

**How to enable all numeric fields for sorting**:
1. When the dataset loads, the system automatically detects numeric fields and creates an initial sorted view
2. In the FiftyOne UI, click on the **Sort by** dropdown
3. Select any field that's currently visible in the dropdown
4. After this first sort action, ALL numeric fields will become available in the dropdown

**Why this happens**: FiftyOne's UI populates the Sort by dropdown dynamically. The initial `dataset.sort_by()` call in the code triggers this population, but you need to interact with the dropdown once to see all fields.

**Available for sorting**: All numeric metadata fields including:
- Coordinates (center_x, center_y)
- Elevation statistics (mean, median, min, max)
- Slope statistics (mean, median, max)
- TWI statistics (mean, median)
- Any other float/integer fields in your dataset

## Previous Updates (January 28, 2026)

### New Feature: Image Classification Pipeline (`prepare-image-classification`)

Successfully implemented a new command for generating fixed-size image tiles for classification tasks:

**Key Features**:
- Fixed tile sizes (512, 1024, 2048, 4096 pixels)
- Random or grid-based sampling strategies
- AOI (Area of Interest) support for spatial filtering
- AlphaEarth embeddings extraction (sample-level only)
- Metadata extraction from multiple sources:
  - Rasters: DTM, slope, TWI (mean, median, min, max statistics)
  - Vectors: kommune, fylke, bioclimatic zones/sections
- FiftyOneImageClassificationDataset output format
- Unsupervised approach (labels added later in FiftyOne)

**Usage**:
```bash
# With config file
fiftyone-tools prepare-image-classification --config configs/test_image_classification.yaml

# Or with CLI arguments
fiftyone-tools prepare-image-classification \
    --rgb /path/to/rgb.tif \
    --ae /path/to/alphaearth.tif \
    --output ./tiles \
    --tile-size 512 \
    --max-samples 1000
```

**Output Format**:
```
output_dir/
    data/
        tile_0000.png
        tile_0001.png
        ...
    labels.json  # Contains embeddings and metadata in attributes
```

### AlphaEarth Storage Optimization

- **Removed**: AlphaEarth rasters are no longer saved as intermediate files in `prepare-polygon`
- **Improved**: Embeddings computed directly from source and stored in JSON only
- **Result**: Significant storage savings and cleaner output directories

### Configuration Changes

- `include_columns` and `exclude_columns` moved from `metadata` to `prepare_polygon` section
- New `prepare_image_classification` configuration section added
- Sample-level embeddings now properly stored in COCO image entries for detection/segmentation tasks

## Previous Updates (January 2026)

### Complete Field Management System Implementation
Successfully implemented a comprehensive field management system with the following features:

1. **Three-tier Field Configuration**:
   - `sample_fields`: Controls which image-level fields to import from COCO JSON metadata
   - `annotation_fields`: Filters which detection/segmentation fields to keep (embeddings always preserved)
   - `promote_annotations_to_sample_fields`: Copies annotation fields to sample level for single-annotation images

2. **Multiple Embeddings Support**:
   - Auto-detection of all available embedding fields
   - New naming convention: `ae_embeddings_segmentations_*`, `ae_embeddings_detections_*`, `ae_embeddings_sample_*`
   - Support for multiple aggregation methods (mean, median, max)
   - Each embedding gets its own UMAP visualization

3. **Dataset Type Flexibility**:
   - Support for both `COCODetectionDataset` and `FiftyOneImageClassificationDataset`
   - Configurable `label_types` for selective import (detections, segmentations, or both)

4. **Field Promotion Fix**:
   - Fixed FiftyOne requirement to use bracket notation (`sample[field] = value`) instead of setattr
   - Promotion works for any dataset type and label configuration

5. **No Backward Compatibility**:
   - Removed all deprecated field names (segment_id, pred_id, confidence_max, etc.)
   - Clean implementation without legacy code

### Testing
All features verified working with test_rasmark_v2 dataset:
- ✅ 13/13 promoted fields accessible at sample level
- ✅ All deprecated fields successfully removed
- ✅ 4 embedding fields detected with correct 64-dim AlphaEarth embeddings
- ✅ Field filtering preserving only specified fields plus embeddings

## Critical: Correct Embedding Format for FiftyOne Brain Functions

### IMPORTANT: Embedding Dictionary Format (January 2026)

When using the `embeddings` parameter with FiftyOne brain functions and `patches_field`, you MUST use the correct format:

**WRONG FORMAT (will fail silently):**
```python
# DON'T DO THIS - maps detection/label IDs to embeddings
embeddings_dict = {}
for det in sample.categories_segmentations.detections:
    embeddings_dict[det.id] = det.embedding  # WRONG!
```

**CORRECT FORMAT:**
```python
# DO THIS - maps sample IDs to arrays of embeddings
embeddings_dict = {}
for sample in dataset:
    sample_embeddings = []
    for det in sample.categories_segmentations.detections:
        if det.embedding is not None:
            sample_embeddings.append(np.array(det.embedding))
    if sample_embeddings:
        embeddings_dict[sample.id] = np.array(sample_embeddings)  # CORRECT!
```

### Functions That Require This Format

The following FiftyOne brain functions require the correct `sample_id -> array` format when using `patches_field`:

1. **fob.compute_visualization()** - For UMAP/t-SNE/PCA
2. **fob.compute_similarity()** - For similarity indices
3. **fob.compute_representativeness()** - For finding representative samples
4. **fob.compute_uniqueness()** - For finding unique samples
5. **fob.compute_hardness()** - For finding hard samples
6. **fob.compute_mistakenness()** - For finding mistaken predictions

### Why This Matters

- Using the wrong format causes silent failures where FiftyOne computes new embeddings instead of using your provided ones
- This can result in 512-dim or 1280-dim embeddings from vision models instead of your 64-dim AlphaEarth embeddings
- The error message "Found array with 0 sample(s)" indicates the wrong format is being used

## Adding Fields to Embedding Visualizations in FiftyOne

### Problem
When using FiftyOne's embedding visualizations (UMAP/t-SNE), you may want to color points by specific attributes. However, detection-level fields don't automatically appear in the UI dropdown unless they're properly registered in the schema.

### Critical Understanding: Dynamic=True and Field Visibility

#### **IMPORTANT: The `dynamic=True` Parameter Limitations**

When importing COCO datasets with `add_dir()`, the `dynamic=True` parameter has specific behaviors:

1. **What `dynamic=True` DOES import:**
   - ✅ Custom **annotation/detection-level** fields from COCO JSON
   - ✅ Fields within the `annotations` array in COCO format
   - ✅ Automatically registers these fields in the FiftyOne schema

2. **What `dynamic=True` DOES NOT import:**
   - ❌ Custom **image-level** fields from COCO JSON
   - ❌ Fields added to the `images` array in COCO format (e.g., `acquisition_date`, `sensor_type`, `file_name`)
   - ❌ These fields are simply ignored during import

#### **CRITICAL: Field Visibility in Different UI Contexts**

**__Only annotation/detection fields appear in the embeddings panel dropdown for "Color by"__**
- Fields at `categories_segmentations.detections.*` level
- Must be registered in the schema (not dynamic)
- These are the fields you can use to color points in UMAP/t-SNE visualizations

**__Only sample-level fields appear in the normal grid/samples view__**
- Fields directly on the sample (e.g., `sample.elevation_mean`)
- These appear in the sidebar and can be displayed on image cards
- Cannot be used for coloring in embeddings panel

### Schema Declaration Order is Critical

**THE KEY INSIGHT:** FiftyOne requires fields to be **declared in the schema BEFORE populating them**. The order of operations is critical!

### Solution: Properly Registering Fields

#### 1. Configuration (YAML)
Add `embedding_fields` to your visualization config to specify which sample-level fields should be copied to detections:

```yaml
visualize:
  data_dir: ./experiments/test_rasmark_v2
  dataset_name: predictions_rasmark_review_v2
  compute_viz: true
  opacity: 0.5
  embedding_mode: seg_mask  # or detection, bbox, image
  aggregation_method: median  # or max, mean

  # Sample-level fields to copy to each detection for embedding visualization coloring
  embedding_fields:
    - confidence_1
    - elevation_mean
    - slope_mean
    - twi_mean
    - fylke
    - bioklimatisk_sone
    - bioklimatisk_seksjon
    - rgb_project
```

#### 2. Implementation in loader.py

The correct implementation in `fiftyone_tools/loader.py` must follow this pattern:

```python
# Import field types
from fiftyone import StringField, FloatField, IntField

# CRITICAL: Map known field names to their types
# This avoids iterating the dataset which causes validation errors
known_field_types = {
    'confidence_1': FloatField,
    'confidence_2': FloatField,
    'confidence_3': FloatField,
    'elevation_mean': FloatField,
    'elevation_std': FloatField,
    'slope_mean': FloatField,
    'slope_std': FloatField,
    'twi_mean': FloatField,
    'twi_std': FloatField,
    'area_m2': FloatField,
    'longitude': FloatField,
    'latitude': FloatField,
    'fylke': StringField,  # STRING not Float!
    'kommune': StringField,
    'bioklimatisk_sone': StringField,
    'bioklimatisk_seksjon': StringField,
    'rgb_project': StringField,
    'dtm_project': StringField,
    'rgb_year': IntField,
    'dtm_year': IntField,
    'class_1': StringField,
    'class_2': StringField,
    'class_3': StringField,
    'uncertainty_category': StringField,
    'uncertainty_entropy': FloatField,
    'uncertainty_score': FloatField,
}

# STEP 1: Declare fields in schema FIRST (before any population!)
logger.info("Step 1: Declaring fields in detection schema...")
for field in embedding_fields:
    field_path = f"{field_name}.detections.{field}"

    if not dataset.has_sample_field(field_path):
        field_type = known_field_types.get(field, FloatField)
        logger.info(f"  Declaring {field} as {field_type.__name__}")
        dataset.add_sample_field(field_path, field_type)

# STEP 2: Populate fields AFTER declaration
logger.info("Step 2: Populating declared fields with values...")
for sample in dataset.iter_samples(autosave=True):
    labels = getattr(sample, field_name, None)
    if not labels or not hasattr(labels, "detections"):
        continue

    for det in labels.detections:
        for field in embedding_fields:
            if hasattr(sample, field):
                value = getattr(sample, field)
                setattr(det, field, value)
```

#### 3. Common Pitfalls and Solutions

**Problem 1:** Validation error: "Troms og Finnmark could not be converted to float"
- **Cause:** Field was incorrectly registered as FloatField instead of StringField
- **Solution:** Use predefined field type mapping (don't try to infer types by iterating)

**Problem 2:** Fields don't appear in dropdown even after adding them
- **Cause:** Fields weren't declared in schema before populating
- **Solution:** Always declare first, then populate (order matters!)

**Problem 3:** Existing dataset has wrong field types
- **Solution:** Delete and recreate:
```python
import fiftyone as fo
if fo.dataset_exists("dataset_name"):
    fo.delete_dataset("dataset_name")
# Then re-run visualize command
```

**Problem 4:** Code tries to iterate dataset to determine field types
- **Cause:** `dataset.limit(10)` or similar iteration triggers validation
- **Solution:** Use predefined field type mapping instead

#### 4. Testing Script

Save as `tests/test_embedding_fields_fix.py`:

```python
#!/usr/bin/env python3
import fiftyone as fo
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

dataset_name = "predictions_rasmark_review_v2"
dataset = fo.load_dataset(dataset_name)

# Check if fields are in schema
expected_fields = [
    'confidence_1', 'elevation_mean', 'slope_mean', 'twi_mean',
    'fylke', 'bioklimatisk_sone', 'bioklimatisk_seksjon', 'rgb_project'
]

logger.info("Checking detection schema:")
for field in expected_fields:
    field_path = f"categories_segmentations.detections.{field}"
    if dataset.has_sample_field(field_path):
        logger.info(f"  ✓ {field} is registered")
    else:
        logger.warning(f"  ✗ {field} is NOT registered")

# Check actual values on first detection
sample = dataset.first()
if sample.categories_segmentations and sample.categories_segmentations.detections:
    det = sample.categories_segmentations.detections[0]
    logger.info("\nFirst detection values:")
    for field in expected_fields:
        if hasattr(det, field):
            value = getattr(det, field)
            logger.info(f"  ✓ {field} = {value}")
```

#### 5. Usage

Run the visualize command with your config:
```bash
fiftyone-tools visualize --config configs/test_random_tiles_sampling_rasmark_v2.yaml
```

Then refresh the FiftyOne UI:
- **Browser**: Ctrl+F5 or Cmd+Shift+R
- **Jupyter**: Restart kernel and reload dataset

### Handling Custom Image-Level Metadata from COCO JSON

Since `dynamic=True` doesn't import custom image-level fields, you need to add them manually after import.

#### Why This is Needed
FiftyOne's COCO importer ignores custom fields in the `images` array, such as:
- `file_name` (useful for searching/filtering)
- `acquisition_date`, `sensor_type` (metadata fields)
- Any custom fields specific to your dataset

#### Solution: Post-Import Metadata Addition

The `add_image_metadata_from_coco()` function handles this by:
1. Reading the COCO JSON file
2. Creating a lookup by **file_name** (not image ID, since FiftyOne doesn't preserve COCO image IDs)
3. Matching samples to metadata using `os.path.basename(sample.filepath)`
4. Adding fields to the schema and populating values

#### Important: Handling Dataset Ordering

**The file_name matching approach is robust to dataset shuffling** because:
- FiftyOne preserves the actual file paths from import
- We match using `basename(filepath)` which is stable regardless of order
- The COCO JSON `file_name` field corresponds directly to the actual filename
- This works even if samples are filtered, shuffled, or reordered

Example:
```python
# COCO JSON has: {"file_name": "polygon_123.png", "custom_field": "value"}
# FiftyOne sample has: sample.filepath = "/path/to/data/polygon_123.png"
# Match using: os.path.basename(sample.filepath) == "polygon_123.png"
```

### Key Technical Details

#### AlphaEarth Embeddings
- **Dimensions**: 64 bands from AlphaEarth foundation model
- **Aggregation**: Use median or max aggregation across pixels within each detection bounding box
- **Storage**: Embeddings stored as lists in `detection.embedding` field

#### Field Types Supported
- **Numeric**: `float`, `int` (for continuous coloring)
- **Categorical**: `str` (for discrete color mapping)
- **Both work for embedding visualization coloring**

#### Detection Schema Structure
FiftyOne uses embedded documents for detections. Fields are accessed via:
- `sample.categories_segmentations.detections[i].field_name`
- Schema stored in `dataset.get_field('categories_segmentations').document_type`

### Troubleshooting

#### Fields Not Showing in Dropdown
1. Verify fields exist on detections:
```python
sample = dataset.first()
det = sample.categories_segmentations.detections[0]
print(dir(det))  # List all attributes
```

2. Check if values are actually set:
```python
for field in ['slope_mean', 'elevation_mean']:
    if hasattr(det, field):
        print(f"{field}: {getattr(det, field)}")
```

3. Force browser refresh or restart FiftyOne session

#### Wrong Embedding Dimensions
- **1280-dim**: Likely from vision model, not AlphaEarth
- **64-dim**: Correct AlphaEarth embeddings
- Check `alpha_earth_path` is not excluded in config
- Verify AlphaEarth tiles exist in `experiments/*/ae/` directory

### Configuration Files

#### Main Pipeline Config
- `configs/nin-naturtyper-auto-colors.yaml`: Full pipeline configuration
- Key sections: `extract`, `prepare_polygon`, `visualize`, `fields`

#### Important Field Exclusions
Never exclude these fields if using AlphaEarth:
- `alpha_earth_path`: Required for loading AlphaEarth tiles
- `embedding`: Required for visualization

### Scripts Reference

- `fix_embedding_fields_schema.py`: Copy fields from sample to detection level
- `force_alphaearth_embeddings.py`: Recompute embeddings from AlphaEarth tiles
- `check_alphaearth.py`: Verify AlphaEarth setup and file structure
- `debug_embedding_fields.py`: Debug field visibility issues
- `add_image_metadata_from_coco.py`: Add custom image-level metadata from COCO JSON
- `test_add_image_metadata_loader.py`: Test the automatic image metadata addition in loader.py

### Key Functions in loader.py

- **`add_image_metadata_from_coco()`**: Automatically adds custom image-level fields from COCO JSON
  - Called automatically by `from_dir()` after dataset import
  - Handles fields that `dynamic=True` doesn't import
  - Matches images using file_name (robust to shuffling)
  - Automatically infers field types from values

## Dataset Information

### Norwegian Habitat Types (NIN naturtyper)
- Multiple habitat classes based on Norwegian classification system
- Enriched with environmental data (elevation, slope, TWI)
- Administrative boundaries (fylke, kommune)
- Bioclimatic zones and sections

### Key Datasets
- `nin_naturtyper_review_5k`: 5000 samples with full enrichment
- `predictions_rasmark_review`: 3000 samples for rasmark predictions

## Technical Stack
- **FiftyOne**: Dataset management and visualization
- **AlphaEarth**: 64-band spectral-temporal embeddings
- **UMAP**: Dimensionality reduction for visualization
- **Python Libraries**: rasterio, geopandas, numpy, tqdm

## Notes
- Always use `uv` for package management
- Prefer median aggregation for AlphaEarth embeddings (more robust than max)
- Fields must exist at sample level before copying to detections
- Browser refresh usually required after schema changes