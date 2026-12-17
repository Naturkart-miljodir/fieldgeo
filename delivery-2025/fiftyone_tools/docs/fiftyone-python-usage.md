# FiftyOne Tools - Using FiftyOne in Python

This guide demonstrates how to use FiftyOne Tools directly from Python scripts or notebooks.

## Table of Contents

1. [Loading from Config (Recommended)](#loading-from-config)
2. [Loading Without Config](#loading-without-config)
3. [Exporting Tagged Samples](#exporting-tagged-samples)
4. [Complete Workflow Examples](#complete-workflow-examples)
5. [Working with Tags](#working-with-tags)

---

## Loading from Config (Recommended)

The `load_dataset_from_config()` function loads a dataset using settings from your YAML configuration file. This is the recommended approach as it keeps your analysis reproducible and consistent with your CLI workflows.

### Function Signature

```python
from fiftyone_tools.visualize_config import load_dataset_from_config
import fiftyone as fo

dataset = load_dataset_from_config(
    config_path: str,
    overwrite: bool = False,
    max_samples: Optional[int] = None
) -> fo.Dataset
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `config_path` | `str` | **Required** | Path to YAML configuration file |
| `overwrite` | `bool` | `False` | Whether to overwrite existing dataset |
| `max_samples` | `int` | `None` | Limit number of samples to load (for testing) |

### Example 1: Load Dataset from Config

```python
from fiftyone_tools.visualize_config import load_dataset_from_config
import fiftyone as fo

# Load dataset using your existing config file
dataset = load_dataset_from_config(
    "configs/test_predictions_snoleie.yaml",
    overwrite=False  # Reuse existing dataset if available
)

# Launch FiftyOne App
session = fo.launch_app(dataset)
```

### Example 2: Config-Based Workflow with Analysis

```python
from fiftyone_tools.visualize_config import load_dataset_from_config
import fiftyone as fo

# Load from config
dataset = load_dataset_from_config("configs/test_predictions_snoleie.yaml")

# Print dataset statistics
print(f"Total samples: {len(dataset)}")
print(f"Dataset name: {dataset.name}")

# Get available tags
tags = dataset.distinct("tags")
print(f"Tags: {tags}")

# Count samples per tag
if tags:
    tag_counts = dataset.count_values("tags")
    print("\nSamples per tag:")
    for tag, count in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {tag}: {count} ({count/len(dataset)*100:.1f}%)")

# Launch app for interactive review
session = fo.launch_app(dataset)
```

### Example 3: Filter and Analyze High Uncertainty Samples

```python
from fiftyone_tools.visualize_config import load_dataset_from_config
import fiftyone as fo

# Load dataset
dataset = load_dataset_from_config("configs/test_predictions_snoleie.yaml")

# Create view of high uncertainty samples (uncertainty_score > 50)
uncertain_view = dataset.match(
    fo.ViewField("uncertainty_score") > 50
)

print(f"High uncertainty samples: {len(uncertain_view)} / {len(dataset)}")

# Analyze uncertainty distribution
uncertainty_stats = uncertain_view.bounds("uncertainty_score")
print(f"Uncertainty range: {uncertainty_stats}")

# View in FiftyOne App
session = fo.launch_app(uncertain_view)
```

### Example 4: Programmatically Tag Samples

```python
from fiftyone_tools.visualize_config import load_dataset_from_config
import fiftyone as fo

# Load dataset
dataset = load_dataset_from_config("configs/test_predictions_snoleie.yaml")

# Tag samples based on criteria
for sample in dataset.match(fo.ViewField("confidence_max") < 30):
    if "low_confidence" not in sample.tags:
        sample.tags.append("low_confidence")
        sample.save()

# Tag samples with conflicting top classes
for sample in dataset.match(
    fo.ViewField("confidence_margin") < 10
):
    if "class_confusion" not in sample.tags:
        sample.tags.append("class_confusion")
        sample.save()

print(f"Tagged samples: {dataset.count_values('tags')}")

# View tagged samples
session = fo.launch_app(dataset)
```

---

## Loading Without Config

For ad-hoc analysis or custom workflows, you can load datasets directly without a config file.

### Function Signature

```python
from fiftyone_tools.loader import visualize
from pathlib import Path
import fiftyone as fo

dataset = visualize(
    data_dir: str | Path,
    dataset_name: Optional[str] = None,
    overwrite: bool = False,
    compute_viz: bool = True,
    compute_embeddings: bool = True,
    dataset_type: str = "COCODetectionDataset",
    label_types: Optional[List[str]] = None,
    label_field: str = "categories",
    opacity: float = 0.5,
    persistent: bool = True,
    max_samples: Optional[int] = None,
    sample_fields: Optional[List[str]] = None,
    annotation_fields: Optional[List[str]] = None,
    promote_annotations_to_sample_fields: Optional[List[str]] = None,
    randomize: bool = False
) -> fo.Dataset
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `data_dir` | `str\|Path` | **Required** | Path to the processed data directory |
| `dataset_name` | `str` | Auto-generated | Name for the FiftyOne dataset |
| `overwrite` | `bool` | `False` | Whether to overwrite existing dataset |
| `compute_viz` | `bool` | `True` | Compute UMAP visualization and similarity index |
| `compute_embeddings` | `bool` | `True` | Process AlphaEarth embeddings |
| `dataset_type` | `str` | `"COCODetectionDataset"` | Dataset type: `"COCODetectionDataset"` or `"FiftyOneImageClassificationDataset"` |
| `label_types` | `List[str]` | `None` | For COCO: `["detections"]`, `["segmentations"]`, or both |
| `label_field` | `str` | `"categories"` | Field name prefix for labels |
| `opacity` | `float` | `0.5` | Label fill opacity (0.0=edges only, 1.0=fully filled) |
| `persistent` | `bool` | `True` | Whether to persist dataset to disk |
| `max_samples` | `int` | `None` | Limit number of samples (for testing) |
| `sample_fields` | `List[str]` | `None` | Image-level fields to import from COCO |
| `annotation_fields` | `List[str]` | `None` | Detection/segmentation fields to keep |
| `promote_annotations_to_sample_fields` | `List[str]` | `None` | Fields to copy to sample level |
| `randomize` | `bool` | `False` | Randomly shuffle samples |

### Example 1: Load Object Detection Dataset

```python
from fiftyone_tools.loader import visualize
import fiftyone as fo

# Load COCO detection dataset with custom settings
dataset = visualize(
    data_dir="./experiments/predictions_snoleie_tiles",
    dataset_name="snoleie_detections",
    dataset_type="COCODetectionDataset",
    label_types=["detections", "segmentations"],  # Load both types
    overwrite=True,
    compute_viz=True,

    # Field filtering
    sample_fields=["elevation_mean", "kommune", "fylke"],  # Only these image fields
    annotation_fields=["confidence_1", "class_1", "uncertainty_score"],  # Only these detection fields
    promote_annotations_to_sample_fields=["class_1", "confidence_1"],  # Copy to sample level

    # Transparent labels to see imagery
    opacity=0.0,
    max_samples=1000  # Limit for testing
)

session = fo.launch_app(dataset)
```

### Example 2: Load Image Classification Dataset

```python
from fiftyone_tools.loader import visualize
import fiftyone as fo

# Load image classification tiles
dataset = visualize(
    data_dir="./experiments/classification_tiles",
    dataset_name="land_cover_tiles",
    dataset_type="FiftyOneImageClassificationDataset",
    compute_viz=True,
    randomize=True,  # Shuffle samples
    max_samples=5000
)

# The geom_id field is automatically available for image classification
for sample in dataset.limit(5):
    print(f"Tile ID: {sample.geom_id}, Path: {sample.filepath}")

session = fo.launch_app(dataset)
```

---

## Exporting Tagged Samples

The `export_view_to_geopackage()` function exports samples you've tagged in the FiftyOne App back to a GeoPackage for further processing in QGIS.

### Function Signature

```python
from fiftyone_tools.export import export_view_to_geopackage

result = export_view_to_geopackage(
    dataset_name: str,
    labels_path: str,
    output_path: str,
    tags: Optional[List[str]] = None,
    label_tags: Optional[List[str]] = None,
    id_col: str = "geom_id",  # Note: default is now "geom_id"
    fo_field: str = "geom_id",
    tag_column: Optional[str] = "sample_tags"
) -> Dict[str, Any]
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset_name` | `str` | **Required** | Name of the FiftyOne dataset |
| `labels_path` | `str` | **Required** | Path to original GeoPackage (source of geometries) |
| `output_path` | `str` | **Required** | Path to output GeoPackage |
| `tags` | `List[str]` | `None` | List of sample tags to filter by |
| `label_tags` | `List[str]` | `None` | List of label/detection tags to filter by |
| `id_col` | `str` | `"geom_id"` | Column name in GeoPackage (use `"geom_id"` for image classification, `"pred_id"` for predictions) |
| `fo_field` | `str` | `"geom_id"` | Field name in FiftyOne (automatically set based on dataset type) |
| `tag_column` | `str` | `"sample_tags"` | Column name for tags. Set to `None` to disable |

### Return Value

The function returns a dictionary with export statistics:
```python
{
    "num_exported": 174,          # Number of geometries exported
    "num_source": 1000,           # Total geometries in source
    "tags_found": {"tag1", "tag2"},  # Unique tags found
    "dataset_type": "image_classification",  # Detected dataset type
    "output_path": "./output.gpkg"     # Output file path
}
```

### Example 1: Export Image Classification Tiles

```python
from fiftyone_tools.export import export_view_to_geopackage

# For image classification datasets, use geom_id
result = export_view_to_geopackage(
    dataset_name="land_cover_tiles",
    labels_path="./experiments/tiles_index.gpkg",  # Original tile index
    output_path="./reviewed_tiles.gpkg",
    tags=["forest", "water", "urban"],
    id_col="geom_id",  # Image classification uses geom_id
    fo_field="geom_id"
)

print(f"Exported {result['num_exported']} tiles")
# The exported GeoPackage will have a "sample_tags" column
```

### Example 2: Export Model Predictions

```python
from fiftyone_tools.export import export_view_to_geopackage

# For prediction datasets, use pred_id
result = export_view_to_geopackage(
    dataset_name="predictions_snoleie_review",
    labels_path="./experiments/predictions_snoleie_tiles/predictions_snoleie_top500.gpkg",
    output_path="./flagged_for_review.gpkg",
    tags=["review", "uncertain"],
    id_col="pred_id",  # Predictions use pred_id
    fo_field="pred_id"
)

print(f"Exported {result['num_exported']} / {result['num_source']} predictions")
print(f"Tags found: {result['tags_found']}")
```

### Example 3: Export Detection-Level Tags

```python
from fiftyone_tools.export import export_view_to_geopackage

# Export detections tagged at the label level
result = export_view_to_geopackage(
    dataset_name="predictions_snoleie_review",
    labels_path="./experiments/predictions_snoleie_tiles/predictions_snoleie_top500.gpkg",
    output_path="./incorrect_classifications.gpkg",
    label_tags=["incorrect_class", "boundary_error"],
    id_col="pred_id",
    fo_field="pred_id"
)
```

### Example 4: Custom Tag Column Name

```python
from fiftyone_tools.export import export_view_to_geopackage

# Use a custom column name for tags
result = export_view_to_geopackage(
    dataset_name="land_cover_tiles",
    labels_path="./experiments/tiles_index.gpkg",
    output_path="./flagged.gpkg",
    tags=["check"],
    tag_column="review_status",  # Custom column name
    id_col="geom_id",
    fo_field="geom_id"
)
```

### Example 5: Disable Tag Column

```python
from fiftyone_tools.export import export_view_to_geopackage

# Export without adding tag column (legacy behavior)
export_view_to_geopackage(
    dataset_name="predictions_snoleie_review",
    labels_path="./experiments/predictions_snoleie_tiles/predictions_snoleie_top500.gpkg",
    output_path="./flagged.gpkg",
    tags=["check"],
    tag_column=None  # Disable tag column
)
```

---

## Complete Workflow Examples

### Workflow 1: Review and Export Workflow (Config-Based)

```python
from fiftyone_tools.visualize_config import load_dataset_from_config
from fiftyone_tools.export import export_view_to_geopackage
import fiftyone as fo

# Step 1: Load dataset from config
print("Loading dataset...")
dataset = load_dataset_from_config(
    "configs/test_predictions_snoleie.yaml",
    overwrite=False
)

print(f"Loaded {len(dataset)} samples")

# Step 2: Launch FiftyOne App for manual review
print("\nLaunching FiftyOne App...")
print("Instructions:")
print("  1. Review samples in the App")
print("  2. Tag samples of interest (e.g., 'review', 'incorrect', 'cloud_cover')")
print("  3. Close the App when done")

session = fo.launch_app(dataset)
session.wait()  # Wait for user to close the App

# Step 3: Export tagged samples
print("\nExporting tagged samples...")

# Export samples tagged for review
export_view_to_geopackage(
    dataset_name=dataset.name,
    labels_path="./experiments/predictions_snoleie_tiles/predictions_snoleie_top500.gpkg",
    output_path="./review_needed.gpkg",
    tags=["review"]
)

# Export samples marked as incorrect
export_view_to_geopackage(
    dataset_name=dataset.name,
    labels_path="./experiments/predictions_snoleie_tiles/predictions_snoleie_top500.gpkg",
    output_path="./incorrect_predictions.gpkg",
    tags=["incorrect"]
)

print("Export complete!")
print("  - review_needed.gpkg: Samples tagged 'review'")
print("  - incorrect_predictions.gpkg: Samples tagged 'incorrect'")
print("\nYou can now open these files in QGIS for correction.")
```

### Workflow 2: Automated Quality Control

```python
from fiftyone_tools.visualize_config import load_dataset_from_config
from fiftyone_tools.export import export_view_to_geopackage
import fiftyone as fo

# Load dataset
dataset = load_dataset_from_config("configs/test_predictions_snoleie.yaml")

# Automatically tag low quality samples
print("Tagging low quality samples...")

low_conf_count = 0
high_unc_count = 0
confusion_count = 0

for sample in dataset:
    # Low confidence
    if sample["confidence_max"] < 30:
        if "low_confidence" not in sample.tags:
            sample.tags.append("low_confidence")
            low_conf_count += 1
            sample.save()

    # High uncertainty
    if sample["uncertainty_score"] > 60:
        if "high_uncertainty" not in sample.tags:
            sample.tags.append("high_uncertainty")
            high_unc_count += 1
            sample.save()

    # Class confusion (small margin between top 2)
    if sample["confidence_margin"] < 15:
        if "class_confusion" not in sample.tags:
            sample.tags.append("class_confusion")
            confusion_count += 1
            sample.save()

print(f"\nTagging complete:")
print(f"  Low confidence: {low_conf_count}")
print(f"  High uncertainty: {high_unc_count}")
print(f"  Class confusion: {confusion_count}")

# Export quality control samples
export_view_to_geopackage(
    dataset_name=dataset.name,
    labels_path="./experiments/predictions_snoleie_tiles/predictions_snoleie_top500.gpkg",
    output_path="./quality_control.gpkg",
    tags=["low_confidence", "high_uncertainty", "class_confusion"]
)

print(f"\nExported quality control samples to quality_control.gpkg")
```

### Workflow 3: Interactive Notebook Workflow

```python
# In Jupyter Notebook / IPython
from fiftyone_tools.visualize_config import load_dataset_from_config
from fiftyone_tools.export import export_view_to_geopackage
import fiftyone as fo

# Load dataset
dataset = load_dataset_from_config("configs/test_predictions_snoleie.yaml")

# Launch in notebook (non-blocking)
session = fo.launch_app(dataset)

# Work with the dataset programmatically
print(f"Total samples: {len(dataset)}")
print(f"Dataset tags: {dataset.distinct('tags')}")

# Filter and analyze
uncertain_view = dataset.match(fo.ViewField("uncertainty_score") > 50)
print(f"Uncertain samples: {len(uncertain_view)}")

# Get statistics
stats = dataset.bounds("confidence_max")
print(f"Confidence range: {stats}")

# Count samples per class
class_counts = dataset.count_values("class_name")
print("\nSamples per class:")
for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {class_name}: {count}")

# Tag samples programmatically
for sample in dataset.match(fo.ViewField("confidence_max") < 30):
    sample.tags.append("low_confidence")
    sample.save()

# Export programmatically tagged samples
export_view_to_geopackage(
    dataset_name=dataset.name,
    labels_path="./experiments/predictions_snoleie_tiles/predictions_snoleie_top500.gpkg",
    output_path="./low_confidence_samples.gpkg",
    tags=["low_confidence"]
)
```

---

## Working with Tags

### Count Samples Per Tag

```python
from fiftyone_tools.visualize_config import load_dataset_from_config
import fiftyone as fo

dataset = load_dataset_from_config("configs/test_predictions_snoleie.yaml")

# Get tag counts
tag_counts = dataset.count_values("tags")

print("Samples per tag:")
for tag, count in sorted(tag_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {tag}: {count} ({count/len(dataset)*100:.1f}%)")
```

### Filter by Multiple Tags

```python
import fiftyone as fo

dataset = fo.load_dataset("predictions_snoleie_review")

# Samples with ANY of these tags
view = dataset.match_tags(["review", "uncertain"])

# Samples with ALL of these tags
view = dataset.match(
    (fo.ViewField("tags").contains("review")) &
    (fo.ViewField("tags").contains("uncertain"))
)
```

### Remove Tags

```python
import fiftyone as fo

dataset = fo.load_dataset("predictions_snoleie_review")

# Fix typo in tag name
for sample in dataset.match_tags("true_positve"):  # Typo
    sample.tags.remove("true_positve")
    sample.tags.append("true_positive")
    sample.save()

print(f"Updated tags: {dataset.distinct('tags')}")
```

---

## Working with Different Dataset Types

### Image Classification Datasets

Image classification datasets use `geom_id` as the unique identifier for tiles:

```python
from fiftyone_tools.loader import visualize
import fiftyone as fo

# Load image classification tiles
dataset = visualize(
    data_dir="./experiments/classification_tiles",
    dataset_name="land_cover",
    dataset_type="FiftyOneImageClassificationDataset"
)

# Access geom_id for each sample
for sample in dataset.limit(5):
    print(f"Tile {sample.geom_id}: {sample.filepath}")

# Export tagged tiles using geom_id
from fiftyone_tools.export import export_view_to_geopackage

result = export_view_to_geopackage(
    dataset_name="land_cover",
    labels_path="./tiles_index.gpkg",
    output_path="./reviewed.gpkg",
    tags=["verified"],
    id_col="geom_id",  # Important: use geom_id for image classification
    fo_field="geom_id"
)
```

### Object Detection/Segmentation Datasets

Detection and segmentation datasets typically use `pred_id` for predictions:

```python
# Load COCO detection dataset
dataset = visualize(
    data_dir="./experiments/detections",
    dataset_name="building_detection",
    dataset_type="COCODetectionDataset",
    label_types=["detections", "segmentations"]
)

# Export using pred_id
result = export_view_to_geopackage(
    dataset_name="building_detection",
    labels_path="./predictions.gpkg",
    output_path="./reviewed.gpkg",
    tags=["verified"],
    id_col="pred_id",  # Use pred_id for predictions
    fo_field="pred_id"
)
```

### Field Filtering and Promotion

Control which fields are imported and how they're organized:

```python
dataset = visualize(
    data_dir="./experiments/data",
    dataset_name="filtered_dataset",

    # Control which fields to import
    sample_fields=["elevation_mean", "kommune", "fylke"],  # Only these image-level fields
    annotation_fields=["confidence_1", "class_1"],  # Only these detection fields

    # Promote annotation fields to sample level for easier access
    promote_annotations_to_sample_fields=["class_1", "confidence_1"]
)

# Now you can access promoted fields directly on samples
for sample in dataset.limit(5):
    print(f"Sample class: {sample.class_1}, confidence: {sample.confidence_1}")
```

---

## Tips and Best Practices

### Performance

- **Use config files** for reproducibility and consistency
- **Set `overwrite=False`** when re-loading datasets to avoid recomputation
- **Exclude embeddings** from sidebar if not needed: `exclude_fields=["embeddings"]`
- **Use `embedding_mode="detection"`** for faster computation in polygon-centric workflows

### Visualization

- **Set `opacity=0.0`** to see satellite imagery clearly
- **Use QML styles** for consistent colors between QGIS and FiftyOne
- **Promote key fields** to sidebar for easy filtering and sorting
- **Enable `compute_viz=True`** to find similar samples and cluster by content

### Data Management

- **Use descriptive dataset names** (e.g., `"snoleie_v2_review"`)
- **Keep original GeoPackages** for export functionality
- **Tag systematically** for efficient export and correction workflows
- **Export frequently** to avoid losing tagged work

### Tagging Workflow

1. Load dataset from config
2. Use FiftyOne App to visually inspect samples
3. Tag samples (press `t` in the app or use Python API)
4. Export tagged samples to GeoPackage
5. Correct in QGIS
6. Re-process with corrected data

---

## See Also

- [Command Line Interface](../README.md)
- [Configuration Files](../configs/test_predictions_snoleie.yaml)
- [FiftyOne Documentation](https://docs.voxel51.com/)
