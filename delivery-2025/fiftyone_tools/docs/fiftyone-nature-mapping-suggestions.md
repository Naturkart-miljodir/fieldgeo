# FiftyOne for Nature Mapping: Deep Practical Suggestions

Based on real challenges in remote sensing and aerial imagery analysis.

---

## 1. Spatial Data Leakage — The Silent Killer

**The problem**: Random train/test splits with aerial/satellite tiles cause massive data leakage. Adjacent tiles share ~90% visual content at borders. Your "95% accuracy" might really be 70% on truly unseen areas.

### Solution A: Split by geographic region, not by sample

```python
import fiftyone as fo
from fiftyone import ViewField as F

# Add a region/tile_group field BEFORE splitting
# Option 1: Use UTM grid cells
for sample in dataset.iter_samples(autosave=True):
    # Round coordinates to create ~1km grid cells
    lon, lat = sample["location"].point
    sample["grid_cell"] = f"{int(lon*10)}_{int(lat*10)}"

# Option 2: Use flight line / acquisition block
for sample in dataset.iter_samples(autosave=True):
    sample["acquisition_block"] = extract_block_from_filename(sample.filepath)

# Split by grid cell, not by sample
cells = dataset.distinct("grid_cell")
n_cells = len(cells)
train_cells = set(cells[:int(n_cells * 0.7)])
val_cells = set(cells[int(n_cells * 0.7):int(n_cells * 0.85)])
test_cells = set(cells[int(n_cells * 0.85):])

for sample in dataset.iter_samples(autosave=True):
    if sample["grid_cell"] in train_cells:
        sample.tags.append("train")
    elif sample["grid_cell"] in val_cells:
        sample.tags.append("val")
    else:
        sample.tags.append("test")
```

### Solution B: Verify with leaky splits detection

```python
import fiftyone.brain as fob

# After your geographic split, verify there's no visual leakage
results = fob.compute_leaky_splits(
    dataset,
    splits=["train", "test"],
    threshold=0.15  # Lower = stricter
)

# If leaks found, investigate
if len(results.leaks) > 0:
    print(f"WARNING: {len(results.leaks)} potential leaks found!")
    leaky_view = dataset.select(results.leaks)
    # Visualize to understand why — probably adjacent tiles
```

### Solution C: Buffer zones

```python
# Remove samples near split boundaries
# If train region is A and test region is B, exclude samples within 500m of boundary
# This prevents edge contamination
```

---

## 2. Object-Level Analysis (Not Just Image-Level)

**The problem**: Image-level uniqueness/similarity doesn't help when you have 1000 trees per image. You need to analyze individual objects.

### Patch embeddings for object-level analysis

```python
import fiftyone.brain as fob
import fiftyone.zoo as foz

# Load a model
model = foz.load_zoo_model("clip-vit-base32-torch")

# Compute embeddings for EACH DETECTION, not each image
fob.compute_visualization(
    dataset,
    patches_field="ground_truth",  # <-- Key parameter!
    model=model,
    brain_key="tree_viz"
)

# Now each tree/building/object has its own embedding
# Visualize object diversity
results = dataset.load_brain_results("tree_viz")
results.visualize(labels="ground_truth.detections.label")
```

### Find unique/duplicate objects

```python
# Similarity index at object level
fob.compute_similarity(
    dataset,
    patches_field="ground_truth",
    model=model,
    brain_key="object_sim"
)

# Find duplicate annotations (same tree annotated twice)
sim_index = dataset.load_brain_results("object_sim")
sim_index.find_duplicates(thresh=0.05)  # Very similar objects
```

### Patches view for manual review

```python
# Convert to patches view — each detection becomes a "sample"
patches_view = dataset.to_patches("ground_truth")

# Now you can sort, filter, and analyze individual objects
# E.g., find the hardest trees to detect
patches_view.sort_by("hardness", reverse=True)
```

---

## 3. Class Imbalance Analysis

**The problem**: 10,000 "forest" polygons but only 50 "wetland" polygons. Model ignores rare classes.

### Diagnose the problem

```python
from fiftyone import ViewField as F

# Class distribution
counts = dataset.count_values("ground_truth.detections.label")
print(counts)
# {'forest': 10000, 'urban': 5000, 'wetland': 50, 'bare_rock': 30}

# Visualize imbalance
plot = fo.CategoricalHistogram(
    "ground_truth.detections.label",
    order="frequency",
    log=True,  # Log scale to see rare classes
)
plot.show()

# Samples with rare classes
rare_classes = ["wetland", "bare_rock"]
rare_view = dataset.filter_labels(
    "ground_truth",
    F("label").is_in(rare_classes)
)
print(f"Samples with rare classes: {len(rare_view)}")
```

### Visualize rare class distribution in embedding space

```python
import fiftyone.brain as fob

# Are rare classes clustered or scattered?
results = fob.compute_visualization(
    dataset,
    patches_field="ground_truth",
    brain_key="class_distribution"
)

# Color by class
results.visualize(labels="ground_truth.detections.label")

# If rare classes are scattered across embedding space,
# you might need more diverse samples
# If clustered, fewer samples might be OK
```

### Stratified analysis

```python
# Evaluate model performance PER CLASS
results = dataset.evaluate_detections(
    "predictions",
    gt_field="ground_truth",
    eval_key="eval"
)

# Per-class metrics
results.print_report()

# Focus on false negatives for rare classes
fn_rare = dataset.filter_labels(
    "ground_truth",
    (F("label") == "wetland") & (F("eval") == "fn")
)
```

---

## 4. Image Quality Filtering for Remote Sensing

**The problem**: Cloudy images, shadows, motion blur (drone), atmospheric haze.

### Custom quality metrics

```python
import numpy as np
from PIL import Image

def compute_cloud_score(filepath):
    """Simple cloud/brightness detector for RGB imagery."""
    img = np.array(Image.open(filepath))
    # High brightness + low variance = likely clouds
    brightness = img.mean() / 255
    variance = img.std() / 255
    cloud_score = brightness * (1 - variance)  # High brightness, low variance = clouds
    return float(cloud_score)

def compute_shadow_ratio(filepath):
    """Estimate shadow coverage."""
    img = np.array(Image.open(filepath))
    # Very dark pixels
    dark_threshold = 30
    shadow_pixels = (img.mean(axis=2) < dark_threshold).sum()
    total_pixels = img.shape[0] * img.shape[1]
    return shadow_pixels / total_pixels

# Apply to dataset
for sample in dataset.iter_samples(autosave=True):
    sample["cloud_score"] = compute_cloud_score(sample.filepath)
    sample["shadow_ratio"] = compute_shadow_ratio(sample.filepath)

# Filter out problematic images
clean_view = dataset.match(
    (F("cloud_score") < 0.7) & (F("shadow_ratio") < 0.3)
)
```

### Use the Image Quality Plugin

```python
# Install: fiftyone plugins download https://github.com/jacobmarks/image-quality-issues/

import fiftyone.operators as foo

# These are particularly useful for aerial imagery:
compute_brightness = foo.get_operator("@jacobmarks/image_issues/compute_brightness")
compute_contrast = foo.get_operator("@jacobmarks/image_issues/compute_contrast")
compute_entropy = foo.get_operator("@jacobmarks/image_issues/compute_entropy")  # Low entropy = uniform areas like clouds/water

compute_brightness(dataset)
compute_contrast(dataset)
compute_entropy(dataset)

# Low entropy often indicates clouds, water, or snow
low_info_images = dataset.match(F("entropy") < 5.0)
```

---

## 5. Multi-Temporal / Seasonal Analysis

**The problem**: Forest in summer vs winter looks completely different. Model trained on summer fails on winter.

### Tag by season/date

```python
from datetime import datetime

for sample in dataset.iter_samples(autosave=True):
    # Extract date from EXIF or filename
    capture_date = extract_date(sample.filepath)  # Your function
    sample["capture_date"] = capture_date
    
    month = capture_date.month
    if month in [12, 1, 2]:
        sample["season"] = "winter"
    elif month in [3, 4, 5]:
        sample["season"] = "spring"
    elif month in [6, 7, 8]:
        sample["season"] = "summer"
    else:
        sample["season"] = "autumn"

# Analyze class distribution per season
for season in ["spring", "summer", "autumn", "winter"]:
    view = dataset.match(F("season") == season)
    print(f"\n{season.upper()}: {len(view)} samples")
    print(view.count_values("ground_truth.detections.label"))
```

### Visualize seasonal clusters

```python
import fiftyone.brain as fob

fob.compute_visualization(dataset, brain_key="seasonal_viz")

results = dataset.load_brain_results("seasonal_viz")
results.visualize(labels="season")

# If seasons form separate clusters, your model might not generalize across seasons
# Consider: season-specific models or season as an input feature
```

### Evaluate per season

```python
# Model trained on summer — how does it perform on winter?
for season in dataset.distinct("season"):
    view = dataset.match(F("season") == season)
    results = view.evaluate_detections(
        "predictions",
        gt_field="ground_truth",
        eval_key=f"eval_{season}"
    )
    print(f"\n{season}: mAP = {results.mAP():.3f}")
```

---

## 6. Geographic Stratification

**The problem**: Model works great in lowland forests but fails in alpine regions.

### Analyze performance by geography

```python
# Add elevation/terrain type
for sample in dataset.iter_samples(autosave=True):
    lat, lon = sample["location"].point[1], sample["location"].point[0]
    sample["elevation"] = get_elevation(lat, lon)  # From DEM
    sample["terrain_type"] = classify_terrain(lat, lon)  # Your classification

# Performance by terrain
for terrain in dataset.distinct("terrain_type"):
    view = dataset.match(F("terrain_type") == terrain)
    results = view.evaluate_detections(
        "predictions", gt_field="ground_truth", eval_key=f"eval_{terrain}"
    )
    print(f"{terrain}: mAP = {results.mAP():.3f}, n={len(view)}")
```

### Visualize geographic coverage

```python
# Are embeddings clustered by geography?
fob.compute_visualization(dataset, brain_key="geo_viz")
results = dataset.load_brain_results("geo_viz")
results.visualize(labels="terrain_type")

# Large gaps = areas where you need more data
```

---

## 7. Annotation Quality for Complex Scenes

### Find overlapping annotations (duplicate boxes)

```python
import fiftyone.utils.iou as foui
from fiftyone import ViewField as F

# Compute max IoU for each detection against other detections in same image
foui.compute_max_ious(
    dataset,
    "ground_truth",
    iou_attr="max_iou",
    classwise=True
)

# Overlapping boxes (potential duplicates)
overlapping = dataset.filter_labels(
    "ground_truth",
    F("max_iou") > 0.7
)

# Tag for re-annotation
for sample in overlapping.iter_samples(autosave=True):
    sample.tags.append("needs_review_overlap")
```

### Find edge annotations (cut-off objects)

```python
# Objects near tile boundaries — might be incomplete
def is_edge_detection(det, margin=0.02):
    x, y, w, h = det.bounding_box
    return (x < margin or y < margin or 
            x + w > 1 - margin or y + h > 1 - margin)

for sample in dataset.iter_samples(autosave=True):
    for det in sample["ground_truth"].detections:
        det["is_edge"] = is_edge_detection(det)

# Review edge detections separately
edge_dets = dataset.filter_labels("ground_truth", F("is_edge") == True)
```

### Use mistakenness to find annotation errors

```python
import fiftyone.brain as fob

# Requires predictions with logits
fob.compute_mistakenness(
    dataset,
    pred_field="predictions",
    label_field="ground_truth",
    use_logits=True
)

# Most likely annotation mistakes
likely_mistakes = dataset.sort_by("mistakenness", reverse=True).take(200)

# Tag for human review
for sample in likely_mistakes.iter_samples(autosave=True):
    sample.tags.append("annotation_review")
```

---

## 8. Building a Diverse Training Set

### Maximize diversity, minimize redundancy

```python
import fiftyone.brain as fob

# Compute similarity index
fob.compute_similarity(dataset, brain_key="img_sim")
sim_index = dataset.load_brain_results("img_sim")

# Find maximally diverse subset
# E.g., select 5000 most diverse samples for annotation
unique_ids = sim_index.find_unique(5000)
diverse_view = dataset.select(unique_ids)

# These samples cover the embedding space well
# Prioritize these for annotation
```

### Combine uniqueness with representativeness

```python
# Uniqueness = outliers (good for edge cases)
# Representativeness = prototypes (good for common cases)

fob.compute_uniqueness(dataset)
fob.compute_representativeness(dataset)

# Strategy: Sample from both distributions
# 70% representative (common cases) + 30% unique (edge cases)
n_samples = 1000

representative_view = dataset.sort_by("representativeness", reverse=True).take(int(n_samples * 0.7))
unique_view = dataset.sort_by("uniqueness", reverse=True).take(int(n_samples * 0.3))

# Combine and deduplicate
sample_ids = set(representative_view.values("id") + unique_view.values("id"))
balanced_view = dataset.select(list(sample_ids))
```

### Active learning workflow

```python
# 1. Start with small labeled set
# 2. Train initial model
# 3. Run predictions on unlabeled data
# 4. Find samples where model is uncertain (high hardness)

fob.compute_hardness(dataset, label_field="predictions")

# 5. Also find samples that are different from training data
fob.compute_uniqueness(dataset)

# 6. Combine: samples that are BOTH hard AND unique
hard_unique = dataset.match(
    (F("hardness") > 0.7) & (F("uniqueness") > 0.5)
)

# 7. Send to annotation
hard_unique.annotate("active_learning_round_2", ...)
```

---

## 9. Detection-Specific: Size Distribution Analysis

**The problem**: Model detects large trees but misses small ones.

```python
from fiftyone import ViewField as F

# Compute detection areas
dataset.compute_metadata()

for sample in dataset.iter_samples(autosave=True):
    if sample.metadata is None:
        continue
    img_w, img_h = sample.metadata.width, sample.metadata.height
    for det in sample["ground_truth"].detections:
        x, y, w, h = det.bounding_box
        # Area in pixels
        det["area_px"] = (w * img_w) * (h * img_h)
        # Size category
        if det["area_px"] < 32**2:
            det["size_cat"] = "small"
        elif det["area_px"] < 96**2:
            det["size_cat"] = "medium"
        else:
            det["size_cat"] = "large"

# Distribution
print(dataset.count_values("ground_truth.detections.size_cat"))

# Evaluate by size
for size in ["small", "medium", "large"]:
    view = dataset.filter_labels("ground_truth", F("size_cat") == size)
    results = view.evaluate_detections(
        "predictions", gt_field="ground_truth", eval_key=f"eval_{size}"
    )
    print(f"{size}: Recall = {results.metrics()['recall']:.3f}")
```

---

## 10. Aggregation & Reporting

### Dataset health dashboard

```python
import fiftyone as fo
from fiftyone import ViewField as F

# Interactive dashboard
plot1 = fo.CategoricalHistogram("ground_truth.detections.label", order="frequency", log=True)
plot2 = fo.NumericalHistogram("uniqueness", bins=50)
plot3 = fo.NumericalHistogram("ground_truth.detections.area_px", bins=50, log=True)
plot4 = fo.CategoricalHistogram("season", order="frequency")

dashboard = fo.ViewGrid([
    [plot1, plot2],
    [plot3, plot4]
])

session = fo.launch_app(dataset)
session.plots.attach(dashboard)
```

### Export statistics for reports

```python
# Summary statistics
stats = {
    "total_samples": dataset.count(),
    "total_detections": dataset.count("ground_truth.detections"),
    "classes": dataset.count_values("ground_truth.detections.label"),
    "samples_per_season": dataset.count_values("season"),
    "mean_uniqueness": dataset.mean("uniqueness"),
    "mean_detections_per_sample": dataset.mean(F("ground_truth.detections").length()),
}

import json
with open("dataset_statistics.json", "w") as f:
    json.dump(stats, f, indent=2)
```

---

## Summary: Priority Actions for Nature Mapping

| Priority | Action | Why |
|----------|--------|-----|
| 🔴 Critical | Geographic splits (not random) | Prevents massive leakage from adjacent tiles |
| 🔴 Critical | Verify with `compute_leaky_splits` | Catches remaining visual leaks |
| 🟠 High | Object-level embeddings (`patches_field`) | Analyze individual trees/buildings, not images |
| 🟠 High | Class imbalance analysis | Rare habitats are often most important |
| 🟠 High | Image quality filtering | Remove clouds, shadows, blur |
| 🟡 Medium | Temporal/seasonal stratification | Ensure model generalizes across seasons |
| 🟡 Medium | Geographic stratification | Performance varies by terrain |
| 🟡 Medium | Size-based evaluation | Small objects often missed |
| 🟢 Nice | Active learning workflow | Efficient annotation prioritization |
| 🟢 Nice | Mistakenness for annotation QA | Find labeling errors |
