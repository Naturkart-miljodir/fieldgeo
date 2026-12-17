# FiftyOne Brain & Evaluation Methods - Complete Comparison

## Overview

FiftyOne provides two categories of analysis tools:

1. **Brain Methods** (`fiftyone.brain`) — Dataset analysis and curation (no labels required for most)
2. **Evaluation API** (`evaluate_*`) — Model performance metrics (requires predictions + ground truth)

---

# Part 1: Brain Methods (Dataset Analysis)

## Uniqueness (`compute_uniqueness`)

**Purpose**: Score each sample on how "unique" it is relative to the entire dataset.

- Returns a **single scalar value per sample** (0 to 1)
- Higher = more unique/isolated in embedding space
- Lower = more similar to other samples (potential duplicate)
- **No labels required** — works on raw images

```python
import fiftyone.brain as fob

fob.compute_uniqueness(dataset)

# Now each sample has a 'uniqueness' field
dataset.sort_by("uniqueness", reverse=True)  # Most unique first
dataset.sort_by("uniqueness")                 # Potential duplicates first
```

**Use case**: Find outliers, prioritize diverse samples for annotation, detect near-duplicates.

---

## Similarity Index (`compute_similarity`)

**Purpose**: Build a **queryable index** for finding similar samples.

- Creates a searchable data structure (not a per-sample score)
- Enables queries: "find samples similar to X"
- Supports text queries with CLIP models
- Can find duplicates and unique subsets via methods on the index
- **No labels required**

```python
import fiftyone.brain as fob

# Build the index
sim_index = fob.compute_similarity(dataset, brain_key="img_sim")

# Query by sample
similar_view = dataset.sort_by_similarity(sample_id, k=10)

# Query by text (if using CLIP)
similar_view = dataset.sort_by_similarity("a photo of a dog", k=10)

# Find duplicates
sim_index.find_duplicates(thresh=0.1)

# Find maximally unique subset
sim_index.find_unique(100)  # Get 100 most unique samples
```

**Use case**: Search your dataset, find similar examples to a failure case, text-based retrieval.

---

## Visualization (`compute_visualization`)

**Purpose**: Generate 2D/3D embeddings for interactive exploration.

- Creates low-dimensional representations (UMAP, t-SNE, PCA)
- Enables visual clustering in the FiftyOne App
- **No labels required**

```python
import fiftyone.brain as fob

# Compute visualization embeddings
results = fob.compute_visualization(
    dataset,
    brain_key="img_viz",
    method="umap",       # or "tsne", "pca"
    num_dims=2           # 2 or 3
)

# Launch App with embeddings panel
session = fo.launch_app(dataset)
```

**Use case**: Visual exploration, cluster discovery, identifying data distribution patterns.

---

## Representativeness (`compute_representativeness`)

**Purpose**: Score each sample on how "representative" it is of the overall dataset.

- Returns a **scalar value per sample** (0 to 1)
- Higher = more representative (near cluster centers)
- Lower = more unusual/edge case
- Inverse concept of uniqueness
- **No labels required**

```python
import fiftyone.brain as fob

fob.compute_representativeness(dataset)

# Most representative samples (prototypes)
dataset.sort_by("representativeness", reverse=True)

# Least representative (edge cases)
dataset.sort_by("representativeness")
```

**Use case**: Find prototypical examples, identify "easy" samples, select representative subset for annotation.

---

## Hardness (`compute_hardness`)

**Purpose**: Score each sample on how "hard" it is for a model to learn.

- Returns a **scalar value per sample**
- Higher = harder for the model
- **Requires model predictions with logits**
- Based on prediction confidence/uncertainty

```python
import fiftyone.brain as fob

# Requires predictions field with logits
fob.compute_hardness(dataset, label_field="predictions")

# Hard samples (model struggles)
dataset.sort_by("hardness", reverse=True)

# Easy samples
dataset.sort_by("hardness")
```

**Use case**: Hard sample mining, active learning, curriculum learning, identifying challenging edge cases.

---

## Mistakenness (`compute_mistakenness`)

**Purpose**: Detect potential **annotation errors** by comparing predictions to ground truth.

- Returns a **scalar value per sample**
- Higher = more likely the annotation is wrong
- **Requires both predictions and ground truth labels**
- Also identifies missing and spurious objects (for detection)

```python
import fiftyone.brain as fob

fob.compute_mistakenness(
    dataset,
    pred_field="predictions",
    label_field="ground_truth",
    use_logits=True  # Better results with logits
)

# Likely annotation mistakes
dataset.sort_by("mistakenness", reverse=True)

# For detection: check possible_missing, possible_spurious fields
view = dataset.match(F("possible_missing") > 0)
```

**Use case**: QA annotations, find labeling errors, improve annotation quality.

---

## Exact Duplicates (`compute_exact_duplicates`)

**Purpose**: Find samples with **identical media files** (hash-based).

- Uses file hashes for exact matching
- Fast, deterministic
- **No embeddings required**

```python
import fiftyone.brain as fob

results = fob.compute_exact_duplicates(dataset)
print(results)

# Get duplicate groups
results.duplicates_map  # {sample_id: [duplicate_ids]}
```

**Use case**: Dataset cleaning, storage optimization, deduplication before training.

---

## Near Duplicates (`compute_near_duplicates`)

**Purpose**: Find samples that are **visually similar** (embedding-based).

- Uses embedding distance with configurable threshold
- More flexible than exact duplicates
- **Requires embeddings**

```python
import fiftyone.brain as fob

results = fob.compute_near_duplicates(
    dataset,
    threshold=0.1,  # Distance threshold
    embeddings="embeddings"  # or compute automatically
)

# View near duplicates
print(results)
```

**Use case**: Remove redundant samples, augmentation leak detection, dataset cleaning.

---

## Brain Methods Comparison Table

| Method | Output | Requires Labels | Requires Predictions | Main Use |
|--------|--------|-----------------|---------------------|----------|
| `compute_uniqueness` | Scalar per sample | No | No | Find outliers/duplicates |
| `compute_similarity` | Queryable index | No | No | Search, find similar samples |
| `compute_visualization` | 2D/3D coords | No | No | Visual exploration |
| `compute_representativeness` | Scalar per sample | No | No | Find prototypical samples |
| `compute_hardness` | Scalar per sample | No | **Yes (with logits)** | Hard sample mining |
| `compute_mistakenness` | Scalar per sample | **Yes** | **Yes** | Annotation QA |
| `compute_exact_duplicates` | Duplicate groups | No | No | Exact file matching |
| `compute_near_duplicates` | Duplicate groups | No | No | Visual similarity matching |

---

# Part 2: Evaluation API (Model Performance)

## Classification Evaluation (`evaluate_classifications`)

**Purpose**: Evaluate classification predictions against ground truth.

- Computes accuracy, precision, recall, F1-score
- Generates confusion matrices
- Supports binary, multiclass, multi-label

```python
results = dataset.evaluate_classifications(
    "predictions",
    gt_field="ground_truth",
    eval_key="eval"
)

# Print metrics
results.print_report()

# Plot confusion matrix
plot = results.plot_confusion_matrix()

# Per-sample: eval field shows correct/incorrect
view = dataset.match(F("eval") == False)  # Wrong predictions
```

**Metrics available**: Accuracy, precision, recall, F1, support, confusion matrix.

---

## Detection Evaluation (`evaluate_detections`)

**Purpose**: Evaluate object detection predictions (COCO-style by default).

- Computes mAP, precision, recall at various IoU thresholds
- Matches predictions to ground truth
- Tags each detection as TP/FP/FN
- Supports: Detections, Polylines, Keypoints, Instance Segmentation

```python
results = dataset.evaluate_detections(
    "predictions",
    gt_field="ground_truth",
    eval_key="eval",
    compute_mAP=True,
    iou=0.5
)

# Print mAP and per-class metrics
results.print_report()
print(f"mAP: {results.mAP()}")

# Per-detection: eval field shows tp/fp/fn
view = dataset.filter_labels("predictions", F("eval") == "fp")  # False positives

# Per-sample: eval_tp, eval_fp, eval_fn counts
view = dataset.sort_by("eval_fp", reverse=True)  # Most FPs first
```

**Methods supported**:
- `coco` (default) — COCO-style evaluation
- `open-images` — Open Images style
- `activitynet` — For temporal detections

---

## Segmentation Evaluation (`evaluate_segmentations`)

**Purpose**: Evaluate semantic segmentation masks.

- Pixelwise comparison
- Per-class and overall metrics
- Supports boundary-only evaluation

```python
results = dataset.evaluate_segmentations(
    "predictions",
    gt_field="ground_truth",
    eval_key="eval"
)

results.print_report()

# Per-sample: accuracy, precision, recall fields
view = dataset.sort_by("eval_accuracy")  # Worst segmentations first
```

**Metrics available**: Pixel accuracy, IoU, precision, recall per class.

---

## Regression Evaluation (`evaluate_regressions`)

**Purpose**: Evaluate continuous value predictions.

- Computes MSE, MAE, R², and other regression metrics

```python
results = dataset.evaluate_regressions(
    "predictions",
    gt_field="ground_truth",
    eval_key="eval"
)

results.print_report()
print(f"MSE: {results.mse()}")
print(f"MAE: {results.mae()}")
print(f"R²: {results.r2()}")
```

---

## Evaluation API Comparison Table

| Method | Task Type | Key Metrics | Per-Sample Fields |
|--------|-----------|-------------|-------------------|
| `evaluate_classifications` | Classification | Accuracy, P/R/F1, confusion matrix | `eval` (correct/incorrect) |
| `evaluate_detections` | Object Detection | mAP, P/R per class, IoU | `eval` (tp/fp/fn), `eval_tp/fp/fn` counts |
| `evaluate_segmentations` | Semantic Segmentation | Pixel accuracy, IoU, P/R | `eval_accuracy/precision/recall` |
| `evaluate_regressions` | Regression | MSE, MAE, R² | Error per sample |

---

# When to Use What?

## Dataset Curation (Brain Methods)

| Goal | Method |
|------|--------|
| Quick duplicate check | `compute_uniqueness` (sort low) |
| Interactive search | `compute_similarity` |
| Visual cluster exploration | `compute_visualization` |
| Find representative samples | `compute_representativeness` |
| Find hard training samples | `compute_hardness` |
| QA annotation quality | `compute_mistakenness` |
| Remove exact duplicates | `compute_exact_duplicates` |
| Remove visually similar | `compute_near_duplicates` |

## Model Evaluation (Evaluation API)

| Task | Method |
|------|--------|
| Image/video classification | `evaluate_classifications` |
| Object detection | `evaluate_detections` |
| Instance segmentation | `evaluate_detections` (with `use_masks=True`) |
| Semantic segmentation | `evaluate_segmentations` |
| Regression/continuous values | `evaluate_regressions` |

---

# Combining Methods — Typical Workflow

```python
import fiftyone as fo
import fiftyone.brain as fob

# 1. Load dataset with predictions
dataset = fo.load_dataset("my_dataset")

# 2. Dataset analysis (no labels needed)
fob.compute_uniqueness(dataset)
fob.compute_visualization(dataset, brain_key="viz")
fob.compute_similarity(dataset, brain_key="sim")

# 3. Model-aware analysis (needs predictions)
fob.compute_hardness(dataset, label_field="predictions")
fob.compute_mistakenness(dataset, pred_field="predictions", label_field="ground_truth")

# 4. Formal evaluation (needs predictions + GT)
results = dataset.evaluate_detections(
    "predictions",
    gt_field="ground_truth",
    eval_key="eval",
    compute_mAP=True
)

# 5. Explore in App
session = fo.launch_app(dataset)

# 6. Create views for review
hard_samples = dataset.sort_by("hardness", reverse=True).take(100)
likely_mistakes = dataset.sort_by("mistakenness", reverse=True).take(100)
false_positives = dataset.filter_labels("predictions", F("eval") == "fp")
```
