# VLM + FiftyOne Active Learning Workflow for Land Cover Mapping

A comprehensive guide for using Vision Language Models (VLMs) with FiftyOne for active learning and dataset cleaning in Norwegian land cover mapping projects.

## Overview

This workflow combines FiftyOne's data curation capabilities with Qwen2.5-VL for:
- **Pre-labeling** aerial imagery with zero-shot classification
- **Quality assessment** of existing coarse labels
- **Disagreement detection** between VLM predictions and existing labels
- **Active learning** sample selection for annotation
- **Geographic analysis** of label quality across Norway

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        VLM + FiftyOne Workflow                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  1. INITIAL ASSESSMENT          2. VLM PRE-LABELING                        │
│     ├── Load existing labels       ├── Zero-shot classification            │
│     ├── Compute embeddings         ├── Confidence scoring                  │
│     └── Visualize clusters         └── Description generation              │
│                                                                             │
│  3. DISAGREEMENT DETECTION      4. ACTIVE LEARNING                         │
│     ├── VLM vs existing labels     ├── Find hard samples                   │
│     ├── Flag for review            ├── Find edge cases                     │
│     └── Prioritize corrections     └── Select for annotation               │
│                                                                             │
│  5. ITERATIVE REFINEMENT        6. QUALITY MONITORING                      │
│     ├── Train/update model         ├── Track metrics over regions          │
│     ├── Re-evaluate with VLM       ├── Geographic stratification           │
│     └── Human review cycles        └── Temporal consistency                │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Requirements

```bash
pip install fiftyone torch transformers<=4.49.0 qwen-vl-utils pandas geopandas tqdm
```

---

## Configuration

```python
"""
VLM-assisted Land Cover Mapping Workflow for Norway
Using FiftyOne + Qwen2.5-VL for active learning and dataset cleaning.
"""

import fiftyone as fo
import fiftyone.zoo as foz
import fiftyone.brain as fob
from fiftyone import ViewField as F
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from typing import List, Dict, Optional
from datetime import datetime


# ============================================================
# CONFIGURATION
# ============================================================

# Your land cover classes (adjust to your schema)
LAND_COVER_CLASSES = [
    "forest_coniferous",
    "forest_deciduous", 
    "forest_mixed",
    "wetland",
    "bog",
    "water",
    "agricultural_field",
    "agricultural_pasture",
    "urban_residential",
    "urban_industrial",
    "urban_road",
    "bare_rock",
    "bare_soil",
    "snow_ice",
    "heath",
    "grassland",
]

# Norwegian-specific descriptions for better VLM understanding
CLASS_DESCRIPTIONS = {
    "forest_coniferous": "dense evergreen forest with spruce (gran) or pine (furu)",
    "forest_deciduous": "deciduous forest with birch (bjørk), oak, or other broadleaf trees",
    "forest_mixed": "mixed forest with both coniferous and deciduous trees",
    "wetland": "wet area with visible water and marsh vegetation",
    "bog": "peat bog (myr) with characteristic brown/orange coloring and sparse vegetation",
    "water": "open water surface (lake, river, fjord)",
    "agricultural_field": "cultivated agricultural field, may show crop rows or bare soil",
    "agricultural_pasture": "green pasture or grazing land",
    "urban_residential": "residential buildings with houses and gardens",
    "urban_industrial": "industrial or commercial buildings, parking lots",
    "urban_road": "roads, highways, or paved surfaces",
    "bare_rock": "exposed bedrock or rocky terrain",
    "bare_soil": "exposed soil without vegetation",
    "snow_ice": "snow or ice covered area",
    "heath": "low heath vegetation (lyng) typical of mountain areas",
    "grassland": "natural grassland or meadow",
}
```

---

## Phase 1: Initial Setup and Data Loading

```python
# ============================================================
# PHASE 1: INITIAL SETUP AND DATA LOADING
# ============================================================

def setup_vlm_model(checkpoint: str = "Qwen/Qwen2.5-VL-3B-Instruct"):
    """Initialize the VLM model."""
    foz.register_zoo_model_source(
        "https://github.com/harpreetsahota204/qwen2_5_vl",
        overwrite=True
    )
    return foz.load_zoo_model(checkpoint)


def load_land_cover_dataset(
    image_dir: str,
    existing_labels_path: Optional[str] = None,
    dataset_name: str = "norway_land_cover",
    geojson_path: Optional[str] = None,
) -> fo.Dataset:
    """
    Load aerial imagery dataset with optional existing labels.
    
    Args:
        image_dir: Directory containing aerial image tiles
        existing_labels_path: Path to existing labels (CSV, GeoJSON, etc.)
        dataset_name: Name for FiftyOne dataset
        geojson_path: Optional GeoJSON with spatial metadata
    
    Returns:
        FiftyOne dataset
    """
    # Check if dataset already exists
    if fo.dataset_exists(dataset_name):
        print(f"Loading existing dataset: {dataset_name}")
        return fo.load_dataset(dataset_name)
    
    # Create new dataset from images
    dataset = fo.Dataset.from_dir(
        dataset_dir=image_dir,
        dataset_type=fo.types.ImageDirectory,
        name=dataset_name,
    )
    dataset.persistent = True
    
    # Add existing labels if provided
    if existing_labels_path:
        add_existing_labels(dataset, existing_labels_path)
    
    # Add geolocation if provided
    if geojson_path:
        add_geolocation(dataset, geojson_path)
    
    print(f"Dataset created: {len(dataset)} samples")
    return dataset


def add_existing_labels(dataset: fo.Dataset, labels_path: str):
    """Add existing coarse labels to dataset."""
    # Adjust based on your label format
    if labels_path.endswith(".csv"):
        df = pd.read_csv(labels_path)
        for _, row in tqdm(df.iterrows(), desc="Adding labels"):
            filepath = row["filepath"]  # Adjust column name
            label = row["land_cover"]   # Adjust column name
            
            sample = dataset[filepath]
            sample["existing_label"] = fo.Classification(label=label)
            sample["mapper_id"] = row.get("mapper_id", "unknown")
            sample["label_date"] = row.get("date", None)
            sample.save()
    
    elif labels_path.endswith(".geojson"):
        import geopandas as gpd
        gdf = gpd.read_file(labels_path)
        # Process GeoJSON labels...


def add_geolocation(dataset: fo.Dataset, geojson_path: str):
    """Add geolocation metadata from GeoJSON."""
    import geopandas as gpd
    
    gdf = gpd.read_file(geojson_path)
    
    for sample in tqdm(dataset.iter_samples(autosave=True), desc="Adding geolocation"):
        # Match by filename or other identifier
        filename = Path(sample.filepath).stem
        matching = gdf[gdf["filename"] == filename]
        
        if len(matching) > 0:
            geom = matching.iloc[0].geometry
            centroid = geom.centroid
            sample["location"] = fo.GeoLocation(
                point=[centroid.x, centroid.y]  # [longitude, latitude]
            )
            # Add region/kommune info if available
            sample["kommune"] = matching.iloc[0].get("kommune", None)
            sample["fylke"] = matching.iloc[0].get("fylke", None)
```

---

## Phase 2: Compute Embeddings and Explore Data

```python
# ============================================================
# PHASE 2: COMPUTE EMBEDDINGS AND EXPLORE DATA
# ============================================================

def compute_embeddings_and_visualize(
    dataset: fo.Dataset,
    embedding_model: str = "clip-vit-base32-torch",
):
    """
    Compute embeddings for similarity search and visualization.
    """
    print("Computing embeddings...")
    
    # Use CLIP for general embeddings
    model = foz.load_zoo_model(embedding_model)
    
    # Compute embeddings
    dataset.compute_embeddings(
        model,
        embeddings_field="clip_embeddings",
    )
    
    # Build similarity index
    print("Building similarity index...")
    fob.compute_similarity(
        dataset,
        embeddings="clip_embeddings",
        brain_key="clip_sim",
    )
    
    # Compute 2D visualization
    print("Computing UMAP visualization...")
    fob.compute_visualization(
        dataset,
        embeddings="clip_embeddings",
        brain_key="clip_viz",
        method="umap",
        num_dims=2,
    )
    
    # Compute uniqueness scores
    print("Computing uniqueness...")
    fob.compute_uniqueness(
        dataset,
        embeddings="clip_embeddings",
        uniqueness_field="uniqueness",
    )
    
    # Compute representativeness
    print("Computing representativeness...")
    fob.compute_representativeness(
        dataset,
        embeddings="clip_embeddings",
        representativeness_field="representativeness",
    )
    
    print("Embedding analysis complete!")
```

---

## Phase 3: VLM-Based Pre-Labeling and Quality Assessment

```python
# ============================================================
# PHASE 3: VLM-BASED PRE-LABELING AND QUALITY ASSESSMENT
# ============================================================

def vlm_classify_land_cover(
    dataset: fo.Dataset,
    model,
    output_field: str = "vlm_prediction",
    batch_size: int = 100,
):
    """
    Use VLM to classify land cover for all samples.
    """
    model.operation = "vqa"
    
    # Build class list for prompt
    class_options = ", ".join(LAND_COVER_CLASSES)
    
    model.prompt = f"""Analyze this aerial/satellite image and classify the dominant land cover type.
    
Available classes: {class_options}

Consider:
- This is 1-meter resolution aerial photography from Norway
- Look at texture, color, and patterns
- Choose the SINGLE most dominant class

Reply with ONLY the class name, nothing else."""

    print(f"Classifying {len(dataset)} samples with VLM...")
    dataset.apply_model(model, label_field=output_field)
    
    # Normalize predictions
    for sample in tqdm(dataset.iter_samples(autosave=True), desc="Normalizing"):
        pred = sample[output_field]
        if pred:
            # Clean and normalize the prediction
            normalized = normalize_class_name(pred)
            sample[f"{output_field}_normalized"] = normalized


def vlm_assess_quality(
    dataset: fo.Dataset,
    model,
):
    """
    Use VLM to assess image quality and label confidence.
    """
    model.operation = "vqa"
    
    # Image quality assessment
    model.prompt = """Assess this aerial image quality for land cover mapping.
Consider: cloud cover, shadow, blur, exposure.
Reply with one word: GOOD, MODERATE, or POOR."""
    
    print("Assessing image quality...")
    dataset.apply_model(model, label_field="image_quality")
    
    # Shadow assessment
    model.prompt = "What percentage of this image is affected by shadows? Reply with a number: 0, 25, 50, 75, or 100."
    dataset.apply_model(model, label_field="shadow_percentage")
    
    # Cloud assessment
    model.prompt = "What percentage of this image is obscured by clouds? Reply with a number: 0, 25, 50, 75, or 100."
    dataset.apply_model(model, label_field="cloud_percentage")
    
    # Classification confidence
    model.prompt = """How confident are you in classifying this image's land cover?
Consider if the land cover is clearly visible and unambiguous.
Reply with one word: HIGH, MEDIUM, or LOW."""
    
    dataset.apply_model(model, label_field="vlm_confidence")


def vlm_describe_and_reason(
    dataset: fo.Dataset,
    model,
    subset: Optional[fo.DatasetView] = None,
):
    """
    Get detailed VLM descriptions for difficult samples.
    Use on subsets, not full dataset (expensive).
    """
    view = subset if subset is not None else dataset
    
    model.operation = "vqa"
    model.prompt = """Describe this aerial image in detail for land cover mapping purposes.
Include:
1. Main land cover types visible
2. Vegetation characteristics
3. Any human-made structures
4. Terrain features
5. Any factors that make classification difficult

Be specific and concise."""

    print(f"Generating descriptions for {len(view)} samples...")
    view.apply_model(model, label_field="vlm_description")


def normalize_class_name(raw_prediction: str) -> str:
    """Normalize VLM prediction to standard class name."""
    pred_lower = raw_prediction.lower().strip()
    
    # Direct match
    if pred_lower in LAND_COVER_CLASSES:
        return pred_lower
    
    # Fuzzy matching
    for cls in LAND_COVER_CLASSES:
        if cls in pred_lower or pred_lower in cls:
            return cls
    
    # Common mappings
    mappings = {
        "forest": "forest_mixed",
        "conifer": "forest_coniferous",
        "spruce": "forest_coniferous",
        "pine": "forest_coniferous",
        "birch": "forest_deciduous",
        "deciduous": "forest_deciduous",
        "water body": "water",
        "lake": "water",
        "river": "water",
        "urban": "urban_residential",
        "building": "urban_residential",
        "road": "urban_road",
        "field": "agricultural_field",
        "farm": "agricultural_field",
        "pasture": "agricultural_pasture",
        "grass": "grassland",
        "meadow": "grassland",
        "myr": "bog",
        "peat": "bog",
        "marsh": "wetland",
        "swamp": "wetland",
        "rock": "bare_rock",
        "mountain": "bare_rock",
        "snow": "snow_ice",
        "glacier": "snow_ice",
    }
    
    for key, value in mappings.items():
        if key in pred_lower:
            return value
    
    return "unknown"
```

---

## Phase 4: Disagreement Detection and Prioritization

```python
# ============================================================
# PHASE 4: DISAGREEMENT DETECTION AND PRIORITIZATION
# ============================================================

def find_label_disagreements(
    dataset: fo.Dataset,
    existing_field: str = "existing_label",
    vlm_field: str = "vlm_prediction_normalized",
) -> fo.DatasetView:
    """
    Find samples where VLM disagrees with existing labels.
    These are prime candidates for review.
    """
    # Add disagreement flag
    for sample in tqdm(dataset.iter_samples(autosave=True), desc="Finding disagreements"):
        existing = sample[existing_field]
        vlm_pred = sample.get(vlm_field)
        
        if existing and vlm_pred:
            existing_label = existing.label if hasattr(existing, 'label') else existing
            agrees = existing_label == vlm_pred
            sample["labels_agree"] = agrees
            sample["disagreement_type"] = None if agrees else f"{existing_label} → {vlm_pred}"
        else:
            sample["labels_agree"] = None
            sample["disagreement_type"] = "missing_prediction"
    
    # Return disagreements view
    disagreements = dataset.match(F("labels_agree") == False)
    print(f"Found {len(disagreements)} disagreements out of {len(dataset)} samples")
    
    return disagreements


def prioritize_for_review(dataset: fo.Dataset) -> Dict[str, fo.DatasetView]:
    """
    Create prioritized views for human review.
    
    Returns:
        Dictionary of named views sorted by priority
    """
    views = {}
    
    # Priority 1: Disagreements with high VLM confidence (likely label errors)
    views["high_priority_errors"] = dataset.match(
        (F("labels_agree") == False) & 
        (F("vlm_confidence").contains_str("HIGH"))
    ).sort_by("uniqueness", reverse=True)
    
    # Priority 2: Low quality images that need re-collection
    views["poor_quality"] = dataset.match(
        F("image_quality").contains_str("POOR")
    )
    
    # Priority 3: High shadow/cloud coverage
    views["obscured_images"] = dataset.match(
        (F("shadow_percentage").contains_str("75")) |
        (F("shadow_percentage").contains_str("100")) |
        (F("cloud_percentage").contains_str("75")) |
        (F("cloud_percentage").contains_str("100"))
    )
    
    # Priority 4: Low VLM confidence (ambiguous samples)
    views["ambiguous"] = dataset.match(
        F("vlm_confidence").contains_str("LOW")
    ).sort_by("representativeness", reverse=True)  # Start with representative ones
    
    # Priority 5: Unique/outlier samples
    views["outliers"] = dataset.sort_by("uniqueness", reverse=True).take(500)
    
    # Priority 6: Class boundaries (mixed land cover)
    views["edge_cases"] = find_class_boundary_samples(dataset)
    
    # Print summary
    print("\n=== Review Priority Summary ===")
    for name, view in views.items():
        print(f"{name}: {len(view)} samples")
    
    return views


def find_class_boundary_samples(dataset: fo.Dataset) -> fo.DatasetView:
    """Find samples at class boundaries using embedding space analysis."""
    # Get samples with neighbors of different classes
    # This requires the similarity index to be computed
    
    boundary_ids = []
    
    for sample in tqdm(dataset.iter_samples(), desc="Finding boundaries"):
        # Find 5 nearest neighbors
        neighbors = dataset.sort_by_similarity(
            sample.id,
            brain_key="clip_sim",
            k=6  # +1 for self
        ).exclude([sample.id]).take(5)
        
        # Check if neighbors have different labels
        sample_label = sample.get("vlm_prediction_normalized")
        if sample_label:
            neighbor_labels = [s.get("vlm_prediction_normalized") for s in neighbors]
            unique_neighbor_labels = set(l for l in neighbor_labels if l)
            
            # If neighbors have different labels, this is a boundary sample
            if len(unique_neighbor_labels) > 1 or (
                len(unique_neighbor_labels) == 1 and sample_label not in unique_neighbor_labels
            ):
                boundary_ids.append(sample.id)
    
    return dataset.select(boundary_ids)
```

---

## Phase 5: Active Learning Selection

```python
# ============================================================
# PHASE 5: ACTIVE LEARNING SELECTION
# ============================================================

def select_for_annotation(
    dataset: fo.Dataset,
    n_samples: int = 500,
    strategy: str = "balanced",
) -> fo.DatasetView:
    """
    Select samples for human annotation using active learning strategies.
    
    Args:
        dataset: FiftyOne dataset
        n_samples: Number of samples to select
        strategy: Selection strategy
            - "uncertainty": Samples with low VLM confidence
            - "diversity": Maximize diversity using embeddings
            - "representative": Most representative samples
            - "balanced": Combination of strategies
            - "error_prone": Focus on likely errors
    
    Returns:
        View of selected samples
    """
    if strategy == "uncertainty":
        # Select most uncertain samples
        return dataset.match(
            F("vlm_confidence").contains_str("LOW")
        ).sort_by("uniqueness").take(n_samples)
    
    elif strategy == "diversity":
        # Select diverse samples across embedding space
        return select_diverse_samples(dataset, n_samples)
    
    elif strategy == "representative":
        # Select most representative samples per class
        return select_representative_per_class(dataset, n_samples)
    
    elif strategy == "error_prone":
        # Focus on disagreements and edge cases
        disagreements = dataset.match(F("labels_agree") == False)
        return disagreements.sort_by("representativeness", reverse=True).take(n_samples)
    
    elif strategy == "balanced":
        # Balanced approach: 40% representative, 30% uncertain, 30% diverse
        n_representative = int(n_samples * 0.4)
        n_uncertain = int(n_samples * 0.3)
        n_diverse = n_samples - n_representative - n_uncertain
        
        representative = select_representative_per_class(dataset, n_representative)
        uncertain = dataset.match(
            F("vlm_confidence").contains_str("LOW")
        ).take(n_uncertain)
        diverse = select_diverse_samples(
            dataset.exclude([s.id for s in representative] + [s.id for s in uncertain]),
            n_diverse
        )
        
        all_ids = (
            [s.id for s in representative] +
            [s.id for s in uncertain] +
            [s.id for s in diverse]
        )
        return dataset.select(all_ids)
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def select_diverse_samples(dataset: fo.Dataset, n_samples: int) -> fo.DatasetView:
    """Select diverse samples using farthest point sampling."""
    # Use representativeness (inverse gives diversity when sorted ascending)
    diverse = dataset.sort_by("representativeness").take(n_samples // 2)
    unique = dataset.sort_by("uniqueness", reverse=True).take(n_samples // 2)
    
    all_ids = list(set([s.id for s in diverse] + [s.id for s in unique]))
    return dataset.select(all_ids[:n_samples])


def select_representative_per_class(dataset: fo.Dataset, n_samples: int) -> fo.DatasetView:
    """Select representative samples for each class."""
    samples_per_class = max(1, n_samples // len(LAND_COVER_CLASSES))
    
    selected_ids = []
    for cls in LAND_COVER_CLASSES:
        class_view = dataset.match(
            F("vlm_prediction_normalized") == cls
        ).sort_by("representativeness", reverse=True)
        
        selected_ids.extend([s.id for s in class_view.take(samples_per_class)])
    
    return dataset.select(selected_ids[:n_samples])
```

---

## Phase 6: Geographic Analysis

```python
# ============================================================
# PHASE 6: GEOGRAPHIC ANALYSIS
# ============================================================

def analyze_by_region(dataset: fo.Dataset) -> pd.DataFrame:
    """
    Analyze label quality and disagreements by geographic region.
    """
    results = []
    
    # Get unique regions
    regions = dataset.distinct("kommune")
    
    for region in tqdm(regions, desc="Analyzing regions"):
        if region is None:
            continue
            
        region_view = dataset.match(F("kommune") == region)
        
        total = len(region_view)
        disagreements = len(region_view.match(F("labels_agree") == False))
        poor_quality = len(region_view.match(F("image_quality").contains_str("POOR")))
        
        # Class distribution
        class_counts = region_view.count_values("vlm_prediction_normalized")
        dominant_class = max(class_counts, key=class_counts.get) if class_counts else None
        
        results.append({
            "kommune": region,
            "total_samples": total,
            "disagreements": disagreements,
            "disagreement_rate": disagreements / total if total > 0 else 0,
            "poor_quality": poor_quality,
            "poor_quality_rate": poor_quality / total if total > 0 else 0,
            "dominant_class": dominant_class,
        })
    
    df = pd.DataFrame(results)
    df = df.sort_values("disagreement_rate", ascending=False)
    
    return df


def create_regional_review_tags(dataset: fo.Dataset, region_analysis: pd.DataFrame):
    """Tag samples in problematic regions for priority review."""
    
    # Find regions with high disagreement rates
    problem_regions = region_analysis[
        region_analysis["disagreement_rate"] > 0.3  # >30% disagreement
    ]["kommune"].tolist()
    
    for sample in tqdm(dataset.iter_samples(autosave=True), desc="Tagging"):
        if sample.kommune in problem_regions:
            sample.tags.append("problem_region")
```

---

## Phase 7: Export and Annotation Integration

```python
# ============================================================
# PHASE 7: EXPORT AND ANNOTATION INTEGRATION
# ============================================================

def export_for_annotation(
    view: fo.DatasetView,
    output_dir: str,
    format: str = "cvat",
):
    """
    Export selected samples for annotation in external tools.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if format == "cvat":
        view.export(
            export_dir=str(output_path),
            dataset_type=fo.types.CVATImageDataset,
            label_field="vlm_prediction_normalized",  # Pre-fill with VLM predictions
        )
    
    elif format == "labelstudio":
        view.export(
            export_dir=str(output_path),
            dataset_type=fo.types.LabelStudioDataset,
            label_field="vlm_prediction_normalized",
        )
    
    elif format == "coco":
        view.export(
            export_dir=str(output_path),
            dataset_type=fo.types.COCODetectionDataset,
            label_field="vlm_prediction_normalized",
        )
    
    # Also export metadata CSV for tracking
    metadata = []
    for sample in view:
        metadata.append({
            "filepath": sample.filepath,
            "existing_label": sample.existing_label.label if sample.existing_label else None,
            "vlm_prediction": sample.vlm_prediction_normalized,
            "vlm_confidence": sample.vlm_confidence,
            "labels_agree": sample.labels_agree,
            "kommune": sample.kommune,
            "uniqueness": sample.uniqueness,
        })
    
    pd.DataFrame(metadata).to_csv(output_path / "annotation_metadata.csv", index=False)
    print(f"Exported {len(view)} samples to {output_path}")


def import_annotations(
    dataset: fo.Dataset,
    annotations_path: str,
    label_field: str = "human_label",
):
    """Import human annotations back into dataset."""
    # Adjust based on your annotation format
    # This is a simplified example
    
    df = pd.read_csv(annotations_path)
    
    for _, row in tqdm(df.iterrows(), desc="Importing annotations"):
        filepath = row["filepath"]
        label = row["corrected_label"]
        
        try:
            sample = dataset[filepath]
            sample[label_field] = fo.Classification(label=label)
            sample["annotation_date"] = datetime.now().isoformat()
            sample["annotator"] = row.get("annotator", "unknown")
            sample.tags.append("human_reviewed")
            sample.save()
        except KeyError:
            print(f"Sample not found: {filepath}")
```

---

## Phase 8: Main Workflow Orchestration

```python
# ============================================================
# PHASE 8: MAIN WORKFLOW ORCHESTRATION
# ============================================================

def run_full_workflow(
    image_dir: str,
    existing_labels_path: Optional[str] = None,
    dataset_name: str = "norway_land_cover",
    vlm_checkpoint: str = "Qwen/Qwen2.5-VL-3B-Instruct",
):
    """
    Run the complete workflow.
    """
    print("=" * 60)
    print("NORWEGIAN LAND COVER MAPPING WORKFLOW")
    print("=" * 60)
    
    # Phase 1: Load data
    print("\n[Phase 1] Loading dataset...")
    dataset = load_land_cover_dataset(
        image_dir=image_dir,
        existing_labels_path=existing_labels_path,
        dataset_name=dataset_name,
    )
    
    # Phase 2: Compute embeddings
    print("\n[Phase 2] Computing embeddings...")
    compute_embeddings_and_visualize(dataset)
    
    # Phase 3: VLM classification
    print("\n[Phase 3] Running VLM classification...")
    vlm_model = setup_vlm_model(vlm_checkpoint)
    vlm_classify_land_cover(dataset, vlm_model)
    vlm_assess_quality(dataset, vlm_model)
    
    # Phase 4: Find disagreements
    print("\n[Phase 4] Analyzing disagreements...")
    disagreements = find_label_disagreements(dataset)
    priority_views = prioritize_for_review(dataset)
    
    # Phase 5: Select for annotation
    print("\n[Phase 5] Selecting samples for annotation...")
    annotation_batch = select_for_annotation(
        dataset,
        n_samples=500,
        strategy="balanced"
    )
    
    # Save views for easy access
    dataset.save_view("disagreements", disagreements)
    dataset.save_view("annotation_batch", annotation_batch)
    for name, view in priority_views.items():
        dataset.save_view(name, view)
    
    # Print summary
    print("\n" + "=" * 60)
    print("WORKFLOW COMPLETE - SUMMARY")
    print("=" * 60)
    print(f"Total samples: {len(dataset)}")
    print(f"Disagreements found: {len(disagreements)}")
    print(f"Selected for annotation: {len(annotation_batch)}")
    print("\nSaved views:")
    for view_name in dataset.list_saved_views():
        print(f"  - {view_name}")
    
    return dataset


def run_review_session(dataset: fo.Dataset):
    """
    Launch interactive review session.
    """
    # Create a workspace with useful panels
    session = fo.launch_app(dataset)
    
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║               REVIEW SESSION STARTED                        ║
    ╠══════════════════════════════════════════════════════════════╣
    ║                                                              ║
    ║  Useful views to load:                                       ║
    ║  • disagreements - VLM vs existing label conflicts          ║
    ║  • high_priority_errors - Likely labeling mistakes          ║
    ║  • ambiguous - Difficult to classify samples                ║
    ║  • outliers - Unusual samples                               ║
    ║  • annotation_batch - Selected for human annotation         ║
    ║                                                              ║
    ║  Tips:                                                       ║
    ║  • Use Embeddings panel to explore visually                 ║
    ║  • Color by 'vlm_prediction_normalized' or 'labels_agree'   ║
    ║  • Filter by 'kommune' for regional analysis                ║
    ║  • Sort by 'uniqueness' to find edge cases                  ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    return session
```

---

## Usage Example

```python
if __name__ == "__main__":
    # Run full workflow
    dataset = run_full_workflow(
        image_dir="/path/to/aerial/tiles",
        existing_labels_path="/path/to/existing_labels.csv",
        dataset_name="norway_land_cover_2024",
        vlm_checkpoint="Qwen/Qwen2.5-VL-3B-Instruct",
    )
    
    # Launch review session
    session = run_review_session(dataset)
    
    # Export batch for annotation
    annotation_view = dataset.load_saved_view("annotation_batch")
    export_for_annotation(
        annotation_view,
        output_dir="/path/to/annotation_export",
        format="cvat",
    )
```

---

## Key Recommendations

### 1. Start Small, Scale Up

```python
# Test on a small subset first
test_subset = dataset.take(100)
vlm_classify_land_cover(test_subset, model)

# Check results before scaling
for sample in test_subset.take(10):
    print(f"{sample.vlm_prediction_normalized} | {sample.existing_label.label}")
```

### 2. Use Geographic Stratification

```python
# Ensure annotation batches cover all regions
def stratified_selection(dataset, n_per_region=50):
    selected = []
    for kommune in dataset.distinct("kommune"):
        region = dataset.match(F("kommune") == kommune)
        selected.extend([s.id for s in region.take(n_per_region)])
    return dataset.select(selected)
```

### 3. Track Progress Over Iterations

```python
# Add iteration metadata
iteration = 1
for sample in annotation_batch.iter_samples(autosave=True):
    sample[f"iteration_{iteration}_selected"] = True
    sample.tags.append(f"iteration_{iteration}")
```

### 4. Consider Seasonal Effects

```python
# If you have acquisition dates
model.prompt = """Consider the season when classifying. 
Norwegian forests look very different in summer vs winter.
What is the dominant land cover? Reply with one word from the class list."""
```

### 5. Leverage Spatial Neighbors

```python
# Use geographic proximity for context
def get_spatial_neighbors(dataset, sample, radius_km=1):
    """Get nearby samples for context."""
    if sample.location:
        return dataset.geo_near(
            point=sample.location.point,
            max_distance=radius_km * 1000,  # meters
        )
    return None
```

---

## VLM Model Options

| Model | GPU RAM | Quality | Speed |
|-------|---------|---------|-------|
| Qwen2.5-VL-3B-Instruct-AWQ | ~4GB | Good | Fast |
| Qwen2.5-VL-3B-Instruct | ~8GB | Good | Fast |
| Qwen2.5-VL-7B-Instruct-AWQ | ~8GB | Better | Medium |
| Qwen2.5-VL-7B-Instruct | ~16GB | Better | Medium |
| Qwen2.5-VL-32B-Instruct | ~64GB | Best | Slow |

---

## Summary

This workflow enables:

1. **Automated pre-labeling** using VLMs for faster annotation
2. **Quality control** by finding disagreements with existing labels
3. **Intelligent sample selection** for cost-effective human annotation
4. **Geographic analysis** to identify problematic regions
5. **Iterative improvement** through active learning cycles

The key insight is that VLMs are not perfect, but they're excellent at:
- Finding obvious labeling errors
- Highlighting ambiguous samples that need human review
- Pre-filling labels to speed up human annotation
- Providing confidence estimates for prioritization
