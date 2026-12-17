# Viewing Multi-Modal Data in FiftyOne (RGB + Hillshade + DEM)

FiftyOne has **Grouped Datasets** specifically for viewing multiple related images (RGB, hillshade, DEM, NDVI, etc.) side by side.

---

## Option 1: Grouped Dataset (Best for Multi-Modal Data)

```python
import fiftyone as fo

# Create a grouped dataset
dataset = fo.Dataset("norway_multimodal", persistent=True)
dataset.add_group_field("group", default="rgb")

# Add samples as groups
for tile_id in tile_ids:
    group = fo.Group()
    
    # RGB image
    rgb_sample = fo.Sample(
        filepath=f"/path/to/rgb/{tile_id}.tif",
        group=group.element("rgb"),
    )
    
    # Hillshade
    hillshade_sample = fo.Sample(
        filepath=f"/path/to/hillshade/{tile_id}.tif",
        group=group.element("hillshade"),
    )
    
    # DEM (optional)
    dem_sample = fo.Sample(
        filepath=f"/path/to/dem/{tile_id}.tif",
        group=group.element("dem"),
    )
    
    # Add all to dataset
    dataset.add_samples([rgb_sample, hillshade_sample, dem_sample])

# Launch app - you can toggle between slices or view side-by-side
session = fo.launch_app(dataset)
```

### Viewing Grouped Data in the App

In the FiftyOne App:
1. Click the **group icon** in the top bar
2. Select **"Grid"** layout to see RGB and hillshade side-by-side
3. Or use **"Carousel"** to flip between them

```python
# Programmatically set the view
session.view = dataset.select_group_slices(["rgb", "hillshade"])
```

---

## Option 2: Complete Workflow with Your Data

```python
import fiftyone as fo
from pathlib import Path
from tqdm import tqdm

def create_multimodal_dataset(
    rgb_dir: str,
    hillshade_dir: str,
    dem_dir: str = None,
    dataset_name: str = "norway_multimodal",
) -> fo.Dataset:
    """
    Create a grouped dataset with RGB, hillshade, and optionally DEM.
    
    Assumes matching filenames across directories.
    """
    if fo.dataset_exists(dataset_name):
        return fo.load_dataset(dataset_name)
    
    dataset = fo.Dataset(dataset_name, persistent=True)
    dataset.add_group_field("group", default="rgb")
    
    # Find all RGB tiles
    rgb_path = Path(rgb_dir)
    rgb_files = list(rgb_path.glob("*.tif")) + list(rgb_path.glob("*.png"))
    
    samples = []
    for rgb_file in tqdm(rgb_files, desc="Creating groups"):
        tile_id = rgb_file.stem
        group = fo.Group()
        
        # RGB
        samples.append(fo.Sample(
            filepath=str(rgb_file),
            group=group.element("rgb"),
            tile_id=tile_id,
        ))
        
        # Hillshade
        hillshade_file = Path(hillshade_dir) / f"{tile_id}.tif"
        if hillshade_file.exists():
            samples.append(fo.Sample(
                filepath=str(hillshade_file),
                group=group.element("hillshade"),
                tile_id=tile_id,
            ))
        
        # DEM (optional)
        if dem_dir:
            dem_file = Path(dem_dir) / f"{tile_id}.tif"
            if dem_file.exists():
                samples.append(fo.Sample(
                    filepath=str(dem_file),
                    group=group.element("dem"),
                    tile_id=tile_id,
                ))
    
    dataset.add_samples(samples)
    print(f"Created dataset with {len(dataset)} samples in {dataset.group_media_types}")
    
    return dataset


# Usage
dataset = create_multimodal_dataset(
    rgb_dir="/data/aerial/rgb",
    hillshade_dir="/data/aerial/hillshade",
    dem_dir="/data/aerial/dem",
)

session = fo.launch_app(dataset)
```

---

## Option 3: Add Hillshade to Existing Dataset

If you already have an RGB dataset and want to add hillshade:

```python
import fiftyone as fo
from pathlib import Path

# Load existing dataset
dataset = fo.load_dataset("norway_land_cover")

# Convert to grouped dataset
dataset.add_group_field("group", default="rgb")

# Create groups from existing samples
hillshade_dir = Path("/data/hillshade")

for sample in tqdm(dataset.iter_samples(autosave=True)):
    # Create group for this sample
    group = fo.Group()
    
    # Assign existing sample to "rgb" slice
    sample.group = group.element("rgb")
    sample.save()
    
    # Find matching hillshade
    tile_id = Path(sample.filepath).stem
    hillshade_path = hillshade_dir / f"{tile_id}.tif"
    
    if hillshade_path.exists():
        hillshade_sample = fo.Sample(
            filepath=str(hillshade_path),
            group=group.element("hillshade"),
            tile_id=tile_id,
        )
        dataset.add_sample(hillshade_sample)
```

---

## Option 4: Store as Auxiliary Field (Simpler, Less Flexible)

If you just want to reference the hillshade without full grouped viewing:

```python
# Add hillshade path as a field
for sample in dataset.iter_samples(autosave=True):
    tile_id = Path(sample.filepath).stem
    sample["hillshade_path"] = f"/data/hillshade/{tile_id}.tif"
    sample["dem_path"] = f"/data/dem/{tile_id}.tif"
```

---

## Option 5: Dynamic Overlay in the App (Using Heatmap)

For DEM/hillshade as an overlay on RGB:

```python
import numpy as np
import rasterio
from PIL import Image

# Store hillshade as a heatmap overlay
for sample in dataset.iter_samples(autosave=True):
    tile_id = Path(sample.filepath).stem
    hillshade_path = f"/data/hillshade/{tile_id}.tif"
    
    with rasterio.open(hillshade_path) as src:
        hillshade = src.read(1)
    
    # Normalize to 0-1
    hillshade_norm = (hillshade - hillshade.min()) / (hillshade.max() - hillshade.min())
    
    # Store as heatmap
    sample["hillshade"] = fo.Heatmap(map=hillshade_norm)
```

---

## VLM Integration with Grouped Data

When running VLM on grouped data, you typically want to process the RGB slice:

```python
import fiftyone.zoo as foz

model = foz.load_zoo_model("Qwen/Qwen2.5-VL-3B-Instruct")
model.operation = "vqa"
model.prompt = "Classify the land cover type."

# Select only RGB slice for VLM processing
rgb_view = dataset.select_group_slices("rgb")
rgb_view.apply_model(model, label_field="land_cover")

# Labels are automatically associated with the group
# So you can view them on any slice
```

---

## Viewing in App - Side by Side

```python
# Launch with specific layout
session = fo.launch_app(dataset)

# In the App UI:
# 1. Click the group icon (looks like stacked squares)
# 2. Select "Grid" mode
# 3. Choose which slices to display: rgb, hillshade, dem

# Or programmatically:
session.view = dataset.select_group_slices(["rgb", "hillshade"])
```

---

## Quick Example

```python
import fiftyone as fo
from pathlib import Path

# Create grouped dataset
dataset = fo.Dataset("test_multimodal")
dataset.add_group_field("group", default="rgb")

# Add one group as example
group = fo.Group()

dataset.add_samples([
    fo.Sample(filepath="/data/tile_001_rgb.tif", group=group.element("rgb")),
    fo.Sample(filepath="/data/tile_001_hillshade.tif", group=group.element("hillshade")),
    fo.Sample(filepath="/data/tile_001_dem.tif", group=group.element("dem")),
])

# View in app
session = fo.launch_app(dataset)

# In the app, use the group selector to view side-by-side
```

---

## Adding More Layers

You can add any number of related layers:

```python
import fiftyone as fo
from pathlib import Path
from tqdm import tqdm

def create_full_multimodal_dataset(
    base_dir: str,
    dataset_name: str = "norway_full_multimodal",
) -> fo.Dataset:
    """
    Create a grouped dataset with all available layers.
    
    Expected directory structure:
        base_dir/
            rgb/
            hillshade/
            dem/
            ndvi/
            slope/
            aspect/
    """
    if fo.dataset_exists(dataset_name):
        return fo.load_dataset(dataset_name)
    
    dataset = fo.Dataset(dataset_name, persistent=True)
    dataset.add_group_field("group", default="rgb")
    
    # Define available layers
    layers = ["rgb", "hillshade", "dem", "ndvi", "slope", "aspect"]
    
    # Find all RGB tiles (use as reference)
    rgb_path = Path(base_dir) / "rgb"
    rgb_files = list(rgb_path.glob("*.tif"))
    
    samples = []
    for rgb_file in tqdm(rgb_files, desc="Creating groups"):
        tile_id = rgb_file.stem
        group = fo.Group()
        
        for layer in layers:
            layer_file = Path(base_dir) / layer / f"{tile_id}.tif"
            if layer_file.exists():
                samples.append(fo.Sample(
                    filepath=str(layer_file),
                    group=group.element(layer),
                    tile_id=tile_id,
                    layer_type=layer,
                ))
    
    dataset.add_samples(samples)
    
    print(f"Created dataset with {len(dataset)} samples")
    print(f"Available slices: {dataset.group_slices}")
    
    return dataset


# Usage
dataset = create_full_multimodal_dataset("/data/aerial")

# View specific combinations
session = fo.launch_app(dataset)
session.view = dataset.select_group_slices(["rgb", "hillshade", "ndvi"])
```

---

## Summary

| Approach | Use Case | Flexibility |
|----------|----------|-------------|
| **Grouped Dataset** | Multiple related images | High - side-by-side viewing |
| **Auxiliary Fields** | Just store paths | Low - no visual integration |
| **Heatmap Overlay** | Overlay on RGB | Medium - single image view |

The **Grouped Dataset** approach is the recommended way for viewing RGB with hillshade, DEM, and other layers side-by-side during review sessions.
