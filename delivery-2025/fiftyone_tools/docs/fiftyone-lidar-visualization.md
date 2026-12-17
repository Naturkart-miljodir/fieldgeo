# Viewing Tree Cross-Sections with LiDAR Point Clouds in FiftyOne

This guide shows how to combine 2D tree cross-section images with 3D LiDAR point clouds (.las/.laz) in FiftyOne using Grouped Datasets.

---

## Overview

FiftyOne supports 3D point clouds through:
- **PCD format** (.pcd) - Point Cloud Data format
- **FO3D scenes** (.fo3d) - FiftyOne's 3D scene format that can contain point clouds, meshes, and 3D annotations

**Important:** FiftyOne does not directly support .las/.laz files. You need to convert them to .pcd format first.

---

## Requirements

```bash
pip install fiftyone laspy[laszip] open3d numpy
```

---

## Step 1: Convert LAS/LAZ to PCD

```python
import laspy
import numpy as np
import open3d as o3d
from pathlib import Path
from tqdm import tqdm
from typing import Optional, Tuple


def las_to_pcd(
    las_path: str,
    pcd_path: str,
    include_colors: bool = True,
    include_intensity: bool = True,
    subsample: Optional[int] = None,
) -> str:
    """
    Convert a LAS/LAZ file to PCD format for FiftyOne visualization.
    
    Args:
        las_path: Path to input .las or .laz file
        pcd_path: Path for output .pcd file
        include_colors: Whether to include RGB colors if available
        include_intensity: Whether to use intensity for coloring if no RGB
        subsample: Optional number of points to subsample to (for large clouds)
    
    Returns:
        Path to the created PCD file
    """
    # Read LAS/LAZ file
    las = laspy.read(las_path)
    
    # Extract XYZ coordinates
    points = np.vstack([
        las.x - las.x.min(),  # Center the point cloud
        las.y - las.y.min(),
        las.z - las.z.min()
    ]).T
    
    # Subsample if requested
    if subsample and len(points) > subsample:
        indices = np.random.choice(len(points), subsample, replace=False)
        points = points[indices]
    
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # Add colors if available
    if include_colors and hasattr(las, 'red') and hasattr(las, 'green') and hasattr(las, 'blue'):
        # LAS colors are typically 16-bit, normalize to 0-1
        colors = np.vstack([
            las.red / 65535.0,
            las.green / 65535.0,
            las.blue / 65535.0
        ]).T
        if subsample and len(colors) > subsample:
            colors = colors[indices]
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    elif include_intensity and hasattr(las, 'intensity'):
        # Use intensity as grayscale color
        intensity = las.intensity / las.intensity.max()
        if subsample:
            intensity = intensity[indices]
        colors = np.column_stack([intensity, intensity, intensity])
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Save as PCD
    o3d.io.write_point_cloud(pcd_path, pcd)
    
    return pcd_path


def batch_convert_las_to_pcd(
    input_dir: str,
    output_dir: str,
    subsample: Optional[int] = 100000,
) -> dict:
    """
    Convert all LAS/LAZ files in a directory to PCD format.
    
    Args:
        input_dir: Directory containing .las/.laz files
        output_dir: Directory for output .pcd files
        subsample: Max points per cloud (None for no limit)
    
    Returns:
        Dictionary mapping input paths to output paths
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all LAS/LAZ files
    las_files = list(input_path.glob("*.las")) + list(input_path.glob("*.laz"))
    
    conversions = {}
    for las_file in tqdm(las_files, desc="Converting LAS to PCD"):
        pcd_file = output_path / f"{las_file.stem}.pcd"
        las_to_pcd(str(las_file), str(pcd_file), subsample=subsample)
        conversions[str(las_file)] = str(pcd_file)
    
    return conversions


# Example usage
las_to_pcd(
    las_path="/data/lidar/tree_001.laz",
    pcd_path="/data/pcd/tree_001.pcd",
    subsample=50000  # Keep 50k points for faster visualization
)
```

---

## Step 2: Create FO3D Scene Files

FiftyOne uses `.fo3d` files to represent 3D scenes. These can contain point clouds, meshes, and other 3D objects.

```python
import fiftyone as fo
from fiftyone.core.threed import Scene, PointCloud, PointCloudMaterial


def create_fo3d_scene(
    pcd_path: str,
    fo3d_path: str,
    point_size: float = 0.02,
) -> str:
    """
    Create a FiftyOne 3D scene file from a PCD file.
    
    Args:
        pcd_path: Path to .pcd file
        fo3d_path: Path for output .fo3d file
        point_size: Size of points in the visualization
    
    Returns:
        Path to the created .fo3d file
    """
    # Create a scene
    scene = fo.Scene()
    
    # Create point cloud material (optional customization)
    material = fo.PointCloudMaterial(point_size=point_size)
    
    # Add point cloud to scene
    point_cloud = fo.PointCloud(
        name="tree_pointcloud",
        pcd_path=pcd_path,
        material=material,
        center_geometry=True,  # Center the point cloud in the scene
    )
    scene.add(point_cloud)
    
    # Write the scene
    scene.write(fo3d_path)
    
    return fo3d_path


def batch_create_fo3d(pcd_dir: str, fo3d_dir: str) -> dict:
    """Create FO3D scenes for all PCD files in a directory."""
    pcd_path = Path(pcd_dir)
    fo3d_path = Path(fo3d_dir)
    fo3d_path.mkdir(parents=True, exist_ok=True)
    
    conversions = {}
    for pcd_file in tqdm(pcd_path.glob("*.pcd"), desc="Creating FO3D scenes"):
        fo3d_file = fo3d_path / f"{pcd_file.stem}.fo3d"
        create_fo3d_scene(str(pcd_file), str(fo3d_file))
        conversions[str(pcd_file)] = str(fo3d_file)
    
    return conversions
```

---

## Step 3: Create Grouped Dataset with Cross-Sections and Point Clouds

```python
import fiftyone as fo
from pathlib import Path
from tqdm import tqdm


def create_tree_dataset(
    cross_section_dir: str,
    pcd_dir: str,
    dataset_name: str = "tree_analysis",
) -> fo.Dataset:
    """
    Create a grouped dataset with tree cross-section images and LiDAR point clouds.
    
    Expected directory structure:
        cross_section_dir/
            tree_001_top.png
            tree_001_middle.png
            tree_001_bottom.png
            tree_002_top.png
            ...
        pcd_dir/
            tree_001.pcd  (or .fo3d)
            tree_002.pcd
            ...
    
    Args:
        cross_section_dir: Directory with cross-section images
        pcd_dir: Directory with PCD or FO3D files
        dataset_name: Name for the FiftyOne dataset
    
    Returns:
        FiftyOne grouped dataset
    """
    if fo.dataset_exists(dataset_name):
        return fo.load_dataset(dataset_name)
    
    dataset = fo.Dataset(dataset_name, persistent=True)
    dataset.add_group_field("group", default="cross_section_top")
    
    # Find all unique tree IDs
    cross_path = Path(cross_section_dir)
    pcd_path = Path(pcd_dir)
    
    # Get tree IDs from cross-section files
    tree_ids = set()
    for f in cross_path.glob("*.png"):
        # Extract tree ID (e.g., "tree_001" from "tree_001_top.png")
        parts = f.stem.rsplit("_", 1)
        if len(parts) >= 1:
            tree_ids.add(parts[0])
    
    samples = []
    for tree_id in tqdm(sorted(tree_ids), desc="Creating groups"):
        group = fo.Group()
        
        # Add cross-section images
        cross_sections = {
            "top": cross_path / f"{tree_id}_top.png",
            "middle": cross_path / f"{tree_id}_middle.png",
            "bottom": cross_path / f"{tree_id}_bottom.png",
        }
        
        for section_name, section_path in cross_sections.items():
            if section_path.exists():
                sample = fo.Sample(
                    filepath=str(section_path),
                    group=group.element(f"cross_section_{section_name}"),
                    tree_id=tree_id,
                    section_type=section_name,
                )
                samples.append(sample)
        
        # Add 3D point cloud
        # Try .fo3d first, then .pcd
        fo3d_file = pcd_path / f"{tree_id}.fo3d"
        pcd_file = pcd_path / f"{tree_id}.pcd"
        
        if fo3d_file.exists():
            sample = fo.Sample(
                filepath=str(fo3d_file),
                group=group.element("pointcloud"),
                tree_id=tree_id,
            )
            samples.append(sample)
        elif pcd_file.exists():
            # Create fo3d on the fly
            fo3d_file = pcd_path / f"{tree_id}.fo3d"
            create_fo3d_scene(str(pcd_file), str(fo3d_file))
            sample = fo.Sample(
                filepath=str(fo3d_file),
                group=group.element("pointcloud"),
                tree_id=tree_id,
            )
            samples.append(sample)
    
    dataset.add_samples(samples)
    
    print(f"Created dataset with {len(dataset)} samples")
    print(f"Group slices: {dataset.group_slices}")
    
    return dataset


# Usage
dataset = create_tree_dataset(
    cross_section_dir="/data/trees/cross_sections",
    pcd_dir="/data/trees/pointclouds",
    dataset_name="norway_tree_analysis"
)

session = fo.launch_app(dataset)
```

---

## Step 4: Alternative - Direct PCD Samples (Simpler)

If you just want to view point clouds without wrapping them in .fo3d scenes:

```python
import fiftyone as fo
import fiftyone.utils.utils3d as fou3d
from pathlib import Path


def create_simple_tree_dataset(
    cross_section_dir: str,
    pcd_dir: str,
    dataset_name: str = "tree_analysis_simple",
) -> fo.Dataset:
    """
    Create a grouped dataset using PCD files directly.
    FiftyOne will auto-convert to fo3d internally.
    """
    if fo.dataset_exists(dataset_name):
        return fo.load_dataset(dataset_name)
    
    dataset = fo.Dataset(dataset_name, persistent=True)
    dataset.add_group_field("group", default="cross_section")
    
    cross_path = Path(cross_section_dir)
    pcd_path = Path(pcd_dir)
    
    samples = []
    for pcd_file in tqdm(pcd_path.glob("*.pcd"), desc="Creating groups"):
        tree_id = pcd_file.stem
        group = fo.Group()
        
        # Add cross-section image
        cross_file = cross_path / f"{tree_id}.png"
        if cross_file.exists():
            samples.append(fo.Sample(
                filepath=str(cross_file),
                group=group.element("cross_section"),
                tree_id=tree_id,
            ))
        
        # Add point cloud (as PCD)
        samples.append(fo.Sample(
            filepath=str(pcd_file),
            group=group.element("pointcloud"),
            tree_id=tree_id,
        ))
    
    dataset.add_samples(samples)
    
    # Convert PCD samples to 3D (creates .fo3d files)
    fou3d.pcd_to_3d(dataset, slices=["pointcloud"])
    
    return dataset
```

---

## Step 5: Complete Workflow - LAS to FiftyOne

```python
import fiftyone as fo
import fiftyone.utils.utils3d as fou3d
import laspy
import numpy as np
import open3d as o3d
from pathlib import Path
from tqdm import tqdm


class TreeLiDARDataset:
    """
    Complete workflow for creating a FiftyOne dataset from tree LiDAR data.
    """
    
    def __init__(
        self,
        las_dir: str,
        cross_section_dir: str,
        output_dir: str,
        dataset_name: str = "tree_lidar_analysis",
    ):
        self.las_dir = Path(las_dir)
        self.cross_section_dir = Path(cross_section_dir)
        self.output_dir = Path(output_dir)
        self.pcd_dir = self.output_dir / "pcd"
        self.fo3d_dir = self.output_dir / "fo3d"
        self.dataset_name = dataset_name
        
        # Create output directories
        self.pcd_dir.mkdir(parents=True, exist_ok=True)
        self.fo3d_dir.mkdir(parents=True, exist_ok=True)
    
    def convert_las_files(self, max_points: int = 100000):
        """Convert all LAS/LAZ files to PCD format."""
        las_files = list(self.las_dir.glob("*.las")) + list(self.las_dir.glob("*.laz"))
        
        for las_file in tqdm(las_files, desc="Converting LAS → PCD"):
            pcd_file = self.pcd_dir / f"{las_file.stem}.pcd"
            
            if pcd_file.exists():
                continue
            
            # Read LAS
            las = laspy.read(str(las_file))
            
            # Extract points
            points = np.vstack([
                las.x - las.x.min(),
                las.y - las.y.min(),
                las.z - las.z.min()
            ]).T
            
            # Subsample if needed
            if len(points) > max_points:
                idx = np.random.choice(len(points), max_points, replace=False)
                points = points[idx]
            
            # Create Open3D point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            
            # Add colors from intensity or RGB
            if hasattr(las, 'red'):
                colors = np.vstack([
                    las.red / 65535.0,
                    las.green / 65535.0,
                    las.blue / 65535.0
                ]).T
                if len(colors) > max_points:
                    colors = colors[idx]
                pcd.colors = o3d.utility.Vector3dVector(colors)
            elif hasattr(las, 'intensity'):
                intensity = las.intensity / las.intensity.max()
                if len(intensity) > max_points:
                    intensity = intensity[idx]
                colors = np.column_stack([intensity] * 3)
                pcd.colors = o3d.utility.Vector3dVector(colors)
            
            # Save PCD
            o3d.io.write_point_cloud(str(pcd_file), pcd)
    
    def create_fo3d_scenes(self, point_size: float = 0.02):
        """Create FO3D scene files from PCD files."""
        for pcd_file in tqdm(self.pcd_dir.glob("*.pcd"), desc="Creating FO3D scenes"):
            fo3d_file = self.fo3d_dir / f"{pcd_file.stem}.fo3d"
            
            if fo3d_file.exists():
                continue
            
            scene = fo.Scene()
            material = fo.PointCloudMaterial(point_size=point_size)
            point_cloud = fo.PointCloud(
                name="tree",
                pcd_path=str(pcd_file),
                material=material,
                center_geometry=True,
            )
            scene.add(point_cloud)
            scene.write(str(fo3d_file))
    
    def create_dataset(self) -> fo.Dataset:
        """Create the FiftyOne grouped dataset."""
        if fo.dataset_exists(self.dataset_name):
            return fo.load_dataset(self.dataset_name)
        
        dataset = fo.Dataset(self.dataset_name, persistent=True)
        dataset.add_group_field("group", default="cross_section_side")
        
        # Find all tree IDs from FO3D files
        fo3d_files = list(self.fo3d_dir.glob("*.fo3d"))
        
        samples = []
        for fo3d_file in tqdm(fo3d_files, desc="Building dataset"):
            tree_id = fo3d_file.stem
            group = fo.Group()
            
            # Add cross-section images (multiple views)
            for view in ["top", "side", "front"]:
                cross_file = self.cross_section_dir / f"{tree_id}_{view}.png"
                if cross_file.exists():
                    samples.append(fo.Sample(
                        filepath=str(cross_file),
                        group=group.element(f"cross_section_{view}"),
                        tree_id=tree_id,
                        view_type=view,
                    ))
            
            # Also check for single cross-section
            single_cross = self.cross_section_dir / f"{tree_id}.png"
            if single_cross.exists():
                samples.append(fo.Sample(
                    filepath=str(single_cross),
                    group=group.element("cross_section"),
                    tree_id=tree_id,
                ))
            
            # Add 3D point cloud
            samples.append(fo.Sample(
                filepath=str(fo3d_file),
                group=group.element("pointcloud_3d"),
                tree_id=tree_id,
            ))
        
        dataset.add_samples(samples)
        return dataset
    
    def run(self, max_points: int = 100000) -> fo.Dataset:
        """Run the complete workflow."""
        print("Step 1: Converting LAS/LAZ to PCD...")
        self.convert_las_files(max_points=max_points)
        
        print("\nStep 2: Creating FO3D scenes...")
        self.create_fo3d_scenes()
        
        print("\nStep 3: Creating FiftyOne dataset...")
        dataset = self.create_dataset()
        
        print(f"\n✓ Dataset created: {self.dataset_name}")
        print(f"  Samples: {len(dataset)}")
        print(f"  Slices: {dataset.group_slices}")
        
        return dataset


# Usage
workflow = TreeLiDARDataset(
    las_dir="/data/trees/las",
    cross_section_dir="/data/trees/cross_sections",
    output_dir="/data/trees/fiftyone_output",
    dataset_name="norway_tree_lidar"
)

dataset = workflow.run(max_points=50000)
session = fo.launch_app(dataset)
```

---

## Step 6: Viewing in the FiftyOne App

Once you have the dataset, in the FiftyOne App:

1. **Click the group icon** in the top toolbar
2. **Select "Grid" layout** to see cross-sections and point cloud side-by-side
3. **Click on the 3D sample** to open the 3D visualizer

### Programmatic View Control

```python
# View only cross-sections
session.view = dataset.select_group_slices(["cross_section_top", "cross_section_side"])

# View cross-section alongside point cloud
session.view = dataset.select_group_slices(["cross_section_side", "pointcloud_3d"])

# Filter by tree ID
from fiftyone import ViewField as F
session.view = dataset.match(F("tree_id") == "tree_001")
```

---

## Step 7: Adding 3D Annotations (Optional)

You can add 3D bounding boxes or polylines to your point cloud samples:

```python
import fiftyone as fo

# Add 3D detection (e.g., tree crown bounding box)
detection_3d = fo.Detection(
    label="crown",
    dimensions=[2.5, 2.5, 3.0],  # width, height, depth
    location=[0, 0, 5],          # center x, y, z
    rotation=[0, 0, 0],          # rotation in radians
)

# Add to sample
sample = dataset.match(F("tree_id") == "tree_001").first()
sample["crown_detection"] = fo.Detections(detections=[detection_3d])
sample.save()
```

---

## Step 8: Color Point Cloud by Classification

If you have tree classification data:

```python
def color_pointcloud_by_class(
    pcd_path: str,
    output_path: str,
    classification: np.ndarray,
    class_colors: dict,
):
    """
    Color a point cloud by classification labels.
    
    Args:
        pcd_path: Input PCD file
        output_path: Output PCD file with colors
        classification: Array of class labels per point
        class_colors: Dict mapping class labels to RGB tuples (0-1)
    """
    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points)
    
    # Create color array
    colors = np.zeros((len(points), 3))
    for label, color in class_colors.items():
        mask = classification == label
        colors[mask] = color
    
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(output_path, pcd)


# Example: Color by vegetation type
class_colors = {
    0: [0.2, 0.8, 0.2],   # Foliage - green
    1: [0.6, 0.4, 0.2],   # Branch - brown
    2: [0.5, 0.5, 0.5],   # Trunk - gray
}

color_pointcloud_by_class(
    pcd_path="/data/pcd/tree_001.pcd",
    output_path="/data/pcd/tree_001_classified.pcd",
    classification=point_labels,
    class_colors=class_colors,
)
```

---

## Summary

| Step | Description | Tools |
|------|-------------|-------|
| 1 | Convert LAS/LAZ → PCD | laspy, open3d |
| 2 | Create FO3D scenes | fo.Scene, fo.PointCloud |
| 3 | Create grouped dataset | fo.Group, fo.Sample |
| 4 | View in App | Grid layout, 3D visualizer |

### Key Points

- **FiftyOne uses PCD format** for point clouds, not LAS/LAZ directly
- **FO3D files** wrap point clouds with scene metadata (camera, materials)
- **Grouped datasets** link 2D images with 3D point clouds
- **Subsample large point clouds** for better visualization performance
- Colors can come from **RGB, intensity, or classification labels**

### File Format Support

| Format | Support | Notes |
|--------|---------|-------|
| .pcd | ✓ Native | Point Cloud Data format |
| .ply | ✓ Native | Can be converted via Open3D |
| .las/.laz | ✗ Convert | Use laspy + open3d to convert to PCD |
| .fo3d | ✓ Native | FiftyOne 3D scene format |
| .obj/.gltf/.stl | ✓ Meshes | For 3D mesh visualization |
