# FiftyOne Geolocation and Map Visualization

FiftyOne has a built-in **Map panel** that displays samples with geolocation data on an interactive map. This guide covers how to add geolocation to your samples and use spatial queries.

---

## Quick Example

```python
import fiftyone as fo

# Create dataset
dataset = fo.Dataset("geo_example")

# Add sample with location
sample = fo.Sample(filepath="/path/to/image.jpg")
sample["location"] = fo.GeoLocation(
    point=[10.75, 59.91]  # [longitude, latitude] - Oslo, Norway
)
dataset.add_sample(sample)

# Launch app - Map tab will appear automatically
session = fo.launch_app(dataset)
```

**Important:** Coordinates are always `[longitude, latitude]` (GeoJSON order), not `[lat, lon]`!

---

## Complete Workflow for Aerial/Satellite Imagery

```python
import fiftyone as fo
from fiftyone import ViewField as F
import pandas as pd
from pathlib import Path
from tqdm import tqdm


def create_geolocated_dataset(
    image_dir: str,
    coordinates_csv: str,
    dataset_name: str = "norway_aerial_geo",
) -> fo.Dataset:
    """
    Create a dataset with geolocation from a CSV file.
    
    CSV format:
        filepath,longitude,latitude
        tile_001.tif,10.75,59.91
        tile_002.tif,10.76,59.92
    """
    if fo.dataset_exists(dataset_name):
        return fo.load_dataset(dataset_name)
    
    # Load coordinates
    df = pd.read_csv(coordinates_csv)
    
    # Create dataset
    dataset = fo.Dataset(dataset_name, persistent=True)
    
    samples = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Adding samples"):
        filepath = Path(image_dir) / row["filepath"]
        
        if not filepath.exists():
            continue
        
        sample = fo.Sample(filepath=str(filepath))
        
        # Add geolocation (IMPORTANT: order is [longitude, latitude])
        sample["location"] = fo.GeoLocation(
            point=[row["longitude"], row["latitude"]]
        )
        
        # Add optional metadata
        if "kommune" in row:
            sample["kommune"] = row["kommune"]
        if "fylke" in row:
            sample["fylke"] = row["fylke"]
        
        samples.append(sample)
    
    dataset.add_samples(samples)
    return dataset


# Usage
dataset = create_geolocated_dataset(
    image_dir="/data/aerial",
    coordinates_csv="/data/coordinates.csv",
)

session = fo.launch_app(dataset)
```

---

## Extract Coordinates from GeoTIFF

```python
import fiftyone as fo
import rasterio
from pathlib import Path
from tqdm import tqdm


def add_geolocation_from_geotiff(dataset: fo.Dataset):
    """
    Extract geolocation from GeoTIFF files and add to samples.
    """
    for sample in tqdm(dataset.iter_samples(autosave=True), total=len(dataset)):
        try:
            with rasterio.open(sample.filepath) as src:
                # Get the bounds
                bounds = src.bounds
                
                # Calculate center point
                center_lon = (bounds.left + bounds.right) / 2
                center_lat = (bounds.top + bounds.bottom) / 2
                
                # Add as GeoLocation point
                sample["location"] = fo.GeoLocation(
                    point=[center_lon, center_lat]
                )
                
                # Optionally store the full bounding box as polygon
                sample["bounds"] = fo.GeoLocation(
                    polygon=[[
                        [bounds.left, bounds.bottom],   # SW
                        [bounds.right, bounds.bottom],  # SE
                        [bounds.right, bounds.top],     # NE
                        [bounds.left, bounds.top],      # NW
                        [bounds.left, bounds.bottom],   # Close polygon
                    ]]
                )
                
                # Store CRS info
                sample["crs"] = str(src.crs)
                
        except Exception as e:
            print(f"Error processing {sample.filepath}: {e}")


# Usage
dataset = fo.load_dataset("norway_aerial")
add_geolocation_from_geotiff(dataset)
session = fo.launch_app(dataset)
```

---

## GeoLocation Field Types

FiftyOne supports three geometry types:

### Point (Single Location)

```python
sample["location"] = fo.GeoLocation(
    point=[10.75, 59.91]  # [longitude, latitude]
)
```

### Polygon (Area Boundary)

```python
sample["boundary"] = fo.GeoLocation(
    polygon=[[
        [10.70, 59.90],  # SW corner
        [10.80, 59.90],  # SE corner
        [10.80, 59.95],  # NE corner
        [10.70, 59.95],  # NW corner
        [10.70, 59.90],  # Close the polygon (same as first point)
    ]]
)
```

### LineString (Path/Route)

```python
sample["path"] = fo.GeoLocation(
    line=[[10.70, 59.90], [10.75, 59.92], [10.80, 59.91]]
)
```

---

## Spatial Queries

FiftyOne provides powerful spatial query methods:

### Find Samples Near a Point

```python
import fiftyone as fo
from fiftyone import ViewField as F

dataset = fo.load_dataset("norway_aerial_geo")

# Find samples near Oslo (within radius)
oslo_center = [10.75, 59.91]  # [lon, lat]

nearby = dataset.geo_near(
    point=oslo_center,
    max_distance=5000,  # meters
    location_field="location",
)
print(f"Found {len(nearby)} samples within 5km of Oslo center")
```

### Find Samples Within a Polygon

```python
# Define bounding box for Norway
norway_bbox = [
    [4.0, 57.0],   # SW
    [32.0, 57.0],  # SE
    [32.0, 72.0],  # NE
    [4.0, 72.0],   # NW
    [4.0, 57.0],   # Close polygon
]

within_norway = dataset.geo_within(
    boundary=norway_bbox,
    location_field="location",
)
```

### Combine Spatial with Other Filters

```python
# Find forest samples near Oslo
forest_near_oslo = dataset.geo_near(
    point=oslo_center,
    max_distance=10000,  # 10km
).match(F("land_cover") == "forest")

# Find poor quality samples in a specific region
problem_area = dataset.geo_within(
    boundary=some_polygon,
).match(F("image_quality") == "POOR")
```

---

## Import from GeoJSON

```python
import fiftyone as fo
import json
from pathlib import Path


def import_from_geojson(
    geojson_path: str,
    image_dir: str,
    dataset_name: str,
) -> fo.Dataset:
    """
    Import dataset from GeoJSON file.
    
    Expected GeoJSON format:
    {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [10.75, 59.91]
                },
                "properties": {
                    "filename": "tile_001.tif",
                    "land_cover": "forest"
                }
            }
        ]
    }
    """
    with open(geojson_path) as f:
        geojson = json.load(f)
    
    dataset = fo.Dataset(dataset_name, persistent=True)
    
    samples = []
    for feature in geojson["features"]:
        props = feature["properties"]
        geom = feature["geometry"]
        
        filepath = Path(image_dir) / props["filename"]
        if not filepath.exists():
            continue
        
        sample = fo.Sample(filepath=str(filepath))
        
        # Handle different geometry types
        if geom["type"] == "Point":
            sample["location"] = fo.GeoLocation(point=geom["coordinates"])
        elif geom["type"] == "Polygon":
            sample["location"] = fo.GeoLocation(polygon=geom["coordinates"])
        
        # Add properties as fields
        for key, value in props.items():
            if key != "filename":
                sample[key] = value
        
        samples.append(sample)
    
    dataset.add_samples(samples)
    return dataset


# Usage
dataset = import_from_geojson(
    geojson_path="/data/tiles.geojson",
    image_dir="/data/images",
    dataset_name="geo_dataset"
)
```

---

## Export to GeoJSON

```python
import fiftyone as fo
import json


def export_to_geojson(dataset: fo.Dataset, output_path: str):
    """Export dataset locations to GeoJSON."""
    features = []
    
    for sample in dataset:
        if sample.location is None:
            continue
        
        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": sample.location.point,
            },
            "properties": {
                "filepath": sample.filepath,
                "id": sample.id,
            }
        }
        
        # Add custom fields
        for field in ["land_cover", "kommune", "fylke"]:
            if hasattr(sample, field) and getattr(sample, field):
                feature["properties"][field] = getattr(sample, field)
        
        features.append(feature)
    
    geojson = {
        "type": "FeatureCollection",
        "features": features,
    }
    
    with open(output_path, "w") as f:
        json.dump(geojson, f, indent=2)


# Usage
export_to_geojson(dataset, "/data/output/samples.geojson")
```

---

## Complete Example for Norwegian Land Cover

```python
import fiftyone as fo
from fiftyone import ViewField as F
import rasterio
from rasterio.warp import transform_bounds
from pathlib import Path
from tqdm import tqdm


def create_norway_geolocated_dataset(
    image_dir: str,
    dataset_name: str = "norway_land_cover_geo",
) -> fo.Dataset:
    """
    Create a geolocated dataset from Norwegian aerial imagery.
    Extracts coordinates from GeoTIFF files.
    """
    if fo.dataset_exists(dataset_name):
        return fo.load_dataset(dataset_name)
    
    dataset = fo.Dataset(dataset_name, persistent=True)
    
    # Find all GeoTIFF files
    image_path = Path(image_dir)
    tif_files = list(image_path.glob("**/*.tif"))
    
    samples = []
    for tif_file in tqdm(tif_files, desc="Processing GeoTIFFs"):
        try:
            with rasterio.open(tif_file) as src:
                bounds = src.bounds
                crs = src.crs
                
                # Transform to WGS84 if needed (Norwegian data is often in UTM)
                if crs and crs.to_epsg() != 4326:
                    bounds = transform_bounds(crs, "EPSG:4326", *bounds)
                
                # Calculate center
                center_lon = (bounds[0] + bounds[2]) / 2
                center_lat = (bounds[1] + bounds[3]) / 2
                
                sample = fo.Sample(filepath=str(tif_file))
                sample["location"] = fo.GeoLocation(point=[center_lon, center_lat])
                sample["bounds"] = fo.GeoLocation(polygon=[[
                    [bounds[0], bounds[1]],
                    [bounds[2], bounds[1]],
                    [bounds[2], bounds[3]],
                    [bounds[0], bounds[3]],
                    [bounds[0], bounds[1]],
                ]])
                sample["tile_id"] = tif_file.stem
                
                samples.append(sample)
                
        except Exception as e:
            print(f"Error: {tif_file}: {e}")
    
    dataset.add_samples(samples)
    return dataset


# Usage
dataset = create_norway_geolocated_dataset("/data/norway_aerial")

# Launch app - Map tab appears automatically
session = fo.launch_app(dataset)

# Spatial queries for Norwegian cities
trondheim = [10.4, 63.43]
bergen = [5.33, 60.39]
oslo = [10.75, 59.91]
tromsø = [18.96, 69.65]

samples_near_trondheim = dataset.geo_near(
    point=trondheim,
    max_distance=20000,  # 20km
)
session.view = samples_near_trondheim
```

---

## Map Panel in the FiftyOne App

When your dataset has `GeoLocation` fields:

1. **Map tab appears automatically** in the FiftyOne App
2. **Click on markers** to see the corresponding sample
3. **Draw regions** on the map to filter samples
4. **Color markers** by field values (land cover, quality, etc.)

### App Features

- **Zoom and pan** the map
- **Click markers** to select samples
- **Lasso tool** to select samples in a region
- **Color by field** to visualize distributions geographically

### Programmatic View Control

```python
# Launch app
session = fo.launch_app(dataset)

# Filter view updates the map automatically
session.view = dataset.match(F("land_cover") == "forest")

# Show only samples in a specific region
session.view = dataset.geo_near(
    point=[10.75, 59.91],
    max_distance=5000,
)
```

---

## Coordinate Reference Systems (CRS)

Norwegian data often uses UTM zones (EPSG:25832, EPSG:25833). Always transform to WGS84 (EPSG:4326) for FiftyOne:

```python
from rasterio.warp import transform_bounds
import rasterio

with rasterio.open("norwegian_tile.tif") as src:
    bounds = src.bounds
    crs = src.crs
    
    # Transform from UTM to WGS84
    if crs.to_epsg() != 4326:
        wgs84_bounds = transform_bounds(crs, "EPSG:4326", *bounds)
        # bounds order: (left, bottom, right, top)
        lon = (wgs84_bounds[0] + wgs84_bounds[2]) / 2
        lat = (wgs84_bounds[1] + wgs84_bounds[3]) / 2
```

---

## Summary

| Feature | Code |
|---------|------|
| Add point location | `sample["location"] = fo.GeoLocation(point=[lon, lat])` |
| Add polygon bounds | `sample["bounds"] = fo.GeoLocation(polygon=[[...]])` |
| Add line/path | `sample["path"] = fo.GeoLocation(line=[[...]])` |
| Find nearby samples | `dataset.geo_near(point=[lon,lat], max_distance=1000)` |
| Find within area | `dataset.geo_within(boundary=[[...]])` |
| Extract from GeoTIFF | Use `rasterio` to get bounds, transform to WGS84 |

---

## Common Norwegian Coordinates

| City | Longitude | Latitude |
|------|-----------|----------|
| Oslo | 10.75 | 59.91 |
| Bergen | 5.33 | 60.39 |
| Trondheim | 10.40 | 63.43 |
| Stavanger | 5.73 | 58.97 |
| Tromsø | 18.96 | 69.65 |

---

## Troubleshooting

### Map Not Appearing
- Ensure at least one sample has a `GeoLocation` field with data
- Check that coordinates are in `[longitude, latitude]` order
- Verify coordinates are in WGS84 (EPSG:4326)

### Wrong Location on Map
- Norwegian data is often in UTM - transform to WGS84
- Check coordinate order: `[lon, lat]` not `[lat, lon]`

### Performance with Large Datasets
- The map loads all visible sample locations
- Use views to filter samples before viewing on map
- Consider using `dataset.take(1000)` for initial exploration
