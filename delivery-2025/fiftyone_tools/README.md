# FiftyOne Geospatial Tools

A versatile geospatial dataset preparation and visualization pipeline for machine learning applications. This toolkit bridges the gap between geospatial data (rasters, vectors) and modern ML frameworks through FiftyOne's powerful visualization and dataset management capabilities.

## 🎯 Use Cases

This toolkit is designed for diverse geospatial applications:
- **Land Cover Mapping**: Classification of terrain types, vegetation, urban areas
- **Mobile Mapping**: Processing imagery from vehicle-mounted cameras
- **Forestry Applications**: Tree species identification, forest health monitoring
- **Urban Planning**: Building detection, infrastructure monitoring, change detection
- **Agricultural Monitoring**: Crop classification, field boundary detection
- **Environmental Analysis**: Habitat mapping, wetland delineation, erosion monitoring
- **Natural Hazards**: Landslide detection, flood mapping, wildfire assessment
- **Infrastructure Inspection**: Road condition assessment, utility corridor monitoring

## ✨ Key Features

- **Multi-source Data Integration**: Combine RGB imagery, multispectral data, elevation models, and vector boundaries
- **AlphaEarth Embeddings**: 64-dimensional spectral-temporal features for advanced ML
- **Interactive Visualization**: Seamless programmatic/UI interaction through FiftyOne and Jupyter
- **Active Learning Support**: Smart sampling strategies for efficient model improvement
- **Flexible Workflows**: Modular commands that can be chained or used independently
- **Production Ready**: Handles national-scale datasets with optimized memory usage
- **GIS Integration**: Import from and export to standard GIS formats (GeoPackage, Shapefile)

## 🚀 Quick Start

### Installation

```bash
# Install uv package manager
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clone repository
git clone <repository-url> fiftyone_tools
cd fiftyone_tools

# Install dependencies
uv sync

# Verify installation
uv run fiftyone-tools --help
```

### Basic Usage Example

```bash
# 1. Generate image tiles for classification
uv run fiftyone-tools prepare-image-classification \
    --rgb aerial_imagery.tif \
    --ae alphaearth.tif \
    --output tiles_dataset \
    --tile-size 512 \
    --max-samples 1000

# 2. Visualize in FiftyOne
uv run fiftyone-tools visualize \
    --data-dir tiles_dataset \
    --dataset-name my_project

# 3. Launch Jupyter for interactive exploration
uv run --with jupyter jupyter lab
```

See [GETTING-STARTED.md](GETTING-STARTED.md) for detailed setup instructions and tutorials.

## 📚 Commands Overview

The toolkit provides 9 specialized commands for different stages of the geospatial ML pipeline:

### Core Processing Commands

#### 1. `prepare-image-classification` - Fixed-Size Tile Generation
Generates uniform image tiles from raster mosaics for image classification tasks.

**Use case**: Creating training datasets from satellite/aerial imagery
**Starting point**: Raster mosaics (RGB, multispectral, elevation)
**Output**: Fixed-size tiles with embeddings and metadata

```bash
uv run fiftyone-tools prepare-image-classification \
    --rgb imagery.tif \
    --ae alphaearth.tif \
    --output classification_tiles \
    --tile-size 512 \
    --sampling-strategy random \
    --max-samples 5000
```

**Key features**:
- Multiple tile sizes: 512, 1024, 2048, 4096 pixels
- Random or grid-based sampling
- Multi-directional hillshade extraction (6 azimuths)
- Slope and terrain analysis
- AlphaEarth embedding extraction
- Metadata enrichment from multiple sources

#### 2. `prepare-predictions-raster` - Active Learning Sampling
Efficiently processes ML model predictions for human review and active learning.

**Use case**: Reviewing model predictions, identifying errors, improving training data
**Starting point**: Prediction raster from ML model
**Output**: GeoPackage with sampled predictions and uncertainty metrics

```bash
uv run fiftyone-tools prepare-predictions-raster \
    --predictions-raster model_predictions.tif \
    --grid sampling_grid.gpkg \
    --output selected_predictions.gpkg \
    --csv-mapping class_definitions.csv \
    --selection-mode single_class \
    --target-class "Forest" \
    --n-per-grid 100
```

**Performance**: 10-100x faster than GeoPackage-based approaches
**Key features**:
- Block-by-block processing (1024x1024 windows)
- Smart geographic sampling
- Uncertainty quantification (entropy, margins)
- Multi-class probability extraction
- Memory efficient (50-200MB for national datasets)

#### 3. `prepare-polygon` - Polygon-Centric Dataset Creation
Converts vector polygons to COCO format with contextual image patches.

**Use case**: Object detection, instance segmentation, polygon classification
**Starting point**: Vector polygons (GeoPackage, Shapefile)
**Output**: COCO dataset with image tiles and annotations

```bash
uv run fiftyone-tools prepare-polygon \
    --rgb imagery.tif \
    --ae alphaearth.tif \
    --labels polygons.gpkg \
    --output coco_dataset \
    --padding 100 \
    --clip-mode buffer
```

**Key features**:
- Context padding around polygons
- Buffer or square clipping modes
- Preserves all polygon attributes
- AlphaEarth embedding computation
- COCO format with segmentation masks

#### 4. `extract` - Metadata Enrichment
Adds environmental and contextual information to vector features.

**Use case**: Feature engineering, adding geographic context
**Starting point**: GeoPackage with geometries
**Output**: Enriched GeoPackage with additional columns

```bash
uv run fiftyone-tools extract \
    --input polygons.gpkg \
    --output enriched.gpkg \
    --dtm elevation.tif \
    --twi wetness_index.tif \
    --kommuner municipalities.gpkg \
    --fylker counties.gpkg
```

**Extracted features**:
- Terrain: elevation, slope, aspect, hillshade
- Hydrology: topographic wetness index
- Administrative: municipality, county boundaries
- Bioclimatic: zones and sections
- Geographic: centroid coordinates, area
- Data provenance: source imagery metadata

#### 5. `visualize` - Interactive Dataset Exploration
Loads prepared data into FiftyOne for interactive visualization and analysis.

**Use case**: Data exploration, quality control, result analysis
**Starting point**: Prepared COCO dataset or image tiles
**Output**: FiftyOne session with embeddings and visualizations

```bash
uv run fiftyone-tools visualize \
    --data-dir prepared_data \
    --dataset-name my_project \
    --compute-viz \
    --opacity 0.5
```

**Key features**:
- UMAP/t-SNE dimensionality reduction
- Similarity search across samples
- Interactive tagging and filtering
- Multiple embedding aggregation methods
- Jupyter notebook integration for programmatic control

### Workflow Commands

#### 6. `pipeline` - Automated Multi-Step Processing
Chains multiple commands for end-to-end workflows.

**Use case**: Production pipelines, reproducible workflows
**Starting point**: Configuration file with all parameters
**Output**: Complete processed dataset ready for visualization

```bash
uv run fiftyone-tools pipeline --config pipeline.yaml
```

**Workflow sequence**:
1. `prepare-predictions-raster` → Extract predictions
2. `extract` → Add metadata
3. `prepare-polygon` → Create COCO dataset
4. `visualize` → Launch FiftyOne

#### 7. `export-view` - Export Tagged Samples
Exports samples tagged in FiftyOne back to GeoPackage for GIS workflows.

**Use case**: Exporting reviewed data, creating training sets
**Starting point**: FiftyOne dataset with tagged samples
**Output**: GeoPackage with selected features

```bash
uv run fiftyone-tools export-view \
    --dataset-name my_project \
    --labels source.gpkg \
    --output reviewed.gpkg \
    --tags "verified" --tags "high_quality"
```

### Utility Commands

#### 8. `list-columns` - Show GeoPackage Schema
Lists available columns in a GeoPackage file.

```bash
uv run fiftyone-tools list-columns --labels data.gpkg
```

#### 9. `list-fields` - Show All Available Fields
Displays fields from multiple sources (GeoPackage, COCO, FiftyOne).

```bash
uv run fiftyone-tools list-fields \
    --labels data.gpkg \
    --data-dir prepared_data \
    --dataset-name my_project
```

## 🔄 Typical Workflows

### Image Classification Workflow
```mermaid
graph LR
    A[Raster Mosaic] --> B[prepare-image-classification]
    B --> C[Fixed Tiles + Embeddings]
    C --> D[visualize]
    D --> E[FiftyOne App]
    E --> F[Tag & Explore]
    F --> G[Export Results]
```

### Active Learning Workflow
```mermaid
graph LR
    A[Model Predictions] --> B[prepare-predictions-raster]
    B --> C[Sampled Predictions]
    C --> D[extract]
    D --> E[Enriched Data]
    E --> F[prepare-polygon]
    F --> G[visualize]
    G --> H[Review & Tag]
    H --> I[export-view]
    I --> J[Corrected Training Data]
```

### Object Detection/Segmentation Workflow
```mermaid
graph LR
    A[Vector Polygons] --> B[extract]
    B --> C[Enriched Polygons]
    C --> D[prepare-polygon]
    D --> E[COCO Dataset]
    E --> F[visualize]
    F --> G[FiftyOne App]
```

## 💻 Python API

All commands are available as Python functions for programmatic use:

### Load Dataset from Configuration
```python
from fiftyone_tools.visualize_config import load_dataset_from_config
import fiftyone as fo

# Load with configuration file
dataset = load_dataset_from_config("configs/my_project.yaml")

# Launch interactive session
session = fo.launch_app(dataset, auto=False)
```

### Export Tagged Samples
```python
from fiftyone_tools.export import export_view_to_geopackage

result = export_view_to_geopackage(
    dataset_name="my_project",
    labels_path="source.gpkg",
    output_path="exported.gpkg",
    tags=["reviewed", "high_confidence"]
)

print(f"Exported {result['num_exported']} features")
```

### Process Tiles for Classification
```python
from fiftyone_tools.preprocessing_image_classification import process_tiles_for_classification

process_tiles_for_classification(
    rgb_path="imagery.tif",
    ae_path="alphaearth.tif",
    output_dir="tiles",
    tile_size=512,
    max_samples=1000,
    sampling_strategy="random"
)
```

See the [Python API Documentation](docs/python-api.md) for complete reference.

## ⚙️ Configuration System

All commands support YAML configuration files for complex workflows:

```yaml
# pipeline.yaml
prepare_predictions_raster:
  predictions_raster: /data/predictions.tif
  grid: /data/grid.gpkg
  output: ./predictions.gpkg
  selection_mode: single_class
  target_class: "Forest"
  n_per_grid: 100

extract:
  input: ./predictions.gpkg
  output: ./enriched.gpkg
  dtm: /data/elevation.tif
  twi: /data/wetness.tif

prepare_polygon:
  rgb: /data/imagery.tif
  ae: /data/alphaearth.tif
  labels: ./enriched.gpkg
  output: ./dataset
  padding: 100

visualize:
  data_dir: ./dataset
  dataset_name: forest_project
  compute_viz: true
```

## 📊 Output Formats

### COCO Dataset Structure
```
output/
├── data/              # Image tiles (PNG)
├── labels/            # Annotations (COCO JSON)
├── hillshade/         # Terrain hillshade (optional)
├── slope/             # Slope maps (optional)
├── instances.json     # COCO format annotations
└── classes.json       # Class definitions
```

### COCO JSON Format
```json
{
  "images": [{
    "id": 0,
    "file_name": "tile_0000.png",
    "width": 512,
    "height": 512,
    "attributes": {
      "elevation_mean": 234.5,
      "kommune": "Oslo",
      "date_acquired": "2024-06-15"
    }
  }],
  "annotations": [{
    "id": 0,
    "image_id": 0,
    "category_id": 1,
    "segmentation": [[x1,y1,x2,y2,...]],
    "bbox": [x,y,w,h],
    "area": 1234.5,
    "embedding": [0.1,0.2,...],  // 64-dim AlphaEarth
    "attributes": {
      "confidence": 0.95,
      "source": "model_v2"
    }
  }],
  "categories": [{
    "id": 1,
    "name": "Forest"
  }]
}
```

## 🚀 Performance

- **Raster Processing**: Block-based reading for memory efficiency
- **Parallel Processing**: Multi-worker support for all commands
- **Optimized I/O**: LZW compression, efficient tile caching
- **Scalability**: Handles national-scale datasets (millions of polygons)
- **Memory Usage**: 50-200MB for typical operations

## 📖 Documentation

- [GETTING-STARTED.md](GETTING-STARTED.md) - Installation and quick start guide
- [docs/python-api.md](docs/python-api.md) - Python API reference
- [docs/configuration.md](docs/configuration.md) - Configuration file format
- [docs/workflows.md](docs/workflows.md) - Detailed workflow examples
- [configs/](configs/) - Example configuration files
- [nb/](nb/) - Jupyter notebook examples

## 🛠️ Requirements

- Python 3.9+
- GDAL 3.0+
- FiftyOne 0.23+
- See `pyproject.toml` for complete dependencies

## 👥 Contributing

Contributions are welcome! Please follow these guidelines:
1. Use `uv` for package management
2. Follow functional programming principles where possible
3. Add comprehensive docstrings and type hints
4. Include example configurations for new features
5. Update documentation when adding commands

## 📝 License

[Add your license here]

## 📧 Contact

Nils C. Prieur - nils.prieur@fieldgeo.no

## 🙏 Acknowledgments

- [FiftyOne](https://voxel51.com/fiftyone/) by Voxel51
- [AlphaEarth](https://alphaearth.io/) for spectral embeddings
- The geospatial Python community