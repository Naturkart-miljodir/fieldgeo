# Getting Started with FiftyOne Geospatial Tools

Welcome to FiftyOne Geospatial Tools! This guide will help you get up and running quickly with this powerful toolkit for preparing and visualizing geospatial data for machine learning applications.

## 🎯 What You'll Learn

- Complete installation process including all prerequisites
- Setting up your development environment with Visual Studio Code
- Basic commands for common workflows
- Using Jupyter notebooks for interactive exploration
- Tips for effective data visualization with FiftyOne

## 📋 Prerequisites

### System Requirements
- Python 3.9 or higher
- Git version control system
- GDAL libraries (geospatial data processing)
- About 10 GB of free disk space
- Internet connection for downloading packages

### For Complete Beginners
If you're new to Python development or geospatial tools, this guide includes step-by-step instructions for installing everything you need, including Visual Studio Code, Git, GDAL, and configuring Jupyter notebooks.

### For Experienced Users
If you already have a Python development environment, you can skip to the [Quick Installation](#quick-installation) section.

## 🛠️ Complete Setup Guide

### Step 1: Install a Code Editor (Recommended: Visual Studio Code)

Visual Studio Code (VSCode) provides excellent support for Python, Jupyter notebooks, and integrated terminals, making it ideal for this toolkit.

#### Windows
1. **Download VSCode**: https://code.visualstudio.com/download
2. **Install VSCode**: Run the installer and follow the prompts
3. **Install Extensions**:
   - Open VSCode
   - Click Extensions icon (or press `Ctrl+Shift+X`)
   - Search and install:
     - "Python" by Microsoft
     - "Jupyter" by Microsoft

#### macOS
1. **Download VSCode**: https://code.visualstudio.com/download
2. **Install**: Drag VSCode to Applications folder
3. **Install Extensions**: Same as Windows (use `Cmd+Shift+X`)

#### Linux
1. **Download VSCode**: https://code.visualstudio.com/download
2. **Install**: Use the .deb or .rpm package for your distribution
3. **Install Extensions**: Same as Windows

**Alternative**: You can use any text editor with terminal access, but VSCode is recommended for the best experience.

### Step 2: Install Git

#### Windows
1. Download Git from https://git-scm.com/download/win
2. Run the installer (use default settings)
3. Verify in PowerShell: `git --version`

#### macOS
Git comes pre-installed. If not:
```bash
# Using Homebrew
brew install git
# Or download from https://git-scm.com/download/mac
```

#### Linux
```bash
# Ubuntu/Debian
sudo apt-get install git

# Fedora
sudo dnf install git

# Arch
sudo pacman -S git
```

### Step 3: Install GDAL Libraries

GDAL is essential for reading and writing geospatial data formats.

#### Windows
1. **Download OSGeo4W**: https://trac.osgeo.org/osgeo4w/
2. **Run the installer**:
   - Choose "Express Install"
   - Select "GDAL" package
3. **Add to PATH** (if not done automatically):
   - Add `C:\OSGeo4W64\bin` to your system PATH

#### macOS
```bash
# Using Homebrew (recommended)
brew install gdal

# Verify installation
gdalinfo --version
```

#### Linux
```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install gdal-bin libgdal-dev

# Fedora
sudo dnf install gdal gdal-devel

# Arch
sudo pacman -S gdal

# Verify installation
gdalinfo --version
```

### Step 4: Install UV Package Manager

UV is a fast Python package manager that we'll use to manage dependencies.

#### Windows (PowerShell)
```powershell
# Run as Administrator
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Close and reopen PowerShell
# Verify installation
uv --version
```

If you get an execution policy error:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

#### macOS
```bash
# Option 1: Using Homebrew
brew install uv

# Option 2: Using install script
curl -LsSf https://astral.sh/uv/install.sh | sh

# Add to PATH (if using Option 2)
echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> ~/.zshrc
source ~/.zshrc

# Verify
uv --version
```

#### Linux
```bash
# Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# Add to PATH
echo 'export PATH="$HOME/.cargo/bin:$PATH"' >> ~/.bashrc
source ~/.bashrc

# Verify
uv --version
```

### Step 5: Clone and Set Up the Repository

#### All Platforms
```bash
# Navigate to your preferred directory
# Windows: cd C:\Users\%USERNAME%\Documents
# macOS/Linux: cd ~/Documents

# Clone the repository
git clone <repository-url> fiftyone_tools
cd fiftyone_tools

# Install Python dependencies
uv sync

# Verify Python environment
uv run python --version
```

### Step 6: Configure Jupyter Notebooks (Recommended)

This enables interactive data exploration in notebooks.

```bash
# Add Jupyter kernel support
uv add --dev ipykernel

# Install the kernel
uv run ipython kernel install --user --name=fiftyone-tools --display-name="FiftyOne Tools"

# Register kernel with VSCode (important!)
# This will open Jupyter in your browser - you can close it after it opens
uv run --with jupyter jupyter lab
# Press Ctrl+C to stop Jupyter after it opens
```

### Step 7: Verify Complete Installation

#### Test all components:
```bash
# Test CLI
uv run fiftyone-tools --help

# Test Python environment
uv run python -c "
import fiftyone as fo
import geopandas as gpd
import rasterio
import numpy as np
print(f'✓ FiftyOne: {fo.__version__}')
print(f'✓ GeoPandas: {gpd.__version__}')
print(f'✓ Rasterio: {rasterio.__version__}')
print(f'✓ NumPy: {np.__version__}')
print('\\n🎉 All systems ready!')
"
```

#### Test Jupyter in VSCode:
1. Open VSCode in the project directory: `code .`
2. Open any `.ipynb` file from the `nb/` folder
3. Select "FiftyOne Tools" kernel (top right corner)
4. Run a test cell:
```python
import fiftyone as fo
print(f"FiftyOne version: {fo.__version__}")
print("Jupyter setup successful! 🎉")
```

## 🚀 Quick Installation

For experienced users who already have Git, Python, and GDAL installed:

```bash
# Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh  # Linux/macOS
# Or: powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"  # Windows

# Clone and setup
git clone <repository-url> fiftyone_tools
cd fiftyone_tools
uv sync

# Optional: Setup Jupyter
uv add --dev ipykernel
uv run ipython kernel install --user --name=fiftyone-tools
```

## 🏃 Quick Start Examples

### Example 1: Create Image Tiles for Classification

```bash
# Generate 512x512 tiles from aerial imagery
uv run fiftyone-tools prepare-image-classification \
    --rgb aerial_imagery.tif \
    --output my_tiles \
    --tile-size 512 \
    --max-samples 1000

# Visualize the tiles in FiftyOne
uv run fiftyone-tools visualize \
    --data-dir my_tiles \
    --dataset-name aerial_tiles
```

### Example 2: Process Model Predictions

```bash
# Sample predictions for active learning
uv run fiftyone-tools prepare-predictions-raster \
    --predictions-raster model_output.tif \
    --grid sampling_grid.gpkg \
    --output sampled_predictions.gpkg \
    --csv-mapping classes.csv \
    --selection-mode single_class \
    --target-class "Building" \
    --n-per-grid 50

# Add metadata
uv run fiftyone-tools extract \
    --input sampled_predictions.gpkg \
    --output enriched.gpkg \
    --dtm elevation.tif

# Create visualization dataset
uv run fiftyone-tools prepare-polygon \
    --rgb aerial_imagery.tif \
    --labels enriched.gpkg \
    --output building_dataset
```

### Example 3: Using Configuration Files

```bash
# Run complete pipeline with config
uv run fiftyone-tools pipeline --config configs/my_project.yaml

# Or individual commands
uv run fiftyone-tools visualize --config configs/visualization.yaml
```

## 💻 Interactive Workflows with Jupyter

One of the key strengths of FiftyOne is the seamless integration between programmatic control and UI interaction. Here's how to leverage this:

### Starting Jupyter

```bash
# Launch Jupyter Lab
uv run --with jupyter jupyter lab

# Or use VSCode
code .
# Then open any .ipynb file and select "FiftyOne Tools" kernel
```

### Interactive Dataset Exploration

```python
from fiftyone_tools.visualize_config import load_dataset_from_config
import fiftyone as fo

# Load dataset from configuration
dataset = load_dataset_from_config("configs/my_project.yaml")

# Launch FiftyOne App
session = fo.launch_app(dataset, auto=False)
# App opens at http://localhost:5151

# Programmatically filter while viewing in UI
forest_samples = dataset.filter_labels(
    "predictions",
    fo.ViewField("confidence") > 0.8
).filter_labels(
    "predictions",
    fo.ViewField("label") == "Forest"
)

# Update the view in the app
session.view = forest_samples

# Tag samples interactively in the UI, then access programmatically
tagged_samples = dataset.match_tags("review_needed")
print(f"Found {len(tagged_samples)} samples to review")
```

### Exporting Results

```python
from fiftyone_tools.export import export_view_to_geopackage

# After tagging samples in FiftyOne UI
result = export_view_to_geopackage(
    dataset_name="my_project",
    labels_path="original.gpkg",
    output_path="reviewed.gpkg",
    tags=["verified", "high_quality"]
)

print(f"Exported {result['num_exported']} features")
print(f"Tags found: {result['tags_found']}")
```

## 📚 Common Workflows

### Workflow 1: Image Classification Dataset

```python
# 1. Generate tiles
from fiftyone_tools.preprocessing_image_classification import (
    process_tiles_for_classification
)

process_tiles_for_classification(
    rgb_path="imagery.tif",
    output_dir="classification_dataset",
    tile_size=512,
    sampling_strategy="grid",
    max_samples=5000
)

# 2. Load and visualize
from fiftyone_tools.loader import visualize
dataset = visualize(
    data_dir="classification_dataset",
    dataset_name="land_cover_tiles",
    compute_viz=True
)

# 3. Launch app for exploration
import fiftyone as fo
session = fo.launch_app(dataset)
```

### Workflow 2: Active Learning Pipeline

```python
# Complete pipeline with configuration
from fiftyone_tools.config import load_config
from fiftyone_tools.cli import pipeline_command

config = load_config("configs/active_learning.yaml")
pipeline_command(config, skip_predictions=False, skip_extract=False)

# Load results for review
from fiftyone_tools.visualize_config import load_dataset_from_config
dataset = load_dataset_from_config("configs/active_learning.yaml")

# Interactive review session
import fiftyone as fo
session = fo.launch_app(dataset)
```

## 🛠️ Useful Commands Reference

### Data Preparation
```bash
# List columns in GeoPackage
uv run fiftyone-tools list-columns --labels data.gpkg

# Show all available fields
uv run fiftyone-tools list-fields \
    --labels data.gpkg \
    --data-dir prepared_data
```

### Visualization
```bash
# Basic visualization
uv run fiftyone-tools visualize \
    --data-dir ./data \
    --dataset-name my_project

# With custom settings
uv run fiftyone-tools visualize \
    --data-dir ./data \
    --dataset-name my_project \
    --opacity 0.3 \
    --compute-viz \
    --embedding-mode detection
```

### Export
```bash
# Export tagged samples
uv run fiftyone-tools export-view \
    --dataset-name my_project \
    --labels source.gpkg \
    --output exported.gpkg \
    --tags verified corrected
```

## 📊 Working with FiftyOne App

### Key Features

1. **Embeddings Panel**: Visualize data in embedding space (UMAP/t-SNE)
2. **Similarity Search**: Find similar samples based on embeddings
3. **Tagging System**: Mark samples for review, export, or training
4. **Filters**: Complex queries on metadata and predictions
5. **Statistics**: Distribution plots and analytics

### Tips for Effective Use

1. **Enable Sorting**: Click the Sort by dropdown and select any field to enable all numeric fields for sorting
2. **Use Keyboard Shortcuts**:
   - `Space`: Tag/untag selected sample
   - `Arrow keys`: Navigate between samples
   - `Esc`: Clear selection
3. **Combine Programmatic and UI Operations**: Filter in code, refine in UI, export results programmatically

## 🔍 Troubleshooting

### Installation Issues

#### UV not found
- **Windows**: Ensure PowerShell was restarted after installation
- **Linux/macOS**: Check that `~/.cargo/bin` is in your PATH

#### GDAL import errors
- **Windows**: Verify OSGeo4W is in system PATH
- **macOS**: Try `brew reinstall gdal`
- **Linux**: Install `python3-gdal` package

#### Git not recognized
- **Windows**: Reinstall Git and check "Add to PATH" option
- **All platforms**: Restart terminal after installation

### Runtime Issues

#### FiftyOne App won't start
```bash
# Check if port is in use
lsof -i :5151  # Linux/Mac
netstat -an | findstr :5151  # Windows

# Try different port
session = fo.launch_app(dataset, port=5152)
```

#### Import errors
```bash
# Ensure environment is activated
uv sync
uv pip install -e .
```

#### Jupyter kernel not found
```bash
# Reinstall kernel
uv run ipython kernel install --user --name=fiftyone-tools --display-name="FiftyOne Tools"
# Restart Jupyter/VSCode
```

#### VSCode doesn't recognize .ipynb files
1. Open Extensions (`Ctrl+Shift+X`)
2. Search for "Jupyter"
3. Install Microsoft Jupyter extension
4. Restart VSCode

#### Memory issues with large datasets
```python
# Use max_samples parameter
dataset = load_dataset_from_config(
    "config.yaml",
    max_samples=1000  # Limit for testing
)
```

## 📚 Example Notebooks

Explore the example notebooks in the `nb/` directory:

- `loading_snoeleie_example.ipynb` - Complete workflow example
- `image-classification-tutorial.ipynb` - Image classification workflow
- `understanding-visualization.ipynb` - UMAP and embedding visualization
- `load_dataset_from_config_example.py` - Configuration-based loading

## 🎯 Next Steps

1. **Explore example configs**: Check `configs/` directory for various use cases
2. **Read the documentation**:
   - [Python API Reference](docs/fiftyone-python-usage.md)
   - [Configuration Guide](docs/configuration.md)
   - [Workflow Examples](docs/workflows.md)
   - [Workshop Quick Start](docs/workshop-quickstart.md) (for workshop participants)
3. **Try your own data**: Start with small samples to test workflows
4. **Join the community**: FiftyOne Slack for support and discussions

## 💡 Pro Tips

1. **Start Small**: Test with 100-1000 samples before processing entire datasets
2. **Use Configs**: YAML configs make workflows reproducible and shareable
3. **Leverage Notebooks**: Jupyter + FiftyOne = powerful interactive analysis
4. **Tag Strategically**: Use consistent tag names for better organization
5. **Monitor Performance**: Use `--n-workers` parameter for parallel processing

## 📧 Support

For questions or issues:
- **GitHub Issues**: Report bugs or request features
- **Email**: nils.prieur@fieldgeo.no
- **Documentation**: Check `docs/` folder for detailed guides
- **Workshop Guide**: See [docs/workshop-quickstart.md](docs/workshop-quickstart.md) for workshop information

## 🚀 Ready to Start?

You're now ready to start using FiftyOne Geospatial Tools! Begin with a simple workflow, explore the interactive features, and gradually build up to more complex pipelines.

Happy exploring! 🌍🛰️📊