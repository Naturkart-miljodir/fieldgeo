# FiftyOne Workshop - Quick Start Guide

Welcome to the FiftyOne Geospatial Data Visualization Workshop! 🎉

## Pre-Workshop Setup

Please complete the installation **before** the workshop:
1. Follow the complete installation guide in [GETTING-STARTED.md](../GETTING-STARTED.md)
2. Test your setup (see below)

## Quick Setup Summary

For detailed instructions, see [GETTING-STARTED.md](../GETTING-STARTED.md). Here's a quick summary:

1. **Install Prerequisites**:
   - Visual Studio Code (recommended)
   - Git
   - GDAL libraries
   - UV package manager

2. **Clone and Setup**:
   ```bash
   git clone <repository-url> fiftyone_test
   cd fiftyone_test
   uv sync
   ```

3. **Setup Jupyter**:
   ```bash
   uv add --dev ipykernel
   uv run ipython kernel install --user --name=fiftyone-tools
   uv run --with jupyter jupyter lab  # Then close with Ctrl+C
   ```

## Testing Your Setup

Run this test to verify everything is working:

```python
# In a Python/Jupyter environment
import fiftyone as fo
import geopandas as gpd
import numpy as np

print(f"✓ FiftyOne: {fo.__version__}")
print(f"✓ GeoPandas: {gpd.__version__}")
print(f"✓ NumPy: {np.__version__}")
print("\n🎉 All systems go! Ready for the workshop!")
```

## Workshop Materials

### Main Notebooks
- `nb/loading_snoeleie_example.ipynb` - Primary workshop notebook
- `nb/loading_referansdata_2025_3000examples.ipynb` - Reference data examples

### Key Directories
- `configs/` - Configuration files for different scenarios
- `fiftyone_tools/` - Main package code
- `nb/` - Jupyter notebooks with examples
- `docs/` - Additional documentation

## During the Workshop

### Starting a Jupyter Session

1. **Open terminal in project directory**
2. **Run Jupyter Lab**:
   ```bash
   uv run --with jupyter jupyter lab
   ```
3. **Or use VSCode**:
   - Open VSCode: `code .`
   - Open notebook from `nb/` folder
   - Select "FiftyOne Tools" kernel

### Common Commands

```bash
# Run FiftyOne tools CLI
uv run fiftyone-tools --help

# Process data pipeline
uv run fiftyone-tools pipeline --config configs/pipeline_config.yaml

# Visualize dataset
uv run fiftyone-tools visualize --config configs/your_config.yaml

# Launch FiftyOne App directly
uv run python -c "import fiftyone as fo; session = fo.launch_app(); session.wait()"
```

## Workshop Agenda (Typical)

1. **Introduction** (15 min)
   - FiftyOne overview
   - Geospatial data challenges

2. **Setup Verification** (10 min)
   - Ensure everyone's environment works
   - Troubleshooting

3. **Hands-on Session 1** (45 min)
   - Loading geospatial data
   - Basic visualization
   - Using `loading_snoeleie_example.ipynb`

4. **Break** (10 min)

5. **Hands-on Session 2** (45 min)
   - Data filtering and querying
   - Adding custom metadata
   - Exporting results

6. **Advanced Topics** (30 min)
   - Pipeline automation
   - Custom configurations
   - Integration with GIS tools

7. **Q&A and Wrap-up** (15 min)

## Useful Code Snippets

### Load a dataset from config
```python
from fiftyone_tools.visualize_config import load_dataset_from_config

dataset = load_dataset_from_config(
    "configs/test_random_tiles_sampling.yaml",
    overwrite=True
)
```

### Launch FiftyOne App
```python
import fiftyone as fo

session = fo.launch_app(dataset)
# App opens at http://localhost:5151
```

### Filter by geographic area
```python
# Filter samples by kommune
from fiftyone import ViewField as F

norwegian_samples = dataset.filter_labels(
    "categories_segmentations",
    F("kommune") == "Oslo"
)
```

### Export tagged samples
```python
from fiftyone_tools.export import export_view_to_geopackage

result = export_view_to_geopackage(
    dataset_name="my_dataset",
    labels_path="input.gpkg",
    output_path="exported.gpkg",
    tags=["review", "interesting"]
)

print(f"Exported {result['num_exported']} samples")
```

## Troubleshooting During Workshop

### Kernel not found in Jupyter
```bash
# Reinstall kernel
uv run ipython kernel install --user --name=fiftyone-tools --display-name="FiftyOne Tools"
# Restart Jupyter/VSCode
```

### Import errors
```bash
# Ensure you're in the right environment
uv sync
uv pip install -e .
```

### FiftyOne App won't start
- Check port 5151 is free: `lsof -i :5151` (Linux/Mac) or `netstat -an | findstr :5151` (Windows)
- Try different port: `session = fo.launch_app(dataset, port=5152)`

## Additional Resources

- **FiftyOne Docs**: https://docs.voxel51.com/
- **Project README**: [README.md](../README.md)
- **Complete Installation Guide**: [GETTING-STARTED.md](../GETTING-STARTED.md)

## Contact

**Workshop Leader**: Nils C. Prieur
**Email**: nils.prieur@fieldgeo.no

## After the Workshop

1. **Experiment** with your own data
2. **Join** the FiftyOne Slack community
3. **Share** your visualizations and insights
4. **Provide feedback** on the workshop

Happy exploring! 🚀