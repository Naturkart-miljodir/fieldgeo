# AlphaEarth Satellite Embedding V1 Dataset Tool

A comprehensive Python tool for querying and downloading Google's AlphaEarth Satellite Embedding V1 dataset through Google Earth Engine.

## Overview

Google's AlphaEarth Satellite Embedding dataset is a global collection of 64-dimensional embedding vectors at 10-meter resolution, providing analysis-ready representations of Earth's surface conditions. This tool provides an easy-to-use interface for:

- **Geographic Filtering**: Query by points, polygons, or geopackage files
- **Temporal Filtering**: Filter by year ranges (2017-2024 available)
- **Data Export**: Export embeddings to Google Drive as GeoTIFF files
- **Query Preview**: Preview available data without downloading
- **Status Monitoring**: Real-time export progress tracking

## Features

- **Global Coverage**: Access to worldwide satellite embeddings
- **64-dimensional Embeddings**: Rich feature representations for each pixel
- **High Resolution**: 10-meter spatial resolution
- **Multi-temporal**: Annual collections from 2017-2024
- **Flexible Querying**: Point, polygon, and geopackage geometry support
- **Earth Engine Integration**: Built on Google's Earth Engine platform
- **Authentication Management**: Secure credential storage and management
- **Export Monitoring**: Real-time status tracking with progress indicators

## Installation

### Prerequisites

1. **Google Earth Engine Account**: Register at [https://earthengine.google.com/](https://earthengine.google.com/)
1. **Google Cloud Project**: Create a project and enable Earth Engine API
1. **Python 3.12+**: Required for modern type hints
1. **UV Package Manager**: For dependency management

### Install from Source

```bash
git clone <repository-url>
cd alphaearth
uv sync
```

### Install Dependencies

All dependencies are managed automatically with `uv sync`. Key dependencies include:

- `earthengine-api`: Google Earth Engine Python API
- `geopandas`: Geospatial data processing
- `click`: Command-line interface
- `loguru`: Structured logging
- `python-dotenv`: Environment variable management

## Getting Started

### Step 1: Set Up Google Earth Engine

1. **Register for Earth Engine**: https://earthengine.google.com/
1. **Create Google Cloud Project**: https://console.cloud.google.com/
1. **Enable Earth Engine API** in your project
1. **Wait for approval** (may take 1-2 days for new users)

### Step 2: Authenticate

Choose your authentication method:

#### Option A: OAuth (Recommended for Personal Use)

```bash
# Interactive authentication with browser
uv run alphaearth login --oauth --project-id your-project-id

# Or let the tool prompt for project ID
uv run alphaearth login --oauth
```

#### Option B: Service Account (For Production/CI/CD)

```bash
# First create service account in Google Cloud Console
# Download JSON key file, then:
uv run alphaearth login \
  --project-id your-project-id \
  --service-account-email your-service@your-project.iam.gserviceaccount.com \
  --private-key-file /path/to/your/service-account-key.json
```

### Step 3: Verify Setup

```bash
# Check authentication and dataset info
uv run alphaearth info
```

You should see dataset information and authentication confirmation.

## Usage Guide

### Command Line Interface

The tool provides five main commands:

#### 1. Authentication (`login`)

Configure Google Earth Engine authentication credentials.

```bash
# OAuth authentication (opens browser)
uv run alphaearth login --oauth --project-id your-project-id

# Service account authentication (no browser)
uv run alphaearth login \
  --service-account-email your-service@project.iam.gserviceaccount.com \
  --private-key-file /path/to/key.json \
  --project-id your-project-id

# Clear stored credentials
uv run alphaearth login --clear
```

**Authentication Options:**

- `--oauth`: Use OAuth browser-based authentication
- `--service-account-email EMAIL`: Service account email
- `--private-key-file PATH`: Path to service account JSON key
- `--project-id ID`: Google Cloud project ID
- `--clear`: Remove stored credentials

#### 2. Dataset Information (`info`)

Display dataset information and verify authentication.

```bash
# Show dataset info and check authentication
uv run alphaearth info

# Use specific project ID
uv run alphaearth info --project-id your-project-id
```

#### 3. Query Dataset (`query`)

Preview available data without downloading.

```bash
# Query by point coordinates for specific year
uv run alphaearth query \
  --point -122.4194 37.7749 \
  --date 2023

# Query by geographic area for multiple years
uv run alphaearth query \
  --geometry area_of_interest.gpkg \
  --start-year 2020 \
  --end-year 2023

# Query with year range (inclusive)
uv run alphaearth query \
  --point 10.8520131 59.9662727 \
  --start-year 2020 \
  --end-year 2024
```

**Query Options:**

- `--point LON LAT`: Point coordinates in WGS84 (longitude first, latitude second)
- `--geometry PATH`: Path to geopackage file containing polygons
- `--date YEAR`: Single year (2017-2024)
- `--start-year YEAR`: Start year (defaults to 2017)
- `--end-year YEAR`: End year (defaults to 2024)

**Note**: `--date` is mutually exclusive with `--start-year`/`--end-year`

#### 4. Download Data (`download`)

Download satellite embeddings as GeoTIFF files.

```bash
# Download for point location (single year)
uv run alphaearth download \
  --point -122.4194 37.7749 \
  --date 2023 \
  --output-dir ./downloads \
  --prefix san_francisco

# Download for geographic area (multiple years)
uv run alphaearth download \
  --geometry study_area.gpkg \
  --start-year 2020 \
  --end-year 2023 \
  --output-dir ./data \
  --prefix study_area

# Download with custom settings
uv run alphaearth download \
  --point 0.0 51.5 \
  --date 2024 \
  --output-dir ./london_data \
  --prefix london_embeddings \
  --project-id my-project
```

**Download Options:**

- `--output-dir PATH`: Local output directory (default: ./downloads)
- `--prefix STRING`: Filename prefix (default: alphaearth)
- `--project-id ID`: Google Cloud project ID (if not stored)

**Important**: Files are exported to Google Drive folder "alphaearth_exports" and require manual download.

#### 5. Monitor Export Status (`status`)

Track Google Earth Engine export progress in real-time.

```bash
# Show all recent export tasks (default)
uv run alphaearth status

# Show only running exports
uv run alphaearth status --running

# Show only completed exports
uv run alphaearth status --completed

# Limit number of tasks displayed
uv run alphaearth status --limit 5

# Use specific project ID
uv run alphaearth status --project-id your-project-id
```

**Status Indicators:**

- 🟡 **RUNNING**: Currently processing
- ✅ **COMPLETED**: Ready for download from Google Drive
- ❌ **FAILED**: Check error message
- ⏸️ **READY**: Queued, waiting to start
- ⏹️ **CANCELLED**: Task was cancelled

### Python API

For programmatic access, use the Python API:

```python
from alphaearth import AlphaEarthClient
import geopandas as gpd
from pathlib import Path

# Initialize client (automatically loads credentials from .env)
client = AlphaEarthClient()
client.authenticate()

# Query by point
query = client.filter_by_geometry([-122.4194, 37.7749])
query = query.filter_by_time("2023-01-01", "2023-12-31")

# Query by geometry file
gdf = gpd.read_file("area_of_interest.gpkg")
query = client.filter_by_geometry(gdf)
query = query.filter_by_time("2020-01-01", "2024-12-31")

# Download data
output_dir = Path("./outputs")
downloaded_files = query.download(output_dir, "my_embeddings")

# Initialize with specific project
client = AlphaEarthClient(project_id="your-project-id")
```

### Global Options

Available for all commands:

- `--logfile PATH`: Write logs to file
- `--loglevel LEVEL`: Set log level (DEBUG, INFO, WARNING, ERROR)

Example:

```bash
uv run alphaearth --logfile ./logs/alphaearth.log --loglevel DEBUG query --point 0 0 --date 2023
```

## GDAL File Processing

### GDAL Conversion Script (`scripts/process_gdal_files.sh`)

The repository includes a GDAL file processing script that optimizes GeoTIFF files with different handling based on data type. This script is useful for post-processing downloaded embedding files or preparing other geospatial data.

#### Features

- **Automatic Data Type Detection**: Detects float vs non-float data types using `gdalinfo`
- **Optimized Compression**: Uses appropriate predictor settings (PREDICTOR=3 for float, PREDICTOR=2 for integers)
- **CRS Fixing**: Uses `gdalwarp` to fix coordinate reference system issues
- **Tiled Output**: Creates tiled GeoTIFFs with 512x512 pixel blocks for better performance
- **Overview Generation**: Automatically builds overviews using nearest neighbor resampling
- **Safety Checks**: Prevents overwriting existing files

#### Usage

```bash
# Basic usage
./scripts/process_gdal_files.sh input_directory output_directory

# Example: Process downloaded embeddings
./scripts/process_gdal_files.sh ./downloads ./processed_data

# Example: Process with absolute paths
./scripts/process_gdal_files.sh /path/to/raw_tifs /path/to/optimized_tifs
```

#### Processing Logic

**For Float32/Float64 files:**

```bash
gdalwarp input.tif input.vrt
gdal_translate input.vrt output.tif \
  -of gtiff -ot float32 \
  -co COMPRESS=LZW -co PREDICTOR=3 \
  -co TILED=YES -co BLOCKXSIZE=512 -co BLOCKYSIZE=512 \
  -co BIGTIFF=YES
gdaladdo -r nearest output.tif
```

**For Non-float files:**

```bash
gdalwarp input.tif input.vrt
gdal_translate input.vrt output.tif \
  -of gtiff \
  -co COMPRESS=LZW -co PREDICTOR=2 \
  -co TILED=YES -co BLOCKXSIZE=512 -co BLOCKYSIZE=512 \
  -co BIGTIFF=YES
gdaladdo -r nearest output.tif
```

#### Complete Workflow Example

```bash
# Step 1: Download AlphaEarth embeddings
uv run alphaearth download \
  --point -122.4194 37.7749 \
  --start-year 2020 \
  --end-year 2023 \
  --output-dir ./raw_embeddings \
  --prefix sf_embeddings

# Step 2: Download files from Google Drive to ./raw_embeddings/

# Step 3: Process with GDAL script
./scripts/process_gdal_files.sh ./raw_embeddings ./processed_embeddings

# Step 4: Verify results
ls -la ./processed_embeddings/
gdalinfo ./processed_embeddings/sf_embeddings_20230101.tif
```

## Data Format and Structure

### Embedding Structure

- **Bands**: 64 embedding dimensions (A00-A63)
- **Resolution**: 10 meters per pixel
- **Data Type**: Float32 unit vectors
- **Projection**: UTM (automatically determined based on location)
- **Format**: GeoTIFF with 64 bands

### Output Files

- **Format**: GeoTIFF (.tif)
- **Naming**: `{prefix}_{YYYYMMDD}.tif`
- **Location**: Google Drive folder "alphaearth_exports"
- **Download**: Manual download required from Google Drive

### Dataset Specifications

- **Collection ID**: `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`
- **Spatial Resolution**: 10 meters
- **Temporal Resolution**: Annual (one embedding per year)
- **Embedding Dimensions**: 64
- **Coverage**: Global terrestrial surfaces and shallow waters
- **Temporal Range**: 2017-2024
- **Data Source**: Sentinel-2 and Landsat imagery processed by Google DeepMind

## Complete Workflow Examples

### Example 1: San Francisco Bay Area Analysis

```bash
# Step 1: One-time authentication setup
uv run alphaearth login --oauth --project-id your-project-id

# Step 2: Query available data
uv run alphaearth query \
  --point -122.4194 37.7749 \
  --date 2023

# Step 3: Download embeddings
uv run alphaearth download \
  --point -122.4194 37.7749 \
  --date 2023 \
  --output-dir ./sf_bay_area \
  --prefix sf_embeddings

# Step 4: Monitor download progress
uv run alphaearth status --running

# Step 5: Check when complete
uv run alphaearth status --completed

# Step 6: Download from Google Drive when ready
# Go to https://drive.google.com/ → "alphaearth_exports" folder
```

### Example 2: Multi-Year Protected Area Monitoring

```bash
# Create study area polygon in QGIS and save as area.gpkg

# Query multiple years at once
uv run alphaearth query \
  --geometry area.gpkg \
  --start-year 2020 \
  --end-year 2024

# Download all years (2020, 2021, 2022, 2023, 2024)
uv run alphaearth download \
  --geometry area.gpkg \
  --start-year 2020 \
  --end-year 2024 \
  --output-dir ./conservation_study \
  --prefix protected_area

# Monitor all exports
uv run alphaearth status
```

### Example 3: Oslo, Norway Analysis (Your Example)

```bash
# Authenticate once
uv run alphaearth login --oauth --project-id your-project-id

# Query Oslo location for 2020 and 2024
uv run alphaearth query \
  --point 10.8520131 59.9662727 \
  --start-year 2020 \
  --end-year 2024

# Download the data
uv run alphaearth download \
  --point 10.8520131 59.9662727 \
  --start-year 2020 \
  --end-year 2024 \
  --output-dir ./oslo_data \
  --prefix oslo_embeddings

# Check status periodically
uv run alphaearth status --running

# When complete, download from Google Drive
```

### Example 4: Batch Processing with Python

```python
import pandas as pd
from alphaearth import AlphaEarthClient
from pathlib import Path

# Load locations from CSV
locations = pd.read_csv("study_sites.csv")  # columns: name, lon, lat

# Initialize client
client = AlphaEarthClient()
client.authenticate()

# Process each location
for _, row in locations.iterrows():
    print(f"Processing {row['name']}...")

    # Query location
    query = client.filter_by_geometry([row["lon"], row["lat"]])
    query = query.filter_by_time("2023-01-01", "2023-12-31")

    # Download
    output_dir = Path(f"./data/{row['name']}")
    query.download(output_dir, f"{row['name']}_embeddings")

print("All exports initiated. Check status with: uv run alphaearth status")
```

## Troubleshooting

### Authentication Issues

**Problem**: "Authentication failed" or "Project not registered"

**Solutions**:

```bash
# Clear and re-authenticate
uv run alphaearth login --clear
uv run alphaearth login --oauth --project-id your-project-id

# Check if Earth Engine is enabled
# Go to Google Cloud Console → APIs & Services → Earth Engine API

# Verify registration status
# Visit https://code.earthengine.google.com/
```

**Common causes**:

- Earth Engine registration pending (wait 1-2 days)
- Earth Engine API not enabled in Google Cloud project
- Wrong project ID
- Expired OAuth tokens

### Browser Issues (Okular/PDF Viewer Opening)

**Problem**: PDF viewer opens instead of web browser during OAuth

**Solutions**:

```bash
# Set default browser
xdg-settings set default-web-browser firefox.desktop

# Or use service account instead (no browser needed)
uv run alphaearth login \
  --service-account-email your-service@project.iam.gserviceaccount.com \
  --private-key-file /path/to/key.json
```

### No Data Found

**Problem**: "No images found matching the query criteria"

**Possible causes and solutions**:

- **Location outside coverage**: Try a different location
- **Year not available**: Query different years with `--start-year 2017 --end-year 2024`
- **Ocean/water areas**: Dataset focuses on terrestrial surfaces
- **Coordinates swapped**: Use longitude first, then latitude

```bash
# Check what's available for your area
uv run alphaearth query \
  --point YOUR_LON YOUR_LAT \
  --start-year 2017 \
  --end-year 2024
```

### Export Failures

**Problem**: Export tasks fail or get stuck

**Solutions**:

```bash
# Check task status and error messages
uv run alphaearth status --completed

# Common fixes:
# 1. Verify Google Drive has space
# 2. Check Earth Engine quotas: https://code.earthengine.google.com/
# 3. Try smaller geographic areas
# 4. Use fewer years in time range
```

### Credential Issues Across Machines

**Problem**: Tool works on one machine but not another

**Solutions**:

```bash
# Option 1: Use service account (recommended)
uv run alphaearth login \
  --service-account-email EMAIL \
  --private-key-file /path/to/key.json

# Option 2: Re-authenticate on each machine
uv run alphaearth login --oauth --project-id your-project-id

# Option 3: Copy both .env file and ~/.config/earthengine/credentials
```

### Memory and Performance Issues

**Solutions**:

- Use smaller geographic areas
- Query fewer years at once
- Check Earth Engine compute quotas
- Monitor system memory usage

### Getting Help

```bash
# Command help
uv run alphaearth --help
uv run alphaearth COMMAND --help

# Verbose logging for debugging
uv run alphaearth --loglevel DEBUG COMMAND ...

# Check authentication and dataset info
uv run alphaearth info
```

## Tips and Best Practices

### For Efficient Usage

1. **Start Small**: Test with single points and years before large areas
1. **Use Status Command**: Monitor exports with `uv run alphaearth status --running`
1. **Query First**: Always run `query` before `download` to verify data availability
1. **Service Accounts**: Use for production/automated workflows
1. **Organize Downloads**: Use descriptive `--prefix` and `--output-dir` names

### For Large Datasets

1. **Break into Chunks**: Process large areas in smaller pieces
1. **Batch Years**: Download multiple years together when possible
1. **Monitor Quotas**: Check Google Earth Engine usage limits
1. **Plan Storage**: Each embedding file is ~4 bytes per pixel per band

### Security

1. **Never Commit Credentials**: `.env` file is in `.gitignore`
1. **Secure Service Accounts**: Store JSON keys in secure locations
1. **Use Project-Specific Service Accounts**: Don't reuse across projects
1. **Regular Rotation**: Rotate service account keys periodically

## Technical Reference

### Dataset Details

- **Source**: Sentinel-2 and Landsat imagery processed by Google DeepMind AlphaEarth model
- **Processing**: Advanced foundation model creating semantic embeddings
- **Coverage**: Global terrestrial surfaces and shallow water areas
- **Resolution**: 10m spatial, annual temporal
- **Quality**: Analysis-ready, cloud-masked, atmospherically corrected

### Dependencies

Core dependencies managed by `uv`:

- `earthengine-api>=1.6.1`: Google Earth Engine Python API
- `geopandas>=1.1.1`: Geospatial data processing
- `click>=8.2.1`: Command-line interface framework
- `loguru>=0.7.3`: Structured logging
- `python-dotenv>=1.1.1`: Environment variable management
- `httpx>=0.28.1`: HTTP client
- `numpy>=2.3.2`: Numerical computing
- `rasterio>=1.4.3`: Raster data I/O

### Development Dependencies

- `pytest>=8.4.1`: Testing framework
- `pytest-cov>=6.2.1`: Coverage reporting
- `coverage>=7.10.1`: Coverage analysis
- `pre-commit`: Code quality hooks

### Testing

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=alphaearth tests/

# Run specific test file
uv run pytest tests/test_cli.py -v

# Run tests for specific functionality
uv run pytest tests/ -k "test_authentication"
```

### Code Quality

```bash
# Run all pre-commit hooks
uv run pre-commit run --all-files

# Check type hints
uv run mypy alphaearth/

# Format code
uv run ruff format alphaearth/

# Lint code
uv run ruff check alphaearth/
```

## Links and Resources

### Official Documentation

- [AlphaEarth Dataset Documentation](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL)
- [Google Earth Engine](https://earthengine.google.com/)
- [Google DeepMind Blog Post](https://deepmind.google/discover/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/)

### Research and Papers

- [AlphaEarth Foundations Paper](https://arxiv.org/abs/2507.22291)
- [Google Earth Engine Documentation](https://developers.google.com/earth-engine/)

### Tools and Setup

- [Google Cloud Console](https://console.cloud.google.com/)
- [Earth Engine Code Editor](https://code.earthengine.google.com/)
- [UV Package Manager](https://github.com/astral-sh/uv)

This comprehensive tool provides everything needed to access and analyze Google's AlphaEarth satellite embedding dataset efficiently and reliably.
