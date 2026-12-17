# MSPC - Microsoft Planetary Computer CLI Tool

A comprehensive command-line interface for accessing and downloading geospatial data from Microsoft Planetary Computer using STAC (SpatioTemporal Asset Catalog) APIs.

## Purpose

MSPC provides a unified interface to discover, query, and download satellite imagery and geospatial datasets from Microsoft's Planetary Computer catalog. It replaces complex API interactions with simple command-line operations, making Earth observation data accessible to researchers, developers, and analysts.

**Key Capabilities:**

- **Dataset Discovery**: Search through 100+ collections of satellite imagery and geospatial data
- **Spatial/Temporal Filtering**: Query data by location, time range, and other criteria
- **Parallel Downloads**: Efficiently download large datasets with progress tracking
- **Public Access**: Most data requires no authentication and is freely available

## Quick Start

```bash
# Discover available datasets
uv run mspc search --keyword sentinel

# Get detailed information about a collection
uv run mspc info --collection sentinel-2-l2a

# Query available data for a location
uv run mspc query --collection sentinel-2-l2a --point 10.75 59.91 --date 2024-06-15

# Download satellite imagery
uv run mspc download --collection sentinel-2-l2a --point 10.75 59.91 --date 2024-06-15 --assets B04,B03,B02
```

## Commands Reference

### 1. `mspc search` - Discover Datasets

Find available collections in the Microsoft Planetary Computer catalog.

```bash
# List all available collections (shows up to 999 by default)
uv run mspc search

# Limit the number of results
uv run mspc search --limit 5

# Search by keyword
uv run mspc search --keyword sentinel
uv run mspc search --keyword climate
uv run mspc search --keyword landsat

# Filter by data type
uv run mspc search --type optical      # Optical satellite imagery
uv run mspc search --type sar          # Synthetic Aperture Radar
uv run mspc search --type climate      # Climate and weather data
uv run mspc search --type elevation    # Digital elevation models

# Include license information
uv run mspc search --keyword "land cover" --show-license





```

**Example Output:**

```
Found 150+ collections:

1. sentinel-2-l2a <
   Sentinel-2 Level-2A Surface Reflectance
   Keywords: optical, satellite, ESA, Copernicus
   Time Range: 2017 - present

2. landsat-c2-l2 <
   Landsat Collection 2 Level-2 Science Products
   Keywords: optical, satellite, USGS, Landsat
   Time Range: 1972 - present
```

### 2. `mspc info` - Collection Information

Get detailed metadata about specific collections.

```bash
# Basic collection information (fast)
uv run mspc info --collection sentinel-2-l2a
uv run mspc info --collection esa-worldcover

# SAR data collection info
uv run mspc info --collection sentinel-1-rtc

# Include sample item data (slower for large collections)
uv run mspc info --collection sentinel-2-l2a --sample-items

# General endpoint information
uv run mspc info
```

**What you'll see:**

- Collection title and description
- License and access information (\< public, = login required)
- Temporal extent (data availability dates)
- Spatial extent (geographic coverage)
- Available assets (data bands/files)
- Sample item information (when requested)

### 3. `mspc query` - Preview Available Data

Search and preview data without downloading to understand what's available.

```bash
# Query by point location
uv run mspc query --collection sentinel-2-l2a --point 10.75 59.91 --limit 5

# Query by date range
uv run mspc query --collection landsat-c2-l2 --point -122.4 37.8 --start-date 2024-01-01 --end-date 2024-03-31

# Query SAR data with date range
uv run mspc query --collection sentinel-1-rtc --point 10 59 --start-date 2025-08-01 --end-date 2025-08-30

# Query specific date
uv run mspc query --collection sentinel-2-l2a --point 0 51.5 --date 2024-06-16

# Query SAR data for single date
uv run mspc query --collection sentinel-1-rtc --point 10 59 --date 2025-08-05

# Query with geometry file (TODO: BUGFIX is needed - this command fails with an error)
# uv run mspc query --collection modis-13q1-061 --geometry study_area.gpkg --start-date 2024-01-01

# Filter by cloud cover
uv run mspc query --collection sentinel-2-l2a --point -104.99 39.74 --cloud-cover 10 --date 2024-07-01

# Verbose output with detailed information
uv run mspc query --collection sentinel-2-l2a --point 10.75 59.91 --date 2024-06-15 --verbose
```

**Supported Geometry Formats:**

- **Point coordinates**: `--point longitude latitude`
- **Geometry files**: `--geometry path/to/file.gpkg` (GeoPackage, Shapefile, GeoJSON)

**Time Filtering:**

- **Single date**: `--date 2024-06-15`
- **Date range**: `--start-date 2024-01-01 --end-date 2024-03-31`
- **Date formats**: YYYY-MM-DD

### 4. `mspc download` - Download Data

Download satellite imagery and geospatial data with comprehensive filtering options.

```bash
# Basic download by point and date
uv run mspc download --collection sentinel-2-l2a --point 10.75 59.91 --date 2024-06-15

# Download SAR data for specific location and date
uv run mspc download --collection sentinel-1-rtc --point 10 59 --date 2025-08-05

# Download specific bands/assets
uv run mspc download --collection sentinel-2-l2a --point 10.75 59.91 --date 2024-06-15 --assets B04,B03,B02

# Download with geometry file (TODO: BUGFIX is needed - this command fails with an error)
# uv run mspc download --collection landsat-c2-l2 --geometry study_area.gpkg --start-date 2024-01-01 --end-date 2024-12-31

# Parallel downloads with custom settings
uv run mspc download --collection sentinel-2-l2a --point 0 51.5 --date 2024-06-16 --parallel 8 --output-dir /data/satellite

# Preview without downloading (dry run)
uv run mspc download --collection modis-13Q1-061 --point -104.99 39.74 --date 2024-06-15 --dry-run

# Preview SAR download (recommended before actual download)
uv run mspc download --collection sentinel-1-rtc --point 10 59 --date 2025-08-05 --dry-run

# Custom naming and location
uv run mspc download --collection sentinel-2-l2a --point -122.4 37.8 --start-date 2024-07-01 --end-date 2024-07-07 --location-name san_francisco

# Filter by cloud cover
uv run mspc download --collection sentinel-2-l2a --point -104.99 39.74 --cloud-cover 80 --start-date 2024-07-01 --end-date 2024-07-07

# Download control options
uv run mspc download --collection sentinel-2-l2a --point -104.99 39.74 --start-date 2024-07-01 --end-date 2024-07-07 --overwrite
uv run mspc download --collection sentinel-2-l2a --point -104.99 39.74 --start-date 2024-07-01 --end-date 2024-07-07 --skip-existing --no-resume
uv run mspc download --collection sentinel-2-l2a --point -104.99 39.74 --start-date 2024-07-01 --end-date 2024-07-07 --no-resume
```

**Download Options:**

- **Output formats**: `geotiff` (default), `zarr`, `netcdf`
- **Parallel workers**: `--parallel 1-16` (default: 4)
- **Cloud cover**: `--cloud-cover 0-100` (percentage threshold)
- **Item limits**: `--limit N` (maximum items to download)
- **Custom output**: `--output-dir`, `--location-name`

**Download Control Options:**

- **`--overwrite`**: Force redownload of existing files (ignores file size)
- **`--resume`** (default): Enable smart resume for interrupted downloads with verification
- **`--no-resume`**: Disable resume, always download from beginning
- **`--skip-existing`**: Skip files that already exist with size verification (conflicts with `--resume`)

**File Naming Convention:**

```
{collection}_{date}_{location}_{item_id}_{asset}.tif

Example:
sentinel-2-l2a_20240615_oslo_S2A_MSIL2A_20240615T103031_B04.tif
```

### 5. `mspc status` - Download Status

Check the status of your downloads and local file inventory.

```bash
# Check default downloads directory
uv run mspc status

# Check specific directory
uv run mspc status --download-dir /data/satellite

# Filter by status type
uv run mspc status --completed
uv run mspc status --running
uv run mspc status --failed
```

**Status Information:**

- Total files and disk usage
- Downloads organized by collection
- Recent file timestamps
- File size summaries

### 6. `mspc metadata` - Detailed Collection Metadata

Get comprehensive metadata for collections including technical specifications.

```bash
# Detailed collection metadata
uv run mspc metadata sentinel-2-l2a

# Include more sample items
uv run mspc metadata sentinel-2-l2a --sample-items 10

# Export metadata
uv run mspc metadata landsat-c2-l2 --export json
uv run mspc metadata modis-13q1-061 --export csv
uv run mspc metadata terraclimate --export yaml
```

**Metadata Includes:**

- Complete collection description
- All available assets with descriptions
- Technical specifications (resolution, bands, etc.)
- License and usage information
- Temporal and spatial coverage
- Sample item properties
- Provider information

### 7. `mspc login` - Authentication

Handle authentication for future private collections.

```bash
# Check authentication status
uv run mspc login

# Clear stored credentials
uv run mspc login --clear
```

*Note: Most Microsoft Planetary Computer data is publicly accessible and doesn't require authentication.*

### 8. `mspc discover` - Catalog Structure Discovery

Discover collections using recursive catalog traversal for nested STAC structures that may not be accessible via standard API endpoints.

```bash
# Discover nested catalog collections
uv run mspc discover

# Search for specific collections in nested catalogs
uv run mspc discover --keyword climate

# Show full catalog structure
uv run mspc discover --show-structure

# Limit results for faster discovery
uv run mspc discover --limit 50

# Use with custom STAC endpoints
uv run mspc --endpoint https://earthengine-stac.storage.googleapis.com/catalog/catalog.json discover
```

**Emoji Legend:**

The discover command displays collections with emoji indicators to help identify data types and access methods:

**Collection Availability:**

- 💾 = Direct download available
- 🌍 = Microsoft Planetary Computer access
- ⚙️ = Google Earth Engine access only
- 💾⚙️ = Both direct download and GEE access
- 🌍⚙️ = Both MPC and GEE access
- ❓ = Download availability unknown
- ⚠️ = Deprecated collection

**Link Categories:**

- 📦 = Archive files (.zip downloads)
- 📚 = Documentation (PDFs, guides, specifications, white papers)
- 📜 = License and policy information
- 🔗 = Citation and DOI links

**Example Output:**

```
📁 root
  📖 🌍 sentinel-2-l2a: Sentinel-2 Level-2A Surface Reflectance
          📜 License terms (https://example.com/license)
          📚 User guide (https://example.com/docs.pdf)
          🔗 Citation (https://doi.org/10.1000/example)
          📦 Sample data (https://example.com/samples.zip)
```

**Use Cases:**

- **Nested catalogs**: Discovery of collections in hierarchical STAC structures
- **Alternative endpoints**: Exploring non-standard STAC implementations
- **Collection browsing**: Understanding catalog organization and structure
- **Research workflows**: Finding specialized datasets not in main collection lists

## Detailed Command Examples

### Working with SAR Data (Sentinel-1 RTC)

Synthetic Aperture Radar (SAR) data provides all-weather, day-and-night imaging capabilities. The Sentinel-1 RTC collection provides radiometrically terrain-corrected data ready for analysis.

```bash
# Get detailed information about Sentinel-1 RTC collection
uv run mspc info --collection sentinel-1-rtc

# Query SAR data for a specific location over a month
uv run mspc query --collection sentinel-1-rtc --point 10 59 --start-date 2025-08-01 --end-date 2025-08-30

# Query SAR data for a single date (typically returns 2 items - ascending/descending passes)
uv run mspc query --collection sentinel-1-rtc --point 10 59 --date 2025-08-05

# Preview SAR download (shows ~4 assets per item: VV, VH polarizations + metadata)
uv run mspc download --collection sentinel-1-rtc --point 10 59 --date 2025-08-05 --dry-run

# Download SAR data (actual download)
uv run mspc download --collection sentinel-1-rtc --point 10 59 --date 2025-08-05
```

**Expected Results:**

- **Info command**: Shows SAR collection metadata, CC-BY-4.0 license, global coverage since 2014
- **Query with date range**: Returns ~11 items covering different satellite passes
- **Query single date**: Returns 2 items (morning and evening passes)
- **Download preview**: Shows 2 items with 4 assets each (VV, VH polarizations plus ancillary data)
- **Actual download**: Downloads ~8 files total (4 assets × 2 items)

**SAR Data Characteristics:**

- **Polarizations**: VV (vertical transmit, vertical receive) and VH (vertical transmit, horizontal receive)
- **Temporal coverage**: Multiple passes per day (ascending/descending orbits)
- **Weather independent**: Works through clouds, rain, and at night
- **File format**: Cloud-optimized GeoTIFF with terrain correction applied

### Advanced Download Control

The download command provides sophisticated control over how files are handled when they already exist or are partially downloaded.

```bash
# Force overwrite existing files (useful for corrupted downloads)
uv run mspc download --collection sentinel-2-l2a --point 10.75 59.91 --start-date 2024-07-01 --end-date 2024-07-07 --overwrite

# Skip existing files with size verification (efficient for large batches)
uv run mspc download --collection landsat-c2-l2 --geometry study_area.gpkg --start-date 2024-01-01 --end-date 2024-12-31 --skip-existing --no-resume

# Disable smart resume (always download from beginning)
uv run mspc download --collection sentinel-2-l2a --point 10.75 59.91 --start-date 2024-07-01 --end-date 2024-07-07 --no-resume
```

**Smart Resume Behavior:**

- **File size verification**: Compares local vs remote file sizes via HEAD requests
- **Intelligent resume**: Files \<10% downloaded restart from beginning, ≥10% use verification
- **Byte-level verification**: Downloads last 1000 bytes of partial file for integrity check
- **Server compatibility**: Gracefully handles servers that don't support partial downloads
- **Error handling**: Clear messages for size mismatches and verification failures

**Download Control Modes:**

| Option            | Behavior                                | Use Case                                |
| ----------------- | --------------------------------------- | --------------------------------------- |
| Default (resume)  | Smart resume with verification          | Interrupted downloads, network issues   |
| `--overwrite`     | Always redownload                       | Corrupted files, force refresh          |
| `--skip-existing` | Skip if size matches, error if mismatch | Large batch downloads, avoid duplicates |
| `--no-resume`     | Always start from beginning             | Simple downloads, server compatibility  |

## Common Use Cases

### 1. **Satellite Imagery Analysis**

```bash
# Find recent Sentinel-2 imagery for your study area
uv run mspc query --collection sentinel-2-l2a --point -104.99 39.74 --cloud-cover 10 --limit 10

# Download RGB bands for visualization
uv run mspc download --collection sentinel-2-l2a --point -104.99 39.74 --date 2024-06-15 --assets B04,B03,B02 --location-name denver
```

### 2. **Time Series Analysis**

```bash
# Find all available data for a location over time
uv run mspc query --collection landsat-c2-l2 --point -95.7 39.1 --start-date 2023-01-01 --end-date 2024-12-31

# Download annual time series
uv run mspc download --collection landsat-c2-l2 --geometry kansas_field.gpkg --start-date 2023-01-01 --end-date 2024-12-31 --cloud-cover 15
```

### 3. **Large Area Processing**

```bash
# Preview data availability for large geometry
uv run mspc query --collection sentinel-1-grd --geometry large_watershed.gpkg --start-date 2024-01-01 --verbose

# Download with high parallelism
uv run mspc download --collection sentinel-1-grd --geometry large_watershed.gpkg --start-date 2024-01-01 --parallel 12
```

### 4. **Climate Data Access**

```bash
# Discover climate datasets
uv run mspc search --type climate --show-license

# Download climate variables
uv run mspc download --collection terraclimate --point -104.99 39.74 --start-date 2023-01-01 --end-date 2023-12-31
```

## Global Options

All commands support these global options:

```bash
# Logging configuration
uv run mspc --loglevel DEBUG search --keyword sentinel
uv run mspc --logfile mspc.log download --collection sentinel-2-l2a --point 0 0

# Custom endpoint
uv run mspc --endpoint https://custom-stac.example.com/v1 search
```

**Log Levels**: `DEBUG`, `INFO`, `WARNING`, `ERROR`

## Multiple STAC Provider Support

MSPC supports multiple STAC API providers with automatic provider detection based on the endpoint URL. The system uses provider-specific authentication when needed.

### Microsoft Planetary Computer (Default)

The default provider with SAS token authentication for accessing Azure Blob Storage data.

```bash
# Default - Microsoft Planetary Computer
uv run mspc search --keyword sentinel-2-l2a
uv run mspc query --collection sentinel-2-l2a --point 10.75 59.91 --date 2024-07-15
uv run mspc download --collection sentinel-2-l2a --point 10.75 59.91 --date 2024-07-15 --assets thumbnail
```

### USGS Astrogeology (Planetary Data)

Public access to Mars, Moon, and planetary data without authentication.

```bash
# USGS Astrogeology - Mars and planetary data
uv run mspc --endpoint https://stac.astrogeology.usgs.gov/api/ search --keyword mro

# Query Mars Reconnaissance Orbiter HiRISE data
uv run mspc --endpoint https://stac.astrogeology.usgs.gov/api/ query --collection mro_hirise_socet_dtms --point 0 0 --start-date 2024-01-01 --end-date 2024-01-07

# Download Mars DTM data
uv run mspc --endpoint https://stac.astrogeology.usgs.gov/api/ download --collection mro_hirise_socet_dtms --point 0 0 --assets thumbnail --limit 1 --dry-run

# Get info about Mars collections
uv run mspc --endpoint https://stac.astrogeology.usgs.gov/api/ info --collection mro_hirise_socet_dtms

# Lunar data from Lunar Reconnaissance Orbiter
uv run mspc --endpoint https://stac.astrogeology.usgs.gov/api/ query --collection lunar_orbiter_laser_altimeter --point 0 0
```

### Generic STAC APIs

Any STAC-compliant API can be used with the `--endpoint` flag. The system automatically detects the provider type.

```bash
# Any public STAC API
uv run mspc --endpoint https://your-stac-api.example.com/v1 search

# Earth Search (AWS)
uv run mspc --endpoint https://earth-search.aws.element84.com/v1 search --keyword landsat

# Custom STAC catalog
uv run mspc --endpoint https://custom.stac.catalog/api search --keyword satellite
```

### Provider Detection

MSPC automatically detects the appropriate provider based on the endpoint:

- **Microsoft Planetary Computer**: `planetarycomputer.microsoft.com` → SAS token signing
- **USGS Astrogeology**: `stac.astrogeology.usgs.gov` → No authentication needed
- **Other endpoints**: Generic provider → No authentication applied

```bash
# These commands automatically use the correct provider
uv run mspc search  # Uses Microsoft Planetary Computer provider
uv run mspc --endpoint https://stac.astrogeology.usgs.gov/api/ search  # Uses Generic provider
```

## Popular Collections

| Collection ID    | Description                             | Type       | Time Range   |
| ---------------- | --------------------------------------- | ---------- | ------------ |
| `sentinel-2-l2a` | Sentinel-2 Level-2A Surface Reflectance | Optical    | 2017-present |
| `landsat-c2-l2`  | Landsat Collection 2 Level-2            | Optical    | 1972-present |
| `sentinel-1-grd` | Sentinel-1 Ground Range Detected        | SAR/Radar  | 2014-present |
| `modis-13q1-061` | MODIS Vegetation Indices 16-Day Global  | Optical    | 2000-present |
| `terraclimate`   | TerraClimate Monthly Climate Data       | Climate    | 1958-2019    |
| `esa-worldcover` | ESA WorldCover Land Cover               | Land Cover | 2020-2021    |
| `nasadem`        | NASA Digital Elevation Model            | Elevation  | Static       |
| `naip`           | National Agriculture Imagery Program    | Aerial     | 2003-present |

### USGS Astrogeology Collections (Planetary Data)

Access with: `uv run mspc --endpoint https://stac.astrogeology.usgs.gov/api/`

| Collection ID                          | Description                               | Target | Time Range   |
| -------------------------------------- | ----------------------------------------- | ------ | ------------ |
| `mro_hirise_socet_dtms`                | Mars Reconnaissance Orbiter HiRISE DTMs   | Mars   | 2006-present |
| `mro_ctx_controlled_usgs_dtms`         | Mars Reconnaissance Orbiter CTX DTMs      | Mars   | 2006-present |
| `mro_hirise_uncontrolled_observations` | Mars Reconnaissance Orbiter HiRISE Images | Mars   | 2006-present |
| `lunar_orbiter_laser_altimeter`        | Lunar Reconnaissance Orbiter LOLA DEMs    | Moon   | 2009-present |
| `themis_v12_daytime_ir`                | Mars Odyssey THEMIS Daytime IR Images     | Mars   | 2002-present |

## Tips and Best Practices

### Performance

- Use `uv run mspc info --collection <id>` (without `--sample-items`) for fast metadata lookup
- Start with `uv run mspc query` to preview data before downloading
- Use `--dry-run` to test download parameters
- Increase `--parallel` workers for faster downloads of multiple files

### Spatial Queries

- **Point queries** are fastest: `--point lon lat`
- **Small geometries** work well: `--geometry small_area.gpkg`
- **Large geometries** may require more processing time

### Temporal Filtering

- **Specific dates** return fewer, more targeted results
- **Seasonal queries** help avoid cloudy periods
- **Cloud cover filtering** improves data quality

### Data Management

- Use descriptive `--location-name` for organized file naming
- Set `--output-dir` to organize downloads by project
- Use `uv run mspc status` to monitor disk usage

## Error Handling

Common issues and solutions:

```bash
# Collection not found
uv run mspc info --collection invalid-name
# Solution: Use 'uv run mspc search --keyword <term>' to find correct collection ID

# No data found for query
uv run mspc query --collection sentinel-2-l2a --point 0 0 --date 1990-01-01
# Solution: Check temporal extent with 'uv run mspc info --collection <id>'

# Large geometry timeout
uv run mspc query --collection sentinel-2-l2a --geometry huge_area.gpkg
# Solution: Use smaller geometries or point queries

# Download issues
uv run mspc download --collection sentinel-2-l2a --point 10 59 --date 2024-06-15
# Error: Size mismatch for file.tif: local=1000000 bytes, remote=2000000 bytes
# Solution: Use --overwrite to force redownload or check disk space

# Partial download verification failed
uv run mspc download --collection landsat-c2-l2 --point -95 40 --date 2024-01-01
# Warning: Partial download verification failed, restarting from beginning
# Solution: Network issues or server changes, download will restart automatically

# Server doesn't support resume
uv run mspc download --collection modis-13q1-061 --point 0 0 --date 2024-06-15
# Warning: Server doesn't support resume, restarting download
# Solution: Use --no-resume for servers without range request support
```
