# CLMS Download Tool - Comprehensive Review

The CLMS Download tool is a powerful command-line utility for accessing and downloading land monitoring datasets from the Copernicus Land Monitoring Service (CLMS). It provides an efficient way to search, query, and retrieve various Earth observation products covering Europe and global regions.

## Available Datasets

### High Resolution Vegetation Phenology and Productivity (10m, Europe)

- **Season Maximum Value** (2017-present): Peak vegetation index values during the growing season
- **Season Amplitude** (2017-present): Difference between maximum and minimum vegetation values
- **Season Length** (2017-present): Number of days in the growing season
- **Start of Season Date & Value** (2017-present): When vegetation season begins
- **End of Season Date & Value** (2017-present): When vegetation season ends
- **Total Productivity** (2017-present): Cumulative productivity over the growing season
- **Seasonal Productivity** (2017-present): Productivity during specific season periods
- **Green-up Slope** (2017-present): Rate of vegetation green-up
- **Green-down Slope** (2017-present): Rate of vegetation senescence
- **Vegetation Indices Quality Flag** (2016-2024): Quality indicators for data screening

### Global Vegetation Indices

#### NDVI (Normalized Difference Vegetation Index)

- **1km Resolution**:
  - Version 2: 1998-2020
  - Version 3: 1999-2020
- **300m Resolution**:
  - Version 1: 2014-2020
  - Version 2: 2020-present

#### Fraction of Green Vegetation Cover

- **1km Resolution**:
  - Version 1: 1999-2020
  - Version 2: 1999-2020
- **300m Resolution**: 2014-present

#### Long-term and Short-term Statistics

- Available for various vegetation indices at different resolutions

### Land Cover Datasets

- **Global Land Cover 100m** (2015-2019): Comprehensive land cover classification
- **Global Land Cover 10m** (2020-present): High-resolution global coverage (beta)
- **CORINE Land Cover** (2018): European land cover inventory (100m)
- **Urban Atlas** (2006, 2012, 2018): Detailed urban land use for European cities
- **Natura2000 (N2K)**: Land cover for protected areas
- **Coastal Zones**: Land cover for European coastal areas
- **Riparian Zones**: Land cover for river buffer zones
- **Hot Spots**: Land cover change monitoring in biodiversity hotspots

### Other Products

- **Global Vegetation Phenology Parameters** (300m, 2023-present)
- **Quality Flags** for various products
- **Water Bodies** datasets
- **Imperviousness** products
- **Forest** products

## Usage Examples

### Searching for Datasets

Search for vegetation-related datasets:

```bash
clms-query find -s "vegetation" --display-urls 5
```

Search for datasets available in Norway:

```bash
clms-query find --country NO -s "land cover"
```

Search for NDVI products:

```bash
clms-query find -s "NDVI"
```

### Querying Specific Datasets

Query a dataset with spatial and temporal filters:

```bash
clms-query query "e7c6e4bc671e4c9f9a3560b0c2c19537" \
  -o vegetation_norway.gpkg \
  --country NO \
  --start-date "2020-01-01" \
  --end-date "2023-12-31"
```

Query using a bounding box:

```bash
clms-query query "dataset_uid_here" \
  -o output.gpkg \
  --bbox "4.5,57.5,31.5,71.5" \
  --display-urls 10
```

Query global land cover for a specific region:

```bash
clms-query query "global_land_cover_100m_uid" \
  -o landcover.gpkg \
  --bbox "-10,35,30,70" \
  --start-date "2019-01-01"
```

### Downloading Data

Download all data from a geopackage:

```bash
clms-download vegetation_norway.gpkg -o ./downloads
```

Download with concurrent connections:

```bash
clms-download landcover.gpkg -o ./output --max-concurrent 5
```

### Complete Workflow Example

1. Find NDVI datasets:

```bash
clms-query find -s "NDVI 300m"
```

2. Query specific NDVI dataset for France:

```bash
clms-query query "ndvi_300m_v2_uid" \
  -o france_ndvi.gpkg \
  --country FR \
  --start-date "2022-01-01" \
  --end-date "2022-12-31"
```

3. Download the data:

```bash
clms-download france_ndvi.gpkg -o ./france_ndvi_data --max-concurrent 3
```

## Key Features

### Data Access Methods

- **Direct HTTP/HTTPS downloads** from VITO servers
- **WEKEO platform integration** for on-demand processing
- **CLMS API access** for programmatic data retrieval
- **Streaming services** (WMS/WMTS) for visualization

### Filtering Capabilities

- **Spatial filtering**: By country codes or bounding boxes
- **Temporal filtering**: By date ranges
- **Format selection**: GeoTIFF, NetCDF, Vector formats
- **Resolution selection**: Multiple resolution options where available

### Advanced Functionality

- **Authentication handling**: Automatic JWT token management
- **Progress tracking**: Real-time download progress with size estimation
- **Resume capability**: Restart interrupted downloads
- **Caching**: Intelligent HTTP caching to minimize API calls
- **Concurrent downloads**: Parallel download support for faster data retrieval
- **Metadata storage**: Organized metadata in GeoPackage format

### Output Formats

- **Raster data**: GeoTIFF, NetCDF
- **Vector data**: GeoPackage, Shapefile
- **Metadata**: JSON, XML
- **Preview**: PNG quicklooks where available
