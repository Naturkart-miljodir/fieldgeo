# Norwegian Nature Map (Naturkart)

This repository contains code and configuration for automated nature mapping across Norwegian mountain, lowland, and marine areas using remote sensing data and predictive modelling.

For **terrestrial areas** (Naturkart Fjell and Naturkart Lavland), the models classify nature types at the main type level according to [NiN 3.0](https://artsdatabanken.no/naturtyper/natur-i-norge/NIN-3.0-T-C-PE-NA).

For **marine areas** (Naturkart Marint), the models produce habitat maps based on drone, airbrone and satellite imagery. These habitat maps are subsequently used by [nkm-niva](https://github.com/naturkart-miljodir/nkm-niva) to classify marine nature types at the main type level according to [NiN 3.0](https://artsdatabanken.no/naturtyper/natur-i-norge/NIN-3.0-T-C-PE-NA-MB-NA-M).

### Related repositories

- **[github.com/naturkart-miljodir/nkm-seabee-ai](https://github.com/Naturkart-miljodir/nkm-seabee-ai)**: AI-based semantic segmentation of drone imagery to produce habitat maps used as training data for satellite-based habitat mapping.
- **[github.com/naturkart-miljodir/nkm-niva](https://github.com/Naturkart-miljodir/nkm-niva)**: Predictive modelling using environmental variables, satellite-derived habitat maps, and directly mapped datasets to classify marine nature types at the main type level according to NiN 3.0.

### Releases

#### v1.0.0 – Naturkart Fjell, Naturkart Lavland and Naturkart Marint Habitat Maps 2026

- **Delivery date:** December 2026
- **Code delivery:** [GitHub Release v1.0.0](https://github.com/Naturkart-miljodir/nk-fieldgeo/releases/tag/v1.0.0)
- **Report and Data delivery:** [Report and maps](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/)

#### v0.1.0 – 2025 delivery (temporary)

- **Code delivery:** [tag v0.1.0](https://github.com/Naturkart-miljodir/nk-fieldgeo/tree/v0.1.0); the same code is now in `delivery-2025/`.

### Resulting Products

_List the main resulting datasetts, applications, or other products resulting from this project._

| Product | Description | URL |
| ------- | ----------- | --- |
|         |             |     |

### Repository Structure

The 2026 delivery is the two project folders in the root. Each is its own uv project with its own README, command-line
tool, models and example data. The 2025 delivery is kept in `delivery-2025/`.

```text
nk-fieldgeo/
├── naturkart-fjell-lavland/   NiN main types for fjell and lavland (naturkart)
├── naturkart-marint/          marine habitat maps from airborne green lidar and Sentinel-2,
│                              helofytter and littoral basins (marinkart)
├── delivery-2025/             the 2025 delivery, kept for reference, not maintained
│   ├── alphaearth-downloader/
│   ├── cdse-download/
│   ├── clms-download/
│   ├── fiftyone_tools/
│   ├── GEOML/
│   ├── mspc/
│   ├── NIN/
│   └── OBIA/
└── README.md
```

## Prerequisites

_Document all prerequisites needed to run the analysis and reproduce the results. Complete the relevant sections below and remove any sections that do not apply._

- **Hardware:**
  - **OS:** [name, version/build]
  - **Memory (RAM):** [total GB, speed]
  - **CPU:** [model, total cores/threads]
  - **GPU:** [model, VRAM, driver/CUDA]
  - **Storage:** [type, size]
  - **Performance:** _Preferably specify expected runtime or benchmark tests for the analyses._
- **Runtime environment:**
  - **Container:** _Dockerfile, docker compose, and other relevant config files._
  - **Local PC:** _OS and version/build, key system dependencies (e.g., GDAL), and any other dependencies required by Python/R packages._
  - **Databricks:** _Databricks Runtime version, any cluster init scripts, or policy requirements._
  - **Other runtime environments:** _Describe relevant configurations and system requirements._
- **Software:**
  - [Software (version ≥ x.x)]
  - _Document all required software dependencies and versions (QGIS, ArcGIS Pro, E-cognition, FME, etc.)._
- **AI tools:**
  - [AI tool (model + version ≥ x.x)]
  - _Document all AI tools and versions used (ChatGPT, Claude, etc.)._
  - _Include all relevant instruction files (e.g., `AGENTS.md` or `CLAUDE.md`) in the repository._
  - _Briefly describe how the AI tools were used (e.g., documentation, analysis, code generation)._
- **Programming languages:**
  - [Programming language (version ≥ x.x)]
  - _Document all programming languages and versions used (Python, R, SQL, etc.)._
- **Analysis environment definition:**
  - All required packages, dependencies, and versions must be specified in an environment file stored in the repository.
  - The environment file must be sufficient to recreate the analysis environment without manual installation or manual package/version specification.
  - `renv.lock` (_recommended for R_), `pyproject.toml` (_recommended for Python_), `environment.yml`, `pixi.toml`, or `requirements.txt`.

  **R environment:**
  - We recommend using `renv` to manage packages and dependencies.
  - Any system dependencies required to build or run packages (e.g., GDAL, PROJ, and GEOS for geospatial packages) must be documented.
  - If installing system dependencies requires dedicated commands, we recommend including a script (e.g., `.sh`) that documents the installation steps.
  - R version must be >4.4.

  **Python environment:**
  - We recommend using `uv` as the package manager and defining the environment in `pyproject.toml`.
  - If conda support is required, we recommend using `pixi`.
  - See the [uv-demo](https://github.com/miljodirektoratet/uv-demo) repository for recommended practices for Python development and reproducible environments.
  - Python version must be >3.11.

  **ArcPy environment:**
  - For analyses using ArcPy, ArcGIS Pro's conda environment is recommended.
  - The environment should be exported to an `environment.yml` file stored in the repository.
  - See [gis-utils-public](https://github.com/miljodirektoratet/gis-utils-public) for recommended practices for ArcPy development and reproducible environments.

## Installation

Needs [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com/). The rasters, point clouds and models are
stored in Git LFS: 1.05 GB for naturkart-fjell-lavland and 0.81 GB for naturkart-marint (delivery-2025 has none).
Clone without them, then fetch only the folder you need, from inside that folder:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Naturkart-miljodir/nk-fieldgeo.git
cd nk-fieldgeo
git lfs install

# Naturkart Fjell and Lavland (command: naturkart)
cd naturkart-fjell-lavland
git lfs pull --include="naturkart-fjell-lavland/**"
uv sync
uv run naturkart --help

# Naturkart Marint (command: marinkart)
cd ../naturkart-marint
git lfs pull --include="naturkart-marint/**"
uv sync
uv run marinkart --help
```

The `--include` path is always written from the repository root, wherever the command runs. A plain `git clone`
(without `GIT_LFS_SKIP_SMUDGE=1`) downloads the large files of both folders. Each folder is its own uv project:
run its commands from inside it. The pipeline and the example data are described in
[naturkart-fjell-lavland/README.md](naturkart-fjell-lavland/README.md) and
[naturkart-marint/README.md](naturkart-marint/README.md).

## Development Workflow

_Provide instructions for the typical development workflow here (e.g. in which order to run scripts, how to test changes and how to make contributions)._

For the 2026 delivery, see the READMEs of [naturkart-fjell-lavland](naturkart-fjell-lavland/README.md) and
[naturkart-marint](naturkart-marint/README.md). The tools described below are the 2025 delivery, now in
[delivery-2025/](delivery-2025/).

### Downloaders

#### Google Earth Engine downloader (alphaearth-downloader)
Downloads and prepares AlphaEarth satellite embeddings, which are 64-band foundation model features used as input to both the OBIA and DL pipelines.

#### Copernicus Land Monitoring Service downloader (clms-download)
Downloads Sentinel-2-derived biophysical features (TPROD, SPROD, SOSV, AMPL). These were part of earlier model iterations but were dropped after AlphaEarth was integrated.

#### Copernicus Data Space Ecosystem downloader (cdse-download)
Downloads raw Sentinel-2 imagery. Handcrafted S2 features were initially part of the pipeline but were superseded by AlphaEarth. Some manually derived S2 features (e.g. snow season length) may still be reintroduced in later iterations. Can also be used to download Copernicus Contributing Missions (CCM) Optic data. For any Miljødirektoratet’s projects, access to CCM Optic data can be gained by sending an email to support@dataspace.copernicus.eu with project leader from MD's side.

#### Microsoft Planetary Computer CLI Tool (mspc)
A comprehensive command-line interface for accessing and downloading geospatial data from Microsoft Planetary Computer using STAC (SpatioTemporal Asset Catalog) APIs.

### Data preparation

#### NIN
Toolkit for preparing NiN training data from heterogeneous sources (`nin-tools` CLI). Harmonizes datasets from multiple providers (FALK field/RS, SALLIR 2D photo-interpretation, Miljodirektoratet 5K/20K, ANO, AR50) into a standardized schema. Handles NiN 2.3 to 3.0 code conversion using lookup tables, quality filtering, geometry validation, spatial deduplication, and one-hot encoding. Config-driven YAML pipeline per dataset. Output is ML-ready GeoPackages filtered to the mountain AOI.

#### Ortho [^1]
Preparation of the countrywide mosaic of ortho images over entire Norway at 1m, 50cm and 25cm resolution.

#### DTM [^1]
Preparation of the countrywide DTM. The 1m NDH can be downloaded from hoydedata.no. There is an ongoing effort generating the 50cm DTM based on the raw point cloud data.

#### TWI [^1]
Generation of 1m and 10m countrywide TWI from the 1m DTM.

#### Embeddings [^1]
Generation of ortho and dtm based DINOv3 and other foundation model embeddings for all NiN polygons.

#### Fiftyone-tools
Tool to prepare geospatial dataset into a format that can be ingested by fiftyone. Includes tools to: 
- extract image samples from raster mosaics such as rgb aerial photography (image classification)
- extract metadata from multiple rasters/geopackages and attached it to a dataset
- convert rasters and labels into a COCO json format that can be directly imported in fiftyone
- extract n random geometries from national prediction rasters for rounds of active learning

This tools is currently under significant development. New versions will be uploaded.

### Modelling/Evaluation

#### OBIA
Object-Based Image Analysis pipeline (`fjelz` package). Segments the RGB orthophoto into superpixels using SLIC, then extracts per-segment features and classifies with a Random Forest.

**Segmentation**: Masked SLIC on RGB, producing ~5000 segments per 1152x1152 window. Segments are vectorized to polygons and clipped at tile overlaps.

**Features**: Per-segment statistics including RGB/HSV mean and std, vegetation indices (ExG, VARI), edge density, multi-scale DTM derivatives (slope, aspect/eastness/northness, profile and plan curvature, TPI, TRI at 1m/4m/16m/64m), TWI, Copernicus median values, and AlphaEarth 64-band means.

**Training**: Random Forest with balanced class weights, GridSearchCV over spatial cross-validation folds. Folds are created by tiling Norway into 10km grid cells randomly assigned to splits. Evaluation includes per-fold metrics, confusion matrices, and feature importance.

**CLI**:

- `fjelz build` - Builds the segment dataset for a given AOI: runs SLIC segmentation, assigns dominant NiN class labels from training polygons, extracts all features, and exports to GeoPackage. This is the main data preparation step before training.
- `fjelz train` - Trains a Random Forest on a built segment dataset. Creates spatial CV splits, runs GridSearchCV, evaluates on a held-out test fold, and saves the model as a timestamped pickle.
- `fjelz predict` - Runs a trained model over new areas: segments each window, extracts features, classifies segments, and exports predictions as both raster (GeoTIFF) and vector (GeoPackage).
- `fjelz test` - Segment-level evaluation against an independent test set or ANO data. Spatially joins predicted segments with ground truth polygons and computes area-weighted accuracy using the dominant prediction per test polygon.
- `fjelz test_pix` - Pixel-level evaluation. Rasterizes segment-level class probabilities back to the original pixel grid and computes metrics (F1, confusion matrix) against the rasterized test labels via `geoml` metrics.
- `fjelz segment` - Generates SLIC segments without classification for a given AOI and exports them as vector polygons. Used to produce segmentation maps for fieldwork campaigns in which NiN data is collected.

#### GEOML [^2]

`geoml` is a geospatial ML framework built on PyTorch Lightning that covers the entire deep learning pipeline: data loading, sampling, preprocessing, augmentation, training, evaluation, and prediction export. The full pipeline is defined declaratively in a single YAML config file. This repo contains two fjellkartlegging configs: `config_fjellkartlegging_unet.yaml` and `config_fjellkartlegging_fd.yaml`.

**Datasets**: Composable `CompositeDataset` that combines multiple raster inputs (`RasterDataset` for RGB, DTM, AlphaEarth) and vector label layers (`VectorDataset` pointing at NiN GeoPackages with one-hot encoded classes). Separate dataset definitions for train, val, test, and predict, allowing different label sources per split (e.g. project training data vs. ANO test set).

**Samplers**: `GridSampler` tiles an AOI into fixed-size windows (e.g. 1024x1024 for training, 2048x2048 for prediction) with configurable stride and overlap. Supports AOI exclusion masks (e.g. excluding the Trollheimen validation area from training), weighted sampling to balance spatial coverage, shuffling, and sample count limits.

**Preprocessing**: Per-input transforms applied before the network. RGB is normalized to [0, 1], DTM is converted to a hillshade representation.

**Augmentation**: Separate augmentation pipelines per modality. RGB: color jitter, Gaussian blur/noise, sharpness, histogram equalization. DTM: Gaussian blur/noise. AlphaEarth: random feature rotation. Geometric (applied jointly to all inputs and masks): random flips and affine transforms.

**Network**: Pluggable architectures wrapped in `GeomlNetworkWrapper` which handles mapping input keys to channels and output channels to prediction keys.
- **U-Net**: `segmentation_models_pytorch.Unet` with EfficientNet-B0 encoder (ImageNet pretrained). 68 input channels (3 RGB + 1 DTM hillshade + 64 AlphaEarth), decoder channels [128, 96, 64, 32, 16], 14 output classes.
- **Foundation model**: `geoml.networks.FoundationNetwork` with the same inputs and output classes.

**Loss**: `GeomlLossWrapper` around weighted `CrossEntropyLoss` with per-class weights to handle class imbalance. Applies nodata masks (RGB, DTM, AE, NiN) so only valid pixels contribute to the loss.

**Metrics**: `GeomlMetricWrapper` around `torchmetrics` metrics. Macro F1 (primary), weighted F1, and confusion matrices (raw and normalized). Same mask-aware logic as the loss. Evaluated on val and test splits.

**Trainer**: PyTorch Lightning with TensorBoard logging, gradient clipping, model checkpointing (top-3 by val F1), and up to 1000 epochs.

**Prediction export**: `write_config` on the predict dataset defines output resolution, overlap handling, argmax mode, and nodata value for writing spatial predictions to raster.

## Documentation

_Provide details about documentation here or refer to the /docs directory._

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

[^1]: Not considered core naturkart code and therefore not included in this repository. Available on request.
[^2]: Only configuration files are included. The `geoml` framework is company IP and was developed outside this project.
