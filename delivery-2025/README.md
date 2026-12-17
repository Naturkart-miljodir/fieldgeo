# Delivery 2025

The code and configuration of the 2025 delivery, a temporary delivery kept here for reference. It is superseded by the
2026 delivery in the root of this repository ([naturkart-fjell-lavland](../naturkart-fjell-lavland/) and
[naturkart-marint](../naturkart-marint/)) and is no longer maintained.

Each folder is its own project; run its commands from inside the folder. The tools are described below. The 2025
state as it was delivered, with its original paths, is the tag
[v0.1.0](https://github.com/Naturkart-miljodir/nk-fieldgeo/tree/v0.1.0).

## Downloaders

### Google Earth Engine downloader (alphaearth-downloader)
Downloads and prepares AlphaEarth satellite embeddings, which are 64-band foundation model features used as input to both the OBIA and DL pipelines.

### Copernicus Land Monitoring Service downloader (clms-download)
Downloads Sentinel-2-derived biophysical features (TPROD, SPROD, SOSV, AMPL). These were part of earlier model iterations but were dropped after AlphaEarth was integrated.

### Copernicus Data Space Ecosystem downloader (cdse-download)
Downloads raw Sentinel-2 imagery. Handcrafted S2 features were initially part of the pipeline but were superseded by AlphaEarth. Some manually derived S2 features (e.g. snow season length) may still be reintroduced in later iterations. Can also be used to download Copernicus Contributing Missions (CCM) Optic data. For any Miljødirektoratet’s projects, access to CCM Optic data can be gained by sending an email to support@dataspace.copernicus.eu with project leader from MD's side.

### Microsoft Planetary Computer CLI Tool (mspc)
A comprehensive command-line interface for accessing and downloading geospatial data from Microsoft Planetary Computer using STAC (SpatioTemporal Asset Catalog) APIs.

## Data preparation

### NIN
Toolkit for preparing NiN training data from heterogeneous sources (`nin-tools` CLI). Harmonizes datasets from multiple providers (FALK field/RS, SALLIR 2D photo-interpretation, Miljodirektoratet 5K/20K, ANO, AR50) into a standardized schema. Handles NiN 2.3 to 3.0 code conversion using lookup tables, quality filtering, geometry validation, spatial deduplication, and one-hot encoding. Config-driven YAML pipeline per dataset. Output is ML-ready GeoPackages filtered to the mountain AOI.

### Ortho [^1]
Preparation of the countrywide mosaic of ortho images over entire Norway at 1m, 50cm and 25cm resolution.

### DTM [^1]
Preparation of the countrywide DTM. The 1m NDH can be downloaded from hoydedata.no. There is an ongoing effort generating the 50cm DTM based on the raw point cloud data.

### TWI [^1]
Generation of 1m and 10m countrywide TWI from the 1m DTM.

### Embeddings [^1]
Generation of ortho and dtm based DINOv3 and other foundation model embeddings for all NiN polygons.

### Fiftyone-tools
Tool to prepare geospatial dataset into a format that can be ingested by fiftyone. Includes tools to: 
- extract image samples from raster mosaics such as rgb aerial photography (image classification)
- extract metadata from multiple rasters/geopackages and attached it to a dataset
- convert rasters and labels into a COCO json format that can be directly imported in fiftyone
- extract n random geometries from national prediction rasters for rounds of active learning

This tools is currently under significant development. New versions will be uploaded.

## Modelling/Evaluation

### OBIA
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

### GEOML [^2]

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

[^1]: Not considered core naturkart code and therefore not included in this repository. Available on request.
[^2]: Only configuration files are included. The `geoml` framework is company IP and was developed outside this project.
