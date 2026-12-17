# Models

The trained models of the delivered maps, one folder per model, run by `marinkart <product> predict`.

| Folder | Model | Delivered as | Members |
|---|---|---|---|
| `greenlidar/marine_v5_final/` | substrate (soft, mixed, stones/boulders, bedrock) and vegetation (none, eelgrass, brown algae) per 1 m cell, from classified airborne green lidar point clouds; epoch 94 of 100 (best validation loss) | `nkm-lidar-fly-seabee-habitat/1-anbefalt-marinev5` | 1 |
| `sat/subveg_ensemble/` | substrate (as above + no signal) and vegetation (as above + no signal) at 10 m, from Sentinel-2, AlphaEarth and bathymetry; trained without the Naturbase eelgrass (HB19) | `nkm-satellitt-habitat/1-anbefalt-utenhb19` | 5 (seeds 42, 1-4) |
| `helofytt/v2/` | helofytt (reed bed) probability at 0.5 m, from the orthophoto, the DTM and the canopy height | `nkm-nin-hovedtyper`, `na_mb01_omr` | 1 |
| `littoralbasseng/50cm_v1/` | littoral basin (rock pool) probability at 0.5 m, from the orthophoto and the DTM | `nkm-nin-hovedtyper`, `na_mc03_omr` | 1 |

Each folder holds `model.json` and one `.safetensors` file per member. `model.json` gives the inputs, their
preprocessing, the network, the output classes (code, label, colour), the window lattice, the members with the sha256
of their weight files (checked when loading), and the provenance: the source checkpoint with its sha256, epoch, global
step and training config (`configs/training/`), and the delivered run that used it.

The models were trained by Field Geospatial with its training frameworks (geoml for the rasters, pcml for the point
clouds), which are company IP and not part of this package. What `marinkart` holds is the forward pass of each
network, enough to run the stored weights.

## The networks

**Raster models** (`sat`, `helofytt`, `littoralbasseng`; `marinkart.inference`). A segmentation_models_pytorch U-Net
with a timm EfficientNet-B0 encoder, built without pretrained weights and loaded from the safetensors file. The inputs
of `inputs.yaml` are read on the grid of the first one, preprocessed as `model.json` says (normalisation, a hillshade of
the DTM for helofytt, a local relief model of the DTM for the littoral basins) and stacked. The area is cut into
1024 px windows:

- `helofytt`, `littoralbasseng`: every 960 px, and each window's outer 32 px are cut off, as geoml wrote them. The
  lattice starts at the area's upper-left corner (rounded as geoml rounds it), so an area cut like the delivered runs'
  areas repeats their windows (see `scripts/examples/make_examples.sh`).
- `sat`: every 768 px, blended over the 128 px overlap with a cosine ramp, on the lattice of the delivered national
  run (`window.origin`), so the prediction of any area repeats the delivered map's windows. The five members'
  probabilities are averaged; the uncertainty rasters are those of the delivered maps: normalised entropy, normalised
  mutual information (its share of the entropy) and the scaled mutual information (`_scaled_mi.vrt`, mutual
  information / log2 classes, the `usikkerhet` of the delivered polygons).

**Greenlidar** (`marinkart.greenlidar.network`, plain PyTorch, no sparse-convolution library). `greenlidar prepare`
keeps the points within 20 m of a seabed or vegetation cell and gives them the model's features (x, y, z, the
intensity as its percentile among the survey's bottom points, RGB, return number, number of returns). `greenlidar
predict` cuts 32 m windows every 16 m: 0.2 m voxels, a sparse residual U-Net (five levels, submanifold 3x3x3
convolutions), the points pooled into 1 m bird's-eye cells, a small 2D CNN, two heads. Each cell takes the softmax of
its point nearest the cell centre and averages the windows that saw it, weighted towards the window centre.

## Running

```bash
uv run marinkart greenlidar prepare --inputs data/greenlidar/runde/inputs/inputs.yaml \
    --output-dir outputs/greenlidar/runde/prepared
uv run marinkart greenlidar predict --model models/greenlidar/marine_v5_final \
    --prepared outputs/greenlidar/runde/prepared --aoi data/greenlidar/runde/aoi_predict.gpkg \
    --output-dir outputs/greenlidar/runde/maps
uv run marinkart sat predict --model models/sat/subveg_ensemble --inputs data/sat/hamaroy/inputs/inputs.yaml \
    --aoi data/sat/hamaroy/aoi_predict.gpkg --output-dir outputs/sat/hamaroy/predict
uv run marinkart helofytt predict --model models/helofytt/v2 --inputs data/helofytt/lindesnes/inputs/inputs.yaml \
    --aoi data/helofytt/lindesnes/aoi_predict.gpkg --output-dir outputs/helofytt/lindesnes/predict
uv run marinkart littoralbasseng predict --model models/littoralbasseng/50cm_v1 \
    --inputs data/littoralbasseng/fjoloy/inputs/inputs.yaml --aoi data/littoralbasseng/fjoloy/aoi_predict.gpkg \
    --output-dir outputs/littoralbasseng/fjoloy/predict
```

`--device cuda` runs on a GPU. Outputs are Cloud Optimized GeoTIFFs:

- greenlidar (1 m, EPSG:25833): `substrate_probs.tif` and `vegetation_probs.tif` (float32 probability per class,
  nodata -1) and `class.tif` (band 1 the most likely substrate 1-4, band 2 vegetation 1-3, nodata 0);
- raster models (`<prefix>` defaults to the model's name): `<prefix>_<output>_raw.tif`, the probability per class in
  percent (uint8, nodata 255); for the sat model also `_class.tif`, `_confidence.tif`, `_normalized_entropy.tif`,
  `_normalized_mi.tif` and `_scaled_mi.vrt` per head. The sat outputs are on the Sentinel-2 grid (EPSG:32633),
  helofytt and littoral basins on the orthophoto's (EPSG:25833, 0.5 m).

## How close the reruns are to the delivered maps

Measured on the example areas, against the delivered rasters over the same cells:

| Model | Rerun (CPU) | Agreement with the delivered raster |
|---|---|---|
| greenlidar | Runde, Fjøløy | the same most likely class on 99.6-99.8 % (substrate) and 99.8 % (vegetation) of cells; mean probability difference 0.001 |
| sat | Hamarøy, Langesund, with the full bathymetry | the same most likely class on 99.97-99.98 % of pixels; every band identical on 96.5-96.9 %, the rest 1 percentage point off |
| helofytt | Lindesnes | 99.5 % of pixels identical, 99.99 % within 1 percentage point |
| littoralbasseng | Fjøløy | 97.6 % of pixels identical, 99.95 % within 1 percentage point |

The delivered greenlidar run used bf16 mixed precision on a GPU, `marinkart` runs in float32, and the delivered run
took each cell's first point in file order where `marinkart` takes the point nearest the cell centre (about one cell
in a thousand differed). The sat rerun with the full bathymetry repeats the delivered heads to rounding; the example
data ship a bathymetry clamped at 30 m, and since the model sees the whole window, that changes its output in shallow
water too (92-98 % the same class; [data/README.md](../data/README.md)). The
littoral basins were delivered with the DTM of 22 April 2026, which the example uses; the DTM of September 2026 gives
80 % identical pixels instead.
