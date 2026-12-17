# Models

The trained models of the delivered NiN maps, as decoder heads that `naturkart predict` runs.

| Folder | Model | Members per window |
|---|---|---|
| `fjell/hovedtype/` | NiN 3 hovedtyper, fjell: heads v174-v177 (countrywide map) | 4 heads x 2 orthos x 3 AlphaEarth years = 24 |
| `lavland/hovedtype/` | NiN 3 hovedtyper, lavland: heads v143-v147 (countrywide map) | 5 x 2 x 3 = 30 |
| `fjell/lm/` | LM-VM, LM-KI, LM-UF, LM-SV levels in fjell: head v0_e74 (countrywide LM maps) | 1 |

Each folder holds `model.json` and one `.safetensors` file per head (2.6 MB each). `model.json` gives the inputs,
their preprocessing, the network branches, the output classes (NiN code, label and colour) or LM levels, the
members with the sha256 of their weight files (checked when loading), and the provenance: the source checkpoint
with its sha256, epoch and training config, and the delivered run that used it.

## The trained heads and the DINOv3 encoder

The networks were trained by Field Geospatial with geoml: two frozen DINOv3 encoders (one on the orthophoto, one
on a VAT terrain render of the DTM) plus AlphaEarth, the orthophoto, the VAT render and (hovedtype) the canopy
height model passed straight to a small convolutional decoder. Only the decoder heads were trained; they are Field
Geospatial's and are stored here.

The encoder is Meta's DINOv3 ViT-L/16 distilled on SAT-493M (`facebook/dinov3-vitl16-pretrain-sat493m` on Hugging
Face, revision `f692fa42`), unchanged: the checkpoints hold its stock weights (checked bitwise). It is not stored
here and not run by `naturkart predict`, which reads its output from embedding rasters (`data/*/inputs/dino_*.tif`,
16 m, 1024 bands, uint8 with a scale and offset per band). DINOv3 is needed only to make embedding rasters for a new
area, with `scripts/embeddings/make_dino_embeddings.py`. The model is gated: accept Meta's DINOv3 licence on its
Hugging Face page and log in (`hf auth login`) before the first run; its use, and the use of embeddings made with it,
falls under that licence.

```bash
uv sync --group embeddings
uv run --group embeddings python scripts/embeddings/make_dino_embeddings.py \
    --model models/fjell/hovedtype --inputs data/fjell/inputs/inputs.yaml --aoi data/fjell/aoi_predict.gpkg
```

The script cuts the area into the same 1024 x 1024 m windows (every 768 m) as `naturkart predict`, encodes each
window as the geoml models did, and blends the windows' feature maps over their 256 m overlap with the cosine ramp
the predictions are blended with. It uses bfloat16 autocast, as the delivered runs on GPU, on CUDA and on CPUs
with AVX512-BF16 or AMX (`--precision fp32` otherwise).

## Running

```bash
uv run naturkart predict --model models/fjell/hovedtype --inputs data/fjell/inputs/inputs.yaml \
    --aoi data/fjell/aoi_predict.gpkg --output-dir outputs/fjell/predict
uv run naturkart predict --model models/lavland/hovedtype --inputs data/lavland/inputs/inputs.yaml \
    --aoi data/lavland/aoi_predict.gpkg --output-dir outputs/lavland/predict
uv run naturkart predict --model models/fjell/lm --inputs data/fjell/inputs/inputs_lm.yaml \
    --aoi data/fjell/aoi_predict.gpkg --output-dir outputs/fjell/predict_lm
```

Outputs (1 m, EPSG:25833, Cloud Optimized GeoTIFF, nodata 255) are named after the inputs as geoml named them
(`rgb-dtm-chm-ae-rgb_alt1-ae_alt1-ae_alt2` for hovedtype, `rgb-dtm-ae` for LM) unless `--prefix` is given:

- hovedtype: `<prefix>_nin_pred_raw.tif` (probability per class in %), `_class.tif` (most likely class, with colour
  table), `_confidence.tif`, `_normalized_entropy.tif` and `_normalized_mi.tif` (0-100), and
  `_scaled_mi.vrt` = mutual information / log2(classes) x 100, the uncertainty (`usikkerhet`) of the delivered maps;
- LM: `<prefix>_sannsynlighet.tif` with the 14 level probabilities (bands `LM-VM_0a` ... `LM-SV_y`) and one VRT per
  variable, `<prefix>_sannsynlighet_lm_<v>_pred_raw.vrt`, as in the delivered LM raster.

## How close the reruns are to the delivered maps

A rerun with `naturkart predict` on the inputs here is close to the delivered rasters, not identical: about 97 % of the
pixels of both example areas get the same most likely class. The decoder gives bitwise the same ensemble output as
geoml when it gets the same DINOv3 features; the differences come from the inputs, for instance DINOv3 run in bfloat16
on a CPU instead of a GPU and the embedding rasters (stored as uint8; a window's outer 256 m sees its neighbours'
features). The LM model was delivered on its own window lattice, not the hovedtype lattice these embedding rasters use,
so its rerun differs more (85-98 % of the pixels keep their level, per variable): the LM levels depend noticeably on
where the windows lie.
