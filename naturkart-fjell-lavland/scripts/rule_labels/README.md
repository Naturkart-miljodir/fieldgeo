# Rule-based labels

How the rule-based label polygons among the NiN sources were made: the `fgeo_rule_based_*` files of
`configs/nin/datasets/naturkart_fgeo_desktop.yaml`. A rule is a condition on map layers (terrain, canopy height,
orthophotos, land cover, deposits, the hovedtype model's probabilities); the cells where it holds become candidate
polygons of a NiN class. The candidates are no labels by themselves: every rule batch is `requires_review`, so a
polygon enters the training data only with an expert keep verdict (`naturkart nin combine --reviews-dir`).

The scripts are a record of the method. Most inputs are national datasets that are not in the package, and of the
five rule sets two run on the example data.

| File | Content |
|---|---|
| `rule_labels.py` | `generate` (one config on one window, to a GeoPackage) and `evaluate` (scores against field polygons) |
| `engine.py` | the window grid and the reads onto it |
| `domains/<domain>.py` | the layers a domain's rules are written over (`LAYERS`), the inputs it reads and its parameters |
| `configs/<domain>.yaml` | the classes, inputs, parameters, rules and minimum areas of the production runs |

## The rule sets

| Domain | Classes | Inputs | Not in the package | Source batches |
|---|---|---|---|---|
| `forest` | NA-VM01 sterkt endret torvmark; NA-TM05 ny løs fastmark på drenert våtmark \| NA-VI01 klart endret våtmarksskogsmark; NA-VB01 myr- og sumpskogsmark; NA-VF01 nedbørsmyr-skogsmark; NA-VF02 strandsumpskogsmark; NA-TF02 flomskogsmark; NA-TI01 klart endret skogsmark \| NA-TM06 sterkt endret skogsmark; NA-TI01 klart endret skogsmark | ditch prediction, DTM, CHM, depth to water, naturskog probability, grunnkart, NGU Løsmasser, NVE flood zones, fylker | ditch prediction (Field Geospatial's mire ditch model), NIBIO depth to water (markfuktighetskart), NIBIO naturskog map, Nasjonalt grunnkart for arealanalyse, NVE flomaktsomhetsområder | `fgeo_rule_forest_v4_202609` |
| `flommark` | NA-TE03 åpen flomfastmark; NA-TE08 flommarkseng | DTM, CHM, RGB and colour-infrared orthophotos, grunnkart, NGU Løsmasser, NVE flood zones | colour-infrared orthophoto, grunnkart, NVE flood zones | `fgeo_rule_flommark_s20_202610` |
| `kilde` | springs in NA-VC04 våt- og kildesnøleie: VC04-M020-01 \| VC04-M020-02 \| VC04-M020-03 | hovedtype probabilities (fjell model), DTM, fjell area | none (the probabilities come from `naturkart predict`) | `fgeo_rule_kilde_202610` (rows with `source` = `rule`) |
| `skredmark` | NA-TE02 aktiv skredmark | DTM, CHM, RGB and colour-infrared orthophotos, FKB-Vann streams, grunnkart, NGU Løsmasser | colour-infrared orthophoto, FKB-Vann ElvBekk, grunnkart | `fgeo_rule_skredmark_random_v2_202610` |
| `snowbed` | snow-bed levels (LM-SV) of NA-TC08 snøleie and NA-VC04 våt- og kildesnøleie: level 1 TC08-M020-01 \| TC08-M020-02 \| TC08-M020-03 \| VC04-M020-01 \| VC04-M020-02; level 2 TC08-M020-04 \| TC08-M020-05 | hovedtype probabilities (fjell model), snow melt-out day, DTM, fjell area | snow melt-out day beyond the fjell example (Copernicus HR-WSI) | `fgeo_rule_snowbed_*` |

`|` in a code means one of the classes. The kartleggingsenheter: TC08-M020-01 kalkfattig moderat til seint snøleie,
TC08-M020-02 intermediært til litt kalkrikt moderat til seint snøleie, TC08-M020-03 sterkt kalkrikt moderat til seint
snøleie, TC08-M020-04 fattig til litt kalkrikt ekstrem-snøleie, TC08-M020-05 sterkt kalkrikt ekstrem-snøleie,
VC04-M020-01 kalkfattig til litt rikt moderat våtsnøleie og kildepåvirket snøleie, VC04-M020-02 sterkt kalkrikt
våtsnøleie og kildepåvirket snøleie, VC04-M020-03 kalkfattig til litt rikt sent våtsnøleie og kilde-utgaver av snøleie.

In the package the fjell area is `data/fjell/postprocess/zones/fjell_overgangssone.gpkg` (fjell zone and
overgangssone); the production runs used the fjell project area. The probabilities were those of an earlier fjell
hovedtype model with the class order of the delivered one. `data/fjell/postprocess/snow_melt_out.tif` is the melt-out
day for the fjell example (`snow_days.tif` next to it is the snow-cover duration, not the melt-out day).

## generate

```
uv run python scripts/rule_labels/rule_labels.py generate --config CONFIG --input NAME=PATH ... \
    --bounds WEST SOUTH EAST NORTH --output OUT.gpkg
```

- `--bounds` (EPSG:25833) is snapped outward to the config's `res_m`. The domain's inputs are read on that grid plus a
  buffer that covers its smoothing and distances; rasters are warped with the resampling the domain sets per input,
  vectors read whole within the buffer (`domains/*.py` name the layers and columns).
- `inputs` in a config are placeholders (`<...>`) naming the dataset; `--input NAME=PATH` gives the file.
- `params` are all derivation parameters of the domain, with the production values. The class thresholds are in
  `rules`: one expression per class over the domain's `LAYERS` (`&` and, `|` or, `~` not). A NaN layer value never
  satisfies a comparison, so cells without data never become candidates.
- The cells where a rule holds become polygons (8-connected, split where a region touches itself only at a corner);
  holes smaller than `fill_holes_below_m2` are filled, and polygons smaller than `min_area_m2` (or the class's
  `min_area_m2_by_class`) are dropped. Columns: `nin_code` (the rule's class), `area_m2`. Candidates of different
  classes may overlap.

The production runs worked in tiles of 1024 cells (over whole fylker, counted from the fylke's bounding box; for
`skredmark` random tiles), merged the pieces across tiles and clipped them to the fylke. With the same inputs, a window
run on a production tile gives the production polygons. On other windows a few cells can differ where a layer depends
on the window: the DTM mean of the window enters the `kilde` curvature, the `forest` water level of large lakes is
the 10th percentile of the DTM inside them in the window, the median filters of `forest`, `flommark` and `skredmark`
run on block means aligned to the window, and `flommark` fills DTM gaps with the window mean.

## From rule output to the source batches

| Batch | Run | Selection |
|---|---|---|
| `fgeo_rule_forest_v4_202609` | all fylker | all candidates |
| `fgeo_rule_flommark_s20_202610` | every 20th tile of 2048 m with river (`skip_below_water_m2`), all fylker | all candidates; an automatic image screening picked the ones sent to expert review |
| `fgeo_rule_kilde_202610` | the fylker with fjell area | 500 candidates of 250-5000 m², none touching fieldwork, spread over 50 km cells; coded as all 14 grunntyper of NA-VC04 våt- og kildesnøleie (VC04-01 to VC04-14) so the review's spring level can place them. The batch's `circle_seed` rows are not rule output: spring circles of Natur i verneområder and Naturtyper på land redrawn as the DTM hollow around their centre |
| `fgeo_rule_skredmark_random_v2_202610` | 9,000 random 1 x 1 km land tiles | the candidates an automatic image screening graded likely or possible |
| `fgeo_rule_snowbed_l2_202610` | the fylker with fjell area, variant A | 1,200 level 2 candidates of 2000-20000 m², none overlapping labels, spread over 50 km cells (cells without level 2 labels first), not snow all year |
| `fgeo_rule_snowbed_sv_l1_202610`, `_sv_l2_202610` | variant B on a melt-out raster with lake artefacts | 800 per level of 200-5000 m², none overlapping labels or earlier batches, spread over 50 km cells (cells without labels of the level first), no snow on the orthophoto, median NDVI of at least -0.25 |
| `fgeo_rule_snowbed_sv_l2b_202610` | variant B, lake artefacts filled from land | 800 level 2 candidates, as above |
| `fgeo_rule_snowbed_sv_l2ma_202610` | `configs/snowbed.yaml` | 600 level 2 candidates as above, in mellomalpin sone only (bioklimatiske soner), two thirds from the upper third of the elevations of each cell, at least 500 m apart |
| `fgeo_rule_snowbed_readmit_202610` | as `fgeo_rule_snowbed_l2_202610` and `_sv_l2_202610` | their candidates on melt-out lake artefacts (taken out of those batches) that an expert had already kept |

Snowbed variants (the rest as in `configs/snowbed.yaml`):

- A: inputs `pred`, `melt` and `cir` (colour-infrared orthophoto, gives `ndvi`), no `dtm`; `min_area_m2: 1000`; rules
  level 1 `fjell & (p_snowbed >= 20) & (melt_out >= 285) & (melt_out < 320)`, level 2
  `fjell & (p_snowbed >= 20) & (melt_out >= 320) & (ndvi < -0.03) & (p_te02 < 20)`.
- B: `pred_band_ta04: null` (the reference from heath only); level 2 at `melt_delta >= 45`.

The review samples were drawn with the harmonized labels and the earlier batches at hand; that step is not part of
these scripts.

## Run on the example data

`kilde` and `snowbed` (fjell) read the probabilities that `./pipeline.sh` writes. From the repository root:

```bash
uv run python scripts/rule_labels/rule_labels.py generate --config scripts/rule_labels/configs/kilde.yaml \
    --input pred=outputs/fjell/predict/fjell_nin_pred_raw.tif --input dtm=data/fjell/inputs/dtm.tif \
    --input fjell_aoi=data/fjell/postprocess/zones/fjell_overgangssone.gpkg \
    --bounds 510750 7381250 513250 7383750 --output outputs/rule_labels/fjell_kilde.gpkg
uv run python scripts/rule_labels/rule_labels.py generate --config scripts/rule_labels/configs/snowbed.yaml \
    --input pred=outputs/fjell/predict/fjell_nin_pred_raw.tif --input melt=data/fjell/postprocess/snow_melt_out.tif \
    --input dtm=data/fjell/inputs/dtm.tif --input fjell_aoi=data/fjell/postprocess/zones/fjell_overgangssone.gpkg \
    --bounds 510750 7381250 513250 7383750 --output outputs/rule_labels/fjell_snowbed.gpkg
```

The melt-out day raster is not in the package. The snowbed reference reads the probabilities, melt-out and DTM up to
10 km beyond `--bounds`; the example rasters end about 1 km beyond, so the reference comes from fewer heath cells than
in production. `forest`, `flommark` and `skredmark` need the inputs listed above as not in the package; the grunnkart
layer in `data/*/postprocess/` holds only the sea, without the `arealdekkekode` the rules read.

## evaluate

```bash
uv run python scripts/rule_labels/rule_labels.py evaluate --labels outputs/rule_labels/fjell_kilde.gpkg \
    --field outputs/nin/harmonized/naturkart_fjell_fieldwork.parquet --report-dir outputs/rule_labels/fjell_kilde_eval
```

`--field` takes harmonized NiN sources (`naturkart nin harmonize`), in production the fjell and lavland fieldwork. A
field polygon (positive rows, one per geometry with all its hovedtyper) is hit by a class when the class's candidates
cover at least `--min-cover` (0.5) of it. Per class: precision, the share of the hit polygons whose field hovedtype is
the class, and recall, the share of the field polygons of the class that are hit. Classes are compared at hovedtype
level (a kartleggingsenhet such as VC04-M020-01 counts as NA-VC04; `|` matches any member). Fieldwork is not
representative of the landscape, so precision is relative to the class mix that was sampled. The report directory gets
`summary.csv`, `confusion.csv` (field hovedtyper of the hits per class) and `by_batch.csv` (per field batch).

## Into the NiN chain

A rule output becomes a raw file of `naturkart_fgeo_desktop`: an entry under `raw_dataset_paths` with its `batch`,
`survey_date` (the run date), `requires_review: true`, `derived_from` (the inputs) and `rename_columns: {nin_code:
nin_kode}`. `naturkart nin harmonize` reads the code from `nin_kode` (a `|` code is a one-of label). The expert review
goes through `naturkart nin review create` and `nin review ingest`; `naturkart nin combine --reviews-dir` then lets in
the polygons the expert kept (and relabels a discard with a suggested hovedtype where the review sets
`on_suggestion: relabel`).
