# Naturkart

The pipeline behind the NiN 3 hovedtype maps of fjell and lavland and the fjell LM maps (lokale miljøvariabler) that
Field Geospatial delivered to Miljødirektoratet in 2026, as one Python package: the NiN chain that turns NiN mapping
data into training labels (harmonize, combine, ml-dataset), prediction with the trained models, and postprocessing of
the predictions into the delivered polygon maps; for training it provides the configs and the trained models. Two
small example areas, one fjell and one lavland, run through every step but training.

![The example data in data/ and what the quick start makes of it](docs/example_areas.webp)

The two example areas: the rasters in `data/*/inputs/` that `naturkart predict` reads (the embeddings shown as their
three main components) and the maps the [quick start](#quick-start-on-the-example-data) makes of them. Hovedtype
colours as in `src/naturkart/class_systems.yaml`, LM levels from light to dark in their NiN order, hatched = sea or the
other domain's zone.

## Install

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 if needed), [Git LFS](https://git-lfs.com/) for the
rasters and models (1 GB), and GDAL's command line tools (`ogr2ogr`) for the split per fylke. The code is the
`naturkart-fjell-lavland` folder of [nk-fieldgeo](https://github.com/Naturkart-miljodir/nk-fieldgeo); the clone below
leaves the large files of every folder out, and `git lfs pull --include` fetches this folder's:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Naturkart-miljodir/nk-fieldgeo.git
cd nk-fieldgeo/naturkart-fjell-lavland
git lfs install && git lfs pull --include="naturkart-fjell-lavland/**"
uv sync
uv run naturkart --help
```

Every command below runs from this folder: where this documentation says "the repository root", it means
`naturkart-fjell-lavland/`.

The geospatial libraries are pinned to the versions the delivered maps were made with. Everything runs on a CPU;
`naturkart predict --device cuda` uses a GPU.

## Pipeline

| Step | Command | Input | Output |
|---|---|---|---|
| 1 NiN labels | `naturkart nin harmonize`, `nin review create`, `nin review ingest`, `nin combine`, `nin ml-dataset` | NiN mapping polygons (NiN 3 or 2.3) + `configs/nin/`, expert verdicts | harmonize: one table per source in one schema; review: an HTML deck of selected polygons for an expert (is the class right, or a question about one LM variable), the returned verdicts checked; combine: all sources in one table, reviews applied (discards, relabels, moved LM levels); ml-dataset: training labels, one-hot hovedtyper and the ordinal LM levels (`data/fjell/lm/lm_recipe.yaml`) |
| 2 train | none: provided as `configs/training/` + `models/` | the training labels of step 1, input rasters | the trained models (fjell, lavland, fjell LM), see [models/README.md](models/README.md) |
| 3 predict | `naturkart predict` | a model in `models/`, input rasters (`inputs.yaml`), an area | probability per class, class and uncertainty rasters (1 m COG) |
| 4 postprocess | `naturkart postprocess` + `configs/postprocess/{fjell,lavland}.yaml`, then `scripts/delivery/run_after_steps.sh`; `naturkart postprocess-lm` + `configs/postprocess/fjell_lm.yaml` | the probabilities and scaled MI of step 3, rule rasters, burn layer, tiles, land mask, zones; for LM also the fjell hovedtype map | the hovedtype map (GeoPackage + QGIS style), sea removed, clipped to the domain's zone, one file per fylke; the LM map, one layer per LM variable, plus a version with adjacent levels merged |

The models were trained with Field Geospatial's training framework (geoml), which is company IP and not part of this
package; it provides what step 2 made instead: the trained models in `models/` and the training config of each
(fjell, lavland, fjell LM) in `configs/training/`.

## Quick start on the example data

Run from the repository root (the configs' paths are relative to it). The areas are described in
[data/README.md](data/README.md).

```bash
uv run pytest -q tests/test_pipeline.py   # steps 1, 3 and 4 on a 700 m square of each area
./pipeline.sh                             # the same on both whole areas, into outputs/
```

[pipeline.sh](pipeline.sh) holds the commands of steps 1, 3 and 4 in order. On a 16-thread CPU the test takes about
1.5 minutes and the script about 12: a hovedtype prediction of an example area takes 3-7 minutes and up to 10 GB of
RAM, the other steps seconds to a minute. The final maps are `outputs/*/delivery/*_nosea_zonemask.gpkg` and
`outputs/fjell/fjell_lm*.gpkg`.

## Layout

| Folder | Content |
|---|---|
| `src/naturkart/nin/` | the NiN chain: harmonize (NiN code validation and conversion from NiN 2.3 to 3, one schema), combine (expert reviews), ml-dataset (training labels) |
| `src/naturkart/inference/` | the models' decoders, window reading and blending, ensemble and uncertainty |
| `src/naturkart/postprocess/` | probabilities to polygons: smoothing, rules, burn-in, minimum mapping unit, attributes; the LM split |
| `configs/` | `nin/` (one config per NiN source, the hovedtype label recipe, review configs), `postprocess/` (per domain), `training/` |
| `models/` | the decoder heads of the delivered ensembles, see [models/README.md](models/README.md) |
| `data/` | the two example areas and cut-down NiN sources (`data/nin/`), see [data/README.md](data/README.md) |
| `docs/` | the figure above |
| `pipeline.sh` | steps 1, 3 and 4 on the two example areas |
| `scripts/calibration/` | the fit of the calibration weights of step 4 against ANO circles (needs the full ANO export and a countrywide prediction, not runnable on the examples), see [scripts/calibration/README.md](scripts/calibration/README.md) |
| `scripts/delivery/` | the last part of step 4: sea removal, zone clip, notch fill, one file per fylke (`run_after_steps.sh`) |
| `scripts/embeddings/` | DINOv3 embedding rasters for a new area (see models/README.md) |
| `scripts/rule_labels/` | how the rule-based NiN sources (`fgeo_rule_based_*`) were made: the rule engine, one config per rule set (forest, flood plains, springs, landslide areas, snow beds) and the check against fieldwork; most need national layers that are not included, see [scripts/rule_labels/README.md](scripts/rule_labels/README.md) |
| `scripts/rules/` | builders of the rule rasters of step 4, runnable on the example areas, see [scripts/rules/README.md](scripts/rules/README.md) |
| `scripts/zones/` | how the fjell / overgangssone / lavland zones were made (national inputs, not runnable on the examples) |
| `tests/` | `uv run pytest -q` (about 2 minutes, most of it `tests/test_pipeline.py`) |

## Licences and external data

Every data file names its dataset in the `SOURCES.json` next to it (`data/nin/`, `data/*/postprocess/`,
`data/fjell/lm/`) or in the header of `data/*/inputs/inputs.yaml`; check a dataset's terms before passing it on.

- **DINOv3** (Meta, [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/), commercial
  use allowed). The models use DINOv3 as a frozen encoder. Its weights are not included: Meta hands them out on Hugging
  Face once the licence is accepted. `naturkart predict` reads DINOv3 embedding rasters of the orthophotos and of a
  terrain render of the DTM instead, included for the example areas; a new area needs new ones, made with
  `scripts/embeddings/make_dino_embeddings.py` (see [models/README.md](models/README.md)). `predict` moves its first
  window up to 15 m west and north onto their 16 m grid. Built with DINOv3.
- **Nasjonalt grunnkart for arealanalyse and FKB** (Kartverket; FKB is licensed to Norge digitalt parties). Not
  included. The production runs burned farmland, built-up areas, green areas in built-up zones and water from the
  grunnkart into the maps; the burn layer in `data/*/postprocess/` holds only the sea, from OpenStreetMap, so the
  example maps have no built-up classes, and farmland and lakes only where the model predicts them. Filling the layer
  is described in [data/README.md](data/README.md). In `data/nin/` the FKB polygons translated to hovedtyper are
  made-up rectangles. The zones in `data/*/postprocess/zones/` are outlines derived from FKB and OpenStreetMap.
- **OpenStreetMap** (© OpenStreetMap contributors, [ODbL](https://opendatacommons.org/licenses/odbl/)). In place of
  FKB: the land mask of the examples and the sea in the lavland burn layer are OpenStreetMap's coastline, and the
  water polygons for the rule builders (`data/*/postprocess/water_osm.gpkg`) are OpenStreetMap's sea, lakes and river
  areas.
- **Orthophotos, DTM and canopy height** (crops in `data/*/inputs/`). The DTM and the canopy height come from
  Kartverket's national elevation data (CC BY 4.0), the orthophotos from Norge i bilder (Geovekst, Norge digitalt
  licence).
- **AlphaEarth** (Google and Google DeepMind, CC BY 4.0). Crops of the AlphaEarth Foundations Satellite Embedding
  dataset in `data/*/inputs/`, three years per area.
- **NiN mapping data** (`data/nin/`, 5-20 rows per source). Miljødirektoratet's ANO, Naturtyper på land and Natur i
  verneområder as published; the mapping and labels made for the delivered maps with names replaced and free text
  emptied.
- **Other layers** of the rules, zones and tiles (Miljødirektoratet, NGU, Kartverket, Copernicus, SSB, EEA): crops for
  the example areas.