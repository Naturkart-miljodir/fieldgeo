# Marinkart

The prediction and postprocessing behind the marine maps that Field Geospatial delivered to Miljødirektoratet in 2026
(Marint naturkart, delivery `20261201_sluttleveranse_nkm`), as one Python package with one entry point per product:

| Entry point | Delivered as | Model |
|---|---|---|
| `marinkart greenlidar` | `nkm-lidar-fly-seabee-habitat/1-anbefalt-marinev5`: substrate, vegetation and habitat maps of the airborne green lidar surveys, and the lidar annotations of the satellite training labels | point-cloud segmentation, `marine_v5_final` epoch 94 |
| `marinkart sat` | `nkm-satellitt-habitat/1-anbefalt-utenhb19`: the national satellite habitat map | ensemble of 5 raster models (substrate and vegetation), trained without the Naturbase eelgrass |
| `marinkart helofytt` | `nkm-nin-hovedtyper`, layer `na_mb01_omr`: helofyttsump (reed beds) | raster segmentation, helofytt v2 |
| `marinkart littoralbasseng` | `nkm-nin-hovedtyper`, layer `na_mc03_omr`: littoral basins (rock pools) | raster segmentation, littoralbasseng 50 cm v1 |

Each product has a `predict` and a `postprocess` step (greenlidar a `prepare` step before them); the trained models
are in `models/` and the training configs in `configs/training/`. Six small example areas run through every step.

![The example data in data/ and what pipeline.sh makes of it](docs/example_areas.webp)

The six example areas: the inputs in `data/*/*/inputs/` that `predict` reads (AlphaEarth shown as its three main
components) and the maps [pipeline.sh](#quick-start-on-the-example-data) makes of them. Class colours as in
`src/marinkart/class_systems.yaml` (greenlidar habitat: `src/marinkart/greenlidar/habitat.py`); "Habitat split by
substrate" is coloured by substrate. Helofytt and littoral basin polygons are drawn 4 m wider than they are, to show
at this scale.

## Install

Needs [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 if needed), [Git LFS](https://git-lfs.com/) for the
rasters, point clouds and models (0.8 GB), and GDAL's command-line tools (`gdal_translate`, used by `sat`; e.g.
`apt install gdal-bin`). The code is the `naturkart-marint` folder of
[nk-fieldgeo](https://github.com/Naturkart-miljodir/nk-fieldgeo); the clone below leaves the large files of every
folder out, and `git lfs pull --include` fetches this folder's:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Naturkart-miljodir/nk-fieldgeo.git
cd nk-fieldgeo/naturkart-marint
git lfs install && git lfs pull --include="naturkart-marint/**"
uv sync
uv run marinkart --help
```

Every command below runs from this folder.

The geospatial libraries are pinned to the versions the delivered maps were made with. Everything runs on a CPU;
`predict --device cuda` uses a GPU.

## Pipeline

| Product | Commands | Input | Output |
|---|---|---|---|
| greenlidar | `greenlidar prepare`, `predict`, `postprocess` | classified green lidar point clouds (LAS/LAZ with the seabed and marine vegetation classes and RGB), a 1 m depth raster | 1 m probabilities and classes of substrate (soft, mixed, stones/boulders, bedrock) and vegetation (none, eelgrass, brown algae); the habitat raster and polygons (SEDIMENT, ANGIO, BROWN_ALGAE, NO_SIGNAL), and the same polygons split by substrate |
| sat | `sat predict`, `sat postprocess` | Sentinel-2 mosaic, AlphaEarth embeddings and bathymetry (10 m); a sea mask and processing tiles | substrate and vegetation probabilities, classes and uncertainty (mean of 5 models); the habitat raster (ROCK, SEDIMENT, ALGAE, ANGIO, DEEP, ANTHRO) and polygons |
| helofytt | `helofytt predict`, `postprocess` | orthophoto (0.5 m), DTM and canopy height (1 m); water mask, coastline band, buildings, roads | probability (0.5 m); every detection, and the filtered detections |
| littoralbasseng | `littoralbasseng predict`, `postprocess` | orthophoto (0.5 m), DTM (1 m); water mask, coastline band, buildings, roads, canopy height, strandberg | probability (0.5 m); every detection, and the filtered detections |

The postprocessing repeats the delivered runs; every default is the delivered setting:

- **greenlidar**: the habitat classes come from the two model heads by rules: eelgrass only on soft or mixed bottom
  and only where P(vegetation) is at least 0.7, brown algae on any bottom. Every class to 8 m depth, only sediment
  from 8 to 10 m, sediment or no recoverable signal (NO_SIGNAL) from 10 to 15 m, no recoverable signal beyond, nothing
  deeper than 30 m. Probabilities smoothed (σ 2 cells); regions under 25 m² merge into a neighbour, or are left without
  a class where none can take them. `substrate_vegetation_polygons.gpkg` is the habitat map split by the substrate
  class: the form the lidar maps took as annotations in the satellite training labels.
- **sat**: rule C merges the heads into the habitat classes (eelgrass predicted on hard bottom counts as brown algae;
  DEEP is no recoverable signal from the bottom). `marinkart polygons run` with `configs/postprocess/sat_t19.yaml`
  (scenario T19) makes the polygons: no smoothing at 10 m, minimum mapping unit 1,000 m² (500 m² for eelgrass and
  rock), smoothed outlines, the mean probability of every class per polygon.
- **helofytt** and **littoralbasseng**: thresholded, sieved and smoothed polygons with attributes, and a filtered
  product ([below](#helofytter-and-littoral-basins-many-false-positives)).

The models were trained with Field Geospatial's training frameworks (geoml for the raster models, pcml for the point
cloud model), which are company IP and not part of this package; it holds the forward pass of each network, the
trained weights and the training configs. See [models/README.md](models/README.md), also for how close the example runs
come to the delivered maps.

## Quick start on the example data

Run from this folder. The areas are described in [data/README.md](data/README.md).

```bash
uv run pytest -q          # about 15 seconds
./pipeline.sh             # every product on its example areas, into outputs/
uv run --group figures python scripts/examples/example_figure.py   # the figure above, from outputs/
```

[pipeline.sh](pipeline.sh) holds the commands of every product in order (`./pipeline.sh outputs sat` runs one). On a
32-thread CPU it takes about 6.5 minutes, most of it the greenlidar prediction (2-2.5 minutes per area); a prediction
needs at most 2.8 GB of RAM. The final maps are `outputs/greenlidar/*/habitat/habitat_polygons.gpkg`,
`outputs/sat/*/postprocess/habitat_polygons.gpkg` and `outputs/{helofytt,littoralbasseng}/*/postprocess/*.gpkg`.

## Helofytter and littoral basins: many false positives

**Both products are candidates for review, not verified occurrences.** Neither is field-verified, and both detect
much that is not there:

- **Helofytter**: the training set is small, 133 reed beds digitised from aerial photos, mostly in the south of
  Norway; most of the detected area lies in Nordland and Troms, which has not been reviewed.
- **Littoral basins**: an orthophoto and a terrain model cannot establish salinity or the connection to the sea, and
  shadows, dark fractures and green surfaces are detected as basins.

The `postprocess` step therefore writes two GeoPackages: every detection (`<name>_ge<T>.gpkg`), and a filtered,
conservative selection (`<name>_ge<T>_filtered.gpkg`) that removes the clearest false detections. Nationally the filter
kept 14,869 of 19,494 helofytt polygons (3,333 of 4,828 ha) and 266,033 of 1,595,722 littoral basin polygons (2,781 of
32,420 ha). Even the filtered product should be reviewed, or filtered further with the attributes, before it is used:

| | helofytt (`helofytt postprocess`) | littoralbasseng (`littoralbasseng postprocess`) |
|---|---|---|
| every detection | smoothed probability (σ 4 px) at least 95 %, regions and holes under 16 px (4 m²) removed, median elevation at most 3 m; not cut to the coastline band, `in_aoi` marks the polygons touching it | smoothed probability (σ 2 px) at least 80 %, regions and holes under 64 px (16 m²) removed; only inside the 50 m band on land, never at sea |
| filter | `dist_shore` between -30 and 30 m, `area_m2` under 10 ha, `fkb_overlap` empty, `chm_p50` at most 5 m or unknown | `fkb_overlap` empty, `dist_shore` 1 to 50 m, `chm_p90` at most 1 m or unknown, `in_strandberg` |
| why | reed beds grow at the shoreline; buildings and roads are not reed beds; large polygons and tall "vegetation" over open water are artefacts of the canopy height model (power lines and bridges) | basins lie on bare rock near the shore: not on buildings or roads, not under vegetation, on the lavland map's strandberg |

The attributes, written on both products, and where they are computed (`src/marinkart/detections.py`, used by
`src/marinkart/{helofytt,littoralbasseng}/postprocess.py`):

| Attribute | Meaning | Function |
|---|---|---|
| `p25`, `p50`, `p75` | quartiles of the probability inside the polygon (percent) | `vectorize` |
| `area_m2`, `threshold`, `in_aoi` | area, the probability threshold, touches the AOI | `vectorize` |
| `dist_shore` | metres to the shoreline (the water mask's boundary); helofytt signed: positive at sea, negative on land, 0 on the shoreline | `shoreline_distance` |
| `fkb_overlap` | the `--overlap` layers the polygon touches: `bygning`, `veg`, `bygning,veg` or empty | `overlaps` |
| `chm_p50` (helofytt), `chm_p90` (littoral) | median / 90th percentile of the canopy height inside the polygon (m), empty without lidar | `raster_percentile` |
| `dtm_median` | median elevation (m above sea level) | `raster_percentile` |
| `in_strandberg` (littoral) | touches a strandberg (NA-TC01) polygon | `touches` |
| `false_positive` (littoral) | empty, for a reviewer to fill in | |

Every filter limit is an option of `postprocess` (`--shore-max`, `--area-max`, `--chm-max`, `--shore-min`,
`--threshold(s)`, ...), so a stricter run needs no code. A stricter selection from the delivered files works the same
way, for example a higher median probability (`p50`) or a smaller `dist_shore`. In the deliveries `fkb_overlap` came
from the kommune's FKB-Bygning and FKB-Veg surfaces, hence its name; the examples use OpenStreetMap buildings and roads
in their place (see [Licences and external data](#licences-and-external-data) and [data/README.md](data/README.md)).

## Greenlidar: the small polygons are fixed

The delivered greenlidar habitat polygons hold many very small polygons (whole Runde survey: 3,422 of 4,398 under
25 m², 2,895 under 5 m²); the delivery's README lists them as a known issue. In this package every region still under
25 cells after the depth rules is left without a class, so every region of the class raster has at least 25 cells; the
outline smoothing still makes some narrow polygons smaller (whole Runde survey: 101 of 1,080 under 25 m², 3 under
5 m²). The habitat class is otherwise unchanged: on the example areas it equals the delivered raster on 99.9 % (Runde)
and 99.7 % (Fjøløy) of the cells both map.

## Layout

| Folder | Content |
|---|---|
| `src/marinkart/greenlidar/` | the point-cloud input (`points.py`: bottom cells, features, intensity table), the network's forward pass in plain PyTorch (`network.py`), the windowed prediction (`predict.py`) and the habitat rules and polygons (`habitat.py`) |
| `src/marinkart/inference/` | the raster models: U-Net decoders, window lattice, blending, ensemble and uncertainty (sat, helofytt, littoralbasseng) |
| `src/marinkart/sat/` | merge rules B and C into the habitat raster |
| `src/marinkart/postprocess/` | probabilities to polygons (`marinkart polygons`): smoothing, sieve, minimum mapping unit, burn-in, outline smoothing, attributes |
| `src/marinkart/detections.py`, `helofytt/`, `littoralbasseng/` | the detection polygons, their attributes and the filters |
| `configs/` | `postprocess/sat_t19.yaml` (the delivered satellite polygons), `training/` (the training config of every model) |
| `models/` | the trained weights, see [models/README.md](models/README.md) |
| `data/` | the six example areas, see [data/README.md](data/README.md) |
| `docs/` | the figure above |
| `pipeline.sh` | every product on its example areas |
| `scripts/examples/` | how `data/` was cut from the national data (`make_examples.sh`; needs that data, not runnable here) and the figure above (`example_figure.py`) |
| `scripts/export_*_checkpoint.py` | how `models/` was made from the training checkpoints (needs those checkpoints) |
| `tests/` | `uv run pytest -q` |

## Licences and external data

Every data file names its dataset in the `SOURCES.json` next to it; check a dataset's terms before passing it on. No
depth beyond 30 m is included (see [data/README.md](data/README.md)).

**FKB is not in this repository.** The Marint Naturkart delivery used FKB (Kartverket's detailed base map) for the
water mask and the coastline band (helofytter, littoral basins), the satellite map's sea mask, buildings, roads, and
the floating docks burned in as ANTHRO. FKB is licensed to Norge digitalt parties and cannot be published in an
open-access repository, so the examples use open data in its place, and their results differ a little from the
delivered ones (numbers in [data/README.md](data/README.md)):

- **N50 Kartdata** (Kartverket, CC BY 4.0), the sea (Arealdekke, objtype Havflate): the water mask and the coastline
  band (helofytter, littoral basins) and the sea mask (satellite map), in place of the full-resolution FKB sea out to
  the grunnlinje + 1 nautical mile.
- **OpenStreetMap** (© OpenStreetMap contributors, ODbL 1.0; Geofabrik extracts of 14 September 2026): buildings, and
  roads as lines buffered by 2 m, for `fkb_overlap`, in place of the kommune's FKB-Bygning and FKB-Veg surfaces.
  `buildings.gpkg` and `roads.gpkg` are under the ODbL.
- **No burn layer**: the delivered satellite map burned the FKB floating docks (FKB-BygnAnlegg, Flytebrygge) in as
  ANTHRO; the examples map no ANTHRO.

Every vector layer is an input, so with FKB the commands run unchanged (`sat postprocess --burn-layer` takes the
floating docks).

Other data:

- **Orthophoto** MosaikkOmlopNorge 2025 (Norge i bilder, Kartverket / Geovekst) and **DTM and
  canopy height** (Kartverket, hoydedata.no, CC BY 4.0): crops in `data/helofytt/` and `data/littoralbasseng/`.
- **Strandberg** (NA-TC01) from Field Geospatial's lavland naturkart delivered to Miljødirektoratet (1 December 2026).
- **Sentinel-2**: a May-August 2024-2025 percentile mosaic made by Field Geospatial, containing modified Copernicus
  Sentinel data (ESA).
- **AlphaEarth Foundations Satellite Embedding** 2025 (Google and Google DeepMind, CC BY 4.0).
- **Bathymetry**: NIVA's DEM50 depth model with gaps filled, clamped at 30 m.
- **Airborne green lidar**: the Runde 2026 survey (Teledyne CZMIL, processed by Field Geospatial) and the Fjøløy 2021
  survey (Kartverket's MGK ALB pilot, hoydedata.no); the standard LAS dimensions and RGB only.
