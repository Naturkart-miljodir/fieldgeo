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

The maps of the 2026 delivery. Each folder's README describes how they are made and what each output holds.

| Product | Description | URL |
| ------- | ----------- | --- |
| NiN 3.0 hovedtype map, Naturkart Fjell | Main nature types in the fjell zone: 15 predicted classes (hovedtyper, water, snow and ice) plus farmland and built-up areas from the grunnkart. Predicted at 1 m from orthophoto, terrain, canopy height and AlphaEarth (ensemble of 24 members); delivered as polygons, sea removed, clipped to the fjell zone, one GeoPackage per fylke with a QGIS style. `naturkart predict`, `postprocess`, `scripts/delivery/run_after_steps.sh` | [maps](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/) · [code](naturkart-fjell-lavland/README.md#pipeline) |
| NiN 3.0 hovedtype map, Naturkart Lavland | Main nature types in the lavland zone: 27 classes (hovedtyper, water, farmland, built-up and urban green areas). Same inputs and delivery form as fjell (ensemble of 30 members), clipped to the lavland zone. `naturkart predict`, `postprocess`, `scripts/delivery/run_after_steps.sh` | [maps](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/) · [code](naturkart-fjell-lavland/README.md#pipeline) |
| Local environmental variables (LM), Naturkart Fjell | The fjell hovedtype polygons split by the levels of four lokale miljøvariabler: vannmetning (LM-VM), kildevannspåvirkning (LM-KI), uttørkingsfare (LM-UF) and snødekkebetinget vekstsesongreduksjon (LM-SV); one layer per variable, plus a version with adjacent levels merged. `naturkart predict`, `postprocess-lm` | [maps](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/) · [code](naturkart-fjell-lavland/README.md#pipeline) |
| Green lidar habitat maps (`nkm-lidar-fly-seabee-habitat`) | Substrate, vegetation and habitat maps (sediment, eelgrass, brown algae, no recoverable signal) of the airborne green lidar surveys, 1 m. `marinkart greenlidar` | [maps](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/) · [code](naturkart-marint/README.md#pipeline) |
| Satellite habitat map (`nkm-satellitt-habitat`) | National habitat map from Sentinel-2, AlphaEarth and bathymetry, 10 m (rock, sediment, brown algae, eelgrass, no recoverable signal, anthropogenic). `marinkart sat` | [maps](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/) · [code](naturkart-marint/README.md#pipeline) |
| Helofyttsump (`nkm-nin-hovedtyper`, layer `na_mb01_omr`) | Reed beds from orthophoto, terrain and canopy height. `marinkart helofytt` | [maps](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/) · [code](naturkart-marint/README.md#pipeline) |
| Littoral basins (`nkm-nin-hovedtyper`, layer `na_mc03_omr`) | Rock pools from orthophoto and terrain. `marinkart littoralbasseng` | [maps](https://dataleveranser.miljodirektoratet.no/nedlasting/c1a365bf-ddfd-49ed-af75-a6f9da8ad011/) · [code](naturkart-marint/README.md#pipeline) |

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

- **Hardware:**
  - **CPU / GPU:** a CPU is enough for every command; a GPU is optional (`predict --device cuda`).
  - **Memory (RAM):** up to 10 GB for a naturkart-fjell-lavland hovedtype prediction of an example area; at most
    2.8 GB for naturkart-marint.
  - **Storage:** 1.05 GB (naturkart-fjell-lavland) and 0.81 GB (naturkart-marint) of large files, plus the Python
    environment and the outputs.
  - **Performance:** `pipeline.sh` on the example data takes about 12 minutes on a 16-thread CPU
    (naturkart-fjell-lavland) and about 6.5 minutes on a 32-thread CPU (naturkart-marint).
  - **Tested on:** Ubuntu 24.04, Intel Core i9-13900K (32 threads), 125 GB RAM, NVIDIA GeForce RTX 4090 (24 GB).
- **Runtime environment:** local PC with Linux (tested on Ubuntu 24.04; the `pipeline.sh` scripts need Bash). System
  dependencies outside the Python environment:
  - [Git LFS](https://git-lfs.com/), for the rasters, point clouds and models;
  - GDAL's command-line tools (e.g. `apt install gdal-bin`; tested with GDAL 3.8): `gdal_translate` for the
    `sat` step of naturkart-marint and `ogr2ogr` for the split per fylke in naturkart-fjell-lavland. The Python
    packages bring their own GDAL.
- **Software:** none beyond the above. A GIS such as QGIS is useful for viewing the GeoTIFF and GeoPackage outputs.
- **AI tools:** Claude Code (Anthropic, Claude Opus models) was used to write the code, tests and documentation of
  both folders. The code has tests, and the runs on the example data are compared with the delivered maps in
  [naturkart-fjell-lavland/models/README.md](naturkart-fjell-lavland/models/README.md#how-close-the-reruns-are-to-the-delivered-maps)
  and [naturkart-marint/data/README.md](naturkart-marint/data/README.md). The instruction files used with it hold
  internal project paths and notes and are not included.
- **Programming languages:** Python 3.12 or newer (uv installs it if needed); Bash for `pipeline.sh`.
- **Analysis environment definition:** `pyproject.toml` and `uv.lock` in each folder; `uv sync` recreates the
  environment with the pinned versions. The geospatial libraries are pinned to the versions the delivered maps were
  made with.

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

Each folder is developed, tested and run on its own, from inside the folder:

```bash
uv sync                 # environment from pyproject.toml + uv.lock
uv run pytest -q        # tests
./pipeline.sh           # every step on the example data, in order (writes to outputs/)
```

The steps, their inputs and the example data are described in each folder's README. Changes go through a pull
request to `main`. The tools of the 2025 delivery are described in [delivery-2025/README.md](delivery-2025/README.md).

## Documentation

Each project folder documents itself:

- **naturkart-fjell-lavland:** [README.md](naturkart-fjell-lavland/README.md) (pipeline, quick start, licences),
  [models/README.md](naturkart-fjell-lavland/models/README.md), [data/README.md](naturkart-fjell-lavland/data/README.md),
  and READMEs for the rule, calibration and zone scripts under `scripts/`.
- **naturkart-marint:** [README.md](naturkart-marint/README.md) (pipeline, quick start, known limitations, licences),
  [models/README.md](naturkart-marint/models/README.md), [data/README.md](naturkart-marint/data/README.md) (example
  data and their comparison with the delivered maps).

The methods and results are described in the project report (see Releases above).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
