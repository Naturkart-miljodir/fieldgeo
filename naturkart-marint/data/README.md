# Example data

Six small example areas, one or two per product, used by `pipeline.sh` (predict and postprocess) and the tests. Boxes
in EPSG:25833 (ETRS89 / UTM 33N) unless stated.

| Folder | Product | Box (xmin, ymin, xmax, ymax) | Size |
|---|---|---|---|
| `greenlidar/runde/` | airborne green lidar, Runde 2026 (Møre og Romsdal) | 18068, 6948645, 18468, 6949045 | 400 x 400 m |
| `greenlidar/fjoloy/` | airborne green lidar, Fjøløy 2021 (Rogaland) | -39149, 6589615, -38749, 6590015 | 400 x 400 m |
| `sat/hamaroy/` | satellite habitat (Nordland) | 516670, 7541630, 521790, 7545135 (EPSG:32633) | 5.1 x 3.5 km |
| `sat/langesund/` | satellite habitat (Telemark) | 195225, 6549910, 199230, 6555030 (EPSG:32633) | 4.0 x 5.1 km |
| `helofytt/lindesnes/` | helofytter (Agder) | 50989.5, 6455594, 53489.5, 6457594 | 2.5 x 2.0 km |
| `littoralbasseng/fjoloy/` | littoral basins (Rogaland) | -39952.5, 6588251.5, -38452.5, 6590251.5 | 1.5 x 2.0 km |

Each area folder holds:

- `aoi_predict.gpkg`: the box, the area `predict` maps.
- `inputs/`: what `predict` reads, named in `inputs/inputs.yaml`, and for helofytt and littoral basins the vector
  layers `postprocess` reads. The rasters are cut on their source's pixel grid with a margin around the box, so the
  windows at the box edge see the same context as in production.
- `postprocess/` (sat only): the sea mask and the processing tiles of `sat postprocess`.

`SOURCES.json` next to the files names the dataset of every file and how it was cut. The scripts that made them are in
`scripts/examples/` (`make_examples.sh`); they read the national data and are not runnable without it.

## Depths are cut at 30 m

Depths beyond 30 m are graded data and none are shared. Every input that carries depth is cut at 30 m, and
`tests/test_example_data.py` checks it:

- greenlidar: points more than 30 m below the water surface (the 95th percentile of the surface class) are removed from
  `cloud.laz` and cells deeper than 30 m left empty in `depth.tif`. Runde: 849 points and 17 cells; Fjøløy: none
  (deepest 9 m).
- sat: in `bathy.tif` every pixel deeper than 30 m is set to 30 m (Hamarøy 183,492 pixels, Langesund 305,871; the
  model's 1024-pixel window reaches far beyond the box). The model sees the bathymetry over the whole window, so the
  clamp changes its output in the box as well, also in shallow water:

  | | same class as delivered: substrate | vegetation | of which 0-10 m: substrate | vegetation |
  |---|---:|---:|---:|---:|
  | Hamarøy | 97.6 % | 97.7 % | 95.8 % | 96.1 % |
  | Langesund | 94.0 % | 95.7 % | 91.9 % | 93.6 % |

  With the unclamped bathymetry the same pixels agree on 99.97-99.98 %.

## Greenlidar

`cloud.laz` holds the classified points of the survey in the box plus 48 m of context, in the survey's CRS
(EPSG:25832), with the standard LAS dimensions and the points' RGB only. The classes the model reads are seabed and
marine vegetation: 40 and 46 at Runde, 26 and 29 at Fjøløy (an older survey with the older class codes); `inputs.yaml`
names them and the RGB bit depth.
`intensity_table.json` maps the survey's intensities to the normalised intensity the model was trained with; without
one, `greenlidar prepare` builds it from the cloud's own bottom points. `window_origin` in `inputs.yaml` puts the 32 m
windows on the lattice of the delivered run, so the maps can be compared cell by cell. `depth.tif` (1 m) decides the
depth zones of the habitat map.

Both surveys are among the six the model was trained on, so the boxes are examples, not held-out test areas. Runde
(2026): depth 0-30 m, median 6.9 m; Fjøløy (2021, Kartverket's MGK ALB pilot): depth 0-9 m, median 2.6 m.

## Sat

`inputs/` holds one 1024 x 1024 pixel window (10 m, EPSG:32633) on the lattice the delivered national run used, around
the box: `s2.tif` (Sentinel-2 L2A percentile mosaic, 12 bands), `ae.tif` (AlphaEarth 2025, 64 bands), `bathy.tif`
(NIVA's DEM50, resampled to the Sentinel-2 grid as the model reads it, uint16 with the source's scale and offset kept).
Both boxes lie entirely within test tiles held out from training: no training label lies in either (Langesund holds 3
test annotations, 0.59 ha).

`postprocess/` holds open data in place of the delivery's FKB layers (FKB cannot be published in this repository; see
the [README](../README.md#licences-and-external-data)): `sea.gpkg`, the sea of N50 Kartdata (Arealdekke, Havflate) cut
to the box, where the delivery used the full-resolution FKB sea (out to the grunnlinje + 1 nautical mile, molos and
quays cut out); `tile.gpkg`, the box cut at the 50 km cell lines of the delivered national run, which had one
processing tile per cell (Langesund lies in two cells). The delivery also burned the FKB floating docks (Flytebrygge)
in as ANTHRO, Hamarøy 1 polygon (201 m²) and Langesund 54 (0.58 ha); the examples have no burn layer and map no ANTHRO.
The N50 sea covers 12.13 km² of the Hamarøy box and 9.33 km² of the Langesund box; the delivered map 12.12 and 9.36 km²:

| | polygons, example | polygons meeting the box, delivered | delivered area with the same class | the same, unclamped bathymetry |
|---|---:|---:|---:|---:|
| Hamarøy | 188 | 194 | 96.4 % | 99.72 % |
| Langesund | 106 | 181 | 95.8 % | 99.20 % |

Most of the difference is the clamp of the bathymetry at 30 m (above). The rest is the N50 shoreline (coarser than
FKB's, small skerries missing) and the floating docks: with the delivery's FKB sea and burn layer, the unclamped
example agrees on 99.87 % (Hamarøy) and 99.96 % (Langesund). The 54 floating docks are most of Langesund's difference
in polygon count. With the delivered habitat raster and the delivery's own FKB masks and burn layer of the whole cells
(not in this repository), `marinkart polygons run` with `configs/postprocess/sat_t19.yaml` gives the delivered
polygons: Hamarøy 194 of 194, 0.016 % of the area different (slivers of 23-35 m² along class boundaries); Langesund 181
of 181, 297 m² different.

## Helofytter and littoral basins

`inputs/` holds the orthophoto (`rgb.tif`, 0.5 m, MosaikkOmlopNorge 2025), the DTM and the canopy height model (1 m,
Kartverket), cut around the box with a margin of at least 16 m, and the layers of `postprocess`. The delivered runs
read FKB for the water mask, the coastline band, buildings and roads; FKB cannot be published in this repository, so
the examples carry open data in its place (see the [README](../README.md#licences-and-external-data)):

| File | Used for | Delivered run | Here |
|---|---|---|---|
| `water_mask.gpkg` | `dist_shore`; littoral basins: never detected at sea | the full-resolution FKB sea, out to the grunnlinje + 1 nautical mile | the N50 sea (Arealdekke, Havflate), cut to the inputs + 2 km (the cut edges are not shoreline) |
| `coast_band_50m.gpkg` | `--aoi`: 50 m on each side of the shoreline (helofytter), on land (littoral basins) | the kommune's band around the FKB shoreline | within 50 m of the N50 shoreline, cut to the inputs |
| `buildings.gpkg` | `fkb_overlap` = `bygning` | the kommune's FKB-Bygning surfaces | OpenStreetMap buildings meeting the inputs + 200 m |
| `roads.gpkg` | `fkb_overlap` = `veg` | the kommune's FKB-Veg surfaces | OpenStreetMap roads meeting the inputs + 200 m, lines buffered by 2 m |
| `strandberg.gpkg` | `in_strandberg` (littoral basins) | strandberg (NA-TC01) of the lavland map | the same, from its final delivery |

N50 gives the coastline rather than OpenStreetMap: OpenStreetMap's Norwegian coastline is largely N50's (the same line
on 91-100 % of its length at Lindesnes, Hamarøy and Langesund), and where it was redrawn (Fjøløy) it lies further from
the FKB shoreline (median 1.6 m, N50 0.5 m). Both have a vertex every 8-10 m, the full-resolution FKB sea one every
0.7-3.4 m.

The littoral DTM is the version of 22 April 2026 the delivered run used; with the September 2026 version 80 % of the
probability pixels are identical instead of 97.6 %. The N50 bands differ from the delivered FKB bands: helofytter
227.6 ha against 250.3 ha (26.8 ha of the delivered band lie outside, 4.1 ha of the N50 band outside the delivered
one), littoral basins 57.4 against 58.7 ha (2.5 and 1.2 ha). With the example's own predictions:

| | all polygons, example / delivered | filtered, example / delivered |
|---|---|---|
| helofytter, Lindesnes | 31 / 31, outlines 0.3 % of the area different | 19 / 17 |
| littoral basins, Fjøløy | 208 / 201, outlines 26.6 % of the area different | 59 / 57, 2.9 % |

The predictions are not the cause: with the delivered probability rasters the open layers give the same counts
(littoral outlines 24.0 % different). The helofytter keep the delivered outlines (0.09 % different) but two more pass
the filter: one of 1.5 ha touches an FKB building and one of 432 m² an FKB road, neither of which is in OpenStreetMap
(`fkb_overlap` differs on 5 of the 31 polygons, `dist_shore` on 12). The littoral basins sit on the shoreline, so the
shoreline's position moves their outlines and `dist_shore`; one basin passes the filter with `dist_shore` 2.3 m from N50 where
FKB gave 0 m, another lies in the N50 band outside the delivered one.
