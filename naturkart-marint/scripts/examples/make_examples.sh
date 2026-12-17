#!/usr/bin/env bash
# Cut the example areas' inputs from the countrywide sources (FieldGeo's share, /mnt/g): point clouds with
# crop_greenlidar.py, rasters with crop_example.py, the postprocess's vector layers with make_vector_inputs.py (open
# data in place of the delivery's FKB: the N50 sea, OpenStreetMap buildings and roads). Records each file in the
# SOURCES.json next to it. Run from the repository root:
#   bash scripts/examples/make_examples.sh [greenlidar_runde greenlidar_fjoloy helofytt littoralbasseng sat_hamaroy
#                                          sat_langesund]
set -euo pipefail
unset PROJ_LIB GDAL_DATA
crop() { uv run python scripts/examples/crop_example.py "$@"; }
# vectors <inputs dir> <bounds> <helofytt|littoralbasseng> <OSM extract> [--strandberg NKL]: the postprocess's layers
# (the N50 sea, OpenStreetMap buildings and roads)
vectors() { uv run python scripts/examples/make_vector_inputs.py detections "$1" --bounds="$2" --product "$3" --osm "$4" "${@:5}"; }
box() { uv run python -c "import geopandas as gpd, shapely; gpd.GeoDataFrame({'name':['$2']}, geometry=[shapely.box($3,$4,$5,$6)], crs=${7:-25833}).to_file('$1')"; }

H=/mnt/g/08_RSA_Proc/External_data/hoydedata
ORTHO=/mnt/g/08_RSA_Proc/External_data/norgeibilder/MosaikkOmlopNorge_2025/norway_ortho_50cm_25833.tif
ORTHO_SRC="Orthophoto mosaic MosaikkOmlopNorge 2025, 0.5 m (Norge i bilder, Kartverket / Geovekst)"
# the training configs name these folders *_epsg25833_20260911; they were renamed since, same files
DTM_FILLED=$H/dtm_norway_1m_25833_20260911/dtm_norway_1m_25833_20260911_filled.tif
# The littoral config reads dtm_norway_1m_25833/dtm_norway_1m_25833.tif, which on 18 November 2026 (the delivered
# run) was the DTM of 22 April 2026, since moved to deprecated/: the example prediction repeats the delivered one with
# it (99 % of pixels equal at Fjøløy) and not with the September DTM (80 %)
DTM_APRIL=$H/deprecated/dtm_norway_1m_25833_20260422/dtm_norway_1m_25833_20260422.tif
CHM=$H/chm_norway_1m_25833_20260911/chm_norway_1m_25833_20260911.tif
# OpenStreetMap: Geofabrik's free extracts of 14 September 2026 (buildings and roads)
OSM=/mnt/g/08_RSA_Proc/External_data/OSM/20260915
# the lavland strandberg of the littoral basins' filter
NKL=/mnt/g/08_RSA_Proc/Projects/20045_Lavland_naturkart/Delivery/20261201_sluttleveranse_nkl/nkl-nin-hovedtyper/gpkg/nkl-nin-hovedtyper-class_norge_2026_25833.gpkg
# the sat model's inputs, the files its training and the delivered national run read: the S2 mosaic and the
# bathymetry are local copies (the bathymetry of NIVA's Original/NIVA/raster_products/
# no.niva.nkm__nisjedata-substrat-feature_norge_dem50_depth_filled/sub-filled_uint16_cog.tif)
L=/mnt/work/datasets/marint_geoml_local/inputs
S2=$L/s2_MSIL2A_mayaug2425_m25-75_utm33_all.tif
S2_SRC="Sentinel-2 L2A percentile mosaic May-August 2024-2025 (25-75 % percentile composite), 12 bands, 10 m; FieldGeo, from Copernicus Sentinel-2 data (ESA)"
AE=/mnt/g/08_RSA_Proc/External_data/AlphaEarth/AE-2025.tif
AE_SRC="AlphaEarth Foundations Satellite Embedding 2025, 64 bands, 10 m (Google and Google DeepMind, CC BY 4.0)"
BATHY=$L/sub-filled_uint16_cog.tif
BATHY_SRC="Depth model DEM50, gaps filled (NIVA, Nisjedata substrat feature norge_dem50_depth_filled), 50 m, uint16 (depth = raw x 0.0237381 - 1550.024 m)"

# the greenlidar model's inputs: the classified surveys with RGB, their 1 m depth rasters, and the delivered prediction
# input of each survey (for the intensity table the delivered run used)
RUNDE="/mnt/g/07_ALS_Proc/02_Active_Projects_ALB/85017B ALB_Runde_2026/04_ProductGeneration/99_FullWaveformRAWData/_experiments"
FJOLOY=/mnt/g/08_RSA_Proc/External_data/hoydedata/greenlidar_norway/Fjoeloey_vaar_MGK_ALB_Pilot_2021
GREEN_PRED=/mnt/work/datasets/marine_v5/predict

greenlidar_runde() {
  # Runde (Herøy 1515): a 400 x 400 m box (+ 48 m context), depth 0-30 m, median 6.9 m
  uv run python scripts/examples/crop_greenlidar.py --tiles "$RUNDE/tiles_rgb" --glob '*.las' --epsg 25832 \
    --box 18068 6948645 18468 6949045 --bottom 40,46 --surface 41 --depth "$RUNDE/rasters_v3f/survey_depth.tif" \
    --prediction-input $GREEN_PRED/runde.copc.laz --window-origin 10125.871 6945995.356 --rgb-bits 8 \
    --source "Airborne green lidar survey Runde 2026 (Teledyne CZMIL), classified point cloud (edited classes; 40 seabed, 41 water surface, 46 marine vegetation), RGB from the survey's orthophoto" \
    --depth-source "Water depth per 1 m cell (water surface minus cleaned seabed, metres, positive down) from the same survey" \
    --out data/greenlidar/runde
}

greenlidar_fjoloy() {
  # Fjøløy (Stavanger 1103): a 400 x 400 m box (+ 48 m context) of the 2021 pilot, depth 0-9 m, median 2.6 m;
  # an older survey with other class codes
  uv run python scripts/examples/crop_greenlidar.py --tiles $FJOLOY/data_rgb --glob '*.laz' --epsg 25832 \
    --box -39149 6589615 -38749 6590015 --bottom 26,29 --surface 27 --depth $FJOLOY/fjoloy/rasters/survey_depth.tif \
    --prediction-input $GREEN_PRED/fjoloy.copc.laz --window-origin -40042.46 6587098.149 --rgb-bits 16 \
    --source "Airborne green lidar Fjøløy 2021 (MGK ALB pilot, Kartverket, hoydedata.no), classified point cloud (26 seabed, 27 water surface, 29 vegetation), RGB from the 2021 orthophoto" \
    --depth-source "Water depth per 1 m cell (water surface minus seabed, metres, positive down) from the same point cloud" \
    --out data/greenlidar/fjoloy
}

helofytt() {
  # Lindesnes (4205): 2.5 x 2 km in split tile 32912 of the test split (splits_test_marint.gpkg: no training
  # label there), 18 of the delivery's filtered reed beds. The delivered run of 4205 put its windows at
  # x 29390 + k 480, y 6468634 - k 480. The box's corner lies half a metre west and south of such a point: the window
  # lattice rounds the area's corner as geoml does (+0.5 map units, then truncate: one pixel at 0.5 m), which puts
  # the first window on it and the example prediction on the delivered windows. The windows reach up to one window
  # (512 m) past the box's east and south edges: inputs = box + 16 m west/north, + 512 m east/south
  local d=data/helofytt/lindesnes b=--bounds=50973.5,6455082,54001.5,6457610
  crop $d/inputs/rgb.tif $ORTHO "$b" --source "$ORTHO_SRC"
  crop $d/inputs/dtm.tif $DTM_FILLED "$b" --source "Terrain model DTM 1 m (Kartverket, hoydedata.no), gaps filled"
  crop $d/inputs/chm.tif $CHM "$b" --source "Canopy height model (DSM - DTM) 1 m, from Kartverket's hoydedata.no"
  vectors $d/inputs "${b#--bounds=}" helofytt $OSM/sorlandet-260914-free.gpkg/sorlandet.gpkg
  printf '# Input rasters of models/helofytt/v2, relative to this file (the first sets the output CRS).\nrgb: rgb.tif\ndtm: dtm.tif\nchm: chm.tif\n' > $d/inputs/inputs.yaml
  box $d/aoi_predict.gpkg lindesnes 50989.5 6455594 53489.5 6457594
}

littoralbasseng() {
  # Fjøløy (Stavanger, 1103): 1.5 x 2 km inside the 2021 green-lidar pilot (the greenlidar example area); the
  # delivered run of 1103 put its windows at x -39952 + k 480, y 6608492 - k 480, and the box's corner lies half a
  # metre west and south of such a point (see helofytt); inputs as for helofytt
  local d=data/littoralbasseng/fjoloy b=--bounds=-39968.5,6587739.5,-37936.5,6590267.5
  crop $d/inputs/rgb.tif $ORTHO "$b" --source "$ORTHO_SRC"
  crop $d/inputs/dtm.tif $DTM_APRIL "$b" --source "Terrain model DTM 1 m (Kartverket, hoydedata.no), version of 22 April 2026, not gap-filled"
  # the postprocess's chm_p90 (not a model input)
  crop $d/inputs/chm.tif $CHM "$b" --source "Canopy height model (DSM - DTM) 1 m, from Kartverket's hoydedata.no"
  vectors $d/inputs "${b#--bounds=}" littoralbasseng $OSM/vestlandet-260914-free.gpkg/vestlandet.gpkg --strandberg $NKL
  printf '# Input rasters of models/littoralbasseng/50cm_v1, relative to this file (the first sets the output CRS).\nrgb: rgb.tif\ndtm: dtm.tif\n' > $d/inputs/inputs.yaml
  box $d/aoi_predict.gpkg fjoloy -39952.5 6588251.5 -38452.5 6590251.5
}

lattice_bounds() {
  # lattice_bounds <model folder> <xmin ymin xmax ymax>: extent of the model's lattice windows over the box
  uv run python -c "
import json, shapely
from affine import Affine
from marinkart.inference.rasters import make_windows
w = json.load(open('$1/model.json'))['window']
ws = make_windows(shapely.box($2, $3, $4, $5), Affine(w['resolution'], 0, 0, 0, -w['resolution'], 0), w['size'], w['stride'], tuple(w['origin']))
print(len(ws), ','.join(str(f(v[i] for v in ws)) for i, f in enumerate((min, min, max, max))))"
}

sat() {
  # sat <name> <box>: the box lies in the interior of one window of the delivered national window lattice
  # (models/sat/subveg_ensemble/model.json window.origin; 1024 px every 768 px, so a window's pixels 256-768 are
  # covered by no other window), and the inputs are that window. The bathymetry is read onto the S2 grid as the model
  # reads the 50 m source and clamped at -30 m (graded data); with the full depths the example repeats the delivered
  # map, the clamp changes it a little (see data/README.md)
  local d=data/sat/$1 n w
  read -r n w < <(lattice_bounds models/sat/subveg_ensemble $2)
  [ "$n" = 1 ] || { echo "$1: the box meets $n windows, not 1"; exit 1; }
  crop $d/inputs/s2.tif $S2 --bounds=$w --source "$S2_SRC"
  crop $d/inputs/ae.tif $AE --bounds=$w --source "$AE_SRC" --no-overviews
  crop $d/inputs/bathy.tif $BATHY --bounds=$w --read-as EPSG:32633,10 --min-depth -30 --source "$BATHY_SRC" \
    --note "on the S2 10 m grid in EPSG:32633 as the model reads the 50 m EPSG:25833 source; scale/offset kept"
  printf '# Input rasters of models/sat/subveg_ensemble, relative to this file (the first sets the output CRS).\ns2: s2.tif\nae: ae.tif\nbathy: bathy.tif\n' > $d/inputs/inputs.yaml
  box $d/aoi_predict.gpkg $1 $2 32633
  local b=($2)
  uv run python scripts/examples/make_vector_inputs.py sat $d/postprocess --bounds="${b[0]},${b[1]},${b[2]},${b[3]}"
}

sat_hamaroy() {
  # Hábmer - Hamarøy (1875), Nordland: 5.1 x 3.5 km of shallow sand bays and channels in test tile 14107
  # (splits_test_marint.gpkg: no training label there)
  sat hamaroy "516670 7541630 521790 7545135"
}

sat_langesund() {
  # Langesund - Brevik (Bamble 4012 / Porsgrunn 4001), Telemark: 4 x 5.1 km of inlets and skerries in test tile
  # 6008; no test tile nearer Tromøya has shallow water
  sat langesund "195225 6549910 199230 6555030"
}

areas=("$@")
[ ${#areas[@]} -gt 0 ] || areas=(greenlidar_runde greenlidar_fjoloy helofytt littoralbasseng sat_hamaroy sat_langesund)
for area in "${areas[@]}"; do "$area"; done
