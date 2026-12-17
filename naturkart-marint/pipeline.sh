#!/bin/bash
# Every product on its example areas in data/: predict and postprocess (README.md), with the models in models/.
#
#   ./pipeline.sh [OUT_DIR] [PRODUCT ...]    (default: outputs, every product; must be on a local disk)
#
# PRODUCT: greenlidar, sat, helofytt, littoralbasseng. Run from this folder. Optional environment: DEVICE
# (torch device for predict, default cpu), THREADS (predict on CPU), WORKERS (sat postprocess), MARINKART (how to call
# the package; default through uv).
set -euo pipefail
OUT=${1:-outputs}
shift || true
PRODUCTS=("$@")
[ ${#PRODUCTS[@]} -gt 0 ] || PRODUCTS=(greenlidar sat helofytt littoralbasseng)
DEVICE=${DEVICE:-cpu}
read -r -a MK <<< "${MARINKART:-uv run marinkart}"
log() { echo "$(date '+%F %T') [pipeline] $*"; }
[ -f configs/postprocess/sat_t19.yaml ] || { log "run from the repository root"; exit 2; }
if grep -rqI --include='*.tif' --include='*.laz' --include='*.safetensors' '^version https://git-lfs' models data; then
  log "the rasters, point clouds and models are Git LFS pointers: run 'git lfs install' and 'git lfs pull' first"
  exit 1
fi
threads=(${THREADS:+--threads "$THREADS"})

greenlidar() {  # AREA: the point cloud -> bottom cells -> 1 m substrate and vegetation -> habitat map
  local d=data/greenlidar/$1 o=$OUT/greenlidar/$1
  log "greenlidar $1: prepare"
  rm -rf "$o/prepared"  # prepare refuses an existing folder
  "${MK[@]}" greenlidar prepare --inputs "$d/inputs/inputs.yaml" --output-dir "$o/prepared"
  log "greenlidar $1: predict"
  "${MK[@]}" greenlidar predict --model models/greenlidar/marine_v5_final --prepared "$o/prepared" \
    --aoi "$d/aoi_predict.gpkg" --output-dir "$o/maps" --device "$DEVICE" "${threads[@]}"
  log "greenlidar $1: postprocess (habitat rasters and polygons)"
  "${MK[@]}" greenlidar postprocess --maps "$o/maps" --depth "$d/inputs/depth.tif" --aoi "$d/aoi_predict.gpkg" \
    --output-dir "$o/habitat"
}

sat() {  # AREA: Sentinel-2 + AlphaEarth + bathymetry -> substrate and vegetation (5 seeds) -> rule C -> T19 polygons
  local d=data/sat/$1 o=$OUT/sat/$1
  log "sat $1: predict"
  "${MK[@]}" sat predict --model models/sat/subveg_ensemble --inputs "$d/inputs/inputs.yaml" \
    --aoi "$d/aoi_predict.gpkg" --output-dir "$o/predict" --device "$DEVICE" "${threads[@]}"
  log "sat $1: postprocess (habitat raster, rule C, and polygons, scenario T19)"
  "${MK[@]}" sat postprocess --predictions "$o/predict" --aoi "$d/postprocess/sea.gpkg" \
    --tiles "$d/postprocess/tile.gpkg" \
    --output-dir "$o/postprocess" ${WORKERS:+--workers "$WORKERS"}
}

detections() {  # PRODUCT AREA [extra postprocess options]: orthophoto + DTM (+ CHM) -> probability -> polygons
  local p=$1 d=data/$1/$2 o=$OUT/$1/$2
  log "$p $2: predict"
  "${MK[@]}" "$p" predict --model "$(dirname "$(ls models/$p/*/model.json)")" --inputs "$d/inputs/inputs.yaml" \
    --aoi "$d/aoi_predict.gpkg" --output-dir "$o/predict" --prefix "$p" --device "$DEVICE" "${threads[@]}"
  log "$p $2: postprocess (all polygons and the filtered ones)"
  "${MK[@]}" "$p" postprocess --prediction "$o/predict/${p}_${p}_raw.tif" --aoi "$d/inputs/coast_band_50m.gpkg" \
    --output-dir "$o/postprocess" --water-mask "$d/inputs/water_mask.gpkg" \
    --overlap "bygning=$d/inputs/buildings.gpkg" --overlap "veg=$d/inputs/roads.gpkg" \
    --chm "$d/inputs/chm.tif" --dtm "$d/inputs/dtm.tif" "${@:3}"
}

for product in "${PRODUCTS[@]}"; do
  case $product in
    greenlidar) greenlidar runde; greenlidar fjoloy ;;
    sat) sat hamaroy; sat langesund ;;
    helofytt) detections helofytt lindesnes ;;
    littoralbasseng) detections littoralbasseng fjoloy --strandberg data/littoralbasseng/fjoloy/inputs/strandberg.gpkg ;;
    *) log "unknown product $product"; exit 2 ;;
  esac
done
log "done: $OUT/greenlidar/*/habitat, $OUT/sat/*/postprocess/habitat_polygons.gpkg, $OUT/{helofytt,littoralbasseng}/*/postprocess"
