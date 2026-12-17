#!/bin/bash
# The whole pipeline on the two example areas in data/: steps 1, 3 and 4 of README.md, with the models in models/.
#
#   ./pipeline.sh [OUT_DIR]    (default: outputs; must be on a local disk)
#
# Run from the repository root. Optional environment: AOI_FJELL and AOI_LAVLAND (the areas to map), THREADS (predict),
# WORKERS (postprocess), NATURKART and PYTHON (how to call the package and Python; default through uv).
set -euo pipefail
OUT=${1:-outputs}
AOI_FJELL=${AOI_FJELL:-data/fjell/aoi_predict.gpkg}
AOI_LAVLAND=${AOI_LAVLAND:-data/lavland/aoi_predict.gpkg}
read -r -a NK <<< "${NATURKART:-uv run naturkart}"
log() { echo "$(date '+%F %T') [pipeline] $*"; }
[ -f configs/postprocess/fjell.yaml ] || { log "run from the repository root"; exit 2; }
if grep -rqI --include='*.tif' --include='*.safetensors' '^version https://git-lfs' models data; then
  log "the rasters and models are Git LFS pointers: run 'git lfs install' and 'git lfs pull' first"
  exit 1
fi
command -v ogr2ogr > /dev/null || { log "ogr2ogr (GDAL command line tools) not found"; exit 1; }

log "1 NiN labels: harmonize every source, two expert reviews (classes; the snøleie level LM-SV of the snow beds),"
log "  combine them with the reviews, make the hovedtype and LM training labels"
for c in configs/nin/datasets/*.yaml; do
  "${NK[@]}" nin harmonize "$c" --output-dir "$OUT/nin/harmonized"
done
rm -rf "${OUT:?}/nin/reviews" && mkdir -p "$OUT/nin/reviews" && cp -r data/nin/reviews/. "$OUT/nin/reviews/"
for r in example_fjell example_fjell_snowbed; do  # the second asks for the snøleie level of the first's snow beds
  "${NK[@]}" nin review create "configs/nin/reviews/$r.yaml" --source "$OUT/nin/harmonized" \
    --reviews-dir "$OUT/nin/reviews"
  "${NK[@]}" nin review ingest "$OUT/nin/reviews/$r" "data/nin/review_exports/${r}_verdicts_Reviewer_A.csv"
done
"${NK[@]}" nin combine --harmonized-dir "$OUT/nin/harmonized" -o "$OUT/nin/combined/nin_combined.parquet" \
  --reviews-dir "$OUT/nin/reviews"
for recipe in configs/nin/ml_datasets/fjell_lavland_onehot.yaml data/fjell/lm/lm_recipe.yaml; do
  "${NK[@]}" nin ml-dataset "$recipe" --source "$OUT/nin/combined/nin_combined.parquet" \
    --output-dir "$OUT/nin/ml_datasets"
done

# 2 train: not in this package; the trained models are in models/, their configs in configs/training/

hovedtype() {  # DOMAIN AREA
  local d=$1 o=$OUT/$1
  log "3 predict ($d)"
  "${NK[@]}" predict --model "models/$d/hovedtype" --inputs "data/$d/inputs/inputs.yaml" --aoi "$2" \
    --output-dir "$o/predict" --prefix "$d" ${THREADS:+--threads "$THREADS"}
  log "4 postprocess ($d): the hovedtype map, then sea removal, zone clip and one file per fylke"
  "${NK[@]}" postprocess --config "configs/postprocess/$d.yaml" --raster "$o/predict/${d}_nin_pred_raw.tif" \
    --polygon-mean "usikkerhet=$o/predict/${d}_nin_pred_scaled_mi.vrt" \
    --output-dir "$o/postprocess" --output "$o/$d.gpkg" ${WORKERS:+--workers "$WORKERS"}
  bash scripts/delivery/run_after_steps.sh "$d" "$o/$d.gpkg" "$o/delivery"
}
hovedtype fjell "$AOI_FJELL"
hovedtype lavland "$AOI_LAVLAND"

log "3 predict with the LM model (fjell)"
"${NK[@]}" predict --model models/fjell/lm --inputs data/fjell/inputs/inputs_lm.yaml --aoi "$AOI_FJELL" \
  --output-dir "$OUT/fjell/predict_lm" --prefix fjell_lm ${THREADS:+--threads "$THREADS"}
log "4 postprocess (fjell): the LM map"
"${NK[@]}" postprocess-lm --config configs/postprocess/fjell_lm.yaml \
  --lm-raster "$OUT/fjell/predict_lm/fjell_lm_sannsynlighet.tif" --hovedtype "$OUT/fjell/fjell.gpkg" \
  --output-dir "$OUT/fjell/lm" --output "$OUT/fjell/fjell_lm.gpkg" \
  --merged-output "$OUT/fjell/fjell_lm_konservativ.gpkg" ${WORKERS:+--workers "$WORKERS"}
log "done: the final maps are $OUT/*/delivery/*_nosea_zonemask.gpkg and $OUT/fjell/fjell_lm*.gpkg"
