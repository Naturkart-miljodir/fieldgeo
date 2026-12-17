#!/bin/bash
# The steps after `naturkart postprocess`, for one domain:
#   1 remove_sea.py: drop the NA-F (vann) rows more than half outside the land mask (FKB in the deliveries,
#     OpenStreetMap in data/)
#   2 zone_clip.py: cut away what lies in the other domain's smooth zone
#   3 fill_notches.py: fill the notches (<= 2,500 m2) the clip leaves between the 50 m staircase and the smooth edge
#   4 the .qml next to each file, fylker.py split + verify: one GeoPackage per fylke, checked row by row
# Each step writes a new GeoPackage and checks it row by row against its source.
#
#   scripts/delivery/run_after_steps.sh fjell|lavland MAP.gpkg OUT_DIR [DATA_DIR]
#
# Run from the repository root. DATA_DIR (default data/<domain>/postprocess) holds the land mask, the other domain's
# zones (zones/), the 1 km grid, the 5 km tiles and the fylker. OUT_DIR must be on a local disk (the steps write
# SQLite). WORKERS (default 4) and PYTHON (default "uv run --frozen python") from the environment.
set -euo pipefail
DOM=${1:?fjell|lavland}
MAP=${2:?MAP.gpkg}
OUT=${3:?OUT_DIR}
D=${4:-data/$DOM/postprocess}
case $DOM in
  fjell) OTHER=lavland ;;
  lavland) OTHER=fjell ;;
  *) echo "DOMAIN must be fjell or lavland"; exit 2 ;;
esac
W=${WORKERS:-4}
read -r -a PY <<< "${PYTHON:-uv run --frozen python}"
S=$(dirname "$0")
SMOOTH=$D/zones/${OTHER}_smooth.gpkg
COARSE=$D/zones/${OTHER}_coarse.gpkg
LAND=$D/land_mask_osm.gpkg
STEM=$(basename "$MAP" .gpkg)
log() { echo "$(date '+%F %T') [$DOM] $*"; }
mkdir -p "$OUT"
for f in "$MAP" "$SMOOTH" "$COARSE" "$LAND" "$D/eea_1km_grid.gpkg" "$D/ssb_5km_tiles.gpkg" "$D/fylker.gpkg"; do
  [ -s "$f" ] || { log "missing $f"; exit 1; }
done
QML=${MAP%.gpkg}.qml

# 1 sea
"${PY[@]}" "$S/remove_sea.py" rows --gpkg "$MAP" --land-mask "$LAND" --out "$OUT/sea_rows.parquet" --workers "$W"
"${PY[@]}" "$S/remove_sea.py" patch --src "$MAP" --sea "$OUT/sea_rows.parquet" --out "$OUT/${STEM}_nosea.gpkg"
"${PY[@]}" "$S/remove_sea.py" check --src "$MAP" --patched "$OUT/${STEM}_nosea.gpkg" --sea "$OUT/sea_rows.parquet"
# 2 zone clip
"${PY[@]}" "$S/zone_clip.py" parts --gpkg "$OUT/${STEM}_nosea.gpkg" --zone "$SMOOTH" --land-mask "$LAND" \
  --out "$OUT/zone_clip.parquet" --workers "$W"
"${PY[@]}" "$S/zone_clip.py" apply --src "$OUT/${STEM}_nosea.gpkg" --clip "$OUT/zone_clip.parquet" \
  --out "$OUT/${STEM}_nosea_zoneclip.gpkg"
"${PY[@]}" "$S/zone_clip.py" check --src "$OUT/${STEM}_nosea.gpkg" --patched "$OUT/${STEM}_nosea_zoneclip.gpkg" \
  --clip "$OUT/zone_clip.parquet" --zone "$SMOOTH"
# 3 notches
"${PY[@]}" "$S/fill_notches.py" --gpkg "$OUT/${STEM}_nosea_zoneclip.gpkg" --smooth "$SMOOTH" --coarse "$COARSE" \
  --land-mask "$LAND" --grid "$D/eea_1km_grid.gpkg" --tiles "$D/ssb_5km_tiles.gpkg" --fylker "$D/fylker.gpkg" \
  --out "$OUT/notch_fill.parquet" --workers "$W"
"${PY[@]}" "$S/zone_clip.py" apply --src "$OUT/${STEM}_nosea_zoneclip.gpkg" --clip "$OUT/notch_fill.parquet" \
  --out "$OUT/${STEM}_nosea_zonemask.gpkg"
"${PY[@]}" "$S/zone_clip.py" check --src "$OUT/${STEM}_nosea_zoneclip.gpkg" \
  --patched "$OUT/${STEM}_nosea_zonemask.gpkg" --clip "$OUT/notch_fill.parquet" --zone "$SMOOTH"
# 4 styles and fylker
if [ -s "$QML" ]; then
  for s in nosea nosea_zoneclip nosea_zonemask; do cp "$QML" "$OUT/${STEM}_$s.qml"; done
fi
"${PY[@]}" "$S/fylker.py" split --gpkg "$OUT/${STEM}_nosea_zonemask.gpkg" --out "$OUT/fylker" \
  --column fylkesnummer --workers "$W"
"${PY[@]}" "$S/fylker.py" verify --gpkg "$OUT/${STEM}_nosea_zonemask.gpkg" --fylker "$OUT/fylker" \
  --key nk_fragment_fid --column fylkesnummer --workers "$W"
log "done: $OUT/${STEM}_nosea_zonemask.gpkg"
