# Rule layer builders

Builders of the rule rasters that `naturkart postprocess` reads (`rule` and `rule-ramp` in
`configs/postprocess/{fjell,lavland}.yaml`). Each script builds one layer for one window in memory, with the values,
nodata and pixel size of the layer shipped in `data/<domain>/postprocess/`.

| Layer | Script | Inputs | What it is |
|---|---|---|---|
| `dtw` | `depth_to_water.py` | DTM; water polygons (optional) | depth to water (cm): the least cumulative slope x distance to a flow channel (1 ha of upstream area) or to water |
| `height_above_treeline` | `height_above_treeline.py` | DTM; treeline surface | height above the treeline (m): the DTM minus the treeline surface |
| `height_above_treeline_section_b.vrt` | `hat_section_b_vrt.py` | `height_above_treeline`; bioclimatic sections | `height_above_treeline` inside bioclimatic section b, nodata elsewhere |
| `dist_sea`, `dist_water` | `distance_to_water.py` | water polygons; DTM | distance (m) to salt water and to any water (sea, lake or river), 10 m grid, capped at 5 km |
| `hat` | `tide_surface.py` | table of tide levels; `dist_sea` | highest astronomical tide (m above NN2000) as a surface, 10 m grid |
| `height_above_water` | `height_above_water.py` | water polygons; DTM; `hat` | height (m) above the nearest water, with the tide surface as the level of the sea, 10 m grid |
| `dist_hat_line` | `distance_to_hat_line.py` | DTM; `hat`; `dist_sea` | distance (m) to the line where the terrain meets the tide surface, 2 m grid, capped at 254 m |
| `height_above_hat.vrt` | `height_above_hat.py` | DTM; `hat` | the DTM minus the tide surface (m): a VRT on the 1 m grid of the DTM |
| `latitude` | `latitude.py` | none | latitude (degrees north) on a 1 km grid |
| `dist_sand` | `distance_to_sand.py` | NGU "Løsmasser" polygons | distance (m) to the sand deposits of NGU's superficial deposits map, 10 m grid, capped at 5 km; nodata where the map names no deposit type |
| `beach_weight` | `beach_te01_weight.py` | DTM; `hat`; `dist_sea`; NGU "Løsmasser" polygons; 50 cm DTM (optional) | weight (%) that keeps NA-TE01 sanddynemark near sandy beaches: 100 where the shoreline around a cell is sand-shaped, 0 along other shores, 10 m grid; nodata where the rule does not apply |

`hat` is the highest astronomical tide (HAT).

Not built here: the snow-cover duration (`snow_days`, the median of the Copernicus HR-WSI seasons), the boost
factor for NA-VC01 nedbørsmyr (`nedborsmyr_boost`) and the raised gravel and stone beaches (`raised_beach`).

## Inputs

- A layer named under Inputs is the output of a script higher in the table, and it sets the extent of the new layer:
  run the scripts in the order of the table. The shipped crops in `data/<domain>/postprocess/` serve as these inputs
  too.
- A script sees nothing outside its inputs. Depth to water takes flow from the whole DTM it is given: the shipped
  layer had 2 km of DTM beyond the written window, the example DTM reaches 0.4 to 1.3 km beyond `--bounds`. The
  water distances count up to 5 km: with water polygons of a whole region, let `--bounds` reach 5 km beyond the area
  that is used. The beach weight counts the shoreline up to 1.5 km around a cell and reads its rasters up to 1.8 km
  beyond `--bounds`.
- The water polygons are those of Nasjonalt grunnkart for arealanalyse, told apart by `okosystemtype_kode`: 1200 is
  the sea, 0810 and 0820 rivers, 0910 and 0920 lakes. `depth_to_water.py` takes any layer with sea, lakes and rivers
  (`--water-where` selects the rows).
- The tide levels are a table with the columns `lat`, `lon` (WGS84) and `hat_m`; rows without a level are skipped.
  For another area, ask Kartverket's tide API for the levels at points along the coast, one request per point (the
  shipped layer has one point per 25 km square):
  `https://vannstand.kartverket.no/tideapi.php?tide_request=locationlevels&lat=<lat>&lon=<lon>&lang=en&refcode=nn2000`.
  The answer gives the level in cm above NN2000; the table holds it in m.
- The treeline surface is the treeline band (band 1) of the 100 m surfaces raster that
  `scripts/zones/create_fjell_lavland_mask.py` writes.
- The bioclimatic sections (Miljødirektoratet, bioklimatiske soner og seksjoner; 2 = section b) are an input.
- The sand scripts read the layer `LosmasseFlate` of NGU's "Løsmasser" and its type code `losmassetype`. Sand farther
  from `--bounds` than the polygons reach is not seen; the rule uses distances up to 500 m.
- Some beach faces lie inside the flat sea (0 m) of the 1 m DTM. `--dtm-50cm` takes a 50 cm DTM that still has their
  surface and restores them; without it fewer shores are sand-shaped.
- `depth_to_water.py` needs numba and scikit-image: it declares its own dependencies (PEP 723) and runs with
  `uv run <script>`; the others run with `uv run python <script>`.

## Run on the example areas

From the repository root. `--bounds` is the example box plus the 256 m margin of the shipped layers; the water
distances take 5 km more, as far as `water_osm.gpkg` reaches. The extra inputs (water polygons, treeline surface, tide
levels, NGU Løsmasser) are in `data/<domain>/postprocess/` too.

Fjell:

```bash
mkdir -p outputs/rules
uv run scripts/rules/depth_to_water.py --dtm data/fjell/inputs/dtm.tif \
    --water data/fjell/postprocess/water_osm.gpkg \
    --bounds 510494 7380994 513506 7384006 --output outputs/rules/fjell_dtw.tif
uv run python scripts/rules/height_above_treeline.py --dtm data/fjell/inputs/dtm.tif \
    --treeline data/fjell/postprocess/treeline.tif --bounds 510494 7380994 513506 7384006 \
    --output outputs/rules/fjell_height_above_treeline.tif
uv run python scripts/rules/hat_section_b_vrt.py --hat outputs/rules/fjell_height_above_treeline.tif \
    --sections data/fjell/postprocess/bioklim_seksjoner.vrt \
    --output outputs/rules/fjell_height_above_treeline_section_b.vrt
```

Lavland:

```bash
mkdir -p outputs/rules
uv run scripts/rules/depth_to_water.py --dtm data/lavland/inputs/dtm.tif \
    --water data/lavland/postprocess/water_osm.gpkg \
    --bounds 249744 6594744 252756 6597756 --output outputs/rules/lavland_dtw.tif
uv run python scripts/rules/distance_to_water.py --water data/lavland/postprocess/water_osm.gpkg \
    --dtm data/lavland/inputs/dtm.tif --bounds 244744 6589744 257756 6602756 \
    --output-salt outputs/rules/lavland_dist_sea.tif --output-any outputs/rules/lavland_dist_water.tif
uv run python scripts/rules/tide_surface.py --levels data/lavland/postprocess/hat_levels.csv \
    --dist-salt outputs/rules/lavland_dist_sea.tif --output outputs/rules/lavland_hat.tif
uv run python scripts/rules/height_above_water.py --water data/lavland/postprocess/water_osm.gpkg \
    --dtm data/lavland/inputs/dtm.tif --hat outputs/rules/lavland_hat.tif \
    --output outputs/rules/lavland_height_above_water.tif
uv run python scripts/rules/distance_to_hat_line.py --dtm data/lavland/inputs/dtm.tif \
    --hat outputs/rules/lavland_hat.tif --dist-salt outputs/rules/lavland_dist_sea.tif \
    --output outputs/rules/lavland_dist_hat_line.tif
uv run python scripts/rules/height_above_hat.py --dtm data/lavland/inputs/dtm.tif \
    --hat outputs/rules/lavland_hat.tif --output outputs/rules/lavland_height_above_hat.vrt
uv run python scripts/rules/latitude.py --bounds 249744 6594744 252756 6597756 \
    --output outputs/rules/lavland_latitude.tif
uv run python scripts/rules/distance_to_sand.py --ngu data/lavland/postprocess/ngu_losmasser.gpkg \
    --bounds 249744 6594744 252756 6597756 --output outputs/rules/lavland_dist_sand.tif
uv run python scripts/rules/beach_te01_weight.py --dtm data/lavland/inputs/dtm.tif \
    --hat outputs/rules/lavland_hat.tif --dist-salt outputs/rules/lavland_dist_sea.tif \
    --ngu data/lavland/postprocess/ngu_losmasser.gpkg --bounds 249744 6594744 252756 6597756 \
    --output outputs/rules/lavland_beach_weight.tif
```

`naturkart postprocess` reads a rule layer on the 1 m grid of the map. The 10 m, 2 m and 1 km layers get a 1 m VRT
of the same name next to them, like the shipped ones (`gdalbuildvrt` is one of GDAL's command line tools):

```bash
for layer in dist_sea dist_water height_above_water dist_hat_line latitude dist_sand beach_weight; do
    gdalbuildvrt -tr 1 1 -r nearest outputs/rules/lavland_${layer}.vrt outputs/rules/lavland_${layer}.tif
done
```

To use a rebuilt layer, point its rules in `configs/postprocess/<domain>.yaml` at the new file.

The water polygons of the examples come from OpenStreetMap (`water_osm.gpkg`: the sea from the coastline, lakes and
river areas, coded as the grunnkart, over the example box plus 5.5 km); the shipped layers used the grunnkart. Rebuilt
with them, the layers match the shipped crops closely, except the beach weight, which misses the shoreline beyond the
example DTM and the 50 cm DTM. From the water polygons, DTM and tide levels of the wider region the builders reproduce
the shipped layers.
