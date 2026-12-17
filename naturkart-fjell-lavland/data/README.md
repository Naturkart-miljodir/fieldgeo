# Example data

Two small example areas, used through the whole pipeline (NiN labels, prediction, postprocessing). All data is in
EPSG:25833 (ETRS89 / UTM 33N).

| Area | Box (xmin, ymin, xmax, ymax) | SSB 5 km tile |
|---|---|---|
| `fjell/` (Saltfjellet) | 510750, 7381250, 513250, 7383750 | 510000_7380000 |
| `lavland/` (Jeløy, Moss) | 250000, 6595000, 252500, 6597500 | 250000_6595000 |

Each area folder holds:

- `inputs/` and `aoi_predict.gpkg`: input rasters for `naturkart predict` and the area it predicts (the box plus a
  margin).
- `postprocess/`: the layers `naturkart postprocess` reads besides the prediction (terrain and rule rasters,
  tiles, grids, zones, burn layer; the DTM and CHM it shares with `inputs/`) and the extra inputs of the rule layer
  builders in `scripts/rules/`. `SOURCES.json` names the countrywide source of every file.
- `lm/` (fjell only): the extra inputs of the LM step (`naturkart postprocess-lm`).

`nin/` holds the input of `naturkart nin harmonize`: one folder per source config in `configs/nin/datasets/`
(same name) with every file that config reads, cut down to a few real rows (5-20 per source, 1-2 per file where a
source is delivered as many files). The files keep their source format, schema, layer and file name, and CRS (two are
not in EPSG:25833 and are reprojected on harmonization). The rows lie in or nearest the two boxes, chosen so that each
filter, code conversion and merge of the config acts on at least one of them. Mapper and user names are replaced by
placeholders (`kartlegger_1`, ...; the FiftyOne reviewers' first names in file names by `reviewer1`-`reviewer5`) and
free-text columns are emptied. `nin/SOURCES.json` names the dataset of every file, the rows kept and why, and what was
anonymised. The FKB-based polygons (all of `fgeo_fkb_to_nin_hovedtype` and `naturkart_fgeo_desktop/TC03_merged.gpkg`)
are replaced by made-up rectangles where the example prediction has their class, their FKB attributes emptied.

`nin/reviews/` holds two made-up expert reviews for `naturkart nin combine --reviews-dir`, in the format the production
reviews have (`verdicts.parquet` with one verdict per polygon, `review.yaml`): keep, discard and unsure verdicts, two
discards that suggest another hovedtype (`on_suggestion: relabel`), and a second review that settles the first one's
unsure verdicts. Without them combine leaves out every batch that needs a review. The verdicts address the polygons
by `polygon_id` (dataset + geometry hash), so they must be remade when the files in `nin/` change.

`nin/review_exports/` holds made-up verdict exports (placeholder reviewer) of the decks that
`configs/nin/reviews/example_fjell.yaml` and `example_fjell_snowbed.yaml` make (the second asks for the snøleie
level, LM-SV, of the first's snow beds); `pipeline.sh` reads them in with `naturkart nin review ingest`. It is not
a review folder, so combine does not read it, and the exports must be remade when `nin/` changes, like
`nin/reviews/`.

## The grunnkart burn layer must be filled

`postprocess/grunnkart_burn.gpkg` holds **only the sea**. The production runs burned land cover from *Nasjonalt
grunnkart for arealanalyse* (2025) into the map: farmland, built-up areas, green areas in built-up zones and water
replace the model's prediction there. That data is built on FKB, which can not be redistributed, so the layer is shipped
with the sea alone: in lavland four rows of hav (`1200`, the attributes of production's hav rows,
`grunnkart_kilde` = `osmCoastline`), the box + 256 m minus `land_mask_osm.gpkg`; fjell has no sea and no rows. As in
production, the sea is burned in as vann and `scripts/delivery/run_after_steps.sh` removes it, so the map ends at the
coast. The pipeline runs, but the map has none of the other burned classes (lavland's urban and urban green classes
only come from this layer) and differs from the delivered maps.

To reproduce the delivered maps, replace layer `grunnkart_burn` by the grunnkart polygons that meet the box + 256 m,
taking every feature **whole** (not clipped; the postprocess looks at the holes of whole features). Columns:

| Column | Type | Content |
|---|---|---|
| `class_id` | integer | lavland class id of the burned class (table below); empty for other rows |
| `role` | text | `burn` for the rows to burn in; other rows are ignored (`burn-where` in the configs) |
| `okosystemtype_kode` | text | the grunnkart økosystemtype code, e.g. `0910` |
| `id` | text | a unique id per grunnkart feature (pieces of one feature share it in the output) |
| `arealdekke`, `okosystemtype_1`, `okosystemtype_2`, `grunnkart_kilde`, `komid` | text | grunnkart attributes, kept for reference |

Geometry: polygons in EPSG:25833.

`class_id` by `okosystemtype_kode`, as in the production layer (lavland class ids; the fjell config maps them to its
own classes with `burn-class-map`):

| class_id | Class | okosystemtype_kode |
|---|---|---|
| 23 | jordbruk (farmland) | 0200, 0310 |
| 24 | urban (built-up) | 0100, 0111, 0112, 0120, 0121, 0122, 0130, 0131, 0132, 0133, 0134, 0135 |
| 25 | urban grønt (green areas in built-up zones) | 0140, 0141, 0142, 0152 |
| 26 | vann (water, incl. sea) | 0810, 0820, 0910, 0920, 1200 |

All other codes are not burned. Within the classes above, the configs refine what is burned: fjell does not burn
`0140` (`burn-where`), lavland lets the model's natural classes win inside `0140` (`burn-yield`), and the
`burn-only` / `burn-no-touch` options decide how burned classes and the model's own predictions of them interact.
