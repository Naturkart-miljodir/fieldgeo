# Fjell / overgangssone / lavland zones

The scripts that made the zone layers behind the delivery AOIs and the zone clip of the delivered maps. Each script's
docstring (`--help`) describes its method.

They are standalone `uv run --script` files (PEP 723, own dependencies), not part of the `naturkart` package, and they
do not run on the crops in `data/`: they need the national rasters below. Every input path is a required option.

| Script | Step |
|---|---|
| `create_fjell_lavland_mask.py` | the 50 m zone raster (1 lavland, 2 overgangssone, 3 fjell) from the treeline, snow and summer-temperature surfaces |
| `zones_to_landmask_aoi.py --no-clip` | extend the raster to every land cell of the land mask and vectorize: the coarse zones (`…-unclipped`, 50 m cell edges) |
| `chaikin_zone_boundaries.py` | smooth the zone/zone edges (densify, VW 50 m, Chaikin x2) |
| `clip_zones_to_land.py` | cut the smoothed zones with the land mask |
| `smooth_zone_boundaries.py --tolerance 0 --mmu-ha 5` | minimum mapping unit: the smooth zones (`…-vw50m-chaikin2-mmu5ha`) |

## Countrywide inputs

| Input | Script / option |
|---|---|
| Kartverket DTM 50, national mosaic | `create_fjell_lavland_mask.py --dtm` |
| Copernicus HR-WSI snow-cover duration, median of the seasons, 20 m, water pixels filled from land | `--scd` |
| NIBIO SR16 mean tree height (`SRRMHOYDE.tif`) | `--forest` |
| seNorge summer (JJA) temperature, median 2017-2025, 1 km | `--temperature` |
| FKB water, 10 m raster (water left out of the profile samples) | `--water` |
| Norway outline | `--outline` |
| FKB land mask (FKB + OSM border, dissolved) | `zones_to_landmask_aoi.py --land-mask`, `clip_zones_to_land.py --land-mask` |

## Order of the steps

After `create_fjell_lavland_mask.py` has written the zone raster (`…_smooth.tif`):

```
TAG=land-mask-fkb-fullres-v3; ZONES=<zone raster>; LAND=<FKB land mask>; W=<local work folder>
U=fjell-lavland-v14-smooth_${TAG}-unclipped_25833_20260928
uv run --script zones_to_landmask_aoi.py --no-clip --coast-erode-cells 0 --zones $ZONES --land-mask $LAND \
    --land-tag $TAG --work-dir $W --out-dir $W
uv run --script chaikin_zone_boundaries.py --stem $U --method chaikin --iterations 2 --pre-simplify 50 \
    --nodata-raster $W/fjell_lavland_50m_*_${TAG}-unclipped.tif --in-dir $W --out-dir $W --out-stem $U-sm
uv run --script clip_zones_to_land.py --stem $U-sm --land-mask $LAND --workers 10 --in-dir $W --out-dir $W \
    --out-stem $U-sm-clipped
uv run --script smooth_zone_boundaries.py --stem $U-sm-clipped --tolerance 0 --mmu-ha 5 --in-dir $W --out-dir $W \
    --out-stem fjell-lavland-v14-smooth_${TAG}-vw50m-chaikin2-mmu5ha_25833_20260928
```

`zones_to_landmask_aoi.py` puts the date of its run in the output names; the stems above are those of the delivered
zone files. Products, one layer per zone with `class`, `zone`, `area_m2`:

- `aoi-{lavland,overgangssone,fjell}_fjell-lavland-v14-smooth_land-mask-fkb-fullres-v3-unclipped_25833_20260928.gpkg`
- `aoi-{lavland,overgangssone,fjell}_fjell-lavland-v14-smooth_land-mask-fkb-fullres-v3-vw50m-chaikin2-mmu5ha_25833_20260928.gpkg`

## Where naturkart uses them

- Postprocess `--aoi`: the coarse zone of the domain plus the coarse overgangssone, clipped at the national border
  (Kartverket kommuner). The crops in `data/<domain>/postprocess/aoi-<domain>-overgangssone_box.gpkg` are those AOIs
  cut to the crop box.
- `scripts/delivery/zone_clip.py` and `fill_notches.py`: the other domain's smooth zone (`…-mmu5ha`) and coarse zone
  (`…-unclipped`), in `data/<domain>/postprocess/zones/` for the crops (both empty there: neither crop meets the
  other domain's zone).
