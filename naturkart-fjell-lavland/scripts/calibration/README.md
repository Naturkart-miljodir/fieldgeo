# Calibration weights from ANO

`naturkart postprocess` multiplies each class's probability by a weight before it picks the class of a pixel
(`calibration-weights` in `configs/postprocess/<domain>.yaml`). `ano_calibration.py` fits those weights against ANO
(Arealrepresentativ naturovervåking, Miljødirektoratet): an area-representative field survey that records a NiN
hovedtype in 250 m2 circles. The weights move the class shares of the map inside the circles towards the shares ANO
recorded.

The example data cannot run the fit: neither 2.5 km area holds an ANO circle (`data/nin/ano_250m2/` is a handful of
sample rows). A fit needs the full ANO export, harmonized with `naturkart nin harmonize`, and the probability raster
of a countrywide `naturkart predict` run, with a postprocess config whose rule rasters and burn layer cover the same
area (the configs in the repository point at the example crops).

## Run

From the repository root (the paths in a config are relative to it), once per domain:

```
uv run python scripts/calibration/ano_calibration.py extract --raster <prefix>_nin_pred_raw.tif \
    --config <postprocess config> --ano <harmonized>/ano_250m2.parquet --aoi <zones> --labels <labels> \
    -o pixels.parquet
uv run python scripts/calibration/ano_calibration.py fit --table pixels.parquet --class-system fjell --fixed 1,12 \
    -o weights.yaml --summary summary.csv
```

## extract

Reads the raw probabilities around the circles, one window per 1 km cell with circles, and runs the steps
`naturkart postprocess` runs before the calibration with the settings of the config: smoothing, rules and ramps. The
weights therefore depend on the rules of that config.

A circle is used with its latest visit, when its hovedtype falls in one class of the config's class system (a type
given as several codes only when all of them do) and its cover is above zero. `--aoi` keeps the circles whose centre
lies inside its polygons. `--labels` leaves out the circles that meet a label polygon: the model has seen those places.

The table has one row per pixel whose centre lies inside a circle: `circle`, `ano_class` (band of the recorded type),
`coverage` (percent of the circle the type covers), `x`, `y`, `burn` (inside a polygon that `burn-where` selects from
the burn layer; `burn-yield` is not applied) and `p0`, `p1`, …, the probability of each band (0-100).

## fit

One factor per class multiplies that class's probability in every pixel, and each pixel is scaled back to its total.
For each circle the fit takes the mean probability of the recorded class over the pixels outside the burn polygons.
It maximises the sum over the circles of the logarithm of that mean (plus 0.001), less 10 times the sum of the squared
log factors, which holds a factor near 1 where few circles speak. L-BFGS-B starts from factors of 1 and runs until it
converges.

- A class without an ANO circle, or named in `--exclude`, is left out: its probability is set to zero and its circles
  are dropped.
- A class with fewer than 20 circles, or named in `--fixed`, keeps factor 1.
- `--tie A:B` gives class A the factor of class B and counts their circles as one class.
- The weight is half the fitted step: the factor to the power 0.5, rounded to 0.1 and limited to 0.5-2.

`-o` is the `calibration-weights` block for the config. `--summary` lists per class the weight, the number of circles,
the share ANO recorded and the share of the map inside the circles before and after the weights, a pixel's class being
its largest probability. The log gives the agreement with ANO before and after (per circle the map's share of the
recorded class, capped at and divided by the cover of the type; the mean over the circles) and the share of circles
whose largest class is the recorded one. Both are measured on the circles of the fit.

## Options behind the weights in the configs

| Option | fjell | lavland |
|---|---|---|
| `extract --aoi` | the fjell zone and the overgangssone | the lavland zone, without the overgangssone |
| `extract --labels` | the label polygons on the training and validation tiles | the same |
| `fit --fixed` | `1,12` | |
| `fit --tie` | | `8:4` |
| `fit --exclude` | | `23,24,25,26` |

- fjell: NA-IA01 snø og isflater (band 1) is confined by its snow-cover rule, and no weight brings the class back
  where the rule bans it. NA-TG01 nakne løsmasser (band 12) was kept at 1 by choice: its fitted factor is close to 1.
- lavland: ANO records clear-cut forest as skog, so NA-TI01 + NA-TM06 disturbed forest (band 8) is tied to
  NA-TB01 + NA-TF01 skog (band 4). Bands 23-26 (NA-TO01 + NA-TO02 + NA-TO03 + NA-TO04 jordbruk, NA-TM01 + NA-TM03
  urban, NA-TN01 + NA-TN02 + NA-TN03 urban grønt, NA-F vann) come from the burn layer.
