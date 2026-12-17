# Embedding Pixel Selection Implementation

This document describes how pixels are selected from the AlphaEarth embedding raster when computing embeddings for polygon masks.

## Current Implementation

The current implementation uses an **inclusive approach** for pixel selection, including all pixels that touch the polygon boundary. This is achieved using `rasterio.mask.mask()` with `all_touched=True`.

### The Resolution Mismatch Challenge

When working with polygon-level embeddings, we face a resolution mismatch:

1. **High-res RGB** (e.g., 512x512 pixels at 0.3m resolution)
2. **Low-res AlphaEarth** (e.g., 10m resolution - maybe 8x8 pixels for a small polygon)
3. **Polygon geometry** defined in world coordinates

### How Pixel Selection Works

The implementation in `fiftyone_tools/preprocessing_polygon.py` uses rasterio's masking capabilities:

```python
# For segmentation embeddings
masked_data, _ = rasterio.mask.mask(
    ae_src,
    [geometry],  # Original polygon geometry
    crop=True,
    filled=False,
    all_touched=True  # Include pixels touching polygon boundary
)
```

The `all_touched=True` parameter means:
- **Pixels partially inside**: INCLUDED (if any part touches the polygon)
- **Pixels on the boundary**: INCLUDED
- **Pixels with centers outside**: Still INCLUDED if they touch the polygon

### Visual Example

```
High-res polygon (green):           Low-res AE grid with selection:
┌─────────────────────────┐        ┌─────┬─────┬─────┐
│    ████████             │        │  ✓  │  ✓  │     │
│  ████████████           │   →    ├─────┼─────┼─────┤
│    ████████             │        │  ✓  │  ✓  │  ✓  │
│      ████               │        ├─────┼─────┼─────┤
└─────────────────────────┘        │     │  ✓  │     │
                                   └─────┴─────┴─────┘
                                   ✓ = Selected pixels
```

This inclusive approach ensures that small polygons get sufficient pixels for meaningful embeddings.

## Embedding Levels

The implementation supports three embedding levels:

### 1. Segmentations (Polygon Mask)
Uses the actual polygon geometry with `all_touched=True`:
```python
masked_data, _ = rasterio.mask.mask(
    ae_src, [geometry], crop=True, filled=False, all_touched=True
)
```

### 2. Detections (Bounding Box)
Uses the rectangular bounding box of the polygon:
```python
bbox = box(minx, miny, maxx, maxy)
masked_data, _ = rasterio.mask.mask(
    ae_src, [bbox], crop=True, filled=False, all_touched=True
)
```

### 3. Sample (Full Image)
Uses the padded area around the polygon (typically 100m buffer):
```python
padded_geom = geometry.buffer(padding_m)
masked_data, _ = rasterio.mask.mask(
    ae_src, [padded_geom], crop=True, filled=False, all_touched=True
)
```

## Aggregation Methods

Once pixels are selected, they're aggregated using configurable methods:

```python
# Available aggregation methods
aggregation_methods: ["mean", "median", "max", "min", "percentile_75", "percentile_90"]
```

The aggregation happens across the 64 AlphaEarth bands for all selected pixels:
- **mean**: Average value across pixels
- **median**: Middle value (robust to outliers)
- **max**: Maximum value
- **min**: Minimum value
- **percentile_XX**: Any percentile value (e.g., 75th, 90th)

## Why This Approach Works

The inclusive (`all_touched=True`) strategy provides a good balance:

1. **Small polygons** get enough pixels for meaningful embeddings
2. **Edge effects** are mitigated by including boundary pixels
3. **Consistent behavior** across different polygon sizes
4. **Robust aggregation** methods (median, trimmed mean) reduce noise from mixed pixels

## Configuration

In your YAML configuration:

```yaml
prepare_polygon:
  # Embedding computation settings
  embedding_levels: ["segmentations", "detections"]
  aggregation_methods: ["median", "mean", "max"]

visualize:
  # Use pre-computed embeddings
  embedding_mode: segmentations
  aggregation_method: median
```

## Performance Considerations

1. **Pre-computation**: Embeddings are computed during `prepare-polygon` and stored in COCO JSON
2. **Direct masking**: Uses rasterio's efficient masking with world coordinates
3. **Single pass**: All aggregation methods computed in one pass per polygon
4. **Memory efficient**: Only loads necessary raster windows

## Edge Cases and Limitations

### Small Polygons
For very small polygons (<10m diameter), the embedding may be dominated by a single AlphaEarth pixel. In these cases:
- The embedding reflects the 10m×10m area rather than the exact polygon
- Consider using bounding box embeddings for more context
- Or increase padding to capture surrounding area

### Mixed Land Cover
When polygons span multiple land cover types:
- The inclusive approach captures the full diversity
- Use median aggregation to reduce influence of outliers
- Consider using percentile aggregation (e.g., percentile_75) to focus on dominant values

## Recommendations

1. **Default settings**: Use `segmentations` level with `median` aggregation for most cases
2. **Small features**: Consider `detections` (bbox) level for features <20m
3. **Homogeneous areas**: `mean` aggregation works well
4. **Mixed areas**: Use `median` or `percentile_75` for robustness
5. **Classification tasks**: Multiple aggregation methods provide richer features

## Code References

- **Embedding computation**: `fiftyone_tools/preprocessing_polygon.py::compute_polygon_embeddings()`
- **Aggregation methods**: `fiftyone_tools/preprocessing_polygon.py::aggregate_pixels()`
- **Configuration**: `fiftyone_tools/config.py::PreparePolygonConfig`
- **Example config**: `configs/example_full_descriptions.yaml`