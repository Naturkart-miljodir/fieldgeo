
from loguru import logger
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import rasterio
import rasterio.features
import rasterio.mask
from shapely.geometry import box, mapping
from shapely.ops import transform
from tqdm import tqdm
import json
import datetime
import re

from fiftyone_tools.preprocessing import (
    init_coco_structure,
    add_category,
    create_image_entry,
    create_annotation_entry,
    ensure_dir,
    normalize_name,
    get_classes_from_labels
)
from fiftyone_tools.config import filter_columns


def calculate_padded_bounds(polygon_geom, padding_meters: float, raster_crs, clip_mode: str = "buffer"):
    """
    Calculate padded bounding box around a polygon.

    Args:
        polygon_geom: Shapely geometry in raster CRS
        padding_meters: Buffer distance in meters (assumes CRS is in meters)
        raster_crs: CRS of the raster for validation
        clip_mode: Clipping mode - "buffer" for rounded polygon buffer (default),
                   "square" for rectangular bounding box with padding

    Returns:
        Buffered geometry (rounded polygon) or box geometry (rectangular)
    """
    if clip_mode == "square":
        # Get bounding box of polygon and expand by padding
        minx, miny, maxx, maxy = polygon_geom.bounds
        return box(
            minx - padding_meters,
            miny - padding_meters,
            maxx + padding_meters,
            maxy + padding_meters
        )
    else:
        # Default: buffer creates a rounded polygon around the geometry
        return polygon_geom.buffer(padding_meters)


def extract_raster_patch(
    src: rasterio.io.DatasetReader,
    geometry,
    out_path: Path,
    driver: str = "GTiff",
    apply_stretch: bool = False
) -> Tuple[rasterio.Affine, int, int]:
    """
    Extract a raster patch for the given geometry.
    
    Args:
        src: Open rasterio dataset
        geometry: Shapely geometry to clip to
        out_path: Output file path
        driver: Output driver (GTiff or PNG)
        apply_stretch: Apply percentile stretch for PNG output
        
    Returns:
        (transform, width, height) of the extracted patch
    """
    # Clip raster to geometry
    out_image, out_transform = rasterio.mask.mask(
        src, 
        [geometry], 
        crop=True,
        filled=False  # Get masked array to identify valid pixels
    )
    
    # Fill masked values with 0
    out_data = out_image.filled(0)
    
    height, width = out_data.shape[1], out_data.shape[2]
    
    # Prepare metadata
    out_meta = src.meta.copy()
    out_meta.update({
        "driver": driver,
        "height": height,
        "width": width,
        "transform": out_transform
    })
    
    if driver == "PNG":
        # Convert to RGBA with transparency
        # Get valid mask (True where data is valid)
        if out_image.mask.ndim == 3:
            valid_mask = ~out_image.mask[0]
        else:
            valid_mask = ~out_image.mask
            
        # Prepare RGB data
        img = np.transpose(out_data, (1, 2, 0))  # HWC
        if img.shape[2] > 3:
            img = img[:, :, :3]
            
        # Apply stretch if requested
        if apply_stretch and img.dtype != np.uint8:
            out_png_rgb = np.zeros_like(img, dtype=np.uint8)
            for i in range(img.shape[2]):
                band = img[:, :, i]
                # If it's a masked array, work with the compressed (valid) data only
                if hasattr(band, 'compressed'):
                    valid_data = band.compressed()
                    if len(valid_data) > 0:
                        p2, p98 = np.percentile(valid_data, (2, 98))
                    else:
                        p2, p98 = 0, 255
                else:
                    p2, p98 = np.percentile(band, (2, 98))
                denom = (p98 - p2)
                if denom == 0:
                    denom = 1
                band_stretched = np.clip((band - p2) / denom * 255, 0, 255)
                out_png_rgb[:, :, i] = band_stretched.astype(np.uint8)
            img = out_png_rgb
        elif img.dtype != np.uint8:
            # Simple conversion if no stretch
            img = (img / img.max() * 255).astype(np.uint8) if img.max() > 0 else img.astype(np.uint8)
            
        # Add alpha channel
        alpha = (valid_mask.astype(np.uint8) * 255)
        alpha = np.expand_dims(alpha, axis=-1)
        img_rgba = np.concatenate([img, alpha], axis=-1)
        
        # Convert back to CHW for rasterio
        out_data = np.transpose(img_rgba, (2, 0, 1))
        
        out_meta.update({
            "dtype": "uint8",
            "count": 4,
            "nodata": None
        })
    else:
        # For GeoTIFF, preserve original nodata
        if src.nodata is not None:
            out_meta["nodata"] = src.nodata
    
    # Write output
    with rasterio.open(out_path, "w", **out_meta) as dest:
        dest.write(out_data)
        
    return out_transform, width, height


def transform_polygon_to_local(polygon_geom, patch_transform):
    """
    Transform polygon from georeferenced coordinates to local image pixel coordinates.
    
    Args:
        polygon_geom: Shapely geometry in source CRS
        patch_transform: Affine transform of the cropped patch
        
    Returns:
        Polygon in local pixel coordinates
    """
    inverse_transform = ~patch_transform
    
    def transform_coords(x, y, z=None):
        cols, rows = inverse_transform * (x, y)
        return cols, rows
    
    return transform(transform_coords, polygon_geom)


def polygon_to_coco_segmentation(polygon_geom) -> List[List[float]]:
    """
    Convert a shapely polygon to COCO segmentation format.

    Args:
        polygon_geom: Shapely Polygon or MultiPolygon in pixel coordinates

    Returns:
        List of flattened coordinate lists [[x1,y1,x2,y2,...], ...]
    """
    segmentation = []

    if polygon_geom.geom_type == 'Polygon':
        # Exterior ring
        coords = list(polygon_geom.exterior.coords)
        flat_coords = [val for point in coords for val in point]
        segmentation.append(flat_coords)

        # Interior rings (holes)
        for interior in polygon_geom.interiors:
            coords = list(interior.coords)
            flat_coords = [val for point in coords for val in point]
            segmentation.append(flat_coords)

    elif polygon_geom.geom_type == 'MultiPolygon':
        for poly in polygon_geom.geoms:
            coords = list(poly.exterior.coords)
            flat_coords = [val for point in coords for val in point]
            segmentation.append(flat_coords)

            for interior in poly.interiors:
                coords = list(interior.coords)
                flat_coords = [val for point in coords for val in point]
                segmentation.append(flat_coords)

    return segmentation


def aggregate_pixels(pixels: np.ndarray, method: str) -> List[float]:
    """
    Aggregate pixel values using specified method.

    Args:
        pixels: Array of shape (n_bands, n_pixels)
        method: Aggregation method name

    Returns:
        List of aggregated values per band
    """
    if pixels.shape[1] == 0:
        # No valid pixels, return zeros
        return [0.0] * pixels.shape[0]

    if method == "mean":
        return pixels.mean(axis=1).tolist()
    elif method == "median":
        return np.median(pixels, axis=1).tolist()
    elif method == "max":
        return pixels.max(axis=1).tolist()
    elif method == "min":
        return pixels.min(axis=1).tolist()
    elif method.startswith("percentile_"):
        # Extract percentile value (e.g., "percentile_75" -> 75)
        p = float(method.split("_")[1])
        return np.percentile(pixels, p, axis=1).tolist()
    else:
        logger.warning(f"Unknown aggregation method: {method}, using mean")
        return pixels.mean(axis=1).tolist()


def compute_polygon_embeddings(
    ae_src,
    geometry,
    embedding_levels: List[str],
    aggregation_methods: List[str],
    padding: float = 100.0
) -> Dict[str, List[float]]:
    """
    Compute AlphaEarth embeddings for a polygon at different levels and aggregations.

    Args:
        ae_src: Rasterio dataset (opened AlphaEarth mosaic)
        geometry: Shapely geometry in same CRS as ae_src
        embedding_levels: List of levels to compute ["segmentations", "detections", "sample"]
        aggregation_methods: List of methods ["mean", "median", "max", "percentile_75"]
        padding: Padding in meters for "sample" level

    Returns:
        Dictionary of embeddings with keys like "ae_embeddings_segmentations_median"
    """
    embeddings = {}

    for level in embedding_levels:
        if level == "segmentations":
            # Use polygon mask directly
            try:
                masked_data, _ = rasterio.mask.mask(
                    ae_src,
                    [geometry],
                    crop=True,
                    filled=False,  # Returns masked array
                    all_touched=True  # Include pixels touching polygon boundary
                )

                # Get valid pixels (not masked)
                if hasattr(masked_data, 'mask'):
                    # It's a masked array - extract only valid pixels as regular numpy array
                    valid_mask = ~masked_data.mask[0]  # Use first band's mask
                    # Convert to regular numpy array by extracting data
                    valid_pixels = masked_data.data[:, valid_mask]
                else:
                    # Not masked, use all pixels
                    valid_pixels = masked_data.reshape(ae_src.count, -1)

            except Exception as e:
                logger.warning(f"Failed to mask polygon for segmentations embedding: {e}")
                continue

        elif level == "detections":
            # Get bounding box and read
            try:
                bounds = geometry.bounds  # (minx, miny, maxx, maxy)
                window = rasterio.windows.from_bounds(*bounds, ae_src.transform)
                data = ae_src.read(window=window)
                valid_pixels = data.reshape(ae_src.count, -1)

            except Exception as e:
                logger.warning(f"Failed to read bbox for embedding: {e}")
                continue

        elif level == "sample":
            # Padded geometry
            try:
                padded_geom = geometry.buffer(padding)
                bounds = padded_geom.bounds
                window = rasterio.windows.from_bounds(*bounds, ae_src.transform)
                data = ae_src.read(window=window)
                valid_pixels = data.reshape(ae_src.count, -1)

            except Exception as e:
                logger.warning(f"Failed to read padded image for embedding: {e}")
                continue

        else:
            logger.warning(f"Unknown embedding level: {level}")
            continue

        # Apply aggregation methods
        for method in aggregation_methods:
            key = f"ae_embeddings_{level}_{method}"
            try:
                embeddings[key] = aggregate_pixels(valid_pixels, method)
            except Exception as e:
                logger.warning(f"Failed to aggregate {key}: {e}")
                embeddings[key] = [0.0] * ae_src.count

    return embeddings


def process_dataset_polygon_centric(
    rgb_path: str,
    ae_path: str,
    labels_path: str,
    output_dir: str,
    padding_meters: float = 100.0,
    data_name: str = "data",
    labels_name: str = "labels",
    max_samples: Optional[int] = None,
    label_col: str = "nin_name",
    clip_mode: str = "buffer",
    include_columns: Optional[List[str]] = None,
    exclude_columns: Optional[List[str]] = None,
    seed: int = 42,
    embedding_levels: Optional[List[str]] = None,
    aggregation_methods: Optional[List[str]] = None,
    save_geotiff: bool = False
):
    """
    Process dataset in polygon-centric mode: one image per polygon with context padding.

    Args:
        rgb_path: Path to RGB mosaic GeoTIFF
        ae_path: Path to AlphaEarth embeddings GeoTIFF
        labels_path: Path to labels GeoPackage
        output_dir: Output directory
        padding_meters: Context padding in meters (default: 100m)
        data_name: Name of data subdirectory
        labels_name: Name of labels subdirectory
        max_samples: Maximum number of polygons to process (for testing)
        label_col: Column name for labels in GeoPackage
        clip_mode: Clipping mode - "buffer" for rounded polygon buffer (default),
                   "square" for rectangular bounding box with padding
        include_columns: List of column names to include in metadata (None = all)
        exclude_columns: List of column names to exclude from metadata
        seed: Random seed for reproducible sampling when max_samples is set (default: 42)
        embedding_levels: List of embedding levels to compute ["seg_mask", "bbox", "image"]
        aggregation_methods: List of aggregation methods ["mean", "median", "max", "percentile_75"]
    """
    # Create output directories
    out_root = Path(output_dir)
    data_path = out_root / data_name
    data_tif_path = out_root / (data_name + "_tif") if save_geotiff else None
    labels_out_path = out_root / labels_name

    dirs_to_create = [data_path, labels_out_path]
    if save_geotiff:
        dirs_to_create.append(data_tif_path)
    for d in dirs_to_create:
        ensure_dir(d)
    
    # Initialize COCO structure
    coco_data = init_coco_structure()
    category_map = {}
    image_id_counter = 1
    ann_id_counter = 1
    
    # Load labels
    logger.info("Loading vector labels...")
    labels_gdf = gpd.read_file(labels_path)
    
    # Check CRS consistency
    with rasterio.open(rgb_path) as src_rgb:
        raster_crs = src_rgb.crs
        
    if labels_gdf.crs != raster_crs:
        logger.info(f"Reprojecting labels from {labels_gdf.crs} to {raster_crs}...")
        labels_gdf = labels_gdf.to_crs(raster_crs)
    
    # Build class mapping
    class_mapping = get_classes_from_labels([labels_path], label_col=label_col)
    
    # Register categories in COCO
    for name, cid in class_mapping.items():
        add_category(coco_data, name, category_map)
    
    # Save class mapping
    with open(out_root / "classes.json", "w") as f:
        json.dump(class_mapping, f, indent=2)
        
    logger.info(f"Found {len(class_mapping)} distinct classes.")
    logger.info(f"Processing {len(labels_gdf)} polygons with {padding_meters}m padding...")

    # Determine which columns to include as metadata
    all_columns = [c for c in labels_gdf.columns if c != "geometry"]
    metadata_columns = filter_columns(
        all_columns,
        include_columns=include_columns,
        exclude_columns=exclude_columns,
        always_exclude=["geometry", label_col]
    )
    logger.info(f"Including {len(metadata_columns)} metadata columns: {metadata_columns[:5]}{'...' if len(metadata_columns) > 5 else ''}")

    # Log embedding configuration
    if embedding_levels and aggregation_methods:
        logger.info(f"Will compute embeddings at levels: {embedding_levels}")
        logger.info(f"Using aggregation methods: {aggregation_methods}")
    else:
        logger.info("No embedding computation configured (specify embedding_levels and aggregation_methods to enable)")

    # Apply random sampling if max_samples is specified
    if max_samples is not None and max_samples < len(labels_gdf):
        logger.info(f"Randomly sampling {max_samples} polygons from {len(labels_gdf)} (seed={seed})...")
        labels_gdf = labels_gdf.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    total = len(labels_gdf)
    
    # Track skip reasons
    skip_reasons = {
        'missing_label': 0,
        'label_not_in_mapping': 0,
        'invalid_geometry': 0,
        'raster_extraction_error': 0
    }
    
    # Open rasters once
    with rasterio.open(rgb_path) as src_rgb, rasterio.open(ae_path) as src_ae:
        
        for idx in tqdm(range(total), desc="Processing polygons"):
            row = labels_gdf.iloc[idx]
            
            # Get label
            label_name = row.get(label_col)
            if not label_name:
                skip_reasons['missing_label'] += 1
                continue
                
            # Normalize and check if in mapping
            label_name_norm = normalize_name(label_name)
            if label_name_norm not in class_mapping:
                skip_reasons['label_not_in_mapping'] += 1
                continue
                
            polygon_geom = row.geometry
            
            # Skip invalid geometries
            if not polygon_geom or polygon_geom.is_empty:
                skip_reasons['invalid_geometry'] += 1
                continue
            
            # Calculate padded bounds
            padded_geom = calculate_padded_bounds(polygon_geom, padding_meters, raster_crs, clip_mode)
            
            # Generate unique ID for this polygon
            polygon_id = f"polygon_{idx}"
            
            try:
                # Extract RGB patch
                rgb_png_out = data_path / f"{polygon_id}.png"

                rgb_transform, rgb_width, rgb_height = extract_raster_patch(
                    src_rgb,
                    padded_geom,
                    rgb_png_out,
                    driver="PNG",
                    apply_stretch=True
                )

                # Optionally save as GeoTIFF for reference
                if save_geotiff:
                    rgb_tif_out = data_tif_path / f"{polygon_id}.tif"
                    extract_raster_patch(
                        src_rgb,
                        padded_geom,
                        rgb_tif_out,
                        driver="GTiff",
                        apply_stretch=False
                    )
                
                # Transform polygon to local image coordinates
                polygon_local = transform_polygon_to_local(polygon_geom, rgb_transform)

                # Get bounding box
                minx, miny, maxx, maxy = polygon_local.bounds
                bbox_width = maxx - minx
                bbox_height = maxy - miny
                bbox = [minx, miny, bbox_width, bbox_height]

                # Get area
                area = polygon_local.area

                # Convert to COCO segmentation format
                segmentation = polygon_to_coco_segmentation(polygon_local)

                # Get extra attributes from the row (filtered by metadata_columns)
                # First, collect ALL available data including label_col
                all_data = {}

                # Add all fields from the row
                for col in metadata_columns:
                    if col in row.index:
                        val = row[col]
                        # Convert numpy types to Python native types
                        if hasattr(val, 'item'):
                            val = val.item()
                        # Skip None/NaN values
                        if val is not None and not (isinstance(val, float) and np.isnan(val)):
                            all_data[col] = val

                # Always store the label column as a separate attribute
                # This allows nin_name (or other label columns) to appear in PRIMITIVES
                if label_col and label_name:
                    all_data[label_col] = label_name

                # Compute embeddings if configured
                embeddings = {}
                sample_embeddings = {}
                if embedding_levels and aggregation_methods:
                    embeddings = compute_polygon_embeddings(
                        src_ae,
                        polygon_geom,  # Original geometry in world coordinates
                        embedding_levels,
                        aggregation_methods,
                        padding_meters
                    )

                    # Separate sample-level embeddings for the image entry
                    for key in list(embeddings.keys()):
                        if key.startswith("ae_embeddings_sample_"):
                            sample_embeddings[key] = embeddings.pop(key)

                # Create COCO image entry with sample-level embeddings
                image_entry = create_image_entry(
                    image_id=image_id_counter,
                    file_name=rgb_png_out.name,
                    width=rgb_width,
                    height=rgb_height
                )
                # Add sample-level embeddings to the image entry
                image_entry.update(sample_embeddings)
                coco_data["images"].append(image_entry)

                # Create COCO annotation entry
                cat_id = category_map[label_name_norm]

                # Now build extras dict in the EXACT order from config
                extras = {}

                # If include_columns was specified, use that exact order
                if include_columns:
                    for col in include_columns:
                        if col in all_data:
                            extras[col] = all_data[col]
                    # Note: Embeddings are added separately below, so no need for fallback
                else:
                    # No explicit order, use all_data as is
                    extras = all_data

                # Add embeddings at the end
                extras.update(embeddings)

                ann_entry = create_annotation_entry(
                    ann_id=ann_id_counter,
                    image_id=image_id_counter,
                    category_id=cat_id,
                    segmentation=segmentation,
                    bbox=bbox,
                    area=area,
                    **extras
                )
                coco_data["annotations"].append(ann_entry)
                
                # Create rasterized mask for labels directory (optional, for compatibility)
                # Rasterize the polygon to match the RGB patch
                shapes = [(polygon_geom, class_mapping[label_name_norm])]
                
                mask = rasterio.features.rasterize(
                    shapes=shapes,
                    out_shape=(rgb_height, rgb_width),
                    transform=rgb_transform,
                    fill=0,
                    dtype=rasterio.uint8
                )
                
                # Save mask as PNG
                mask_out = labels_out_path / f"{polygon_id}.png"
                mask_meta = {
                    "driver": "PNG",
                    "count": 1,
                    "dtype": rasterio.uint8,
                    "height": rgb_height,
                    "width": rgb_width,
                    "transform": rgb_transform,
                    "nodata": 0
                }
                
                with rasterio.open(mask_out, "w", **mask_meta) as dest:
                    dest.write(mask, 1)
                
                # Increment counters
                image_id_counter += 1
                ann_id_counter += 1
                
            except Exception as e:
                skip_reasons['raster_extraction_error'] += 1
                # Uncomment for debugging specific errors:
                # print(f"Error processing polygon {idx}: {e}")
                continue
    
    # Export COCO JSON
    logger.info("Exporting COCO annotations...")
    
    # Compact numerical arrays for readability
    json_str = json.dumps(coco_data, indent=2)
    compact_json = re.sub(
        r'\[\s*([\d\.\,\s\-eE]+?)\s*\]',
        lambda m: '[' + re.sub(r'\s+', ' ', m.group(1)).strip() + ']',
        json_str
    )
    
    with open(labels_out_path / "instances.json", "w") as f:
        f.write(compact_json)
    
    # Cleanup aux.xml files
    logger.info("Cleaning up auxiliary files...")
    for d in [data_path, labels_out_path]:
        for xml_file in d.glob("*.aux.xml"):
            xml_file.unlink()
    
    # Print summary
    total_skipped = sum(skip_reasons.values())
    logger.success(f"Processing complete. Generated {image_id_counter - 1} images with {ann_id_counter - 1} annotations.")
    if total_skipped > 0:
        logger.info(f"Skipped {total_skipped} polygons:")
        for reason, count in skip_reasons.items():
            if count > 0:
                logger.info(f"  - {reason}: {count}")

